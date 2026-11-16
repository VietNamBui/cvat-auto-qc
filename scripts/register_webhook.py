"""Register (or update) the Auto QC webhook on a CVAT project, then ping it.

Usage:
    python scripts/register_webhook.py --project 7
    python scripts/register_webhook.py --project 7 --url http://host.docker.internal:8000/webhook

CVAT only supports project- and organization-level webhooks: tasks outside the project
are not covered.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cvat_sdk.api_client import models  # noqa: E402

from qc.adapter import connect  # noqa: E402

DEFAULT_URL = "http://host.docker.internal:8000/webhook"
DESCRIPTION = "Auto QC (cvat-auto-qc)"


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=int, required=True)
    ap.add_argument("--url", default=DEFAULT_URL)
    args = ap.parse_args(argv)

    secret = os.getenv("WEBHOOK_SECRET", "")  # loaded from .env by connect()
    with connect() as client:
        secret = secret or os.getenv("WEBHOOK_SECRET", "")
        if not secret:
            print("Thiếu WEBHOOK_SECRET trong .env")
            return 2
        api = client.api_client.webhooks_api
        existing = [w for w in api.list(project_id=args.project, page_size=100)[0].results
                    if w.description == DESCRIPTION]
        if existing:
            hook = existing[0]
            api.partial_update(hook.id, patched_webhook_write_request=models.PatchedWebhookWriteRequest(
                target_url=args.url, events=["update:job"], secret=secret, is_active=True, enable_ssl=False,
                content_type="application/json",
            ))
            print(f"Đã cập nhật webhook #{hook.id} -> {args.url}")
            hook_id = hook.id
        else:
            hook, _ = api.create(models.WebhookWriteRequest(
                target_url=args.url, type="project", project_id=args.project, events=["update:job"],
                description=DESCRIPTION, content_type="application/json", secret=secret,
                is_active=True, enable_ssl=False,
            ))
            print(f"Đã tạo webhook #{hook.id} cho project #{args.project} -> {args.url}")
            hook_id = hook.id

        delivery, _ = api.create_ping(hook_id)
        for _ in range(15):  # delivery is sent by a background worker
            d, _ = api.retrieve_deliveries(str(delivery.id), hook_id)
            if d.status_code:
                break
            time.sleep(1)
        code = d.status_code
        print(f"Ping: HTTP {code}")
        if code != 200:
            print(f"  Phản hồi: {(d.response or '')[:300]}")
            print("  Kiểm tra: service đã chạy chưa, và SMOKESCREEN_OPTS của CVAT có cho phép địa chỉ host không.")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
