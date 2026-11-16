"""Polling watcher: QC every submitted job on the whole CVAT instance.

CVAT webhooks are only per project/organization, so jobs of tasks without a project
would be missed. The watcher periodically lists jobs with stage=annotation and
state=completed (= submitted, waiting for QC) and runs QC on each one it has not
processed in its current version.

Idempotency: after a run the job's ``updated_date`` is recorded. A job is processed
again only when it changes (e.g. the annotator fixes and resubmits). After QC the bot
normally moves the job out of the filter anyway (rejected / validation).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path

from cvat_sdk.core.helpers import get_paginated_collection

log = logging.getLogger("auto_qc.watcher")

STATE_FILE = Path(os.getenv("QC_STATE_FILE", "out/qc_state.json"))


class JobStateStore:
    """job_id -> updated_date of the job version that was last processed."""

    def __init__(self, path: Path = STATE_FILE):
        self.path = path
        self._lock = threading.Lock()
        try:
            self._data: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            self._data = {}

    def seen(self, job_id: int, stamp: str) -> bool:
        with self._lock:
            return self._data.get(str(job_id)) == stamp

    def mark(self, job_id: int, stamp: str) -> None:
        with self._lock:
            self._data[str(job_id)] = stamp
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, indent=1), encoding="utf-8")


def submitted_jobs(client) -> list:
    return get_paginated_collection(
        client.api_client.jobs_api.list_endpoint, stage="annotation", state="completed"
    )


def poll_once(client, store: JobStateStore, run_job: Callable[[int], None],
              on_queued: Callable[[int], None] | None = None) -> list[int]:
    """Run QC on submitted jobs not yet processed. Returns the job ids handed to run_job.

    All new jobs are reported as queued first (``on_queued``), then processed one by one.
    """
    todo = [job for job in submitted_jobs(client) if not store.seen(job.id, str(job.updated_date))]
    for job in todo:
        if on_queued:
            on_queued(job.id)
    for job in todo:
        log.info("watcher: job %s đã nộp (cập nhật %s) -> chạy QC", job.id, job.updated_date)
        run_job(job.id)
    return [job.id for job in todo]


class Watcher(threading.Thread):
    def __init__(self, connect: Callable, store: JobStateStore, run_job: Callable[[int], None],
                 interval: float, on_queued: Callable[[int], None] | None = None):
        super().__init__(name="qc-watcher", daemon=True)
        self._connect = connect
        self._store = store
        self._run_job = run_job
        self._interval = interval
        self._on_queued = on_queued
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        log.info("watcher: bật, kiểm tra mỗi %ss", self._interval)
        client = None
        while not self._stop.is_set():
            try:
                if client is None:
                    client = self._connect()
                poll_once(client, self._store, self._run_job, self._on_queued)
            except Exception as e:  # CVAT restarting, network... keep going
                log.warning("watcher: lỗi khi kiểm tra job: %s", e)
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        pass
                client = None
            self._stop.wait(self._interval)
        if client is not None:
            client.close()
