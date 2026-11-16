"""Create the DMS/OMS demo project on CVAT and (optionally) a task from local images/videos.

The label schema matches the rule files (rules/rules.yaml).

Usage:
    python scripts/setup_cvat_project.py                         # create project only
    python scripts/setup_cvat_project.py --task "DMS demo 01" data/cabin/*.jpg
    python scripts/setup_cvat_project.py --task "DMS video" data/cabin/clip.mp4 --frame-step 10
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cvat_sdk.api_client import models  # noqa: E402
from cvat_sdk.core.proxies.tasks import ResourceType  # noqa: E402

from qc.adapter import connect  # noqa: E402

PROJECT_NAME = "DMS-OMS Auto QC demo"

# Face skeleton: one eye contour (6-point EAR layout) + eyebrow.
#   11 eye corner (image-left)   12 upper lid left   13 upper lid right
#   14 eye corner (image-right)  15 lower lid right  16 lower lid left
#   17 eyebrow left              18 eyebrow middle   19 eyebrow right
FACE_POINTS = {
    "11": (20, 55), "12": (38, 45), "13": (62, 45), "14": (80, 55), "15": (62, 65), "16": (38, 65),
    "17": (20, 30), "18": (50, 22), "19": (80, 30),
}
FACE_EDGES = [("11", "12"), ("12", "13"), ("13", "14"), ("14", "15"), ("15", "16"), ("16", "11"),
              ("17", "18"), ("18", "19")]


def _skeleton_svg() -> str:
    ids = {name: i + 1 for i, name in enumerate(FACE_POINTS)}
    parts = []
    for a, b in FACE_EDGES:
        (x1, y1), (x2, y2) = FACE_POINTS[a], FACE_POINTS[b]
        parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="black" data-type="edge" '
            f'data-node-from="{ids[a]}" stroke-width="0.5" data-node-to="{ids[b]}"></line>'
        )
    for name, (x, y) in FACE_POINTS.items():
        parts.append(
            f'<circle r="1.5" stroke="black" fill="#b3b3b3" cx="{x}" cy="{y}" stroke-width="0.1" '
            f'data-type="element node" data-element-id="{ids[name]}" data-node-id="{ids[name]}" '
            f'data-label-name="{name}"></circle>'
        )
    return "".join(parts)


def _attr(name, input_type, values, mutable=True):
    # CVAT uses the first value as the default; keep a neutral "unknown" first for required attributes.
    return models.AttributeRequest(name=name, mutable=mutable, input_type=input_type,
                                   values=values, default_value=values[0])


LABELS = [
    # --- DMS ---
    models.PatchedLabelRequest(
        name="face", type="skeleton", color="#33ddff",
        attributes=[
            _attr("eye_state", "select", ["unknown", "open", "closed"]),
            _attr("phone_usage", "checkbox", ["false"]),
        ],
        sublabels=[models.SublabelRequest(name=n, type="points", attributes=[]) for n in FACE_POINTS],
        svg=_skeleton_svg(),
    ),
    models.PatchedLabelRequest(name="phone", type="rectangle", color="#ff6037", attributes=[]),
    # --- OMS ---
    models.PatchedLabelRequest(
        name="occupant", type="rectangle", color="#34d1b7",
        attributes=[_attr("seat", "select",
                          ["unknown", "driver", "front_passenger", "rear_left", "rear_middle", "rear_right"])],
    ),
    models.PatchedLabelRequest(name="seatbelt", type="any", color="#fafa37", attributes=[]),
]


def get_or_create_project(client):
    for p in client.projects.list():
        if p.name == PROJECT_NAME:
            print(f"Project đã tồn tại: #{p.id} {p.name}")
            return p
    p = client.projects.create(spec=models.ProjectWriteRequest(name=PROJECT_NAME, labels=LABELS))
    print(f"Đã tạo project #{p.id} {p.name}")
    return p


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="images or one video")
    ap.add_argument("--task", help="task name (required when files are given)")
    ap.add_argument("--frame-step", type=int, default=1, help="keep every N-th frame (videos)")
    args = ap.parse_args(argv)

    files = sorted({f for pattern in args.files for f in glob.glob(pattern)})
    if args.files and not files:
        ap.error("không tìm thấy file nào khớp")
    if files and not args.task:
        ap.error("cần --task khi upload file")

    with connect() as client:
        project = get_or_create_project(client)
        if not files:
            return 0
        task = client.tasks.create_from_data(
            spec=models.TaskWriteRequest(name=args.task, project_id=project.id),
            resource_type=ResourceType.LOCAL,
            resources=files,
            data_params={"image_quality": 80, "frame_step": args.frame_step} if args.frame_step > 1
            else {"image_quality": 80},
        )
        jobs = task.get_jobs()
        print(f"Đã tạo task #{task.id} '{task.name}' ({task.size} frame), job: {[j.id for j in jobs]}")
        print(f"Mở: {client.api_map.host}/tasks/{task.id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
