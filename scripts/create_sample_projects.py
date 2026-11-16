"""Create the DMS and OMS sample projects/tasks on CVAT from the frames in data/.

DMS: skeleton "face_landmark" with 50 points (0-49) laid out as in the face landmark guideline:
     0-4 left eyebrow, 5-9 right eyebrow, 10-13 nose bridge, 14-21 left eye, 22-29 right eye,
     30-41 outer lip, 42-49 inner lip.
OMS: boxes for occupants (with seat position) and phones.

Usage (inside the qc image, on the CVAT network):
    python scripts/create_sample_projects.py
Re-running reuses existing projects/tasks with the same names.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cvat_sdk.api_client import models  # noqa: E402
from cvat_sdk.core.proxies.tasks import ResourceType  # noqa: E402

from qc.adapter import connect  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Canonical face layout in a 100x100 box (image coordinates: x to the right, y down).
FACE_POINTS: dict[str, tuple[float, float]] = {
    # eyebrows (left to right)
    "0": (14, 28), "1": (20, 24), "2": (27, 23), "3": (34, 24), "4": (40, 27),
    "5": (60, 27), "6": (66, 24), "7": (73, 23), "8": (80, 24), "9": (86, 28),
    # nose bridge (top to bottom)
    "10": (50, 34), "11": (50, 41), "12": (50, 48), "13": (50, 55),
    # left eye: 14 outer corner, 18 inner corner, 15-17 upper lid, 19-21 lower lid
    "14": (20, 41), "15": (25, 38), "16": (30, 37), "17": (35, 38),
    "18": (40, 41), "19": (35, 44), "20": (30, 45), "21": (25, 44),
    # right eye: 22 inner corner, 26 outer corner, 23-25 upper lid, 27-29 lower lid
    "22": (60, 41), "23": (65, 38), "24": (70, 37), "25": (75, 38),
    "26": (80, 41), "27": (75, 44), "28": (70, 45), "29": (65, 44),
    # outer lip: 30 left corner, 31-35 upper, 36 right corner, 37-41 lower
    "30": (34, 74), "31": (38, 70), "32": (43, 68), "33": (50, 67), "34": (57, 68), "35": (62, 70),
    "36": (66, 74), "37": (62, 79), "38": (57, 82), "39": (50, 83), "40": (43, 82), "41": (38, 79),
    # inner lip: 42 left corner, 43-45 upper, 46 right corner, 47-49 lower
    "42": (40, 74), "43": (44, 72), "44": (50, 71), "45": (56, 72),
    "46": (60, 74), "47": (56, 77), "48": (50, 78), "49": (44, 77),
}


def _chain(a: int, b: int, closed: bool = False) -> list[tuple[str, str]]:
    edges = [(str(i), str(i + 1)) for i in range(a, b)]
    return edges + ([(str(b), str(a))] if closed else [])


FACE_EDGES = (_chain(0, 4) + _chain(5, 9) + _chain(10, 13) + _chain(14, 21, True) + _chain(22, 29, True)
              + _chain(30, 41, True) + _chain(42, 49, True))


def skeleton_svg(points: dict[str, tuple[float, float]], edges) -> str:
    ids = {name: i + 1 for i, name in enumerate(points)}
    parts = [
        f'<line x1="{points[a][0]}" y1="{points[a][1]}" x2="{points[b][0]}" y2="{points[b][1]}" '
        f'stroke="black" data-type="edge" data-node-from="{ids[a]}" stroke-width="0.5" '
        f'data-node-to="{ids[b]}"></line>'
        for a, b in edges
    ]
    parts += [
        f'<circle r="0.8" stroke="black" fill="#b3b3b3" cx="{x}" cy="{y}" stroke-width="0.1" '
        f'data-type="element node" data-element-id="{ids[n]}" data-node-id="{ids[n]}" '
        f'data-label-name="{n}"></circle>'
        for n, (x, y) in points.items()
    ]
    return "".join(parts)


def attr(name, input_type, values):
    return models.AttributeRequest(name=name, mutable=True, input_type=input_type, values=values,
                                   default_value=values[0])


PROJECTS = {
    "DMS - Face landmark 50 điểm": {
        "labels": [
            models.PatchedLabelRequest(
                name="face_landmark", type="skeleton", color="#33ddff", attributes=[],
                sublabels=[models.SublabelRequest(name=n, type="points", attributes=[]) for n in FACE_POINTS],
                svg=skeleton_svg(FACE_POINTS, FACE_EDGES),
            ),
        ],
        "task": ("DMS - drowsy driver (10 frame liên tiếp)", "data/dms_drowsy_driver_48746"),
    },
    "OMS - Cabin occupants": {
        "labels": [
            models.PatchedLabelRequest(
                name="occupant", type="rectangle", color="#34d1b7",
                attributes=[attr("seat", "select",
                                 ["unknown", "driver", "front_passenger", "rear_left", "rear_middle", "rear_right"])],
            ),
            models.PatchedLabelRequest(name="phone", type="rectangle", color="#ff6037", attributes=[]),
        ],
        "task": ("OMS - front occupants (10 frame liên tiếp)", "data/oms_front_occupants_41582"),
    },
}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    with connect() as client:
        existing_projects = {p.name: p for p in client.projects.list()}
        existing_tasks = {t.name: t for t in client.tasks.list()}
        for pname, spec in PROJECTS.items():
            project = existing_projects.get(pname)
            if project is None:
                project = client.projects.create(spec=models.ProjectWriteRequest(name=pname, labels=spec["labels"]))
                print(f"Đã tạo project #{project.id} '{pname}'")
            else:
                print(f"Project đã có: #{project.id} '{pname}'")

            tname, folder = spec["task"]
            task = existing_tasks.get(tname)
            if task is None:
                files = sorted(glob.glob(str(ROOT / folder / "*.jpg")))
                task = client.tasks.create_from_data(
                    spec=models.TaskWriteRequest(name=tname, project_id=project.id),
                    resource_type=ResourceType.LOCAL, resources=files,
                    data_params={"image_quality": 90, "sorting_method": "natural"},
                )
                print(f"  Đã tạo task #{task.id} '{tname}' ({task.size} frame)")
            else:
                print(f"  Task đã có: #{task.id} '{tname}'")
            for j in task.get_jobs():
                print(f"  job #{j.id}: http://localhost:8080/tasks/{task.id}/jobs/{j.id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
