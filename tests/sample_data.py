"""Synthetic CVAT job in raw API format (as produced by adapter.fetch_raw), with planted errors.

Run ``python -m tests.sample_data tests/fixtures/sample_job.json`` to write it to disk,
then ``python cli.py --from-file tests/fixtures/sample_job.json``.

Planted errors (frame -> expected rule):
  1  EYE_STATE_EAR   eye geometry closed, eye_state=open
  2  EYE_OCC         2/9 eye points occluded
  3  PHONE_BOX       phone_usage=true, no phone box
  4  PHONE_BOX_REV   phone box, phone_usage=false
  5  (none)          empty frame (no rule reports it)
  6  OUT_OF_IMAGE    point 19 outside the image (EYE_OCC / ABNORMAL_GEOMETRY must be skipped)
  7  BOX_TOO_SMALL, INVALID_POLYGON, INVALID_ATTR
  8-10               phone track (keyframes 8, 10) + phone_usage=true -> no error
  11 LR_SWAP         points 17 and 19 swapped
  12 POINT_HIDDEN_NOT_FLAGGED point 18 stacked on 17 without a flag
  13 FACE_REQUIRED_POINT_MISSING  required point 14 is outside
  14 MASK_BOX_MISMATCH  seatbelt mask far from its grouped box
  15 ABNORMAL_GEOMETRY  point 19 pulled away
  16 MISSING_REQUIRED_ATTR  eye_state=unknown
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

W, H = 640, 480
EYE_POINTS = [str(i) for i in range(11, 20)]

# label ids
FACE, PHONE, ZONE, SEATBELT = 1, 2, 3, 4
LAST_FRAME = 16
POINT_ID = {name: 100 + i for i, name in enumerate(EYE_POINTS)}
# attribute spec ids
EYE_STATE, PHONE_USAGE = 10, 11

LABELS = [
    {
        "id": FACE,
        "name": "face",
        "type": "skeleton",
        "attributes": [
            {"id": EYE_STATE, "name": "eye_state", "mutable": True, "input_type": "select",
             "values": ["unknown", "open", "closed"], "default_value": "unknown"},
            {"id": PHONE_USAGE, "name": "phone_usage", "mutable": True, "input_type": "checkbox",
             "values": ["false"], "default_value": "false"},
        ],
        "sublabels": [{"id": POINT_ID[n], "name": n, "type": "points", "attributes": []} for n in EYE_POINTS],
    },
    {"id": PHONE, "name": "phone", "type": "rectangle", "attributes": []},
    {"id": ZONE, "name": "driver_zone", "type": "polygon", "attributes": []},
    {"id": SEATBELT, "name": "seatbelt", "type": "any", "attributes": []},
]

OPEN_EYE = {  # EAR = 10/30 = 0.333
    "11": (100, 100), "12": (110, 95), "13": (120, 95), "14": (130, 100), "15": (120, 105), "16": (110, 105),
    "17": (150, 90), "18": (160, 88), "19": (170, 90),
}
CLOSED_EYE = {**OPEN_EYE, "12": (110, 99), "13": (120, 99), "15": (120, 101), "16": (110, 101)}  # EAR = 0.067


def face(frame, sid, eye=OPEN_EYE, eye_state="open", phone="false", occluded=(), outside=(), move=None):
    eye = dict(eye)
    if move:
        eye.update(move)
    return {
        "id": sid, "type": "skeleton", "label_id": FACE, "frame": frame, "points": [],
        "occluded": False, "outside": False,
        "attributes": [{"spec_id": EYE_STATE, "value": eye_state}, {"spec_id": PHONE_USAGE, "value": phone}],
        "elements": [
            {"type": "points", "label_id": POINT_ID[n], "frame": frame, "points": list(eye[n]),
             "occluded": n in occluded, "outside": n in outside, "attributes": []}
            for n in EYE_POINTS
        ],
    }


def rect(frame, sid, x1, y1, x2, y2, label=PHONE):
    return {"id": sid, "type": "rectangle", "label_id": label, "frame": frame,
            "points": [x1, y1, x2, y2], "occluded": False, "outside": False, "attributes": []}


def build() -> dict:
    shapes = [
        face(0, 1),
        face(1, 2, eye=CLOSED_EYE, eye_state="open"),
        face(2, 3, occluded={"12", "13"}),
        face(3, 4, phone="true"),
        face(4, 5), rect(4, 6, 300, 300, 360, 400),
        # frame 5: empty
        face(6, 7, occluded={"11"}, move={"19": (700, 90)}),
        face(7, 8, eye_state="half"), rect(7, 9, 200, 200, 200, 260),
        {"id": 10, "type": "polygon", "label_id": ZONE, "frame": 7,
         "points": [10, 60, 110, 60, 110, 160, 90, 10], "occluded": False, "outside": False, "attributes": []},
        face(8, 11, phone="true"), face(9, 12, phone="true"), face(10, 13, phone="true"),
        face(11, 14, move={"17": (170, 90), "19": (150, 90)}),
        face(12, 15, move={"18": (150, 90)}),
        face(13, 16, outside={"14"}),
        {**rect(14, 17, 300, 300, 400, 400, label=SEATBELT), "group": 1},
        # 10x10 mask at (100,100) - far from its grouped box. RLE: 0 zeros, then 100 ones.
        {"id": 18, "type": "mask", "label_id": SEATBELT, "frame": 14, "group": 1,
         "points": [0, 100, 100, 100, 109, 109], "occluded": False, "outside": False, "attributes": []},
        face(15, 19, move={"19": (240, 90)}),
        face(16, 20, eye_state="unknown"),
    ]
    tracks = [
        {"id": 50, "label_id": PHONE, "frame": 8, "group": 0, "source": "manual", "attributes": [],
         "shapes": [
             {"type": "rectangle", "frame": 8, "points": [300, 300, 360, 400], "occluded": False, "outside": False, "attributes": []},
             {"type": "rectangle", "frame": 10, "points": [320, 300, 380, 400], "occluded": False, "outside": False, "attributes": []},
             # CVAT keeps a track alive until the job end unless an outside keyframe ends it
             {"type": "rectangle", "frame": 11, "points": [320, 300, 380, 400], "occluded": False, "outside": True, "attributes": []},
         ],
         "elements": []},
    ]
    return {
        "format": "cvat-auto-qc/raw-v1",
        "job": {"id": 999, "task_id": 99, "start_frame": 0, "stop_frame": LAST_FRAME,
                "stage": "annotation", "state": "completed", "assignee": {"username": "annotator1"}},
        "meta": {"start_frame": 0, "stop_frame": LAST_FRAME, "deleted_frames": [],
                 "frames": [{"name": f"frame_{i:03d}.jpg", "width": W, "height": H}
                            for i in range(LAST_FRAME + 1)]},
        "labels": LABELS,
        "annotations": {"version": 0, "tags": [], "shapes": shapes, "tracks": tracks},
    }


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/sample_job.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    print(f"wrote {out}")
