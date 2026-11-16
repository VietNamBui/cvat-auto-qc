import math

from qc import adapter
from tests import sample_data


def test_schema_conversion():
    job = adapter.from_raw(sample_data.build())
    face = job.labels["face"]
    assert face.type == "skeleton"
    assert face.sublabels == sample_data.EYE_POINTS
    assert face.attributes["eye_state"].values == ["unknown", "open", "closed"]
    assert face.attributes["eye_state"].default == "unknown"
    assert job.frames[3].width == 640 and job.frames[3].name == "frame_003.jpg"
    assert job.assignee == "annotator1"


def test_skeleton_shape():
    job = adapter.from_raw(sample_data.build())
    s = next(s for s in job.shapes if s.frame == 2 and s.label == "face")
    assert s.attributes == {"eye_state": "open", "phone_usage": "false"}
    assert s.point("12").occluded and not s.point("14").occluded
    assert (s.point("11").x, s.point("11").y) == (100, 100)


def test_track_interpolation():
    job = adapter.from_raw(sample_data.build())
    phones = {s.frame: s for s in job.shapes if s.uid == "t50"}
    assert sorted(phones) == [8, 9, 10]
    assert phones[8].keyframe and not phones[9].keyframe
    assert phones[9].coords == [310, 300, 370, 400]


def _track_raw(shapes, stop=5, elements=None, ttype="rectangle"):
    raw = sample_data.build()
    raw["job"]["stop_frame"] = stop
    raw["meta"]["frames"] = raw["meta"]["frames"][: stop + 1]
    raw["annotations"] = {
        "tags": [], "shapes": [],
        "tracks": [{"id": 1, "label_id": sample_data.FACE if ttype == "skeleton" else sample_data.PHONE,
                    "frame": 0, "attributes": [], "shapes": shapes, "elements": elements or []}],
    }
    return raw


def test_track_outside_keyframe_hides_object_and_holds_position():
    shapes = [
        {"type": "rectangle", "frame": 0, "points": [0, 0, 10, 10], "outside": False},
        {"type": "rectangle", "frame": 2, "points": [50, 50, 60, 60], "outside": True},
        {"type": "rectangle", "frame": 4, "points": [20, 20, 30, 30], "outside": False},
    ]
    job = adapter.from_raw(_track_raw(shapes))
    by_frame = {s.frame: s for s in job.shapes}
    assert sorted(by_frame) == [0, 1, 4, 5]  # hidden on 2-3
    assert by_frame[1].coords == [0, 0, 10, 10]  # next keyframe is outside -> hold
    assert by_frame[5].coords == [20, 20, 30, 30]  # last keyframe persists to job end


def test_skeleton_track_and_mutable_attributes():
    parent = [
        {"type": "skeleton", "frame": 0, "points": [], "outside": False,
         "attributes": [{"spec_id": sample_data.EYE_STATE, "value": "open"}]},
        {"type": "skeleton", "frame": 2, "points": [], "outside": False,
         "attributes": [{"spec_id": sample_data.EYE_STATE, "value": "closed"}]},
    ]
    elements = [
        {"label_id": sample_data.POINT_ID["11"], "frame": 0, "attributes": [], "shapes": [
            {"type": "points", "frame": 0, "points": [0, 0], "outside": False},
            {"type": "points", "frame": 4, "points": [40, 8], "outside": False},
        ]},
        {"label_id": sample_data.POINT_ID["12"], "frame": 0, "attributes": [], "shapes": [
            {"type": "points", "frame": 0, "points": [5, 5], "outside": True},
        ]},
    ]
    job = adapter.from_raw(_track_raw(parent, elements=elements, ttype="skeleton"))
    by_frame = {s.frame: s for s in job.shapes}
    assert by_frame[1].attributes["eye_state"] == "open"
    assert by_frame[3].attributes["eye_state"] == "closed"
    p = by_frame[1].point("11")
    assert (p.x, p.y) == (10, 2)
    assert by_frame[1].point("12").outside


def test_unknown_label_and_missing_coords_do_not_crash():
    raw = sample_data.build()
    raw["annotations"]["shapes"].append(
        {"id": 77, "type": "rectangle", "label_id": 4242, "frame": 0, "points": [1, 1, 5, 5]}
    )
    raw["annotations"]["shapes"][0]["elements"][0]["points"] = []
    job = adapter.from_raw(raw)
    assert any(s.label.startswith("<unknown label") for s in job.shapes)
    assert math.isnan(job.shapes[0].points[0].x)
