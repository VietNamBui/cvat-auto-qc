"""Behaviour of each rule class on hand-built JobData, through the engine.

Live rules (qc/rules/) and the test-only rules (tests/demo_rules.py) are run one by one; the
algorithms themselves are tested as pure functions in tests/test_algorithms.py.
"""

import math

from qc import engine
from qc.model import AttributeSpec, FrameInfo, JobData, LabelSpec, Point, Shape
from qc.rules import RULE_CLASSES
from qc.rules_config import Rule, RuleParams


def job(*shapes, labels=None, frames=1):
    labels = labels or {
        "box": LabelSpec("box", "rectangle"),
        "face": LabelSpec(
            "face", "skeleton",
            attributes={"eye_state": AttributeSpec("eye_state", "select", ["unknown", "open", "closed"], "unknown")},
            sublabels=["a", "b", "c"],
        ),
    }
    return JobData(1, {i: FrameInfo(i, f"{i}", 100, 100) for i in range(frames)}, list(shapes), labels)


def rule(rule_id, severity="error", skip_tainted=False):
    """The engine's view of a registered rule class (what rules_config builds from rules.yaml)."""
    cls = RULE_CLASSES[rule_id]
    return Rule(id=rule_id, template=(cls.algorithms() or [""])[0], severity=severity, skip_tainted=skip_tainted,
                cls=cls, params=RuleParams(labels=list(cls.labels)))


def ids(result):
    return [v.rule_id for v in result.violations]


def run(rule_id, *shapes, **kw):
    return engine.run(job(*shapes, **kw), [rule(rule_id)])


def box(x1, y1, x2, y2, uid="b1", frame=0, label="box"):
    return Shape(uid, frame, label, "rectangle", [x1, y1, x2, y2])


def face(uid="f1", frame=0, eye_state="open", **pts):
    base = {"a": (10, 10), "b": (20, 10), "c": (30, 10)}
    points = []
    for n, (x, y) in base.items():
        flags = pts.get(n, {})
        points.append(Point(n, flags.get("x", x), flags.get("y", y),
                            occluded=flags.get("occ", False), outside=flags.get("out", False)))
    return Shape(uid, frame, "face", "skeleton", attributes={"eye_state": eye_state}, points=points)


# --- data / schema checks (no algorithm) ---------------------------------------

def test_data_checks_use_no_algorithm():
    for rid in ("MISSING_REQUIRED_ATTR", "SKELETON_POINT_MISMATCH"):
        assert RULE_CLASSES[rid].algorithms() == [], rid


def test_unknown_label_and_wrong_shape_type():
    assert ids(run("UNKNOWN_LABEL", box(0, 0, 5, 5, label="cat"))) == ["UNKNOWN_LABEL"]
    assert ids(run("WRONG_SHAPE_TYPE", Shape("p1", 0, "box", "polygon", [0, 0, 5, 0, 5, 5]))) == ["WRONG_SHAPE_TYPE"]


def test_skeleton_points_missing_and_extra():
    f = face()
    f.points = [f.points[0], f.points[1], Point("z", 1, 1)]
    r = run("SKELETON_POINT_MISMATCH", f)
    assert "thiếu điểm c" in r.violations[0].message and "thừa điểm z" in r.violations[0].message


def test_invalid_attribute_value():
    assert ids(run("INVALID_ATTR", face(eye_state="half"))) == ["INVALID_ATTR"]
    f = face()
    del f.attributes["eye_state"]  # a missing attribute is MISSING_REQUIRED_ATTR's job
    assert ids(run("INVALID_ATTR", f)) == []


def test_missing_required_attribute():
    assert ids(run("MISSING_REQUIRED_ATTR", face(eye_state="unknown"))) == ["MISSING_REQUIRED_ATTR"]
    assert ids(run("MISSING_REQUIRED_ATTR", face(eye_state="open"))) == []
    f = face()
    del f.attributes["eye_state"]
    assert ids(run("MISSING_REQUIRED_ATTR", f)) == ["MISSING_REQUIRED_ATTR"]


def test_required_points_and_not_applicable_label():
    labels = {"face": LabelSpec("face", "skeleton", sublabels=[str(i) for i in range(11, 20)])}
    pts = [Point(str(i), 10 + i, 10) for i in range(11, 20)]
    ok = Shape("f", 0, "face", "skeleton", points=pts)
    assert ids(engine.run(job(ok, labels=labels), [rule("FACE_REQUIRED_POINT_MISSING")])) == []
    pts[0].outside = True                                                   # point 11
    bad = engine.run(job(Shape("f", 0, "face", "skeleton", points=pts), labels=labels), [rule("FACE_REQUIRED_POINT_MISSING")])
    assert bad.violations[0].point_names == ["11"]
    res = engine.run(job(box(0, 0, 5, 5), labels={"box": LabelSpec("box", "rectangle")}), [rule("FACE_REQUIRED_POINT_MISSING")])
    assert res.rules_not_applicable == ["FACE_REQUIRED_POINT_MISSING"] and res.rule_errors == []


# --- rules using the library ----------------------------------------------------

def test_out_of_image_point_in_polygon():
    assert RULE_CLASSES["OUT_OF_IMAGE"].algorithms() == ["point_in_polygon"]
    assert ids(run("OUT_OF_IMAGE", box(0, 0, 100.5, 50))) == []               # within the 1 px tolerance
    r = run("OUT_OF_IMAGE", box(-5, 0, 120, 50))
    assert ids(r) == ["OUT_OF_IMAGE"] and "trái 5 px, phải 20 px" in r.violations[0].message
    assert "NaN" in run("OUT_OF_IMAGE", box(0, 0, math.nan, 50)).violations[0].message
    assert ids(run("OUT_OF_IMAGE", face(c={"x": 500, "out": True}))) == []    # outside points are not checked
    assert run("OUT_OF_IMAGE", face(c={"x": 500})).violations[0].point_names == ["c"]


def test_box_size_shape_ratio():
    assert ids(run("BOX_TOO_SMALL", box(10, 10, 11, 50))) == ["BOX_TOO_SMALL"]
    assert ids(run("BOX_TOO_SMALL", box(10, 10, 20, 50))) == []


def test_polygon_validity():
    poly = lambda pts: Shape("p", 0, "zone", "polygon", pts)  # noqa: E731
    assert len(run("INVALID_POLYGON", poly([0, 0, 1, 1])).violations) == 1
    assert len(run("INVALID_POLYGON", poly([0, 0, 10, 0, 20, 0])).violations) == 1          # zero area
    assert "Polygon tự cắt" in [v.message for v in run("INVALID_POLYGON", poly([0, 0, 10, 10, 10, 0, 0, 10])).violations]
    assert run("INVALID_POLYGON", poly([0, 0, 10, 0, 10, 10, 0, 10])).violations == []


def test_duplicate_box_iou():
    r = engine.run(job(box(0, 0, 10, 10, "b1"), box(0, 0, 10, 10.1, "b2"), box(50, 50, 60, 60, "b3")),
                   [rule("DUPLICATE_BOX", severity="warning")])
    assert [v.shape_uid for v in r.violations] == ["b2"]


def test_mask_box_iou_overlap():
    labels = {"belt": LabelSpec("belt", "any")}

    def mask(x, y, group=1):  # 10x10 full mask at (x, y)
        return Shape("m", 0, "belt", "mask", [0, 100, x, y, x + 9, y + 9], group=group)

    def bx(x1, y1, x2, y2, group=1):
        return Shape("b", 0, "belt", "rectangle", [x1, y1, x2, y2], group=group)

    found = lambda *s: ids(engine.run(job(*s, labels=labels), [rule("MASK_BOX_MISMATCH")]))  # noqa: E731
    assert found(mask(10, 10), bx(10, 10, 20, 20)) == []
    assert found(mask(10, 10), bx(40, 40, 60, 60)) == ["MASK_BOX_MISMATCH"]                  # grouped but far away
    assert found(mask(10, 10, group=None), bx(11, 10, 21, 20, group=None)) == []             # IoU 0.82, spill 1px
    assert found(mask(10, 10, group=None), bx(12, 10, 22, 20, group=None)) == ["MASK_BOX_MISMATCH"]  # IoU 0.67
    assert found(mask(10, 10, group=None), bx(16, 10, 26, 20, group=None)) == ["MASK_BOX_MISMATCH"]  # spills 6px
    assert found(mask(10, 10)) == []                                                         # no box: allowed


def test_point_hidden_euclidean_distance():
    assert ids(run("POINT_HIDDEN_NOT_FLAGGED", face())) == []
    res = run("POINT_HIDDEN_NOT_FLAGGED", face(b={"x": 10}))                                 # b stacked on a
    assert res.violations[0].point_names == ["a", "b"]
    assert ids(run("POINT_HIDDEN_NOT_FLAGGED", face(b={"x": 10, "occ": True}))) == ["POINT_HIDDEN_NOT_FLAGGED"]  # a unflagged
    assert ids(run("POINT_HIDDEN_NOT_FLAGGED", face(a={"x": 0, "y": 0}))) == ["POINT_HIDDEN_NOT_FLAGGED"]        # origin


def test_lr_swap_geometry_topology():
    labels = {"face": LabelSpec("face", "skeleton", sublabels=[str(i) for i in range(11, 20)])}
    pts = {str(i): (10 + i, 10) for i in range(11, 20)}
    shape = lambda p: Shape("f", 0, "face", "skeleton", points=[Point(n, x, y) for n, (x, y) in p.items()])  # noqa: E731
    assert ids(engine.run(job(shape(pts), labels=labels), [rule("LR_SWAP")])) == []
    swapped = {**pts, "11": pts["14"], "14": pts["11"]}
    assert ids(engine.run(job(shape(swapped), labels=labels), [rule("LR_SWAP")])) == ["LR_SWAP"]


def test_ear_shape_ratio_boundaries():
    labels = {"face": LabelSpec("face", "skeleton",
                                {"eye_state": AttributeSpec("eye_state", "select", ["open", "closed"])},
                                [str(i) for i in range(11, 20)])}

    def eye(gap, state):  # 11 / 14 = corners 100 px apart; (12,16) and (13,15) lid pairs `gap` apart
        pts = {"11": (0, 0), "14": (100, 0), "12": (40, -gap / 2), "16": (40, gap / 2), "13": (60, -gap / 2),
               "15": (60, gap / 2), "17": (30, 30), "18": (50, 30), "19": (70, 30)}
        return Shape("e", 0, "face", "skeleton", attributes={"eye_state": state},
                     points=[Point(n, x, y) for n, (x, y) in pts.items()])

    found = lambda gap, st: ids(engine.run(job(eye(gap, st), labels=labels), [rule("EYE_STATE_EAR")]))  # noqa: E731
    assert found(10, "open") == ["EYE_STATE_EAR"]     # 0.10 < 0.20
    assert found(20, "open") == []                     # exactly low: not flagged (strict <)
    assert found(22, "closed") == []                   # uncertain zone
    assert found(30, "closed") == ["EYE_STATE_EAR"]    # 0.30 > 0.25


def test_phone_attribute_and_box():
    labels = {
        "face": LabelSpec("face", "skeleton", {"phone_usage": AttributeSpec("phone_usage", "checkbox", ["false"], "false")},
                          ["a", "b", "c"]),
        "phone": LabelSpec("phone", "rectangle"),
    }

    def f(v):
        s = face()
        s.attributes = {"phone_usage": v}
        return s

    both = [rule("PHONE_BOX"), rule("PHONE_BOX_REV")]
    assert ids(engine.run(job(f("true"), labels=labels), both)) == ["PHONE_BOX"]
    assert ids(engine.run(job(f("true"), box(1, 1, 9, 9, label="phone"), labels=labels), both)) == []
    assert ids(engine.run(job(f("false"), box(1, 1, 9, 9, label="phone"), labels=labels), both)) == ["PHONE_BOX_REV"]


# --- engine behaviour with real rules ------------------------------------------

def test_invalid_reference_reported_not_crashing():
    labels = {"face": LabelSpec("face", "skeleton", sublabels=["x", "y"])}           # no points 11-19
    res = engine.run(job(Shape("f", 0, "face", "skeleton"), labels=labels), [rule("EYE_OCC")])
    assert res.violations == [] and "không có điểm" in res.rule_errors[0].message


def test_crashing_check_is_isolated(monkeypatch):
    def boom(self, job, ctx):
        raise RuntimeError("boom")

    monkeypatch.setattr(RULE_CLASSES["MISSING_REQUIRED_ATTR"], "check", boom)
    res = engine.run(job(frames=2), [rule("MISSING_REQUIRED_ATTR"), rule("BOX_TOO_SMALL")])
    assert res.rule_errors[0].rule_id == "MISSING_REQUIRED_ATTR"
    assert "BOX_TOO_SMALL" in res.rules_run
