"""DMS-001, DMS-002, DMS-003 (eyebrows) on the 8-label DMS layout, plus the shared face features.

Faces are built from the layout of frame 0 of CVAT job 93 (1280 x 1024), with a small
deterministic jitter so the statistics behave like real annotations.
"""

import math
import random

import pytest

from qc import dms_face, engine
from qc.model import FrameInfo, JobData, LabelSpec, Point, Shape
from qc.rules import RULE_CLASSES
from qc.rules_config import Rule, RuleParams

LAYOUT = {
    "long_may_trai": {"0": (441, 597), "1": (465, 587), "2": (490, 581), "3": (514, 584), "4": (539, 593)},
    "long_may_phai": {"5": (617, 604), "6": (641, 605), "7": (663, 611), "8": (682, 626), "9": (699, 643)},
    "song_mui": {"10": (569, 634), "11": (569, 659), "12": (569, 683), "13": (569, 707)},
    "mat_trai": {"14": (462, 649), "15": (478, 642), "16": (494, 637), "17": (510, 642), "18": (525, 653),
                 "19": (477, 657), "20": (492, 662), "21": (509, 660)},
    "mat_phai": {"22": (603, 670), "23": (619, 660), "24": (637, 659), "25": (654, 663), "26": (668, 674),
                 "27": (619, 678), "28": (636, 681), "29": (653, 680)},
}
CENTRE = (569, 640)
SCHEMA = {"face": LabelSpec("face", "rectangle"),
          **{lb: LabelSpec(lb, "skeleton", sublabels=list(ids)) for lb, ids in dms_face.PART_POINTS.items()}}
R1, R2, R3 = "DMS_001_EYEBROW_ORDER", "DMS_002_EYEBROW_SIDE_SWAP", "DMS_003_EYEBROW_SHAPE"


def face(frame=0, move=None, rotate=0.0, shift=(0, 0), occluded=(), outside=(), drop=(), group=None,
         tag="", jitter=0.8, seed=None, layout=None, reverse=False, yaw=1.0):
    """Shapes of one person. move: {point: (x, y)} in layout coordinates, before rotation."""
    rng = random.Random(seed if seed is not None else frame * 101 + len(tag))
    a = math.radians(rotate)
    shapes = []
    for label, pts in (layout or LAYOUT).items():
        if label in drop:
            continue
        points = []
        for n, (x, y) in pts.items():
            x, y = (move or {}).get(n, (x, y))
            if x > CENTRE[0]:      # head turn: the far side of the face gets narrower
                x = CENTRE[0] + (x - CENTRE[0]) * yaw
            x, y = x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter)
            dx, dy = x - CENTRE[0], y - CENTRE[1]
            rx = CENTRE[0] + dx * math.cos(a) - dy * math.sin(a) + shift[0]
            ry = CENTRE[1] + dx * math.sin(a) + dy * math.cos(a) + shift[1]
            points.append(Point(n, rx, ry, occluded=n in occluded, outside=n in outside))
        if reverse:          # CVAT stores skeleton elements in any order (job 93: 9, 8, 7, 6, 5)
            points.reverse()
        shapes.append(Shape(f"{tag}{label}@{frame}", frame, label, "skeleton", points=points, group=group))
    return shapes


def job(*shape_lists, frames=None):
    shapes = [s for lst in shape_lists for s in lst]
    frames = frames if frames is not None else sorted({s.frame for s in shapes} or {0})
    return JobData(93, {f: FrameInfo(f, f"frame_{f:03d}.jpg", 1280, 1024) for f in frames}, shapes, SCHEMA)


def rule(rid):
    cls = RULE_CLASSES[rid]
    return Rule(id=rid, template=(cls.algorithms() or [""])[0], severity="warning", cls=cls,
                params=RuleParams(labels=list(cls.labels)))


def run(j, *rids):
    return engine.run(j, [rule(r) for r in rids])


def outcomes(res, rid, label=None):
    """{(frame, label): 'WARNING' | 'PASS' | 'NOT_EVALUABLE'}"""
    out = {}
    for p in res.passed:
        if p["rule_id"] == rid:
            out[(p["frame"], p["label"])] = "PASS"
    for n in res.not_evaluable:
        if n["rule_id"] == rid:
            out[(n["frame"], n["label"])] = "NOT_EVALUABLE"
    for v in res.violations:
        if v.rule_id == rid:
            out[(v.frame, v.label)] = "WARNING"
    return {k: v for k, v in out.items() if label is None or k[1] == label}


def swap_labels(shapes):
    """long_may_trai placed on the other eyebrow and the reverse (0 <-> 9, ..., 4 <-> 5)."""
    left = next(s for s in shapes if s.label == "long_may_trai")
    right = next(s for s in shapes if s.label == "long_may_phai")
    lpos, rpos = {p.name: (p.x, p.y) for p in left.points}, {p.name: (p.x, p.y) for p in right.points}
    for p in left.points:
        p.x, p.y = rpos[str(9 - int(p.name))]
    for p in right.points:
        p.x, p.y = lpos[str(9 - int(p.name))]
    return shapes


# ================================================================ shared features

def test_sublabel_names_are_the_dms_ids():
    assert dms_face.PART_POINTS["long_may_trai"] == ("0", "1", "2", "3", "4")
    assert dms_face.PART_POINTS["mat_phai"][0] == "22" and dms_face.PART_POINTS["moi_trong"][-1] == "49"


def test_face_grouping_group_single_box_and_ambiguous():
    one = dms_face.faces(job(face()))[0]
    assert [f.how for f in one.faces] == ["single"] and one.unassigned == []
    two_groups = dms_face.faces(job(face(group=1, tag="a"), face(shift=(400, 0), group=2, tag="b")))[0]
    assert sorted(f.key for f in two_groups.faces) == ["group 1", "group 2"]
    ambiguous = dms_face.faces(job(face(tag="a"), face(shift=(400, 0), tag="b")))[0]
    assert ambiguous.faces == [] and len(ambiguous.unassigned) == 10
    boxes = [Shape("boxA", 0, "face", "rectangle", [420, 560, 720, 720]),
             Shape("boxB", 0, "face", "rectangle", [820, 560, 1120, 720])]
    by_box = dms_face.faces(job(face(tag="a"), face(shift=(400, 0), tag="b"), boxes))[0]
    assert sorted(f.key for f in by_box.faces) == ["box boxA", "box boxB"] and by_box.unassigned == []
    assert all(len(f.parts) == 5 for f in by_box.faces)


def test_face_axis_follows_the_eyes_and_detects_conflicts():
    axis, src = dms_face.face_axis(dms_face.faces(job(face(rotate=30)))[0].faces[0])
    assert src == "trục hai mắt" and math.degrees(math.atan2(axis[1], axis[0])) == pytest.approx(30 + 9.2, abs=2)
    axis, src = dms_face.face_axis(dms_face.faces(job(swap_labels(face())))[0].faces[0])
    assert axis is None and "ngược chiều" in src


def test_features_are_computed_once_per_job():
    j = job(face())
    assert dms_face.faces(j) is dms_face.faces(j)


# ================================================================ DMS-001 order (X)

def brow_x(label, xs, ys=None, **kw):
    """A face whose eyebrow `label` has these X values (by id), the rest as in the layout."""
    ids = dms_face.PART_POINTS[label]
    ys = ys or [LAYOUT[label][n][1] for n in ids]
    return face(move={n: (x, y) for n, x, y in zip(ids, xs, ys)}, jitter=0.0, **kw)


def r1(shapes, **cfg):
    res = run(job(shapes), R1)
    return res, outcomes(res, R1)


def test_dms001_1_increasing_order_passes():
    res, out = r1(brow_x("long_may_trai", [100, 120, 140, 160, 180]))
    assert out == {(0, "long_may_trai"): "PASS", (0, "long_may_phai"): "PASS"}
    m = next(p["measures"] for p in res.passed if p["label"] == "long_may_trai")
    assert m["axis"] == "tọa độ X của ảnh" and m["values"] == {"0": 100, "1": 120, "2": 140, "3": 160, "4": 180}
    assert m["expected"] == "tăng dần"


def test_dms001_2_decreasing_convention(monkeypatch):
    monkeypatch.setitem(dms_face.X_ORDER, "long_may_phai", -1)          # a label whose guideline says decreasing
    _, out = r1(brow_x("long_may_phai", [699, 682, 663, 641, 617]))
    assert out[(0, "long_may_phai")] == "PASS"
    _, out = r1(brow_x("long_may_phai", [617, 641, 663, 682, 699]))    # increasing is now the mistake
    assert out[(0, "long_may_phai")] == "WARNING"


def test_dms001_3_two_neighbours_swapped():
    res, _ = r1(brow_x("long_may_trai", [100, 120, 160, 140, 180]))    # the example of the request
    [v] = res.violations
    assert v.measures["kind"] == "misplaced" and v.measures["reversed_pairs"] == ["2↔3"]
    assert "2=160 > 3=140" in v.message and "không xác định được điểm nào trong cặp" in v.message
    assert v.point_names == ["2", "3"]


def test_dms001_4_one_point_misplaced_is_named():
    res, _ = r1(brow_x("long_may_trai", [100, 120, 140, 160, 110]))    # 4 dropped back next to 0
    [v] = res.violations
    assert v.measures["suspects"] == ["4"] and v.measures["reversed_pairs"] == ["3↔4"]


def test_dms001_5_whole_brow_reversed_although_its_shape_is_perfect():
    """The check the angle / self-intersection tests cannot do: same polyline, numbered backwards."""
    from qc.algorithms import AngleVectorMixin as AV, GeometryTopologyMixin as GT
    good = [(100, 597), (124, 587), (149, 581), (173, 584), (198, 593)]
    backwards = list(reversed(good))
    ring = {str(i): p for i, p in enumerate(backwards)}
    assert GT.edge_crossings(ring, [(str(i), str(i + 1)) for i in range(4)]) == []          # no crossing
    bends = [round(AV.bend_angle(*backwards[i:i + 3]), 6) for i in range(3)]
    assert bends == [round(AV.bend_angle(*good[i:i + 3]), 6) for i in range(3)][::-1]      # same angles
    res, _ = r1(brow_x("long_may_trai", [p[0] for p in backwards], [p[1] for p in backwards]))
    [v] = res.violations
    assert v.measures["kind"] == "reversed" and "đánh số ngược chiều" in v.message
    assert "0=198, 1=173, 2=149, 3=124, 4=100" in v.message and "quy ước là tăng dần" in v.message


def test_dms001_6_nearly_equal_x_is_not_forced():
    res, out = r1(brow_x("long_may_trai", [100, 120, 141, 140, 180]))   # 2 and 3 one pixel apart
    assert res.violations == [] and out[(0, "long_may_trai")] == "PASS"
    m = next(p["measures"] for p in res.passed if p["label"] == "long_may_trai")
    assert m["about_equal"] == ["2~3"] and "gần bằng nhau" in res.passed[0]["message"] + res.passed[1]["message"]


def test_dms001_7_naturally_curved_brow_in_x_order_passes():
    res, out = r1(brow_x("long_may_trai", [441, 455, 488, 520, 540], [618, 585, 568, 575, 600]))
    assert res.violations == [] and out[(0, "long_may_trai")] == "PASS"


def test_dms001_8_missing_or_occluded_points():
    _, out = r1(face(occluded=("1",), outside=("3",)))
    assert out[(0, "long_may_trai")] == "PASS"                          # 3 valid points left: still checked
    res, out = r1(face(occluded=("0", "1"), outside=("2",)))
    assert out[(0, "long_may_trai")] == "NOT_EVALUABLE" and "2 điểm hợp lệ" in res.not_evaluable[0]["message"]


def test_dms001_9_strong_tilt_uses_the_face_axis_or_is_not_evaluable():
    for angle in (-35, 40, 180):                     # X alone would call these reversed / unordered
        res, out = r1(face(rotate=angle))
        assert res.violations == [] and set(out.values()) == {"PASS"}, angle
        assert "trục ngang của khuôn mặt" in res.passed[0]["measures"]["axis"]
    l = LAYOUT["long_may_trai"]
    res, _ = r1(face(rotate=40, move={"1": l["2"], "2": l["1"]}))
    assert [v.label for v in res.violations] == ["long_may_trai"]
    res, out = r1(face(rotate=90, drop=("song_mui",)))                   # quarter turn, no nose: axis from brows -> eyes
    assert res.violations == [] and set(out.values()) == {"PASS"}
    alone = face(drop=("long_may_phai", "mat_trai", "mat_phai", "song_mui"))
    res, out = r1(alone)                                                  # nothing tells whether the head is tilted
    assert out == {(0, "long_may_trai"): "NOT_EVALUABLE"} and "nghiêng" in res.not_evaluable[0]["message"]
    upright = brow_x("long_may_trai", [470, 471, 470, 471, 470], [560, 575, 590, 605, 620])
    res, out = r1(upright)                                                # brow vertical on a straight face
    assert out[(0, "long_may_trai")] == "NOT_EVALUABLE" and "thẳng đứng" in res.not_evaluable[0]["message"]


def test_dms001_10_each_eyebrow_has_its_own_convention(monkeypatch):
    monkeypatch.setitem(dms_face.X_ORDER, "long_may_phai", -1)
    shapes = brow_x("long_may_phai", [699, 682, 663, 641, 617])          # decreasing for 5..9
    res, out = r1(shapes)
    assert out == {(0, "long_may_trai"): "PASS", (0, "long_may_phai"): "PASS"}
    monkeypatch.setitem(dms_face.X_ORDER, "long_may_phai", None)          # not confirmed: no guess
    res, out = r1(face())
    assert out[(0, "long_may_phai")] == "NOT_EVALUABLE"
    assert any("chưa có quy ước" in n["message"] for n in res.not_evaluable)
    assert out[(0, "long_may_trai")] == "PASS"


def test_dms001_whole_job_reversed_is_still_found():
    """No majority vote: every frame numbered backwards is still against the confirmed convention."""
    backwards = {str(4 - int(n)): xy for n, xy in LAYOUT["long_may_trai"].items()}
    res = run(clip(change={f: (lambda sh: sh) for f in range(10)}, move=backwards), R1)
    assert {(v.frame, v.measures["kind"]) for v in res.violations} == {(f, "reversed") for f in range(10)}


def test_dms001_several_people_need_matching():
    res = run(job(face(tag="a"), face(shift=(400, 0), tag="b")), R1)
    assert res.violations == [] and {n["measures"]["reason"] for n in res.not_evaluable} == {"face_matching"}


# ================================================================ DMS-002 left / right

EYE_SWAP = {"14": "26", "15": "25", "16": "24", "17": "23", "18": "22", "19": "29", "20": "28", "21": "27"}
EYE_SWAP.update({v: k for k, v in EYE_SWAP.items()})


def _swap(shapes, a, b, mapping):
    sa = next(s for s in shapes if s.label == a)
    sb = next(s for s in shapes if s.label == b)
    pa, pb = {p.name: (p.x, p.y) for p in sa.points}, {p.name: (p.x, p.y) for p in sb.points}
    for p in sa.points:
        p.x, p.y = pb[mapping(p.name)]
    for p in sb.points:
        p.x, p.y = pa[mapping(p.name)]
    return shapes


def swap_eyes(shapes):
    """mat_trai drawn on the other eye and the reverse, outer corner on the outer corner (14 <-> 26 ...)."""
    return _swap(shapes, "mat_trai", "mat_phai", EYE_SWAP.get)


def swap_both(shapes):
    return swap_eyes(swap_labels(shapes))


def swap_brows_numbered_left_to_right(shapes):
    """long_may_trai drawn on the other brow numbered 0 -> 4 from image left to right (0 lands on the inner end)."""
    return _swap(shapes, "long_may_trai", "long_may_phai", lambda n: str(int(n) + 5) if int(n) < 5 else str(int(n) - 5))


def clip(n=10, change=None, **kw):
    """n consecutive frames of one person moving slowly; change: {frame: function(shapes) -> shapes}."""
    shapes = []
    for f in range(n):
        sh = face(frame=f, shift=(f * 3, f), **kw)
        shapes.append((change or {}).get(f, lambda x: x)(sh))
    return job(*shapes)


def verdicts(res):
    out = {}
    for p in res.passed:
        if p["rule_id"] == R2:
            out[p["frame"]] = p["measures"].get("verdict", "consistent")
    for n in res.not_evaluable:
        if n["rule_id"] == R2:
            out[n["frame"]] = "NOT_EVALUABLE"
    for v in res.violations:
        if v.rule_id == R2:
            out[v.frame] = v.measures["verdict"]
    return out


def test_dms002_1_everything_right_passes():
    res = run(job(face()), R2)
    assert outcomes(res, R2) == {(0, "long_may_trai"): "PASS"}
    assert "chưa loại trừ được" in res.passed[0]["message"]           # one frame: both-swapped not ruled out
    res = run(clip(), R2)
    assert set(verdicts(res).values()) == {"consistent"} and res.violations == []
    assert res.passed[5]["measures"]["reference_frames"]                # judged against other frames


def test_dms002_2_only_eyebrows_swapped():
    res = run(clip(change={5: swap_labels}), R2)
    [v] = res.violations
    assert (v.frame, v.label, v.measures["verdict"], v.measures["evidence"]) == (5, "long_may_trai", "brows_swapped", "frames")
    assert v.title == "Lông mày trái/phải bị gán đổi bên" and v.measures["reference_frames"] == [3, 4, 6, 7]
    assert "long_may_trai đang nằm cùng phía với mat_phai" in v.message and "mắt khớp với cùng người" in v.message
    # one frame alone, numbering kept per side: brows or eyes? cannot tell
    assert verdicts(run(job(swap_labels(face())), R2)) == {0: "NOT_EVALUABLE"}
    # one frame alone, brow numbered from image left to right: its own numbering gives it away
    [v] = run(job(swap_brows_numbered_left_to_right(face())), R2).violations
    assert (v.measures["verdict"], v.measures["evidence"]) == ("brows_swapped", "numbering")


def test_dms002_3_only_eyes_swapped_is_not_blamed_on_the_eyebrows():
    res = run(clip(change={5: swap_eyes}), R2)
    assert res.violations == [] and verdicts(res)[5] == "eyes_swapped"       # eyebrows right: DMS-011 reports the eyes
    assert "xem DMS-011" in next(p["message"] for p in res.passed if p["frame"] == 5)
    assert verdicts(run(job(swap_eyes(face())), R2)) == {0: "NOT_EVALUABLE"}     # one frame: undecidable


def test_dms002_4_eyes_and_eyebrows_swapped_together():
    res = run(clip(change={5: swap_both}), R2)
    [v] = res.violations
    assert (v.frame, v.label, v.measures["verdict"]) == (5, "long_may_trai", "both_swapped")
    assert "Mắt cũng đổi bên (DMS-011 báo riêng)" in v.message


def swap_both_numbered_left_to_right(shapes):
    """Job 93 frame 1: both pairs relabelled, every part numbered from image left to right."""
    shapes = swap_brows_numbered_left_to_right(shapes)
    return _swap(shapes, "mat_trai", "mat_phai", lambda n: str(int(n) + 8) if int(n) < 22 else str(int(n) - 8))


def test_dms002_4b_both_swapped_numbered_left_to_right():
    [v] = run(clip(change={5: swap_both_numbered_left_to_right}), R2).violations
    assert v.measures["verdict"] == "both_swapped" and "cách đánh số của lông mày cũng ngược" in v.message
    # one frame alone: "both swapped" or "right sides, all numbered backwards" look the same
    res = run(job(swap_both_numbered_left_to_right(face())), R2)
    assert verdicts(res) == {0: "NOT_EVALUABLE"} and "đánh số ngược" in res.not_evaluable[0]["message"]


def test_dms002_5_one_bad_frame_leaves_its_neighbours_clean():
    res = run(clip(change={5: swap_labels}), R2)
    assert {f: x for f, x in verdicts(res).items() if f != 5} == {f: "consistent" for f in range(10) if f != 5}


def test_dms002_6_several_frames_in_a_row():
    res = run(clip(n=12, change={f: swap_labels for f in (4, 5, 6)}), R2)
    assert [(v.frame, v.measures["verdict"]) for v in sorted(res.violations, key=lambda v: v.frame)] == [
        (4, "brows_swapped"), (5, "brows_swapped"), (6, "brows_swapped")]


def test_dms002_7_the_same_mistake_on_every_frame_is_never_taken_as_the_norm():
    res = run(clip(change={f: swap_labels for f in range(10)}), R2)
    assert res.violations == [] and set(verdicts(res).values()) == {"NOT_EVALUABLE"}      # no majority vote
    both = run(clip(change={f: swap_both for f in range(10)}), R2)
    # documented limit: brows and eyes swapped together everywhere look like a mirrored image
    assert both.violations == [] and set(verdicts(both).values()) == {"consistent"}


@pytest.mark.parametrize("angle", [-35, 25, 180])
def test_dms002_8_turned_tilted_face_without_nose(angle):
    kw = {"rotate": angle, "yaw": 0.55, "drop": ("song_mui",)}
    res = run(clip(**kw), R2)
    assert res.violations == [] and set(verdicts(res).values()) == {"consistent"}
    assert "thiếu sống mũi" in res.passed[0]["measures"]["midline"]
    [v] = run(clip(change={5: swap_labels}, **kw), R2).violations
    assert (v.frame, v.measures["verdict"]) == (5, "brows_swapped")


def test_dms002_part_on_the_midline_or_missing_is_not_evaluable():
    far = run(job(face(yaw=0.02)), R2)                    # head turned so far the right side sits on the midline
    assert verdicts(far) == {0: "NOT_EVALUABLE"} and "sát đường giữa mặt" in far.not_evaluable[0]["message"]
    res = run(job(face(drop=("mat_phai",))), R2)
    assert outcomes(res, R2) == {(0, "long_may_trai"): "NOT_EVALUABLE"}
    assert res.not_evaluable[0]["measures"]["missing"] == ["mat_phai"]


def test_dms002_unmatched_persons_are_not_evaluable():
    res = run(job(face(tag="a"), face(shift=(400, 0), tag="b")), R2)
    assert res.violations == [] and len(res.not_evaluable) == 4 and res.passed == []
    assert all("ghép skeleton" in n["message"] for n in res.not_evaluable)
    grouped = run(job(face(group=1, tag="a"), swap_brows_numbered_left_to_right(face(shift=(400, 0), group=2, tag="b"))), R2)
    assert len(grouped.passed) == 1 and len(grouped.violations) == 1                  # each person on its own


# ================================================================ DMS-003 shape

def video(n=12, frame_of=None, edits=None):
    """n consecutive frames of the same person, slowly moving; edits: {frame: face() kwargs}."""
    frames = frame_of or list(range(n))
    return job(*[face(frame=f, shift=(i * 3, i), **(edits or {}).get(f, {})) for i, f in enumerate(frames)],
               frames=frames)


def lifted(label, point, dy):
    x, y = LAYOUT[label][point]
    return {"move": {point: (x, y + dy)}}


def test_dms003_normal_curved_eyebrows_pass():
    res = run(video(), R3)
    assert res.violations == [] and set(outcomes(res, R3).values()) == {"PASS"}
    arched = {**LAYOUT, "long_may_trai": {"0": (441, 615), "1": (458, 585), "2": (488, 568), "3": (518, 575),
                                          "4": (539, 600)}}
    res = run(job(*[face(frame=f, layout=arched) for f in range(12)]), R3)        # strongly arched, not straight
    assert res.violations == []


def test_dms003_point_pulled_up():
    res = run(video(edits={6: lifted("long_may_trai", "2", -14)}), R3)
    [v] = res.violations
    assert (v.frame, v.label, v.measures["suspect"]) == (6, "long_may_trai", "2")
    assert "nhô lên (về phía trán)" in v.message and v.measures["confidence"] == "cao"


def test_dms003_point_pulled_down():
    res = run(video(edits={4: lifted("long_may_phai", "7", 14)}), R3)
    [v] = res.violations
    assert (v.frame, v.label, v.measures["suspect"]) == (4, "long_may_phai", "7")
    assert "lõm xuống (về phía mắt)" in v.message


def test_dms003_one_bad_frame_among_good_neighbours():
    res = run(video(edits={2: lifted("long_may_trai", "1", -10)}), R3)
    [v] = res.violations
    assert (v.frame, v.measures["suspect"]) == (2, "1") and v.measures["neighbour_frames"] == [0, 1, 3, 4]
    assert v.measures["evidence"] == "một frame + nhiều frame" and v.measures["z_temporal"]["1"] < -3.5
    assert {o for (f, _), o in outcomes(res, R3).items() if f != 2} == {"PASS"}     # the neighbours stay clean


def test_dms003_without_close_frames_uses_one_frame_only():
    sparse = list(range(0, 60, 5))                                          # frames 5 apart: no temporal neighbour
    res = run(video(frame_of=sparse, edits={25: lifted("long_may_trai", "2", -14)}), R3)
    [v] = res.violations
    assert v.frame == 25 and v.measures["neighbour_frames"] == [] and v.measures["confidence"] == "trung bình"
    assert "không có đủ frame lân cận" in v.message


def test_dms003_not_enough_data_is_not_evaluable():
    res = run(job(face()), R3)                                              # one frame: nothing to compare with
    assert set(outcomes(res, R3).values()) == {"NOT_EVALUABLE"} and res.violations == []
    l = LAYOUT["long_may_trai"]
    res = run(video(edits={3: {"move": {"1": l["2"], "2": l["1"]}}}), R3)      # wrong order: left to DMS-001
    assert outcomes(res, R3)[(3, "long_may_trai")] == "NOT_EVALUABLE"


def test_outcomes_are_kept_out_of_the_issues():
    res = run(video(edits={6: lifted("long_may_trai", "2", -14)}), R1, R2, R3)
    assert {v.rule_id for v in res.violations} == {R3}
    assert all(v.severity == "warning" for v in res.violations)
    d = res.to_dict()
    assert d["passed"] and "measures" in d["violations"][0] and isinstance(d["not_evaluable"], list)


def test_dryrun_script_never_imports_writers():
    import subprocess
    import sys
    from pathlib import Path

    src = (Path(__file__).parent.parent / "scripts" / "dryrun_rules.py").read_text(encoding="utf-8")
    for mod in ("issue_writer", "runner", "storage", "groups"):
        assert f"import {mod}" not in src and f"qc.{mod} import" not in src
    code = ("import sys; sys.argv=['x']; import scripts.dryrun_rules as d; "
            "print(sorted(m for m in d.FORBIDDEN if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).parent.parent)
    assert out.stdout.strip() == "[]", out.stderr


def test_dms003_point_order_as_stored_by_cvat_does_not_flip_up_and_down():
    frames = range(12)
    up = run(job(*[face(frame=f, reverse=True, **(lifted("long_may_trai", "2", -14) if f == 6 else {}))
                   for f in frames]), R3)
    down = run(job(*[face(frame=f, reverse=True, **(lifted("long_may_phai", "7", 14) if f == 6 else {}))
                     for f in frames]), R3)
    assert "nhô lên (về phía trán)" in up.violations[0].message
    assert "lõm xuống (về phía mắt)" in down.violations[0].message


def test_dms003_copied_annotations_are_not_extreme():
    """Job 93: the same brow copied over frames 2-7 made MAD ~ 0; a 1 px difference must stay normal."""
    res = run(job(*[face(frame=f, jitter=0.0 if f < 8 else 0.5) for f in range(14)]), R3)
    assert res.violations == []
    res = run(job(*[face(frame=f, jitter=0.0, **(lifted("long_may_trai", "2", -14) if f == 9 else {}))
                    for f in range(14)]), R3)
    assert [(v.frame, v.measures["suspect"]) for v in res.violations] == [(9, "2")]       # a real kink still shows


def test_dms003_swapped_sides_are_left_to_dms002():
    res = run(job(*[swap_labels(face(frame=f)) if f == 4 else face(frame=f) for f in range(12)]), R3)
    assert res.violations == [] and outcomes(res, R3)[(4, "long_may_trai")] == "PASS"     # mirror image, no kink


def test_brow_numbered_backwards_is_one_clear_report():
    """Job 93 frame 2: long_may_trai numbered 4 -> 0 from left to right."""
    backwards = {str(4 - int(n)): xy for n, xy in LAYOUT["long_may_trai"].items()}
    res = run(job(*[face(frame=f, **({"move": backwards} if f == 6 else {})) for f in range(12)]), R1, R3)
    [v] = res.violations
    assert (v.rule_id, v.frame, v.label) == (R1, 6, "long_may_trai")
    assert "đánh số ngược chiều" in v.message and "4 → 3 → 2 → 1 → 0" in v.message
    assert v.measures["kind"] == "reversed" and v.point_names == ["0", "1", "2", "3", "4"]
    assert outcomes(res, R3)[(6, "long_may_trai")] == "NOT_EVALUABLE"     # not reported twice


@pytest.mark.parametrize("change", [swap_labels, swap_eyes, swap_both, swap_both_numbered_left_to_right])
def test_left_right_problems_are_reported_once_by_dms002(change):
    """Job 93 frame 1: DMS-001 / DMS-003 used to add "numbered backwards" / "kinked" on top of DMS-002."""
    res = run(clip(n=12, change={5: change}), R2, R3)
    # only the eyes swapped: the eyebrows are right, DMS-011 reports the eyes (test_dms_eye.py)
    assert {v.rule_id for v in res.violations if v.frame == 5} == (set() if change is swap_eyes else {R2})
    assert "WARNING" not in {o for (f, lb), o in outcomes(res, R3).items() if f == 5}      # mirror image: not a kink


def test_dms001_judges_x_order_whatever_the_side_labels():
    """X order follows the image, not the left/right labels: a brow moved to the other side but still
    numbered left -> right passes DMS-001 (DMS-002 reports the side); numbered outer -> inner, it is reversed."""
    left_to_right = run(clip(n=12, change={5: swap_both_numbered_left_to_right}), R1)
    assert [v for v in left_to_right.violations if v.frame == 5] == []
    outer_inner = run(clip(n=12, change={5: swap_labels}), R1)
    assert {(v.label, v.measures["kind"]) for v in outer_inner.violations if v.frame == 5} == {
        ("long_may_trai", "reversed"), ("long_may_phai", "reversed")}


def _drag_9_back(shapes):
    """Job 93 frame 1: on the swapped face, point 9 of long_may_phai dragged back over 7 and 8."""
    lp = next(s for s in shapes if s.label == "long_may_phai")
    p6, p9 = lp.point("6"), lp.point("9")
    p9.x, p9.y = p6.x - 2, p6.y - 22
    return shapes


def _lift_7(shapes):
    lp = next(s for s in shapes if s.label == "long_may_phai")
    lp.point("7").y -= 15
    return shapes


def test_brow_errors_on_a_face_with_swapped_sides_are_still_found():
    """A left/right problem must not hide another mistake on the same brow."""
    res = run(clip(n=12, change={5: lambda sh: _drag_9_back(swap_both_numbered_left_to_right(sh))}), R1, R2)
    assert {(v.rule_id, v.label) for v in res.violations if v.frame == 5} == {
        (R2, "long_may_trai"), (R1, "long_may_phai")}
    v = next(v for v in res.violations if v.rule_id == R1)
    assert "9" in v.measures["suspects"] and v.measures["axis"] == "tọa độ X của ảnh"
    res = run(clip(n=12, change={5: lambda sh: _lift_7(swap_both_numbered_left_to_right(sh))}), R3)
    [v] = res.violations
    assert (v.frame, v.label, v.measures["suspect"]) == (5, "long_may_phai", "7") and "nhô lên" in v.message
