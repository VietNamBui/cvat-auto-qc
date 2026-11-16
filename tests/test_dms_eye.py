"""DMS-007 ... DMS-011 (eyes, labels mat_trai 14-21 / mat_phai 22-29) and the shared eye features.

Faces come from the layout of frame 0 of CVAT job 93 (see test_dms_eyebrow.py): left eye 14 outer
(462, 649) -> 18 inner (525, 653), right eye 22 inner (603, 670) -> 26 outer (668, 674), open eyes
with three different lid openings (about 15 / 25 / 18 px). Moves of 10-16 px below are test values,
not thresholds: the temporal / job rules have none, they compare each eye with itself.
"""

from qc import dms_face
from tests.test_dms_eyebrow import LAYOUT, clip, face, job, outcomes, run, swap_eyes

R7, R8, R9, R10, R11 = ("DMS_007_EYE_CORNERS", "DMS_008_EYE_CONTOUR", "DMS_009_EYE_CLOSED_PAIRS",
                        "DMS_010_EYELID_CONSISTENCY", "DMS_011_EYE_PLACEMENT")
LEFT, RIGHT = "mat_trai", "mat_phai"


def status(res, rid, frame, label=LEFT):
    return outcomes(res, rid).get((frame, label))


def only(res, rid, label=None):
    return [v for v in res.violations if v.rule_id == rid and (label is None or v.label == label)]


def message(res, rid, frame, label=LEFT):
    for group in (res.passed, res.not_evaluable):
        for x in group:
            if x["rule_id"] == rid and x["frame"] == frame and x["label"] == label:
                return x["message"]
    return next(v.message for v in res.violations if v.rule_id == rid and v.frame == frame and v.label == label)


def transform_eye(label, scale=1.0, shift=(0.0, 0.0)):
    """Scale an eye around its own centre and shift it (image px), after the face is built."""
    def change(shapes):
        s = next(x for x in shapes if x.label == label)
        cx = sum(p.x for p in s.points) / len(s.points)
        cy = sum(p.y for p in s.points) / len(s.points)
        for p in s.points:
            p.x, p.y = cx + (p.x - cx) * scale + shift[0], cy + (p.y - cy) * scale + shift[1]
        return shapes
    return change


CLOSED_LEFT = {"15": LAYOUT[LEFT]["19"], "16": LAYOUT[LEFT]["20"], "17": LAYOUT[LEFT]["21"]}


# ================================================================ shared eye features

def test_eye_features_follow_the_guideline_layout():
    j = job(face())
    fc = dms_face.faces(j)[0].faces[0]
    f = dms_face.eye_features(j, fc, LEFT)
    assert f["ok"] and f["corners"]["ok"] and f["inner_outer"]["status"] == "ok"
    assert list(f["pairs"]) == ["15-19", "16-20", "17-21"] and all(p["opening"] > 0 for p in f["pairs"].values())
    assert dms_face.eye_ring(LEFT) == ["14", "15", "16", "17", "18", "21", "20", "19"]
    assert dms_face.eye_ring(RIGHT) == ["26", "25", "24", "23", "22", "27", "28", "29"]
    assert list(dms_face.eye_features(j, fc, RIGHT)["pairs"]) == ["23-27", "24-28", "25-29"]
    assert dms_face.eye_features(j, fc, LEFT) is f                       # computed once, shared by the rules


# ================================================================ DMS-007 corners

def test_dms007_1_corners_at_both_ends_pass():
    res = run(job(face()), R7)
    assert only(res, R7) == [] and set(outcomes(res, R7).values()) == {"PASS"}


def test_dms007_2_corner_moved_into_the_middle():
    [v] = only(run(job(face(move={"18": (494, 650)})), R7), R7)
    assert v.label == LEFT and "18" in v.point_names and "not_extreme:18" in v.measures["kind"]
    assert "điểm 18 (khóe mắt) không nằm ở đầu mắt" in v.message


def test_dms007_3_another_point_goes_beyond_a_corner():
    [v] = only(run(job(face(move={"17": (541, 648)})), R7), R7)
    assert set(v.point_names) == {"17", "18"} and "điểm 17 vượt ra ngoài" in v.message


def test_dms007_4_inner_and_outer_corner_swapped():
    [v] = only(run(job(face(move={"14": LAYOUT[LEFT]["18"], "18": LAYOUT[LEFT]["14"]})), R7), R7)
    assert v.measures["kind"] == ["reversed"] and "đầu trong/đầu ngoài bị đảo" in v.message


def test_dms007_5_tilted_eye_uses_its_own_axis():
    for angle in (35, -50, 70):                       # at 70 deg the image X order of the points means nothing
        res = run(job(face(rotate=angle)), R7)
        assert set(outcomes(res, R7).values()) == {"PASS"}, angle
        assert only(run(job(face(rotate=angle, move={"18": (494, 650)})), R7), R7), angle


def test_dms007_6_missing_or_occluded_points():
    res = run(job(face(occluded=("18",))), R7)
    assert status(res, R7, 0) == "NOT_EVALUABLE" and "đầu mắt" in message(res, R7, 0)
    res = run(job(face(occluded=("16", "20"))), R7)                     # lid points hidden: corners still judged
    assert status(res, R7, 0) == "PASS"
    flat = {**LAYOUT, LEFT: {n: (490 + (i % 2), 650 + (i // 2)) for i, n in enumerate(LAYOUT[LEFT])}}
    res = run(job(face(layout=flat, jitter=0)), R7)                      # a blob of points: no reliable axis
    assert status(res, R7, 0) == "NOT_EVALUABLE"


def test_dms007_left_right_problem_is_left_to_dms002():
    res = run(job(swap_eyes(face())), R7)       # labels swapped, outer corners still outside: corners fine
    assert set(outcomes(res, R7).values()) == {"PASS"}


# ================================================================ DMS-008 contour

def test_dms008_1_valid_contour_passes():
    res = run(job(face()), R8)
    assert only(res, R8) == [] and set(outcomes(res, R8).values()) == {"PASS"}


def test_dms008_2_upper_lid_crosses_itself():
    [v] = only(run(job(face(move={"15": (510, 642), "17": (478, 642)})), R8), R8)
    assert "mí trên sai thứ tự" in v.message and "các điểm 15, 16, 17 đi ngược chiều" in v.message
    assert "nghi" not in v.message and set(v.point_names) == {"15", "16", "17"}
    [v] = only(run(job(face(move={"16": (515, 637)})), R8), R8)            # 16 pushed past 17
    assert "cặp 16↔17 bị đảo" in v.message


def test_dms008_3_lower_lid_twisted():
    [v] = only(run(job(face(move={"19": (492, 662), "20": (477, 657)})), R8), R8)
    assert "mí dưới sai thứ tự" in v.message and {"19", "20"} <= set(v.point_names)


def test_dms008_4_upper_and_lower_lid_cross():
    [v] = only(run(job(face(move={"16": (494, 673)})), R8), R8)               # 16 dragged below 20
    assert v.measures["crossed_pairs"] == ["16-20"] and "bắt chéo" in v.message
    lids_swapped = {**{u: LAYOUT[LEFT][d] for u, d in (("15", "19"), ("16", "20"), ("17", "21"))},
                    **{d: LAYOUT[LEFT][u] for u, d in (("15", "19"), ("16", "20"), ("17", "21"))}}
    [v] = only(run(job(face(move=lids_swapped)), R8), R8)
    assert "bị đánh đảo" in v.message


def test_dms008_5_closed_eye_with_coinciding_points_is_valid():
    for jitter in (0.0, 0.8, 1.2):
        res = run(job(face(move=CLOSED_LEFT, jitter=jitter)), R8)
        assert status(res, R8, 0) == "PASS", jitter
        assert "gần trùng nhau" in message(res, R8, 0)


def test_dms008_6_missing_points_or_degenerate_contour():
    res = run(job(face(occluded=("20",))), R8)
    assert status(res, R8, 0) == "NOT_EVALUABLE" and "20" in message(res, R8, 0)
    tiny = {**LAYOUT, LEFT: {n: (490 + (x - 490) * 0.08, 650 + (y - 650) * 0.08) for n, (x, y) in LAYOUT[LEFT].items()}}
    res = run(job(face(layout=tiny, jitter=0)), R8)
    assert status(res, R8, 0) == "NOT_EVALUABLE" and "quá nhỏ" in message(res, R8, 0)


def test_dms008_leaves_wrong_corners_to_dms007():
    res = run(job(face(move={"18": (494, 650)})), R7, R8)
    assert {v.rule_id for v in res.violations} == {R7} and "DMS-007" in message(res, R8, 0)


# ================================================================ DMS-009 closed eye

def evidence(j, frame, label, **e):
    j.features.setdefault(dms_face.EYE_STATE_EVIDENCE, {})[(frame, f"{label}@{frame}")] = e
    return j


def test_dms009_1_closed_by_independent_source_pairs_together():
    j = evidence(job(face(move=CLOSED_LEFT)), 0, LEFT, state="closed", source="kiểm thử", reliable=True)
    res = run(j, R9)
    assert status(res, R9, 0) == "PASS" and status(res, R9, 0, RIGHT) == "NOT_EVALUABLE"


def test_dms009_2_closed_but_one_pair_apart():
    closed = {**CLOSED_LEFT, "16": (494, 652)}                                   # 16 left 10 px above 20
    j = evidence(job(face(move=closed)), 0, LEFT, state="closed", source="kiểm thử", reliable=True)
    [v] = only(run(j, R9), R9)
    assert v.point_names == ["16", "20"] and "16-20 cách" in v.message


def test_dms009_3_open_eye_is_not_concerned():
    j = evidence(job(face()), 0, LEFT, state="open", source="kiểm thử", reliable=True)
    res = run(j, R9)
    assert status(res, R9, 0) == "PASS" and res.passed[0]["measures"]["applies"] is False


def test_dms009_4_no_independent_source_never_uses_the_landmarks():
    res = run(job(face(move=CLOSED_LEFT)), R9)          # the lids touch, but that alone proves nothing
    assert set(outcomes(res, R9).values()) == {"NOT_EVALUABLE"} and "độc lập" in message(res, R9, 0)


def test_dms009_5_unreliable_pixel_evidence():
    j = evidence(job(face()), 0, LEFT, state="closed", source="phân tích ảnh (thử)", reliable=False, confidence=0.4)
    res = run(j, R9)
    assert status(res, R9, 0) == "NOT_EVALUABLE" and "chưa đủ tin cậy" in message(res, R9, 0)


def test_dms009_6_missing_or_occluded_pairs():
    j = evidence(job(face(occluded=("15", "16", "17"))), 0, LEFT, state="closed", source="x", reliable=True)
    assert status(run(j, R9), R9, 0) == "NOT_EVALUABLE"


def test_dms009_confirmed_attribute_is_an_independent_source(monkeypatch):
    monkeypatch.setattr(dms_face, "EYE_STATE_ATTRIBUTE", {"name": "trang_thai", "closed": {"nham"}, "open": {"mo"}})
    shapes = face(move=CLOSED_LEFT)
    next(s for s in shapes if s.label == LEFT).attributes["trang_thai"] = "nham"
    res = run(job(shapes), R9)
    assert status(res, R9, 0) == "PASS" and status(res, R9, 0, RIGHT) == "NOT_EVALUABLE"


# ================================================================ DMS-010 eyelid consistency

def collapse(pair_up, towards, rest=1.0):
    """Upper lid point placed `rest` px above the facing lower one."""
    x, y = LAYOUT[LEFT][towards]
    return {pair_up: (x, y - rest)}


def blink(factor):
    return {u: (LAYOUT[LEFT][u][0], LAYOUT[LEFT][d][1] - (LAYOUT[LEFT][d][1] - LAYOUT[LEFT][u][1]) * factor)
            for u, d in (("15", "19"), ("16", "20"), ("17", "21"))}


def warned(res, rid=R10, label=LEFT):
    return sorted(v.frame for v in only(res, rid, label))


def test_dms010_1_open_eyes_with_different_openings_pass():
    res = run(clip(n=12), R10)
    assert only(res, R10) == [] and set(outcomes(res, R10).values()) == {"PASS"}


def test_dms010_2_one_pair_changes_suddenly():
    res = run(clip(n=12, change={5: lambda sh: face(frame=5, shift=(15, 5), move=collapse("16", "20"))}), R10)
    [v] = only(res, R10)
    assert (v.frame, v.label, v.measures["pairs"], v.measures["confidence"]) == (5, LEFT, ["16-20"], "cao")
    assert "vẫn theo chuyển động chung" in v.message


def test_dms010_3_three_pairs_closing_together_is_a_blink():
    for factor in (0.4, 0.05):
        res = run(clip(n=12, change={5: lambda sh, k=factor: face(frame=5, shift=(15, 5), move=blink(k))}), R10)
        assert only(res, R10) == [], factor
        assert "chớp mắt" in message(res, R10, 5)
    uneven = {**blink(0.4), "16": blink(0.5)["16"]}                     # a real blink is never exactly proportional
    res = run(clip(n=12, change={5: lambda sh: face(frame=5, shift=(15, 5), move=uneven)}), R10)
    assert only(res, R10) == []


def test_dms010_4_head_turning_and_tilting():
    j = job(*[face(frame=f, rotate=3 * f, shift=(4 * f, 0), yaw=1 - 0.03 * f) for f in range(12)])
    res = run(j, R10)
    assert res.violations == []


def test_dms010_5_same_mistake_on_several_frames():
    bad = {f: (lambda sh, f=f: face(frame=f, shift=(f * 3, f), move=collapse("16", "20"))) for f in (4, 5, 6)}
    assert warned(run(clip(n=14, change=bad), R10)) == [4, 5, 6]
    every = {f: (lambda sh, f=f: face(frame=f, shift=(f * 3, f), move=collapse("16", "20"))) for f in range(12)}
    assert warned(run(clip(n=12, change=every), R10)) == []            # documented limit: looks like the norm


def test_dms010_6_not_enough_frames():
    res = run(clip(n=3), R10)
    assert set(outcomes(res, R10).values()) == {"NOT_EVALUABLE"}


def test_dms010_7_frames_far_apart_in_time():
    sparse = list(range(0, 60, 5))
    shapes = [face(frame=f, shift=(i * 3, i)) for i, f in enumerate(sparse)]
    shapes[5] = face(frame=25, shift=(15, 5), move=collapse("16", "20"))
    res = run(job(*shapes, frames=sparse), R10)
    assert res.violations == [] and set(outcomes(res, R10).values()) == {"NOT_EVALUABLE"}
    assert "không giả định" in message(res, R10, 25)


# ---------------------------------------------------------------- DMS-010 (B) shape of the 8 points

def drag(label, name, dx, dy):
    """Move one point of one eye (image px), after the face is built."""
    def change(shapes):
        p = next(s for s in shapes if s.label == label).point(name)
        p.x, p.y = p.x + dx, p.y + dy
        return shapes
    return change


def shape_warning(res, frame, label=LEFT):
    vs = [v for v in only(res, R10, label) if v.frame == frame]
    return vs[0] if vs else None


def test_dms010_4_corner_14_pulled_inwards_with_the_lid_pairs_unchanged():
    res = run(clip(n=12, change={5: drag(LEFT, "14", 12, 0)}), R10)
    v = shape_warning(res, 5)
    assert v and v.point_names == ["14"] and v.measures["shape_suspect"] == "14"
    assert v.measures["opening_check"] == "pass"             # the three pairs did not tell anything
    assert "nghi điểm 14 (đuôi mắt)" in v.message and "frame 3, 4, 6, 7" in v.message
    assert [x.frame for x in only(res, R10)] == [5]          # only that frame, only that eye


def test_dms010_5_corner_18_pulled_inwards():
    v = shape_warning(run(clip(n=12, change={5: drag(LEFT, "18", -12, 0)}), R10), 5)
    assert v and v.measures["shape_suspect"] == "18"


def test_dms010_6_corners_22_and_26_misplaced():
    v = shape_warning(run(clip(n=12, change={5: drag(RIGHT, "22", 0, -12)}), R10), 5, RIGHT)
    assert v and v.measures["shape_suspect"] == "22"
    v = shape_warning(run(clip(n=12, change={5: drag(RIGHT, "26", 14, 0)}), R10), 5, RIGHT)
    assert v and v.measures["shape_suspect"] == "26"


def test_dms010_7_8_one_upper_or_lower_lid_point_dragged_along_the_lid():
    v = shape_warning(run(clip(n=12, change={5: drag(LEFT, "16", 12, 0)}), R10), 5)
    assert v and v.measures["shape_suspect"] == "16"
    v = shape_warning(run(clip(n=12, change={5: drag(LEFT, "20", -10, 0)}), R10), 5)
    assert v and v.measures["shape_suspect"] == "20"


def test_dms010_small_change_is_not_enough_evidence():
    res = run(clip(n=12, change={5: drag(LEFT, "14", 4, 0)}), R10)      # 4 px: within the natural spread
    assert only(res, R10) == [] and status(res, R10, 5) == "PASS"


def test_dms010_9_10_whole_eye_moved_or_growing_keeps_its_shape():
    assert only(run(clip(n=12, change={5: transform_eye(LEFT, shift=(0, 14))}), R10), R10) == []
    assert only(run(clip(n=12, change={5: transform_eye(LEFT, shift=(-18, 6))}), R10), R10) == []
    from tests.test_dms_eyebrow import CENTRE
    closer = {lb: {n: (CENTRE[0] + (x - CENTRE[0]) * 1.25, CENTRE[1] + (y - CENTRE[1]) * 1.25)
                   for n, (x, y) in pts.items()} for lb, pts in LAYOUT.items()}
    approaching = job(*[face(frame=f, shift=(3 * f, f), layout=closer if f >= 6 else None) for f in range(12)])
    assert only(run(approaching, R10), R10) == []


def test_dms010_14_several_frames_in_a_row():
    bad = {f: drag(LEFT, "14", 12, 0) for f in (4, 5, 6)}
    assert sorted(v.frame for v in only(run(clip(n=14, change=bad), R10), R10)) == [4, 5, 6]


def test_dms010_15_same_shape_mistake_on_every_frame():
    every = {f: drag(LEFT, "14", 12, 0) for f in range(12)}
    assert only(run(clip(n=12, change=every), R10), R10) == []       # documented limit: looks like the norm


def test_dms010_17_missing_point_leaves_the_shape_unjudged():
    res = run(clip(n=12, occluded=("21",)), R10)                      # a lid pair is incomplete
    assert set(outcomes(res, R10, LEFT).values()) == {"NOT_EVALUABLE"}
    res = run(clip(n=12, occluded=("26",)), R10)                      # a corner hidden
    assert set(outcomes(res, R10, RIGHT).values()) == {"NOT_EVALUABLE"}


def test_dms010_leaves_a_corner_outside_the_eye_to_dms007():
    res = run(clip(n=12, change={5: drag(LEFT, "14", 30, -1)}), R7, R10)     # 14 pushed past 15 / 19
    assert {(v.rule_id, v.frame) for v in res.violations} == {(R7, 5)}
    assert "xem DMS-007" in message(res, R10, 5)


# ================================================================ DMS-011 eye placement

def shift_parts(*labels, dx=0.0, dy=0.0):
    def change(shapes):
        for s in shapes:
            if s.label in labels:
                for p in s.points:
                    p.x, p.y = p.x + dx, p.y + dy
        return shapes
    return change


def with_box(shapes):
    """A face box around the person (Job 93 has none; the 8-label layout allows one)."""
    from qc.model import Shape
    f = shapes[0].frame
    xs = [p.x for s in shapes for p in s.points]
    ys = [p.y for s in shapes for p in s.points]
    return shapes + [Shape(f"box@{f}", f, "face", "rectangle", [min(xs) - 25, min(ys) - 30, max(xs) + 25, max(ys) + 60])]


def test_dms011_1_normal_eyes_pass():
    res = run(clip(n=12), R11)
    assert only(res, R11) == [] and set(outcomes(res, R11).values()) == {"PASS"}


def test_dms011_2_whole_left_eye_moved_down():
    res = run(clip(n=12, change={5: transform_eye(LEFT, shift=(0, 14))}), R11)
    [v] = only(res, R11)
    assert (v.frame, v.label, v.measures["confidence"]) == (5, LEFT, "cao") and "dy" in v.measures["measures"]
    assert "lệch dọc" in v.message and "mắt kia vẫn đúng chỗ" in v.message and v.point_names == ["14", "18"]
    assert status(res, R11, 5, RIGHT) == "PASS"


def test_dms011_3_whole_right_eye_moved_sideways():
    [v] = only(run(clip(n=12, change={5: transform_eye(RIGHT, shift=(20, 0))}), R11), R11)
    assert (v.frame, v.label) == (5, RIGHT) and "dx" in v.measures["measures"] and "lệch ngang" in v.message


def test_dms011_size_alone_is_not_a_warning():
    """Eye width is only a reference value in DMS-011 (no warning just because it differs)."""
    res = run(clip(n=12, change={5: transform_eye(LEFT, scale=1.4)}), R11)
    assert only(res, R11) == [] and status(res, R11, 5) == "PASS"
    assert next(p for p in res.passed if p["frame"] == 5 and p["label"] == LEFT)["measures"][
        "width_vs_typical_info"] > 1.3


def test_dms011_3b_a_wrong_eye_does_not_make_the_other_one_look_wrong():
    """Job 93 frame 3: right eye moved 34 px outwards; the untouched left eye used to be reported too."""
    for shift in ((34, 0), (0, 25), (-30, 10)):
        res = run(clip(n=12, change={5: transform_eye(RIGHT, shift=shift)}), R11)
        assert [(v.frame, v.label) for v in only(res, R11)] == [(5, RIGHT)], shift
        assert status(res, R11, 5, LEFT) == "PASS", shift


def test_dms011_4_eyes_differ_naturally_when_the_head_turns():
    turning = job(*[face(frame=f, shift=(3 * f, 0), yaw=1 - 0.03 * f) for f in range(12)])
    assert only(run(turning, R11), R11) == []
    turned = job(*[face(frame=f, shift=(3 * f, 0), yaw=0.75) for f in range(12)])     # far eye smaller everywhere
    assert only(run(turned, R11), R11) == []


def test_dms011_both_eyes_moving_with_the_head():
    moving = job(*[face(frame=f, rotate=4 * f, shift=(9 * f, 5 * f)) for f in range(12)])
    res = run(moving, R11)
    assert only(res, R11) == [] and set(outcomes(res, R11).values()) == {"PASS"}


def test_dms011_wrong_eyebrow_does_not_blame_the_eyes():
    res = run(clip(n=12, change={5: shift_parts("long_may_trai", dy=-20)}), R11)
    assert only(res, R11) == [] and {status(res, R11, 5, lb) for lb in (LEFT, RIGHT)} == {"PASS"}
    # eyebrows AND nose drawn off together: both eyes look shifted the same way, the eyes are fine
    # with each other -> which side is wrong cannot be told: not evaluable, no warning
    res = run(clip(n=12, change={5: shift_parts("long_may_trai", "long_may_phai", "song_mui", dy=-18)}), R11)
    assert only(res, R11) == [] and {status(res, R11, 5, lb) for lb in (LEFT, RIGHT)} == {"NOT_EVALUABLE"}
    assert "không khẳng định mắt nào sai" in message(res, R11, 5)


def test_dms011_one_eye_or_one_eyebrow_missing():
    res = run(clip(n=12, drop=("mat_phai",), change={5: transform_eye(LEFT, shift=(0, 14))}), R11)
    [v] = only(res, R11)                                  # no other eye to compare with: lower confidence
    assert (v.frame, v.label, v.measures["confidence"]) == (5, LEFT, "trung bình")
    assert "không có mắt kia để đối chiếu" in v.message
    res = run(clip(n=12, drop=("long_may_phai",)), R11)    # one eyebrow + nose are enough
    assert set(outcomes(res, R11).values()) == {"PASS"}


def test_dms011_face_box():
    res = run(clip(n=12, change={f: with_box for f in range(12)}), R11)
    assert only(res, R11) == [] and res.passed[0]["measures"]["box_position"]
    bad = {f: with_box for f in range(12)}
    bad[5] = lambda sh: transform_eye(RIGHT, shift=(120, 0))(with_box(sh))     # box drawn first, then the eye moved out
    [v] = only(run(clip(n=12, change=bad), R11), R11)
    assert (v.frame, v.label) == (5, RIGHT) and "ngoài box face" in v.message


def test_dms011_5_occluded_eye():
    res = run(clip(n=12, occluded=("26",)), R11)
    assert {o for (f, lb), o in outcomes(res, R11).items() if lb == RIGHT} == {"NOT_EVALUABLE"}
    res = run(clip(n=12, occluded=("24", "28")), R11)                     # lids hidden, corners seen: still judged
    assert {o for (f, lb), o in outcomes(res, R11).items() if lb == RIGHT} == {"PASS"}


def test_dms011_6_eyes_swapped_left_right():
    res = run(clip(n=12, change={5: swap_eyes}), R11, "DMS_002_EYEBROW_SIDE_SWAP")
    [v] = res.violations                                          # reported once, by DMS-011, not by DMS-002
    assert (v.rule_id, v.frame, v.label, v.title) == (R11, 5, LEFT, "Mắt trái/phải bị gán đổi bên")
    assert "mat_trai đang nằm cùng phía với long_may_phai" in v.message and "lông mày khớp" in v.message
    assert status(res, R11, 5, RIGHT) == "NOT_EVALUABLE"          # same problem, reported once on mat_trai
    from tests.test_dms_eyebrow import swap_both
    res = run(clip(n=12, change={5: swap_both}), R11, "DMS_002_EYEBROW_SIDE_SWAP")
    assert sorted((v.rule_id, v.label) for v in res.violations) == [
        ("DMS_002_EYEBROW_SIDE_SWAP", "long_may_trai"), (R11, LEFT)]   # each rule its own part
    from tests.test_dms_eyebrow import swap_labels
    res = run(clip(n=12, change={5: swap_labels}), R11)                # only the eyebrows: eyes not judged here
    assert only(res, R11) == [] and "DMS-002" in message(res, R11, 5)


def test_dms011_7_without_eyebrows_or_nose():
    res = run(clip(n=12, drop=("long_may_trai", "long_may_phai", "song_mui")), R11)
    assert set(outcomes(res, R11).values()) == {"NOT_EVALUABLE"}
    assert "thiếu cả lông mày lẫn sống mũi" in message(res, R11, 3)
    res = run(clip(n=12, drop=("song_mui",)), R11)                         # eyebrows are enough
    assert set(outcomes(res, R11).values()) == {"PASS"}


def test_dms011_8_several_people_are_never_mixed():
    shapes = []
    for f in range(12):
        shapes += face(frame=f, shift=(3 * f, f), group=1, tag="a")
        b = face(frame=f, shift=(3 * f + 420, f + 30), group=2, tag="b")
        shapes += transform_eye(LEFT, shift=(0, 16))(b) if f == 5 else b
    j = job(shapes)
    res = run(j, R11)
    [v] = only(res, R11)
    assert (v.frame, v.shape_uid) == (5, "bmat_trai@5")
    # the cached features stay per person and per frame
    a5, b5 = sorted(dms_face.faces(j)[5].faces, key=lambda fc: fc.key)
    fa, fb = dms_face.eye_features(j, a5, LEFT), dms_face.eye_features(j, b5, LEFT)
    assert fa is not fb and fa["centre"][0] < 600 < fb["centre"][0]
    assert dms_face.eye_features(j, dms_face.faces(j)[6].faces[0], LEFT) is not fa


# ================================================================ DMS-010 and DMS-011 do not overlap

def pair_rules(change, n=12, **kw):
    res = run(clip(n=n, change=change, **kw), R10, R11)
    return sorted({(v.rule_id, v.frame, v.label) for v in res.violations})


def test_split_one_lid_pair_is_dms010_only():
    collapsed = {5: lambda sh: face(frame=5, shift=(15, 5), move=collapse("16", "20"))}
    assert pair_rules(collapsed) == [(R10, 5, LEFT)]


def test_split_whole_eye_moved_is_dms011_only():
    assert pair_rules({5: transform_eye(LEFT, shift=(0, 14))}) == [(R11, 5, LEFT)]      # down, same shape
    assert pair_rules({5: transform_eye(RIGHT, shift=(20, 0))}) == [(R11, 5, RIGHT)]    # sideways, same shape


def test_split_blink_and_head_turn_are_neither():
    assert pair_rules({5: lambda sh: face(frame=5, shift=(15, 5), move=blink(0.1))}) == []
    turning = job(*[face(frame=f, rotate=3 * f, shift=(4 * f, 0), yaw=1 - 0.03 * f) for f in range(12)])
    assert run(turning, R10, R11).violations == []


# ================================================================ regression: the earlier DMS rules

def test_all_dms_rules_together_on_a_clean_clip():
    rids = ["DMS_001_EYEBROW_ORDER", "DMS_002_EYEBROW_SIDE_SWAP", "DMS_003_EYEBROW_SHAPE", "DMS_004_NOSE_STRAIGHT",
            "DMS_005_NOSE_SPACING", "DMS_006_NOSE_ORDER", R7, R8, R9, R10, R11]
    res = run(clip(n=12), *rids)
    assert res.violations == [] and res.rule_errors == [] and res.rules_run == rids


def test_eye_errors_do_not_change_the_eyebrow_and_nose_rules():
    old = ["DMS_001_EYEBROW_ORDER", "DMS_002_EYEBROW_SIDE_SWAP", "DMS_003_EYEBROW_SHAPE", "DMS_004_NOSE_STRAIGHT",
           "DMS_005_NOSE_SPACING", "DMS_006_NOSE_ORDER"]
    j = clip(n=12, change={5: transform_eye(LEFT, scale=1.4), 7: lambda sh: face(frame=7, shift=(21, 7),
                                                                                  move={"18": (494, 650)})})
    alone = run(j, *old)
    j2 = clip(n=12, change={5: transform_eye(LEFT, scale=1.4), 7: lambda sh: face(frame=7, shift=(21, 7),
                                                                                   move={"18": (494, 650)})})
    together = run(j2, *old, R7, R8, R9, R10, R11)
    assert [(v.rule_id, v.frame, v.message) for v in alone.violations] == \
        [(v.rule_id, v.frame, v.message) for v in together.violations if v.rule_id in old]
