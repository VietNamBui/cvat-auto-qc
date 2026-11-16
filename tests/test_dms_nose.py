"""DMS-004, DMS-005, DMS-006 (nose bridge, label song_mui, points 10 top -> 13 bottom).

Faces come from the layout of frame 0 of CVAT job 93 (see test_dms_eyebrow.py). The rules have no
fixed threshold: they compare a face with the rest of the job and with nearby frames (robust z > 3.5,
2 px precision floor). The displacements below (8-20 px on a 73 px nose) are test values only.
"""

from qc import dms_face
from tests.test_dms_eyebrow import CENTRE, LAYOUT, clip, face, job, outcomes, run

R4, R5, R6 = "DMS_004_NOSE_STRAIGHT", "DMS_005_NOSE_SPACING", "DMS_006_NOSE_ORDER"
NOSE = "song_mui"


def nose(shapes):
    return next(s for s in shapes if s.label == NOSE)


def nudge(**moves):
    """nudge(p12=(10, 0)): move nose points by (dx, dy) px after the face is built."""
    def change(shapes):
        n = nose(shapes)
        for k, (dx, dy) in moves.items():
            p = n.point(k[1:])
            p.x, p.y = p.x + dx, p.y + dy
        return shapes
    return change


def put(**pos):
    """put(p12=("p11", 0, 1)): place a point relative to another one."""
    def change(shapes):
        n = nose(shapes)
        for k, (ref, dx, dy) in pos.items():
            r = n.point(ref[1:])
            p = n.point(k[1:])
            p.x, p.y = r.x + dx, r.y + dy
        return shapes
    return change


def every(fn, n=12):
    return {f: fn for f in range(n)}


def status(res, rid, frame):
    return outcomes(res, rid)[(frame, NOSE)]


def only(res, rid):
    return [v for v in res.violations if v.rule_id == rid]


# ================================================================ DMS-004 straight

def test_dms004_1_straight_nose_passes():
    res = run(clip(n=12), R4)
    assert only(res, R4) == [] and set(outcomes(res, R4).values()) == {"PASS"}


def test_dms004_2_point_11_off_the_line():
    [v] = only(run(clip(n=12, change={5: nudge(p11=(10, 0))}), R4), R4)
    assert (v.frame, v.measures["suspect"], v.measures["confidence"]) == (5, "11", "cao")
    assert "điểm 11 lệch 10 px" in v.message and "khỏi đường nối 10–13" in v.message


def test_dms004_3_point_12_off_the_line():
    [v] = only(run(clip(n=12, change={5: nudge(p12=(-12, 0))}), R4), R4)
    assert (v.frame, v.measures["suspect"]) == (5, "12")


def test_dms004_4_gently_curved_nose_everywhere_is_normal():
    res = run(clip(n=12, change=every(nudge(p11=(3, 0), p12=(3, 0)))), R4)
    assert only(res, R4) == [] and set(outcomes(res, R4).values()) == {"PASS"}


def test_dms004_5_wrong_end_point_is_named_as_the_cause():
    [v] = only(run(clip(n=12, change={5: nudge(p10=(14, 0))}), R4), R4)
    assert v.measures["suspect"] == "10" and "đường tham chiếu 10–13 có thể sai vì điểm 10" in v.message


def test_dms004_6_end_points_almost_together():
    res = run(clip(n=12, change={5: put(p13=("p10", 0, 2))}), R4)
    assert status(res, R4, 5) == "NOT_EVALUABLE" and "gần trùng nhau" in res.not_evaluable[0]["message"]


def test_dms004_7_missing_points():
    res = run(clip(n=12, occluded=("11", "12")), R4)
    assert set(outcomes(res, R4).values()) == {"NOT_EVALUABLE"}
    res = run(clip(n=12, occluded=("11",)), R4)                       # 3 points left: still checked
    assert set(outcomes(res, R4).values()) == {"PASS"}


# ================================================================ DMS-005 spacing

def test_dms005_1_even_spacing_passes():
    res = run(clip(n=12), R5)
    assert only(res, R5) == [] and set(outcomes(res, R5).values()) == {"PASS"}
    m = res.passed[0]["measures"]
    assert set(m["distances_px"]) == {"10-11", "11-12", "12-13"} and m["cv"] is not None


def test_dms005_2_one_segment_too_short():
    [v] = only(run(clip(n=12, change={5: nudge(p12=(0, -16))}), R5), R5)     # 12 pushed up towards 11
    assert v.frame == 5 and v.measures["suspects"] == ["12"]
    assert "quá ngắn" in v.message or "quá dài" in v.message


def test_dms005_3_one_segment_too_long():
    [v] = only(run(clip(n=12, change={5: nudge(p13=(0, 22))}), R5), R5)      # 13 placed far below
    assert v.measures["segments"][0] == "12-13" and "đoạn 12-13 quá dài" in v.message


def test_dms005_4_face_closer_to_the_camera_is_not_an_error():
    big = {lb: {n: (CENTRE[0] + (x - CENTRE[0]) * 1.3, CENTRE[1] + (y - CENTRE[1]) * 1.3) for n, (x, y) in pts.items()}
           for lb, pts in LAYOUT.items()}
    res = run(job(*[face(frame=f, layout=big if f % 2 else None) for f in range(12)]), R5)
    assert only(res, R5) == [] and set(outcomes(res, R5).values()) == {"PASS"}


def test_dms005_5_unequal_but_consistent_spacing_is_normal():
    persp = {**LAYOUT, NOSE: {"10": (569, 634), "11": (569, 652), "12": (569, 676), "13": (569, 707)}}
    res = run(job(*[face(frame=f, layout=persp) for f in range(12)]), R5)
    assert only(res, R5) == [] and set(outcomes(res, R5).values()) == {"PASS"}


def test_dms005_6_two_points_almost_together():
    [v] = only(run(clip(n=12, change={5: put(p12=("p11", 0, 1))}), R5), R5)
    assert v.frame == 5 and "11-12" in v.measures["segments"]


def test_dms005_7_missing_or_occluded_point():
    res = run(clip(n=12, occluded=("12",)), R5)
    assert set(outcomes(res, R5).values()) == {"NOT_EVALUABLE"} and "4 điểm" in res.not_evaluable[0]["message"]


def test_dms005_leaves_wrong_order_and_sideways_shifts_to_the_other_rules():
    res = run(clip(n=12, change={5: put(p11=("p12", 0, 0), p12=("p11", 0, 0))}), R5)   # 11 / 12 swapped
    assert status(res, R5, 5) == "NOT_EVALUABLE" and "DMS-006" in res.not_evaluable[0]["message"]
    res = run(clip(n=12, change={5: nudge(p12=(-14, 0))}), R4, R5)                     # sideways: DMS-004 only
    assert {v.rule_id for v in res.violations} == {R4}


# ================================================================ DMS-006 order

def swap(a, b):
    def change(shapes):
        n = nose(shapes)
        pa, pb = n.point(a), n.point(b)
        pa.x, pa.y, pb.x, pb.y = pb.x, pb.y, pa.x, pa.y
        return shapes
    return change


def reverse(shapes):
    return swap("11", "12")(swap("10", "13")(shapes))


def test_dms006_1_top_to_bottom_passes():
    res = run(job(face()), R6)
    assert status(res, R6, 0) == "PASS" and res.passed[0]["measures"]["axis"] == "tọa độ Y của ảnh"


def test_dms006_2_points_11_and_12_swapped():
    [v] = only(run(job(swap("11", "12")(face())), R6), R6)
    assert v.measures["reversed_pairs"] == ["11↔12"] and "không xác định được điểm nào trong cặp" in v.message


def test_dms006_3_points_10_and_13_swapped():
    [v] = only(run(job(swap("10", "13")(face())), R6), R6)
    assert v.measures["kind"] == "misplaced" and v.measures["suspects"] == ["10", "13"]


def test_dms006_4_whole_nose_numbered_bottom_up():
    [v] = only(run(job(reverse(face())), R6), R6)
    assert v.measures["kind"] == "reversed" and "13 → 12 → 11 → 10" in v.message


def test_dms006_5_tilted_face_still_judged():
    for angle in (30, -40, 180):
        res = run(job(face(rotate=angle)), R6)
        assert status(res, R6, 0) == "PASS" and "trục dọc của khuôn mặt" in res.passed[0]["measures"]["axis"], angle
        assert only(run(job(reverse(face(rotate=angle))), R6), R6), angle


def test_dms006_6_no_independent_direction_is_not_evaluable():
    alone = face(drop=("long_may_trai", "long_may_phai", "mat_trai", "mat_phai"))
    res = run(job(alone), R6)
    assert status(res, R6, 0) == "NOT_EVALUABLE" and "độc lập" in res.not_evaluable[0]["message"]
    flat = {**LAYOUT, NOSE: {"10": (540, 660), "11": (560, 661), "12": (580, 660), "13": (600, 661)}}
    res = run(job(face(layout=flat)), R6)                                 # nose across the face: head turned away
    assert status(res, R6, 0) == "NOT_EVALUABLE" and "vuông góc" in res.not_evaluable[0]["message"]


def test_dms006_7_nearly_equal_positions_are_not_forced():
    res = run(job(put(p12=("p11", 0, 1))(face(jitter=0.0))), R6)
    assert status(res, R6, 0) == "PASS" and res.passed[0]["measures"]["about_equal"] == ["11~12"]


def test_dms006_8_missing_points():
    res = run(job(face(occluded=("10", "11"))), R6)
    assert status(res, R6, 0) == "NOT_EVALUABLE"


# ================================================================ several frames

def test_temporal_1_one_bad_frame_among_good_ones():
    res = run(clip(n=12, change={5: nudge(p12=(-12, 0)), 7: reverse}), R4, R6)
    [v4] = only(res, R4)
    assert v4.frame == 5 and v4.measures["confidence"] == "cao" and v4.measures["neighbour_frames"] == [3, 4, 6, 7]
    assert {f for (f, _), o in outcomes(res, R4).items() if o != "PASS"} == {5}
    [v6] = only(res, R6)
    assert v6.frame == 7 and "thay đổi đột ngột" in v6.message


def test_temporal_2_several_frames_in_a_row():
    res = run(clip(n=12, change={f: nudge(p12=(-12, 0)) for f in (4, 5, 6)}), R4)
    assert sorted(v.frame for v in only(res, R4)) == [4, 5, 6]


def test_temporal_3_same_mistake_on_every_frame():
    res = run(clip(n=12, change=every(reverse)), R6)
    assert sorted(v.frame for v in only(res, R6)) == list(range(12))     # the convention, not the majority
    res = run(clip(n=12, change=every(nudge(p12=(-12, 0)))), R4)
    assert only(res, R4) == []          # documented limit: a shape repeated on every frame looks normal


def test_temporal_4_head_turning_moves_points_naturally():
    res = run(job(*[face(frame=f, rotate=3 * f, shift=(4 * f, 0), yaw=1 - 0.03 * f) for f in range(12)]), R4, R5, R6)
    assert res.violations == []


def test_temporal_5_without_close_frames():
    sparse = list(range(0, 60, 5))
    shapes = [face(frame=f, shift=(i * 3, i)) for i, f in enumerate(sparse)]
    nudge(p12=(-12, 0))(shapes[5])
    res = run(job(*shapes, frames=sparse), R4)
    [v] = only(res, R4)
    assert v.frame == 25 and v.measures["confidence"] == "trung bình" and "không có đủ frame lân cận" in v.message
    res = run(job(face()), R4, R5)                                       # one frame: nothing to compare with
    assert set(outcomes(res, R4).values()) | set(outcomes(res, R5).values()) == {"NOT_EVALUABLE"}


def test_shared_nose_features_are_computed_once():
    j = clip(n=3)
    face0 = dms_face.faces(j)[0].faces[0]
    assert dms_face.nose_features(j, face0) is dms_face.nose_features(j, face0)
