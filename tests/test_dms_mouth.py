"""DMS-012 ... DMS-016, DMS-026 (mouth: moi_ngoai 30-41, moi_trong 42-49) and the shared mouth features.

The face is the job 93 frame 0 layout (test_dms_eyebrow.py) plus a mouth under the nose: outer lip 30
left corner, 31-35 upper, 36 right corner, 37-41 lower (right -> left); inner lip 42 / 46 corners, 43-45
upper, 47-49 lower left -> right, slightly open (about 11 px). Moves of 10-25 px are test values only.
"""

from qc import dms_face
from tests.test_dms_eyebrow import LAYOUT, clip, face, job, outcomes, run

R12, R13, R14, R15, R16, R26 = ("DMS_012_MOUTH_CORNERS", "DMS_013_LIP_CONTOUR", "DMS_014_MOUTH_CLOSED_PAIRS",
                                "DMS_015_LIP_CORRESPONDENCE", "DMS_016_MOUTH_SHAPE", "DMS_026_MOUTH_IMAGE_STATE")
OUT, INN = "moi_ngoai", "moi_trong"
LIPS = {
    OUT: {"30": (505, 800), "31": (522, 787), "32": (545, 780), "33": (569, 786), "34": (593, 780), "35": (616, 787),
          "36": (633, 800), "37": (616, 815), "38": (593, 823), "39": (569, 825), "40": (545, 823), "41": (522, 815)},
    INN: {"42": (515, 800), "43": (540, 795), "44": (569, 796), "45": (598, 795), "46": (623, 800),
          "47": (540, 806), "48": (569, 808), "49": (598, 806)},
}
FULL = {**LAYOUT, **LIPS}
CLOSED = {**FULL, INN: {**LIPS[INN], "47": LIPS[INN]["43"], "48": LIPS[INN]["44"], "49": LIPS[INN]["45"]}}


def mouth(**kw):
    return face(layout=kw.pop("layout", FULL), **kw)


def mclip(n=12, **kw):
    kw.setdefault("layout", FULL)
    return clip(n=n, **kw)


def drag(label, name, dx, dy):
    def change(shapes):
        p = next(s for s in shapes if s.label == label).point(name)
        p.x, p.y = p.x + dx, p.y + dy
        return shapes
    return change


def put(label, **pos):
    """put(OUT, p30=(x, y)): set points (layout coordinates are not rotated: use on unrotated faces)."""
    def change(shapes):
        s = next(x for x in shapes if x.label == label)
        for k, (x, y) in pos.items():
            p = s.point(k[1:])
            p.x, p.y = x, y
        return shapes
    return change


def swap(label, a, b):
    def change(shapes):
        s = next(x for x in shapes if x.label == label)
        pa, pb = s.point(a), s.point(b)
        pa.x, pa.y, pb.x, pb.y = pb.x, pb.y, pa.x, pa.y
        return shapes
    return change


def only(res, rid, label=None):
    return [v for v in res.violations if v.rule_id == rid and (label is None or v.label == label)]


def status(res, rid, frame, label):
    return outcomes(res, rid).get((frame, label))


def message(res, rid, frame, label):
    for group in (res.passed, res.not_evaluable):
        for x in group:
            if x["rule_id"] == rid and x["frame"] == frame and x["label"] == label:
                return x["message"]
    return next(v.message for v in res.violations if v.rule_id == rid and v.frame == frame and v.label == label)


# ================================================================ shared mouth features

def test_mouth_layout_and_features():
    assert dms_face.mouth_ring(OUT) == [str(i) for i in range(30, 42)]
    assert dms_face.mouth_ring(INN) == ["42", "43", "44", "45", "46", "49", "48", "47"]
    assert dms_face.INNER_LIP_PAIRS == (("43", "47"), ("44", "48"), ("45", "49"))
    j = job(mouth())
    fc = dms_face.faces(j)[0].faces[0]
    mf = dms_face.mouth_features(j, fc)
    assert mf["ok"] and mf["axis_from"].startswith("hướng mặt") and mf["axis"][0] > 0.9      # image-right
    inner = mf["parts"][INN]
    assert inner["corners"]["ok"] and inner["role"] == "ok" and inner["order_ok"] and inner["contour_ok"]
    assert all(abs(p["along"]) < 3 and p["opening"] > 5 for p in inner["pairs"].values())
    assert dms_face.mouth_features(j, fc) is mf


# ================================================================ DMS-012 corners

def test_dms012_1_corners_at_both_ends():
    res = run(job(mouth()), R12)
    assert only(res, R12) == [] and set(outcomes(res, R12).values()) == {"PASS"}


def test_dms012_2_3_outer_corner_pulled_inwards():
    [v] = only(run(job(put(OUT, p30=(530, 800))(mouth())), R12), R12)
    beyond = set(v.point_names) - {"30"}                              # 31 (upper) and 41 (lower) share that column
    assert v.label == OUT and "30" in v.point_names and beyond <= {"31", "41"} and beyond
    [v] = only(run(job(put(OUT, p36=(610, 800))(mouth())), R12), R12)
    assert "36" in v.point_names and set(v.point_names) - {"36"} <= {"35", "37"}


def test_dms012_4_inner_corner_misplaced():
    [v] = only(run(job(put(INN, p46=(590, 800))(mouth())), R12), R12)
    assert v.label == INN and "46" in v.point_names


def test_dms012_5_tilted_mouth_and_swapped_roles():
    for angle in (25, -35):
        res = run(job(mouth(rotate=angle)), R12)
        assert set(outcomes(res, R12).values()) == {"PASS"}, angle
    [v] = only(run(job(swap(OUT, "30", "36")(mouth())), R12), R12)
    assert "mép trái / phải bị đảo" in v.message


def test_dms012_6_missing_corner_or_no_face_direction():
    res = run(job(mouth(occluded=("30",))), R12)
    assert status(res, R12, 0, OUT) == "NOT_EVALUABLE" and status(res, R12, 0, INN) == "PASS"
    res = run(job(mouth(drop=("long_may_trai", "long_may_phai", "mat_trai", "mat_phai", "song_mui"))), R12)
    assert set(outcomes(res, R12).values()) == {"NOT_EVALUABLE"} and "chiều trái → phải" in message(res, R12, 0, OUT)


# ================================================================ DMS-013 contour

def test_dms013_1_valid_contours():
    res = run(job(mouth()), R13)
    assert only(res, R13) == [] and set(outcomes(res, R13).values()) == {"PASS"}


def test_dms013_2_outer_lip_crosses_itself():
    [v] = only(run(job(swap(OUT, "32", "40")(mouth())), R13), R13)          # an upper and a lower point swapped
    assert v.label == OUT and "32 nằm dưới 40" in v.message and v.measures["crossing_segments"]


def test_dms013_3_inner_lip_crosses_itself():
    [v] = only(run(job(swap(INN, "44", "48")(mouth())), R13), R13)
    assert v.label == INN and "bắt chéo" in v.message and v.measures["crossed_pairs"] == ["44-48"]


def test_dms013_4_5_upper_or_lower_points_out_of_order():
    [v] = only(run(job(swap(OUT, "32", "34")(mouth())), R13), R13)
    assert "viền trên sai thứ tự" in v.message
    # the OLD inner lip numbering (lower lip 47 on the right, 49 on the left) is caught as reversed
    [v] = only(run(job(swap(INN, "47", "49")(mouth())), R13), R13)
    assert "viền dưới sai thứ tự" in v.message and "các điểm 47, 48, 49 đi ngược chiều" in v.message


def test_dms013_6_closed_mouth_with_coinciding_points_is_valid():
    for jitter in (0.0, 0.8, 1.2):
        res = run(job(mouth(layout=CLOSED, jitter=jitter)), R13)
        assert status(res, R13, 0, INN) == "PASS", jitter
        assert "gần trùng nhau" in message(res, R13, 0, INN)


def test_dms013_7_missing_points_or_wrong_corner():
    res = run(job(mouth(occluded=("38",))), R13)
    assert status(res, R13, 0, OUT) == "NOT_EVALUABLE" and "38" in message(res, R13, 0, OUT)
    res = run(job(put(OUT, p30=(530, 800))(mouth())), R12, R13)
    assert {v.rule_id for v in res.violations} == {R12} and "DMS-012" in message(res, R13, 0, OUT)


# ================================================================ DMS-014 closed mouth

def evidence(j, frame, **e):
    j.features.setdefault(dms_face.MOUTH_STATE_EVIDENCE, {})[(frame, f"{INN}@{frame}")] = e
    return j


def test_dms014_1_closed_by_independent_source_pairs_together():
    j = evidence(job(mouth(layout=CLOSED)), 0, state="closed", source="kiểm thử", kind="attribute", reliable=True)
    assert status(run(j, R14), R14, 0, INN) == "PASS"


def test_dms014_2_closed_but_one_pair_apart():
    j = evidence(job(drag(INN, "48", 0, 10)(mouth(layout=CLOSED))), 0, state="closed", source="x", reliable=True)
    [v] = only(run(j, R14), R14)
    assert v.point_names == ["44", "48"] and "44-48 cách" in v.message


def test_dms014_3_open_mouth_is_not_concerned():
    j = evidence(job(mouth()), 0, state="open", source="x", reliable=True)
    res = run(j, R14)
    assert status(res, R14, 0, INN) == "PASS" and res.passed[0]["measures"]["applies"] is False


def test_dms014_4_no_independent_source_never_uses_the_landmarks():
    res = run(job(mouth(layout=CLOSED)), R14)          # the lips touch, but that alone proves nothing
    assert status(res, R14, 0, INN) == "NOT_EVALUABLE" and "độc lập" in message(res, R14, 0, INN)


def test_dms014_5_old_pair_numbering_is_reported():
    """Closed mouth drawn with the old numbering (lower lip 47 on the right, 49 on the left)."""
    old = {**CLOSED, INN: {**CLOSED[INN], "47": LIPS[INN]["45"], "49": LIPS[INN]["43"]}}
    j = evidence(job(mouth(layout=old)), 0, state="closed", source="x", reliable=True)
    [v] = only(run(j, R14), R14)
    assert {"43", "47", "45", "49"} <= set(v.point_names)


def test_dms014_6_occluded_pairs_and_unreliable_evidence():
    j = evidence(job(mouth(layout=CLOSED, occluded=("43", "44", "45"))), 0, state="closed", source="x", reliable=True)
    assert status(run(j, R14), R14, 0, INN) == "NOT_EVALUABLE"
    j = evidence(job(mouth(layout=CLOSED)), 0, state="closed", source="ảnh (thử)", reliable=False)
    assert "chưa đủ tin cậy" in message(run(j, R14), R14, 0, INN)


# ================================================================ DMS-015 correspondence

def test_dms015_1_pairs_correspond():
    res = run(mclip(), R15)
    assert only(res, R15) == [] and set(outcomes(res, R15).values()) == {"PASS"}


def test_dms015_2_point_47_shifted_sideways():
    [v] = only(run(mclip(change={5: drag(INN, "47", 12, 0)}), R15), R15)
    assert (v.frame, v.measures["pair"], v.measures["suspect"]) == (5, "43-47", "47")


def test_dms015_3_point_48_far_to_the_side_breaks_the_pairing():
    [v] = only(run(job(drag(INN, "48", 25, 0)(mouth())), R15), R15)        # a single frame is enough here
    assert v.measures["kind"] == "direct" and "48 nằm ngang với 45" in v.message


def test_dms015_4_point_49_shifted_sideways():
    [v] = only(run(mclip(change={5: drag(INN, "49", -12, 0)}), R15), R15)
    assert v.measures["pair"] == "45-49" and v.measures["suspect"] == "49"


def test_dms015_5_6_open_mouth_tilt_and_smile_are_normal():
    frames = []
    for f in range(12):
        lips = {**FULL, INN: {n: (x, y + (f % 4) * 4 if n in ("47", "48", "49") else y) for n, (x, y) in LIPS[INN].items()}}
        frames.append(mouth(layout=lips, frame=f, rotate=2 * f, shift=(3 * f, f)))
    res = run(job(*frames), R15)
    assert only(res, R15) == [], "opening / tilt"


def test_dms015_7_not_enough_evidence():
    res = run(job(mouth(), mouth(frame=1), mouth(frame=2)), R15)
    assert set(outcomes(res, R15).values()) == {"NOT_EVALUABLE"}
    res = run(mclip(change={5: swap(INN, "47", "49")}), R15)                  # order broken: DMS-013's
    assert only(res, R15) == [] and "DMS-013" in message(res, R15, 5, INN)


# ================================================================ DMS-016 shape

def test_dms016_1_normal_shape():
    res = run(mclip(), R16)
    assert only(res, R16) == [] and set(outcomes(res, R16).values()) == {"PASS"}


def test_dms016_2_3_outer_points_dragged():
    v = only(run(mclip(change={5: drag(OUT, "38", 0, 12)}), R16), R16)
    assert [(x.frame, x.label, x.measures["suspect"]) for x in v] == [(5, OUT, "38")]
    v = only(run(mclip(change={5: drag(OUT, "33", 0, -12)}), R16), R16)
    assert [(x.frame, x.label, x.measures["suspect"]) for x in v] == [(5, OUT, "33")]


def test_dms016_4_one_inner_point_out_of_its_lip():
    v = only(run(mclip(change={5: drag(INN, "44", 0, -9)}), R16), R16)
    assert [(x.frame, x.label, x.measures["suspect"]) for x in v] == [(5, INN, "44")]


def test_two_independent_mistakes_on_the_outer_lip_are_both_reported():
    """Job 93 Issue #186: 30 dragged up (shape: DMS-016) and 31 dragged right (pair 31-41: DMS-015) on one frame.
    Each mistake is reported once, by its own rule; 30 is no longer hidden as "affected by 31"."""
    change = {5: lambda sh: drag(OUT, "31", 16, 0)(drag(OUT, "30", 0, -10)(sh))}
    res = run(mclip(change=change), R15, R16)
    got = {(v.rule_id, v.label): v for v in res.violations if v.frame == 5}
    assert set(got) == {(R15, OUT), (R16, OUT)} and len(res.violations) == 2
    assert got[(R16, OUT)].measures["suspects"] == ["30"] and got[(R15, OUT)].measures["pair"] == "31-41"


def test_dms016_several_wrong_points_are_found_one_after_the_other():
    change = {5: lambda sh: drag(OUT, "38", 0, 12)(drag(OUT, "30", 0, -10)(sh))}
    [v] = only(run(mclip(change=change), R16), R16)
    assert sorted(v.measures["suspects"], key=int) == ["30", "38"] and "vẫn lệch sau khi bỏ điểm" in v.message


def test_dms015_outer_lip_pairs():
    res = run(mclip(), R15)
    assert set(outcomes(res, R15).values()) == {"PASS"} and {lb for _, lb in outcomes(res, R15)} == {OUT, INN}
    [v] = only(run(mclip(change={5: drag(OUT, "31", 12, 0)}), R15, R16), R15)
    assert (v.label, v.measures["pair"], v.measures["suspect"]) == (OUT, "31-41", "31")
    [v] = only(run(job(drag(OUT, "40", 26, 0)(mouth())), R15), R15)            # 40 now under 33, not 32
    assert v.measures["kind"] == "direct" and "40 nằm ngang với" in v.message


def test_dms016_sideways_inner_pair_point_is_left_to_dms015():
    res = run(mclip(change={5: drag(INN, "48", 12, 0)}), R15, R16)
    assert {(v.rule_id, v.frame) for v in res.violations} == {(R15, 5)}


def test_dms016_5_whole_mouth_moved():
    from tests.test_dms_eye import transform_eye
    res = run(mclip(change={5: transform_eye(OUT, shift=(0, 12))}), R16)     # outer lip only moved: still its shape
    assert [v for v in only(res, R16) if v.label == OUT] == []


def test_dms016_6_7_opening_talking_and_turning():
    frames = []
    for f in range(12):
        o = [0, 6, 12, 4, 9, 2, 11, 5, 0, 8, 3, 10][f]              # the mouth opens and closes while talking
        lips = {**FULL,
                OUT: {n: (x, y + o if n in ("37", "38", "39", "40", "41") else y) for n, (x, y) in LIPS[OUT].items()},
                INN: {n: (x, y + o if n in ("47", "48", "49") else y) for n, (x, y) in LIPS[INN].items()}}
        frames.append(mouth(layout=lips, frame=f, rotate=2 * f, shift=(3 * f, f), yaw=1 - 0.02 * f))
    assert only(run(job(*frames), R16), R16) == []


def test_dms016_9_several_frames_in_a_row():
    bad = {f: drag(OUT, "38", 0, 12) for f in (4, 5, 6)}
    assert sorted(v.frame for v in only(run(mclip(n=14, change=bad), R16), R16)) == [4, 5, 6]


def test_dms016_10_not_enough_frames_or_broken_contour():
    res = run(mclip(n=3), R16)
    assert set(outcomes(res, R16).values()) == {"NOT_EVALUABLE"}
    res = run(mclip(change={5: swap(OUT, "32", "40")}), R13, R16)              # crossing: DMS-013 only
    assert {(v.rule_id, v.frame) for v in res.violations} == {(R13, 5)}


def test_dms016_closed_reference_does_not_judge_the_inner_opening():
    shapes = [mouth(frame=f, layout=CLOSED if f != 5 else FULL, shift=(3 * f, f)) for f in range(12)]
    res = run(job(*shapes), R16)
    assert only(res, R16) == [] and "đang khép" in message(res, R16, 5, OUT)


# ================================================================ DMS-026 image state

def pixel(j, frame, **e):
    return evidence(j, frame, kind="pixel", source="phân tích ảnh (thử)", **e)


def test_dms026_1_2_image_agrees():
    assert status(run(pixel(job(mouth()), 0, state="open", reliable=True), R26), R26, 0, INN) == "PASS"
    assert status(run(pixel(job(mouth(layout=CLOSED)), 0, state="closed", reliable=True), R26), R26, 0, INN) == "PASS"


def test_dms026_3_image_open_but_drawn_closed():
    [v] = only(run(pixel(job(mouth(layout=CLOSED)), 0, state="open", reliable=True), R26), R26)
    assert "miệng mở" in v.message and "vẽ miệng đóng" in v.message
    res = run(pixel(job(mouth()), 0, state="closed", reliable=True), R26)       # the other way round: DMS-014's
    assert only(res, R26) == [] and "DMS-014" in message(res, R26, 0, INN)


def test_dms026_4_5_6_blurred_no_evidence_or_no_image():
    res = run(pixel(job(mouth()), 0, state="open", reliable=False, reason="ảnh mờ"), R26)
    assert status(res, R26, 0, INN) == "NOT_EVALUABLE" and "ảnh mờ" in message(res, R26, 0, INN)
    res = run(job(mouth()), R26)
    assert "chưa có bằng chứng trạng thái miệng từ ảnh" in message(res, R26, 0, INN)
    res = run(pixel(job(mouth()), 0, state=None, reliable=False, reason="không tải được ảnh từ CVAT"), R26)
    assert "không tải được ảnh" in message(res, R26, 0, INN)
    j = evidence(job(mouth(layout=CLOSED)), 0, state="open", kind="attribute", source="attr", reliable=True)
    assert status(run(j, R26), R26, 0, INN) == "NOT_EVALUABLE"                  # not image evidence


# ================================================================ regression

ALL = ["DMS_001_EYEBROW_ORDER", "DMS_002_EYEBROW_SIDE_SWAP", "DMS_003_EYEBROW_SHAPE", "DMS_004_NOSE_STRAIGHT",
       "DMS_005_NOSE_SPACING", "DMS_006_NOSE_ORDER", "DMS_007_EYE_CORNERS", "DMS_008_EYE_CONTOUR",
       "DMS_009_EYE_CLOSED_PAIRS", "DMS_010_EYELID_CONSISTENCY", "DMS_011_EYE_PLACEMENT",
       R12, R13, R14, R15, R16, R26]


def test_all_dms_rules_on_a_clean_clip_with_a_mouth():
    res = run(mclip(), *ALL)
    assert res.violations == [] and res.rule_errors == [] and res.rules_run == ALL


def test_mouth_mistakes_leave_the_other_rules_alone():
    old = ALL[:11]
    change = {5: drag(OUT, "38", 0, 12), 7: drag(INN, "48", 12, 0)}
    alone = run(mclip(change=change), *old)
    together = run(mclip(change=change), *ALL)
    assert alone.violations == [] and [v for v in together.violations if v.rule_id in old] == []
    assert {(v.rule_id, v.frame) for v in together.violations} == {(R16, 5), (R15, 7)}
