"""DMS facial landmarks: the label layout and the features shared by the DMS rules.

Label layout (CVAT project, 8 labels; sublabel name = DMS landmark id):

    face            rectangle   no keypoint
    long_may_trai   skeleton    0-4    (0 outer end -> 4 inner end)
    long_may_phai   skeleton    5-9    (5 inner end -> 9 outer end)
    song_mui        skeleton    10-13
    mat_trai        skeleton    14-21  (14 outer corner, 18 inner corner)
    mat_phai        skeleton    22-29  (22 inner corner, 26 outer corner)
    moi_ngoai       skeleton    30-41  (30 left corner, 31-35 upper, 36 right corner, 37-41 lower)
    moi_trong       skeleton    42-49  (42 / 46 corners, 43-45 upper, 47-49 lower left -> right)

"trai" / "phai" follow the DMS convention, whatever the image side: the face axis goes from the
`mat_trai` eye to the `mat_phai` eye, and ids 0 -> 9 run along it.

Features (computed once per job, cached in JobData.features, shared by every DMS rule):
- faces(job): per frame, the skeletons (and face box) grouped by person. CVAT group first when it
  is consistent, then "one person on the frame", then the face box containing the skeleton;
  a skeleton that cannot be placed is listed in `unassigned` with the reason (-> NOT_EVALUABLE).
- face_axis(face): direction of the face from its eyes (or eyebrows), with its source.
- neighbours(job, face): the same person on nearby frames (temporal comparisons).
- side_verdict(job, face): are the left / right labels of eyebrows and eyes consistent (DMS-002),
  and lr_problem(job, face): the reason the other eyebrow rules must leave a face to DMS-002.
- face_down(face): the face's "down" direction, independent of left / right labels (DMS-001, 006).
- nose_features(job, face): measures of the nose bridge (DMS-004, 005, 006); outlier_scores /
  outlier_verdict: the shared "unusual for the job / for nearby frames" scoring (DMS-004, 005, 011).
- eye_features(job, face, label): measures of one eye (DMS-007 ... 011): points by id, eye axis (PCA),
  corners at the ends, inner / outer corner against the face midline, lid pair distances and openings.
  eye_state(job, face, label): independent evidence of open / closed eye (DMS-009), never the landmarks.
  typical_face(job): the median face of the job after alignment (DMS-011).
- mouth_features(job, face): measures of both lips (DMS-012 ... 016): axis, corners at the ends, left /
  right roles against the face, order of the lip chains, inner lip pairs; mouth_state: independent
  evidence of open / closed mouth (DMS-014, 026), never the landmarks.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from qc.algorithms.angle_vector import AngleVectorMixin
from qc.algorithms.convex_hull_extremum import ConvexHullExtremumMixin
from qc.algorithms.geometric_registration import GeometricRegistrationMixin
from qc.algorithms.geometry_topology import GeometryTopologyMixin
from qc.algorithms.object_matching import ObjectMatchingMixin
from qc.algorithms.point_in_polygon import PointInPolygonMixin
from qc.algorithms.point_line_distance import PointLineDistanceMixin
from qc.algorithms.polygon_validity import PolygonValidityMixin
from qc.algorithms.statistical_outlier import StatisticalOutlierMixin
from qc.geometry import XY, distance
from qc.model import JobData, Shape

FACE_BOX = "face"
EYEBROW_LEFT, EYEBROW_RIGHT = "long_may_trai", "long_may_phai"
EYE_LEFT, EYE_RIGHT = "mat_trai", "mat_phai"
NOSE = "song_mui"
LIP_OUTER, LIP_INNER = "moi_ngoai", "moi_trong"

PART_POINTS: dict[str, tuple[str, ...]] = {
    EYEBROW_LEFT: tuple(str(i) for i in range(0, 5)),
    EYEBROW_RIGHT: tuple(str(i) for i in range(5, 10)),
    NOSE: tuple(str(i) for i in range(10, 14)),
    EYE_LEFT: tuple(str(i) for i in range(14, 22)),
    EYE_RIGHT: tuple(str(i) for i in range(22, 30)),
    LIP_OUTER: tuple(str(i) for i in range(30, 42)),
    LIP_INNER: tuple(str(i) for i in range(42, 50)),
}
SKELETONS = tuple(PART_POINTS)
SAME_SIDE_EYE = {EYEBROW_LEFT: EYE_LEFT, EYEBROW_RIGHT: EYE_RIGHT}
MIN_PART_POINTS = 3          # visible points needed to use a part as a reference (centroid)
BOX_SHARE = 0.5              # a skeleton belongs to the face box holding more than half of its points


@dataclass
class Face:
    """The DMS parts of one person on one frame."""

    frame: int
    key: str                                  # e.g. "group 3", "single", "box s41"
    parts: dict[str, Shape] = field(default_factory=dict)
    box: Shape | None = None
    how: str = "single"                       # group | single | box

    def centre(self, label: str, min_points: int = MIN_PART_POINTS) -> XY | None:
        """Centroid of the visible (not outside) points of a part, None when too few points."""
        s = self.parts.get(label)
        if s is None:
            return None
        pts = [(p.x, p.y) for p in s.points if not p.outside]
        if len(pts) < min_points:
            return None
        return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)

    def anchor(self) -> XY | None:
        """Centre of the whole face (all visible points of all parts), for matching across frames."""
        pts = [(p.x, p.y) for s in self.parts.values() for p in s.points if not p.outside]
        if not pts:
            return None
        return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)

    def scale(self) -> float | None:
        """Distance between the two eyes (else the two eyebrows): the size of this face in px."""
        for a, b in ((EYE_LEFT, EYE_RIGHT), (EYEBROW_LEFT, EYEBROW_RIGHT)):
            ca, cb = self.centre(a), self.centre(b)
            if ca and cb and distance(ca, cb) > 0:
                return distance(ca, cb)
        return None


@dataclass
class FrameFaces:
    faces: list[Face] = field(default_factory=list)
    unassigned: list[tuple[Shape, str]] = field(default_factory=list)   # skeleton + why it has no person


def _single_per_label(shapes: list[Shape]) -> bool:
    return all(c == 1 for c in Counter(s.label for s in shapes).values())


def _group_frame(frame: int, shapes: list[Shape]) -> FrameFaces:
    out = FrameFaces()
    rest: list[Shape] = []
    by_group: dict[int, list[Shape]] = defaultdict(list)
    for s in shapes:
        (by_group[s.group] if s.group else rest).append(s)
    # 1. CVAT groups, when each group holds at most one shape per label
    for g, members in sorted(by_group.items()):
        if _single_per_label(members):
            out.faces.append(Face(frame, f"group {g}", {s.label: s for s in members if s.label != FACE_BOX},
                                  next((s for s in members if s.label == FACE_BOX), None), "group"))
        else:
            out.unassigned += [(s, f"group {g} có hai đối tượng cùng label") for s in members if s.label != FACE_BOX]
    if not rest:
        return out
    boxes = [s for s in rest if s.label == FACE_BOX]
    skeletons = [s for s in rest if s.label != FACE_BOX]
    # 2. only one person on the frame: at most one shape per label, no other person found by group
    if not out.faces and len(boxes) <= 1 and _single_per_label(skeletons):
        out.faces.append(Face(frame, "single", {s.label: s for s in skeletons}, boxes[0] if boxes else None, "single"))
        return out
    # 3. face boxes: the box holding most of the skeleton's points
    if boxes:
        members: dict[str, list[Shape]] = defaultdict(list)
        for s in skeletons:
            pts = [(p.x, p.y) for p in s.points if not p.outside]
            shares = sorted(((sum(PointInPolygonMixin.inside_rect(p, b.bbox()) for p in pts) / len(pts), b.uid)
                             for b in boxes), reverse=True) if pts else []
            if not shares or shares[0][0] <= BOX_SHARE or (len(shares) > 1 and shares[1][0] == shares[0][0]):
                out.unassigned.append((s, "không nằm rõ trong một box face nào"))
            else:
                members[shares[0][1]].append(s)
        for b in boxes:
            m = members.get(b.uid, [])
            if not _single_per_label(m):
                out.unassigned += [(s, f"box face {b.uid} chứa hai skeleton cùng label") for s in m]
            elif m:
                out.faces.append(Face(frame, f"box {b.uid}", {s.label: s for s in m}, b, "box"))
        return out
    # 4. several persons, no group, no face box: cannot tell whose part is whose
    out.unassigned += [(s, "nhiều người trên frame, không có group hay box face để ghép skeleton với người")
                       for s in skeletons]
    return out


def faces(job: JobData) -> dict[int, FrameFaces]:
    """Faces of every frame (cached on the job)."""
    cached = job.features.get("dms_faces")
    if cached is not None:
        return cached
    per_frame: dict[int, list[Shape]] = defaultdict(list)
    for s in job.shapes:
        if not s.outside and (s.label in PART_POINTS or (s.label == FACE_BOX and s.type == "rectangle")):
            per_frame[s.frame].append(s)
    result = {f: _group_frame(f, shapes) for f, shapes in sorted(per_frame.items())}
    job.features["dms_faces"] = result
    return result


def sides_conflict(face: Face) -> bool:
    """True when the eyes and the eyebrows say opposite things about left / right (see DMS-002)."""
    if any(face.centre(lb) is None for lb in (EYE_LEFT, EYE_RIGHT, EYEBROW_LEFT, EYEBROW_RIGHT)):
        return False
    axis, _ = face_axis(face)
    return axis is None


def face_axis(face: Face) -> tuple[XY | None, str]:
    """Unit vector from the DMS-left side to the DMS-right side of the face, and where it comes from.

    Eyes first (mat_trai -> mat_phai), else eyebrows. When both exist they must agree; if they
    point opposite ways the left / right labels are inconsistent: no reliable axis (None)."""
    def unit(a, b):
        ca, cb = face.centre(a), face.centre(b)
        if not ca or not cb or distance(ca, cb) == 0:
            return None
        d = distance(ca, cb)
        return (cb[0] - ca[0]) / d, (cb[1] - ca[1]) / d

    eyes, brows = unit(EYE_LEFT, EYE_RIGHT), unit(EYEBROW_LEFT, EYEBROW_RIGHT)
    if eyes and brows and eyes[0] * brows[0] + eyes[1] * brows[1] <= 0:
        return None, "trục mắt và trục lông mày ngược chiều nhau (trái/phải không nhất quán)"
    if eyes:
        return eyes, "trục hai mắt"
    if brows:
        return brows, "trục hai lông mày"
    return None, "thiếu cả cặp mắt lẫn cặp lông mày để xác định trục mặt"


def neighbours(job: JobData, face: Face, window: int) -> list[Face]:
    """The same person on the frames at most `window` frames away (nearest first).

    Frames with one face each are linked directly. With several faces, they are paired by the
    Hungarian algorithm on the distance between face centres, refusing pairs farther apart than
    the face size; a face that cannot be paired has no neighbour there."""
    all_faces = faces(job)
    mine = all_faces.get(face.frame, FrameFaces()).faces
    out = []
    for step in range(1, window + 1):
        for f in (face.frame - step, face.frame + step):
            other = all_faces.get(f)
            if other is None or not other.faces:
                continue
            if len(mine) == 1 and len(other.faces) == 1:
                out.append(other.faces[0])
                continue
            a = [x.anchor() for x in mine]
            b = [y.anchor() for y in other.faces]
            scale = face.scale()
            if scale is None or any(p is None for p in a + b):
                continue
            cost = ObjectMatchingMixin.cost_matrix(a, b, distance)
            pairs, _, _ = ObjectMatchingMixin.match(cost, max_cost=scale)
            i = mine.index(face)
            out += [other.faces[j] for r, j in pairs if r == i]
    return out


# ---------------------------------------------------------------- left / right of eyebrows and eyes
# (inner end, outer end) of each part: the inner end is the one next to the nose
ENDS = {EYEBROW_LEFT: ("4", "0"), EYEBROW_RIGHT: ("5", "9"), EYE_LEFT: ("18", "14"), EYE_RIGHT: ("22", "26")}
SIDE_PARTS = (EYEBROW_LEFT, EYEBROW_RIGHT, EYE_LEFT, EYE_RIGHT)
# Provisional (to calibrate): a part must sit at least 10 % of the eye distance away from the face
# midline to say which side it is on (strong head turns bring the far parts close to it).
SIDE_MIN_OFFSET = 0.1
SIDE_REF_WINDOW = 5      # frames before / after searched for reference frames of the same person
SIDE_MAX_REFS = 4        # nearest reliable frames used
SIDE_MIN_REFS = 2
SWAPS = ("brows_swapped", "eyes_swapped", "both_swapped")


def _midline(face: Face, centres: dict) -> tuple[XY, XY, str] | None:
    """(point, unit "down" vector, source) of the face midline; never depends on the left / right labels."""
    brow_mid = ((centres[EYEBROW_LEFT][0] + centres[EYEBROW_RIGHT][0]) / 2,
                (centres[EYEBROW_LEFT][1] + centres[EYEBROW_RIGHT][1]) / 2)
    eye_mid = ((centres[EYE_LEFT][0] + centres[EYE_RIGHT][0]) / 2, (centres[EYE_LEFT][1] + centres[EYE_RIGHT][1]) / 2)
    length = distance(brow_mid, eye_mid)
    if length == 0:
        return None
    down = ((eye_mid[0] - brow_mid[0]) / length, (eye_mid[1] - brow_mid[1]) / length)
    nose = face.parts.get(NOSE)
    pts = [(p.x, p.y) for p in nose.points if not p.outside] if nose is not None else []
    if len(pts) >= 2:
        pca = AngleVectorMixin.principal_direction(pts)
        if pca is not None:
            d = pca[0]
            if AngleVectorMixin.dot(d, down) < 0:     # downwards; the nose's own numbering is not trusted
                d = (-d[0], -d[1])
            return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)), d, "sống mũi"
    return ((brow_mid[0] + eye_mid[0]) / 2, (brow_mid[1] + eye_mid[1]) / 2), down, \
        "trung điểm hai lông mày và hai mắt (thiếu sống mũi)"


def side_observation(face: Face) -> dict:
    """One frame: which side of the face midline each part is on, and whether its numbering fits."""
    centres = {lb: face.centre(lb) for lb in SIDE_PARTS}
    missing = [lb for lb, c in centres.items() if c is None]
    if missing:
        return {"ok": False, "reason": f"thiếu hoặc quá ít điểm ở {', '.join(missing)}", "missing": missing}
    scale = distance(centres[EYE_LEFT], centres[EYE_RIGHT])
    line = _midline(face, centres)
    if scale == 0 or line is None:
        return {"ok": False, "reason": "các bộ phận chồng lên nhau, không dựng được đường giữa mặt"}
    point, down, source = line
    ahead = (point[0] + down[0], point[1] + down[1])

    def offset(p):
        return PointLineDistanceMixin.signed_line_offset(p, point, ahead) / scale

    off = {lb: offset(c) for lb, c in centres.items()}
    rounded = {lb: round(v, 3) for lb, v in off.items()}
    close = [lb for lb, v in off.items() if abs(v) < SIDE_MIN_OFFSET]
    if close:
        return {"ok": False, "reason": f"{', '.join(close)} nằm sát đường giữa mặt (mặt quay mạnh?)", "offsets": rounded}
    side = {lb: 1 if v > 0 else -1 for lb, v in off.items()}
    if side[EYEBROW_LEFT] == side[EYEBROW_RIGHT] or side[EYE_LEFT] == side[EYE_RIGHT]:
        group = "hai lông mày" if side[EYEBROW_LEFT] == side[EYEBROW_RIGHT] else "hai mắt"
        return {"ok": False, "reason": f"{group} nằm cùng một phía của đường giữa mặt", "offsets": rounded}
    orient = {}
    for lb, (inner, outer) in ENDS.items():
        pts = {p.name: (p.x, p.y) for p in face.parts[lb].points if not p.outside and p.name in (inner, outer)}
        orient[lb] = abs(offset(pts[inner])) < abs(offset(pts[outer])) if len(pts) == 2 else None
    return {"ok": True, "brows": side[EYEBROW_LEFT], "eyes": side[EYE_LEFT], "orient": orient, "midline": source,
            "offsets": rounded,
            "reliable": side[EYEBROW_LEFT] == side[EYE_LEFT] and all(o is not False for o in orient.values()),
            "distances": {f"d({b}, {e})": round(distance(centres[b], centres[e]), 1)
                          for b in (EYEBROW_LEFT, EYEBROW_RIGHT) for e in (EYE_LEFT, EYE_RIGHT)}}


def _observed(job: JobData, face: Face) -> dict:
    cache = job.features.setdefault("dms_sides", {})
    key = (face.frame, face.key)
    if key not in cache:
        cache[key] = side_observation(face)
    return cache[key]


def side_verdict(job: JobData, face: Face) -> dict:
    """Left / right of eyebrows and eyes on this face (cached): verdict = consistent | brows_swapped |
    eyes_swapped | both_swapped | ambiguous | not_evaluable, with the evidence.

    One frame only tells whether eyes and eyebrows disagree ("only brows swapped" and "only eyes
    swapped" look the same; so do "all right" and "both swapped"). Which group moved is decided by
    the nearest reliable frames of the same person (they must agree), else by the numbering of the
    parts (inner end nearer the midline than the outer end); otherwise it is not evaluable. There is
    no majority vote: the same mistake on every frame is never taken as the norm."""
    cache = job.features.setdefault("dms_side_verdicts", {})
    key = (face.frame, face.key)
    if key in cache:
        return cache[key]
    o = _observed(job, face)
    if not o["ok"]:
        out = {"verdict": "not_evaluable", **{k: v for k, v in o.items() if k != "ok"}}
        cache[key] = out
        return out
    refs = []
    for other in neighbours(job, face, SIDE_REF_WINDOW):
        r = _observed(job, other)
        if r["ok"] and r["reliable"]:
            refs.append((other.frame, r["brows"]))
        if len(refs) == SIDE_MAX_REFS:
            break
    sides = {sd for _, sd in refs}
    ref = next(iter(sides)) if len(refs) >= SIDE_MIN_REFS and len(sides) == 1 else None
    out = {k: v for k, v in o.items() if k not in ("ok", "reliable")}
    out.update(reference_frames=sorted(f for f, _ in refs), reference_side=ref,
               reference_issue=None if ref is not None else ("khác nhau" if len(sides) > 1 else f"chỉ có {len(refs)}"))
    b, e = o["brows"], o["eyes"]
    out["all_reversed"] = all(o["orient"][lb] is False for lb in SIDE_PARTS)
    if b == e:
        if ref is None and out["all_reversed"]:
            out.update(verdict="ambiguous", reason="all_reversed")
        elif ref is None or b == ref:
            out.update(verdict="consistent")
        else:
            out.update(verdict="both_swapped", evidence="frames")
    elif ref is not None:
        out.update(verdict="brows_swapped" if b != ref else "eyes_swapped", evidence="frames")
    else:
        rev_b = any(o["orient"][lb] is False for lb in (EYEBROW_LEFT, EYEBROW_RIGHT))
        rev_e = any(o["orient"][lb] is False for lb in (EYE_LEFT, EYE_RIGHT))
        if rev_b == rev_e:
            out.update(verdict="ambiguous", reason="conflict")
        else:
            out.update(verdict="brows_swapped" if rev_b else "eyes_swapped", evidence="numbering")
    cache[key] = out
    return out


def lr_problem(job: JobData, face: Face) -> str | None:
    """Why the other eyebrow rules must leave this face to DMS-002, or None (left / right look fine)."""
    v = side_verdict(job, face)
    if v["verdict"] in SWAPS or (v["verdict"] == "ambiguous" and v.get("reason") == "conflict"):
        return "trái/phải của lông mày và mắt không nhất quán (xem DMS-002)"
    if v["verdict"] == "not_evaluable" and sides_conflict(face):
        return "lông mày và mắt không nhất quán trái/phải (xem DMS-002)"
    return None


# ---------------------------------------------------------------- numbering direction of the eyebrows
# Direction in which the ids of each eyebrow must run along the image X axis (1 = X increasing with the
# id, -1 = decreasing, None = not confirmed: DMS-001 then reports NOT_EVALUABLE instead of guessing).
# Source: "Guideline 2.A.1 Vùng lông mày trái/phải" (quoted by the removed face_landmark rule): "đánh số
# 0→4 (lông mày trái) rồi 5→9 (lông mày phải), từ trái qua phải của ảnh". Job 93 agrees on every
# correctly labelled frame. To be confirmed by the guideline owner.
X_ORDER = {EYEBROW_LEFT: 1, EYEBROW_RIGHT: 1}


def face_down(face: Face, nose_numbering: bool = True, use_nose: bool = True) -> tuple[XY, str] | None:
    """Unit vector pointing "down" the face (forehead -> chin) and where it comes from, independent of
    the left / right labels: from the eyebrows' points to the eyes' points (any side), the nose line
    (song_mui) refining it. Without eyebrows / eyes the nose numbering (10 top -> 13 bottom) orients
    it, unless nose_numbering is False (a rule checking that numbering must not rely on it).
    use_nose=False ignores the nose entirely (a rule checking the nose itself). None when nothing
    gives the direction."""
    brow = [(p.x, p.y) for lb in (EYEBROW_LEFT, EYEBROW_RIGHT) if face.parts.get(lb)
            for p in face.parts[lb].points if not p.outside]
    eye = [(p.x, p.y) for lb in (EYE_LEFT, EYE_RIGHT) if face.parts.get(lb)
           for p in face.parts[lb].points if not p.outside]
    nose = [(p.x, p.y) for p in face.parts[NOSE].points if not p.outside] if use_nose and face.parts.get(NOSE) else []
    rough = None
    if brow and eye:
        b = (sum(p[0] for p in brow) / len(brow), sum(p[1] for p in brow) / len(brow))
        e = (sum(p[0] for p in eye) / len(eye), sum(p[1] for p in eye) / len(eye))
        if distance(b, e) > 0:
            rough = ((e[0] - b[0]) / distance(b, e), (e[1] - b[1]) / distance(b, e))
    if len(nose) >= 2:
        pca = AngleVectorMixin.principal_direction(nose)
        if pca is not None and pca[1] > 0.5:               # an elongated nose line
            d = pca[0]
            if rough is None:                              # orient by the nose numbering (10 top -> 13 bottom)
                if not nose_numbering:
                    return None
                top, bottom = face.parts[NOSE].point("10"), face.parts[NOSE].point("13")
                if top is None or bottom is None or top.outside or bottom.outside:
                    return None
                rough = (bottom.x - top.x, bottom.y - top.y)
            if AngleVectorMixin.dot(d, rough) < 0:
                d = (-d[0], -d[1])
            return d, "sống mũi"
    return (rough, "lông mày → mắt") if rough else None


# ---------------------------------------------------------------- nose bridge (DMS-004 / 005 / 006)
NOSE_IDS = PART_POINTS[NOSE]           # "10" top ... "13" bottom
NOSE_MIN_LENGTH = 0.15                 # nose 10-13 shorter than this x the face size: not judged (provisional)


def nose_features(job: JobData, face: Face) -> dict:
    """Measures of the nose bridge of one face, computed once (cached) and shared by the nose rules.

    xy: visible, not occluded points by DMS id; length: |10-13| (px); deviation: signed distance of
    11 / 12 from the line 10 -> 13, / length; without: for each point, how far the OTHER points are from
    their own best line (/ length): the point whose removal leaves a straight line is the one bending
    the bridge, also when it is 10 or 13 (wrong reference line); spacing: the three
    segments measured ALONG the bridge (projection on 10 -> 13) as fractions of it, so a sideways
    displacement belongs to DMS-004 only; distances: Euclidean 10-11, 11-12, 12-13 (px)."""
    cache = job.features.setdefault("dms_nose", {})
    key = (face.frame, face.key)
    if key in cache:
        return cache[key]
    s = face.parts.get(NOSE)
    out: dict = {"ok": False}
    if s is None:
        out["reason"] = "không có skeleton song_mui"
    else:
        xy = {p.name: (p.x, p.y) for p in s.points
              if p.name in NOSE_IDS and not p.outside and not p.occluded and math.isfinite(p.x) and math.isfinite(p.y)}
        out.update(xy=xy, skipped=[n for n in NOSE_IDS if n not in xy])
        top, bottom = NOSE_IDS[0], NOSE_IDS[-1]
        size = face.scale()
        if top not in xy or bottom not in xy:
            out["reason"] = f"thiếu điểm {top} hoặc {bottom} (hoặc đang occluded)"
        elif len(xy) < 3:
            out["reason"] = f"chỉ còn {len(xy)} điểm hợp lệ"
        else:
            a, b = xy[top], xy[bottom]
            length = distance(a, b)
            out["length"] = round(length, 1)
            if length == 0 or (size and length < NOSE_MIN_LENGTH * size):
                out["reason"] = (f"điểm {top} và {bottom} gần trùng nhau (sống mũi dài {length:.1f} px"
                                 + (f", dưới {NOSE_MIN_LENGTH:g} × cỡ mặt {size:.0f} px)" if size else ")"))
            else:
                out["ok"] = True
                out["deviation"] = {n: PointLineDistanceMixin.signed_line_offset(xy[n], a, b) / length
                                    for n in NOSE_IDS[1:-1] if n in xy}
                without = {}
                for n in xy:
                    rest = [xy[m] for m in xy if m != n]
                    line = PointLineDistanceMixin.fit_line(rest) if len(rest) >= 2 else None
                    if line:
                        c, d = line
                        far = (c[0] + d[0], c[1] + d[1])
                        without[n] = max(PointLineDistanceMixin.line_distance(q, c, far) for q in rest) / length
                out["without"] = without
                if len(xy) == len(NOSE_IDS):
                    t = [AngleVectorMixin.project_on_axis(xy[n], a, b) for n in NOSE_IDS]
                    out["spacing"] = {f"{NOSE_IDS[i]}-{NOSE_IDS[i + 1]}": t[i + 1] - t[i] for i in range(len(t) - 1)}
                    out["distances"] = {f"{NOSE_IDS[i]}-{NOSE_IDS[i + 1]}":
                                        round(distance(xy[NOSE_IDS[i]], xy[NOSE_IDS[i + 1]]), 1)
                                        for i in range(len(NOSE_IDS) - 1)}
                    d = list(out["distances"].values())
                    mean = sum(d) / len(d)
                    out["cv"] = round((sum((x - mean) ** 2 for x in d) / len(d)) ** 0.5 / mean, 3) if mean else None
    cache[key] = out
    return out


def outlier_scores(job: JobData, values: dict, floor: float, window: int = 2, min_samples: int = 8,
                   min_neighbours: int = 2, z_limit: float = 3.5) -> dict:
    """Shared "how unusual" scoring of per-face measures, the same way as DMS-003.

    values: {(frame, face key): {measure: value}}. For each measure: (1) robust z-score against the
    same measure on every face of the job (needs min_samples; floor = measurement precision in the
    unit of the values); (2) residual against the median of the same person on the frames at most
    `window` away, faces already abnormal in (1) excluded as references, then its robust z-score over
    the job. Returns {(frame, key): {measure: {"value", "z", "median", "n", "zt", "residual", "neighbours"}}}."""
    by_key = {(f, fc.key): fc for f, ff in faces(job).items() for fc in ff.faces}
    out = {k: {m: {"value": v} for m, v in ms.items()} for k, ms in values.items()}
    names = {m for ms in values.values() for m in ms}

    def score(source, z_field, median_field):
        for m in names:
            pairs = [(k, v[m]) for k, v in source.items() if m in v]
            if len(pairs) < min_samples:
                continue
            vals = [v for _, v in pairs]
            med = statistics.median(vals)
            for (k, _), z in zip(pairs, StatisticalOutlierMixin.robust_zscores(vals, min_scale=floor)):
                if z is not None:
                    out[k][m][z_field] = z
                    out[k][m][median_field] = med
                    out[k][m]["n"] = len(vals)

    score(values, "z", "median")
    suspect = {k for k, ms in out.items() if any(abs(x.get("z", 0)) > z_limit for x in ms.values())}
    residuals: dict = {}
    for k, ms in values.items():
        fc = by_key.get(k)
        refs = [(o.frame, o.key) for o in neighbours(job, fc, window)] if fc else []
        refs = [r for r in refs if r in values and r not in suspect]
        for m, v in ms.items():
            near = [values[r][m] for r in refs if m in values[r]]
            out[k][m]["neighbours"] = sorted(r[0] for r in refs if m in values[r])
            if len(near) >= min_neighbours:
                out[k][m]["residual"] = v - statistics.median(near)
                residuals.setdefault(k, {})[m] = out[k][m]["residual"]
    score(residuals, "zt", "residual_median")
    return out


def face_midline(face: Face) -> tuple[XY, XY, str] | None:
    """(point, unit direction, source) of the face midline, independent of the left / right labels:
    the nose line (song_mui) when it is elongated, else the perpendicular bisector of the two eyes
    (whatever their labels). None when neither exists."""
    nose = face.parts.get(NOSE)
    pts = [(p.x, p.y) for p in nose.points if not p.outside] if nose is not None else []
    if len(pts) >= 2:
        pca = AngleVectorMixin.principal_direction(pts)
        if pca is not None and pca[1] > 0.5:
            return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)), pca[0], "sống mũi"
    a, b = face.centre(EYE_LEFT), face.centre(EYE_RIGHT)
    if a and b and distance(a, b) > 0:
        d = distance(a, b)
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), (-(b[1] - a[1]) / d, (b[0] - a[0]) / d), "trung trực của hai mắt"
    return None


# ---------------------------------------------------------------- eyes (DMS-007 ... 011)
# Guideline layout (given by the guideline owner on 15/11/2026). Left eye: 14 outer corner (đuôi mắt),
# 18 inner corner (khóe mắt), upper lid 14-15-16-17-18, lower lid 18-21-20-19-14. Right eye: 22 inner
# corner, 26 outer corner, upper lid 22-23-24-25-26, lower lid 26-29-28-27-22. Facing lid points:
# (15, 19), (16, 20), (17, 21) and (23, 27), (24, 28), (25, 29). Lids are stored outer -> inner here.
EYES = (EYE_LEFT, EYE_RIGHT)
EYE_LAYOUT = {
    EYE_LEFT: {"outer": "14", "inner": "18", "upper": ("14", "15", "16", "17", "18"),
               "lower": ("14", "19", "20", "21", "18"), "pairs": (("15", "19"), ("16", "20"), ("17", "21"))},
    EYE_RIGHT: {"outer": "26", "inner": "22", "upper": ("26", "25", "24", "23", "22"),
                "lower": ("26", "29", "28", "27", "22"), "pairs": (("23", "27"), ("24", "28"), ("25", "29"))},
}
CORNER_ROLE = {"14": "đuôi mắt", "18": "khóe mắt", "22": "khóe mắt", "26": "đuôi mắt"}
# Numeric tolerances, not business thresholds (same convention as DMS-001 / 006): 2 px = click
# precision, 2 % of the eye width = rounding of a careful annotation.
EYE_PRECISION_PX = 2.0
EYE_TOLERANCE_SPAN = 0.02
# Two facing points meant to coincide (closed eye) come from two clicks: up to 2 x the precision apart.
EYE_COINCIDENT_PX = 2 * EYE_PRECISION_PX
EYE_MIN_POINTS = 4               # visible points needed to estimate the eye axis
EYE_MIN_ELONGATION = 0.5         # PCA elongation (1 - l2/l1) below which the axis is not trusted (as for the nose)
EYE_MIN_WIDTH_PX = 8.0           # 5 points per lid need 4 gaps of 2 px to have an order at all


def eye_ring(label: str) -> list[str]:
    """Contour of the eye in drawing order: upper lid outer -> inner, then lower lid back to outer."""
    lay = EYE_LAYOUT[label]
    return list(lay["upper"]) + list(reversed(lay["lower"][1:-1]))


def eye_features(job: JobData, face: Face, label: str) -> dict:
    """Measures of one eye, computed once (cached) and shared by DMS-007 ... 011.

    xy: visible, not occluded points by id (an occluded point is the annotator's estimate: it is
    left out, never judged); axis: main direction of the points (2D PCA on all of them, not the two
    corners alone), oriented outer -> inner corner; t: position of each point along it (px);
    corners: how far another point goes beyond each corner along the axis (px); inner_outer: is the
    inner corner nearer the face midline than the outer corner; pairs: distance (px, / width) and
    signed opening (lower minus upper along the face "down" direction, px) of the facing lid points;
    apertures: the three pair distances / width when all exist."""
    cache = job.features.setdefault("dms_eyes", {})
    key = (face.frame, face.key, label)
    if key in cache:
        return cache[key]
    out: dict = {"ok": False, "label": label}
    cache[key] = out
    s = face.parts.get(label)
    if s is None:
        out["reason"] = f"không có skeleton {label}"
        return out
    lay = EYE_LAYOUT[label]
    ids = PART_POINTS[label]
    pts = {p.name: p for p in s.points if p.name in ids}
    xy = {n: (p.x, p.y) for n, p in pts.items()
          if not p.outside and not p.occluded and math.isfinite(p.x) and math.isfinite(p.y)}
    outer, inner = lay["outer"], lay["inner"]
    out.update(xy=xy, missing=[n for n in ids if n not in xy],
               occluded=[n for n in ids if n in pts and pts[n].occluded and not pts[n].outside])
    if outer not in xy or inner not in xy:
        out["reason"] = f"thiếu hoặc che (occluded) điểm đầu mắt {outer} / {inner}"
        return out
    width = distance(xy[outer], xy[inner])
    tol = max(EYE_PRECISION_PX, EYE_TOLERANCE_SPAN * width)
    out.update(width=width, tol=tol, centre=((xy[outer][0] + xy[inner][0]) / 2, (xy[outer][1] + xy[inner][1]) / 2))
    if len(xy) < EYE_MIN_POINTS:
        out["reason"] = f"chỉ còn {len(xy)} điểm hợp lệ (cần {EYE_MIN_POINTS})"
        return out
    pca = AngleVectorMixin.principal_direction(list(xy.values()))
    if width < EYE_MIN_WIDTH_PX or pca is None or pca[1] < EYE_MIN_ELONGATION:
        out["reason"] = (f"mắt quá nhỏ ({width:.1f} px giữa hai đầu mắt)" if width < EYE_MIN_WIDTH_PX else
                         f"trục mắt không đáng tin cậy (các điểm không kéo dài theo một hướng, độ dẹt "
                         f"{pca[1] if pca else 0:.2f} < {EYE_MIN_ELONGATION})")
        return out
    u = pca[0]
    if AngleVectorMixin.dot(u, AngleVectorMixin.vector(xy[outer], xy[inner])) < 0:   # outer -> inner
        u = (-u[0], -u[1])
    cx, cy = sum(p[0] for p in xy.values()) / len(xy), sum(p[1] for p in xy.values()) / len(xy)
    t = {n: (p[0] - cx) * u[0] + (p[1] - cy) * u[1] for n, p in xy.items()}
    gap_out = ConvexHullExtremumMixin.extremum_gap(xy, outer, u, "min")
    gap_in = ConvexHullExtremumMixin.extremum_gap(xy, inner, u, "max")
    out.update(ok=True, axis=u, elongation=pca[1], t=t,
               corners={"gap": {outer: gap_out, inner: gap_in},
                        "beyond": {outer: min(t, key=t.get), inner: max(t, key=t.get)},
                        "ok": gap_out <= tol and gap_in <= tol})
    # inner / outer corner: the inner one is nearer the face midline (label-independent)
    line = face_midline(face)
    if line is None:
        out["inner_outer"] = {"status": "unknown", "reason": "không có sống mũi hay mắt kia để dựng đường giữa mặt"}
    else:
        point, direction, source = line
        ahead = (point[0] + direction[0], point[1] + direction[1])
        d_in = PointLineDistanceMixin.line_distance(xy[inner], point, ahead)
        d_out = PointLineDistanceMixin.line_distance(xy[outer], point, ahead)
        status = "ok" if d_in < d_out - tol else "reversed" if d_in > d_out + tol else "unclear"
        out["inner_outer"] = {"status": status, "inner_px": d_in, "outer_px": d_out, "midline": source}
    # facing lid points: distance and signed opening along the face "down" direction
    n = (-u[1], u[0])
    down = face_down(face)
    if down is not None and AngleVectorMixin.dot(n, down[0]) < 0:
        n = (-n[0], -n[1])
    pairs = {}
    for up, lo in lay["pairs"]:
        if up in xy and lo in xy:
            d = distance(xy[up], xy[lo])
            pairs[f"{up}-{lo}"] = {"px": d, "norm": d / width,
                                   "opening": AngleVectorMixin.dot(AngleVectorMixin.vector(xy[up], xy[lo]), n)}
    if down is None and pairs and sum(p["opening"] for p in pairs.values()) < 0:   # unknown down: majority
        for p in pairs.values():
            p["opening"] = -p["opening"]
    out.update(pairs=pairs, down_known=down is not None,
               apertures=[pairs[f"{a}-{b}"]["norm"] for a, b in lay["pairs"]] if len(pairs) == 3 else None)
    return out


# Independent evidence of the eye state (DMS-009). Never the lid landmarks themselves (circular).
# 1. A CVAT attribute, ONLY once the guideline confirms its meaning: {"name": attribute, "closed":
#    {values meaning closed}, "open": {values meaning open}}. None = no confirmed attribute (Job 93: the
#    eye labels have no attribute at all).
# 2. job.features[EYE_STATE_EVIDENCE][(frame, shape uid)] = {"state": "open" | "closed", "source": text,
#    "reliable": bool, ...}: filled by an evidence provider (e.g. a future, calibrated pixel analysis);
#    the provider, not the rule, decides whether its evidence is reliable.
EYE_STATE_ATTRIBUTE: dict | None = None
EYE_STATE_EVIDENCE = "dms_eye_state_evidence"


def eye_state(job: JobData, face: Face, label: str) -> dict | None:
    """Independent evidence of whether this eye is open or closed, or None when there is none."""
    s = face.parts.get(label)
    if s is None:
        return None
    given = job.features.get(EYE_STATE_EVIDENCE, {}).get((s.frame, s.uid))
    if given:
        return dict(given)
    if EYE_STATE_ATTRIBUTE:
        name = EYE_STATE_ATTRIBUTE["name"]
        value = s.attributes.get(name)
        for state in ("closed", "open"):
            if value is not None and value in EYE_STATE_ATTRIBUTE.get(state, ()):
                return {"state": state, "source": f"attribute {name} = {value}", "reliable": True}
    return None


TYPICAL_PARTS = (EYEBROW_LEFT, EYEBROW_RIGHT, NOSE, EYE_LEFT, EYE_RIGHT)
TYPICAL_MIN_FACES = 8
TYPICAL_INLIER = 0.05          # RANSAC: within 5 % of the face size (as DMS-003 for a brow)


def face_points(face: Face, parts=TYPICAL_PARTS) -> dict[str, XY]:
    """Visible, not occluded points of the given parts by DMS id."""
    return {p.name: (p.x, p.y) for lb in parts if face.parts.get(lb) for p in face.parts[lb].points
            if p.name in PART_POINTS[lb] and not p.outside and not p.occluded
            and math.isfinite(p.x) and math.isfinite(p.y)}


def typical_face(job: JobData) -> dict[str, XY] | None:
    """Median face of the job (cached): eyebrows, nose and eyes of every face whose left / right
    labels are consistent, aligned on one another (generalized Procrustes with a median), scaled so
    that the distance between the two eye centres is 1 (an eye never annotated: the distance between
    the eyebrows, else the size of the face). None below TYPICAL_MIN_FACES faces."""
    if "dms_typical_face" in job.features:
        return job.features["dms_typical_face"]
    shapes = [face_points(fc) for ff in faces(job).values() for fc in ff.faces if lr_problem(job, fc) is None]
    shapes = [s for s in shapes if len(s) >= 6]
    out = None
    if len(shapes) >= TYPICAL_MIN_FACES:
        ref = GeometricRegistrationMixin.median_shape(shapes, TYPICAL_INLIER, min_points=6)
        if ref:
            def mid(ids):
                ps = [ref[n] for n in ids if n in ref]
                return (sum(p[0] for p in ps) / len(ps), sum(p[1] for p in ps) / len(ps)) if ps else None
            le, re = (EYE_LAYOUT[EYE_LEFT], EYE_LAYOUT[EYE_RIGHT])
            ends = [(mid((le["outer"], le["inner"])) if le["outer"] in ref and le["inner"] in ref else None,
                     mid((re["outer"], re["inner"])) if re["outer"] in ref and re["inner"] in ref else None),
                    (mid(PART_POINTS[EYEBROW_LEFT]), mid(PART_POINTS[EYEBROW_RIGHT]))]
            a, b = next(((a, b) for a, b in ends if a and b and distance(a, b) > 0), (None, None))
            unit = distance(a, b) if a else max(distance(p, q) for p in ref.values() for q in ref.values())
            origin = a or mid(list(ref))
            if unit > 0:
                out = {n: ((x - origin[0]) / unit, (y - origin[1]) / unit) for n, (x, y) in ref.items()}
    job.features["dms_typical_face"] = out
    return out


# ---------------------------------------------------------------- mouth (DMS-012 ... 016, 026)
# Layout confirmed on 15/11/2026 (description + CVAT job 93: sublabel names 30-41 / 42-49, skeleton edges,
# annotations: 30 left and 36 right corner of the outer lip; inner lip ring 42-43-44-45-46-49-48-47).
# Left / right = image sides. Chains are stored left -> right. Upper / lower pairs: inner lip (43,47)
# (44,48) (45,49); outer lip (31,41) (32,40) (33,39) (34,38) (35,37) — the user confirmed 41 under 31 on
# 15/11/2026, the others follow the same mirrored numbering (and match the annotations of job 93).
MOUTH = (LIP_OUTER, LIP_INNER)
MOUTH_LAYOUT = {
    LIP_OUTER: {"left": "30", "right": "36", "upper": ("30", "31", "32", "33", "34", "35", "36"),
                "lower": ("30", "41", "40", "39", "38", "37", "36"),
                "pairs": (("31", "41"), ("32", "40"), ("33", "39"), ("34", "38"), ("35", "37"))},
    LIP_INNER: {"left": "42", "right": "46", "upper": ("42", "43", "44", "45", "46"),
                "lower": ("42", "47", "48", "49", "46"), "pairs": (("43", "47"), ("44", "48"), ("45", "49"))},
}
INNER_LIP_PAIRS = MOUTH_LAYOUT[LIP_INNER]["pairs"]
MOUTH_CORNER_NAME = {"30": "mép trái môi ngoài", "36": "mép phải môi ngoài",
                     "42": "mép trái môi trong", "46": "mép phải môi trong"}


def mouth_ring(label: str) -> list[str]:
    """Contour in drawing order: upper lip left -> right, then lower lip back to the left corner."""
    lay = MOUTH_LAYOUT[label]
    return list(lay["upper"]) + list(reversed(lay["lower"][1:-1]))


def face_right(face: Face) -> tuple[XY, str] | None:
    """Unit vector towards the image-right side of the face, from its "down" direction (eyebrows /
    eyes / nose, never the mouth): the mouth's left / right roles are judged against it."""
    down = face_down(face)
    if down is None:
        return None
    (dx, dy), source = down
    return (dy, -dx), source


def mouth_features(job: JobData, face: Face) -> dict:
    """Measures of the mouth of one face, computed once (cached) and shared by DMS-012 ... 016, 026.

    axis: main direction of all visible lip points (2D PCA of outer + inner), oriented to the face's
    image-right side when the face gives it (else 30 -> 36 / 42 -> 46, then `axis_from` = "labels").
    parts[label]: xy (visible, not occluded, by DMS id), missing, width (corner to corner, px), tol
    (numeric tolerance), t (position on the axis, px), corners (how far another point goes beyond each
    corner), role (left corner left of the right corner, against the face), order (backward steps of
    the upper / lower chains, left -> right), pairs (inner lip: distance, along-axis offset, opening)."""
    cache = job.features.setdefault("dms_mouth", {})
    key = (face.frame, face.key)
    if key in cache:
        return cache[key]
    out: dict = {"ok": False, "parts": {}}
    cache[key] = out
    allpts = []
    for label in MOUTH:
        s = face.parts.get(label)
        part = {"ok": False}
        out["parts"][label] = part
        if s is None:
            part["reason"] = f"không có skeleton {label}"
            continue
        ids = PART_POINTS[label]
        pts = {p.name: p for p in s.points if p.name in ids}
        xy = {n: (p.x, p.y) for n, p in pts.items()
              if not p.outside and not p.occluded and math.isfinite(p.x) and math.isfinite(p.y)}
        part.update(xy=xy, missing=[n for n in ids if n not in xy])
        allpts += list(xy.values())
    pca = AngleVectorMixin.principal_direction(allpts) if len(allpts) >= EYE_MIN_POINTS else None
    if pca is None or pca[1] < EYE_MIN_ELONGATION:
        out["reason"] = ("trục miệng không đáng tin cậy (các điểm môi không kéo dài theo một hướng)" if pca else
                         "quá ít điểm môi hợp lệ")
        for part in out["parts"].values():
            part.setdefault("reason", out["reason"])
        return out
    u = pca[0]
    right = face_right(face)
    if right is not None:
        if AngleVectorMixin.dot(u, right[0]) < 0:
            u = (-u[0], -u[1])
        out["axis_from"] = f"hướng mặt ({right[1]})"
    else:
        lay = MOUTH_LAYOUT[LIP_OUTER]
        xy = out["parts"][LIP_OUTER].get("xy", {})
        if lay["left"] not in xy or lay["right"] not in xy:
            lay = MOUTH_LAYOUT[LIP_INNER]
            xy = out["parts"][LIP_INNER].get("xy", {})
        if lay["left"] in xy and lay["right"] in xy and \
                AngleVectorMixin.dot(u, AngleVectorMixin.vector(xy[lay["left"]], xy[lay["right"]])) < 0:
            u = (-u[0], -u[1])
        out["axis_from"] = "labels"
    # across the mouth, pointing down the face (from the face direction when known, else 90° from the axis)
    down = (-right[0][1], right[0][0]) if right is not None else (-u[1], u[0])
    out.update(ok=True, axis=u, elongation=pca[1], down=down, down_known=right is not None)
    for label, part in out["parts"].items():
        if "xy" not in part:
            continue
        lay = MOUTH_LAYOUT[label]
        xy = part["xy"]
        left, rgt = lay["left"], lay["right"]
        if left not in xy or rgt not in xy:
            part["reason"] = f"thiếu hoặc che (occluded) mép {left} / {rgt}"
            continue
        if len(xy) < EYE_MIN_POINTS:
            part["reason"] = f"chỉ còn {len(xy)} điểm hợp lệ (cần {EYE_MIN_POINTS})"
            continue
        width = distance(xy[left], xy[rgt])
        tol = max(EYE_PRECISION_PX, EYE_TOLERANCE_SPAN * width)
        if width < EYE_MIN_WIDTH_PX:
            part["reason"] = f"miệng quá nhỏ ({width:.1f} px giữa hai mép)"
            continue
        cx, cy = sum(p[0] for p in xy.values()) / len(xy), sum(p[1] for p in xy.values()) / len(xy)
        t = {n: (p[0] - cx) * u[0] + (p[1] - cy) * u[1] for n, p in xy.items()}
        gap_l = ConvexHullExtremumMixin.extremum_gap(xy, left, u, "min")
        gap_r = ConvexHullExtremumMixin.extremum_gap(xy, rgt, u, "max")
        role = "unknown"
        if right is not None:
            role = "ok" if t[left] < t[rgt] - tol else "reversed" if t[left] > t[rgt] + tol else "unclear"
        order = {}
        for chain in ("upper", "lower"):
            ids = [n for n in lay[chain] if n in t]
            order[chain] = {"ids": ids, "back": GeometryTopologyMixin.sequence_breaks([t[n] for n in ids], tol)}
        pairs = {}
        for up, lo in lay["pairs"]:
            if up in xy and lo in xy:
                vec = AngleVectorMixin.vector(xy[up], xy[lo])
                pairs[f"{up}-{lo}"] = {"px": distance(xy[up], xy[lo]), "along": t[lo] - t[up],
                                       "opening": AngleVectorMixin.dot(vec, down)}
        if right is None and pairs and sum(p["opening"] for p in pairs.values()) < 0:   # unknown down: majority
            for p in pairs.values():
                p["opening"] = -p["opening"]
        # structure (DMS-013, and DMS-015 / 016 leave a broken contour to it): pairs crossed (upper point
        # below its lower partner) and self-intersections of the ring, except where points (nearly)
        # coincide on purpose (closed mouth: facing points within EYE_COINCIDENT_PX)
        crossed = [k for k, p in pairs.items() if p["opening"] < -tol and p["px"] > EYE_COINCIDENT_PX]
        cuts = []
        ring = [n for n in mouth_ring(label) if n in xy]
        if len(ring) == len(mouth_ring(label)):
            for i, j in PolygonValidityMixin.self_intersections([xy[n] for n in ring]):
                a, b = ring[i], ring[(i + 1) % len(ring)]
                c, d = ring[j], ring[(j + 1) % len(ring)]
                if min(distance(xy[q], xy[r]) for q in (a, b) for r in (c, d)) > max(tol, EYE_COINCIDENT_PX):
                    cuts.append(((a, b), (c, d)))
        part.update(ok=True, width=width, tol=tol, t=t, role=role,
                    corners={"gap": {left: gap_l, rgt: gap_r},
                             "beyond": {left: min(t, key=t.get), rgt: max(t, key=t.get)},
                             "ok": gap_l <= tol and gap_r <= tol},
                    order=order, order_ok=not any(o["back"] for o in order.values()), pairs=pairs,
                    crossed=crossed, cuts=cuts, contour_ok=not crossed and not cuts)
    return out


# Independent evidence of the mouth state (DMS-014, DMS-026), as for the eyes: a CVAT attribute only
# once the guideline confirms its meaning, or job.features[MOUTH_STATE_EVIDENCE][(frame, shape uid of
# moi_trong or moi_ngoai)] = {"state": "open" | "closed", "source": text, "kind": "pixel" | "attribute"
# | ..., "reliable": bool} from an evidence provider (e.g. a future, calibrated pixel analysis). Never the
# lip landmarks themselves.
MOUTH_STATE_ATTRIBUTE: dict | None = None
MOUTH_STATE_EVIDENCE = "dms_mouth_state_evidence"


def mouth_state(job: JobData, face: Face) -> dict | None:
    """Independent evidence of whether the mouth is open or closed, or None when there is none."""
    given = job.features.get(MOUTH_STATE_EVIDENCE, {})
    for label in (LIP_INNER, LIP_OUTER):
        s = face.parts.get(label)
        if s is not None and given.get((s.frame, s.uid)):
            return dict(given[(s.frame, s.uid)])
    if MOUTH_STATE_ATTRIBUTE:
        name = MOUTH_STATE_ATTRIBUTE["name"]
        for label in (LIP_INNER, LIP_OUTER):
            s = face.parts.get(label)
            value = s.attributes.get(name) if s is not None else None
            for state in ("closed", "open"):
                if value is not None and value in MOUTH_STATE_ATTRIBUTE.get(state, ()):
                    return {"state": state, "source": f"attribute {name} = {value}", "kind": "attribute",
                            "reliable": True}
    return None


def outlier_verdict(scored: dict, z_limit: float = 3.5) -> dict:
    """Decision on one face from outlier_scores, as in DMS-003: the job comparison decides, nearby
    frames confirm it ("cao") or explain it as the pose; nearby frames alone decide only when the job
    has too few samples. status: warning | pass | not_evaluable."""
    if not any("z" in x or "zt" in x for x in scored.values()):
        return {"status": "not_evaluable"}
    flagged, pose_like = [], []
    for m, x in scored.items():
        zs, zt = x.get("z"), x.get("zt")
        out_s = zs is not None and abs(zs) > z_limit
        out_t = zt is not None and abs(zt) > z_limit
        if (out_s and (zt is None or out_t)) or (out_t and zs is None):
            flagged.append((max(abs(zs or 0), abs(zt or 0)), m, out_s and out_t))
        elif out_s:
            pose_like.append(m)
    if not flagged:
        return {"status": "pass", "pose_like": pose_like}
    flagged.sort(reverse=True)
    return {"status": "warning", "measures": [m for _, m, _ in flagged],
            "confidence": "cao" if flagged[0][2] else "trung bình"}
