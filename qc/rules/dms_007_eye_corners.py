import math

from qc import dms_face
from qc.algorithms import AngleVectorMixin, ConvexHullExtremumMixin, PointLineDistanceMixin
from qc.model import Finding
from qc.rules.base import Rule


class Dms007EyeCorners(Rule, AngleVectorMixin, ConvexHullExtremumMixin, PointLineDistanceMixin):
    """DMS-007. Trục mắt = hướng chính (PCA) của mọi điểm mắt hợp lệ, không chỉ hai đầu mắt, nên đúng cả khi
    mắt nghiêng và không mặc định hai đầu mắt là đúng. Chiếu các điểm lên trục: đuôi mắt và khóe mắt (14 / 18,
    26 / 22) phải là hai điểm cực trị ở hai phía; một điểm khác vượt ra ngoài một đầu mắt quá dung sai
    max({PRECISION_PX} px, {TOLERANCE_SPAN} × chiều rộng mắt) là bất thường (báo cả đầu mắt lẫn điểm vượt ra).
    Đầu trong / đầu ngoài theo guideline: khóe mắt (18, 22) phải gần đường giữa mặt hơn đuôi mắt (14, 26);
    đường giữa mặt lấy từ sống mũi, thiếu thì trung trực của hai mắt, không phụ thuộc nhãn trái/phải. Đầu
    trong/ngoài bị đảo trên mặt có lỗi trái/phải (DMS-002) thì không kết luận (để DMS-002 báo); hai đầu cách
    đường giữa mặt gần bằng nhau (đầu quay mạnh) cũng không kết luận. Thiếu hoặc che đầu mắt, dưới
    {MIN_POINTS} điểm, mắt quá nhỏ hoặc các điểm không kéo dài theo một hướng (trục không tin cậy) thì không
    đánh giá được. Chỉ kiểm vị trí tương đối của annotation, chưa đối chiếu với khóe mắt thật trên ảnh."""

    id = "DMS_007_EYE_CORNERS"
    labels = dms_face.EYES
    PRECISION_PX = dms_face.EYE_PRECISION_PX
    TOLERANCE_SPAN = dms_face.EYE_TOLERANCE_SPAN
    MIN_POINTS = dms_face.EYE_MIN_POINTS

    def check(self, job, ctx):
        for frame, ff in dms_face.faces(job).items():
            for s, why in ff.unassigned:
                if s.label in self.labels and not ctx.hidden(s):
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": "face_matching"})
            for face in ff.faces:
                for label in self.labels:
                    s = face.parts.get(label)
                    if s is not None and not ctx.hidden(s):
                        yield self._judge(job, face, label, s)

    def _judge(self, job, face, label, s):
        f = dms_face.eye_features(job, face, label)
        if not f["ok"]:
            return Finding(f"Không đánh giá được: {f['reason']}", s.frame, s, status="not_evaluable",
                           measures={"reason": f["reason"], "missing": f.get("missing", [])})
        lay = dms_face.EYE_LAYOUT[label]
        outer, inner = lay["outer"], lay["inner"]
        role = dms_face.CORNER_ROLE
        c, io = f["corners"], f["inner_outer"]
        m = {"width_px": round(f["width"], 1), "tolerance_px": round(f["tol"], 1),
             "axis_deg": round(math.degrees(math.atan2(f["axis"][1], f["axis"][0])), 1), "elongation": round(f["elongation"], 2),
             "position_on_axis": {n: round(v, 1) for n, v in sorted(f["t"].items(), key=lambda kv: int(kv[0]))},
             "beyond_corner_px": {n: round(g, 1) for n, g in c["gap"].items()},
             "inner_outer": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in io.items()},
             "skipped": f["missing"]}
        problems, points, kinds = [], set(), []
        for corner in (outer, inner):
            gap = c["gap"][corner]
            if gap > f["tol"]:
                other = c["beyond"][corner]
                problems.append(f"điểm {corner} ({role[corner]}) không nằm ở đầu mắt: điểm {other} vượt ra ngoài "
                                f"{gap:.0f} px theo trục mắt (dung sai {f['tol']:.1f} px) — hoặc {corner} chưa đặt "
                                f"đúng đầu mắt, hoặc {other} đặt quá xa")
                points |= {corner, other}
                kinds.append(f"not_extreme:{corner}")
        lr = dms_face.lr_problem(job, face)
        if io["status"] == "reversed" and not lr:
            problems.append(f"đầu trong/đầu ngoài bị đảo: {inner} ({role[inner]}) cách đường giữa mặt "
                            f"{io['inner_px']:.0f} px, xa hơn {outer} ({role[outer]}) {io['outer_px']:.0f} px "
                            f"(đường giữa mặt theo {io['midline']})")
            points |= {outer, inner}
            kinds.append("reversed")
        if problems:
            m["kind"] = kinds
            return Finding("; ".join(problems), s.frame, s, sorted(points, key=int), measures=m)
        if io["status"] == "reversed":       # only reached on a face with a left / right problem
            why = f"đầu trong/đầu ngoài có vẻ bị đảo nhưng {lr}"
        elif io["status"] == "unclear":
            why = (f"{inner} và {outer} cách đường giữa mặt gần bằng nhau ({io['inner_px']:.0f} / {io['outer_px']:.0f} "
                   "px, đầu quay mạnh?)")
        elif io["status"] == "unknown":
            why = io["reason"]
        else:
            return Finding(f"Đuôi mắt {outer} và khóe mắt {inner} ở đúng hai đầu mắt, khóe mắt gần đường giữa mặt hơn",
                           s.frame, s, status="pass", measures=m)
        return Finding(f"Không đánh giá được đầu trong/đầu ngoài: {why}; hai đầu mắt {outer} / {inner} nằm đúng hai "
                       "đầu theo trục mắt", s.frame, s, status="not_evaluable", measures=m)
