from qc import dms_face
from qc.algorithms import AngleVectorMixin, ConvexHullExtremumMixin
from qc.model import Finding
from qc.rules.base import Rule


class Dms012MouthCorners(Rule, AngleVectorMixin, ConvexHullExtremumMixin):
    """DMS-012. Trục miệng = hướng chính (PCA) của mọi điểm môi ngoài và môi trong, không chỉ hai mép (không
    mặc định hai mép là đúng, không theo trục x khi miệng nghiêng). Chiếu các điểm lên trục: hai mép môi ngoài
    (30 trái, 36 phải theo ảnh) và hai mép môi trong (42, 46) phải là cực trị ở hai đầu của nhóm điểm của chúng;
    một điểm khác vượt ra ngoài mép quá dung sai max({PRECISION_PX} px, {TOLERANCE_SPAN} × chiều rộng miệng)
    là bất thường (báo cả mép lẫn điểm vượt ra). Vai trò trái / phải: chiều trái → phải lấy từ hướng mặt (lông
    mày / mắt / sống mũi, không dùng chính các điểm môi); mép trái nằm bên phải mép phải là đảo. Chỉ xét hai đầu
    miệng (hình dạng, độ cong và biến đổi theo thời gian của mép thuộc DMS-016). Thiếu / che mép, dưới
    {MIN_POINTS} điểm, các điểm không kéo dài theo một hướng, hoặc không có lông mày / mắt / mũi để biết chiều
    trái → phải thì không đánh giá được (phần tương ứng)."""

    id = "DMS_012_MOUTH_CORNERS"
    labels = dms_face.MOUTH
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
        mf = dms_face.mouth_features(job, face)
        p = mf["parts"][label]
        if not mf["ok"] or not p.get("ok"):
            why = p.get("reason") or mf.get("reason")
            return Finding(f"Không đánh giá được: {why}", s.frame, s, status="not_evaluable",
                           measures={"reason": why, "missing": p.get("missing", [])})
        lay = dms_face.MOUTH_LAYOUT[label]
        left, right = lay["left"], lay["right"]
        name = dms_face.MOUTH_CORNER_NAME
        c = p["corners"]
        m = {"width_px": round(p["width"], 1), "tolerance_px": round(p["tol"], 1), "axis_from": mf["axis_from"],
             "position_on_axis": {n: round(v, 1) for n, v in sorted(p["t"].items(), key=lambda kv: int(kv[0]))},
             "beyond_corner_px": {n: round(g, 1) for n, g in c["gap"].items()}, "role": p["role"],
             "skipped": p["missing"]}
        problems, points, kinds = [], set(), []
        for corner, end in ((left, "trái"), (right, "phải")):
            gap = c["gap"][corner]
            if gap > p["tol"]:
                other = c["beyond"][corner]
                problems.append(f"điểm {corner} ({name[corner]}) không nằm ở đầu {end} của miệng: điểm {other} vượt ra "
                                f"ngoài {gap:.0f} px theo trục miệng (dung sai {p['tol']:.1f} px) — hoặc {corner} chưa "
                                f"đặt đúng mép, hoặc {other} đặt quá xa")
                points |= {corner, other}
                kinds.append(f"not_extreme:{corner}")
        if p["role"] == "reversed":
            problems.append(f"mép trái / phải bị đảo: {left} ({name[left]}) nằm bên phải {right} theo chiều của khuôn "
                            f"mặt ({mf['axis_from']})")
            points |= {left, right}
            kinds.append("reversed")
        if problems:
            m["kind"] = kinds
            return Finding("; ".join(problems), s.frame, s, sorted(points, key=int), measures=m)
        if p["role"] == "ok":
            return Finding(f"Hai mép {left} / {right} ở đúng hai đầu miệng, đúng bên trái / phải", s.frame, s,
                           status="pass", measures=m)
        why = ("hai mép gần như cùng vị trí theo chiều ngang của mặt (đầu quay mạnh?)" if p["role"] == "unclear" else
               "không có lông mày / mắt / sống mũi để biết chiều trái → phải của mặt")
        return Finding(f"Không đánh giá được vai trò trái / phải: {why}; hai mép {left} / {right} nằm đúng hai đầu theo "
                       "trục miệng", s.frame, s, status="not_evaluable", measures=m)
