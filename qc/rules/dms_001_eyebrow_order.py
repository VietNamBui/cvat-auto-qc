import math

from qc import dms_face
from qc.algorithms import GeometryTopologyMixin
from qc.geometry import distance
from qc.model import Finding
from qc.rules.base import Rule

WORD = {1: "tăng dần", -1: "giảm dần"}


class Dms001EyebrowOrder(Rule, GeometryTopologyMixin):
    """DMS-001. Theo ID (0→4 của long_may_trai, 5→9 của long_may_phai), tọa độ X phải đi theo chiều quy ước
    của từng label (dms_face.X_ORDER, hiện cả hai: tăng dần từ trái qua phải ảnh; label chưa xác nhận chiều
    thì không đánh giá). Hai điểm liền nhau lệch ngược chiều quá dung sai (max({TOLERANCE_PX} px,
    {TOLERANCE_SPAN} × độ dài lông mày)) là đảo thứ tự; mọi bước đều ngược là đánh số ngược cả chuỗi. Hai
    điểm có X chênh nhau trong dung sai thì không ép thứ tự. Đầu nghiêng quá {ROLL_LIMIT}° (đo từ sống mũi /
    trung điểm lông mày → mắt, không phụ thuộc nhãn trái/phải) thì dùng phép chiếu lên trục ngang của khuôn
    mặt thay cho X; không đo được độ nghiêng, lông mày gần thẳng đứng theo trục đang dùng (độ trải dưới
    {MIN_ALIGNMENT} lần đường kính), hoặc còn dưới {MIN_POINTS} điểm hợp lệ (bỏ outside / occluded) thì
    không đánh giá được."""

    id = "DMS_001_EYEBROW_ORDER"
    labels = (dms_face.EYEBROW_LEFT, dms_face.EYEBROW_RIGHT)
    # Tolerance (provisional, to calibrate on reviewed data): annotation click precision 2 px, or 2 % of
    # the brow span for large faces. Differences inside it are "about equal", never a reversal.
    TOLERANCE_PX = 2.0
    TOLERANCE_SPAN = 0.02
    ROLL_LIMIT = 15            # degrees of head roll up to which plain image X is used
    MIN_ALIGNMENT = 0.5        # span along the axis used / largest distance between brow points
    MIN_POINTS = 3

    def check(self, job, ctx):
        for frame, ff in dms_face.faces(job).items():
            for s, why in ff.unassigned:
                if s.label in self.labels and not ctx.hidden(s):
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": "face_matching"})
            for face in ff.faces:
                axis = self._axis(face)
                for label in self.labels:
                    s = face.parts.get(label)
                    if s is not None and not ctx.hidden(s):
                        yield self._check_brow(s, label, axis)

    # ------------------------------------------------------------------ which "X"
    def _axis(self, face):
        """(unit vector of the face's left -> right of the image, name, roll in degrees) or None.
        Plain image X while the head roll is small; otherwise the horizontal axis of the face."""
        down = dms_face.face_down(face)
        if down is None:
            return None
        (dx, dy), source = down
        roll = math.degrees(math.atan2(-dx, dy))         # 0 when "down" points down the image
        if abs(roll) <= self.ROLL_LIMIT:
            return (1.0, 0.0), "tọa độ X của ảnh", roll
        return (dy, -dx), f"trục ngang của khuôn mặt (đầu nghiêng {roll:.0f}°, theo {source})", roll

    def _check_brow(self, s, label, axis):
        names = dms_face.PART_POINTS[label]
        base = {"label": s.label}
        expected = dms_face.X_ORDER.get(label)
        if expected not in (1, -1):
            return Finding(f"Không đánh giá được: chưa có quy ước chiều đánh số đã xác nhận cho {label}", s.frame, s,
                           status="not_evaluable", measures={**base, "reason": "no_convention"})
        xy = {n: v for n, v in self.points_xy(s, names, skip_occluded=True).items()
              if all(math.isfinite(c) for c in v)}
        order = [n for n in names if n in xy]
        base.update(expected=WORD[expected], skipped=[n for n in names if n not in xy])
        if len(order) < self.MIN_POINTS:
            return Finding(f"Không đánh giá được: chỉ còn {len(order)} điểm hợp lệ (cần {self.MIN_POINTS})",
                           s.frame, s, base["skipped"], status="not_evaluable", measures=base)
        if axis is None:
            return Finding("Không đánh giá được: không có sống mũi hay cặp mắt / lông mày để biết đầu có nghiêng "
                           "không, nên không biết thứ tự X còn đáng tin", s.frame, s, status="not_evaluable",
                           measures={**base, "reason": "no_reference"})
        (ux, uy), axis_name, roll = axis
        values = [xy[n][0] * ux + xy[n][1] * uy for n in order]
        span = max(values) - min(values)
        diameter = max(distance(xy[a], xy[b]) for a in order for b in order)
        tol = max(self.TOLERANCE_PX, self.TOLERANCE_SPAN * span)
        measures = {**base, "axis": axis_name, "roll_deg": round(roll, 1), "tolerance": round(tol, 1),
                    "values": {n: round(v, 1) for n, v in zip(order, values)},
                    "alignment": round(span / diameter, 3) if diameter else 0.0}
        if diameter == 0 or span / diameter < self.MIN_ALIGNMENT:
            return Finding(f"Không đánh giá được: lông mày gần như thẳng đứng theo {axis_name}, thứ tự X không "
                           "đáng tin", s.frame, s, status="not_evaluable", measures=measures)
        w = [expected * v for v in values]                     # expected direction -> increasing
        steps = [w[i + 1] - w[i] for i in range(len(w) - 1)]
        back = [i for i, d in enumerate(steps) if d < -tol]     # clear reversals
        ties = [i for i, d in enumerate(steps) if abs(d) <= tol]
        measures["about_equal"] = [f"{order[i]}~{order[i + 1]}" for i in ties]
        listing = ", ".join(f"{n}={v:.0f}" for n, v in zip(order, values))
        coord = "X" if axis_name.startswith("tọa độ X") else "vị trí"
        if not back:
            if len(ties) == len(steps):
                return Finding(f"Không đánh giá được: các điểm có {coord} gần bằng nhau (dung sai {tol:.1f} px)",
                               s.frame, s, status="not_evaluable", measures=measures)
            note = f" (điểm {', '.join(measures['about_equal'])} gần bằng nhau, không ép thứ tự)" if ties else ""
            return Finding(f"Thứ tự {coord} đúng ({WORD[expected]} theo ID){note}", s.frame, s, status="pass",
                           measures=measures)
        if len(back) == len(steps):
            seen = " → ".join(n for _, n in sorted(zip(w, order)))
            side = "trái qua phải" if expected == 1 else "phải qua trái"
            measures.update(kind="reversed", suspects=list(order), observed_order=seen)
            return Finding(f"{s.label} bị đánh số ngược chiều: theo {axis_name}, {listing} đang "
                           f"{WORD[-expected]} theo ID; từ {side} ảnh thực tế là {seen}, quy ước là {WORD[expected]} "
                           f"({' → '.join(order)} từ {side} ảnh)", s.frame, s, list(order), measures=measures)
        pairs = [(order[i], order[i + 1]) for i in back]
        suspects = [order[i] for i in self.misplaced(w, tol)]
        measures.update(kind="misplaced", reversed_pairs=[f"{a}↔{b}" for a, b in pairs], suspects=suspects)
        detail = "; ".join(f"{a}={values[order.index(a)]:.0f} {'>' if expected == 1 else '<'} "
                           f"{b}={values[order.index(b)]:.0f}" for a, b in pairs)
        who = (f"nghi điểm {', '.join(suspects)} đặt sai chỗ" if len(suspects) < len({n for p in pairs for n in p})
               else "không xác định được điểm nào trong cặp đặt sai")
        return Finding(f"Điểm lông mày sai thứ tự theo {axis_name} (quy ước {WORD[expected]} theo ID): {listing}; "
                       f"cặp bị đảo {', '.join(f'{a}↔{b}' for a, b in pairs)} ({detail}); {who}",
                       s.frame, s, sorted({n for p in pairs for n in p} | set(suspects), key=int), measures=measures)
