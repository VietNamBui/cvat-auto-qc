import math

from qc import dms_face
from qc.algorithms import AngleVectorMixin, GeometryTopologyMixin
from qc.geometry import distance
from qc.model import Finding
from qc.rules.base import Rule


class Dms006NoseOrder(Rule, GeometryTopologyMixin, AngleVectorMixin):
    """DMS-006. Theo ID 10 → 13 các điểm sống mũi phải đi từ trên xuống. Hướng trên → dưới lấy độc lập với chính
    thứ tự đang kiểm (từ lông mày xuống mắt; không dùng chính sống mũi đang kiểm, kể cả số thứ tự 10–13),
    nên phát hiện được cả khi đảo ngược toàn bộ. Đầu nghiêng tới {ROLL_LIMIT}° thì dùng tọa độ Y của ảnh, nghiêng
    hơn thì chiếu lên trục dọc của khuôn mặt. Bước lùi quá dung sai max({TOLERANCE_PX} px, {TOLERANCE_SPAN} ×
    chiều dài) là đảo thứ tự (báo cặp và điểm nghi), mọi bước lùi là đảo ngược cả chuỗi; chênh trong dung sai
    thì không ép thứ tự. Frame lân cận (±{WINDOW}) đúng thứ tự được ghi làm bằng chứng thay đổi đột ngột, nhưng
    không thay quy ước: đảo ở mọi frame vẫn bị báo. Không có lông mày và mắt để lấy hướng, sống mũi gần vuông
    góc với trục đang dùng (độ trải dưới {MIN_ALIGNMENT}), hoặc còn dưới {MIN_POINTS} điểm hợp lệ thì không đánh
    giá được."""

    id = "DMS_006_NOSE_ORDER"
    labels = (dms_face.NOSE,)
    ROLL_LIMIT = 15
    TOLERANCE_PX = 2.0
    TOLERANCE_SPAN = 0.02
    MIN_ALIGNMENT = 0.5
    MIN_POINTS = 3
    WINDOW = 2

    def check(self, job, ctx):
        results = {}
        for frame, ff in dms_face.faces(job).items():
            for s, why in ff.unassigned:
                if s.label == dms_face.NOSE and not ctx.hidden(s):
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": "face_matching"})
            for face in ff.faces:
                s = face.parts.get(dms_face.NOSE)
                if s is not None and not ctx.hidden(s):
                    results[(frame, face.key)] = (face, s, self._judge(face, s))
        for (frame, key), (face, s, r) in results.items():
            if r["status"] == "warning":   # nearby frames of the same person: was the order fine there?
                near = [results.get((o.frame, o.key)) for o in dms_face.neighbours(job, face, self.WINDOW)]
                ok = sorted(n[0].frame for n in near if n and n[2]["status"] == "pass")
                r["measures"]["neighbours_in_order"] = ok
                if ok:
                    r["message"] += f" (frame {', '.join(map(str, ok))} cùng người đúng thứ tự: thay đổi đột ngột)"
            yield Finding(r["message"], frame, s, r.get("points", []),
                          status="violation" if r["status"] == "warning" else r["status"], measures=r["measures"])

    def _axis(self, face):
        down = dms_face.face_down(face, use_nose=False)   # eyebrows -> eyes only: never from the nose being checked
        if down is None:
            return None
        (dx, dy), source = down
        roll = math.degrees(math.atan2(-dx, dy))
        if abs(roll) <= self.ROLL_LIMIT:
            return (0.0, 1.0), "tọa độ Y của ảnh", roll
        return (dx, dy), f"trục dọc của khuôn mặt (đầu nghiêng {roll:.0f}°, theo {source})", roll

    def _judge(self, face, s):
        names = dms_face.NOSE_IDS
        xy = {p.name: (p.x, p.y) for p in s.points if p.name in names and not p.outside and not p.occluded
              and math.isfinite(p.x) and math.isfinite(p.y)}
        order = [n for n in names if n in xy]
        m = {"skipped": [n for n in names if n not in xy], "expected": "trên → dưới (10 → 13)"}
        if len(order) < self.MIN_POINTS:
            return {"status": "not_evaluable", "measures": m,
                    "message": f"Không đánh giá được: chỉ còn {len(order)} điểm hợp lệ (cần {self.MIN_POINTS})"}
        axis = self._axis(face)
        if axis is None:
            return {"status": "not_evaluable", "measures": {**m, "reason": "no_reference"},
                    "message": "Không đánh giá được: không có lông mày và mắt để xác định hướng trên → dưới độc lập "
                               "với thứ tự đang kiểm"}
        (ux, uy), axis_name, roll = axis
        values = [xy[n][0] * ux + xy[n][1] * uy for n in order]
        span = max(values) - min(values)
        diameter = max(distance(xy[a], xy[b]) for a in order for b in order)
        tol = max(self.TOLERANCE_PX, self.TOLERANCE_SPAN * span)
        m.update(axis=axis_name, roll_deg=round(roll, 1), tolerance=round(tol, 1),
                 values={n: round(v, 1) for n, v in zip(order, values)},
                 alignment=round(span / diameter, 3) if diameter else 0.0)
        if diameter == 0 or span / diameter < self.MIN_ALIGNMENT:
            return {"status": "not_evaluable", "measures": m,
                    "message": f"Không đánh giá được: sống mũi gần vuông góc với {axis_name} (đầu xoay mạnh?)"}
        steps = [values[i + 1] - values[i] for i in range(len(values) - 1)]
        back = self.sequence_breaks(values, tol)
        ties = [i for i, d in enumerate(steps) if abs(d) <= tol]
        m["about_equal"] = [f"{order[i]}~{order[i + 1]}" for i in ties]
        coord = "Y" if axis_name.startswith("tọa độ Y") else "vị trí"
        listing = ", ".join(f"{n}={v:.0f}" for n, v in zip(order, values))
        if not back:
            if len(ties) == len(steps):
                return {"status": "not_evaluable", "measures": m,
                        "message": f"Không đánh giá được: các điểm có {coord} gần bằng nhau (dung sai {tol:.1f} px)"}
            note = f" (điểm {', '.join(m['about_equal'])} gần bằng nhau, không ép thứ tự)" if ties else ""
            return {"status": "pass", "measures": m, "message": f"Thứ tự sống mũi đúng từ trên xuống{note}"}
        if len(back) == len(steps):
            seen = " → ".join(n for _, n in sorted(zip(values, order)))
            m.update(kind="reversed", suspects=list(order), observed_order=seen)
            return {"status": "warning", "measures": m, "points": list(order),
                    "message": f"Sống mũi bị đánh số ngược: theo {axis_name}, {listing}; từ trên xuống thực tế là "
                               f"{seen}, quy ước là {' → '.join(order)} (10 ở đầu trên, 13 ở đầu dưới)"}
        pairs = [(order[i], order[i + 1]) for i in back]
        suspects = [order[i] for i in self.misplaced(values, tol)]
        m.update(kind="misplaced", reversed_pairs=[f"{a}↔{b}" for a, b in pairs], suspects=suspects)
        detail = "; ".join(f"{a}={values[order.index(a)]:.0f} > {b}={values[order.index(b)]:.0f}" for a, b in pairs)
        names_in_pairs = {n for p in pairs for n in p}
        who = (f"nghi điểm {', '.join(suspects)} đặt sai chỗ" if len(set(suspects)) < len(names_in_pairs) or
               len(pairs) > 1 else "không xác định được điểm nào trong cặp đặt sai")
        return {"status": "warning", "measures": m, "points": sorted(names_in_pairs | set(suspects), key=int),
                "message": f"Điểm sống mũi sai thứ tự trên → dưới theo {axis_name}: {listing}; cặp bị đảo "
                           f"{', '.join(f'{a}↔{b}' for a, b in pairs)} ({detail}); {who}"}
