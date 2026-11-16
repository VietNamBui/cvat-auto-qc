import statistics

from qc import dms_face
from qc.algorithms import PointLineDistanceMixin, StatisticalOutlierMixin
from qc.model import Finding
from qc.rules.base import Rule


class Dms004NoseStraight(Rule, PointLineDistanceMixin, StatisticalOutlierMixin):
    """DMS-004. Đo khoảng cách vuông góc từ điểm 11 và 12 tới đường nối 10–13, chia cho chiều dài sống mũi
    (không phụ thuộc cỡ mặt). Không đặt ngưỡng cố định: độ lệch được so với (1) cùng điểm trên mọi sống mũi
    của job (robust z-score theo MAD, sàn nhiễu {NOISE_FLOOR_PX} px, cần ít nhất {MIN_SAMPLES} mẫu) và (2) cùng
    người ở các frame cách tối đa {WINDOW} frame (cần {MIN_NEIGHBOURS}); |z| > {Z_LIMIT} là bất thường. Frame lân
    cận xác nhận (nghi ngờ cao) hoặc giải thích là tư thế; sống mũi cong đều trong cả job là bình thường. Điểm
    nghi vấn là điểm mà bỏ nó đi thì các điểm còn lại thẳng hàng nhất, nên cả 10 hoặc 13 (đường tham chiếu sai)
    cũng được chỉ ra. Thiếu 10 hoặc 13, còn dưới 3 điểm, hoặc 10 và 13 gần trùng nhau thì không đánh giá
    được. Bốn điểm sai nhưng vẫn thẳng hàng thì rule này không phát hiện được."""

    id = "DMS_004_NOSE_STRAIGHT"
    labels = (dms_face.NOSE,)
    # Same convention as DMS-003: 3.5 = modified z-score cut-off of Iglewicz & Hoaglin (1993);
    # 2 px = annotation click precision. Provisional until calibrated on reviewed data.
    Z_LIMIT = 3.5
    NOISE_FLOOR_PX = 2.0
    MIN_SAMPLES = 8
    WINDOW = 2
    MIN_NEIGHBOURS = 2

    def check(self, job, ctx):
        faces, values, feats = {}, {}, {}
        for frame, ff in dms_face.faces(job).items():
            for s, why in ff.unassigned:
                if s.label == dms_face.NOSE and not ctx.hidden(s):
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": "face_matching"})
            for face in ff.faces:
                s = face.parts.get(dms_face.NOSE)
                if s is None or ctx.hidden(s):
                    continue
                f = dms_face.nose_features(job, face)
                if not f["ok"]:
                    yield Finding(f"Không đánh giá được: {f['reason']}", frame, s, status="not_evaluable",
                                  measures={"reason": f["reason"], "skipped": f.get("skipped", [])})
                    continue
                key = (frame, face.key)
                faces[key], feats[key], values[key] = s, f, dict(f["deviation"])
        if not values:
            return
        floor = self.NOISE_FLOOR_PX / statistics.median(f["length"] for f in feats.values())
        scores = dms_face.outlier_scores(job, values, floor, self.WINDOW, self.MIN_SAMPLES, self.MIN_NEIGHBOURS,
                                         self.Z_LIMIT)
        for key, s in faces.items():
            yield self._finding(s, feats[key], scores[key])

    def _finding(self, s, f, scored):
        v = dms_face.outlier_verdict(scored, self.Z_LIMIT)
        length = f["length"]
        measures = {"length_px": length, "deviation": {n: round(x, 3) for n, x in f["deviation"].items()},
                    "deviation_px": {n: round(x * length, 1) for n, x in f["deviation"].items()},
                    "rest_when_removed": {n: round(x, 3) for n, x in f["without"].items()}, "skipped": f["skipped"],
                    "z_job": {n: round(x["z"], 2) for n, x in scored.items() if "z" in x},
                    "z_neighbours": {n: round(x["zt"], 2) for n, x in scored.items() if "zt" in x},
                    "neighbour_frames": next(iter(scored.values())).get("neighbours", [])}
        if v["status"] == "not_evaluable":
            return Finding(f"Không đánh giá được: chưa đủ mẫu (cần {self.MIN_SAMPLES} sống mũi trong job hoặc "
                           f"{self.MIN_NEIGHBOURS} frame lân cận cùng người)", s.frame, s, status="not_evaluable",
                           measures=measures)
        if v["status"] == "pass":
            note = (f" (điểm {', '.join(v['pose_like'])} lệch hơn phần lớn job nhưng giống các frame lân cận, có "
                    "thể do tư thế)") if v["pose_like"] else ""
            return Finding("Sống mũi gần thẳng hàng" + note, s.frame, s, status="pass", measures=measures)
        m = v["measures"][0]
        x = scored[m]
        culprit = min(f["without"], key=f["without"].get)   # removing it leaves the straightest line
        parts = [f"điểm {m} lệch {abs(f['deviation'][m]) * length:.0f} px ({f['deviation'][m]:+.3f} × chiều dài "
                 f"sống mũi {length:.0f} px) khỏi đường nối 10–13"]
        if "z" in x:
            parts.append(f"trung vị cùng điểm trong job {x['median']:+.3f} (z = {x['z']:.1f}, {x['n']} mẫu)")
        if "zt" in x:
            parts.append(f"khác cùng người ở frame {', '.join(map(str, x['neighbours']))} (z = {x['zt']:.1f})")
        else:
            parts.append("không có đủ frame lân cận cùng người để đối chiếu")
        if culprit in (dms_face.NOSE_IDS[0], dms_face.NOSE_IDS[-1]):
            who = (f"bỏ điểm {culprit} thì các điểm còn lại thẳng hàng: đường tham chiếu 10–13 có thể sai vì điểm "
                   f"{culprit}")
        else:
            who = f"nghi điểm {culprit}"
        measures.update(suspect=culprit, measure=m, confidence=v["confidence"])
        return Finding("Sống mũi không thẳng: " + "; ".join(parts) + f"; {who} (mức nghi ngờ {v['confidence']})",
                       s.frame, s, sorted({culprit, m}, key=int), measures=measures)
