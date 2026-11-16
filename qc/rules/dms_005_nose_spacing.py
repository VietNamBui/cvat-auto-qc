import statistics

from qc import dms_face
from qc.algorithms import AngleVectorMixin, EuclideanDistanceMixin, StatisticalOutlierMixin
from qc.model import Finding
from qc.rules.base import Rule


class Dms005NoseSpacing(Rule, EuclideanDistanceMixin, AngleVectorMixin, StatisticalOutlierMixin):
    """DMS-005. Chiếu 10, 11, 12, 13 lên đường 10–13 và lấy ba đoạn dọc sống mũi (10–11, 11–12, 12–13) theo tỷ lệ
    chiều dài sống mũi: không phụ thuộc cỡ mặt (mặt tiến gần camera thì cả ba cùng tăng, tỷ lệ không đổi), và
    độ lệch ngang của một điểm thuộc DMS-004 chứ không làm đoạn dài ra ở đây. Không bắt ba đoạn bằng nhau và
    không dùng ngưỡng CV cố định: tỷ lệ mỗi đoạn được so với (1) cùng đoạn trên mọi sống mũi của job (robust
    z-score, sàn nhiễu {NOISE_FLOOR_PX} px, cần {MIN_SAMPLES} mẫu), nên phối cảnh khiến các đoạn khác nhau đều đặn
    là bình thường, và (2) cùng người ở các frame cách tối đa {WINDOW} frame; |z| > {Z_LIMIT} là bất thường.
    Báo kèm khoảng cách Euclid và hệ số biến thiên (CV) để tham khảo. Hai đoạn kề nhau lệch ngược chiều thì
    điểm chung của chúng bị nghi. Cần đủ 4 điểm hợp lệ; điểm sai thứ tự (DMS-006) thì không đánh giá."""

    id = "DMS_005_NOSE_SPACING"
    labels = (dms_face.NOSE,)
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
                why = f.get("reason") if not f["ok"] else (
                    None if "spacing" in f else "cần đủ 4 điểm 10–13 hợp lệ")
                if why is None and any(x <= 0 for x in f["spacing"].values()):
                    why = "các điểm sống mũi sai thứ tự (xem DMS-006)"
                if why:
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": why, "skipped": f.get("skipped", [])})
                    continue
                key = (frame, face.key)
                faces[key], feats[key], values[key] = s, f, dict(f["spacing"])
        if not values:
            return
        floor = self.NOISE_FLOOR_PX / statistics.median(f["length"] for f in feats.values())
        scores = dms_face.outlier_scores(job, values, floor, self.WINDOW, self.MIN_SAMPLES, self.MIN_NEIGHBOURS,
                                         self.Z_LIMIT)
        for key, s in faces.items():
            yield self._finding(s, feats[key], scores[key])

    def _finding(self, s, f, scored):
        v = dms_face.outlier_verdict(scored, self.Z_LIMIT)
        measures = {"length_px": f["length"], "spacing": {k: round(x, 3) for k, x in f["spacing"].items()},
                    "distances_px": f["distances"], "cv": f["cv"],
                    "median_job": {k: round(x["median"], 3) for k, x in scored.items() if "median" in x},
                    "z_job": {k: round(x["z"], 2) for k, x in scored.items() if "z" in x},
                    "z_neighbours": {k: round(x["zt"], 2) for k, x in scored.items() if "zt" in x},
                    "neighbour_frames": next(iter(scored.values())).get("neighbours", [])}
        dist = " / ".join(f"{x:.0f}" for x in f["distances"].values())
        if v["status"] == "not_evaluable":
            return Finding(f"Không đánh giá được: chưa đủ mẫu (cần {self.MIN_SAMPLES} sống mũi trong job hoặc "
                           f"{self.MIN_NEIGHBOURS} frame lân cận cùng người)", s.frame, s, status="not_evaluable",
                           measures=measures)
        if v["status"] == "pass":
            note = (f" (đoạn {', '.join(v['pose_like'])} khác phần lớn job nhưng giống các frame lân cận, có thể do "
                    "tư thế)") if v["pose_like"] else ""
            return Finding(f"Khoảng cách các điểm sống mũi hợp lý ({dist} px)" + note, s.frame, s, status="pass",
                           measures=measures)
        flagged = v["measures"]
        seg = flagged[0]
        x = scored[seg]
        ref = x.get("median")
        delta = {k: scored[k]["value"] - (scored[k].get("median", scored[k]["value"])) for k in scored}
        suspects = self._suspects(flagged, delta)
        kind = "quá ngắn" if delta[seg] < 0 else "quá dài"
        parts = [f"đoạn {seg} {kind}: chiếm {x['value']:.2f} chiều dài sống mũi"
                 + (f" (trung vị job {ref:.2f}, z = {x['z']:.1f})" if "z" in x else "")]
        if "zt" in x:
            parts.append(f"khác cùng người ở frame {', '.join(map(str, x['neighbours']))} (z = {x['zt']:.1f})")
        else:
            parts.append("không có đủ frame lân cận cùng người để đối chiếu")
        parts.append(f"khoảng cách 10–11 / 11–12 / 12–13 = {dist} px (CV {f['cv']})")
        measures.update(segments=flagged, suspects=suspects, confidence=v["confidence"])
        return Finding("Khoảng cách các điểm sống mũi bất thường: " + "; ".join(parts) +
                       f"; nghi điểm {', '.join(suspects)} (mức nghi ngờ {v['confidence']})", s.frame, s,
                       suspects, measures=measures)

    @staticmethod
    def _suspects(flagged, delta):
        """Two neighbouring segments off in opposite ways share the misplaced point; otherwise the ends
        of the most unusual segment."""
        segs = list(delta)
        for i in range(len(segs) - 1):
            a, b = segs[i], segs[i + 1]
            if (a in flagged or b in flagged) and delta[a] * delta[b] < 0 and \
                    min(abs(delta[a]), abs(delta[b])) > 0.5 * max(abs(delta[a]), abs(delta[b])):
                return [a.split("-")[1]]
        return flagged[0].split("-")
