import statistics

from qc import dms_face
from qc.algorithms import AngleVectorMixin, StatisticalOutlierMixin
from qc.model import Finding
from qc.rules.base import Rule


class Dms015LipCorrespondence(Rule, AngleVectorMixin, StatisticalOutlierMixin):
    """DMS-015. Mỗi cặp điểm trên / dưới phải ở cùng vị trí THEO CHIỀU NGANG của miệng (chiếu lên trục miệng), kể
    cả khi miệng mở; không bắt các cặp có cùng độ mở hay cùng tọa độ x. Môi ngoài: (31,41), (32,40), (33,39),
    (34,38), (35,37); môi trong: (43,47), (44,48), (45,49). (1) Điều kiện trực tiếp: một điểm phải nằm ngang với
    điểm đối diện của nó gần hơn với bất kỳ điểm nào khác của viền đối diện (kể cả hai mép), quá dung sai
    max({PRECISION_PX} px, {TOLERANCE_SPAN} × chiều rộng viền môi); ví dụ 48 nằm ngang với 45 hơn là với 44.
    (2) Lệch ngang nhỏ hơn: độ lệch ngang của mỗi cặp / chiều rộng viền môi so với cả job (robust z-score theo
    MAD, sàn nhiễu {NOISE_FLOOR_PX} px, cần {MIN_SAMPLES} mẫu) và với cùng người ở các frame cách tối đa {WINDOW}
    frame; |z| > {Z_LIMIT} là bất thường, giống frame lân cận (cười, nói kéo dài) thì không báo. Điểm nghi = điểm
    của cặp có vị trí (tỉ lệ giữa hai mép) khác thường hơn. Không xét khoảng cách khi miệng đóng (DMS-014), thứ
    tự / tự cắt (DMS-013: có lỗi thì không đánh giá ở đây), mép miệng (DMS-012); lệch DỌC của một điểm môi là
    việc của DMS-016."""

    id = "DMS_015_LIP_CORRESPONDENCE"
    labels = dms_face.MOUTH
    PRECISION_PX = dms_face.EYE_PRECISION_PX
    TOLERANCE_SPAN = dms_face.EYE_TOLERANCE_SPAN
    Z_LIMIT = 3.5
    NOISE_FLOOR_PX = 2.0
    MIN_SAMPLES = 8
    WINDOW = 2
    MIN_NEIGHBOURS = 2

    def check(self, job, ctx):
        for label in self.labels:
            yield from self._label(job, ctx, label)

    def _label(self, job, ctx, label):
        lay = dms_face.MOUTH_LAYOUT[label]
        values, info = {}, {}
        for frame, ff in dms_face.faces(job).items():
            for s, why in ff.unassigned:
                if s.label == label and not ctx.hidden(s):
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": "face_matching"})
            for face in ff.faces:
                s = face.parts.get(label)
                if s is None or ctx.hidden(s):
                    continue
                mf = dms_face.mouth_features(job, face)
                p = mf["parts"][label]
                why = None
                if not mf["ok"] or not p.get("ok"):
                    why = p.get("reason") or mf.get("reason")
                elif len(p["pairs"]) < len(lay["pairs"]):
                    why = f"thiếu hoặc che điểm {', '.join(p['missing'])} của các cặp môi trên / dưới"
                elif not p["corners"]["ok"] or p["role"] == "reversed":
                    why = "mép miệng sai vị trí (xem DMS-012)"
                elif not p["order_ok"] or not p["contour_ok"]:
                    why = f"viền {label} sai thứ tự / tự cắt (xem DMS-013)"
                if why:
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": why, "missing": p.get("missing", [])})
                    continue
                direct = self._direct(p, lay)
                if direct:
                    yield direct(s)
                    continue
                t, w = p["t"], p["width"]
                left, right = t[lay["left"]], t[lay["right"]]
                vals = {k: x["along"] / w for k, x in p["pairs"].items()}
                vals.update({f"f{n}": (t[n] - left) / (right - left) for pair in lay["pairs"] for n in pair})
                key = (frame, face.key)
                values[key], info[key] = vals, (s, p)
        if not values:
            return
        floor = self.NOISE_FLOOR_PX / statistics.median(p["width"] for _, p in info.values())
        scores = dms_face.outlier_scores(job, values, floor, self.WINDOW, self.MIN_SAMPLES, self.MIN_NEIGHBOURS,
                                         self.Z_LIMIT)
        for key, (s, p) in info.items():
            yield self._statistical(s, p, values[key], scores[key], lay)

    def _direct(self, p, lay):
        """A point nearer (along the mouth) to another point of the opposite lip than to its own partner."""
        t, tol = p["t"], p["tol"]
        upper = [lay["left"], *[a for a, _ in lay["pairs"]], lay["right"]]
        lower = [lay["left"], *[b for _, b in lay["pairs"]], lay["right"]]
        partner = {a: b for a, b in lay["pairs"]} | {b: a for a, b in lay["pairs"]}
        bad = []
        for n, other in [(b, upper) for _, b in lay["pairs"]] + [(a, lower) for a, _ in lay["pairs"]]:
            own = abs(t[n] - t[partner[n]])
            nearest = min((m for m in other if m != partner[n]), key=lambda m: abs(t[n] - t[m]))
            if abs(t[n] - t[nearest]) + tol < own:
                bad.append((n, partner[n], nearest, own, abs(t[n] - t[nearest])))
        if not bad:
            return None
        n, mate, nearest, own, near = max(bad, key=lambda b: b[3] - b[4])
        up = n if n in {a for a, _ in lay["pairs"]} else mate
        m = {"kind": "direct", "pair": f"{up}-{partner[up]}", "suspect": n, "aligned_with": nearest,
             "along_offset_px": {k: round(x["along"], 1) for k, x in p["pairs"].items()},
             "tolerance_px": round(tol, 1), "width_px": round(p["width"], 1),
             "position_on_axis": {k: round(v, 1) for k, v in sorted(t.items(), key=lambda kv: int(kv[0]))}}
        text = (f"điểm {n} nằm ngang với {nearest} ({near:.0f} px theo trục miệng) hơn là với điểm đối diện {mate} "
                f"({own:.0f} px): cặp {min(n, mate, key=int)}-{max(n, mate, key=int)} không còn tương ứng")
        if len(bad) > 1:
            text += "; " + ", ".join(f"{b[0]} cũng lệch khỏi {b[1]}" for b in bad if b[0] != n)
        return lambda s: Finding(text, s.frame, s, sorted({n, mate}, key=int), measures=m)

    def _statistical(self, s, p, vals, scored, lay):
        pair_keys = [f"{a}-{b}" for a, b in lay["pairs"]]
        v = dms_face.outlier_verdict({k: scored[k] for k in pair_keys}, self.Z_LIMIT)
        w = p["width"]
        m = {"along_offset_px": {k: round(vals[k] * w, 1) for k in pair_keys},
             "along_offset_ratio": {k: round(vals[k], 3) for k in pair_keys}, "width_px": round(w, 1),
             "z_job": {k: round(scored[k]["z"], 2) for k in pair_keys if "z" in scored[k]},
             "z_neighbours": {k: round(scored[k]["zt"], 2) for k in pair_keys if "zt" in scored[k]},
             "neighbour_frames": scored[pair_keys[0]].get("neighbours", [])}
        if v["status"] == "not_evaluable":
            return Finding(f"Không đánh giá được: chưa đủ mẫu (cần {self.MIN_SAMPLES} mẫu cùng label trong job hoặc "
                           f"{self.MIN_NEIGHBOURS} frame lân cận cùng người)", s.frame, s, status="not_evaluable",
                           measures=m)
        if v["status"] == "pass":
            note = (f" (cặp {', '.join(v['pose_like'])} lệch hơn phần lớn job nhưng giống frame lân cận: có thể do "
                    "cười / nói / tư thế)") if v["pose_like"] else ""
            return Finding("Ba cặp môi trên / dưới tương ứng theo chiều ngang" + note, s.frame, s, status="pass",
                           measures=m)
        k = v["measures"][0]
        a, b = k.split("-")
        za, zb = (abs(scored[f"f{x}"].get("zt", scored[f"f{x}"].get("z", 0)) or 0) for x in (a, b))
        suspect = a if za > zb else b if zb > za else None
        x = scored[k]
        z = ([f"z job = {x['z']:.1f}"] if "z" in x else []) + ([f"z lân cận = {x['zt']:.1f}"] if "zt" in x else [])
        near = m["neighbour_frames"]
        who = (f"nghi điểm {suspect} (vị trí giữa hai mép khác thường hơn)" if suspect else
               "không xác định được điểm nào trong cặp lệch")
        m.update(pair=k, suspect=suspect, confidence=v["confidence"])
        return Finding(f"Cặp {k} lệch ngang {vals[k] * w:+.0f} px ({vals[k]:+.3f} × chiều rộng viền môi; "
                       f"{', '.join(z)}) so với " + (f"cùng người ở frame {', '.join(map(str, near))}" if near else
                                                    "cả job") +
                       f"; {who} (mức nghi ngờ {v['confidence']})", s.frame, s, [suspect] if suspect else [a, b],
                       measures=m)
