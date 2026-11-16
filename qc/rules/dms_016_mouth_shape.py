import statistics

from qc import dms_face
from qc.algorithms import GeometricRegistrationMixin, ObjectMatchingMixin, StatisticalOutlierMixin
from qc.geometry import distance
from qc.model import Finding
from qc.rules.base import Rule

OUT, INN = dms_face.LIP_OUTER, dms_face.LIP_INNER
GROUPS = {"30": None, "36": None, **{n: "outer_upper" for n in ("31", "32", "33", "34", "35")},
          **{n: "outer_lower" for n in ("37", "38", "39", "40", "41")}, "42": None, "46": None,
          **{n: "inner_upper" for n in ("43", "44", "45")}, **{n: "inner_lower" for n in ("47", "48", "49")}}
INNER_PAIR_POINTS = {n for pair in dms_face.INNER_LIP_PAIRS for n in pair}
# points with an upper / lower partner: their sideways offset is DMS-015's, only the vertical one is judged here
PAIR_POINTS = INNER_PAIR_POINTS | {n for pair in dms_face.MOUTH_LAYOUT[OUT]["pairs"] for n in pair}


class Dms016MouthShape(Rule, GeometricRegistrationMixin, StatisticalOutlierMixin, ObjectMatchingMixin):
    """DMS-016. Hình dạng cả miệng (12 điểm môi ngoài + 8 điểm môi trong khi dùng được), so với CHÍNH MIỆNG ĐÓ ở
    các frame lân cận (cùng người, cách tối đa {WINDOW} frame, cần {MIN_NEIGHBOURS}, bỏ các frame đã bất thường) và
    với cả job (cần {MIN_SAMPLES} mẫu). Hình miệng tham chiếu (trung vị sau căn chỉnh) được khớp vào miệng đang
    xét bằng phép đồng dạng (dời, xoay, co giãn cả miệng: quay đầu, tiến gần camera) cộng độ mở riêng của từng
    viền (môi trên / dưới, ngoài / trong: nói, mở / đóng miệng); mỗi điểm được kiểm bằng cách khớp bằng các điểm
    còn lại rồi đo nó lệch bao nhiêu (như DMS-010), chia chiều rộng miệng, robust z-score theo MAD từng điểm
    trên cả job với sàn nhiễu {NOISE_FLOOR_PX} px. |z| > {Z_LIMIT} so với frame lân cận VÀ so với cả job là bất
    thường. Nhiều điểm sai cùng lúc: điểm có bằng chứng mạnh nhất được bỏ khỏi phép khớp rồi các điểm còn lại
    được chấm lại theo cùng thang; điểm vẫn bất thường là một lỗi riêng (tối đa {MAX_SUSPECTS} điểm), điểm hết
    bất thường chỉ là ảnh hưởng theo. Các điểm có cặp trên / dưới (môi ngoài 31–35 / 37–41, môi trong 43–45 /
    47–49) chỉ xét lệch DỌC (lệch ngang thuộc DMS-015); mép miệng xét cả hai chiều. Không xét lại mép miệng ở
    cực trị (DMS-012), thứ tự / tự cắt (DMS-013: có lỗi thì phần đó không đánh giá), khoảng cách khi miệng đóng
    (DMS-014). Môi trong ở frame tham chiếu đang khép thì không biết nó mở thế nào: bỏ các điểm cặp môi trong.
    Không đủ frame lân cận gần về thời gian, thiếu / che điểm môi ngoài: không đánh giá được. Cười đột ngột trong
    một frame (mép miệng nhếch lên) có thể bị báo; cùng một lỗi ở mọi frame thì không bắt được."""

    id = "DMS_016_MOUTH_SHAPE"
    labels = dms_face.MOUTH
    Z_LIMIT = 3.5
    NOISE_FLOOR_PX = 2.0
    MIN_SAMPLES = 8
    WINDOW = 2
    MIN_NEIGHBOURS = 2
    MAX_SUSPECTS = 3
    SHAPE_INLIER = dms_face.TYPICAL_INLIER

    def check(self, job, ctx):
        items, blocked = {}, []
        for frame, ff in dms_face.faces(job).items():
            for s, why in ff.unassigned:
                if s.label in self.labels and not ctx.hidden(s):
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": "face_matching"})
            for face in ff.faces:
                shapes = {lb: face.parts.get(lb) for lb in self.labels}
                shapes = {lb: s for lb, s in shapes.items() if s is not None and not ctx.hidden(s)}
                if not shapes:
                    continue
                mf = dms_face.mouth_features(job, face)
                why_out = self._unusable(mf, OUT)
                if why_out:
                    blocked += [(s, why_out) for s in shapes.values()]
                    continue
                why_in = self._unusable(mf, INN) if INN in shapes else "không có môi trong"
                xy = dict(mf["parts"][OUT]["xy"])
                if why_in is None:
                    xy.update(mf["parts"][INN]["xy"])
                items[(frame, face.key)] = {"face": face, "shapes": shapes, "mf": mf, "xy": xy, "why_in": why_in,
                                            "width": mf["parts"][OUT]["width"]}
        for s, why in blocked:
            yield Finding(f"Không đánh giá được: {why}", s.frame, s, status="not_evaluable", measures={"reason": why})
        if items:
            yield from self._score(job, items)

    @staticmethod
    def _unusable(mf, label):
        p = mf["parts"].get(label, {})
        if not mf["ok"] or not p.get("ok"):
            return p.get("reason") or mf.get("reason")
        if p["missing"]:
            return f"thiếu hoặc che điểm {', '.join(p['missing'])} của {label}"
        if not p["corners"]["ok"] or p["role"] == "reversed":
            return f"mép {label} sai vị trí (xem DMS-012)"
        if not p["order_ok"] or not p["contour_ok"]:
            return f"viền {label} sai thứ tự / tự cắt (xem DMS-013)"
        return None

    # ------------------------------------------------------------------ measures
    @staticmethod
    def _local(xy):
        """Points in the mouth's own frame: origin between 30 and 36, x from 30 to 36, y across."""
        o, i = xy["30"], xy["36"]
        w = distance(o, i)
        u = ((i[0] - o[0]) / w, (i[1] - o[1]) / w)
        mx, my = (o[0] + i[0]) / 2, (o[1] + i[1]) / 2
        return {n: ((p[0] - mx) * u[0] + (p[1] - my) * u[1], -(p[0] - mx) * u[1] + (p[1] - my) * u[0])
                for n, p in xy.items()}

    def _reference(self, shapes):
        """(local median mouth, inner lip usable) or (None, why)."""
        common = set.intersection(*(set(s) for s in shapes))
        ref = self.median_shape([{n: s[n] for n in common} for s in shapes], self.SHAPE_INLIER, min_points=6)
        if not ref or "30" not in ref or "36" not in ref:
            return None, "không dựng được hình miệng tham chiếu"
        local = self._local(ref)
        inner_ok = all(n in local for n in INNER_PAIR_POINTS)
        if inner_ok:     # inner lips closed in the reference: how far they open is unknown
            gap = max(abs(local[b][1] - local[a][1]) for a, b in dms_face.INNER_LIP_PAIRS)
            inner_ok = gap >= 2 * self.NOISE_FLOOR_PX
        if not inner_ok:
            local = {n: p for n, p in local.items() if n not in INNER_PAIR_POINTS}
        return local, inner_ok

    def _residuals(self, local, it, without=()):
        """{point: residual / mouth width}: leave-one-out on the points of `local` minus `without` (a point
        already found wrong no longer bends the fits); vertical part only for the points with a partner."""
        names = [n for n in local if n in it["xy"] and n not in without]
        if len(names) < 6:
            return None
        res = self.leave_one_out_residuals([local[n] for n in names], [it["xy"][n] for n in names],
                                           [GROUPS[n] for n in names])
        if res is None:
            return None
        down = it["mf"]["down"]
        out = {}
        for n, (dx, dy) in zip(names, res):
            r = abs(dx * down[0] + dy * down[1]) if n in PAIR_POINTS else (dx * dx + dy * dy) ** 0.5
            out[n] = r / it["width"]
        return out

    def _stats(self, residuals: dict, floor):
        """{point: (median, scale)} over the job (robust: median and 1.4826 x MAD, at least the noise floor)."""
        out = {}
        for n in {n for r in residuals.values() for n in r}:
            vals = [r[n] for r in residuals.values() if n in r]
            if len(vals) >= self.MIN_SAMPLES:
                med = statistics.median(vals)
                out[n] = (med, max(1.4826 * statistics.median(abs(v - med) for v in vals), floor))
        return out

    @staticmethod
    def _z(res, stats):
        return {n: (r - stats[n][0]) / stats[n][1] for n, r in (res or {}).items() if n in stats}

    def _score(self, job, items):
        floor = self.NOISE_FLOOR_PX / statistics.median(it["width"] for it in items.values())
        job_local, res_job = None, {}
        if len(items) >= self.MIN_SAMPLES:
            job_local, _ = self._reference([it["xy"] for it in items.values()])
            if job_local:
                for k, it in items.items():
                    r = self._residuals(job_local, it)
                    if r:
                        res_job[k] = r
        stats_job = self._stats(res_job, floor)
        suspect = {k for k, r in res_job.items() if any(z > self.Z_LIMIT for z in self._z(r, stats_job).values())}
        res_t = {}
        for k, it in items.items():
            refs = [(o.frame, o.key) for o in dms_face.neighbours(job, it["face"], self.WINDOW)]
            refs = [r for r in refs if r in items and r not in suspect]
            it["refs"] = sorted(r[0] for r in refs)
            if len(refs) < self.MIN_NEIGHBOURS:
                it["why"] = (f"không có đủ {self.MIN_NEIGHBOURS} frame lân cận cùng người (cách tối đa {self.WINDOW} "
                             "frame); không giả định miệng liên tục giữa các frame xa nhau")
                continue
            local, inner_ok = self._reference([items[r]["xy"] for r in refs])
            if local is None:
                it["why"] = inner_ok
                continue
            it["local_t"] = local
            it["inner_ref_closed"] = not inner_ok and it["why_in"] is None
            r = self._residuals(local, it)
            if r:
                res_t[k] = r
        stats_t = self._stats(res_t, floor)
        for k, it in items.items():
            yield from self._decide(it, res_t.get(k), job_local if k in res_job else None, stats_job, stats_t)

    # ------------------------------------------------------------------ decision
    def _suspects(self, it, res, job_local, stats_job, stats_t):
        """Wrong points one after the other: the strongest is taken out of the fits, the others are scored
        again on the same scale; stops when nothing stays abnormal. Returns (suspects, first-pass flagged)."""
        job_ok = job_local is not None and bool(stats_job)
        out, without = [], []
        r_t = res
        r_j = self._residuals(job_local, it) if job_ok else None
        first = None
        while len(out) < self.MAX_SUSPECTS:
            zt, zj = self._z(r_t, stats_t), self._z(r_j, stats_job)
            flagged = [n for n, z in zt.items() if z > self.Z_LIMIT and (zj.get(n, 0) > self.Z_LIMIT or not job_ok)]
            if first is None:
                first = flagged
            if not flagged:
                break
            n = max(flagged, key=zt.get)
            out.append({"point": n, "px": r_t[n] * it["width"], "ratio": r_t[n], "zt": zt[n], "zj": zj.get(n)})
            without.append(n)
            r_t = self._residuals(it["local_t"], it, without)
            r_j = self._residuals(job_local, it, without) if job_ok else None
            if r_t is None:
                break
        return out, first or [], job_ok

    def _decide(self, it, res, job_local, stats_job, stats_t):
        shapes = it["shapes"]
        zt0 = self._z(res, stats_t)
        if res is None or not zt0:
            why = it.get("why") or f"job có dưới {self.MIN_SAMPLES} miệng đủ điểm để chấm phần dư"
            for s in shapes.values():
                yield Finding(f"Không đánh giá được: {why}", s.frame, s, status="not_evaluable", measures={"reason": why})
            return
        width = it["width"]
        zj0 = self._z(self._residuals(job_local, it), stats_job) if job_local is not None else {}
        m = {"mouth_width_px": round(width, 1), "reference_frames": it["refs"],
             "residual_px": {n: round(r * width, 1) for n, r in sorted(res.items(), key=lambda kv: int(kv[0]))},
             "z_neighbours": {n: round(z, 2) for n, z in sorted(zt0.items(), key=lambda kv: int(kv[0]))},
             "z_job": {n: round(z, 2) for n, z in sorted(zj0.items(), key=lambda kv: int(kv[0]))}}
        suspects, first, job_ok = self._suspects(it, res, job_local, stats_job, stats_t)
        notes = []
        if it["why_in"] and INN in shapes:
            notes.append(f"môi trong không đánh giá: {it['why_in']}")
        if it.get("inner_ref_closed"):
            notes.append("môi trong ở frame tham chiếu đang khép (hoặc thiếu): không kiểm độ lệch dọc của các cặp "
                         "môi trong")
        named = {x["point"] for x in suspects}
        followers = [n for n in first if n not in named]
        by_label = {}
        for x in suspects:
            by_label.setdefault(OUT if x["point"] in dms_face.PART_POINTS[OUT] else INN, []).append(x)
        for lb, xs in by_label.items():
            parts = []
            for i, x in enumerate(xs):
                n = x["point"]
                name = dms_face.MOUTH_CORNER_NAME.get(n)
                way = "lệch dọc " if n in PAIR_POINTS else "lệch "
                z = f"z lân cận = {x['zt']:.1f}" + (f", z job = {x['zj']:.1f}" if x["zj"] is not None else "")
                after = f" (vẫn lệch sau khi bỏ điểm {', '.join(y['point'] for y in suspects[:suspects.index(x)])} " \
                        "khỏi phép khớp)" if suspects.index(x) else ""
                parts.append(f"điểm {n}{f' ({name})' if name else ''} {way}{x['px']:.0f} px ({x['ratio']:.2f} × chiều "
                             f"rộng miệng; {z}){after}")
            text = (f"Hình dạng miệng bất thường: nghi {'; '.join(parts)} so với hình miệng của cùng người ở frame "
                    f"{', '.join(map(str, it['refs']))}, sau khi trừ dời / xoay / co giãn của cả miệng và độ mở của từng "
                    "viền môi")
            if followers:
                text += f"; điểm {', '.join(followers)} lệch theo, hết lệch khi bỏ điểm sai ra (chỉ là ảnh hưởng theo)"
            if not job_ok:
                text += " (job chưa đủ mẫu để đối chiếu thêm)"
            if notes:
                text += f" ({'; '.join(notes)})"
            s = shapes[lb]
            yield Finding(text, s.frame, s, sorted((x["point"] for x in xs), key=int),
                          measures={**m, "suspect": xs[0]["point"], "suspects": [x["point"] for x in xs],
                                    "also_off": followers,
                                    "confidence": "cao" if job_ok else "trung bình"})
        for lb, s in shapes.items():
            if lb in by_label:
                continue
            if lb == INN and it["why_in"]:
                yield Finding(f"Không đánh giá được: {it['why_in']}", s.frame, s, status="not_evaluable",
                              measures={"reason": it["why_in"]})
                continue
            note = list(notes)
            if by_label:
                note.append(f"cảnh báo nằm ở {', '.join(by_label)}")
            out_t = [n for n, z in zt0.items() if z > self.Z_LIMIT and n not in named]
            if out_t and not by_label:
                note.append(f"điểm {', '.join(out_t)} khác frame lân cận nhưng giống nhiều frame khác trong job, không báo")
            yield Finding("Hình dạng miệng nhất quán với chính nó ở các frame lân cận" +
                          (f" ({'; '.join(note)})" if note else ""), s.frame, s, status="pass", measures=m)
