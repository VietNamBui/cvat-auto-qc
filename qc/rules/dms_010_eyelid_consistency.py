import statistics

from qc import dms_face
from qc.algorithms import (EuclideanDistanceMixin, GeometricRegistrationMixin, ObjectMatchingMixin,
                           StatisticalOutlierMixin)
from qc.geometry import distance
from qc.model import Finding
from qc.rules.base import Rule


class Dms010EyelidConsistency(Rule, EuclideanDistanceMixin, GeometricRegistrationMixin, StatisticalOutlierMixin,
                              ObjectMatchingMixin):
    """DMS-010. Hình dạng và độ mở của từng mắt, so với CHÍNH MẮT ĐÓ ở các frame lân cận (cùng người, cách tối
    đa {WINDOW} frame, cần {MIN_NEIGHBOURS}, bỏ các frame đã bất thường) và với cả job (cần {MIN_SAMPLES} mẫu).
    (A) Độ mở: khoảng cách ba cặp mí đối diện / chiều rộng mắt; không bắt ba cặp bằng nhau; trừ phần thay đổi
    chung của ba cặp (trung vị tỉ lệ so với tham chiếu), nên chớp mắt, nheo mắt, quay đầu không bị báo; chỉ cặp
    đổi khác hẳn các cặp còn lại mới còn phần dư. (B) Hình dạng cả 8 điểm: khớp hình mắt tham chiếu (trung vị các
    frame lân cận, hoặc của cả job) vào mắt đang xét bằng phép đồng dạng (dời, xoay, co giãn cả mắt) cộng độ mở
    riêng của mí trên và mí dưới; mỗi điểm được kiểm bằng cách khớp bằng 7 điểm còn lại rồi đo nó lệch bao nhiêu
    (áp dụng như nhau cho cả 8 điểm, kể cả hai đầu mắt). Phần dư chia chiều rộng mắt, chấm robust z-score (MAD)
    trên cả job với sàn nhiễu {NOISE_FLOOR_PX} px; |z| > {Z_LIMIT} so với frame lân cận VÀ so với cả job là cảnh
    báo (lạ so với job nhưng giống frame lân cận, hoặc ngược lại, thì không báo). Không đủ frame lân cận gần về
    thời gian thì không đánh giá được: không giả định mắt liên tục giữa các frame xa nhau. Hình dạng không đánh
    giá khi thiếu / che điểm, khi frame tham chiếu đang nhắm mắt (không biết mí mở thế nào), hoặc khi đầu mắt sai
    vị trí (DMS-007 báo). Không xét vị trí cả mắt trên mặt (DMS-011). Cùng một lỗi ở mọi frame thì không bắt được."""

    id = "DMS_010_EYELID_CONSISTENCY"
    labels = dms_face.EYES
    # Same convention as DMS-003 / 004: 3.5 = modified z-score cut-off (Iglewicz & Hoaglin 1993),
    # 2 px = click precision. Provisional until calibrated on reviewed data.
    Z_LIMIT = 3.5
    NOISE_FLOOR_PX = 2.0
    MIN_SAMPLES = 8
    WINDOW = 2
    MIN_NEIGHBOURS = 2
    CLOSING_NOTE = 0.5     # common factor below this: "the three pairs close together" (information only)
    SHAPE_INLIER = dms_face.TYPICAL_INLIER   # alignment of the reference eyes on one another (median shape)

    def check(self, job, ctx):
        items: dict[tuple, dict] = {}
        for frame, ff in dms_face.faces(job).items():
            for s, why in ff.unassigned:
                if s.label in self.labels and not ctx.hidden(s):
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": "face_matching"})
            for face in ff.faces:
                for label in self.labels:
                    s = face.parts.get(label)
                    if s is None or ctx.hidden(s):
                        continue
                    f = dms_face.eye_features(job, face, label)
                    if not f["ok"] or f.get("apertures") is None:
                        why = f.get("reason") or "thiếu hoặc che một điểm của các cặp mí đối diện"
                        yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                      measures={"reason": why, "missing": f.get("missing", [])})
                        continue
                    items[(frame, face.key, label)] = {"face": face, "shape": s, "f": f, "a": f["apertures"],
                                                       "lr": dms_face.lr_problem(job, face)}
        for label in self.labels:
            mine = {k: it for k, it in items.items() if k[2] == label}
            if mine:
                yield from self._label(job, label, mine)

    # ------------------------------------------------------------------ (A) openings of the three pairs
    @staticmethod
    def _residual(a, ref, floor):
        """What is left of each pair after removing the change common to the three pairs:
        a_k - s * ref_k with s = median of a_k / ref_k (a single pair moving does not move s). When the
        reference eye is closed (no ratio), the common shift is the median difference."""
        ratios = [x / r for x, r in zip(a, ref) if r > floor]
        if len(ratios) >= 2:
            s = statistics.median(ratios)
            return [x - s * r for x, r in zip(a, ref)], s
        diff = [x - r for x, r in zip(a, ref)]
        c = statistics.median(diff)
        return [d - c for d in diff], None

    def _zscores(self, residuals: dict, floor, size: int):
        out = {k: [None] * size for k in residuals}
        if len(residuals) < self.MIN_SAMPLES:
            return out
        keys = list(residuals)
        for p in range(size):
            vals = [residuals[k][p] for k in keys]
            if any(v is None for v in vals):
                continue
            for k, z in zip(keys, self.robust_zscores(vals, min_scale=floor)):
                out[k][p] = z
        return out

    # ------------------------------------------------------------------ (B) shape of the 8 points
    @staticmethod
    def _local(xy: dict, lay: dict):
        """Points in the eye's own frame: origin between the corners, x from outer to inner corner, y across."""
        o, i = xy[lay["outer"]], xy[lay["inner"]]
        w = distance(o, i)
        if w == 0:
            return None
        u = ((i[0] - o[0]) / w, (i[1] - o[1]) / w)
        mx, my = (o[0] + i[0]) / 2, (o[1] + i[1]) / 2
        return {n: ((p[0] - mx) * u[0] + (p[1] - my) * u[1], -(p[0] - mx) * u[1] + (p[1] - my) * u[0])
                for n, p in xy.items()}

    def _shape_residuals(self, ref_local: dict, xy: dict, label: str):
        """Leave-one-out residual (px) of every point: the reference eye is fitted on the 7 other points
        (similarity of the whole eye + its own opening for each lid), then the point is predicted."""
        lay = dms_face.EYE_LAYOUT[label]
        groups = {n: None for n in (lay["outer"], lay["inner"])}
        groups.update({n: "upper" for n in lay["upper"][1:-1]})
        groups.update({n: "lower" for n in lay["lower"][1:-1]})
        names = [n for n in dms_face.PART_POINTS[label] if n in ref_local and n in xy]
        res = self.leave_one_out_residuals([ref_local[n] for n in names], [xy[n] for n in names],
                                           [groups[n] for n in names])
        if res is None:
            return None
        return {n: (dx * dx + dy * dy) ** 0.5 for n, (dx, dy) in zip(names, res)}

    def _reference(self, shapes: list[dict], label: str, floor_px: float):
        """Median eye of `shapes` in its own frame, or (None, why) when it cannot serve as a reference."""
        ref = self.median_shape(shapes, self.SHAPE_INLIER, min_points=6)
        lay = dms_face.EYE_LAYOUT[label]
        if not ref or len(ref) < 8:
            return None, "không dựng được hình mắt tham chiếu"
        local = self._local(ref, lay)
        if local is None:
            return None, "không dựng được hình mắt tham chiếu"
        for lid in ("upper", "lower"):
            if max(abs(local[n][1]) for n in lay[lid][1:-1]) < 2 * floor_px:
                return None, "mắt ở các frame tham chiếu đang nhắm, không biết mí mở thế nào"
        return local, None

    def _shape_ok(self, it):
        f = it["f"]
        if f["missing"]:
            return f"thiếu hoặc che điểm {', '.join(f['missing'])}"
        if not f["corners"]["ok"] or (f["inner_outer"]["status"] == "reversed" and not it["lr"]):
            return "đầu mắt sai vị trí (xem DMS-007)"
        return None

    # ------------------------------------------------------------------ per label
    def _label(self, job, label, items):
        floor = self.NOISE_FLOOR_PX / statistics.median(it["f"]["width"] for it in items.values())
        # (A) job reference and residuals
        ref_job = ([statistics.median(it["a"][p] for it in items.values()) for p in range(3)]
                   if len(items) >= self.MIN_SAMPLES else None)
        res_job = {}
        if ref_job:
            for k, it in items.items():
                res_job[k], _ = self._residual(it["a"], ref_job, floor)
        z_job = self._zscores(res_job, floor, 3)
        suspect = {k for k, zs in z_job.items() if any(z is not None and abs(z) > self.Z_LIMIT for z in zs)}
        # (B) job reference shape and residuals
        ids = dms_face.PART_POINTS[label]
        for it in items.values():
            it["shape_why"] = self._shape_ok(it)
        shapeable = {k: it for k, it in items.items() if it["shape_why"] is None}
        sres_job = {}
        if len(shapeable) >= self.MIN_SAMPLES:
            ref, why = self._reference([it["f"]["xy"] for it in shapeable.values()], label, self.NOISE_FLOOR_PX)
            if ref:
                for k, it in shapeable.items():
                    r = self._shape_residuals(ref, it["f"]["xy"], label)
                    if r:
                        sres_job[k] = [r[n] / it["f"]["width"] for n in ids]
        sz_job = self._zscores(sres_job, floor, len(ids))
        suspect |= {k for k, zs in sz_job.items() if any(z is not None and z > self.Z_LIMIT for z in zs)}
        # temporal: the same eye of the same person on nearby frames, abnormal frames left out
        res_t, s_t, refs_of, sres_t = {}, {}, {}, {}
        for k, it in items.items():
            refs = [(o.frame, o.key, label) for o in dms_face.neighbours(job, it["face"], self.WINDOW)]
            refs = [r for r in refs if r in items and r not in suspect]
            refs_of[k] = sorted(r[0] for r in refs)
            if len(refs) >= self.MIN_NEIGHBOURS:
                ref = [statistics.median(items[r]["a"][p] for r in refs) for p in range(3)]
                res_t[k], s_t[k] = self._residual(it["a"], ref, floor)
                it["ref_t"] = ref
            if it["shape_why"] is None:
                srefs = [r for r in refs if r in shapeable]
                if len(srefs) < self.MIN_NEIGHBOURS:
                    it["shape_why"] = f"không có đủ {self.MIN_NEIGHBOURS} frame lân cận có đủ 8 điểm mắt"
                    continue
                local, why = self._reference([items[r]["f"]["xy"] for r in srefs], label, self.NOISE_FLOOR_PX)
                if local is None:
                    it["shape_why"] = why
                    continue
                r = self._shape_residuals(local, it["f"]["xy"], label)
                if r:
                    sres_t[k] = [r[n] / it["f"]["width"] for n in ids]
                    it["shape_refs"] = sorted(x[0] for x in srefs)
        z_t = self._zscores(res_t, floor, 3)
        sz_t = self._zscores(sres_t, floor, len(ids))
        names = [f"{a}-{b}" for a, b in dms_face.EYE_LAYOUT[label]["pairs"]]
        for k, it in items.items():
            a_part = self._opening(it, names, ref_job, z_job.get(k), z_t.get(k), s_t.get(k), refs_of[k])
            b_part = self._shape(it, ids, sres_t.get(k), sz_job.get(k), sz_t.get(k), bool(sres_job))
            yield self._combine(it, a_part, b_part)

    # ------------------------------------------------------------------ decisions
    def _opening(self, it, names, ref_job, zj, zt, s_t, refs):
        f, a = it["f"], it["a"]
        width = f["width"]
        m = {"width_px": round(width, 1), "pair_distance_px": {n: round(x * width, 1) for n, x in zip(names, a)},
             "aperture": {n: round(x, 3) for n, x in zip(names, a)}, "neighbour_frames": refs,
             "z_job": {n: round(z, 2) for n, z in zip(names, zj or []) if z is not None},
             "z_neighbours": {n: round(z, 2) for n, z in zip(names, zt or []) if z is not None}}
        if ref_job:
            m["aperture_job_median"] = {n: round(x, 3) for n, x in zip(names, ref_job)}
        if "ref_t" in it:
            m["aperture_neighbours"] = {n: round(x, 3) for n, x in zip(names, it["ref_t"])}
        if s_t is not None:
            m["common_factor"] = round(s_t, 2)
        if not zt or all(z is None for z in zt):
            why = (f"không có đủ {self.MIN_NEIGHBOURS} frame lân cận cùng người (cách tối đa {self.WINDOW} frame)"
                   if len(refs) < self.MIN_NEIGHBOURS else f"job có dưới {self.MIN_SAMPLES} mắt để chấm phần dư")
            return {"status": "not_evaluable", "why": why, "measures": m}
        out_t = [p for p in range(3) if zt[p] is not None and abs(zt[p]) > self.Z_LIMIT]
        out_j = [p for p in range(3) if zj and zj[p] is not None and abs(zj[p]) > self.Z_LIMIT]
        both = [p for p in out_t if p in out_j]
        closing = (f"cả ba cặp cùng khép lại (hệ số chung {s_t:.2f}, có thể đang chớp mắt)"
                   if s_t is not None and s_t < self.CLOSING_NOTE else "")
        if both:
            p = max(both, key=lambda q: abs(zt[q]))
            ups = [names[q] for q in range(3) if q != p]
            text = (f"cặp {names[p]} có độ mở {a[p]:.3f} × chiều rộng mắt ({a[p] * width:.0f} px), cùng người ở frame "
                    f"{', '.join(map(str, refs))} là {it['ref_t'][p]:.3f}, trung vị job {ref_job[p]:.3f} (z lân cận = "
                    f"{zt[p]:.1f}, z job = {zj[p]:.1f}) trong khi cặp {', '.join(ups)} vẫn theo chuyển động chung")
            others = [names[q] for q in both if q != p]
            if others:
                text += f"; cặp {', '.join(others)} cũng bất thường"
            m.update(pairs=[names[q] for q in both], confidence="cao")
            return {"status": "warning", "text": text, "points": {n for q in both for n in names[q].split("-")},
                    "note": closing, "measures": m}
        note = ""
        if out_j:
            note = (f"cặp {', '.join(names[p] for p in out_j)} khác phần lớn job nhưng giống frame lân cận: thay đổi "
                    "thật kéo dài vài frame, không báo")
        elif out_t:
            note = (f"cặp {', '.join(names[p] for p in out_t)} khác frame lân cận nhưng giống nhiều frame khác trong "
                    "job, không báo")
        return {"status": "pass", "note": "; ".join(x for x in (note, closing) if x), "measures": m}

    def _shape(self, it, ids, res_t, zj, zt, job_ok):
        if it.get("shape_why"):
            return {"status": "not_evaluable", "why": it["shape_why"], "measures": {}}
        if res_t is None or not zt or all(z is None for z in zt):
            return {"status": "not_evaluable", "why": f"job có dưới {self.MIN_SAMPLES} mắt đủ 8 điểm để chấm phần dư",
                    "measures": {}}
        width = it["f"]["width"]
        m = {"shape_residual_px": {n: round(r * width, 1) for n, r in zip(ids, res_t)},
             "shape_reference_frames": it.get("shape_refs", []),
             "shape_z_neighbours": {n: round(z, 2) for n, z in zip(ids, zt) if z is not None},
             "shape_z_job": {n: round(z, 2) for n, z in zip(ids, zj or []) if z is not None}}
        out_t = [p for p in range(len(ids)) if zt[p] is not None and zt[p] > self.Z_LIMIT]
        out_j = [p for p in range(len(ids)) if zj and zj[p] is not None and zj[p] > self.Z_LIMIT]
        flagged = [p for p in out_t if p in out_j or not job_ok]
        if flagged:
            # the strongest evidence names the suspect; a wrong point also bends the fits used for the
            # points around it, so the others are only "possibly affected", never named as wrong
            flagged.sort(key=lambda p: -zt[p])
            role = dms_face.CORNER_ROLE
            p = flagged[0]
            n = ids[p]
            z = f"z lân cận = {zt[p]:.1f}" + (f", z job = {zj[p]:.1f}" if zj and zj[p] is not None else "")
            text = (f"nghi điểm {n}{f' ({role[n]})' if n in role else ''}: lệch {res_t[p] * width:.0f} px "
                    f"({res_t[p]:.2f} × chiều rộng mắt; {z}) so với hình dạng của chính mắt này ở frame " +
                    ", ".join(map(str, m["shape_reference_frames"])) +
                    ", sau khi trừ dời / xoay / co giãn của cả mắt và độ mở của từng mí")
            if len(flagged) > 1:
                text += (f"; điểm {', '.join(ids[q] for q in flagged[1:])} cũng lệch, có thể chỉ do ảnh hưởng theo "
                         f"của điểm {n}")
            if not job_ok:
                text += " (job chưa đủ mẫu để đối chiếu thêm)"
            m.update(shape_suspect=n, shape_also_off=[ids[q] for q in flagged[1:]],
                     shape_confidence="cao" if job_ok else "trung bình")
            return {"status": "warning", "text": text, "points": {n}, "measures": m}
        note = ""
        if out_j:
            note = (f"hình dạng ở điểm {', '.join(ids[p] for p in out_j)} khác phần lớn job nhưng giống frame lân cận, "
                    "không báo")
        elif out_t:
            note = (f"hình dạng ở điểm {', '.join(ids[p] for p in out_t)} khác frame lân cận nhưng giống nhiều frame "
                    "khác trong job, không báo")
        return {"status": "pass", "note": note, "measures": m}

    def _combine(self, it, a, b):
        s = it["shape"]
        m = {**a["measures"], **b["measures"], "opening_check": a["status"], "shape_check": b["status"]}
        if b["status"] == "not_evaluable":
            m["shape_not_evaluable"] = b["why"]
        warn = [x for x in (a, b) if x["status"] == "warning"]
        if warn:
            parts = []
            if a["status"] == "warning":
                parts.append("độ mở: " + a["text"])
            if b["status"] == "warning":
                parts.append("hình dạng: " + b["text"])
            extra = [a.get("note")] if a.get("note") else []
            points = set().union(*(x["points"] for x in warn))
            m["confidence"] = "cao" if a["status"] == "warning" or m.get("shape_confidence") == "cao" else "trung bình"
            return Finding("Hình học mí mắt không nhất quán: " + " | ".join(parts) +
                           (f" ({'; '.join(extra)})" if extra else ""), s.frame, s, sorted(points, key=int), measures=m)
        if a["status"] == "not_evaluable" and b["status"] == "not_evaluable":
            return Finding(f"Không đánh giá được: {a['why']}; không giả định trạng thái mắt liên tục giữa các frame xa "
                           "nhau", s.frame, s, status="not_evaluable", measures=m)
        notes = [x["note"] for x in (a, b) if x.get("note")]
        for name, x in (("độ mở", a), ("hình dạng", b)):
            if x["status"] == "not_evaluable":
                notes.append(f"{name} không đánh giá được: {x['why']}")
        text = "Độ mở và hình dạng mắt nhất quán với chính nó ở các frame lân cận"
        return Finding(text + (f" ({'; '.join(notes)})" if notes else ""), s.frame, s, status="pass", measures=m)
