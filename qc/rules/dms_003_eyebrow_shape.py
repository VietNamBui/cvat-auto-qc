import statistics
from collections import defaultdict

from qc import dms_face
from qc.algorithms import AngleVectorMixin, GeometricRegistrationMixin, GeometryTopologyMixin, StatisticalOutlierMixin
from qc.geometry import distance, orient
from qc.model import Finding
from qc.rules.base import Rule


class Dms003EyebrowShape(Rule, GeometricRegistrationMixin, AngleVectorMixin, GeometryTopologyMixin,
                         StatisticalOutlierMixin):
    """DMS-003. Căn hình lông mày về một hình mẫu bằng phép đồng dạng (dời, xoay, co giãn; RANSAC nên điểm
    bị kéo lệch không làm lệch phép căn), rồi đo phần dư vuông góc với lông mày của từng điểm, chia cho độ
    dài lông mày: không bắt lông mày phải thẳng, không phụ thuộc vị trí, góc nghiêng hay cỡ mặt.
    (1) Một frame: hình mẫu = trung vị các lông mày cùng label trong job (cần ít nhất {MIN_SAMPLES});
    (2) nhiều frame: hình mẫu = trung vị cùng người ở các frame cách tối đa {WINDOW} frame (cần ít nhất
    {MIN_NEIGHBOURS}). Phần dư của mỗi điểm được so với phần dư cùng điểm trong cả job (robust z-score theo
    MAD); |z| > {Z_LIMIT} là bất thường. Cảnh báo khi (1) bất thường và (2) cũng bất thường (nghi ngờ cao)
    hoặc không có (2) (nghi ngờ trung bình); lạ ở (1) nhưng giống các frame lân cận thì coi là do tư thế.
    Chỉ riêng (2) bất thường chỉ cảnh báo khi job không đủ mẫu cho (1). Lông mày đã bất thường ở (1) không
    được dùng làm hình mẫu cho frame lân cận. Bỏ qua điểm outside / occluded;
    lông mày sai thứ tự (DMS-001) hoặc còn dưới {MIN_POINTS} điểm thì không đánh giá được. Mặt có lỗi trái/phải
    (DMS-002): lông mày bị lật gương nên được so với hình mẫu cho phép lật, và không làm hình mẫu cho frame khác. Phần dư dưới {NOISE_FLOOR_PX} px (độ chính xác click) không bao giờ bị coi
    là bất thường, kể cả khi các lông mày trong job gần như giống hệt nhau."""

    id = "DMS_003_EYEBROW_SHAPE"
    labels = (dms_face.EYEBROW_LEFT, dms_face.EYEBROW_RIGHT)
    # 3.5 = cut-off of the modified z-score of Iglewicz & Hoaglin (1993), a common convention for
    # MAD-based outliers; provisional until calibrated on reviewed data.
    Z_LIMIT = 3.5
    MIN_SAMPLES = 8            # values of the same point in the job before any z-score is computed
    WINDOW = 2                 # frames before / after that count as "near in time"
    MIN_NEIGHBOURS = 2
    MIN_POINTS = 3
    INLIER = 0.05              # RANSAC: a point within 5 % of the brow length fits the alignment
    # Annotation precision (provisional): a residual below 2 px is click noise, never "extreme",
    # even when the brows of the job are near-identical copies (MAD close to 0).
    NOISE_FLOOR_PX = 2.0
    ORDER_TOLERANCE = 0.02     # same as DMS-001: a brow DMS-001 reports is not judged here

    def check(self, job, ctx):
        items, keyed = [], {}
        for frame, ff in dms_face.faces(job).items():
            for s, why in ff.unassigned:
                if s.label in self.labels and not ctx.hidden(s):
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": "face_matching"})
            for face in ff.faces:
                # left / right labels swapped (DMS-002): the brow is a mirror image of its typical shape,
                # which is not a kink. It is still checked, allowing the mirror, and never used as a reference.
                mirror = bool(dms_face.lr_problem(job, face))
                for label in self.labels:
                    s = face.parts.get(label)
                    if s is None or ctx.hidden(s):
                        continue
                    xy, why = self._points(s, dms_face.PART_POINTS[label], None if mirror else dms_face.face_axis(face)[0])
                    if xy is None:
                        yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                      measures={"reason": why})
                        continue
                    ends = (min(xy, key=int), max(xy, key=int))
                    it = {"face": face, "shape": s, "label": label, "xy": xy, "single": {}, "temporal": {},
                          "neighbour_frames": [], "length": distance(xy[ends[0]], xy[ends[1]]), "mirror": mirror}
                    items.append(it)
                    keyed[(frame, face.key, label)] = it

        # (1) single frame: residuals against the typical brow of the job
        typical = {label: self._typical([it["xy"] for it in items if it["label"] == label and not it["mirror"]])
                   for label in self.labels}
        for it in items:
            it["single"] = self._residuals(self._variants(it, typical), it["xy"], it["label"])
        z_single = self._population_z(items, "single")
        # A brow already abnormal on its own frame must not become the reference of its neighbours
        # (one bad frame would make the frames around it look bad too).
        suspect = {i for (i, _), (z, _, _) in z_single.items() if abs(z) > self.Z_LIMIT}
        suspect |= {i for i, it in enumerate(items) if it["mirror"]}
        index = {id(it): i for i, it in enumerate(items)}
        # (2) temporal: residuals against the same person on nearby frames
        for it in items:
            faces = dms_face.neighbours(job, it["face"], self.WINDOW)
            near = {}
            for label in self.labels:
                found = [keyed.get((f.frame, f.key, label)) for f in faces]
                near[label] = [n for n in found if n is not None and index[id(n)] not in suspect]
            it["neighbour_frames"] = sorted(n["face"].frame for n in near[it["label"]])
            if len(near[it["label"]]) >= self.MIN_NEIGHBOURS:
                local = {label: self._typical([n["xy"] for n in ns], min_count=self.MIN_NEIGHBOURS) if ns else None
                         for label, ns in near.items()}
                it["temporal"] = self._residuals(self._variants(it, local), it["xy"], it["label"])
        z_temporal = self._population_z(items, "temporal")
        for i, it in enumerate(items):
            yield self._decide(i, it, z_single, z_temporal)

    # ------------------------------------------------------------------ measures
    def _points(self, s, names, axis):
        xy = self.points_xy(s, names, skip_occluded=True)
        if len(xy) < self.MIN_POINTS:
            return None, f"chỉ còn {len(xy)} điểm nhìn thấy (cần {self.MIN_POINTS})"
        present = [n for n in names if n in xy]
        a, b = xy[present[0]], xy[present[-1]]
        if distance(a, b) == 0:
            return None, "điểm đầu và điểm cuối trùng nhau"
        if self.sequence_breaks([self.project_on_axis(xy[n], a, b) for n in present]):
            return None, "các điểm sai thứ tự dọc lông mày (xem DMS-001)"
        if axis is not None:   # numbered backwards along the face (DMS-001) looks like a "kink" here
            proj = [self.project_on_axis(xy[n], (0.0, 0.0), axis) for n in present]
            if self.sequence_breaks(proj, self.ORDER_TOLERANCE * (max(proj) - min(proj))):
                return None, "các điểm sai thứ tự theo trục mặt (xem DMS-001)"
        return xy, None

    def _align(self, src: dict, dst: dict):
        """Similarity src -> dst fitted by RANSAC on the common points; None when it cannot be fitted."""
        common = [n for n in src if n in dst]
        if len(common) < self.MIN_POINTS:
            return None, common
        pts = [dst[n] for n in common]
        size = max(distance(p, q) for p in pts for q in pts)
        t, _ = self.ransac_similarity([src[n] for n in common], pts, threshold=self.INLIER * size)
        return t, common

    def _typical(self, shapes: list[dict], min_count: int | None = None):
        """Median shape of a set of brows, after aligning them on one another (2 rounds)."""
        if not shapes or len(shapes) < (min_count or self.MIN_SAMPLES):
            return None
        return self.median_shape(shapes, self.INLIER, self.MIN_POINTS)

    def _variants(self, it, refs: dict) -> list[dict]:
        """Reference shapes to compare this brow with. Normally its own label's. On a face with a
        left / right problem the brow may be the OTHER eyebrow, numbered either way: its own label's
        shape and the other label's (points paired by position 0<->5 ... 4<->9), each also mirrored."""
        label = it["label"]
        own = refs.get(label)
        out = [own] if own else []
        if it["mirror"]:
            other_label = next(lb for lb in self.labels if lb != label)
            other = refs.get(other_label)
            if other:
                mine, theirs = dms_face.PART_POINTS[label], dms_face.PART_POINTS[other_label]
                out.append({m: other[t] for m, t in zip(mine, theirs) if t in other})
            out += [{n: (-x, y) for n, (x, y) in r.items()} for r in list(out)]
        return out

    def _residuals(self, refs: list[dict], xy: dict, label: str) -> dict:
        """Residuals against the best fitting reference (smallest median residual)."""
        best = {}
        for ref in refs:
            res = self._fit_residuals(ref, xy, label)
            if res and (not best or statistics.median(abs(v) for v in res.values())
                        < statistics.median(abs(v) for v in best.values())):
                best = res
        return best

    def _fit_residuals(self, ref: dict, xy: dict, label: str) -> dict:
        """Signed residual of each point after fitting the reference onto this brow, perpendicular to
        the brow, as a fraction of its length (> 0 on the right of first -> last on screen).
        First / last follow the DMS id order, never the order CVAT happens to store the points in."""
        t, common = self._align(ref, xy)
        if t is None:
            return {}
        names = [n for n in dms_face.PART_POINTS[label] if n in ref]
        pred = dict(zip(names, self.apply_similarity(t, [ref[n] for n in names])))
        a, b = pred[names[0]], pred[names[-1]]
        length = distance(a, b)
        if length == 0:
            return {}
        u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        return {n: self.cross(u, (xy[n][0] - pred[n][0], xy[n][1] - pred[n][1])) / length for n in common}

    def _population_z(self, items, key):
        """z of each residual against the same point of the same label in the whole job."""
        groups = defaultdict(list)
        for i, it in enumerate(items):
            for n, v in it[key].items():
                groups[(it["label"], n)].append((i, n, v))
        lengths = defaultdict(list)
        for it in items:
            lengths[it["label"]].append(it["length"])
        out = {}
        for (label, _), triples in groups.items():
            if len(triples) < self.MIN_SAMPLES:
                continue
            values = [v for _, _, v in triples]
            med = statistics.median(values)
            floor = self.NOISE_FLOOR_PX / statistics.median(lengths[label])   # residuals are in brow lengths
            for (i, n, _), z in zip(triples, self.robust_zscores(values, min_scale=floor)):
                if z is not None:
                    out[(i, n)] = (z, med, len(values))
        return out

    # ------------------------------------------------------------------ decision
    def _decide(self, i, it, z_single, z_temporal):
        s, xy, names = it["shape"], it["xy"], dms_face.PART_POINTS[it["label"]]
        bends = {}
        for k in range(1, len(names) - 1):
            trio = names[k - 1:k + 2]
            if all(n in xy for n in trio):
                angle = self.bend_angle(*(xy[n] for n in trio))
                if angle is not None:
                    bends[names[k]] = round(angle, 1)
        measures = {"residual_single": {n: round(v, 3) for n, v in it["single"].items()},
                    "residual_temporal": {n: round(v, 3) for n, v in it["temporal"].items()},
                    "z_single": {n: round(z_single[(i, n)][0], 2) for n in xy if (i, n) in z_single},
                    "z_temporal": {n: round(z_temporal[(i, n)][0], 2) for n in xy if (i, n) in z_temporal},
                    "bend_angles": bends, "neighbour_frames": it["neighbour_frames"],
                    "skipped": [n for n in names if n not in xy]}
        if not measures["z_single"] and not measures["z_temporal"]:
            return Finding(f"Không đánh giá được: chưa đủ mẫu (cần {self.MIN_SAMPLES} lông mày cùng label trong job, "
                           f"hoặc {self.MIN_NEIGHBOURS} frame lân cận cùng người)", s.frame, s,
                           status="not_evaluable", measures=measures)
        # The single-frame comparison decides; nearby frames confirm it (higher confidence) or explain
        # it as the pose (same shape on the frames around). Nearby frames alone only decide when the
        # job has too few brows for the single-frame comparison.
        flagged, pose_like, temporal_only = [], [], []
        for n in xy:
            zs, zt = z_single.get((i, n)), z_temporal.get((i, n))
            out_s = zs is not None and abs(zs[0]) > self.Z_LIMIT
            out_t = zt is not None and abs(zt[0]) > self.Z_LIMIT
            if (out_s and (zt is None or out_t)) or (out_t and zs is None):
                flagged.append((max(abs(zs[0]) if zs else 0, abs(zt[0]) if zt else 0), n, zs, zt, out_s, out_t))
            elif out_s:
                pose_like.append(n)
            elif out_t:
                temporal_only.append(n)
        if not flagged:
            note = (f" (điểm {', '.join(pose_like)} khác phần lớn job nhưng giống các frame lân cận, có thể do tư thế)"
                    if pose_like else "")
            measures["pose_like"] = pose_like
            measures["temporal_only"] = temporal_only   # small change vs nearby frames, normal for the job
            return Finding("Hình dạng lông mày bình thường" + note, s.frame, s, status="pass", measures=measures)
        _, n, zs, zt, out_s, out_t = max(flagged)
        v = it["temporal"].get(n, it["single"].get(n, 0.0))
        # "down" = towards the NEAREST eye: the eye labels may be swapped too
        brow_c = (sum(p[0] for p in xy.values()) / len(xy), sum(p[1] for p in xy.values()) / len(xy))
        eyes = [c for c in (it["face"].centre(dms_face.EYE_LEFT), it["face"].centre(dms_face.EYE_RIGHT)) if c]
        eye = min(eyes, key=lambda c: distance(c, brow_c)) if eyes else None
        present = [m for m in names if m in xy]
        direction = "lệch sang một phía"
        if eye:   # residual > 0 = right of first -> last; the eye side tells which way is "down"
            eye_side = orient(xy[present[0]], xy[present[-1]], eye)
            if eye_side:
                direction = "lõm xuống (về phía mắt)" if (v > 0) == (eye_side > 0) else "nhô lên (về phía trán)"
        parts = [f"điểm {n} {direction}"]
        if zs:
            parts.append(f"lệch {it['single'][n]:+.3f} × độ dài lông mày so với hình dạng điển hình của job "
                         f"(z = {zs[0]:.1f}, {zs[2]} mẫu)")
        if zt:
            parts.append(f"lệch {it['temporal'][n]:+.3f} so với cùng người ở frame "
                         f"{', '.join(map(str, it['neighbour_frames']))} (z = {zt[0]:.1f})")
        else:
            parts.append("không có đủ frame lân cận cùng người để đối chiếu")
        confidence = "cao" if out_s and out_t else "trung bình"
        measures.update(suspect=n, confidence=confidence,
                        evidence="một frame + nhiều frame" if out_s and out_t else ("nhiều frame" if out_t else "một frame"))
        others = [x[1] for x in sorted(flagged, reverse=True) if x[1] != n]
        return Finding("Đường lông mày gấp khúc bất thường: " + "; ".join(parts) + f" (mức nghi ngờ {confidence})",
                       s.frame, s, [n] + others, measures=measures)
