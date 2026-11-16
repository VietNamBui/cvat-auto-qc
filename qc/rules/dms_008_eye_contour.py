from qc import dms_face
from qc.algorithms import GeometryTopologyMixin, PointLineDistanceMixin, PolygonValidityMixin
from qc.geometry import distance
from qc.model import Finding
from qc.rules.base import Rule


class Dms008EyeContour(Rule, GeometryTopologyMixin, PolygonValidityMixin, PointLineDistanceMixin):
    """DMS-008. Chỉ kiểm cấu trúc đường viền mắt, không kết luận mắt mở hay nhắm. (1) Thứ tự: theo trục mắt
    (PCA của mọi điểm, chiều đuôi → khóe), mí trên 14-15-16-17-18 (26-25-24-23-22) và mí dưới 14-19-20-21-18
    (26-29-28-27-22) phải đi một chiều; bước lùi quá dung sai max({PRECISION_PX} px, {TOLERANCE_SPAN} × chiều
    rộng mắt) là sai thứ tự (báo cặp và điểm nghi). (2) Mí trên / mí dưới: theo hướng xuống của mặt (lông mày →
    mắt), điểm mí dưới không được nằm trên điểm mí trên đối diện quá dung sai; cả ba cặp ngược là đánh số đảo
    mí, một vài cặp ngược là hai mí bắt chéo. (3) Tự cắt: hai đoạn không kề nhau của vòng viền cắt nhau.
    Hai điểm đối diện trùng hoặc gần trùng nhau (cách nhau không quá {COINCIDENT_PX} px = hai lần click, ví
    dụ mắt nhắm) là hợp lệ: đường
    viền diện tích gần 0 hay hai đoạn chồng lên nhau ở đó không bị coi là lỗi. Cần đủ 8 điểm không bị che; đầu
    mắt sai vị trí thì để DMS-007 báo; mắt quá nhỏ hoặc trục không tin cậy thì không đánh giá được."""

    id = "DMS_008_EYE_CONTOUR"
    labels = dms_face.EYES
    PRECISION_PX = dms_face.EYE_PRECISION_PX
    TOLERANCE_SPAN = dms_face.EYE_TOLERANCE_SPAN
    COINCIDENT_PX = dms_face.EYE_COINCIDENT_PX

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
        if f["missing"]:
            return Finding(f"Không đánh giá được: thiếu hoặc che (occluded) điểm {', '.join(f['missing'])}, không dựng "
                           "được đủ đường viền", s.frame, s, status="not_evaluable", measures={"missing": f["missing"]})
        lr = dms_face.lr_problem(job, face)
        if not f["corners"]["ok"] or (f["inner_outer"]["status"] == "reversed" and not lr):
            return Finding("Không đánh giá được: đầu mắt sai vị trí (xem DMS-007), không có chiều đuôi → khóe để xét "
                           "thứ tự", s.frame, s, status="not_evaluable", measures={"reason": "corners"})
        lay = dms_face.EYE_LAYOUT[label]
        xy, t, tol = f["xy"], f["t"], f["tol"]
        m = {"width_px": round(f["width"], 1), "tolerance_px": round(tol, 1),
             "position_on_axis": {n: round(v, 1) for n, v in sorted(t.items(), key=lambda kv: int(kv[0]))},
             "openings_px": {k: round(p["opening"], 1) for k, p in f["pairs"].items()},
             "down_known": f["down_known"]}
        problems, points = [], set()
        # (1) order of each lid along the eye axis, outer -> inner
        for lid, name in (("upper", "mí trên"), ("lower", "mí dưới")):
            ids = lay[lid]
            values = [t[n] for n in ids]
            back = self.sequence_breaks(values, tol)
            if back:
                runs = []                                   # consecutive backward steps: one reversed stretch
                for i in back:
                    if runs and runs[-1][-1] == i - 1:
                        runs[-1].append(i)
                    else:
                        runs.append([i])
                involved = [ids[r[0]:r[-1] + 2] for r in runs]
                text = [f"cặp {a}↔{b} bị đảo" if len(ns) == 2 else f"các điểm {', '.join(ns)} đi ngược chiều"
                        for ns in involved for a, b in [(ns[0], ns[-1])]]
                suspects = [ids[i] for i in self.misplaced(values, tol)]
                flat = {n for ns in involved for n in ns}
                # a reversed stretch has no single culprit; a lone swap may (only one removal restores the order)
                single = all(len(r) == 1 for r in runs)
                who = (f"; nghi điểm {', '.join(suspects)}"
                       if single and suspects and len(set(suspects)) < len(flat) else "")
                m[f"{lid}_reversed_pairs"] = [f"{ids[i]}↔{ids[i + 1]}" for i in back]
                problems.append(f"{name} sai thứ tự theo trục mắt (từ {lay['outer']} tới {lay['inner']}): "
                                f"{'; '.join(text)}{who}")
                points |= flat
        # (2) upper lid above the lower lid, pair by pair (equal = closed eye, accepted)
        crossed = [(k, p) for k, p in f["pairs"].items()
                   if p["opening"] < -tol and p["px"] > self.COINCIDENT_PX]   # coinciding on purpose: fine
        if crossed:
            m["crossed_pairs"] = [k for k, _ in crossed]
            detail = ", ".join(f"{k.split('-')[0]} nằm dưới {k.split('-')[1]} {-p['opening']:.0f} px" for k, p in crossed)
            if len(crossed) == len(lay["pairs"]) and f["down_known"]:
                problems.append(f"mí trên và mí dưới bị đánh đảo: cả ba điểm mí trên nằm dưới điểm mí dưới đối diện "
                                f"({detail})")
            else:
                problems.append(f"mí trên và mí dưới bắt chéo nhau: {detail}")
            points |= {n for k, _ in crossed for n in k.split("-")}
        # (3) self-intersections of the ring, except where facing points (nearly) coincide on purpose
        ring = dms_face.eye_ring(label)
        cuts = []
        for i, j in self.self_intersections([xy[n] for n in ring]):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            c, d = ring[j], ring[(j + 1) % len(ring)]
            if min(distance(xy[p], xy[q]) for p in (a, b) for q in (c, d)) <= max(tol, self.COINCIDENT_PX):
                continue
            cuts.append(((a, b), (c, d)))
        if cuts:
            m["crossing_segments"] = [f"{a}-{b} × {c}-{d}" for (a, b), (c, d) in cuts]
            if not problems:
                problems.append("đường viền mắt tự cắt: " + ", ".join(f"đoạn {a}–{b} cắt đoạn {c}–{d}"
                                                                      for (a, b), (c, d) in cuts))
                points |= {n for seg in cuts for e in seg for n in e}
        if problems:
            return Finding("; ".join(problems), s.frame, s, sorted(points, key=int), measures=m)
        close = [k for k, p in f["pairs"].items() if p["px"] <= self.COINCIDENT_PX]
        m["coincident_pairs"] = close
        note = (f" (cặp {', '.join(close)} trùng hoặc gần trùng nhau: hợp lệ, ví dụ khi mắt nhắm)") if close else ""
        return Finding("Đường viền mắt đúng thứ tự, không tự cắt" + note, s.frame, s, status="pass", measures=m)
