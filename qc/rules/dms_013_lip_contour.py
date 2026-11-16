from qc import dms_face
from qc.algorithms import GeometryTopologyMixin, PolygonValidityMixin
from qc.model import Finding
from qc.rules.base import Rule


class Dms013LipContour(Rule, GeometryTopologyMixin, PolygonValidityMixin):
    """DMS-013. Chỉ kiểm cấu trúc đường viền môi, không xét độ mở hay hình dạng. Môi ngoài: vòng 30 → 31 → … →
    36 → 37 → … → 41 → 30; môi trong: vòng 42 → 43 → 44 → 45 → 46 → 49 → 48 → 47 → 42. (1) Thứ tự: theo trục miệng,
    viền trên và viền dưới phải đi một chiều từ mép trái sang mép phải; bước lùi quá dung sai max({PRECISION_PX}
    px, {TOLERANCE_SPAN} × chiều rộng miệng) là sai thứ tự (một đoạn đi ngược hoặc một cặp bị đảo). (2) Môi trong:
    điểm môi trên không được nằm dưới điểm môi dưới đối diện (43/47, 44/48, 45/49) theo hướng xuống của mặt; ba
    cặp ngược là đánh số đảo môi trên / dưới, một vài cặp ngược là hai viền bắt chéo. (3) Tự cắt: hai đoạn không
    kề nhau của vòng viền cắt nhau. Hai điểm đối diện trùng hoặc gần trùng (cách nhau không quá {COINCIDENT_PX} px,
    ví dụ miệng đóng) là hợp lệ: diện tích gần 0 hay hai đoạn chồng lên nhau ở đó không bị coi là lỗi. Cần đủ
    điểm không bị che; mép miệng sai vị trí thì để DMS-012."""

    id = "DMS_013_LIP_CONTOUR"
    labels = dms_face.MOUTH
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
        mf = dms_face.mouth_features(job, face)
        p = mf["parts"][label]
        if not mf["ok"] or not p.get("ok"):
            why = p.get("reason") or mf.get("reason")
            return Finding(f"Không đánh giá được: {why}", s.frame, s, status="not_evaluable",
                           measures={"reason": why, "missing": p.get("missing", [])})
        if p["missing"]:
            return Finding(f"Không đánh giá được: thiếu hoặc che (occluded) điểm {', '.join(p['missing'])}, không dựng "
                           "được đủ đường viền", s.frame, s, status="not_evaluable", measures={"missing": p["missing"]})
        if not p["corners"]["ok"] or p["role"] == "reversed":
            return Finding("Không đánh giá được: mép miệng sai vị trí (xem DMS-012), không có chiều trái → phải để xét "
                           "thứ tự", s.frame, s, status="not_evaluable", measures={"reason": "corners"})
        lay = dms_face.MOUTH_LAYOUT[label]
        t, tol = p["t"], p["tol"]
        m = {"width_px": round(p["width"], 1), "tolerance_px": round(tol, 1),
             "position_on_axis": {n: round(v, 1) for n, v in sorted(t.items(), key=lambda kv: int(kv[0]))},
             "openings_px": {k: round(x["opening"], 1) for k, x in p["pairs"].items()}}
        problems, points = [], set()
        # (1) order of each lip chain along the mouth axis, left -> right
        for chain, name in (("upper", "viền trên"), ("lower", "viền dưới")):
            ids = p["order"][chain]["ids"]
            back = p["order"][chain]["back"]
            if not back:
                continue
            runs = []
            for i in back:
                if runs and runs[-1][-1] == i - 1:
                    runs[-1].append(i)
                else:
                    runs.append([i])
            involved = [ids[r[0]:r[-1] + 2] for r in runs]
            text = [f"cặp {ns[0]}↔{ns[-1]} bị đảo" if len(ns) == 2 else f"các điểm {', '.join(ns)} đi ngược chiều"
                    for ns in involved]
            values = [t[n] for n in ids]
            suspects = [ids[i] for i in self.misplaced(values, tol)]
            flat = {n for ns in involved for n in ns}
            single = all(len(r) == 1 for r in runs)
            who = (f"; nghi điểm {', '.join(suspects)}"
                   if single and suspects and len(set(suspects)) < len(flat) else "")
            m[f"{chain}_reversed_pairs"] = [f"{ids[i]}↔{ids[i + 1]}" for i in back]
            problems.append(f"{name} sai thứ tự theo trục miệng (từ {lay['left']} sang {lay['right']}): "
                            f"{'; '.join(text)}{who}")
            points |= flat
        # (2) inner lip: upper point above its lower partner (coinciding = closed mouth, fine)
        crossed = [(k, p["pairs"][k]) for k in p["crossed"]]
        if crossed:
            m["crossed_pairs"] = [k for k, _ in crossed]
            detail = ", ".join(f"{k.split('-')[0]} nằm dưới {k.split('-')[1]} {-x['opening']:.0f} px" for k, x in crossed)
            if len(crossed) == len(lay["pairs"]) and mf["down_known"]:
                problems.append(f"môi trên và môi dưới bị đánh đảo: cả ba điểm môi trên nằm dưới điểm môi dưới đối diện "
                                f"({detail})")
            else:
                problems.append(f"viền môi trên và viền môi dưới bắt chéo nhau: {detail}")
            points |= {n for k, _ in crossed for n in k.split("-")}
        # (3) self-intersections of the ring, except where points (nearly) coincide on purpose (shared feature)
        cuts = p["cuts"]
        if cuts:
            m["crossing_segments"] = [f"{a}-{b} × {c}-{d}" for (a, b), (c, d) in cuts]
            if not problems:
                problems.append("đường viền môi tự cắt: " + ", ".join(f"đoạn {a}–{b} cắt đoạn {c}–{d}"
                                                                     for (a, b), (c, d) in cuts))
                points |= {n for seg in cuts for e in seg for n in e}
        if problems:
            return Finding("; ".join(problems), s.frame, s, sorted(points, key=int), measures=m)
        close = [k for k, x in p["pairs"].items() if x["px"] <= self.COINCIDENT_PX]
        m["coincident_pairs"] = close
        note = f" (cặp {', '.join(close)} trùng hoặc gần trùng nhau: hợp lệ, ví dụ khi miệng đóng)" if close else ""
        return Finding("Đường viền môi đúng thứ tự, không tự cắt" + note, s.frame, s, status="pass", measures=m)
