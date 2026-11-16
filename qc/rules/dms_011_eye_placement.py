import statistics

from qc import dms_face
from qc.algorithms import GeometricRegistrationMixin, PointInPolygonMixin, StatisticalOutlierMixin
from qc.geometry import distance
from qc.model import Finding
from qc.rules.base import Rule

MAIN = ("dx", "dy")          # eye centre against eyebrows + nose
PAIR = ("rdx", "rdy")        # eye centre against the other eye
BOX = ("bx", "by")           # eye centre inside the face box (when there is one)


class Dms011EyePlacement(Rule, GeometricRegistrationMixin, StatisticalOutlierMixin, PointInPolygonMixin):
    """DMS-011. Chỉ kiểm VỊ TRÍ TỔNG THỂ của từng nhóm mắt; độ mở và hình dạng mí là việc của DMS-010. Tâm mắt
    = trung điểm hai đầu mắt (14–18, 22–26): không đổi khi mí khép / mở, nên lỗi mí không lọt sang rule này.
    (1) Mốc chính: căn lông mày và sống mũi của cùng người (cần ít nhất 2 trong 3 bộ phận; không dùng mắt kia)
    về khuôn mặt điển hình của job (trung vị sau căn chỉnh) bằng phép đồng dạng RANSAC (điểm lệch quá
    {INLIER_PX} px bị loại khỏi mốc, nên một lông mày đánh sai không kéo lệch phép đo mắt),
    rồi đo tâm mắt lệch ngang / dọc so với vị trí điển hình. (2) Mốc phụ: vị trí so với mắt kia (độ lệch của
    mắt này trừ độ lệch của mắt kia). (3) Box face (nếu có): tâm mắt trong box. Mỗi số đo được so với cả job
    (robust z-score theo MAD, sàn nhiễu {NOISE_FLOOR_PX} px, cần {MIN_SAMPLES} mặt) và với cùng người ở các frame
    cách tối đa {WINDOW} frame; |z| > {Z_LIMIT} là bất thường, giống frame lân cận (quay đầu) thì coi là tư thế.
    Cảnh báo khi mắt lệch so với lông mày + mũi trong khi mắt kia vẫn đúng chỗ (khoảng cách tới mắt kia ghi làm
    bằng chứng thêm). Cả hai mắt cùng lệch một hướng so với lông mày + mũi thì có thể chính lông mày / mũi bị
    đánh lệch: không khẳng định mắt nào sai, không đánh giá được. Tâm mắt nằm ngoài box face là cảnh báo (mắt hoặc box sai). Hai mắt bị gán đổi bên
    (phân tích trái/phải dùng chung với DMS-002) cũng là cảnh báo của rule này. Chiều rộng mắt chỉ ghi để tham
    khảo, không tạo cảnh báo. Không so landmark giữa hai người. Lông mày bị đổi bên (DMS-002), đầu mắt sai vị
    trí (DMS-007), đầu mắt bị che, dưới 2 bộ phận làm mốc hoặc job dưới {MIN_SAMPLES} mặt thì không đánh giá được."""

    id = "DMS_011_EYE_PLACEMENT"
    labels = dms_face.EYES
    Z_LIMIT = 3.5
    NOISE_FLOOR_PX = 2.0
    MIN_SAMPLES = dms_face.TYPICAL_MIN_FACES
    WINDOW = 2
    MIN_NEIGHBOURS = 2
    INLIER_PX = 3 * NOISE_FLOOR_PX      # a reference point further than this from the alignment is left out
    MIN_REST_POINTS = 4
    REFERENCE_PARTS = (dms_face.EYEBROW_LEFT, dms_face.EYEBROW_RIGHT, dms_face.NOSE)

    def check(self, job, ctx):
        typical = dms_face.typical_face(job)
        values = {lb: {} for lb in self.labels}
        info = {lb: {} for lb in self.labels}
        for frame, ff in dms_face.faces(job).items():
            for s, why in ff.unassigned:
                if s.label in self.labels and not ctx.hidden(s):
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": "face_matching"})
            for face in ff.faces:
                swapped = self._eye_swap(job, face, ctx)
                if swapped:
                    yield from swapped
                    continue
                measured = self._measure_face(job, face, typical)
                for label in self.labels:
                    s = face.parts.get(label)
                    if s is None or ctx.hidden(s):
                        continue
                    m, why = measured[label]
                    if m is None:
                        yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                      measures={"reason": why})
                        continue
                    values[label][(frame, face.key)] = m.pop("values")
                    info[label][(frame, face.key)] = (s, m)
        scored = {}
        for label in self.labels:
            if not values[label]:
                continue
            floor = statistics.median(i["px_unit"] for _, i in info[label].values()) * self.NOISE_FLOOR_PX
            scores = dms_face.outlier_scores(job, values[label], floor, self.WINDOW, self.MIN_SAMPLES,
                                             self.MIN_NEIGHBOURS, self.Z_LIMIT)
            for key, sc in scores.items():
                scored[key + (label,)] = (sc, dms_face.outlier_verdict({k: sc[k] for k in MAIN}, self.Z_LIMIT))
        for label in self.labels:
            other = next(lb for lb in self.labels if lb != label)
            for key, (s, i) in info[label].items():
                sc, main = scored[key + (label,)]
                theirs = scored.get(key + (other,))
                other_main = (theirs[1], values[other][key]) if theirs else None
                yield self._finding(s, i, values[label][key], sc, main, other_main)

    # ------------------------------------------------------------------ eyes on the wrong sides
    def _eye_swap(self, job, face, ctx):
        """The two eyes on the wrong sides (shared left / right analysis, dms_face.side_verdict): one
        WARNING on mat_trai covering both eyes; [] when the eyes are on their sides."""
        v = dms_face.side_verdict(job, face)
        if v["verdict"] not in ("eyes_swapped", "both_swapped"):
            return []
        eyes = [face.parts.get(lb) for lb in self.labels]
        if any(s is None or ctx.hidden(s) for s in eyes):
            return []
        refs = ", ".join(map(str, v["reference_frames"]))
        if v["verdict"] == "both_swapped":
            why = f"cùng người ở frame {refs} có mắt (và lông mày) ở phía ngược lại; lông mày cũng đổi bên (DMS-002 báo riêng)"
        elif v["evidence"] == "frames":
            why = f"lông mày khớp với cùng người ở frame {refs}"
        else:
            why = "đầu trong / đầu ngoài của mắt bị ngược với vị trí, của lông mày thì đúng"
        boxes = [s.bbox() for s in eyes if s.bbox()]
        box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        m = {"kind": "eyes_swapped", **{k: x for k, x in v.items() if k != "verdict"}, "side_verdict": v["verdict"]}
        left, right = eyes
        return [Finding(f"mat_trai đang nằm cùng phía với long_may_phai, mat_phai cùng phía với long_may_trai (so với "
                        f"đường giữa mặt theo {v['midline']}); {why}", face.frame, left, position=box, measures=m,
                        title="Mắt trái/phải bị gán đổi bên",
                        hint="đặt lại hai skeleton mắt về đúng bên: mat_trai ở mắt cùng phía long_may_trai, mat_phai "
                             "ở mắt cùng phía long_may_phai."),
                Finding("Không đánh giá riêng: hai mắt bị gán đổi bên, đã báo chung trên mat_trai", face.frame, right,
                        status="not_evaluable", measures={"reason": "eyes_swapped"})]

    # ------------------------------------------------------------------ measures
    def _measure_face(self, job, face, typical):
        """{eye label: (measures, None) | (None, why)} for one face: one alignment of the reference
        parts, both eyes measured in it (so each eye can also be compared with the other one)."""
        out = {lb: (None, "") for lb in self.labels}

        def fail(why):
            return {lb: (None, why) for lb in self.labels}

        if typical is None:
            return fail(f"job có dưới {self.MIN_SAMPLES} khuôn mặt đủ bộ phận để dựng khuôn mặt điển hình")
        lr = dms_face.lr_problem(job, face)
        if lr:
            return fail(lr)
        # Reference = eyebrows + nose only, never an eye: a wrongly placed eye is a big consistent cluster
        # of 8 points that would drag the alignment and make the CORRECT eye look wrong (Job 93 frame 3).
        pts = dms_face.face_points(face, self.REFERENCE_PARTS)
        rest = {n: p for n, p in pts.items() if n in typical}
        used = [lb for lb in self.REFERENCE_PARTS if sum(n in rest for n in dms_face.PART_POINTS[lb]) >= 2]
        if not used:
            return fail("thiếu cả lông mày lẫn sống mũi: không có mốc để đối chiếu vị trí mắt")
        if len(rest) < self.MIN_REST_POINTS or len(used) < 2:
            return fail(f"chỉ còn {len(used)} trong 3 bộ phận làm mốc (lông mày trái, lông mày phải, sống mũi), "
                        f"{len(rest)} điểm: cần ít nhất 2 bộ phận")
        names = list(rest)
        src, dst = [rest[n] for n in names], [typical[n] for n in names]
        rough = self.fit_similarity(src, dst)
        if rough is None:
            return fail("không căn được lông mày và sống mũi về khuôn mặt điển hình")
        # inlier = within INLIER_PX image px (click precision based, scaled by a first least-squares fit): a
        # looser threshold lets a misplaced eyebrow "fit" and tilt the alignment, blaming the eye below it
        threshold = self.INLIER_PX * self.similarity_params(rough)["scale"]
        t, inliers = self.ransac_similarity(src, dst, threshold=threshold)
        kept = {lb for lb in used if any(names[k] in dms_face.PART_POINTS[lb] for k in inliers)}
        if t is None or len(kept) < 2:
            return fail("lông mày và sống mũi không khớp nhau (không còn 2 bộ phận làm mốc nhất quán)")
        unit = self.similarity_params(t)["scale"]            # template units per image px
        off_ref = [names[k] for k in range(len(names)) if k not in set(inliers)]
        doubts = {lb: [n for n in off_ref if n in dms_face.PART_POINTS[lb]] for lb in used}
        doubts = {lb: ns for lb, ns in doubts.items() if ns}
        offsets, widths, centres = {}, {}, {}
        for label in self.labels:
            f = dms_face.eye_features(job, face, label)
            if not f["ok"]:
                out[label] = (None, f["reason"])
                continue
            if not f["corners"]["ok"] or f["inner_outer"]["status"] == "reversed":
                out[label] = (None, "đầu mắt sai vị trí (xem DMS-007)")
                continue
            lay = dms_face.EYE_LAYOUT[label]
            o, i = self.apply_similarity(t, [f["xy"][lay["outer"]], f["xy"][lay["inner"]]])
            to, ti = typical[lay["outer"]], typical[lay["inner"]]
            offsets[label] = ((o[0] + i[0]) / 2 - (to[0] + ti[0]) / 2, (o[1] + i[1]) / 2 - (to[1] + ti[1]) / 2)
            widths[label] = distance(o, i) / distance(to, ti) if distance(to, ti) else None
            centres[label] = f["centre"]
        for label, off in offsets.items():
            other = next(lb for lb in self.labels if lb != label)
            vals = {"dx": off[0], "dy": off[1]}
            if other in offsets:             # this eye against the other one (both measured in the same frame)
                vals.update(rdx=off[0] - offsets[other][0], rdy=off[1] - offsets[other][1])
            box = None
            if face.box is not None and face.box.bbox():
                x1, y1, x2, y2 = face.box.bbox()
                if x2 > x1 and y2 > y1:
                    c = centres[label]
                    box = ((c[0] - x1) / (x2 - x1), (c[1] - y1) / (y2 - y1))
                    vals.update(bx=box[0] * unit * (x2 - x1), by=box[1] * unit * (y2 - y1))
            out[label] = ({"values": vals, "px_unit": unit, "width_ratio": widths[label], "reference_parts": used,
                           "reference_points": len(names), "inliers": len(inliers), "reference_outliers": doubts,
                           "other_eye": other in offsets, "box_position": box,
                           "outside_box": box is not None and not self.inside_rect(centres[label], face.box.bbox())},
                          None)
        return out

    # ------------------------------------------------------------------ decision
    def _finding(self, s, i, vals, scored, main, other_main):
        """other_main: (verdict, values) of the other eye of the same face against eyebrows + nose."""
        px = 1 / i["px_unit"]
        pair =dms_face.outlier_verdict({k: scored[k] for k in PAIR}, self.Z_LIMIT) if "rdx" in scored else None
        box = dms_face.outlier_verdict({k: scored[k] for k in BOX}, self.Z_LIMIT) if "bx" in scored else None
        m = {"offset_px": {"dx": round(vals["dx"] * px, 1), "dy": round(vals["dy"] * px, 1)},
             "offset_from_other_eye_px": ({"dx": round(vals["rdx"] * px, 1), "dy": round(vals["rdy"] * px, 1)}
                                          if "rdx" in vals else None),
             "width_vs_typical_info": round(i["width_ratio"], 3) if i["width_ratio"] else None,   # never warned on
             "box_position": [round(x, 3) for x in i["box_position"]] if i["box_position"] else None,
             "reference_parts": i["reference_parts"], "reference_points": i["reference_points"],
             "ransac_inliers": i["inliers"], "reference_outliers": i["reference_outliers"],
             "z_job": {k: round(x["z"], 2) for k, x in scored.items() if "z" in x},
             "z_neighbours": {k: round(x["zt"], 2) for k, x in scored.items() if "zt" in x},
             "neighbour_frames": next(iter(scored.values())).get("neighbours", []),
             "verdict": {"brows_nose": main["status"], "other_eye": pair["status"] if pair else None,
                         "face_box": box["status"] if box else None}}
        lay = dms_face.EYE_LAYOUT[s.label]
        corners = sorted([lay["outer"], lay["inner"]], key=int)
        if i["outside_box"]:
            u, v = i["box_position"]
            return Finding(f"Tâm mắt nằm ngoài box face của cùng người (vị trí trong box {u:.2f}, {v:.2f}; trong box là "
                           "0…1): hoặc mắt, hoặc box face bị đặt sai", s.frame, s, corners, measures=m)
        if main["status"] == "not_evaluable":
            return Finding(f"Không đánh giá được: chưa đủ mẫu (cần {self.MIN_SAMPLES} mặt trong job hoặc "
                           f"{self.MIN_NEIGHBOURS} frame lân cận cùng người)", s.frame, s, status="not_evaluable",
                           measures=m)
        if main["status"] == "pass":
            note = ""
            if main["pose_like"]:
                note = " (khác phần lớn job nhưng giống các frame lân cận: có thể do tư thế đầu)"
            elif pair and pair["status"] == "warning":
                note = " (khoảng cách tới mắt kia bất thường vì mắt kia lệch, không phải mắt này)"
            return Finding("Vị trí mắt phù hợp với lông mày và sống mũi" + note, s.frame, s, status="pass", measures=m)
        detail = self._detail(main, scored, vals, px)
        if other_main and other_main[0]["status"] == "warning" and \
                vals["dx"] * other_main[1]["dx"] + vals["dy"] * other_main[1]["dy"] > 0:
            # the other eye is off the same way: the eyebrows / nose (the reference) may be the wrong ones
            return Finding("Không đánh giá được: cả hai mắt cùng lệch một hướng so với lông mày và sống mũi (" + detail +
                           "): có thể chính lông mày / sống mũi bị đánh lệch, hoặc do tư thế; không khẳng định mắt nào "
                           "sai", s.frame, s, status="not_evaluable", measures={**m, "reason": "both_eyes_shifted"})
        parts = [f"so với lông mày và sống mũi: {detail}"]
        if other_main is None:
            parts.append("không có mắt kia để đối chiếu")
            confidence = "trung bình"
        else:
            parts.append("mắt kia vẫn đúng chỗ so với lông mày và sống mũi")
            if pair is not None and pair["status"] == "warning":
                parts.append("khoảng cách tới mắt kia cũng bất thường: " + self._detail(pair, scored, vals, px))
            confidence = main["confidence"]
        if box and box["status"] == "warning":
            parts.append("vị trí trong box face cũng bất thường")
        near = m["neighbour_frames"]
        parts.append("đối chiếu " + (f"frame {', '.join(map(str, near))}" if near else "không có frame lân cận"))
        doubt = ""
        if i["reference_outliers"]:
            doubt = ("; lưu ý: khi căn, " + ", ".join(f"điểm {', '.join(ns)} của {lb}"
                                                     for lb, ns in i["reference_outliers"].items()) +
                     " không khớp khuôn mặt điển hình: có thể chính bộ phận đó lệch")
        m.update(measures=main["measures"], confidence=confidence)
        return Finding("Cả nhóm mắt bị đặt lệch vị trí: " + "; ".join(parts) + f" (mức nghi ngờ {confidence}){doubt}",
                       s.frame, s, corners, measures=m)

    @staticmethod
    def _detail(verdict, scored, vals, px):
        text = {"dx": "lệch ngang", "dy": "lệch dọc", "rdx": "lệch ngang", "rdy": "lệch dọc"}
        out = []
        for k in verdict["measures"]:
            x = scored[k]
            z = ([f"z job = {x['z']:.1f}"] if "z" in x else []) + ([f"z lân cận = {x['zt']:.1f}"] if "zt" in x else [])
            out.append(f"tâm mắt {text[k]} {vals[k] * px:+.0f} px ({', '.join(z)})")
        return ", ".join(out)
