from qc import dms_face
from qc.algorithms import AngleVectorMixin, PointLineDistanceMixin
from qc.model import Finding
from qc.rules.base import Rule

LT, LP = dms_face.EYEBROW_LEFT, dms_face.EYEBROW_RIGHT
MT, MP = dms_face.EYE_LEFT, dms_face.EYE_RIGHT
BROWS, EYES = (LT, LP), (MT, MP)


# the measures (signed distance to the face midline, PCA of the nose) run in the shared feature
# qc/dms_face.side_verdict; the mixins name the algorithms of the library this rule relies on
class Dms002EyebrowSideSwap(Rule, PointLineDistanceMixin, AngleVectorMixin):
    """DMS-002. Dựng đường giữa mặt không phụ thuộc nhãn (sống mũi; thiếu sống mũi thì đường nối trung điểm
    hai lông mày với trung điểm hai mắt) rồi xem mỗi bộ phận nằm phía nào: long_may_trai phải cùng phía
    mat_trai, long_may_phai cùng phía mat_phai. Không dùng trục x của ảnh, nên đúng cả khi mặt nghiêng hay ảnh
    lật gương. Một frame chỉ cho biết mắt và lông mày có mâu thuẫn không; để biết nhóm nào sai (chỉ lông mày,
    chỉ mắt, hay cả hai cùng đổi) cần bằng chứng thêm: (1) cùng người ở tối đa {MAX_REFS} frame đáng tin gần
    nhất trong ±{REF_WINDOW} frame (cần ít nhất {MIN_REFS} frame, đồng ý với nhau); (2) cách đánh số trong từng
    bộ phận: đầu trong (4, 5, 18, 22) phải gần đường giữa mặt hơn đầu ngoài (0, 9, 14, 26). Không có bằng chứng
    phân biệt thì không đánh giá được. Bộ phận nằm sát đường giữa mặt (dưới {MIN_SIDE_OFFSET} lần khoảng cách
    hai mắt) cũng không đánh giá được. Chỉ báo LÔNG MÀY bị đổi bên; mắt bị đổi bên do DMS-011 báo (cùng phân
    tích). Không bắt được trường hợp cả mắt lẫn lông mày cùng đổi ở mọi frame."""

    id = "DMS_002_EYEBROW_SIDE_SWAP"
    labels = BROWS + EYES
    MIN_SIDE_OFFSET = dms_face.SIDE_MIN_OFFSET
    REF_WINDOW = dms_face.SIDE_REF_WINDOW
    MAX_REFS = dms_face.SIDE_MAX_REFS
    MIN_REFS = dms_face.SIDE_MIN_REFS

    def check(self, job, ctx):
        # the side analysis is a shared feature (qc/dms_face.py): DMS-001 and DMS-003 use it to leave
        # left / right problems to this rule instead of reporting them a second time
        for frame, ff in dms_face.faces(job).items():
            for s, why in ff.unassigned:
                if s.label in BROWS and not ctx.hidden(s):
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": "face_matching"})
            for face in ff.faces:
                parts = [face.parts.get(lb) for lb in BROWS + EYES]
                anchor = face.parts.get(LT) or face.parts.get(LP)
                if anchor is None or any(ctx.hidden(p) for p in parts if p is not None):
                    continue
                yield self._finding(face, anchor, dms_face.side_verdict(job, face))

    def _finding(self, face, anchor, v):
        m = dict(v)
        verdict = v["verdict"]
        if verdict == "not_evaluable":
            return Finding(f"Không đánh giá được: {v['reason']}", face.frame, anchor, status="not_evaluable", measures=m)
        refs = ", ".join(map(str, v["reference_frames"]))
        if verdict == "consistent":
            note = "" if v["reference_side"] is not None else \
                " (không có frame tham chiếu: chưa loại trừ được cả mắt lẫn lông mày cùng đổi)"
            return Finding("Lông mày và mắt cùng phía, nhất quán" + note, face.frame, anchor, status="pass", measures=m)
        if verdict == "ambiguous":
            if v["reason"] == "all_reversed":
                text = ("cả bốn bộ phận đều đánh số ngược (đầu trong xa sống mũi hơn đầu ngoài): hoặc cả lông mày lẫn "
                        "mắt bị đổi bên, hoặc đúng bên nhưng đánh số ngược; không có frame tham chiếu để phân biệt")
            else:
                text = ("lông mày và mắt mâu thuẫn trái/phải nhưng không xác định được nhóm nào sai (frame tham chiếu "
                        f"{v['reference_issue']}, cách đánh số không phân biệt được)")
            return Finding("Không đánh giá được: " + text, face.frame, anchor, status="not_evaluable", measures=m)
        if verdict == "eyes_swapped":       # the eyebrows are right: the eyes are DMS-011's business
            return Finding("Lông mày đúng bên; nhóm MẮT có dấu hiệu bị gán đổi bên (xem DMS-011)", face.frame, anchor,
                           status="pass", measures=m)
        if verdict == "both_swapped":
            why = f"cùng người ở frame {refs} có lông mày (và mắt) ở phía ngược lại"
            if v["all_reversed"]:
                why += "; cách đánh số của lông mày cũng ngược với vị trí (đầu trong xa sống mũi)"
            also = " Mắt cũng đổi bên (DMS-011 báo riêng)."
        else:
            why = (f"mắt khớp với cùng người ở frame {refs}" if v["evidence"] == "frames" else
                   "đầu trong / đầu ngoài của lông mày bị ngược với vị trí, của mắt thì đúng")
            also = ""
        return Finding(f"long_may_trai đang nằm cùng phía với mat_phai, long_may_phai cùng phía với mat_trai (so với "
                       f"đường giữa mặt theo {v['midline']}); {why}.{also}", face.frame, anchor,
                       position=self._union(face, BROWS), measures=m,
                       title="Lông mày trái/phải bị gán đổi bên",
                       hint="đặt lại hai skeleton lông mày về đúng bên: long_may_trai ở lông mày phía mat_trai, "
                            "long_may_phai ở lông mày phía mat_phai.")

    @staticmethod
    def _union(face, labels):
        boxes = [face.parts[lb].bbox() for lb in labels if face.parts.get(lb) is not None]
        boxes = [x for x in boxes if x]
        if not boxes:
            return None
        return (min(x[0] for x in boxes), min(x[1] for x in boxes), max(x[2] for x in boxes), max(x[3] for x in boxes))
