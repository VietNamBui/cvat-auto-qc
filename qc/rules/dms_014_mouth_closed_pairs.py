from qc import dms_face
from qc.algorithms import EuclideanDistanceMixin
from qc.model import Finding
from qc.rules.base import Rule


class Dms014MouthClosedPairs(Rule, EuclideanDistanceMixin):
    """DMS-014. Chỉ áp dụng khi có bằng chứng ĐỘC LẬP rằng miệng đang đóng: attribute trạng thái miệng đã được
    guideline xác nhận ý nghĩa, hoặc bằng chứng do bộ phân tích khác cung cấp (ví dụ phân tích ảnh đã hiệu
    chỉnh) và được chính nó đánh dấu là đủ tin cậy. Không bao giờ dùng khoảng cách các điểm môi để suy ra miệng
    đóng (suy luận vòng tròn). Khi miệng đóng: ba cặp môi trong (43,47), (44,48), (45,49) phải gần trùng nhau; một
    cặp cách nhau quá {CLOSED_PAIR_TOLERANCE_PX} px (hai lần click, mỗi lần sai số {PRECISION_PX} px; tạm, chờ hiệu
    chỉnh) là bất thường (khoảng cách / chiều rộng miệng ghi kèm). Miệng mở: không áp dụng. Không có nguồn độc
    lập, bằng chứng chưa đủ tin cậy, hoặc mọi cặp đều thiếu / bị che: không đánh giá được."""

    id = "DMS_014_MOUTH_CLOSED_PAIRS"
    labels = (dms_face.LIP_INNER,)
    PRECISION_PX = dms_face.EYE_PRECISION_PX
    CLOSED_PAIR_TOLERANCE_PX = dms_face.EYE_COINCIDENT_PX

    def check(self, job, ctx):
        for frame, ff in dms_face.faces(job).items():
            for s, why in ff.unassigned:
                if s.label in self.labels and not ctx.hidden(s):
                    yield Finding(f"Không đánh giá được: {why}", frame, s, status="not_evaluable",
                                  measures={"reason": "face_matching"})
            for face in ff.faces:
                s = face.parts.get(dms_face.LIP_INNER)
                if s is not None and not ctx.hidden(s):
                    yield self._judge(job, face, s)

    def _judge(self, job, face, s):
        state = dms_face.mouth_state(job, face)
        if state is None:
            return Finding("Không đánh giá được: không có bằng chứng độc lập về trạng thái miệng (không có attribute "
                           "trạng thái miệng được guideline xác nhận, chưa có phân tích ảnh đủ tin cậy); khoảng cách "
                           "các điểm môi không được dùng để tự xác nhận", s.frame, s, status="not_evaluable",
                           measures={"reason": "no_independent_mouth_state"})
        m = {"mouth_state": state.get("state"), "evidence": state.get("source"), "reliable": bool(state.get("reliable"))}
        m.update({k: v for k, v in state.items() if k not in ("state", "source", "reliable")})
        if not state.get("reliable"):
            return Finding(f"Không đánh giá được: bằng chứng trạng thái miệng chưa đủ tin cậy ({state.get('source')})",
                           s.frame, s, status="not_evaluable", measures=m)
        if state.get("state") == "open":
            return Finding(f"Không áp dụng: miệng mở theo {state.get('source')}", s.frame, s, status="pass",
                           measures={**m, "applies": False})
        if state.get("state") != "closed":
            return Finding(f"Không đánh giá được: trạng thái miệng không rõ ({state.get('state')!r})", s.frame, s,
                           status="not_evaluable", measures=m)
        pts = {p.name: (p.x, p.y) for p in s.points if not p.outside and not p.occluded}
        pairs, skipped = {}, []
        for up, lo in dms_face.INNER_LIP_PAIRS:
            if up in pts and lo in pts:
                pairs[f"{up}-{lo}"] = self.euclidean(pts[up], pts[lo])
            else:
                skipped.append(f"{up}-{lo}")
        outer = face.parts.get(dms_face.LIP_OUTER)
        lay = dms_face.MOUTH_LAYOUT[dms_face.LIP_OUTER]
        corners = {p.name: (p.x, p.y) for p in outer.points if not p.outside and p.name in (lay["left"], lay["right"])} \
            if outer is not None else {}
        width = self.euclidean(corners[lay["left"]], corners[lay["right"]]) if len(corners) == 2 else None
        m.update(pair_distance_px={k: round(v, 1) for k, v in pairs.items()}, skipped_pairs=skipped,
                 tolerance_px=self.CLOSED_PAIR_TOLERANCE_PX,
                 pair_distance_norm={k: round(v / width, 3) for k, v in pairs.items()} if width else None)
        if not pairs:
            return Finding("Không đánh giá được: mọi cặp môi trong đều thiếu hoặc bị che", s.frame, s,
                           status="not_evaluable", measures=m)
        far = {k: v for k, v in pairs.items() if v > self.CLOSED_PAIR_TOLERANCE_PX}
        if far:
            detail = ", ".join(f"{k} cách {v:.0f} px" for k, v in far.items())
            return Finding(f"Miệng đóng (theo {state.get('source')}) nhưng cặp môi trong không trùng nhau: {detail} "
                           f"(dung sai {self.CLOSED_PAIR_TOLERANCE_PX:g} px)", s.frame, s,
                           sorted({n for k in far for n in k.split("-")}, key=int), measures=m)
        note = f" (cặp {', '.join(skipped)} thiếu hoặc bị che, không kiểm)" if skipped else ""
        return Finding(f"Miệng đóng (theo {state.get('source')}), các cặp môi trong gần trùng nhau{note}", s.frame, s,
                       status="pass", measures=m)
