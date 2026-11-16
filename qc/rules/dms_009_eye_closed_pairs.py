from qc import dms_face
from qc.algorithms import EuclideanDistanceMixin
from qc.model import Finding
from qc.rules.base import Rule


class Dms009EyeClosedPairs(Rule, EuclideanDistanceMixin):
    """DMS-009. Chỉ áp dụng khi có bằng chứng ĐỘC LẬP rằng mắt đang nhắm: attribute trạng thái mắt đã được
    guideline xác nhận ý nghĩa, hoặc bằng chứng do bộ phân tích khác cung cấp (ví dụ phân tích ảnh đã hiệu
    chỉnh) và được chính nó đánh dấu là đủ tin cậy. Không bao giờ dùng khoảng cách mí mắt để suy ra mắt nhắm
    (suy luận vòng tròn). Khi mắt nhắm: các cặp mí đối diện (15,19), (16,20), (17,21) / (23,27), (24,28),
    (25,29) phải gần trùng nhau; một cặp cách nhau quá {CLOSED_PAIR_TOLERANCE_PX} px (hai lần click, mỗi lần
    sai số {PRECISION_PX} px; tạm, chờ hiệu chỉnh) là bất thường. Mắt mở: không áp dụng. Không có nguồn độc
    lập, bằng chứng chưa đủ tin cậy, hoặc mọi cặp đều thiếu / bị che: không đánh giá được."""

    id = "DMS_009_EYE_CLOSED_PAIRS"
    labels = dms_face.EYES
    PRECISION_PX = dms_face.EYE_PRECISION_PX
    CLOSED_PAIR_TOLERANCE_PX = dms_face.EYE_COINCIDENT_PX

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
        state = dms_face.eye_state(job, face, label)
        if state is None:
            return Finding("Không đánh giá được: không có bằng chứng độc lập về trạng thái mắt (không có attribute "
                           "trạng thái mắt được guideline xác nhận, chưa có phân tích ảnh đủ tin cậy); khoảng cách "
                           "mí mắt không được dùng để tự xác nhận", s.frame, s, status="not_evaluable",
                           measures={"reason": "no_independent_eye_state"})
        m = {"eye_state": state.get("state"), "evidence": state.get("source"), "reliable": bool(state.get("reliable"))}
        m.update({k: v for k, v in state.items() if k not in ("state", "source", "reliable")})
        if not state.get("reliable"):
            return Finding(f"Không đánh giá được: bằng chứng trạng thái mắt chưa đủ tin cậy ({state.get('source')})",
                           s.frame, s, status="not_evaluable", measures=m)
        if state.get("state") == "open":
            return Finding(f"Không áp dụng: mắt mở theo {state.get('source')}", s.frame, s, status="pass",
                           measures={**m, "applies": False})
        if state.get("state") != "closed":
            return Finding(f"Không đánh giá được: trạng thái mắt không rõ ({state.get('state')!r})", s.frame, s,
                           status="not_evaluable", measures=m)
        pts = {p.name: (p.x, p.y) for p in s.points if not p.outside and not p.occluded}
        pairs, skipped = {}, []
        for up, lo in dms_face.EYE_LAYOUT[label]["pairs"]:
            if up in pts and lo in pts:
                pairs[f"{up}-{lo}"] = self.euclidean(pts[up], pts[lo])
            else:
                skipped.append(f"{up}-{lo}")
        lay = dms_face.EYE_LAYOUT[label]
        width = self.euclidean(pts[lay["outer"]], pts[lay["inner"]]) if lay["outer"] in pts and lay["inner"] in pts else None
        m.update(pair_distance_px={k: round(v, 1) for k, v in pairs.items()}, skipped_pairs=skipped,
                 tolerance_px=self.CLOSED_PAIR_TOLERANCE_PX,
                 pair_distance_norm={k: round(v / width, 3) for k, v in pairs.items()} if width else None)
        if not pairs:
            return Finding("Không đánh giá được: mọi cặp mí đều thiếu hoặc bị che", s.frame, s,
                           status="not_evaluable", measures=m)
        far = {k: v for k, v in pairs.items() if v > self.CLOSED_PAIR_TOLERANCE_PX}
        if far:
            detail = ", ".join(f"{k} cách {v:.0f} px" for k, v in far.items())
            return Finding(f"Mắt nhắm (theo {state.get('source')}) nhưng cặp mí không trùng nhau: {detail} (dung sai "
                           f"{self.CLOSED_PAIR_TOLERANCE_PX:g} px)", s.frame, s,
                           sorted({n for k in far for n in k.split("-")}, key=int), measures=m)
        note = f" (cặp {', '.join(skipped)} thiếu hoặc bị che, không kiểm)" if skipped else ""
        return Finding(f"Mắt nhắm (theo {state.get('source')}), các cặp mí gần trùng nhau{note}", s.frame, s,
                       status="pass", measures=m)
