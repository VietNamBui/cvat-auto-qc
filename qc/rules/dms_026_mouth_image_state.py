from qc import dms_face
from qc.algorithms import EuclideanDistanceMixin
from qc.model import Finding
from qc.rules.base import Rule


class Dms026MouthImageState(Rule, EuclideanDistanceMixin):
    """DMS-026 (chưa hoàn thiện: chưa có bộ phân tích ảnh). So trạng thái miệng ước lượng TỪ ẢNH với annotation.
    Chỉ dùng bằng chứng loại "pixel" do bộ phân tích ảnh truyền thống (OpenCV: ROI miệng, grayscale / CLAHE,
    biên, contour, + thời gian; không AI / ML, ảnh tải từ CVAT nội bộ, xử lý tại chỗ) cung cấp và được chính nó
    đánh dấu là đủ tin cậy. Annotation được coi là "miệng đóng" khi cả ba cặp môi trong (43,47), (44,48), (45,49)
    cách nhau không quá {CLOSED_PAIR_TOLERANCE_PX} px (đây chỉ là đọc annotation, bằng chứng trạng thái là ảnh).
    Cảnh báo khi ảnh cho thấy miệng MỞ mà annotation vẽ miệng đóng. Trường hợp ngược lại (ảnh đóng, annotation
    mở) là việc của DMS-014 (dùng chung bằng chứng), không báo trùng. Chưa có bằng chứng ảnh, ảnh không tải được,
    mờ / bị che, hoặc bằng chứng chưa đủ tin cậy: không đánh giá được."""

    id = "DMS_026_MOUTH_IMAGE_STATE"
    labels = (dms_face.LIP_INNER,)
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
        if state is None or state.get("kind") != "pixel":
            return Finding("Không đánh giá được: chưa có bằng chứng trạng thái miệng từ ảnh (bộ phân tích ảnh chưa "
                           "được xây dựng / hiệu chỉnh)", s.frame, s, status="not_evaluable",
                           measures={"reason": "no_pixel_evidence"})
        m = {"image_state": state.get("state"), "evidence": state.get("source"), "reliable": bool(state.get("reliable"))}
        m.update({k: v for k, v in state.items() if k not in ("state", "source", "reliable")})
        if not state.get("reliable") or state.get("state") not in ("open", "closed"):
            why = state.get("reason") or "bằng chứng ảnh chưa đủ tin cậy"
            return Finding(f"Không đánh giá được: {why} ({state.get('source')})", s.frame, s, status="not_evaluable",
                           measures=m)
        pts = {p.name: (p.x, p.y) for p in s.points if not p.outside and not p.occluded}
        pairs = {f"{a}-{b}": self.euclidean(pts[a], pts[b]) for a, b in dms_face.INNER_LIP_PAIRS
                 if a in pts and b in pts}
        if len(pairs) < len(dms_face.INNER_LIP_PAIRS):
            return Finding("Không đánh giá được: thiếu hoặc che điểm của các cặp môi trong", s.frame, s,
                           status="not_evaluable", measures=m)
        drawn_closed = all(v <= self.CLOSED_PAIR_TOLERANCE_PX for v in pairs.values())
        m.update(pair_distance_px={k: round(v, 1) for k, v in pairs.items()},
                 annotation_state="closed" if drawn_closed else "open")
        if state["state"] == "open" and drawn_closed:
            return Finding(f"Ảnh cho thấy miệng mở ({state.get('source')}) nhưng annotation vẽ miệng đóng: ba cặp môi "
                           f"trong cách {', '.join(f'{v:.0f}' for v in pairs.values())} px", s.frame, s,
                           sorted({n for k in pairs for n in k.split('-')}, key=int), measures=m)
        if state["state"] == "closed" and not drawn_closed:
            return Finding("Ảnh cho thấy miệng đóng, annotation vẽ miệng mở: xem DMS-014 (không báo trùng)", s.frame, s,
                           status="pass", measures={**m, "left_to": "DMS-014"})
        return Finding(f"Annotation khớp trạng thái miệng từ ảnh ({state['state']})", s.frame, s, status="pass",
                       measures=m)
