from qc.algorithms import EuclideanDistanceMixin
from qc.model import Finding
from qc.rules.base import Rule


class PointHiddenNotFlagged(Rule, EuclideanDistanceMixin):
    """Điểm chồng lên điểm khác (cách nhau dưới {EPS} px) hoặc nằm ở gốc (0,0) mà không có cờ occluded/outside
    (dấu hiệu gián tiếp của điểm bị che). Bỏ qua face_landmark: guideline 50 điểm cho mắt nhắm / miệng ngậm
    làm các điểm trùng nhau có chủ đích."""

    id = "POINT_HIDDEN_NOT_FLAGGED"
    EPS = 1.0  # px
    SKIP_LABELS = ("face_landmark",)

    def check(self, job, ctx):
        for s in self.skeletons(ctx, None):
            if s.label in self.SKIP_LABELS:
                continue
            visible = self.points_xy(s)
            occluded = {p.name for p in s.points if p.occluded}
            suspects, reasons = [], []
            origin = [n for n in self.near_origin(visible, self.EPS) if n not in occluded]
            if origin:
                suspects += origin
                reasons.append(f"điểm {', '.join(origin)} ở gốc (0,0)")
            seen = set()
            for a, b in self.coincident_pairs(visible, self.EPS):
                pair = [n for n in (a, b) if n not in occluded and n not in seen]
                if pair:  # at least one of the two stacked points carries no flag
                    seen.update(pair)
                    suspects += pair
                    reasons.append(f"điểm {a} và {b} trùng vị trí")
            if suspects:
                yield Finding("Có thể là điểm bị che nhưng chưa đánh cờ occluded/outside: " + "; ".join(reasons),
                              s.frame, s, list(dict.fromkeys(suspects)))
