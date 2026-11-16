from qc.algorithms import PolygonValidityMixin
from qc.model import Finding
from qc.rules.base import Rule


class InvalidPolygon(Rule, PolygonValidityMixin):
    """Polygon có dưới 3 điểm, diện tích dưới {MIN_AREA} px², hoặc tự cắt; polyline có dưới 2 điểm."""

    id = "INVALID_POLYGON"
    MIN_AREA = 1.0  # px²

    def check(self, job, ctx):
        for s in ctx.shapes(types=["polygon", "polyline"]):
            pts = s.xy_pairs()
            if s.type == "polyline":
                if len(pts) < 2:
                    yield Finding(f"Polyline chỉ có {len(pts)} điểm (cần >= 2)", s.frame, s)
                continue
            if len(pts) < 3:
                yield Finding(f"Polygon chỉ có {len(pts)} điểm (cần >= 3)", s.frame, s)
                continue
            area = self.shoelace_area(pts)
            if area < self.MIN_AREA:
                yield Finding(f"Polygon có diện tích {area:.1f}px² (< {self.MIN_AREA:g})", s.frame, s)
            if self.self_intersections(pts):
                yield Finding("Polygon tự cắt", s.frame, s)
