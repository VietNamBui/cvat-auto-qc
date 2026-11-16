"""3. Point-in-Polygon (group A, Basic Geometry): is a point inside, outside or on the border of a region."""

from __future__ import annotations

from collections.abc import Sequence

from qc.algorithms.base import AlgorithmMixin
from qc.geometry import XY, BBox, distance, orient


class PointInPolygonMixin(AlgorithmMixin):
    """A geometry problem, solved here by ray casting (even-odd rule), with an explicit border case.

    The reference region must be trustworthy; points right on the border are reported apart
    ("boundary") so a rule can decide what to do with them.
    """

    name = "point_in_polygon"

    @staticmethod
    def locate_point(p: XY, polygon: Sequence[XY], border: float = 1e-9) -> str:
        """'inside', 'outside' or 'boundary' (within `border` px of an edge). Ray casting."""
        n = len(polygon)
        if n < 3:
            raise ValueError("polygon cần ít nhất 3 đỉnh")
        for i in range(n):
            a, b = polygon[i], polygon[(i + 1) % n]
            seg = distance(a, b)
            if seg == 0:
                if distance(p, a) <= border:
                    return "boundary"
                continue
            if abs(orient(a, b, p)) / seg <= border and \
                    min(a[0], b[0]) - border <= p[0] <= max(a[0], b[0]) + border and \
                    min(a[1], b[1]) - border <= p[1] <= max(a[1], b[1]) + border:
                return "boundary"
        inside = False
        x, y = p
        for i in range(n):
            (x1, y1), (x2, y2) = polygon[i], polygon[(i + 1) % n]
            if (y1 > y) != (y2 > y):
                x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < x_cross:
                    inside = not inside
        return "inside" if inside else "outside"

    @staticmethod
    def inside_rect(p: XY, rect: BBox, tolerance: float = 0.0) -> bool:
        """Point inside an axis-aligned rectangle (x1, y1, x2, y2), border and `tolerance` px included."""
        return rect[0] - tolerance <= p[0] <= rect[2] + tolerance and rect[1] - tolerance <= p[1] <= rect[3] + tolerance

    @staticmethod
    def rect_overflow(box: BBox, rect: BBox) -> dict[str, float]:
        """How far (px) a box goes past each side of a rectangle: {'left': .., 'top': .., 'right': .., 'bottom': ..};
        only the sides it crosses are listed."""
        over = {"left": rect[0] - box[0], "top": rect[1] - box[1], "right": box[2] - rect[2], "bottom": box[3] - rect[3]}
        return {k: v for k, v in over.items() if v > 0}
