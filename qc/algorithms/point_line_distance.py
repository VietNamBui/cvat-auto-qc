"""4. Point-to-Line Distance (group A, Basic Geometry): how far a point is from a reference line or segment."""

from __future__ import annotations

from collections.abc import Sequence

from qc.algorithms.angle_vector import AngleVectorMixin
from qc.algorithms.base import AlgorithmMixin
from qc.geometry import XY, distance, orient


class PointLineDistanceMixin(AlgorithmMixin):
    """Perpendicular distance |(b - a) x (p - a)| / |b - a| from p to the line through a and b.

    The distance to the *segment* [a, b] is another measure (it stops at the end points).
    Facial lines are not always straight when the head turns: use soft thresholds.
    """

    name = "point_line_distance"

    @staticmethod
    def line_distance(p: XY, a: XY, b: XY) -> float | None:
        """Distance from p to the infinite line (a, b); None when a and b coincide (no line)."""
        length = distance(a, b)
        return abs(orient(a, b, p)) / length if length > 0 else None

    @staticmethod
    def signed_line_offset(p: XY, a: XY, b: XY) -> float | None:
        """Signed distance from p to the line a -> b: > 0 on the right of the direction a -> b on
        screen (y down), < 0 on the left. None when a == b."""
        length = distance(a, b)
        return orient(a, b, p) / length if length > 0 else None

    @staticmethod
    def segment_distance(p: XY, a: XY, b: XY) -> float:
        """Distance from p to the segment [a, b] (to the nearest end point beyond the segment)."""
        dx, dy = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dy * dy
        if length2 == 0:
            return distance(p, a)
        t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2))
        return distance(p, (a[0] + t * dx, a[1] + t * dy))

    @staticmethod
    def fit_line(points: Sequence[XY]) -> tuple[XY, XY] | None:
        """Line that best fits the points (total least squares): (a point on it, unit direction).
        None below 2 distinct points."""
        pca = AngleVectorMixin.principal_direction(points)
        if pca is None:
            return None
        n = len(points)
        return (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n), pca[0]

    @staticmethod
    def chain_deviation(points: Sequence[XY]) -> list[float] | None:
        """Distances of the middle points of a chain to the line through its first and last point
        (e.g. nose bridge 10-13); None when the end points coincide."""
        if len(points) < 3:
            return []
        a, b = points[0], points[-1]
        length = distance(a, b)
        if length == 0:
            return None
        return [abs(orient(a, b, p)) / length for p in points[1:-1]]
