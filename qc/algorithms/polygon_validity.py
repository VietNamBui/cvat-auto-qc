"""6. Polygon Validity (group B, Shape & Topology): is a polygon a valid, non-degenerate shape."""

from __future__ import annotations

from collections.abc import Sequence

from qc.algorithms.base import AlgorithmMixin
from qc.geometry import XY, segments_intersect


class PolygonValidityMixin(AlgorithmMixin):
    """A group of validity checks: distinct vertices, area (shoelace formula), self-intersection.

    A mathematically valid polygon can still break the guideline or sit on the wrong place.
    """

    name = "polygon_validity"

    @staticmethod
    def shoelace_area(points: Sequence[XY]) -> float:
        """Absolute area of the closed polygon (shoelace formula); 0 below 3 points."""
        n = len(points)
        if n < 3:
            return 0.0
        s = 0.0
        for i in range(n):
            x1, y1 = points[i]
            x2, y2 = points[(i + 1) % n]
            s += x1 * y2 - x2 * y1
        return abs(s) / 2.0

    @staticmethod
    def distinct_vertices(points: Sequence[XY], eps: float = 1e-6) -> int:
        """Number of vertices once repeated ones (closer than eps) are merged."""
        kept: list[XY] = []
        for p in points:
            if all(abs(p[0] - q[0]) > eps or abs(p[1] - q[1]) > eps for q in kept):
                kept.append(p)
        return len(kept)

    @staticmethod
    def self_intersections(points: Sequence[XY], closed: bool = True) -> list[tuple[int, int]]:
        """Pairs of non-adjacent edges (i, j) that cross. Edge i joins point i and i+1 (the last edge
        closes the ring when `closed`). O(n²), fine for annotation polygons."""
        n = len(points)
        m = n if closed else n - 1
        if m < 3:
            return []
        edges = [(points[i], points[(i + 1) % n]) for i in range(m)]
        found = []
        for i in range(m):
            for j in range(i + 1, m):
                if j == i + 1 or (closed and i == 0 and j == m - 1):
                    continue  # adjacent edges share a vertex
                if segments_intersect(*edges[i], *edges[j]):
                    found.append((i, j))
        return found
