"""7. Convex Hull / Extremum (group B, Shape & Topology): the convex hull of a point set, and its extreme point along a direction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from qc.algorithms.base import AlgorithmMixin
from qc.geometry import XY, orient


class ConvexHullExtremumMixin(AlgorithmMixin):
    """Two separate ideas grouped in one entry:

    - convex hull: Andrew's monotone chain, O(n log n);
    - extremum: the point with the smallest / largest projection on a direction (min/max after projection).

    The hull loses concave parts; an extremum along the image x axis is wrong when the head tilts:
    pass the face's own axis as `direction` instead.
    """

    name = "convex_hull_extremum"

    @staticmethod
    def convex_hull(points: Sequence[XY]) -> list[XY]:
        """Vertices of the convex hull in order (Andrew's monotone chain); collinear points dropped."""
        pts = sorted(set(map(tuple, points)))
        if len(pts) <= 2:
            return list(pts)
        lower: list[XY] = []
        for p in pts:
            while len(lower) >= 2 and orient(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        upper: list[XY] = []
        for p in reversed(pts):
            while len(upper) >= 2 and orient(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        return lower[:-1] + upper[:-1]

    @staticmethod
    def extreme_points(points: Mapping[str, XY], direction: XY = (1.0, 0.0)) -> tuple[str, str]:
        """(name with the smallest projection, name with the largest) on `direction`.
        Default direction (1, 0): left-most and right-most point of the image."""
        if not points:
            raise ValueError("cần ít nhất một điểm")
        proj = {n: p[0] * direction[0] + p[1] * direction[1] for n, p in points.items()}
        return min(proj, key=proj.get), max(proj, key=proj.get)

    @staticmethod
    def extremum_gap(points: Mapping[str, XY], name: str, direction: XY = (1.0, 0.0), end: str = "max") -> float:
        """How far (in units of |direction|) the point `name` is from being the extreme one at `end`
        ('min' or 'max'): 0 when it is the extreme point, > 0 when another point goes further."""
        if end not in ("min", "max"):
            raise ValueError(f"end phải là 'min' hoặc 'max', không phải {end!r}")
        proj = {n: p[0] * direction[0] + p[1] * direction[1] for n, p in points.items()}
        mine = proj[name]
        return max(proj.values()) - mine if end == "max" else mine - min(proj.values())
