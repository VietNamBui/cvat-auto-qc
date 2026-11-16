"""1. Euclidean Distance (group A, Basic Geometry): straight-line distance between two 2D points."""

from __future__ import annotations

from collections.abc import Mapping

from qc.algorithms.base import AlgorithmMixin
from qc.geometry import XY, distance


class EuclideanDistanceMixin(AlgorithmMixin):
    """d(a, b) = sqrt((x2 - x1)^2 + (y2 - y1)^2), in pixels.

    A metric, not a detector: it says how far two points are, never whether they are wrong.
    Normalize by the size of the face / object before comparing people or cameras.
    """

    name = "euclidean_distance"

    @staticmethod
    def euclidean(a: XY, b: XY) -> float:
        """Distance between two points (px)."""
        return distance(a, b)

    @staticmethod
    def normalized_distance(a: XY, b: XY, scale: float) -> float | None:
        """Distance divided by a reference length (face width, box diagonal...); None if scale <= 0."""
        return distance(a, b) / scale if scale > 0 else None

    @staticmethod
    def coincident_pairs(points: Mapping[str, XY], eps: float = 1.0) -> list[tuple[str, str]]:
        """Pairs of named points closer than eps px (points stacked on each other), in input order."""
        if eps < 0:
            raise ValueError("eps phải >= 0")
        names = list(points)
        return [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
                if distance(points[a], points[b]) <= eps]

    @staticmethod
    def near_origin(points: Mapping[str, XY], eps: float = 1.0) -> list[str]:
        """Points left at (0, 0) (within eps px): typical of a point that was never placed."""
        return [n for n, p in points.items() if distance(p, (0.0, 0.0)) <= eps]
