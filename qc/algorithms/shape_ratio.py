"""9. Shape Ratio Analysis (group B, Shape & Topology): dimensionless ratios describing a shape."""

from __future__ import annotations

from collections.abc import Sequence

from qc.algorithms.base import AlgorithmMixin
from qc.geometry import XY, BBox, distance


class ShapeRatioMixin(AlgorithmMixin):
    """Width / height of a box, ratio of two distances, opening ratio (EAR of the eye, MAR of the mouth).

    A ratio computed from the annotation describes how the annotation draws the eye or mouth; it
    does not prove on its own that the real eye is closed. Each keypoint layout needs its own pairs.
    """

    name = "shape_ratio"

    @staticmethod
    def box_dimensions(box: BBox) -> tuple[float, float]:
        """(width, height) of a box (x1, y1, x2, y2), in px."""
        return box[2] - box[0], box[3] - box[1]

    @staticmethod
    def aspect_ratio(box: BBox) -> float | None:
        """width / height; None for a box of height 0."""
        w, h = box[2] - box[0], box[3] - box[1]
        return w / h if h > 0 else None

    @staticmethod
    def distance_ratio(numerator: tuple[XY, XY], denominator: tuple[XY, XY]) -> float | None:
        """distance(numerator pair) / distance(denominator pair); None when the denominator is 0."""
        den = distance(*denominator)
        return distance(*numerator) / den if den > 0 else None

    @staticmethod
    def opening_ratio(horizontal: tuple[XY, XY], verticals: Sequence[tuple[XY, XY]]) -> float | None:
        """mean(vertical distances) / horizontal distance. With the 6-point eye layout:
        horizontal = (p1, p4), verticals = [(p2, p6), (p3, p5)] -> Eye Aspect Ratio (EAR).
        The same formula on mouth points gives MAR. None when the horizontal distance is 0."""
        h = distance(*horizontal)
        if h == 0 or not verticals:
            return None
        return sum(distance(a, b) for a, b in verticals) / len(verticals) / h
