"""2. IoU / Overlap Ratio (group A, Basic Geometry): how much two regions cover each other."""

from __future__ import annotations

from qc.algorithms.base import AlgorithmMixin
from qc.geometry import BBox, bbox_area


class IouOverlapMixin(AlgorithmMixin):
    """Two different overlap measures (not synonyms) on axis-aligned boxes (x1, y1, x2, y2):

    - IoU(A, B)            = area(A ∩ B) / area(A ∪ B)   (symmetric)
    - overlap ratio of A   = area(A ∩ B) / area(A)       (the denominator must be named)

    Two real objects may overlap: a high IoU alone does not prove a duplicate drawing.
    """

    name = "iou_overlap"

    @staticmethod
    def intersection_box(a: BBox, b: BBox) -> BBox | None:
        """The common box of a and b, or None when they do not overlap."""
        x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None

    @staticmethod
    def iou(a: BBox, b: BBox) -> float:
        """Intersection over union, in [0, 1]; 0 when both boxes are empty."""
        ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        inter = bbox_area((ix1, iy1, ix2, iy2))
        union = bbox_area(a) + bbox_area(b) - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def overlap_ratio(a: BBox, b: BBox) -> float:
        """area(a ∩ b) / area(a): the share of a covered by b, in [0, 1]; 0 when a is empty."""
        ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        area = bbox_area(a)
        return bbox_area((ix1, iy1, ix2, iy2)) / area if area > 0 else 0.0

    @staticmethod
    def spill(inner: BBox, outer: BBox) -> float:
        """Largest distance (px) by which inner sticks out of outer on any side; 0 when inside."""
        return max(outer[0] - inner[0], outer[1] - inner[1], inner[2] - outer[2], inner[3] - outer[3], 0.0)
