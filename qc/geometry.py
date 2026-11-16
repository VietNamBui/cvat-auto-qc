"""Low-level geometry shared by several algorithms of qc/algorithms/ (and data-format helpers).

The named QC techniques (IoU, polygon validity, ratios, ...) live in qc/algorithms/; this module
only keeps the small building blocks they share and the decoding of CVAT formats.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

XY = tuple[float, float]
BBox = tuple[float, float, float, float]


def is_finite(*values: float) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def distance(a: XY, b: XY) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def orient(a: XY, b: XY, c: XY) -> float:
    """Cross product (b - a) x (c - a): > 0 counter-clockwise (in a y-up frame), < 0 clockwise, 0 collinear."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: XY, b: XY, p: XY) -> bool:
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def segments_intersect(p1: XY, p2: XY, q1: XY, q2: XY) -> bool:
    """Segment intersection test (orientation test), touching counts as intersecting."""
    d1 = orient(q1, q2, p1)
    d2 = orient(q1, q2, p2)
    d3 = orient(p1, p2, q1)
    d4 = orient(p1, p2, q2)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and d1 and d2 and d3 and d4:
        return True
    if d1 == 0 and _on_segment(q1, q2, p1):
        return True
    if d2 == 0 and _on_segment(q1, q2, p2):
        return True
    if d3 == 0 and _on_segment(p1, p2, q1):
        return True
    if d4 == 0 and _on_segment(p1, p2, q2):
        return True
    return False


def bbox_area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def mask_tight_bbox(coords: Sequence[float]) -> BBox | None:
    """Tight pixel box of a CVAT mask, or None if the mask is empty.

    CVAT mask points = RLE counts + [left, top, right, bottom]. The RLE covers the
    (right-left+1) x (bottom-top+1) region row by row, alternating 0/1 runs and
    starting with a run of 0s. Returned box uses pixel edges: (x1, y1, x2+1, y2+1).
    """
    if len(coords) < 4:
        return None
    left, top, right, bottom = (int(round(v)) for v in coords[-4:])
    w = right - left + 1
    if w <= 0:
        return None
    rows: list[int] = []
    cols: list[int] = []
    idx, value = 0, 0
    for run in coords[:-4]:
        run = int(run)
        if value == 1 and run > 0:
            start, end = idx, idx + run - 1
            r0, r1 = start // w, end // w
            rows += [r0, r1]
            if r0 == r1:
                cols += [start % w, end % w]
            else:
                cols += [0, w - 1]
        idx += run
        value = 1 - value
    if not rows:
        return None
    return (left + min(cols), top + min(rows), left + max(cols) + 1, top + max(rows) + 1)
