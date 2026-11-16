"""8. Geometry Topology (group B, Shape & Topology): geometric / topological consistency of landmarks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from qc.algorithms.base import AlgorithmMixin
from qc.geometry import XY, segments_intersect


class GeometryTopologyMixin(AlgorithmMixin):
    """A descriptive label (Geometric / Topological Consistency Checks), not one standard algorithm:
    order of keypoints along an axis, segment intersection along the edges of a part, adjacency.

    Increasing point ids do not mean the edges follow the right ring: always pass the real
    topology of the part (its edges, in order), never assume 14 -> 15 -> ... -> 21.
    """

    name = "geometry_topology"

    @staticmethod
    def axis_order_errors(points: Mapping[str, XY], pairs: Iterable[tuple], axis: str = "x",
                          min_gap: float = 0.0) -> list[tuple[str, str, float, float]]:
        """Pairs (a, b) where a does not come before b along the axis (x: a left of b; y: a above b)
        by more than min_gap px. Returns (a, b, coord of a, coord of b). Pairs with a point missing
        from `points` (outside, not placed) are skipped."""
        if axis not in ("x", "y"):
            raise ValueError(f"axis phải là 'x' hoặc 'y', không phải {axis!r}")
        k = 0 if axis == "x" else 1
        bad = []
        for a, b in pairs:
            a, b = str(a), str(b)
            if a in points and b in points:
                va, vb = points[a][k], points[b][k]
                if not va + min_gap < vb:
                    bad.append((a, b, va, vb))
        return bad

    @staticmethod
    def sequence_breaks(values: Sequence[float], tolerance: float = 0.0) -> list[int]:
        """Positions i where values[i + 1] goes back below values[i] by more than tolerance
        (values = positions of the points along an axis, in the expected order)."""
        return [i for i in range(len(values) - 1) if values[i + 1] < values[i] - tolerance]

    @staticmethod
    def out_of_order(values: Sequence[float]) -> list[int]:
        """Smallest set of positions to move so the values become increasing: the positions outside
        a longest increasing subsequence. Names the misplaced point(s) instead of every broken pair."""
        n = len(values)
        best, prev = [1] * n, [-1] * n
        for i in range(n):
            for j in range(i):
                if values[j] < values[i] and best[j] + 1 > best[i]:
                    best[i], prev[i] = best[j] + 1, j
        keep, i = set(), max(range(n), key=lambda k: best[k]) if n else -1
        while i >= 0:
            keep.add(i)
            i = prev[i]
        return [i for i in range(n) if i not in keep]

    @staticmethod
    def misplaced(values: Sequence[float], tolerance: float = 0.0) -> list[int]:
        """Positions of the point(s) placed out of order in a sequence that should increase.
        One swapped pair where either point could be the wrong one gives both (no false precision);
        otherwise the positions outside a longest increasing subsequence."""
        back = GeometryTopologyMixin.sequence_breaks(values, tolerance)
        if len(back) == 1:
            i = back[0]
            fixes = [k for k in (i, i + 1)
                     if not GeometryTopologyMixin.sequence_breaks(list(values[:k]) + list(values[k + 1:]), tolerance)]
            if fixes:
                return fixes
        return GeometryTopologyMixin.out_of_order(values)

    @staticmethod
    def edge_crossings(points: Mapping[str, XY], edges: Sequence[tuple]) -> list[tuple[tuple, tuple]]:
        """Pairs of edges (a, b) of the part's topology that cross each other. Edges sharing a point
        are not compared; edges with a missing point are skipped."""
        es = [(str(a), str(b)) for a, b in edges if str(a) in points and str(b) in points]
        found = []
        for i, (a, b) in enumerate(es):
            for c, d in es[i + 1:]:
                if {a, b} & {c, d}:
                    continue
                if segments_intersect(points[a], points[b], points[c], points[d]):
                    found.append(((a, b), (c, d)))
        return found

    @staticmethod
    def ring_edges(names: Sequence) -> list[tuple[str, str]]:
        """Edges of a closed ring through the points in the given order (last joins first).
        Only for parts whose guideline really draws the contour in this order."""
        names = [str(n) for n in names]
        return [(names[i], names[(i + 1) % len(names)]) for i in range(len(names))] if len(names) >= 3 else []
