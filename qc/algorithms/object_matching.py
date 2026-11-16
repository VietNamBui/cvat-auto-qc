"""12. Object Matching (group D, Temporal & CV): pair the objects of two frames (or two sets) at the lowest total cost."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TypeVar

from qc.algorithms.base import AlgorithmMixin

T = TypeVar("T")
U = TypeVar("U")


class ObjectMatchingMixin(AlgorithmMixin):
    """Build a cost matrix (1 - IoU, center distance, landmark distance...) and solve the
    assignment problem with the Hungarian algorithm (Kuhn-Munkres), O(n³).

    The algorithm only minimizes the cost it is given: it does not know whether two objects are
    the same person. Always pass max_cost so impossible pairs are refused, not forced.
    """

    name = "object_matching"

    @staticmethod
    def cost_matrix(items_a: Sequence[T], items_b: Sequence[U], cost: Callable[[T, U], float]) -> list[list[float]]:
        """cost(a, b) for every pair: rows = items_a, columns = items_b."""
        return [[cost(a, b) for b in items_b] for a in items_a]

    @staticmethod
    def hungarian(cost: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
        """Optimal assignment (row, column) minimizing the total cost; rectangular matrices are padded.
        Every row or column (whichever is fewer) gets exactly one partner."""
        n_rows = len(cost)
        n_cols = len(cost[0]) if n_rows else 0
        if not n_rows or not n_cols:
            return []
        n = max(n_rows, n_cols)
        big = max((c for row in cost for c in row if math.isfinite(c)), default=0.0) * 2 + 1
        a = [[(cost[i][j] if math.isfinite(cost[i][j]) else big) if i < n_rows and j < n_cols else 0.0
              for j in range(n)] for i in range(n)]
        # potentials u (rows), v (cols); p[j] = row matched to column j (1-based, 0 = free)
        u, v, p, way = [0.0] * (n + 1), [0.0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
        for i in range(1, n + 1):
            p[0], j0 = i, 0
            minv, used = [math.inf] * (n + 1), [False] * (n + 1)
            while True:
                used[j0] = True
                i0, delta, j1 = p[j0], math.inf, 0
                for j in range(1, n + 1):
                    if not used[j]:
                        cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                        if cur < minv[j]:
                            minv[j], way[j] = cur, j0
                        if minv[j] < delta:
                            delta, j1 = minv[j], j
                for j in range(n + 1):
                    if used[j]:
                        u[p[j]] += delta
                        v[j] -= delta
                    else:
                        minv[j] -= delta
                j0 = j1
                if p[j0] == 0:
                    break
            while j0:
                j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
        return sorted((p[j] - 1, j - 1) for j in range(1, n + 1) if p[j] and p[j] - 1 < n_rows and j - 1 < n_cols)

    @staticmethod
    def match(cost: Sequence[Sequence[float]], max_cost: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Hungarian assignment, then refuse pairs costing more than max_cost.
        Returns (pairs, unmatched rows, unmatched columns)."""
        pairs = [(i, j) for i, j in ObjectMatchingMixin.hungarian(cost) if cost[i][j] <= max_cost]
        rows, cols = {i for i, _ in pairs}, {j for _, j in pairs}
        n_cols = len(cost[0]) if cost else 0
        return pairs, [i for i in range(len(cost)) if i not in rows], [j for j in range(n_cols) if j not in cols]
