"""14. Geometric Registration (group D, Temporal & CV): align two sets of corresponding points and measure what is left."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence

from qc.algorithms.base import AlgorithmMixin
from qc.geometry import XY, distance

# A similarity transform: p' = s·R(θ)·p + t, stored as (a, b, tx, ty) with a = s·cosθ, b = s·sinθ
Similarity = tuple[float, float, float, float]


class GeometricRegistrationMixin(AlgorithmMixin):
    """Translation, similarity (Procrustes / Umeyama closed form: scale + rotation + translation),
    affine (least squares) and RANSAC for a fit that ignores a few wrong points.

    Used to separate one landmark jumping from the motion of the whole face: align frame t on
    frame t+1, then the residual of each point is its own movement. Needs corresponding points,
    not pixels. A 2D transform cannot model a 3D head turn, occlusion or strong expressions.
    """

    name = "geometric_registration"

    @staticmethod
    def fit_translation(src: Sequence[XY], dst: Sequence[XY]) -> XY:
        """Mean shift (tx, ty) from src to dst."""
        if not src or len(src) != len(dst):
            raise ValueError("cần hai danh sách điểm tương ứng, cùng độ dài, không rỗng")
        n = len(src)
        return (sum(d[0] - s[0] for s, d in zip(src, dst)) / n, sum(d[1] - s[1] for s, d in zip(src, dst)) / n)

    @staticmethod
    def fit_similarity(src: Sequence[XY], dst: Sequence[XY]) -> Similarity | None:
        """Least-squares similarity src -> dst (2D Umeyama / Procrustes, closed form);
        None when src has no spread (all points identical)."""
        if len(src) < 2 or len(src) != len(dst):
            raise ValueError("cần ít nhất 2 cặp điểm tương ứng")
        n = len(src)
        sx, sy = sum(p[0] for p in src) / n, sum(p[1] for p in src) / n
        dx, dy = sum(p[0] for p in dst) / n, sum(p[1] for p in dst) / n
        num_a = num_b = den = 0.0
        for (x, y), (u, v) in zip(src, dst):
            x, y, u, v = x - sx, y - sy, u - dx, v - dy
            num_a += x * u + y * v
            num_b += x * v - y * u
            den += x * x + y * y
        if den == 0:
            return None
        a, b = num_a / den, num_b / den
        return a, b, dx - (a * sx - b * sy), dy - (b * sx + a * sy)

    @staticmethod
    def apply_similarity(t: Similarity, points: Sequence[XY]) -> list[XY]:
        a, b, tx, ty = t
        return [(a * x - b * y + tx, b * x + a * y + ty) for x, y in points]

    @staticmethod
    def similarity_params(t: Similarity) -> dict[str, float]:
        """Readable form of a similarity: scale, rotation (degrees), tx, ty."""
        a, b, tx, ty = t
        return {"scale": math.hypot(a, b), "rotation": math.degrees(math.atan2(b, a)), "tx": tx, "ty": ty}

    @staticmethod
    def fit_affine(src: Sequence[XY], dst: Sequence[XY]) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        """Least-squares affine map ((a, b, c), (d, e, f)): x' = a·x + b·y + c, y' = d·x + e·y + f.
        Needs 3 non-collinear points; None when the points are degenerate."""
        if len(src) < 3 or len(src) != len(dst):
            raise ValueError("cần ít nhất 3 cặp điểm tương ứng")
        # normal equations M·w = r with M = Σ [x y 1]ᵀ[x y 1]
        m = [[0.0] * 3 for _ in range(3)]
        rx, ry = [0.0] * 3, [0.0] * 3
        for (x, y), (u, v) in zip(src, dst):
            row = (x, y, 1.0)
            for i in range(3):
                rx[i] += row[i] * u
                ry[i] += row[i] * v
                for j in range(3):
                    m[i][j] += row[i] * row[j]
        wx, wy = _solve3(m, rx), _solve3(m, ry)
        return None if wx is None or wy is None else (tuple(wx), tuple(wy))

    @staticmethod
    def residuals(mapped: Sequence[XY], dst: Sequence[XY]) -> list[float]:
        """Distance between each aligned point and its target (px): what the transform cannot explain."""
        return [distance(p, q) for p, q in zip(mapped, dst)]

    @staticmethod
    def ransac_similarity(src: Sequence[XY], dst: Sequence[XY], threshold: float, iterations: int = 100,
                          seed: int = 0) -> tuple[Similarity | None, list[int]]:
        """Robust similarity (RANSAC): fit on random pairs of points, keep the model with the most
        inliers (residual <= threshold px), refit on them. Returns (transform, inlier indices).
        Fixed seed: the same job always gives the same result."""
        n = len(src)
        if n < 2 or n != len(dst):
            raise ValueError("cần ít nhất 2 cặp điểm tương ứng")
        rng = random.Random(seed)
        best: list[int] = []
        for _ in range(iterations):
            i, j = rng.sample(range(n), 2)
            t = GeometricRegistrationMixin.fit_similarity([src[i], src[j]], [dst[i], dst[j]])
            if t is None:
                continue
            res = GeometricRegistrationMixin.residuals(GeometricRegistrationMixin.apply_similarity(t, src), dst)
            inliers = [k for k, r in enumerate(res) if r <= threshold]
            if len(inliers) > len(best):
                best = inliers
        if len(best) < 2:
            return None, best
        t = GeometricRegistrationMixin.fit_similarity([src[k] for k in best], [dst[k] for k in best])
        return t, best

    @staticmethod
    def fit_similarity_group_scale(src: Sequence[XY], dst: Sequence[XY], groups: Sequence,
                                   iterations: int = 30) -> tuple[Similarity, dict] | None:
        """Similarity src -> dst where, before it, the y coordinate of the points of each group g is
        scaled by its own factor k_g (points of group None keep y). src is expressed in a frame whose y
        axis is the direction that may open / close per group (e.g. an eye: x along the eye, y across
        it, groups = upper / lower lid). Alternating least squares (similarity, then each k_g in closed
        form). Returns (similarity, {g: k_g}); None when the points have no spread."""
        if len(src) < 2 or len(src) != len(dst) or len(groups) != len(src):
            raise ValueError("cần ít nhất 2 cặp điểm tương ứng và một nhóm cho mỗi điểm")
        ks = {g: 1.0 for g in groups if g is not None}
        t = None
        for _ in range(iterations):
            scaled = [(x, y * ks[g]) if g is not None else (x, y) for (x, y), g in zip(src, groups)]
            t = GeometricRegistrationMixin.fit_similarity(scaled, dst)
            if t is None:
                return None
            a, b, tx, ty = t
            for g in ks:
                num = den = 0.0
                for (x, y), gg, (u, v) in zip(src, groups, dst):
                    if gg != g:
                        continue
                    wx, wy = -b * y, a * y               # d/dk of the mapped point
                    num += (u - (a * x + tx)) * wx + (v - (b * x + ty)) * wy
                    den += wx * wx + wy * wy
                if den > 1e-12:
                    ks[g] = num / den
        return t, ks

    @staticmethod
    def leave_one_out_residuals(src: Sequence[XY], dst: Sequence[XY], groups: Sequence) -> list[XY] | None:
        """For each point: fit fit_similarity_group_scale on all the OTHER points, map the point with it
        and return its residual vector dst - mapped (px). A wrong point cannot bend the fit used to judge
        it, so it stands out wherever it is (an end point too). None when a fit has no spread."""
        out = []
        for k in range(len(src)):
            rest = [i for i in range(len(src)) if i != k]
            fit = GeometricRegistrationMixin.fit_similarity_group_scale(
                [src[i] for i in rest], [dst[i] for i in rest], [groups[i] for i in rest])
            if fit is None:
                return None
            t, ks = fit
            x, y = src[k]
            g = groups[k]
            mx, my = GeometricRegistrationMixin.apply_similarity(t, [(x, y * ks.get(g, 1.0) if g is not None else y)])[0]
            out.append((dst[k][0] - mx, dst[k][1] - my))
        return out

    @staticmethod
    def median_shape(shapes: Sequence[Mapping[str, XY]], inlier: float, min_points: int = 2,
                     rounds: int = 2) -> dict[str, XY] | None:
        """Typical shape of several point sets with named points (generalized Procrustes, median
        instead of mean): start from the first set holding the most points, align every set on it
        (RANSAC similarity on the common points, inlier threshold = `inlier` x the size of the
        reference), take the per-point median, repeat `rounds` times. Sets with fewer than
        `min_points` common points are left out. None when nothing could be aligned."""
        if not shapes:
            return None
        most = max(len(s) for s in shapes)
        ref = dict(next(s for s in shapes if len(s) == most))
        for _ in range(rounds):
            aligned: dict[str, list[XY]] = defaultdict(list)
            for s in shapes:
                common = [n for n in s if n in ref]
                if len(common) < max(2, min_points):
                    continue
                pts = [ref[n] for n in common]
                size = max(distance(p, q) for p in pts for q in pts)
                t, _ = GeometricRegistrationMixin.ransac_similarity([s[n] for n in common], pts, threshold=inlier * size)
                if t is None:
                    continue
                for n, p in zip(common, GeometricRegistrationMixin.apply_similarity(t, [s[n] for n in common])):
                    aligned[n].append(p)
            ref = {n: (statistics.median(p[0] for p in ps), statistics.median(p[1] for p in ps))
                   for n, ps in aligned.items()}
        return ref or None


def _solve3(m: list[list[float]], r: list[float]) -> list[float] | None:
    """Solve a 3x3 linear system by Gaussian elimination with partial pivoting; None if singular."""
    a = [row[:] + [r[i]] for i, row in enumerate(m)]
    scale = max(abs(x) for row in m for x in row) or 1.0
    for c in range(3):
        piv = max(range(c, 3), key=lambda k: abs(a[k][c]))
        if abs(a[piv][c]) <= 1e-12 * scale:
            return None
        a[c], a[piv] = a[piv], a[c]
        for k in range(3):
            if k != c:
                f = a[k][c] / a[c][c]
                a[k] = [x - f * y for x, y in zip(a[k], a[c])]
    return [a[i][3] / a[i][i] for i in range(3)]
