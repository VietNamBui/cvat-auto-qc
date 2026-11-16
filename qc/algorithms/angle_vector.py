"""5. Angle / Vector Analysis (group A, Basic Geometry): dot / cross products, angles, projections, orientation."""

from __future__ import annotations

import math
from collections.abc import Sequence

from qc.algorithms.base import AlgorithmMixin
from qc.geometry import XY, orient


class AngleVectorMixin(AlgorithmMixin):
    """A family of vector operations (a label of this library, not one named algorithm).

    Image coordinates have y pointing down: a turn that looks clockwise on screen has a positive
    cross product. Vectors of (almost) zero length have no direction: functions return None.
    """

    name = "angle_vector"

    @staticmethod
    def vector(a: XY, b: XY) -> XY:
        """Vector from a to b."""
        return (b[0] - a[0], b[1] - a[1])

    @staticmethod
    def dot(u: XY, v: XY) -> float:
        return u[0] * v[0] + u[1] * v[1]

    @staticmethod
    def cross(u: XY, v: XY) -> float:
        """z of the 3D cross product: > 0 when v is clockwise from u on screen (y down)."""
        return u[0] * v[1] - u[1] * v[0]

    @staticmethod
    def angle_between(u: XY, v: XY, eps: float = 1e-9) -> float | None:
        """Unsigned angle between two vectors, in degrees [0, 180]; None for a zero-length vector."""
        nu, nv = math.hypot(*u), math.hypot(*v)
        if nu <= eps or nv <= eps:
            return None
        c = (u[0] * v[0] + u[1] * v[1]) / (nu * nv)
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))

    @staticmethod
    def bend_angle(a: XY, b: XY, c: XY) -> float | None:
        """How much a polyline a -> b -> c turns at b, in degrees: 0 = straight, 180 = goes back."""
        return AngleVectorMixin.angle_between((b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1]))

    @staticmethod
    def turn_direction(a: XY, b: XY, c: XY, eps: float = 1e-9) -> int:
        """Orientation test of a -> b -> c on screen: +1 clockwise, -1 counter-clockwise, 0 straight."""
        o = orient(a, b, c)
        return 0 if abs(o) <= eps else (1 if o > 0 else -1)

    @staticmethod
    def project_on_axis(p: XY, a: XY, b: XY) -> float | None:
        """Scalar projection of p on the axis a -> b, as a fraction of |ab|: 0 at a, 1 at b
        (used to order points along a tilted face axis). None when a == b."""
        dx, dy = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dy * dy
        if length2 == 0:
            return None
        return ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2

    @staticmethod
    def principal_direction(points: Sequence[XY]) -> tuple[XY, float] | None:
        """Main direction of a point set (2D PCA, closed form): (unit vector, elongation in [0, 1]:
        1 = points on a line, 0 = no preferred direction). The sign of the vector is arbitrary:
        PCA never tells left from right. None below 2 distinct points."""
        n = len(points)
        if n < 2:
            return None
        mx, my = sum(p[0] for p in points) / n, sum(p[1] for p in points) / n
        sxx = sum((p[0] - mx) ** 2 for p in points) / n
        syy = sum((p[1] - my) ** 2 for p in points) / n
        sxy = sum((p[0] - mx) * (p[1] - my) for p in points) / n
        tr, det = sxx + syy, sxx * syy - sxy * sxy
        if tr == 0:
            return None
        disc = math.sqrt(max(tr * tr / 4 - det, 0.0))
        l1, l2 = tr / 2 + disc, tr / 2 - disc
        angle = 0.5 * math.atan2(2 * sxy, sxx - syy)
        return (math.cos(angle), math.sin(angle)), (1 - l2 / l1) if l1 > 0 else 0.0
