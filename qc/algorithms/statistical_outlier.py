"""10. Statistical Outlier Detection (group C, Statistics): unusual values in a set or a time series of measurements."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

from qc.algorithms.base import AlgorithmMixin

MAD_TO_SIGMA = 1.4826  # MAD x this = standard deviation for normally distributed data


class StatisticalOutlierMixin(AlgorithmMixin):
    """Z-score, IQR (Tukey fences), Median Absolute Deviation (robust z-score), rolling median.

    A rare value is not a wrong annotation: compare like with like (same camera, same person or
    track, same pose). When the spread is 0 (MAD = 0, all values equal) no score can be computed:
    the functions return None for that value instead of an infinite score.
    """

    name = "statistical_outlier"

    @staticmethod
    def zscores(values: Sequence[float]) -> list[float | None]:
        """(x - mean) / standard deviation; None everywhere when the deviation is 0 or < 2 values."""
        if len(values) < 2:
            return [None] * len(values)
        mean, sd = statistics.fmean(values), statistics.pstdev(values)
        return [(v - mean) / sd if sd > 0 else None for v in values]

    @staticmethod
    def iqr_bounds(values: Sequence[float], k: float = 1.5) -> tuple[float, float] | None:
        """Tukey fences (Q1 - k·IQR, Q3 + k·IQR); None with fewer than 4 values."""
        if len(values) < 4:
            return None
        q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
        iqr = q3 - q1
        return q1 - k * iqr, q3 + k * iqr

    @staticmethod
    def robust_zscores(values: Sequence[float], min_scale: float = 0.0) -> list[float | None]:
        """(x - median) / max(1.4826 · MAD, min_scale). Resists the outliers it is looking for, unlike
        the z-score. min_scale = the measurement precision: when the values are (almost) identical,
        e.g. copied annotations, a difference below the precision must not look extreme.
        None for every value when the scale is 0."""
        if not values:
            return []
        med = statistics.median(values)
        scale = max(MAD_TO_SIGMA * statistics.median([abs(v - med) for v in values]), min_scale)
        if scale == 0:
            return [None] * len(values)
        return [(v - med) / scale for v in values]

    @staticmethod
    def outlier_indices(values: Sequence[float], method: str = "mad", threshold: float = 3.5) -> list[int]:
        """Indices of outliers. method 'mad' (|robust z| > threshold, default 3.5), 'zscore'
        (|z| > threshold) or 'iqr' (outside the fences; threshold = k)."""
        if method == "iqr":
            b = StatisticalOutlierMixin.iqr_bounds(values, threshold)
            return [] if b is None else [i for i, v in enumerate(values) if v < b[0] or v > b[1]]
        if method not in ("mad", "zscore"):
            raise ValueError(f"method phải là mad / zscore / iqr, không phải {method!r}")
        scores = (StatisticalOutlierMixin.robust_zscores if method == "mad" else StatisticalOutlierMixin.zscores)(values)
        return [i for i, s in enumerate(scores) if s is not None and abs(s) > threshold]

    @staticmethod
    def rolling_median(values: Sequence[float], window: int = 5) -> list[float]:
        """Median of a centered window (shrinks at both ends); window must be odd and >= 1."""
        if window < 1 or window % 2 == 0:
            raise ValueError("window phải là số lẻ >= 1")
        half = window // 2
        return [statistics.median(values[max(0, i - half): i + half + 1]) for i in range(len(values))]

    @staticmethod
    def percentile(values: Sequence[float], q: float) -> float:
        """q-th percentile (0-100, linear interpolation): to set thresholds from labeled data (e.g. p1 / p99)."""
        if not values:
            raise ValueError("cần ít nhất một giá trị")
        if not 0 <= q <= 100:
            raise ValueError("q phải trong [0, 100]")
        s = sorted(values)
        pos = (len(s) - 1) * q / 100
        lo, hi = math.floor(pos), math.ceil(pos)
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)
