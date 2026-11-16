from collections import Counter

from qc.model import Finding
from qc.rules.base import Rule


class SkeletonPointMismatch(Rule):
    """So danh sách điểm của từng skeleton với schema của label: báo điểm thiếu, thừa hoặc bị lặp."""

    id = "SKELETON_POINT_MISMATCH"

    def check(self, job, ctx):
        # Data check, no algorithm. CVAT always stores every point of a skeleton (an invisible
        # point has outside = true), so this mostly catches broken imports or API writes.
        for s in ctx.shapes(types=["skeleton"], include_outside=True):
            spec = job.labels.get(s.label)
            if spec is None:
                continue
            expected = list(spec.sublabels)
            counts = Counter(p.name for p in s.points)
            missing = [n for n in expected if n not in counts]
            extra = [n for n in counts if n not in expected]
            dup = [n for n, c in counts.items() if c > 1]
            parts = []
            if missing:
                parts.append(f"thiếu điểm {', '.join(missing)}")
            if extra:
                parts.append(f"thừa điểm {', '.join(extra)}")
            if dup:
                parts.append(f"điểm bị lặp {', '.join(dup)}")
            if parts:
                yield Finding(f"Skeleton '{s.label}': " + "; ".join(parts), s.frame, s, missing + extra + dup)
