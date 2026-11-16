"""What a rule sees of the job while it runs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator

from qc.model import JobData, Shape


class CheckContext:
    """Read-only view of the job for one rule run.

    When ``respect_taint`` is set (rule with ``skip_tainted: true``), ``shapes()`` hides objects
    that already got an error from an earlier rule on that frame, so errors do not cascade.
    """

    def __init__(self, job: JobData, tainted: set[tuple[int, str]], respect_taint: bool):
        self.job = job
        self._tainted = tainted
        self._respect_taint = respect_taint
        self.by_frame: dict[int, list[Shape]] = defaultdict(list)
        for s in job.shapes:
            self.by_frame[s.frame].append(s)
        self.skipped = 0

    def is_tainted(self, shape: Shape) -> bool:
        return (shape.frame, shape.uid) in self._tainted

    def hidden(self, shape: Shape) -> bool:
        """For rules that read shapes without shapes() (e.g. through a feature): True when this
        object must be skipped because it is tainted and the rule respects taint."""
        if self._respect_taint and self.is_tainted(shape):
            self.skipped += 1
            return True
        return False

    def shapes(
        self,
        label: str | None = None,
        types: Iterable[str] | None = None,
        frame: int | None = None,
        include_outside: bool = False,
    ) -> Iterator[Shape]:
        types = set(types) if types else None
        source = self.by_frame.get(frame, []) if frame is not None else self.job.shapes
        for s in source:
            if label is not None and s.label != label:
                continue
            if types is not None and s.type not in types:
                continue
            if s.outside and not include_outside:
                continue
            if self._respect_taint and self.is_tainted(s):
                self.skipped += 1
                continue
            yield s
