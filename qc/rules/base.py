"""Base class of every QC rule. One rule = one class = one file in qc/rules/.

    class BoxTooSmall(Rule, ShapeRatioMixin):                  # Rule + the algorithm(s) it uses
        \"\"\"Box nhỏ hơn {MIN_WIDTH} × {MIN_HEIGHT} px (thường do click nhầm).\"\"\"
        id = "BOX_TOO_SMALL"                                    # links the class to rules/rules.yaml
        MIN_WIDTH = 2                                           # thresholds: constants of the class
        MIN_HEIGHT = 2

        def check(self, job, ctx):
            for s in ctx.shapes(types=("rectangle", "ellipse")):
                w, h = self.box_dimensions(s.bbox())            # the algorithm measures
                if w < self.MIN_WIDTH or h < self.MIN_HEIGHT:   # the rule decides
                    yield Finding(f"{w:.1f} × {h:.1f} px", s.frame, s)

- The algorithms (qc/algorithms/) measure; the rule applies its schema, exceptions and thresholds
  and yields the Findings. A rule that only reads data (attribute not chosen, frame without
  annotation...) uses no algorithm: it is a plain `class X(Rule)`.
- Declaring `id` registers the class (Rule.registry); no decorator needed.
- `labels`: labels the rule needs; a job without them reports the rule as "not applicable".
- The docstring is the "Cách kiểm" shown on the QC Auto page. `{CONSTANT}` placeholders are
  replaced by the class constants, so the text always shows the real thresholds.
- rules/rules.yaml keeps what the QC Auto page and the Issues show: description,
  classification, severity, title / hint. Every YAML rule must have a class with the same id.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Iterable, Iterator
from typing import ClassVar

from qc.algorithms.base import AlgorithmMixin
from qc.context import CheckContext
from qc.geometry import XY
from qc.model import Finding, JobData, Point, Shape

_ID_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_PLACEHOLDER = re.compile(r"\{([A-Z][A-Z0-9_]*)\}")


class Rule:
    id: ClassVar[str] = ""
    labels: ClassVar[tuple[str, ...]] = ()
    registry: ClassVar[dict[str, type["Rule"]]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        rid = cls.__dict__.get("id")
        if not rid:
            return
        if not _ID_RE.match(rid):
            raise ValueError(f"{cls.__name__}: id '{rid}' phải VIẾT_HOA (chữ in hoa, số, gạch dưới)")
        other = Rule.registry.get(rid)
        if other is not None and other.__qualname__ != cls.__qualname__:
            raise ValueError(f"Rule id '{rid}' khai báo 2 lần: {other.__qualname__}, {cls.__qualname__}")
        if cls.check is Rule.check:
            raise TypeError(f"{cls.__name__}: rule phải viết hàm check(self, job, ctx)")
        if not cls.__doc__:
            raise TypeError(f"{cls.__name__}: rule cần docstring mô tả cách kiểm (hiện trên trang QC Auto)")
        unknown = [n for n in _PLACEHOLDER.findall(cls.__doc__) if not hasattr(cls, n)]
        if unknown:
            raise TypeError(f"{cls.__name__}: docstring dùng hằng số không có trong class: {', '.join(unknown)}")
        Rule.registry[rid] = cls

    # ------------------------------------------------------------------ what a rule implements
    def check(self, job: JobData, ctx: CheckContext) -> Iterator[Finding]:
        raise NotImplementedError

    def run(self, job: JobData, ctx: CheckContext) -> Iterator[Finding]:
        return iter(self.check(job, ctx))

    # ------------------------------------------------------------------ reading shapes and points
    def skeletons(self, ctx: CheckContext, label: str | None) -> Iterator[Shape]:
        """Skeletons of this label (all skeletons when label is None), outside ones excluded."""
        return ctx.shapes(label=label, types=["skeleton"])

    def visible_point(self, shape: Shape, name) -> Point | None:
        """Point of a skeleton, or None when it does not exist or is marked outside."""
        p = shape.point(str(name))
        return p if p is not None and not p.outside else None

    def points_xy(self, shape: Shape, names: Iterable | None = None, skip_occluded: bool = False) -> dict[str, XY]:
        """{name: (x, y)} of the visible points (all points when names is None). Points that are
        missing or outside are left out (also occluded ones when skip_occluded)."""
        wanted = None if names is None else {str(n) for n in names}
        return {p.name: (p.x, p.y) for p in shape.points
                if not p.outside and (wanted is None or p.name in wanted) and not (skip_occluded and p.occluded)}

    # ------------------------------------------------------------------ references in the job schema
    # A rule naming a point or attribute that the schema does not have raises ValueError: the
    # engine reports it as an error of the rule instead of silently finding nothing.
    # (A label missing from the job makes the rule "not applicable": checked by the engine.)

    def require_label_kind(self, ctx: CheckContext, label: str | None, kind: str) -> None:
        spec = ctx.job.labels.get(label) if label else None
        if spec is not None and spec.type not in (kind, "any"):
            raise ValueError(f"label '{label}' có kiểu '{spec.type}', cần '{kind}'")

    def require_points(self, ctx: CheckContext, label: str | None, names: Iterable) -> None:
        names = [str(n) for n in names]
        if label is not None:
            spec = ctx.job.labels.get(label)
            if spec is None:
                return
            missing = [n for n in names if n not in spec.sublabels]
            if missing:
                raise ValueError(f"label '{label}' không có điểm: {', '.join(missing)}")
        elif not any(set(names) <= set(s.sublabels) for s in ctx.job.labels.values()):
            raise ValueError(f"không skeleton nào có đủ các điểm: {', '.join(names)}")

    def require_attribute(self, ctx: CheckContext, label: str | None, attribute: str) -> None:
        labels = ctx.job.labels
        specs = [labels[label]] if label in labels else list(labels.values())
        if not any(attribute in s.attributes for s in specs):
            where = f"label '{label}'" if label else "mọi label"
            raise ValueError(f"attribute '{attribute}' không có trong {where}")

    # ------------------------------------------------------------------ read by the QC Auto page
    @classmethod
    def algorithms(cls) -> list[str]:
        """Algorithms of the library this rule uses (from its parents), e.g. ['geometry_topology'];
        [] for a rule that only reads data."""
        return [k.__dict__["name"] for k in cls.__mro__
                if issubclass(k, AlgorithmMixin) and k.__dict__.get("name")]

    @classmethod
    def describe(cls) -> str:
        """The docstring with {CONSTANT} placeholders replaced by their values."""
        def value(m):
            v = getattr(cls, m.group(1))
            return f"{v:g}" if isinstance(v, float) else str(v)
        return _PLACEHOLDER.sub(value, inspect.getdoc(cls) or "")

    @classmethod
    def code_ref(cls) -> str:
        """Where the rule is written, e.g. 'qc/rules/eye_corner_lr_order.py · EyeCornerLROrder'."""
        return f"{cls.__module__.replace('.', '/')}.py · {cls.__name__}"
