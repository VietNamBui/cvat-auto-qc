"""Base class of every algorithm of the library (Python "mixin", the equivalent of a PHP trait).

    PHP                                         Python
    trait GeometryTopology { ... }              class GeometryTopologyMixin(AlgorithmMixin): ...
    class EyeCornerLROrder extends Rule {       class EyeCornerLROrder(Rule, GeometryTopologyMixin):
        use GeometryTopology;                       ...
    }

The library holds the 12 techniques of the QC design, in 4 groups (described in
qc/algorithms/algorithms.yaml):

    A  Basic Geometry          1 euclidean_distance  2 iou_overlap  3 point_in_polygon
                               4 point_line_distance  5 angle_vector
    B  Shape & Topology        6 polygon_validity  7 convex_hull_extremum  8 geometry_topology
                               9 shape_ratio
    C  Statistics              10 statistical_outlier
    D  Temporal & CV           11 object_matching  12 geometric_registration

An algorithm MEASURES (distance, overlap, order, ratio, outliers, residuals...) and returns numbers
or geometric results. It never decides: the rule compares with its thresholds, applies its schema,
its exceptions, and yields the Finding. One algorithm serves many rules; one rule may use several
algorithms, or none (pure data / schema checks such as "attribute not chosen").

Conventions (checked by tests/test_rule_classes.py):
- one algorithm per file, every file directly in qc/algorithms/, named `<Something>Mixin`, with a
  unique `name` (its key in algorithms.yaml);
- no state: no __init__ and no `self.x = ...`. Most methods are @staticmethod: pure functions on
  coordinates, usable without a rule (e.g. in tests);
- method names are unique across algorithms (Python silently keeps the first one otherwise).
"""

from __future__ import annotations

from typing import ClassVar


class AlgorithmMixin:
    name: ClassVar[str] = ""          # algorithm key, e.g. "geometry_topology" (constant)
    registry: ClassVar[dict[str, type["AlgorithmMixin"]]] = {}

    def __init_subclass__(cls, **kwargs):
        """Register every algorithm that declares its own `name` (rules inherit it, do not declare it)."""
        super().__init_subclass__(**kwargs)
        name = cls.__dict__.get("name")
        if name:
            other = AlgorithmMixin.registry.get(name)
            if other is not None and other.__qualname__ != cls.__qualname__:
                raise ValueError(f"Algorithm '{name}' declared twice: {other.__qualname__}, {cls.__qualname__}")
            AlgorithmMixin.registry[name] = cls
