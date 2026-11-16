"""The algorithm library: 12 QC techniques in 4 groups, one mixin (trait) per file, all in this folder.

    A  Basic Geometry        1 euclidean_distance · 2 iou_overlap · 3 point_in_polygon ·
                             4 point_line_distance · 5 angle_vector
    B  Shape & Topology      6 polygon_validity · 7 convex_hull_extremum · 8 geometry_topology · 9 shape_ratio
    C  Statistics            10 statistical_outlier
    D  Temporal & CV         11 object_matching · 12 geometric_registration

A new algorithm = a new file here (class `<Something>Mixin(AlgorithmMixin)` with a `name`), one
import line below and its description (group, number...) in algorithms.yaml.

Importing this package registers every algorithm in ALGORITHMS (by `name`). Base class and
conventions: base.py.
"""

from qc.algorithms.base import AlgorithmMixin
# A - Basic Geometry
from qc.algorithms.euclidean_distance import EuclideanDistanceMixin
from qc.algorithms.iou_overlap import IouOverlapMixin
from qc.algorithms.point_in_polygon import PointInPolygonMixin
from qc.algorithms.point_line_distance import PointLineDistanceMixin
from qc.algorithms.angle_vector import AngleVectorMixin
# B - Shape & Topology
from qc.algorithms.polygon_validity import PolygonValidityMixin
from qc.algorithms.convex_hull_extremum import ConvexHullExtremumMixin
from qc.algorithms.geometry_topology import GeometryTopologyMixin
from qc.algorithms.shape_ratio import ShapeRatioMixin
# C - Statistics
from qc.algorithms.statistical_outlier import StatisticalOutlierMixin
# D - Temporal & Computer Vision
from qc.algorithms.object_matching import ObjectMatchingMixin
from qc.algorithms.geometric_registration import GeometricRegistrationMixin

ALGORITHMS = AlgorithmMixin.registry

__all__ = [
    "ALGORITHMS", "AlgorithmMixin", "AngleVectorMixin", "ConvexHullExtremumMixin", "EuclideanDistanceMixin",
    "GeometricRegistrationMixin", "GeometryTopologyMixin", "IouOverlapMixin", "ObjectMatchingMixin",
    "PointInPolygonMixin", "PointLineDistanceMixin", "PolygonValidityMixin", "ShapeRatioMixin",
    "StatisticalOutlierMixin",
]
