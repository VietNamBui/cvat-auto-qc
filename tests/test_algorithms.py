"""The algorithm library (qc/algorithms/): 12 techniques, as pure functions on coordinates."""

import math

import pytest

from qc.algorithms import (
    ALGORITHMS,
    AngleVectorMixin as AV,
    ConvexHullExtremumMixin as CH,
    EuclideanDistanceMixin as ED,
    GeometricRegistrationMixin as GR,
    GeometryTopologyMixin as GT,
    IouOverlapMixin as IO,
    ObjectMatchingMixin as OM,
    PointInPolygonMixin as PP,
    PointLineDistanceMixin as PL,
    PolygonValidityMixin as PV,
    ShapeRatioMixin as SR,
    StatisticalOutlierMixin as SO,
)
from qc.model import Shape


def test_the_library_holds_the_12_techniques():
    assert set(ALGORITHMS) == {
        "euclidean_distance", "iou_overlap", "point_in_polygon", "point_line_distance", "angle_vector",
        "polygon_validity", "convex_hull_extremum", "geometry_topology", "shape_ratio",
        "statistical_outlier", "object_matching", "geometric_registration"}


# ---------------------------------------------------------------- A. Basic Geometry

def test_euclidean_distance():
    assert ED.euclidean((0, 0), (3, 4)) == 5
    assert ED.normalized_distance((0, 0), (3, 4), 10) == 0.5 and ED.normalized_distance((0, 0), (1, 1), 0) is None
    pts = {"a": (10, 10), "b": (10.5, 10), "c": (30, 10), "d": (0, 0.4)}
    assert ED.coincident_pairs(pts, eps=1) == [("a", "b")]
    assert ED.near_origin(pts) == ["d"]


def test_iou_and_overlap_ratio_are_different_measures():
    a, b = (0, 0, 10, 10), (5, 0, 15, 10)
    assert IO.iou(a, b) == pytest.approx(50 / 150)
    assert IO.overlap_ratio(a, b) == 0.5                     # denominator = area of a
    assert IO.overlap_ratio((2, 2, 4, 4), a) == 1.0           # small box fully inside: ratio 1, IoU small
    assert IO.iou((2, 2, 4, 4), a) == pytest.approx(0.04)
    assert IO.intersection_box(a, b) == (5, 0, 10, 10) and IO.intersection_box(a, (20, 20, 30, 30)) is None
    assert IO.spill((0, 0, 12, 10), a) == 2 and IO.spill((1, 1, 9, 9), a) == 0
    assert IO.iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_point_in_polygon_with_border_case():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert PP.locate_point((5, 5), square) == "inside"
    assert PP.locate_point((15, 5), square) == "outside"
    assert PP.locate_point((10, 5), square) == "boundary"
    concave = [(0, 0), (10, 0), (10, 10), (5, 4), (0, 10)]     # notch from the top
    assert PP.locate_point((5, 8), concave) == "outside" and PP.locate_point((5, 2), concave) == "inside"
    assert PP.inside_rect((100.5, 3), (0, 0, 100, 50), tolerance=1) and not PP.inside_rect((102, 3), (0, 0, 100, 50))
    assert PP.rect_overflow((-3, 0, 120, 50), (0, 0, 100, 50)) == {"left": 3, "right": 20}
    with pytest.raises(ValueError):
        PP.locate_point((0, 0), [(0, 0), (1, 1)])


def test_point_to_line_distance():
    assert PL.line_distance((5, 3), (0, 0), (10, 0)) == 3
    assert PL.line_distance((5, 3), (1, 1), (1, 1)) is None     # end points coincide: no line
    assert PL.segment_distance((13, 4), (0, 0), (10, 0)) == 5    # beyond the segment: to the end point
    assert PL.chain_deviation([(50, 34), (51, 41), (50, 48), (50, 55)]) == pytest.approx([1, 0])
    assert PL.chain_deviation([(1, 1), (2, 2), (1, 1)]) is None


def test_angle_and_vectors():
    assert AV.vector((1, 1), (4, 5)) == (3, 4) and AV.dot((1, 0), (0, 1)) == 0
    assert AV.angle_between((1, 0), (0, 1)) == pytest.approx(90)
    assert AV.angle_between((0, 0), (1, 0)) is None             # zero-length vector has no direction
    assert AV.bend_angle((0, 0), (10, 0), (20, 0)) == pytest.approx(0)
    assert AV.bend_angle((0, 0), (10, 0), (0, 0)) == pytest.approx(180)
    # screen coordinates (y down): right then down is a clockwise turn
    assert AV.turn_direction((0, 0), (10, 0), (10, 10)) == 1 and AV.turn_direction((0, 0), (10, 0), (10, -10)) == -1
    assert AV.cross((1, 0), (0, 1)) > 0
    assert AV.turn_direction((0, 0), (5, 0), (10, 0)) == 0
    assert AV.project_on_axis((5, 7), (0, 0), (10, 0)) == 0.5 and AV.project_on_axis((1, 1), (2, 2), (2, 2)) is None


# ---------------------------------------------------------------- B. Shape & Topology

def test_polygon_validity():
    square, bow = [(0, 0), (10, 0), (10, 10), (0, 10)], [(0, 0), (10, 10), (10, 0), (0, 10)]
    assert PV.shoelace_area(square) == 100 and PV.shoelace_area([(0, 0), (10, 0), (20, 0)]) == 0
    assert PV.self_intersections(square) == [] and PV.self_intersections(bow) == [(0, 2)]
    assert PV.self_intersections([(0, 0), (10, 10), (10, 0), (0, 10)], closed=False) == [(0, 2)]
    assert PV.distinct_vertices([(0, 0), (0, 0), (5, 5), (5, 5.0000001)]) == 2


def test_convex_hull_and_extremum():
    pts = [(0, 0), (10, 0), (10, 10), (0, 10), (5, 5), (5, 0)]
    assert CH.convex_hull(pts) == [(0, 0), (10, 0), (10, 10), (0, 10)]   # inner and collinear points dropped
    eye = {"14": (20, 41), "16": (30, 37), "18": (40, 41), "20": (30, 45)}
    assert CH.extreme_points(eye) == ("14", "18")
    assert CH.extreme_points(eye, direction=(0, 1)) == ("16", "20")       # top-most, bottom-most
    assert CH.extremum_gap(eye, "18", end="max") == 0
    assert CH.extremum_gap({**eye, "17": (45, 38)}, "18", end="max") == 5  # 17 goes further right than the corner


def test_geometry_topology_order_and_crossings():
    pts = {"0": (14, 25), "1": (24, 25), "2": (20, 25)}
    assert GT.axis_order_errors(pts, [(0, 1), (1, 2)]) == [("1", "2", 24, 20)]
    assert GT.axis_order_errors(pts, [(0, 9)]) == []                        # missing point: skipped
    assert GT.axis_order_errors({"a": (0, 5), "b": (0, 3)}, [("a", "b")], axis="y") == [("a", "b", 5, 3)]
    ring = {"a": (0, 0), "b": (10, 0), "c": (10, 10), "d": (0, 10)}
    assert GT.edge_crossings(ring, GT.ring_edges("abcd")) == []
    twisted = GT.ring_edges("acbd")                                         # a -> c -> b -> d: the contour crosses
    assert GT.edge_crossings(ring, twisted) == [(("a", "c"), ("b", "d"))]
    with pytest.raises(ValueError):
        GT.axis_order_errors(pts, [(0, 1)], axis="z")


def test_shape_ratio():
    assert SR.box_dimensions((10, 10, 13, 50)) == (3, 40) and SR.aspect_ratio((0, 0, 20, 10)) == 2
    assert SR.aspect_ratio((0, 0, 5, 0)) is None
    assert SR.distance_ratio(((0, 0), (10, 0)), ((0, 0), (5, 0))) == 2
    assert SR.distance_ratio(((0, 0), (10, 0)), ((1, 1), (1, 1))) is None
    ear = SR.opening_ratio(((0, 0), (30, 0)), [((10, -5), (10, 5)), ((20, -5), (20, 5))])
    assert math.isclose(ear, 1 / 3)


# ---------------------------------------------------------------- C. Statistics

def test_statistical_outliers():
    values = [10, 11, 9, 10, 12, 10, 11, 40]
    assert SO.outlier_indices(values, "mad") == [7]
    assert SO.outlier_indices(values, "iqr", 1.5) == [7]
    assert SO.outlier_indices(values, "zscore", 2.5) == [7]
    assert SO.robust_zscores([5, 5, 5, 5, 9]) == [None] * 5                # MAD = 0: no score, not infinity
    assert SO.zscores([3, 3]) == [None, None] and SO.iqr_bounds([1, 2, 3]) is None
    assert SO.rolling_median([1, 9, 1, 1, 1], 3) == [5, 1, 1, 1, 1]
    assert SO.percentile([0, 10, 20, 30, 40], 50) == 20 and SO.percentile(list(range(101)), 99) == 99
    with pytest.raises(ValueError):
        SO.outlier_indices(values, "magic")


# ---------------------------------------------------------------- D. Temporal & CV

def test_object_matching_hungarian():
    cost = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]
    pairs = OM.hungarian(cost)
    assert pairs == [(0, 1), (1, 0), (2, 2)] and sum(cost[i][j] for i, j in pairs) == 5   # the other 5 assignments cost 6-11
    assert OM.hungarian([[10, 1], [1, 10], [5, 5]]) == [(0, 1), (1, 0)]     # 3 objects, 2 slots
    boxes_t = [(0, 0, 10, 10), (50, 50, 60, 60)]
    boxes_t1 = [(51, 50, 61, 60), (1, 0, 11, 10), (200, 200, 210, 210)]
    cost = OM.cost_matrix(boxes_t, boxes_t1, lambda a, b: 1 - IO.iou(a, b))
    pairs, lost, new = OM.match(cost, max_cost=0.5)
    assert pairs == [(0, 1), (1, 0)] and lost == [] and new == [2]          # the far box is refused, not forced
    assert OM.hungarian([]) == [] and OM.match([[0.9]], max_cost=0.5) == ([], [0], [0])


def test_geometric_registration_separates_one_jump_from_the_face_motion():
    face = [(10, 10), (30, 10), (20, 20), (12, 30), (28, 30)]
    theta, scale, shift = math.radians(10), 1.1, (5, -3)

    def move(p):
        x, y = p
        return (scale * (x * math.cos(theta) - y * math.sin(theta)) + shift[0],
                scale * (x * math.sin(theta) + y * math.cos(theta)) + shift[1])

    moved = [move(p) for p in face]
    t = GR.fit_similarity(face, moved)
    params = GR.similarity_params(t)
    assert params["scale"] == pytest.approx(1.1) and params["rotation"] == pytest.approx(10)
    assert max(GR.residuals(GR.apply_similarity(t, face), moved)) < 1e-9
    jumped = moved[:]
    jumped[2] = (jumped[2][0] + 15, jumped[2][1])                          # one landmark jumps 15 px
    t, inliers = GR.ransac_similarity(face, jumped, threshold=1.0)
    res = GR.residuals(GR.apply_similarity(t, face), jumped)
    assert inliers == [0, 1, 3, 4] and res[2] == pytest.approx(15, abs=1e-6)
    assert GR.fit_translation([(0, 0), (2, 2)], [(1, 3), (3, 5)]) == (1, 3)
    (a, b, c), (d, e, f) = GR.fit_affine([(0, 0), (1, 0), (0, 1), (1, 1)], [(2, 3), (4, 3), (2, 6), (4, 6)])
    assert (a, b, c, d, e, f) == pytest.approx((2, 0, 2, 0, 3, 3))
    assert GR.fit_affine([(0, 0), (1, 1), (2, 2)], [(0, 0), (1, 1), (2, 2)]) is None   # collinear: degenerate
    assert GR.fit_similarity([(1, 1), (1, 1)], [(0, 0), (2, 2)]) is None


def test_functions_added_for_the_eyebrow_rules():
    (ux, uy), elong = AV.principal_direction([(0, 0), (10, 1), (20, 0), (30, 1)])
    assert abs(uy) < 0.1 and abs(ux) > 0.99 and elong > 0.99                 # sign is arbitrary: PCA has no left/right
    assert AV.principal_direction([(1, 1)]) is None and AV.principal_direction([(2, 2), (2, 2)]) is None
    assert GT.sequence_breaks([0, 10, 8, 20, 30]) == [1] and GT.sequence_breaks([0, 10, 9.9, 20], tolerance=0.5) == []
    assert GT.out_of_order([1, 2, 0, 3, 4]) == [2]                            # the point placed backwards
    assert GT.out_of_order([0, 1, 2, 3, 4]) == []
    assert PL.signed_line_offset((5, 3), (0, 0), (10, 0)) == 3 and PL.signed_line_offset((5, -3), (0, 0), (10, 0)) == -3
    assert PL.signed_line_offset((1, 1), (2, 2), (2, 2)) is None
    assert SO.robust_zscores([5, 5, 5, 5, 9], min_scale=2) == [0, 0, 0, 0, 2]   # precision floor: no blow-up


def test_similarity_with_one_opening_per_group_recovers_a_blink():
    # an eye in its own frame: corners on y = 0, upper lid y < 0, lower lid y > 0
    src = [(-30, 0), (30, 0), (-15, -8), (0, -12), (15, -8), (-15, 6), (0, 9), (15, 6)]
    groups = [None, None, "up", "up", "up", "lo", "lo", "lo"]
    k = {"up": 0.2, "lo": 0.5}                                    # half-closed eye
    a, b, tx, ty = 1.5 * math.cos(0.3), 1.5 * math.sin(0.3), 400.0, 300.0
    dst = [(a * x - b * y * (k[g] if g else 1) + tx, b * x + a * y * (k[g] if g else 1) + ty)
           for (x, y), g in zip(src, groups)]
    t, ks = GR.fit_similarity_group_scale(src, dst, groups)
    assert ks["up"] == pytest.approx(0.2, abs=1e-3) and ks["lo"] == pytest.approx(0.5, abs=1e-3)   # iterative: converged to 1e-4
    assert GR.similarity_params(t)["scale"] == pytest.approx(1.5, abs=1e-3)
