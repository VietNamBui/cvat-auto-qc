"""Rule & algorithm library (page "Rule & thuật toán"): the 12 techniques, their groups and the rule <-> algorithm links."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from qc import library, rule_store
from qc.algorithms import ALGORITHMS

RULES = Path(__file__).parent.parent / "rules"


@pytest.fixture(scope="module")
def cat():
    return library.algorithm_catalog()


@pytest.fixture(scope="module")
def lib():
    return library.build(RULES)


def test_the_catalog_lists_the_12_techniques_in_4_groups(cat):
    algos, groups = cat["algorithms"], cat["groups"]
    assert set(groups) == {"A", "B", "C", "D"}
    assert sorted(a["number"] for a in algos.values()) == list(range(1, 13))
    by_group = {g: sorted(a["number"] for a in algos.values() if a["group"] == g) for g in groups}
    assert by_group == {"A": [1, 2, 3, 4, 5], "B": [6, 7, 8, 9], "C": [10], "D": [11, 12]}
    assert not any(a.get("planned") or a.get("needs_image") for a in algos.values())     # every technique has code


def test_every_algorithm_is_documented(cat):
    algos, applies = cat["algorithms"], cat["applies_to"]
    assert set(ALGORITHMS) <= set(algos), f"undocumented: {set(ALGORITHMS) - set(algos)}"
    for key, a in algos.items():
        assert a.get("planned", False) == (key not in ALGORITHMS), f"{key}: planned flag must match the code"
        for field in ("name", "nature", "summary", "how", "input", "output"):
            assert a.get(field), (key, field)
        assert a["methods"] and a["usage"] and a["limitations"], key
        assert a["applies"] and set(a["applies"]) <= set(applies), (key, a["applies"])


def test_documented_functions_match_the_code(cat):
    """Every public function of a mixin is described in algorithms.yaml, and nothing else is."""
    for key, cls in ALGORITHMS.items():
        assert set(cat["algorithms"][key].get("functions") or {}) == set(library.public_functions(cls)), key


def test_every_planned_rule_names_known_algorithms(cat):
    for p in rule_store.read_catalog(RULES):
        assert p.algorithms and set(p.algorithms) <= set(cat["algorithms"]), (p.id, p.algorithms)


def test_library_links_rules_and_algorithms(lib):
    rules = {r["id"]: r for r in lib["rules"]}
    algos = {a["id"]: a for a in lib["algorithms"]}
    assert len(rules) == 25 and len(algos) == 12
    assert [a["number"] for a in lib["algorithms"]] == list(range(1, 13))         # shown in the order 1 -> 12
    assert set(lib["taxonomy"]["algo_groups"]) == {"A", "B", "C", "D"}
    # one algorithm serves several rules
    assert set(algos["geometry_topology"]["rules"]) == {
        "DMS_013_LIP_CONTOUR", "DMS_001_EYEBROW_ORDER", "DMS_003_EYEBROW_SHAPE", "DMS_006_NOSE_ORDER",
        "DMS_008_EYE_CONTOUR"}
    assert "DMS_011_EYE_PLACEMENT" in algos["geometric_registration"]["rules"]          # median face, shared
    assert "DMS_003_EYEBROW_SHAPE" in algos["geometric_registration"]["rules"]          # reused, not rewritten
    assert "DMS_002_EYEBROW_SIDE_SWAP" in algos["point_line_distance"]["rules"]          # side of the face midline
    assert {"DUPLICATE_BOX", "MASK_BOX_MISMATCH"} == set(algos["iou_overlap"]["rules"])
    # a pure data check uses no algorithm
    assert rules["MISSING_REQUIRED_ATTR"]["algorithms"] == [] and rules["MISSING_REQUIRED_ATTR"]["algo_state"] == "ready"
    assert not [r for r in lib["rules"] if r["file"] == "catalog.yaml"]       # no planned rule left (15/11/2026)
    for r in lib["rules"]:
        for a in r["algorithms"]:
            assert r["id"] in algos[a]["rules"], (r["id"], a)
    assert all(a["ready"] and a["rules"] for a in algos.values())               # every technique is used
    stat = algos["statistical_outlier"]
    assert stat["ready"] and stat["code"] == "qc/algorithms/statistical_outlier.py · StatisticalOutlierMixin"
    fn = {f["name"]: f for f in stat["functions"]}
    assert fn["outlier_indices"]["signature"] == "outlier_indices(values, method='mad', threshold=3.5)"
    assert fn["outlier_indices"]["desc"]


def test_library_endpoint_and_embeddable_page():
    from service import app as svc

    c = TestClient(svc.app)
    r = c.get("/qc-api/library")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    assert {"rules", "algorithms", "taxonomy"} <= set(r.json())
    page = c.get("/qc-api/static/qc-auto.html")
    assert page.status_code == 200 and 'id="qc-app"' in page.text and "algo_groups" in page.text
    # shown in a frame inside CVAT (cross-origin isolated page): must declare COEP itself
    assert page.headers["cross-origin-embedder-policy"] == "credentialless"
    assert page.headers["cross-origin-resource-policy"] == "same-origin"
