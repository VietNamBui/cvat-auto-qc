"""Planned-rule catalog and rule tags."""

import re
from pathlib import Path

from qc import rule_store, taxonomy
from qc.rules_config import RULE_ID_RE, load_rules

RULES = Path(__file__).parent.parent / "rules"


def test_catalog_entries_are_well_formed():
    """The catalog may be empty (15/11/2026: every planned rule was removed); its entries, when any,
    must be valid and must not duplicate a rule that has code."""
    catalog = rule_store.read_catalog(RULES)
    ids = [p.id for p in catalog]
    assert len(ids) == len(set(ids)), "duplicate ids in catalog.yaml"
    known_rules = {r.id for r in load_rules(RULES / "rules.yaml")}
    for p in catalog:
        assert RULE_ID_RE.match(p.id), p.id
        assert p.id not in known_rules, f"{p.id} is already a real rule: remove it from the catalog"
        assert p.area in taxonomy.areas(), (p.id, p.area)
        assert p.severity in ("error", "warning"), p.id
        assert p.description and p.check and p.needs, p.id


def test_planned_rule_entries_are_read(tmp_path):
    (tmp_path / "rules.yaml").write_text((RULES / "rules.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "catalog.yaml").write_text(
        "planned:\n  - id: LANDMARK_JUMP\n    domain: dms\n    area: face\n    error_type: temporal\n"
        "    algorithms: [geometric_registration]\n    description: Landmark nhảy\n    severity: warning\n"
        "    check: so với frame liền kề\n    needs: viết class rule\n", encoding="utf-8")
    [p] = rule_store.read_catalog(tmp_path)
    assert (p.id, p.algorithms, p.domain) == ("LANDMARK_JUMP", ["geometric_registration"], "dms")


def test_tags_are_normalized():
    assert taxonomy.normalize_tags(["Eye Closure", "eye_closure", " temporal "]) == ["eye-closure", "temporal"]
    rules = {r.id: r for r in load_rules(RULES / "rules.yaml")}
    assert rules["DMS_002_EYEBROW_SIDE_SWAP"].tags == ["dms-002", "dms-8-labels", "left-right"]
    for r in rules.values():
        assert all(re.fullmatch(r"[^\sA-Z_]+", t) for t in r.tags), (r.id, r.tags)
