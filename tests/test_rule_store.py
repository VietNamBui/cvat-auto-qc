"""Reading the rule files for display (qc/rule_store.py): tolerant, never writes."""

from pathlib import Path

from qc import rule_store

FIXTURES = Path(__file__).parent / "fixtures" / "rules"   # frozen copy (live rules + demo rules)
REPO_RULES = Path(__file__).parent.parent / "rules"


def test_read_rules_returns_every_entry_in_file_order():
    rules = rule_store.read_rules(FIXTURES)
    ids = [r.id for r in rules]
    assert ids[0] == "OUT_OF_IMAGE" and ids[-1] == "PHONE_BOX_REV" and len(ids) == len(set(ids))
    box = next(r for r in rules if r.id == "BOX_TOO_SMALL")
    assert box.template == "shape_ratio" and box.impl == "qc/rules/box_too_small.py · BoxTooSmall"
    assert (box.domain, box.area, box.error_type, box.severity) == ("common", "box", "geometry", "error")


def test_read_rules_does_not_fail_on_a_wrong_entry(tmp_path):
    """The page must still list an entry the strict loader (rules_config.load_rules) refuses."""
    (tmp_path / rule_store.RULES_FILE).write_text(
        "rules:\n  - id: NO_SUCH_RULE\n    area: nowhere\n  - id: OUT_OF_IMAGE\n", encoding="utf-8")
    rules = {r.id: r for r in rule_store.read_rules(tmp_path)}
    assert rules["NO_SUCH_RULE"].template == "?" and rules["NO_SUCH_RULE"].impl is None
    assert rules["OUT_OF_IMAGE"].template == "point_in_polygon"


def test_missing_files_read_as_empty(tmp_path):
    assert rule_store.read_rules(tmp_path) == [] and rule_store.read_catalog(tmp_path) == []


def test_catalog_is_separate_from_the_rules():
    live = {r.id for r in rule_store.read_rules(REPO_RULES)}
    planned = rule_store.read_catalog(REPO_RULES)
    assert not live & {p.id for p in planned}            # may be empty: planned rules were removed
    assert all(p.description and p.check and p.needs for p in planned)


def test_every_rule_has_a_description():
    from qc.rule_text import check_text

    for r in rule_store.read_rules(FIXTURES):
        d = check_text(r.id)
        assert d and "{" not in d, r.id                    # docstring with real thresholds
