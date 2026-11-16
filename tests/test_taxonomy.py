"""Rule classification: areas, naming, on/off state."""

import textwrap

import pytest

from qc import engine, taxonomy
from qc.issue_writer import group_violations
from qc.rules_config import RuleConfigError, load_rules
from tests import sample_data


def write(tmp_path, text):
    p = tmp_path / "r.yaml"
    p.write_text(textwrap.dedent(text), encoding="utf-8")
    return p


def test_every_repo_rule_is_fully_classified():
    from pathlib import Path

    from qc import rule_store

    rules_dir = Path(__file__).parent.parent / "rules"
    rules = load_rules(rules_dir / "rules.yaml")
    catalog = rule_store.read_catalog(rules_dir)
    assert taxonomy.areas() and taxonomy.domains() and taxonomy.error_types()
    for r in [*rules, *catalog]:
        assert r.domain in taxonomy.domains(), (r.id, r.domain)
        assert r.area in taxonomy.areas(), (r.id, r.area)
        assert r.error_type in taxonomy.error_types(), (r.id, r.error_type)
        assert r.description and len(r.description) > 10, r.id


def test_taxonomy_two_levels_with_unique_parts():
    import yaml

    data = yaml.safe_load(taxonomy.TAXONOMY_FILE.read_text(encoding="utf-8"))
    parts = [p for o in data["objects"].values() for p in o["parts"]]
    assert len(parts) == len(set(parts)), "a part key must belong to one object only"
    assert taxonomy.object_of("eye") == "face" and taxonomy.object_of("seat") == "occupant"
    assert taxonomy.object_of("shoulder") == "body"  # body keypoints: shared by DMS and OMS
    assert taxonomy.area_name("eye") == "Mắt" and taxonomy.object_name("face") == "Khuôn mặt"


def test_state_is_on_off_or_planned():
    assert taxonomy.state_of(True) == "on"
    assert taxonomy.state_of(False) == "off"
    assert taxonomy.state_of(False, planned=True) == taxonomy.PLANNED
    assert set(taxonomy.STATES) == {"on", "off", taxonomy.PLANNED}


@pytest.mark.parametrize("body, expected", [
    ("- id: eye_jump\n", "VIẾT_HOA"),
    ("- id: SHAPE_RATIO\n", "trùng tên thuật toán"),
    ("- id: OUT_OF_IMAGE\n  area: eyes\n", "area 'eyes'"),
    ("- id: OUT_OF_IMAGE\n  domain: cabin\n", "domain 'cabin'"),
    ("- id: OUT_OF_IMAGE\n  error_type: wrong\n", "error_type 'wrong'"),
    ("- id: OUT_OF_IMAGE\n  status: shadow\n", "status"),           # lifecycle removed: unknown key
])
def test_naming_and_classification_are_validated(tmp_path, body, expected):
    p = write(tmp_path, "rules:\n" + textwrap.indent(body, "  "))
    with pytest.raises(RuleConfigError) as e:
        load_rules(p)
    assert expected in str(e.value)


def _job():
    from qc import adapter

    return adapter.from_raw(sample_data.build())  # frame 7 has a 0 px wide box


def test_disabled_rule_does_not_run(tmp_path):
    rules = load_rules(write(tmp_path, """
        rules:
          - id: BOX_TOO_SMALL
            area: box
            enabled: false
    """))
    res = engine.run(_job(), rules)
    assert res.violations == [] and res.rules_disabled == ["BOX_TOO_SMALL"]
    on = engine.run(_job(), [r.model_copy(update={"enabled": True}) for r in rules])
    assert len(on.errors) == 1 and on.has_errors and len(group_violations(on)) == 1


def test_storage_migrates_old_databases_and_hides_legacy_shadow_rows(tmp_path):
    import sqlite3

    from dashboard import queries as q
    from qc import storage

    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)  # a database created before the shadow column existed
    con.executescript(storage.SCHEMA.replace(",\n    shadow     INTEGER DEFAULT 0   -- legacy: 1 = from the removed \"shadow\" mode (never shown)", ""))
    con.close()
    storage.save_run({"time": "2026-11-09T10:00:00+07:00", "job_id": 1, "summary": {}, "write": None,
                      "violations": [
                          {"job_id": 1, "frame": 0, "rule_id": "A", "severity": "error", "shadow": False},
                          {"job_id": 1, "frame": 0, "rule_id": "B", "severity": "error", "shadow": True},
                      ]}, path=db)
    con = storage.connect(db)
    assert [r["rule_id"] for r in q.by_rule(con, q.Filters(latest_only=False))] == ["A"]
    assert [v["rule_id"] for v in q.violations(con, q.Filters(latest_only=False))] == ["A"]
