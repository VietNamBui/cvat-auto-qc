"""Sample job with planted errors -> exactly the expected violations."""

from collections import Counter
from pathlib import Path

import pytest

from qc import adapter, engine
from qc.rules_config import load_rules
from tests import sample_data

# Frozen rule set covering every algorithm trait (the live rules/ folder only holds the rules in
# scope); the rules no longer live are test classes in tests/demo_rules.py.
RULES = Path(__file__).parent / "fixtures" / "rules" / "rules.yaml"
OFF_BY_DESIGN = {"WRONG_SHAPE_TYPE"}  # disabled in the fixture rules.yaml on purpose


def repo_rules():
    """Repo rules with every rule switched on, except the ones off by design: admins toggle
    rules in the UI on the live files, which must not make these tests flaky."""
    return [r if r.id in OFF_BY_DESIGN else r.model_copy(update={"enabled": True})
            for r in load_rules(RULES)]


@pytest.fixture(scope="module")
def result():
    job = adapter.from_raw(sample_data.build())
    return engine.run(job, repo_rules())


def found(result):
    return Counter((v.frame, v.rule_id) for v in result.violations)


def test_no_rule_config_errors(result):
    assert result.rule_errors == []


EXPECTED = {
    (1, "EYE_STATE_EAR"), (2, "EYE_OCC"), (3, "PHONE_BOX"), (4, "PHONE_BOX_REV"),
    (6, "OUT_OF_IMAGE"), (7, "BOX_TOO_SMALL"), (7, "INVALID_POLYGON"), (7, "INVALID_ATTR"),
    (11, "LR_SWAP"), (12, "POINT_HIDDEN_NOT_FLAGGED"), (13, "FACE_REQUIRED_POINT_MISSING"), (14, "MASK_BOX_MISMATCH"),
    (15, "ABNORMAL_GEOMETRY"), (16, "MISSING_REQUIRED_ATTR"),
}


def test_each_planted_error_found_once(result):
    f = found(result)
    for key in EXPECTED:
        assert f[key] == 1, key


def test_no_false_positives(result):
    assert set(found(result)) == EXPECTED


def test_error_suppresses_dependent_rules(result):
    # frame 6: point 19 is out of the image -> mixed occlusion and the distance ratio
    # (both skip_tainted) must not be reported on top of it
    assert (6, "EYE_OCC") not in found(result)
    assert (6, "ABNORMAL_GEOMETRY") not in found(result)
    assert result.skipped_tainted > 0


def test_disabled_rule_not_run(result):
    assert "WRONG_SHAPE_TYPE" in result.rules_disabled
    assert all(rid != "WRONG_SHAPE_TYPE" for _, rid in found(result))


def test_not_applicable_when_label_missing():
    raw = sample_data.build()
    raw["labels"] = [lb for lb in raw["labels"] if lb["name"] != "face"]
    raw["annotations"]["shapes"] = [s for s in raw["annotations"]["shapes"] if s["label_id"] != sample_data.FACE]
    res = engine.run(adapter.from_raw(raw), repo_rules())
    assert {"FACE_REQUIRED_POINT_MISSING", "LR_SWAP", "ABNORMAL_GEOMETRY", "EYE_OCC"} <= set(res.rules_not_applicable)
    assert res.rule_errors == []


def test_violation_traceability(result):
    v = next(v for v in result.violations if v.rule_id == "EYE_OCC")
    assert v.severity == "error"
    assert v.source and "3.4" in v.source
    assert v.job_id == 999
    assert v.position is not None
    assert set(v.point_names) == set(sample_data.EYE_POINTS)


def test_cli_from_file(tmp_path, capsys):
    import json

    import cli

    raw_path = tmp_path / "job.json"
    raw_path.write_text(json.dumps(sample_data.build()), encoding="utf-8")
    out_json = tmp_path / "qc.json"
    code = cli.main(["--from-file", str(raw_path), "--rules", str(RULES), "--json", str(out_json)])
    assert code == 1  # has errors
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["summary"]["errors"] >= 6
    assert "EYE_OCC" in capsys.readouterr().out
