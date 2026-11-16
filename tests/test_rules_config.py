import textwrap
from pathlib import Path

import pytest

from qc.rules_config import RuleConfigError, load_rules


def write(tmp_path, text, name="rules.yaml"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(text), encoding="utf-8")
    return p


def test_rules_load_in_file_order_with_their_class(tmp_path):
    p = write(tmp_path, """
        rules:
          - id: MISSING_REQUIRED_ATTR
            severity: warning
          - id: EYE_OCC
            skip_tainted: true
          - id: BOX_TOO_SMALL
    """)
    rules = load_rules(p)
    assert [r.id for r in rules] == ["MISSING_REQUIRED_ATTR", "EYE_OCC", "BOX_TOO_SMALL"]     # file order
    by_id = {r.id: r for r in rules}
    assert by_id["MISSING_REQUIRED_ATTR"].severity == "warning" and by_id["BOX_TOO_SMALL"].severity == "error"
    assert by_id["EYE_OCC"].params.labels_used() == ["face"]       # from the class (labels)
    assert by_id["EYE_OCC"].template == "" and by_id["BOX_TOO_SMALL"].template == "shape_ratio"  # first algorithm used
    assert by_id["EYE_OCC"].skip_tainted is True and by_id["BOX_TOO_SMALL"].skip_tainted is False
    assert not hasattr(by_id["EYE_OCC"], "layer")                  # all rules are equal


@pytest.mark.parametrize("top, expected", [
    ("extends: defaults\n", "extends"),
    ("overrides:\n  BOX_TOO_SMALL: off\n", "overrides"),
    ("layer: base\n", "layer"),
])
def test_layers_are_gone(tmp_path, top, expected):
    p = write(tmp_path, top + "rules:\n  - id: BOX_TOO_SMALL\n")
    with pytest.raises(RuleConfigError) as e:
        load_rules(p)
    assert expected in str(e.value) and "không còn dùng" in str(e.value)


@pytest.mark.parametrize("body, expected", [
    ("- id: A_RULE_WITHOUT_CLASS\n", "không có class rule"),
    ("- id: BOX_TOO_SMALL\n  min_widht: 3\n", "min_widht"),
    ("- id: BOX_TOO_SMALL\n  severity: fatal\n", "severity"),
    ("- id: BOX_TOO_SMALL\n- id: BOX_TOO_SMALL\n", "bị trùng"),
])
def test_invalid_configs(tmp_path, body, expected):
    p = write(tmp_path, "rules:\n" + textwrap.indent(body, "  "))
    with pytest.raises(RuleConfigError) as e:
        load_rules(p)
    assert expected in str(e.value)


def test_every_problem_is_reported_at_once(tmp_path):
    p = write(tmp_path, "rules:\n  - id: NOPE_ONE\n  - id: BOX_TOO_SMALL\n    severity: fatal\n")
    with pytest.raises(RuleConfigError) as e:
        load_rules(p)
    assert len(e.value.errors) == 2


def test_missing_file(tmp_path):
    with pytest.raises(RuleConfigError, match="không tìm thấy"):
        load_rules(tmp_path / "nope.yaml")


def test_repo_rule_file_is_valid():
    rules = load_rules(Path(__file__).parent.parent / "rules" / "rules.yaml")
    assert len({r.id for r in rules}) == len(rules) == 25
