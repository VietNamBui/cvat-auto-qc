"""The "Cách kiểm" text of a rule: the docstring of its class (qc/rules/), with the
{CONSTANT} placeholders replaced by the real thresholds (Rule.describe)."""

from __future__ import annotations


def check_text(rule_id: str, *_ignored) -> str:
    from qc.rules import RULE_CLASSES

    cls = RULE_CLASSES.get(rule_id)
    return cls.describe() if cls is not None else ""
