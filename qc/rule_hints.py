"""Plain-language title and fix hint of a rule, shown to annotators in Issues.

Both are written per rule in rules/rules.yaml (`title:`, `hint:`). Algorithms only measure, so
they carry no text for annotators; a rule without a title falls back to its description.
"""

from __future__ import annotations


def title_and_hint(title: str | None = None, hint: str | None = None,
                   description: str | None = None) -> tuple[str, str]:
    return title or description or "Lỗi", hint or ""
