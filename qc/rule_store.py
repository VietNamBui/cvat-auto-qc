"""Read the rule files for display (QC Auto page, rule groups).

- rules/rules.yaml    every rule that has a class in qc/rules/ (read as written, never fails on
                      a wrong entry: the page must still show it; the strict loader that the QC
                      run uses is qc.rules_config.load_rules)
- rules/catalog.yaml  planned rules: listed on the page, never run

Nothing here writes: which rules run on which job is edited through the rule groups
(qc/groups.py -> rules/groups.yaml).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

RULES_DIR = Path(os.getenv("QC_RULES_DIR", "rules"))
RULES_FILE = "rules.yaml"
CATALOG_FILE = "catalog.yaml"


@dataclass
class FileRule:
    """A rule as written in rules/rules.yaml, plus what its class says."""

    id: str
    template: str  # first algorithm of the class ("?" when no class has this id)
    severity: str = "error"
    enabled: bool = True
    source: str | None = None
    note: str | None = None
    area: str | None = None
    tags: list[str] = field(default_factory=list)
    title: str | None = None
    hint: str | None = None  # "Cách sửa" shown to annotators in the Issue
    impl: str | None = None  # where the rule class is written (qc/rules/...)
    domain: str = "common"
    error_type: str | None = None
    description: str | None = None


@dataclass
class PlannedRule:
    """Entry of rules/catalog.yaml: a QC case that is listed but not run yet."""

    id: str
    area: str | None
    severity: str
    description: str  # the annotation mistake it catches
    check: str  # how it would be checked
    needs: str  # what is missing: new algorithm and/or schema change
    tags: list[str] = field(default_factory=list)
    source: str | None = None
    domain: str = "common"
    error_type: str | None = None
    algorithms: list[str] = field(default_factory=list)  # keys of qc/algorithms/algorithms.yaml it will use


def _tags(v: Any) -> list[str]:
    from qc import taxonomy

    return taxonomy.normalize_tags(v)


def _load(path: Path) -> dict:
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}


def read_rules(rules_dir: Path = RULES_DIR) -> list[FileRule]:
    from qc.rules import RULE_CLASSES

    rules = []
    for raw in _load(Path(rules_dir) / RULES_FILE).get("rules") or []:
        cls = RULE_CLASSES.get(str(raw.get("id")))  # what the rule checks lives in its class
        rules.append(FileRule(
            id=str(raw.get("id")),
            template=(cls.algorithms() or [""])[0] if cls is not None else "?",
            severity=str(raw.get("severity", "error")),
            enabled=bool(raw.get("enabled", True)),
            source=raw.get("source"),
            note=raw.get("note"),
            area=raw.get("area"),
            tags=_tags(raw.get("tags")),
            title=raw.get("title"),
            hint=raw.get("hint"),
            domain=str(raw.get("domain", "common")),
            error_type=raw.get("error_type"),
            description=raw.get("description"),
            impl=cls.code_ref() if cls is not None else None,
        ))
    return rules


def read_catalog(rules_dir: Path = RULES_DIR) -> list[PlannedRule]:
    return [
        PlannedRule(
            id=str(e.get("id")), area=e.get("area"), severity=str(e.get("severity", "warning")),
            description=str(e.get("description", "")), check=str(e.get("check", "")),
            needs=str(e.get("needs", "")), tags=_tags(e.get("tags")), source=e.get("source"),
            domain=str(e.get("domain", "common")), error_type=e.get("error_type"),
            algorithms=[str(a) for a in (e.get("algorithms") or [])],
        )
        for e in _load(Path(rules_dir) / CATALOG_FILE).get("planned") or []
    ]
