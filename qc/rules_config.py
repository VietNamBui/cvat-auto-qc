"""Loading and validating the rule file (rules/rules.yaml).

Every rule is a class in qc/rules/ (see qc/rules/base.py). Its YAML entry carries what the
QC Auto page and the Issues show, and is linked to the class by `id`::

    rules:
      - id: DMS_007_EYE_CORNERS  # class qc/rules/dms_007_eye_corners.py
        domain: dms              # classification: domain, area, error_type (rules/taxonomy.yaml)
        area: eye
        error_type: order
        description: "..."       # + title, hint, tags, source, note
        severity: error
        skip_tainted: true       # skip objects that already have an error from an earlier rule

All rules are equal: there is one list, no base / project layers and no overrides. Which rules
run on which job is decided by the rule groups (rules/groups.yaml, qc/groups.py).
What a rule checks and its thresholds are in the class, never in the YAML.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ValidationError

from qc import taxonomy
from qc.algorithms import ALGORITHMS
from qc.rules import RULE_CLASSES

RULE_KEYS = {"id", "severity", "enabled", "source", "note", "skip_tainted", "title", "hint",
             "area", "tags", "domain", "error_type", "description"}
FILE_KEYS = {"rules"}
RULE_ID_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


class RuleConfigError(Exception):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("Rule config invalid:\n  - " + "\n  - ".join(errors))


class RuleParams(BaseModel):
    """What the engine needs to know before running a rule: the labels it is bound to."""

    labels: list[str] = []

    def labels_used(self) -> list[str]:
        return list(self.labels)


class Rule(BaseModel):
    id: str
    template: str  # first algorithm of the library the class uses ("" for a pure data check); stored with the run
    severity: Literal["error", "warning"] = "error"
    enabled: bool = True
    source: str | None = None
    note: str | None = None
    title: str | None = None  # plain-language name shown to annotators (default: the description)
    hint: str | None = None  # how to fix
    area: str | None = None  # part code from rules/taxonomy.yaml (eye, mouth, seat, box, ...)
    domain: str = "common"  # common | dms | oms (rules/taxonomy.yaml)
    error_type: str | None = None  # missing | geometry | order | ... (rules/taxonomy.yaml)
    description: str | None = None  # plain-language explanation shown in the rule table
    tags: list[str] = []  # free tags for filtering (normalized: lower-case, words joined by '-')
    # Skip objects that already got an *error* from a rule that ran earlier (rules run in file
    # order), so one root mistake is not reported several times.
    skip_tainted: bool = False
    params: RuleParams = RuleParams()
    origin: str = ""  # file the rule was defined in
    impl: str | None = None  # where the class is written (qc/rules/...)
    cls: Any = None  # the rule class (tests may pass a class that is not registered)

    model_config = {"arbitrary_types_allowed": True}


def _build_rule(raw: dict[str, Any], origin: str, errors: list[str]) -> Rule | None:
    rid = raw.get("id")
    where = f"{origin}: rule '{rid or '?'}'"
    if not rid or not isinstance(rid, str):
        errors.append(f"{where}: thiếu 'id'")
        return None
    if not RULE_ID_RE.match(rid):
        errors.append(f"{where}: tên luật phải VIẾT_HOA (chữ in hoa, số, gạch dưới), ví dụ EYE_LANDMARK_JUMP")
        return None
    if rid.lower() in ALGORITHMS:
        errors.append(f"{where}: tên luật trùng tên thuật toán '{rid.lower()}', hãy đặt tên theo đối tượng + vấn đề")
        return None
    for key, known in (("area", taxonomy.areas()), ("domain", taxonomy.domains()),
                       ("error_type", taxonomy.error_types())):
        value = raw.get(key)
        if value is not None and known and value not in known:
            errors.append(f"{where}: {key} '{value}' không có trong rules/taxonomy.yaml (có: {', '.join(known)})")
            return None
    if "template" in raw:
        errors.append(f"{where}: không dùng 'template' nữa: mỗi rule là một class trong qc/rules/ "
                      f"(xem qc/rules/base.py)")
        return None
    cls = RULE_CLASSES.get(rid)
    if cls is None:
        errors.append(f"{where}: không có class rule nào mang id này trong qc/rules/")
        return None
    extra = [k for k in raw if k not in RULE_KEYS]
    if extra:
        errors.append(f"{where}: '{', '.join(extra)}' không phải trường của YAML; tham số và ngưỡng "
                      f"đặt trong class ({cls.code_ref()})")
        return None
    fields = {k: raw[k] for k in RULE_KEYS if k in raw}
    fields.update(template=(cls.algorithms() or [""])[0], impl=cls.code_ref(), cls=cls,
                  params=RuleParams(labels=list(cls.labels)))
    if "tags" in fields:
        fields["tags"] = taxonomy.normalize_tags(fields["tags"])
    try:
        return Rule(**fields, origin=origin)
    except ValidationError as e:
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"])
            errors.append(f"{where}: '{loc}': {err['msg']}")
        return None


def load_rules(path: str | Path) -> list[Rule]:
    """Load the rule file, in file order. Raises RuleConfigError listing every problem found."""
    path = Path(path)
    origin = path.name
    if not path.exists():
        raise RuleConfigError([f"không tìm thấy file luật: {path}"])
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    errors: list[str] = []
    extra = [k for k in data if k not in FILE_KEYS]
    if extra:
        errors.append(f"{origin}: '{', '.join(extra)}' không còn dùng: file luật chỉ có danh sách 'rules' "
                      f"(không còn base / project, extends, overrides)")
    rules: list[Rule] = []
    seen: set[str] = set()
    for raw in data.get("rules") or []:
        if not isinstance(raw, dict):
            errors.append(f"{origin}: mỗi luật phải là một mapping, gặp: {raw!r}")
            continue
        rule = _build_rule(raw, origin, errors)
        if rule is None:
            continue
        if rule.id in seen:
            errors.append(f"{origin}: id '{rule.id}' bị trùng")
            continue
        seen.add(rule.id)
        rules.append(rule)
    if errors:
        raise RuleConfigError(errors)
    return rules
