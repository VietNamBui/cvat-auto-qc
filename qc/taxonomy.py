"""Rule classification (filters of the Rule QC table), read from rules/taxonomy.yaml.

Each rule declares:
  domain      common | dms | oms
  area        a part (eye, mouth, seat, box, ...); its object (face, occupant, ...) is derived
  error_type  missing | geometry | order | occlusion | attribute | relation | temporal
  description plain-language explanation

A rule is either on or off (``enabled``). Entries of rules/catalog.yaml have no rule class yet:
they are listed (planned) but never run.
"""

from __future__ import annotations

import functools
import os
import re
from pathlib import Path

import yaml

TAXONOMY_FILE = Path(os.getenv("QC_TAXONOMY", "rules/taxonomy.yaml"))

# Entries of rules/catalog.yaml (listed, never run): no rule class yet, or an algorithm / schema missing.
PLANNED = "planned"

# "Trạng thái" column / filter of the rule table.
STATES = {"on": "Bật", "off": "Tắt", PLANNED: "Dự kiến"}


def state_of(enabled: bool, planned: bool = False) -> str:
    if planned:
        return PLANNED
    return "on" if enabled else "off"


@functools.lru_cache(maxsize=4)
def _load(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def _data(path: Path | str = TAXONOMY_FILE) -> dict:
    return _load(str(path))


def domains(path: Path | str = TAXONOMY_FILE) -> dict[str, str]:
    return dict(_data(path).get("domains") or {"common": "Chung", "dms": "DMS", "oms": "OMS"})


def error_types(path: Path | str = TAXONOMY_FILE) -> dict[str, str]:
    return dict(_data(path).get("error_types") or {})


def objects(path: Path | str = TAXONOMY_FILE) -> dict[str, str]:
    """object code -> display name, in file order."""
    return {k: v.get("name", k) for k, v in (_data(path).get("objects") or {}).items()}


def parts_of(obj: str, path: Path | str = TAXONOMY_FILE) -> dict[str, str]:
    return dict(((_data(path).get("objects") or {}).get(obj) or {}).get("parts") or {})


def areas(path: Path | str = TAXONOMY_FILE) -> dict[str, dict]:
    """part code -> {name, object}, in file order (all objects flattened)."""
    out = {}
    for obj in objects(path):
        for code, name in parts_of(obj, path).items():
            out[code] = {"name": name, "object": obj}
    return out


def area_name(code: str | None, path: Path | str = TAXONOMY_FILE) -> str:
    if not code:
        return "(chưa phân loại)"
    return areas(path).get(code, {}).get("name", code)


def object_of(code: str | None, path: Path | str = TAXONOMY_FILE) -> str | None:
    return areas(path).get(code or "", {}).get("object")


def object_name(obj: str | None, path: Path | str = TAXONOMY_FILE) -> str:
    return objects(path).get(obj or "", obj or "(chưa phân loại)")


def domain_name(code: str | None, path: Path | str = TAXONOMY_FILE) -> str:
    return domains(path).get(code or "common", code or "")


def error_type_name(code: str | None, path: Path | str = TAXONOMY_FILE) -> str:
    return error_types(path).get(code or "", code or "(chưa phân loại)")


def order_key(values: dict, code) -> int:
    """Position of ``code`` in a taxonomy list (for sorting); unknown values last."""
    keys = list(values)
    return keys.index(code) if code in keys else len(keys)


def normalize_tag(tag) -> str:
    """Free tags are compared case-insensitively, words joined by '-': 'Eye Closure' -> 'eye-closure'."""
    return re.sub(r"[\s_]+", "-", str(tag).strip().lower()).strip("-")


def normalize_tags(tags) -> list[str]:
    if not tags:
        return []
    if isinstance(tags, str):
        tags = [tags]
    return sorted({normalize_tag(t) for t in tags if str(t).strip()})
