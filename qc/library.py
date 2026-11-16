"""Rule & algorithm library: the data behind the "Rule & thuật toán" page.

Read live from the rule files (rules/rules.yaml + rules/catalog.yaml), the algorithm catalog
(qc/algorithms/algorithms.yaml) and the code itself, so the page always shows what is on disk:

- every rule with its description, how it is checked, classification and the algorithms it uses
  (none for a pure data check);
- every algorithm of the library (12 techniques in groups A-D) with its description, the
  functions its class really has (signature read from the code) and the rules that use it.

A rule's ``algo_state``:
  ready    the rule runs (it has a class and an entry in rules/rules.yaml)
  config   planned rule (catalog) whose algorithms all exist: it still needs its class
  planned  planned rule waiting for an algorithm that is not written yet
"""

from __future__ import annotations

import functools
import inspect
from datetime import datetime
from pathlib import Path

import yaml

from qc import rule_store, taxonomy
from qc.algorithms import ALGORITHMS
from qc.rule_hints import title_and_hint
from qc.rule_text import check_text
from qc.rules import RULE_CLASSES

ALGORITHMS_FILE = Path(__file__).resolve().parent / "algorithms" / "algorithms.yaml"


@functools.lru_cache(maxsize=2)
def _algorithm_catalog(path: str, mtime: float) -> dict:  # mtime: reload when the file changes
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def algorithm_catalog(path: Path = ALGORITHMS_FILE) -> dict:
    return _algorithm_catalog(str(path), path.stat().st_mtime)


def public_functions(cls: type) -> dict[str, str]:
    """Public methods an algorithm class defines itself -> their signature, e.g. 'iou(a, b)'."""
    out = {}
    for attr, value in cls.__dict__.items():
        if attr.startswith("_"):
            continue
        fn = value.__func__ if isinstance(value, (staticmethod, classmethod)) else value
        if not callable(fn):
            continue
        params = [p for p in inspect.signature(fn).parameters.values() if p.name not in ("self", "cls")]
        out[attr] = f"{attr}({', '.join(p.name if p.default is inspect.Parameter.empty else f'{p.name}={p.default!r}' for p in params)})"
    return out


def build(rules_dir: Path | None = None, algorithms_file: Path = ALGORITHMS_FILE) -> dict:
    rules_dir = Path(rules_dir or rule_store.RULES_DIR)
    cat = algorithm_catalog(algorithms_file)
    algo_meta: dict[str, dict] = cat.get("algorithms") or {}

    rules: list[dict] = []
    for r in rule_store.read_rules(rules_dir):
        title, hint = title_and_hint(r.title, r.hint, r.description)
        cls = RULE_CLASSES.get(r.id)
        algos = cls.algorithms() if cls is not None else []
        rules.append({
            "id": r.id, "desc": r.description or title, "check": check_text(r.id),
            "domain": r.domain, "area": r.area, "type": r.error_type, "sev": r.severity,
            "algorithm": algos[0] if algos else None, "algorithms": algos, "algo_state": "ready",
            "file": rule_store.RULES_FILE,
            "source": r.source or "", "note": r.note or "", "needs": "", "tags": r.tags,
            "title": title, "hint": hint, "code": r.impl,
        })
    for p in rule_store.read_catalog(rules_dir):
        ready = all(a in ALGORITHMS for a in p.algorithms)
        rules.append({
            "id": p.id, "desc": p.description, "check": p.check,
            "domain": p.domain, "area": p.area, "type": p.error_type, "sev": p.severity,
            "algorithm": p.algorithms[0] if p.algorithms else None, "algorithms": list(p.algorithms),
            "algo_state": "config" if ready else "planned",
            "file": rule_store.CATALOG_FILE,
            "source": p.source or "", "note": "", "needs": p.needs, "tags": p.tags,
            "title": None, "hint": None, "code": None,
        })

    used: dict[str, list[str]] = {}
    for r in rules:
        for a in r["algorithms"]:
            used.setdefault(a, []).append(r["id"])

    algorithms: list[dict] = []
    names = list(algo_meta) + [t for t in sorted(ALGORITHMS) if t not in algo_meta]
    names += [a for a in used if a not in names]  # referenced but not documented: still listed
    for key in names:
        meta = algo_meta.get(key) or {}
        code = ALGORITHMS.get(key)
        signatures = public_functions(code) if code is not None else {}
        described = meta.get("functions") or {}
        algorithms.append({
            "id": key, "number": meta.get("number"), "group": meta.get("group"), "name": meta.get("name") or key,
            "nature": meta.get("nature") or "", "summary": meta.get("summary") or "", "how": meta.get("how") or "",
            "methods": meta.get("methods") or [], "aliases": meta.get("aliases") or [],
            "input": meta.get("input") or "", "output": meta.get("output") or "",
            "usage": meta.get("usage") or [], "limitations": meta.get("limitations") or [],
            "references": meta.get("references") or [], "needs_image": bool(meta.get("needs_image")),
            "applies": meta.get("applies") or [],
            "functions": [{"name": f, "signature": sig, "desc": described.get(f, "")} for f, sig in signatures.items()],
            "code": f"qc/algorithms/{inspect.getmodule(code).__name__.rsplit('.', 1)[-1]}.py · {code.__name__}" if code else None,
            "ready": code is not None, "rules": used.get(key, []),
        })
    algorithms.sort(key=lambda a: (a["number"] is None, a["number"] or 0, a["id"]))

    return {
        "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "taxonomy": {
            "domains": taxonomy.domains(), "types": taxonomy.error_types(),
            "objects": [[o, taxonomy.object_name(o), list(taxonomy.parts_of(o).items())] for o in taxonomy.objects()],
            "applies": cat.get("applies_to") or {},
            "algo_groups": cat.get("groups") or {},
        },
        "rules": rules,
        "algorithms": algorithms,
    }
