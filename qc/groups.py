"""Rule groups ("Group rule" page): which rules run on which jobs.

Stored in rules/groups.yaml::

    rev: 7                       # bumped on every change (optimistic concurrency for the UI)
    next_id: 3                   # ids are never reused (history and changelog refer to them)
    groups:
      - id: g1
        name: "Chung – mọi job"
        enabled: true            # switch of the whole group
        scope:                   # where the group runs when an annotator submits a job
          all: false             # true = every job
          projects: [8]          # ...or jobs of these projects
          tasks: [55]            # ...or of these tasks
          jobs: [89]             # ...or these jobs
        rules:                   # rule ids of the library (rules/rules.yaml, rules/catalog.yaml)
          - {id: OUT_OF_IMAGE, enabled: true}
        updated: "2026-11-12T10:00:00+07:00"
        updated_by: buivi

A submitted job runs the union of the rules switched on in every *enabled* group whose scope
contains the job. Rules of the catalog (planned: no rule class yet) can be listed in a group but never run.
Without rules/groups.yaml the service runs every rule of the rule file (QC_RULES).
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import yaml

from qc import rule_store
from qc.rules_config import Rule, load_rules

GROUPS_FILE = "groups.yaml"
NAME_MAX = 80
_lock = threading.Lock()


class GroupError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------- reading

def path(rules_dir: Path | None = None) -> Path:
    return Path(rules_dir or rule_store.RULES_DIR) / GROUPS_FILE


def exists(rules_dir: Path | None = None) -> bool:
    return path(rules_dir).exists()


def load(rules_dir: Path | None = None) -> dict:
    p = path(rules_dir)
    if not p.exists():
        return {"rev": 0, "next_id": 1, "groups": []}
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    data.setdefault("rev", 0)
    data["groups"] = [_normalize(g) for g in data.get("groups") or []]
    used = max([int(g["id"][1:]) for g in data["groups"] if re.fullmatch(r"g\d+", g["id"])] or [0])
    data["next_id"] = max(int(data.get("next_id") or 1), used + 1)
    return data


def _ints(v) -> list[int]:
    out = []
    for x in v or []:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            raise GroupError(f"'{x}' không phải id hợp lệ")
    return sorted(set(out))


def _scope(s: dict | None) -> dict:
    s = s or {}
    return {"all": bool(s.get("all")), "projects": _ints(s.get("projects")),
            "tasks": _ints(s.get("tasks")), "jobs": _ints(s.get("jobs"))}


def _normalize(g: dict) -> dict:
    rules = []
    for r in g.get("rules") or []:
        if isinstance(r, str):
            r = {"id": r}
        rules.append({"id": str(r["id"]), "enabled": bool(r.get("enabled", True))})
    return {
        "id": str(g["id"]), "name": str(g.get("name") or g["id"]), "enabled": bool(g.get("enabled", True)),
        "scope": _scope(g.get("scope")), "rules": rules,
        "updated": g.get("updated"), "updated_by": g.get("updated_by"),
    }


def library(rules_dir: Path | None = None) -> dict[str, bool]:
    """rule id -> runnable (rules/rules.yaml) / not runnable (catalog: planned, no class yet)."""
    rules_dir = Path(rules_dir or rule_store.RULES_DIR)
    out: dict[str, bool] = {r.id: True for r in rule_store.read_rules(rules_dir)}
    for p in rule_store.read_catalog(rules_dir):
        out.setdefault(p.id, False)
    return out


def definitions(rules_dir: Path | None = None) -> list[Rule]:
    """Every runnable rule, in file order (rules/rules.yaml), as the engine loads them."""
    rules_dir = Path(rules_dir or rule_store.RULES_DIR)
    return load_rules(rules_dir / rule_store.RULES_FILE)


# --------------------------------------------------------------------------- matching

def in_scope(scope: dict, project_id: int | None, task_id: int | None, job_id: int | None) -> bool:
    return bool(scope.get("all")) or (job_id in scope.get("jobs", [])) \
        or (task_id in scope.get("tasks", [])) or (project_id in scope.get("projects", []))


def groups_for_job(data: dict, project_id: int | None, task_id: int | None, job_id: int | None) -> list[dict]:
    return [g for g in data["groups"] if g["enabled"] and in_scope(g["scope"], project_id, task_id, job_id)]


def rules_for_job(project_id: int | None, task_id: int | None, job_id: int | None,
                  rules_dir: Path | None = None) -> tuple[list[Rule], list[dict]]:
    """Rules to run on a submitted job (switched on, ready to run) and the groups they come from."""
    data = load(rules_dir)
    matched = groups_for_job(data, project_id, task_id, job_id)
    wanted = {r["id"] for g in matched for r in g["rules"] if r["enabled"]}
    rules = [r.model_copy(update={"enabled": True}) for r in definitions(rules_dir) if r.id in wanted]
    return rules, matched


# --------------------------------------------------------------------------- writing

def validate(data: dict, rules_dir: Path | None = None) -> None:
    known = library(rules_dir)
    ids, names = set(), set()
    for g in data["groups"]:
        if not re.fullmatch(r"g\d+", g["id"]) or g["id"] in ids:
            raise GroupError(f"id group không hợp lệ hoặc bị trùng: {g['id']}")
        ids.add(g["id"])
        name = g["name"].strip()
        if not name:
            raise GroupError("Tên group không được để trống")
        if len(name) > NAME_MAX:
            raise GroupError(f"Tên group dài quá {NAME_MAX} ký tự")
        if name.lower() in names:
            raise GroupError(f"Đã có group tên '{name}'")
        names.add(name.lower())
        rids = [r["id"] for r in g["rules"]]
        if len(rids) != len(set(rids)):
            raise GroupError(f"Group '{name}' có rule bị lặp")
        unknown = [r for r in rids if r not in known]
        if unknown:
            raise GroupError(f"Rule không có trong thư viện: {', '.join(unknown)}")


def _dump(data: dict) -> str:
    header = ("# Rule groups: which rules run on which jobs. Edited from the QC Auto page (Group rule);\n"
              "# see qc/groups.py for the format. A job runs the rules switched on in every enabled\n"
              "# group whose scope contains it.\n")
    return header + yaml.safe_dump({"rev": data["rev"], "next_id": data["next_id"], "groups": data["groups"]}, allow_unicode=True,
                                   sort_keys=False, width=4096, default_flow_style=None)


def commit(mutate: Callable[[dict], Any], user: str, action: dict, rev: int | None,
           rules_dir: Path | None = None) -> dict:
    """Apply ``mutate`` to the stored groups if ``rev`` is current, validate, write atomically."""
    rules_dir = Path(rules_dir or rule_store.RULES_DIR)
    p = path(rules_dir)
    with _lock:
        data = load(rules_dir)
        if rev is not None and int(rev) != int(data["rev"]):
            raise GroupError("Group rule vừa được người khác sửa. Trang đã tải lại, hãy thao tác lại.", 409)
        original = p.read_text(encoding="utf-8") if p.exists() else None
        result = mutate(data)
        validate(data, rules_dir)
        data["rev"] = int(data["rev"]) + 1
        stamp = datetime.now().astimezone()
        if original is not None:
            hist = rules_dir / ".history"
            hist.mkdir(exist_ok=True)
            safe_user = "".join(c for c in user if c.isalnum() or c in "-_") or "unknown"
            (hist / f"{stamp:%Y%m%d_%H%M%S}_{safe_user}_{GROUPS_FILE}").write_text(original, encoding="utf-8")
        tmp = p.with_suffix(".yaml.tmp")
        tmp.write_text(_dump(data), encoding="utf-8")
        os.replace(tmp, p)
        entry = {"time": stamp.isoformat(timespec="seconds"), "user": user, "file": GROUPS_FILE, **action}
        with (rules_dir / "changelog.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        data["_result"] = result
        return data


def _find(data: dict, gid: str) -> dict:
    for g in data["groups"]:
        if g["id"] == gid:
            return g
    raise GroupError(f"Không tìm thấy group '{gid}'", 404)


def _touch(g: dict, user: str) -> None:
    g["updated"] = datetime.now().astimezone().isoformat(timespec="seconds")
    g["updated_by"] = user


def create(name: str, scope: dict | None, rule_ids: list[str], user: str, rev: int | None,
           rules_dir: Path | None = None) -> dict:
    def mutate(data):
        n = data["next_id"]
        data["next_id"] = n + 1
        g = {"id": f"g{n}", "name": (name or "").strip(), "enabled": True, "scope": _scope(scope),
             "rules": [{"id": r, "enabled": True} for r in dict.fromkeys(rule_ids or [])]}
        _touch(g, user)
        data["groups"].append(g)
        return g["id"]
    return commit(mutate, user, {"action": "group_create", "group": (name or "").strip()}, rev, rules_dir)


def update(gid: str, user: str, rev: int | None, *, name: str | None = None, enabled: bool | None = None,
           scope: dict | None = None, rules_dir: Path | None = None) -> dict:
    def mutate(data):
        g = _find(data, gid)
        if name is not None:
            g["name"] = name.strip()
        if enabled is not None:
            g["enabled"] = bool(enabled)
        if scope is not None:
            g["scope"] = _scope(scope)
        _touch(g, user)
    action = {"action": "group_on" if enabled else "group_off"} if enabled is not None else {"action": "group_edit"}
    return commit(mutate, user, {**action, "group": gid}, rev, rules_dir)


def delete(gid: str, user: str, rev: int | None, rules_dir: Path | None = None) -> dict:
    def mutate(data):
        g = _find(data, gid)
        data["groups"].remove(g)
    return commit(mutate, user, {"action": "group_delete", "group": gid}, rev, rules_dir)


def add_rules(gid: str, rule_ids: list[str], user: str, rev: int | None, enabled: bool = True,
              rules_dir: Path | None = None) -> dict:
    def mutate(data):
        g = _find(data, gid)
        have = {r["id"] for r in g["rules"]}
        g["rules"] += [{"id": r, "enabled": bool(enabled)} for r in dict.fromkeys(rule_ids) if r not in have]
        _touch(g, user)
    return commit(mutate, user, {"action": "group_add_rules", "group": gid, "rules": list(rule_ids)}, rev, rules_dir)


def set_rule(gid: str, rule_id: str, enabled: bool, user: str, rev: int | None,
             rules_dir: Path | None = None) -> dict:
    def mutate(data):
        g = _find(data, gid)
        for r in g["rules"]:
            if r["id"] == rule_id:
                r["enabled"] = bool(enabled)
                _touch(g, user)
                return
        raise GroupError(f"Rule '{rule_id}' không có trong group", 404)
    return commit(mutate, user, {"action": "enable" if enabled else "disable", "group": gid, "rule": rule_id},
                  rev, rules_dir)


def remove_rule(gid: str, rule_id: str, user: str, rev: int | None, rules_dir: Path | None = None) -> dict:
    def mutate(data):
        g = _find(data, gid)
        before = len(g["rules"])
        g["rules"] = [r for r in g["rules"] if r["id"] != rule_id]
        if len(g["rules"]) == before:
            raise GroupError(f"Rule '{rule_id}' không có trong group", 404)
        _touch(g, user)
    return commit(mutate, user, {"action": "group_remove_rule", "group": gid, "rule": rule_id}, rev, rules_dir)


def public(data: dict) -> dict:
    return {"rev": data["rev"], "groups": data["groups"], **({"created": data["_result"]} if data.get("_result") else {})}
