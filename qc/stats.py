"""Numbers behind the Dashboard tab of the QC Auto page, read from SQLite (out/qc.sqlite).

Three views:
- overview: is QC Auto working? (jobs clean on the first run, runs needed to get clean,
  error density, trend, most frequent rules)
- jobs:     one line per job, and the history of one job run after run (what was fixed, what is
            still there, what is new)
- rules:    health of each rule (fires too often, never fires, disputed by annotators, crashes)

Words used here:
- a *run* is one QC execution on one job (table `runs`); the runs of a job are numbered 1, 2, 3...
- a *finding* is one violation identified by (rule, frame, object, points): the same finding
  reported again in the next run is the same mistake, still not fixed, not a second mistake.
- a job is *clean* when its latest run has no error.

The data is small (a run is a handful of rows), so everything is computed in Python.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from qc import storage

NO_PROJECT = "(không thuộc project)"
NOISY_SHARE = 0.3     # a rule hitting >= 30% of the jobs...
NOISY_MIN_JOBS = 3    # ...and at least this many jobs: threshold too strict or guideline unclear
MAX_HEAT_COLUMNS = 40


def _when(text: str | None) -> datetime | None:
    try:
        t = datetime.fromisoformat(text or "")
    except ValueError:
        return None
    if t.tzinfo is None:  # runs stored before the time zone was written: container time, UTC
        t = t.replace(tzinfo=timezone.utc)
    return t.astimezone()


def _key(v: dict) -> tuple:
    return (v["rule_id"], v["frame"], v["shape_uid"] or "", v["points"] or "")


def _load(path: Path | str | None) -> tuple[list[dict], dict[int, list[dict]], list[dict]]:
    with storage.connect(path or storage.DB_PATH) as con:
        con.row_factory = sqlite3.Row
        runs = [dict(r) for r in con.execute("SELECT * FROM runs WHERE job_id IS NOT NULL ORDER BY id")]
        rows = con.execute(
            """SELECT run_id, job_id, frame, rule_id, severity, message, label, shape_uid, points
               FROM violations WHERE shadow = 0 ORDER BY frame, rule_id""").fetchall()
        has_tickets = con.execute("SELECT 1 FROM sqlite_master WHERE name = 'tickets'").fetchone()
        tickets = [dict(r) for r in con.execute(
            "SELECT rule_id, status, resolution, job_id, project_name FROM tickets")] if has_tickets else []
    viols: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        viols[r["run_id"]].append(dict(r))
    seq: Counter = Counter()
    for r in runs:
        r["when"] = _when(r["time"])
        r["project"] = r["project_name"] or NO_PROJECT
        seq[r["job_id"]] += 1
        r["n"] = seq[r["job_id"]]  # run number of this job (1 = first QC)
        try:
            r["status"] = json.loads(r.get("rule_status") or "null")
        except json.JSONDecodeError:
            r["status"] = None
    return runs, viols, tickets


def _per100(errors: int, frames: int) -> float | None:
    return round(errors * 100 / frames, 1) if frames else None


def _job_row(history: list[dict]) -> dict:
    first, last = history[0], history[-1]
    clean_at = next((r["n"] for r in history if not r["errors"]), None)
    return {
        "job_id": last["job_id"], "task_id": last["task_id"], "task": last["task_name"],
        "project": last["project_name"], "runs": len(history),
        "first_errors": first["errors"], "errors": last["errors"], "warnings": last["warnings"],
        "frames": last["frames"], "density": _per100(last["errors"], last["frames"] or 0),
        "clean": not last["errors"], "clean_at": clean_at if not last["errors"] else None,
        "last": last["when"].isoformat(timespec="seconds") if last["when"] else last["time"],
        "by": last.get("triggered_by"), "action": last["job_action"],
        "series": [r["errors"] for r in history][-30:],
    }


def build(days: int | None = None, project: str | None = None, rules_meta: list[dict] | None = None,
          enabled_rules: set[str] | None = None, now: datetime | None = None,
          path: Path | str | None = None) -> dict:
    """Everything the Dashboard shows for one period (``days`` back from now, None = all) and one
    project (None = all). ``rules_meta``: [{id, desc, sev}] of the rules that have code;
    ``enabled_rules``: ids switched on in at least one enabled rule group (None = unknown)."""
    runs, viols, tickets = _load(path)
    projects = sorted({r["project"] for r in runs}, key=lambda p: (p == NO_PROJECT, p))
    if project:
        runs = [r for r in runs if r["project"] == project]
        tickets = [t for t in tickets if (t["project_name"] or NO_PROJECT) == project]
    now = now or datetime.now().astimezone()
    since = now - timedelta(days=days) if days else None
    in_period = [r for r in runs if since is None or (r["when"] and r["when"] >= since)]

    history: dict[int, list[dict]] = defaultdict(list)
    for r in runs:
        history[r["job_id"]].append(r)
    active = sorted({r["job_id"] for r in in_period})        # jobs with a QC run in the period
    jobs = [_job_row(history[j]) for j in active]
    jobs.sort(key=lambda j: (j["clean"], -(j["errors"] or 0), -j["job_id"]))

    # ---- overview
    first_clean = sum(1 for j in active if not history[j][0]["errors"])
    clean_jobs = [j for j in jobs if j["clean"]]
    first = [history[j][0] for j in active]
    last = [history[j][-1] for j in active]
    kpis = {
        "runs": len(in_period), "jobs": len(active),
        "first_pass": {"clean": first_clean, "total": len(active)},
        "to_clean": {"avg": round(sum(j["clean_at"] for j in clean_jobs) / len(clean_jobs), 1) if clean_jobs else None,
                     "clean": len(clean_jobs), "open": len(jobs) - len(clean_jobs)},
        "density": {"now": _per100(sum(r["errors"] for r in last), sum(r["frames"] or 0 for r in last)),
                    "first": _per100(sum(r["errors"] for r in first), sum(r["frames"] or 0 for r in first))},
        "tickets": {"open": sum(1 for t in tickets if t["status"] == "open"), "total": len(tickets)},
    }
    by_day: dict[str, dict] = {}
    for r in in_period:
        if not r["when"]:
            continue
        d = by_day.setdefault(r["when"].date().isoformat(), {"runs": 0, "errors": 0, "frames": 0, "jobs": set()})
        d["runs"] += 1
        d["errors"] += r["errors"]
        d["frames"] += r["frames"] or 0
        d["jobs"].add(r["job_id"])
    trend = [{"day": day, "runs": d["runs"], "errors": d["errors"], "jobs": len(d["jobs"]),
              "density": _per100(d["errors"], d["frames"])} for day, d in sorted(by_day.items())]

    # ---- rules: distinct findings (a mistake reported again in the next run counts once)
    found: dict[str, set] = defaultdict(set)
    hit_jobs: dict[str, set] = defaultdict(set)
    last_seen: dict[str, datetime] = {}
    ran: Counter = Counter()
    crashed: Counter = Counter()
    crash_msg: dict[str, str] = {}
    known_runs = 0                                             # runs that recorded which rules ran
    for r in in_period:
        for v in viols.get(r["id"], []):
            found[v["rule_id"]].add((r["job_id"], *_key(v)))
            hit_jobs[v["rule_id"]].add(r["job_id"])
            if r["when"] and (v["rule_id"] not in last_seen or r["when"] > last_seen[v["rule_id"]]):
                last_seen[v["rule_id"]] = r["when"]
        if r["status"]:
            known_runs += 1
            ran.update(r["status"].get("run") or [])
            for e in r["status"].get("errors") or []:
                crashed[e["rule_id"]] += 1
                crash_msg[e["rule_id"]] = e.get("message") or ""
    tk_all = Counter(t["rule_id"] for t in tickets)
    tk_open = Counter(t["rule_id"] for t in tickets if t["status"] == "open")
    tk_wrong = Counter(t["rule_id"] for t in tickets if t["resolution"] == "fixed")  # dev agreed: rule was wrong
    meta = {m["id"]: m for m in rules_meta or []}
    rules = []
    for rid in sorted(set(meta) | set(found) | set(tk_all) | set(crashed)):
        n, nj = len(found.get(rid, ())), len(hit_jobs.get(rid, ()))
        share = nj / len(active) if active else 0
        flags = []
        if crashed[rid]:
            flags.append("crash")
        if nj >= NOISY_MIN_JOBS and share >= NOISY_SHARE:
            flags.append("noisy")
        if tk_all[rid]:
            flags.append("disputed")
        if rid in meta and not n:
            if enabled_rules is not None and rid not in enabled_rules:
                flags.append("off")
            elif known_runs and not ran[rid]:
                flags.append("idle")        # switched on, but no run in the period reached it
            else:
                flags.append("silent")
        m = meta.get(rid, {})
        rules.append({
            "id": rid, "desc": m.get("desc") or "", "sev": m.get("sev"), "known": rid in meta,
            "findings": n, "jobs": nj, "share": round(share, 3), "ran": ran[rid] if known_runs else None,
            "crashes": crashed[rid], "crash_message": crash_msg.get(rid, ""),
            "tickets": tk_all[rid], "tickets_open": tk_open[rid], "tickets_wrong": tk_wrong[rid],
            "last": last_seen[rid].isoformat(timespec="seconds") if rid in last_seen else None,
            "flags": flags,
        })
    order = {"crash": 0, "noisy": 1, "disputed": 2}
    rules.sort(key=lambda r: (min([order.get(f, 9) for f in r["flags"]] or [5]), -r["findings"], r["id"]))

    return {
        "generated": now.isoformat(timespec="seconds"),
        "filters": {"days": days, "project": project}, "projects": projects,
        "kpis": kpis, "trend": trend, "jobs": jobs, "rules": rules,
        "limits": {"noisy_share": NOISY_SHARE, "noisy_min_jobs": NOISY_MIN_JOBS, "known_runs": known_runs},
        "job_ids": active,
    }


def job_detail(job_id: int, path: Path | str | None = None) -> dict | None:
    """History of one job: per run, what was new, repeated and fixed; the latest run in detail."""
    runs, viols, _ = _load(path)
    history = [r for r in runs if r["job_id"] == job_id]
    if not history:
        return None
    rounds, prev, age = [], set(), {}
    for r in history:
        vs = viols.get(r["id"], [])
        keys = {_key(v) for v in vs}
        age = {k: age.get(k, 0) + 1 for k in keys}             # consecutive runs each finding survived
        rounds.append({
            "n": r["n"], "time": r["when"].isoformat(timespec="seconds") if r["when"] else r["time"],
            "errors": r["errors"], "warnings": r["warnings"], "action": r["job_action"],
            "by": r.get("triggered_by"), "total": len(keys),
            "repeated": len(keys & prev), "new": len(keys - prev), "fixed": len(prev - keys),
        })
        prev = keys
    last = history[-1]
    latest = [{"frame": v["frame"], "rule_id": v["rule_id"], "severity": v["severity"], "message": v["message"],
               "label": v["label"], "points": v["points"], "runs": age.get(_key(v), 1)}
              for v in viols.get(last["id"], [])]
    latest.sort(key=lambda v: (v["frame"] if v["frame"] is not None else -1, v["severity"] != "error", v["rule_id"]))

    # frame x rule grid of the latest run (frames grouped into bins when there are many)
    frames = sorted({v["frame"] for v in latest if v["frame"] is not None})
    heat = None
    if frames:
        lo, hi = frames[0], frames[-1]
        size = max(1, -(-(hi - lo + 1) // MAX_HEAT_COLUMNS)) if len(frames) > MAX_HEAT_COLUMNS else 1
        bins = sorted({(f - lo) // size for f in frames}) if size > 1 else list(range(len(frames)))
        col_of = (lambda f: bins.index((f - lo) // size)) if size > 1 else (lambda f: frames.index(f))
        cols = ([{"from": lo + b * size, "to": min(hi, lo + (b + 1) * size - 1)} for b in bins] if size > 1
                else [{"from": f, "to": f} for f in frames])
        rule_ids = [rid for rid, _ in Counter(v["rule_id"] for v in latest).most_common()]
        cells: dict[tuple[int, int], int] = Counter()
        for v in latest:
            if v["frame"] is not None:
                cells[(rule_ids.index(v["rule_id"]), col_of(v["frame"]))] += 1
        heat = {"cols": cols, "rules": rule_ids,
                "cells": [{"r": r, "c": c, "n": n} for (r, c), n in sorted(cells.items())]}
    return {
        "job_id": job_id, "task_id": last["task_id"], "task": last["task_name"], "project": last["project_name"],
        "frames": last["frames"], "objects": last["objects"], "rounds": rounds, "latest": latest, "heat": heat,
        "still": sum(1 for v in latest if v["runs"] > 1),
    }
