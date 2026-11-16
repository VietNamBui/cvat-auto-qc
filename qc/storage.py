"""SQLite storage of QC runs, read by the dashboard.

One row in ``runs`` per QC run, one row in ``violations`` per violation. ``round`` is the
submission round of the job (1 = first QC of that job, 2 = after the first resubmission...).

Import older JSON run records:  python -m qc.storage out/runs
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

DB_PATH = Path(os.getenv("QC_DB", "out/qc.sqlite"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    time          TEXT NOT NULL,
    job_id        INTEGER,
    task_id       INTEGER,
    task_name     TEXT,
    project_id    INTEGER,
    project_name  TEXT,
    assignee      TEXT,
    rules         TEXT,
    frames        INTEGER,
    objects       INTEGER,
    errors        INTEGER,
    warnings      INTEGER,
    rule_errors   INTEGER,
    job_action    TEXT,      -- rejected | validation | none (NULL = dry run)
    issues_created INTEGER,
    round         INTEGER,
    record_path   TEXT,
    triggered_by  TEXT,      -- who started the run ("Chạy QC" dialog); NULL = automatic / CLI
    rule_status   TEXT       -- JSON {run: [ids], not_applicable: [ids], errors: [{rule_id, message}]}
);
CREATE TABLE IF NOT EXISTS violations (
    run_id     INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    job_id     INTEGER,
    frame      INTEGER,
    rule_id    TEXT,
    severity   TEXT,
    message    TEXT,
    label      TEXT,
    shape_uid  TEXT,
    points     TEXT,
    source     TEXT,
    template   TEXT,
    shadow     INTEGER DEFAULT 0   -- legacy: 1 = from the removed "shadow" mode (never shown)
);
CREATE INDEX IF NOT EXISTS ix_runs_job ON runs(job_id);
CREATE INDEX IF NOT EXISTS ix_viol_run ON violations(run_id);
CREATE INDEX IF NOT EXISTS ix_viol_rule ON violations(rule_id);
"""


def connect(path: Path | str = DB_PATH) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    cols = {r[1] for r in con.execute("PRAGMA table_info(violations)")}
    if "shadow" not in cols:  # databases created before rule lifecycle existed
        con.execute("ALTER TABLE violations ADD COLUMN shadow INTEGER DEFAULT 0")
    run_cols = {r[1] for r in con.execute("PRAGMA table_info(runs)")}
    for col in ("triggered_by", "rule_status"):  # databases created before the dashboard needed them
        if col not in run_cols:
            con.execute(f"ALTER TABLE runs ADD COLUMN {col} TEXT")
    return con


def save_run(record: dict, record_path: str | None = None, path: Path | str = DB_PATH) -> int:
    """Store one run record (the dict written by qc.runner) and return its id."""
    write = record.get("write") or {}
    summary = record.get("summary") or {}
    with connect(path) as con:
        prev = con.execute("SELECT COUNT(*) FROM runs WHERE job_id = ?", (record.get("job_id"),)).fetchone()[0]
        cur = con.execute(
            """INSERT INTO runs (time, job_id, task_id, task_name, project_id, project_name, assignee,
                   rules, frames, objects, errors, warnings, rule_errors, job_action, issues_created,
                   round, record_path, triggered_by, rule_status)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                record.get("time"), record.get("job_id"), record.get("task_id"), record.get("task_name"),
                record.get("project_id"), record.get("project_name"), record.get("assignee"),
                record.get("rules"), record.get("frames"), record.get("objects"),
                summary.get("errors", 0), summary.get("warnings", 0), summary.get("rule_errors", 0),
                write.get("job_action") if record.get("write") else None,
                write.get("created", 0), prev + 1, record_path, record.get("triggered_by"),
                json.dumps({"run": record.get("rules_run") or [],
                            "not_applicable": record.get("rules_not_applicable") or [],
                            "errors": record.get("rule_errors") or []}, ensure_ascii=False)
                if "rules_run" in record else None,
            ),
        )
        run_id = cur.lastrowid
        con.executemany(
            """INSERT INTO violations (run_id, job_id, frame, rule_id, severity, message, label,
                   shape_uid, points, source, template, shadow) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (run_id, v.get("job_id"), v.get("frame"), v.get("rule_id"), v.get("severity"),
                 v.get("message"), v.get("label"), v.get("shape_uid"),
                 ",".join(v.get("point_names") or []), v.get("source"), v.get("template"),
                 1 if v.get("shadow") else 0)
                for v in record.get("violations") or []
            ],
        )
    return run_id


def import_json_dir(directory: Path | str, path: Path | str = DB_PATH) -> int:
    """Import run records written before SQLite storage existed (skips already imported files)."""
    with connect(path) as con:
        known = {r[0] for r in con.execute("SELECT record_path FROM runs WHERE record_path IS NOT NULL")}
    files = sorted(Path(directory).glob("job_*.json"), key=lambda p: p.name.split("_", 2)[-1])
    n = 0
    for f in files:
        if str(f) in known:
            continue
        save_run(json.loads(f.read_text(encoding="utf-8")), str(f), path)
        n += 1
    return n


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "out/runs"
    print(f"imported {import_json_dir(d)} run(s) from {d} into {DB_PATH}")
