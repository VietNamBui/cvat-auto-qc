"""SQL aggregations for the dashboard (pure sqlite, testable without pandas)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field


@dataclass
class Filters:
    project: str | None = None
    task_id: int | None = None
    assignee: str | None = None
    job_id: int | None = None
    since: str | None = None  # ISO date, inclusive
    latest_only: bool = True  # only the latest QC run of each job

    def where(self, alias: str = "r") -> tuple[str, list]:
        clauses, args = [], []
        if self.project:
            clauses.append(f"COALESCE({alias}.project_name, '(không có project)') = ?")
            args.append(self.project)
        if self.task_id is not None:
            clauses.append(f"{alias}.task_id = ?")
            args.append(self.task_id)
        if self.assignee:
            clauses.append(f"COALESCE({alias}.assignee, '(chưa gán)') = ?")
            args.append(self.assignee)
        if self.job_id is not None:
            clauses.append(f"{alias}.job_id = ?")
            args.append(self.job_id)
        if self.since:
            clauses.append(f"{alias}.time >= ?")
            args.append(self.since)
        if self.latest_only:
            clauses.append(f"{alias}.id IN (SELECT MAX(id) FROM runs GROUP BY job_id)")
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", args


@dataclass
class Kpis:
    jobs: int = 0
    runs: int = 0
    rejected_runs: int = 0
    errors: int = 0
    warnings: int = 0
    avg_rounds: float = 0.0
    passed_jobs: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def reject_rate(self) -> float:
        return self.rejected_runs / self.runs if self.runs else 0.0


def kpis(con: sqlite3.Connection, f: Filters) -> Kpis:
    w, a = f.where()
    row = con.execute(
        f"""SELECT COUNT(DISTINCT r.job_id), COUNT(*), SUM(r.job_action = 'rejected'),
                   COALESCE(SUM(r.errors), 0), COALESCE(SUM(r.warnings), 0)
            FROM runs r{w}""", a).fetchone()
    k = Kpis(jobs=row[0] or 0, runs=row[1] or 0, rejected_runs=row[2] or 0, errors=row[3], warnings=row[4])
    # rounds and pass status are always computed on the whole history of the selected jobs
    hist = Filters(**{**f.__dict__, "latest_only": False})
    w2, a2 = hist.where()
    r2 = con.execute(f"SELECT AVG(n) FROM (SELECT MAX(r.round) n FROM runs r{w2} GROUP BY r.job_id)", a2).fetchone()
    k.avg_rounds = float(r2[0] or 0)
    latest = Filters(**{**f.__dict__, "latest_only": True})
    w3, a3 = latest.where()
    k.passed_jobs = con.execute(f"SELECT COUNT(*) FROM runs r{w3}{' AND' if w3 else ' WHERE'} r.errors = 0",
                                a3).fetchone()[0]
    return k


def by_rule(con: sqlite3.Connection, f: Filters) -> list[dict]:
    w, a = f.where()
    total_jobs = con.execute(f"SELECT COUNT(DISTINCT r.job_id) FROM runs r{w}", a).fetchone()[0] or 0
    w = (w + " AND " if w else " WHERE ") + "COALESCE(v.shadow, 0) = 0"  # legacy rows of the removed shadow mode
    rows = con.execute(
        f"""SELECT v.rule_id, v.severity, COUNT(*) AS n, COUNT(DISTINCT v.job_id) AS jobs,
                   MIN(v.source) AS source
            FROM violations v JOIN runs r ON r.id = v.run_id{w}
            GROUP BY v.rule_id, v.severity ORDER BY n DESC""", a).fetchall()
    return [
        {"rule_id": r[0], "severity": r[1], "violations": r[2], "jobs": r[3],
         "job_share": (r[3] / total_jobs) if total_jobs else 0.0, "source": r[4]}
        for r in rows
    ]


def by_assignee(con: sqlite3.Connection, f: Filters) -> list[dict]:
    w, a = f.where()
    rows = con.execute(
        f"""SELECT COALESCE(r.assignee, '(chưa gán)') AS who, COUNT(DISTINCT r.job_id), COUNT(*),
                   SUM(r.errors), SUM(r.warnings), SUM(r.job_action = 'rejected'), MAX(r.round)
            FROM runs r{w} GROUP BY who ORDER BY SUM(r.errors) DESC""", a).fetchall()
    return [{"assignee": r[0], "jobs": r[1], "runs": r[2], "errors": r[3] or 0, "warnings": r[4] or 0,
             "rejected": r[5] or 0, "max_round": r[6] or 0} for r in rows]


def by_job(con: sqlite3.Connection, f: Filters) -> list[dict]:
    """Latest run of each job + number of rounds so far."""
    latest = Filters(**{**f.__dict__, "latest_only": True})
    w, a = latest.where()
    rows = con.execute(
        f"""SELECT r.job_id, r.task_id, r.task_name, r.project_name, r.assignee, r.time, r.round,
                   r.errors, r.warnings, r.job_action, r.frames, r.objects,
                   (SELECT COUNT(*) FROM runs x WHERE x.job_id = r.job_id AND x.job_action = 'rejected')
            FROM runs r{w} ORDER BY r.time DESC""", a).fetchall()
    keys = ["job_id", "task_id", "task_name", "project_name", "assignee", "time", "rounds",
            "errors", "warnings", "job_action", "frames", "objects", "times_rejected"]
    return [dict(zip(keys, r)) for r in rows]


def by_day(con: sqlite3.Connection, f: Filters) -> list[dict]:
    hist = Filters(**{**f.__dict__, "latest_only": False})
    w, a = hist.where()
    rows = con.execute(
        f"""SELECT substr(r.time, 1, 10) d, COUNT(*), SUM(r.errors), SUM(r.warnings),
                   SUM(r.job_action = 'rejected')
            FROM runs r{w} GROUP BY d ORDER BY d""", a).fetchall()
    return [{"day": r[0], "runs": r[1], "errors": r[2] or 0, "warnings": r[3] or 0, "rejected": r[4] or 0}
            for r in rows]


def violations(con: sqlite3.Connection, f: Filters, rules: list[str] | None = None,
               severities: list[str] | None = None, limit: int = 5000) -> list[dict]:
    w, a = f.where()
    extra, args = ["COALESCE(v.shadow, 0) = 0"], list(a)
    if rules:
        extra.append(f"v.rule_id IN ({','.join('?' * len(rules))})")
        args += rules
    if severities:
        extra.append(f"v.severity IN ({','.join('?' * len(severities))})")
        args += severities
    if extra:
        w = (w + " AND " if w else " WHERE ") + " AND ".join(extra)
    rows = con.execute(
        f"""SELECT r.time, v.job_id, r.task_id, r.task_name, r.assignee, r.round, v.frame, v.severity,
                   v.rule_id, v.label, v.shape_uid, v.points, v.message, v.source
            FROM violations v JOIN runs r ON r.id = v.run_id{w}
            ORDER BY r.time DESC, v.job_id, v.frame LIMIT ?""", args + [limit]).fetchall()
    keys = ["time", "job_id", "task_id", "task_name", "assignee", "round", "frame", "severity",
            "rule_id", "label", "shape_uid", "points", "message", "source"]
    return [dict(zip(keys, r)) for r in rows]


def options(con: sqlite3.Connection) -> dict:
    q = lambda sql: [r[0] for r in con.execute(sql)]  # noqa: E731
    return {
        "projects": q("SELECT DISTINCT COALESCE(project_name, '(không có project)') FROM runs ORDER BY 1"),
        "assignees": q("SELECT DISTINCT COALESCE(assignee, '(chưa gán)') FROM runs ORDER BY 1"),
        "tasks": con.execute("SELECT DISTINCT task_id, task_name FROM runs ORDER BY task_id").fetchall(),
        "rules": q("SELECT DISTINCT rule_id FROM violations ORDER BY 1"),
    }
