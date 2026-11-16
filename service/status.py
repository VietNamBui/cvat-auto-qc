"""Live QC status per job, shown as badges in the CVAT UI (see service/static/qc-status.js).

States: queued -> running -> done | failed. Kept in memory; when the service restarts,
"done" falls back to the latest run stored in SQLite.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone

from qc import storage


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StatusBoard:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: dict[int, dict] = {}

    def set(self, job_id: int, status: str, **info) -> None:
        with self._lock:
            self._jobs[job_id] = {"status": status, "updated": _now(), **info}

    def get(self, job_id: int) -> dict | None:
        with self._lock:
            return self._jobs.get(job_id)

    def get_many(self, job_ids: list[int]) -> dict[int, dict]:
        with self._lock:
            out = {j: dict(self._jobs[j]) for j in job_ids if j in self._jobs}
        missing = [j for j in job_ids if j not in out]
        if missing:
            out.update(_latest_runs(missing))
        # number of completed QC runs per job (the current run, if any, is not counted yet)
        for job_id, n in _run_counts(list(out)).items():
            out[job_id]["runs"] = n
        return out


def _run_counts(job_ids: list[int]) -> dict[int, int]:
    if not job_ids:
        return {}
    marks = ",".join("?" * len(job_ids))
    try:
        with storage.connect() as con:
            rows = con.execute(
                f"SELECT job_id, COUNT(*) FROM runs WHERE job_id IN ({marks}) GROUP BY job_id", job_ids
            ).fetchall()
    except Exception:
        return {}
    return {job_id: n for job_id, n in rows}


def _latest_runs(job_ids: list[int]) -> dict[int, dict]:
    marks = ",".join("?" * len(job_ids))
    try:
        with storage.connect() as con:
            rows = con.execute(
                f"""SELECT job_id, time, errors, warnings, job_action FROM runs
                    WHERE id IN (SELECT MAX(id) FROM runs WHERE job_id IN ({marks}) GROUP BY job_id)""",
                job_ids,
            ).fetchall()
    except Exception:
        return {}
    out = {}
    for job_id, time, errors, warnings, action in rows:
        # run times are written in the container's local time (UTC)
        finished = time if time and ("+" in time or time.endswith("Z")) else f"{time}+00:00"
        out[job_id] = {"status": "done", "finished": finished, "updated": finished,
                       "errors": errors, "warnings": warnings, "action": action}
    return out
