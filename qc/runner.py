"""One QC run on a CVAT job: fetch -> rules -> (optionally) write Issues and move the job.

Shared by the CLI and the webhook service.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from qc import adapter, engine, storage
from qc.engine import QCResult
from qc.issue_writer import WriteSummary, write_results
from qc.model import JobData
from qc.rules_config import load_rules

RUNS_DIR = Path(os.getenv("QC_RUNS_DIR", "out/runs"))


@dataclass
class RunOutcome:
    job: JobData
    result: QCResult
    write: WriteSummary | None
    record_path: Path


def bot_username() -> str:
    return os.getenv("CVAT_USER", "qc_bot")


def run_job(client, job_id: int, rules_path: str, *, write: bool = False, raw: dict | None = None,
            rules: list | None = None, triggered_by: str | None = None, **write_options) -> RunOutcome:
    """``rules``: rules chosen by the rule groups; ``rules_path`` is then only a label for the record.
    ``triggered_by``: the user who started the run (kept for the dashboard)."""
    rules = rules if rules is not None else load_rules(rules_path)
    raw = raw if raw is not None else adapter.fetch_raw(client, job_id)
    job = adapter.from_raw(raw)
    result = engine.run(job, rules)
    summary = write_results(client, job, result, bot_username(), **write_options) if write else None
    return RunOutcome(job, result, summary, _save_record(job, result, summary, rules_path, triggered_by))


def _save_record(job: JobData, result: QCResult, summary: WriteSummary | None, rules_path: str,
                 triggered_by: str | None = None) -> Path:
    """Persist each run as JSON (to be replaced by SQLite storage for the dashboard)."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().astimezone()  # local time WITH offset (container TZ from docker-compose)
    path = RUNS_DIR / f"job_{job.job_id}_{ts:%Y%m%d_%H%M%S}.json"
    record = {
        "time": ts.isoformat(timespec="seconds"),
        "job_id": job.job_id,
        "task_id": job.task_id,
        "task_name": job.task_name,
        "project_id": job.project_id,
        "project_name": job.project_name,
        "assignee": job.assignee,
        "triggered_by": triggered_by,
        "rules": rules_path,
        "frames": len(job.frames),
        "objects": len(job.shapes),
        **result.to_dict(),
        "write": asdict(summary) if summary else None,
    }
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    storage.save_run(record, str(path))
    return path
