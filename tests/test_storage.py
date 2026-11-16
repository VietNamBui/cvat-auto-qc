"""Storage + dashboard queries on a temporary SQLite database."""

from dashboard import queries as q
from qc import storage


def record(job, errors, warnings, action, time, assignee="ann1", rules=("OUT_OF_IMAGE",)):
    return {
        "time": time, "job_id": job, "task_id": 10, "task_name": "T10", "project_id": 7,
        "project_name": "DMS", "assignee": assignee, "rules": "r.yaml", "frames": 3, "objects": 4,
        "summary": {"errors": errors, "warnings": warnings, "rule_errors": 0},
        "violations": [
            {"job_id": job, "frame": 0, "rule_id": r, "severity": "error", "message": "m",
             "label": "face", "shape_uid": "s1", "point_names": ["11"], "source": "base"}
            for r in rules for _ in range(errors)
        ],
        "write": {"job_action": action, "created": errors},
    }


def test_rounds_and_queries(tmp_path):
    db = tmp_path / "qc.sqlite"
    storage.save_run(record(1, 2, 0, "rejected", "2026-11-06T10:00:00"), path=db)
    storage.save_run(record(1, 0, 1, "validation", "2026-11-06T11:00:00", rules=()), path=db)
    storage.save_run(record(2, 1, 0, "rejected", "2026-11-07T09:00:00", assignee="ann2"), path=db)

    con = storage.connect(db)
    rounds = [r[0] for r in con.execute("SELECT round FROM runs ORDER BY id")]
    assert rounds == [1, 2, 1]

    latest = q.Filters(latest_only=True)
    k = q.kpis(con, latest)
    assert (k.jobs, k.runs, k.errors, k.passed_jobs) == (2, 2, 1, 1)
    assert k.avg_rounds == 1.5

    hist = q.Filters(latest_only=False)
    assert q.kpis(con, hist).rejected_runs == 2
    assert {r["rule_id"]: r["violations"] for r in q.by_rule(con, hist)} == {"OUT_OF_IMAGE": 3}

    jobs = {j["job_id"]: j for j in q.by_job(con, hist)}
    assert jobs[1]["rounds"] == 2 and jobs[1]["times_rejected"] == 1 and jobs[1]["job_action"] == "validation"

    assert [d["day"] for d in q.by_day(con, hist)] == ["2026-11-06", "2026-11-07"]
    assert len(q.violations(con, q.Filters(latest_only=False, job_id=2))) == 1
    assert [a["assignee"] for a in q.by_assignee(con, hist)] == ["ann1", "ann2"]


def test_import_json_dir_is_idempotent(tmp_path):
    import json

    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "job_5_20261106_100000.json").write_text(json.dumps(record(5, 1, 0, "rejected", "2026-11-06T10:00:00")))
    db = tmp_path / "qc.sqlite"
    assert storage.import_json_dir(runs, db) == 1
    assert storage.import_json_dir(runs, db) == 0
