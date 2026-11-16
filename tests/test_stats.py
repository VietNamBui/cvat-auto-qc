"""Dashboard numbers (qc/stats.py) and their API."""

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from dashboard.auth import Viewer
from qc import stats, storage

NOW = datetime(2026, 11, 13, 12, 0, tzinfo=timezone.utc)


def viol(rule, frame, uid="s1", severity="error"):
    return {"rule_id": rule, "frame": frame, "shape_uid": uid, "severity": severity, "message": f"{rule}@{frame}",
            "label": "phone", "point_names": []}


def run(db, job, day, violations, frames=10, project="DMS", ran=None, crashed=None, by=None):
    errors = sum(1 for v in violations if v["severity"] == "error")
    record = {
        "time": f"2026-11-{day:02d}T08:00:00+00:00", "job_id": job, "task_id": 50 + job, "task_name": f"task {job}",
        "project_id": 8 if project else None, "project_name": project, "frames": frames, "objects": 5,
        "summary": {"errors": errors, "warnings": len(violations) - errors, "rule_errors": len(crashed or [])},
        "violations": [{**v, "job_id": job} for v in violations],
        "write": {"job_action": "rejected" if errors else "none", "created": len(violations)},
        "triggered_by": by,
    }
    if ran is not None:
        record.update(rules_run=ran, rules_not_applicable=[], rule_errors=crashed or [])
    return storage.save_run(record, path=db)


@pytest.fixture
def db(tmp_path):
    db = tmp_path / "qc.sqlite"
    # job 1: 3 mistakes -> 1 left (+1 new) -> clean
    run(db, 1, 10, [viol("A", 1), viol("A", 2), viol("B", 1)])
    run(db, 1, 11, [viol("A", 1), viol("C", 4, severity="warning")], ran=["A", "B", "C"], by="ann")
    run(db, 1, 12, [], ran=["A", "B", "C"], crashed=[{"rule_id": "E", "message": "boom"}], by="ann")
    # job 2: clean at once; job 3 (no project): still has an error, 100 frames
    run(db, 2, 12, [], ran=["A", "B", "C"])
    run(db, 3, 12, [viol("A", 7)], frames=100, project=None, ran=["A", "B", "C"])
    return db


META = [{"id": i, "desc": f"rule {i}", "sev": "error"} for i in "ABCDEF"]


def test_overview_numbers(db):
    d = stats.build(rules_meta=META, enabled_rules={"A", "B", "C", "D", "E"}, now=NOW, path=db)
    k = d["kpis"]
    assert (k["runs"], k["jobs"]) == (5, 3)
    assert k["first_pass"] == {"clean": 1, "total": 3}                      # only job 2
    assert k["to_clean"] == {"avg": 2.0, "clean": 2, "open": 1}             # job 1 at run 3, job 2 at run 1
    assert k["density"] == {"now": round(1 * 100 / 120, 1), "first": round(4 * 100 / 120, 1)}
    assert [(t["day"], t["runs"], t["errors"]) for t in d["trend"]] == [
        ("2026-11-10", 1, 3), ("2026-11-11", 1, 1), ("2026-11-12", 3, 1)]
    assert d["projects"] == ["DMS", stats.NO_PROJECT]
    jobs = {j["job_id"]: j for j in d["jobs"]}
    assert d["jobs"][0]["job_id"] == 3                                      # jobs with errors first
    assert jobs[1]["runs"] == 3 and jobs[1]["first_errors"] == 3 and jobs[1]["clean"] and jobs[1]["clean_at"] == 3
    assert jobs[1]["series"] == [3, 1, 0] and jobs[1]["by"] == "ann"
    assert not jobs[3]["clean"] and jobs[3]["density"] == 1.0


def test_filters(db):
    assert stats.build(project="DMS", now=NOW, path=db)["kpis"]["jobs"] == 2
    assert stats.build(project=stats.NO_PROJECT, now=NOW, path=db)["job_ids"] == [3]
    d = stats.build(days=2, now=NOW, path=db)                               # only the runs of 12/11
    assert d["kpis"]["runs"] == 3 and len(d["trend"]) == 1
    assert d["kpis"]["first_pass"] == {"clean": 1, "total": 3}              # still the job's real first run


def test_rule_health(db):
    d = stats.build(rules_meta=META, enabled_rules={"A", "B", "C", "D", "E"}, now=NOW, path=db)
    r = {x["id"]: x for x in d["rules"]}
    # A: frames 1 and 2 of job 1 + frame 7 of job 3. Frame 1 was reported twice: one finding.
    assert (r["A"]["findings"], r["A"]["jobs"]) == (3, 2) and r["A"]["share"] == round(2 / 3, 3)
    assert r["A"]["flags"] == []                                            # 2 jobs: below the minimum to call it noisy
    assert r["B"]["findings"] == 1 and r["C"]["findings"] == 1
    assert r["D"]["flags"] == ["idle"]                                      # on, but no recorded run reached it
    assert r["E"]["flags"] == ["crash", "idle"] and r["E"]["crashes"] == 1 and r["E"]["crash_message"] == "boom"
    assert r["F"]["flags"] == ["off"]                                       # not in any enabled group
    assert r["A"]["ran"] == 4 and d["limits"]["known_runs"] == 4
    assert d["rules"][0]["id"] == "E"                                       # broken rules first


def test_noisy_rule(tmp_path):
    db = tmp_path / "q.sqlite"
    for job in (1, 2, 3):
        run(db, job, 12, [viol("A", 1)], ran=["A", "B"])
    run(db, 4, 12, [], ran=["A", "B"])
    r = {x["id"]: x for x in stats.build(rules_meta=META[:2], enabled_rules={"A", "B"}, now=NOW, path=db)["rules"]}
    assert r["A"]["flags"] == ["noisy"] and r["A"]["share"] == 0.75
    assert r["B"]["flags"] == ["silent"] and r["B"]["ran"] == 4             # ran 4 times, never fired


def test_job_history(db):
    d = stats.job_detail(1, path=db)
    assert [(x["n"], x["total"], x["new"], x["repeated"], x["fixed"]) for x in d["rounds"]] == [
        (1, 3, 3, 0, 0), (2, 2, 1, 1, 2), (3, 0, 0, 0, 2)]
    assert d["rounds"][1]["by"] == "ann" and d["latest"] == [] and d["heat"] is None
    assert stats.job_detail(99, path=db) is None


def test_job_latest_run_and_heatmap(tmp_path):
    db = tmp_path / "q.sqlite"
    run(db, 5, 11, [viol("A", 3)])
    run(db, 5, 12, [viol("A", 3), viol("A", 3, uid="s2"), viol("B", 9, severity="warning")])
    d = stats.job_detail(5, path=db)
    assert d["still"] == 1                                                  # A@3 on s1 survived a run
    assert [(v["frame"], v["rule_id"], v["runs"]) for v in d["latest"]] == [(3, "A", 2), (3, "A", 1), (9, "B", 1)]
    assert d["heat"]["rules"] == ["A", "B"] and d["heat"]["cols"] == [{"from": 3, "to": 3}, {"from": 9, "to": 9}]
    assert d["heat"]["cells"] == [{"r": 0, "c": 0, "n": 2}, {"r": 1, "c": 1, "n": 1}]


def test_many_frames_are_grouped_in_the_heatmap(tmp_path):
    db = tmp_path / "q.sqlite"
    run(db, 6, 12, [viol("A", f) for f in range(0, 400, 4)], frames=400)    # 100 frames with a finding
    h = stats.job_detail(6, path=db)["heat"]
    assert len(h["cols"]) <= stats.MAX_HEAT_COLUMNS and h["cols"][0]["from"] == 0 and h["cols"][-1]["to"] == 396
    assert sum(c["n"] for c in h["cells"]) == 100


def test_old_databases_get_the_new_columns(tmp_path):
    import sqlite3

    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, time TEXT NOT NULL, job_id INTEGER, "
                "task_id INTEGER, task_name TEXT, project_id INTEGER, project_name TEXT, assignee TEXT, rules TEXT, "
                "frames INTEGER, objects INTEGER, errors INTEGER, warnings INTEGER, rule_errors INTEGER, "
                "job_action TEXT, issues_created INTEGER, round INTEGER, record_path TEXT)")
    con.execute("INSERT INTO runs (time, job_id, frames, errors, warnings) VALUES ('2026-11-06T22:28:44', 9, 3, 2, 0)")
    con.commit()
    con.close()
    d = stats.build(now=NOW, path=db)                                       # naive time = UTC, no rule_status
    assert d["kpis"]["jobs"] == 1 and d["limits"]["known_runs"] == 0 and d["jobs"][0]["by"] is None


def test_api_needs_login_and_adds_coverage(db, monkeypatch):
    from service import app as svc

    who = {"v": Viewer(None)}
    monkeypatch.setattr(storage, "DB_PATH", db)
    monkeypatch.setattr(svc, "current_viewer", lambda request: who["v"])
    tree = {"projects": [{"id": 8, "name": "DMS", "tasks": [{"id": 51, "name": "task 1", "jobs": [
                {"id": 1, "stage": "annotation", "state": "completed"},
                {"id": 7, "stage": "annotation", "state": "new"},
                {"id": 8, "stage": "validation", "state": "new"}]}]}],
            "tasks_without_project": [{"id": 53, "name": "loose", "jobs": [{"id": 3, "stage": "annotation", "state": "new"},
                                                                          {"id": 9, "stage": "annotation", "state": "new"}]}]}
    monkeypatch.setattr(svc, "cvat_tree", lambda: tree)
    c = TestClient(svc.app)
    assert c.get("/qc-api/dashboard").status_code == 401 and c.get("/qc-api/dashboard/jobs/1").status_code == 401
    who["v"] = Viewer("ann")
    d = c.get("/qc-api/dashboard").json()
    assert d["kpis"]["jobs"] == 3 and {r["id"] for r in d["rules"]} >= {"A", "BOX_TOO_SMALL"}
    assert d["coverage"]["total"] == 4 and d["coverage"]["never"] == 2      # jobs 7 and 9 never had QC
    assert [j["id"] for j in d["coverage"]["jobs"]] == [9, 7]
    assert c.get("/qc-api/dashboard", params={"project": "DMS"}).json()["coverage"] == {
        "total": 2, "never": 1, "jobs": [{"id": 7, "task_id": 51, "task": "task 1", "project": "DMS", "state": "new"}]}
    assert c.get("/qc-api/dashboard/jobs/1").json()["rounds"][0]["total"] == 3
    assert c.get("/qc-api/dashboard/jobs/999").status_code == 404
    page = c.get("/qc-api/static/qc-auto.html").text                        # the tab is part of the QC Auto page
    assert 'id="page-dashboard"' in page and "/qc-api/dashboard" in page and "<iframe" not in page
