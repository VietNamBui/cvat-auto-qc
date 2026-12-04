"""QC started by hand: the "Chạy QC" dialog on the CVAT pages (my-jobs, run) and automatic QC switched off."""

import hashlib
import hmac
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dashboard.auth import Viewer
from service import app as svc
from service.status import StatusBoard


def cvat_job(job_id, stage="annotation", state="in progress", assignee=None, type_="annotation"):
    return {"id": job_id, "task_id": 50 + job_id, "task_name": f"task {job_id}", "project_id": 8,
            "project_name": "DMS", "stage": stage, "state": state, "type": type_, "frame_count": 10,
            "assignee": {"username": assignee} if assignee else None}


JOBS = {1: cvat_job(1, assignee="ann"), 2: cvat_job(2, state="completed"),
        3: cvat_job(3, stage="validation"), 4: cvat_job(4, type_="ground_truth")}


@pytest.fixture
def api(monkeypatch):
    who = {"v": Viewer("ann")}
    visible = {"ids": set(JOBS)}          # what CVAT lets this session see
    calls, asked = [], []

    def as_user(path, sid, csrf=None, **kw):
        asked.append(path)
        if path.startswith("/api/jobs?"):
            rows = [JOBS[i] for i in sorted(visible["ids"], reverse=True)]
            return {"count": len(rows), "results": rows}
        return JOBS.get(int(path.rsplit("/", 1)[1])) if int(path.rsplit("/", 1)[1]) in visible["ids"] else None

    board = StatusBoard()
    monkeypatch.setattr(svc, "board", board)
    monkeypatch.setattr("service.status._latest_runs", lambda ids: {})
    monkeypatch.setattr("service.status._run_counts", lambda ids: {})
    monkeypatch.setattr(svc, "current_viewer", lambda request: who["v"])
    monkeypatch.setattr(svc, "cvat_get_as_user", as_user)
    monkeypatch.setattr(svc, "process_job", lambda job_id, manual=False: calls.append((job_id, manual)))
    c = TestClient(svc.app)
    c.cookies.set("sessionid", "abc")
    return SimpleNamespace(c=c, who=who, visible=visible, calls=calls, asked=asked, board=board)


def test_my_jobs_lists_what_cvat_shows_the_user(api):
    api.board.set(2, "done", errors=3, warnings=1)
    d = api.c.get("/qc-api/my-jobs").json()
    assert d["username"] == "ann" and [j["id"] for j in d["jobs"]] == [4, 3, 2, 1]     # newest first
    by_id = {j["id"]: j for j in d["jobs"]}
    assert by_id[1]["assignee"] == "ann" and by_id[1]["task"] == "task 1" and by_id[1]["project"] == "DMS"
    assert by_id[1]["blocked"] is None and by_id[2]["blocked"] is None                 # any state of annotation
    assert "validation" in by_id[3]["blocked"] and "ground truth" in by_id[4]["blocked"]
    assert by_id[2]["qc"]["status"] == "done" and by_id[2]["qc"]["errors"] == 3 and by_id[1]["qc"] is None
    assert "type=annotation" in api.asked[0]


def test_my_jobs_reads_every_page(api, monkeypatch):
    """CVAT caps page_size: older jobs (e.g. job 93 behind #393, #293) sit on later pages."""
    ids = list(range(250, 0, -1))
    pages = []

    def paged(path, sid, csrf=None, **kw):
        page = int(path.split("page=")[1].split("&")[0])
        pages.append(page)
        rows = [cvat_job(i) for i in ids[(page - 1) * 100: page * 100]]
        return {"count": len(ids), "results": rows, "next": "x" if page * 100 < len(ids) else None}

    monkeypatch.setattr(svc, "cvat_get_as_user", paged)
    d = api.c.get("/qc-api/my-jobs").json()
    assert pages == [1, 2, 3] and len(d["jobs"]) == 250 and d["more"] == 0
    assert 93 in {j["id"] for j in d["jobs"]}


def test_my_jobs_keeps_what_it_read_when_a_later_page_fails(api, monkeypatch):
    def flaky(path, sid, csrf=None, **kw):
        if "page=1&" in path:
            return {"count": 150, "results": [cvat_job(i) for i in range(150, 50, -1)], "next": "x"}
        return None

    monkeypatch.setattr(svc, "cvat_get_as_user", flaky)
    d = api.c.get("/qc-api/my-jobs").json()
    assert len(d["jobs"]) == 100 and d["more"] == 50


def test_my_jobs_needs_a_cvat_login(api):
    api.who["v"] = Viewer(None)
    assert api.c.get("/qc-api/my-jobs").status_code == 401
    assert api.c.post("/qc-api/run", json={"jobs": [1]}).status_code == 401 and api.calls == []


def test_run_starts_the_chosen_jobs_and_explains_the_others(api):
    api.visible["ids"] = {1, 2, 3}                       # job 9 does not exist / is not visible
    api.board.set(2, "running")
    r = api.c.post("/qc-api/run", json={"jobs": [1, 1, 2, 3, 9]}).json()
    assert r["queued"] == [1]
    reasons = {x["id"]: x["reason"] for x in r["refused"]}
    assert set(reasons) == {2, 3, 9}
    assert "đang được QC" in reasons[2] and "validation" in reasons[3] and "không có quyền" in reasons[9]
    assert api.calls == [(1, True)]                      # manual run, started once
    assert api.board.get(1)["status"] == "queued" and api.board.get(1)["by"] == "ann"


def test_run_limits(api, monkeypatch):
    assert api.c.post("/qc-api/run", json={"jobs": []}).status_code == 400
    monkeypatch.setattr(svc, "MAX_RUN_JOBS", 2)
    assert api.c.post("/qc-api/run", json={"jobs": [1, 2, 3]}).status_code == 400 and api.calls == []


def test_submitting_a_job_no_longer_starts_qc(api, monkeypatch):
    monkeypatch.setattr(svc, "SECRET", "s3cret")
    monkeypatch.setattr(svc, "_save_payload", lambda payload: None)
    assert svc.AUTO_RUN is False                         # default: QC is started by people
    body = json.dumps({"event": "update:job", "sender": {"username": "ann"},
                       "job": {"id": 1, "stage": "annotation", "state": "completed"},
                       "before_update": {"state": "in progress"}}).encode()
    sig = "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    r = api.c.post("/webhook", content=body, headers={"X-Signature-256": sig, "Content-Type": "application/json"})
    assert r.status_code == 200 and r.json()["accepted"] is False and "đang tắt" in r.json()["reason"]
    assert api.calls == [] and api.board.get(1) is None
    assert api.c.get("/qc-api/status", params={"jobs": "1"}).json()["auto"] is False


def test_manual_run_accepts_any_state_but_only_the_annotation_stage(monkeypatch):
    """process_job(manual=True): no 'must be completed' check; other stages are skipped with a reason."""
    board = StatusBoard()
    ran = []

    class FakeClient:
        def __init__(self, stage, state):
            self.jobs = SimpleNamespace(retrieve=lambda job_id: SimpleNamespace(
                stage=stage, state=state, project_id=8, task_id=55, updated_date="t"))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_run_job(client, job_id, label, **kw):
        ran.append(job_id)
        return SimpleNamespace(result=SimpleNamespace(errors=[1], warnings=[], rule_errors=[]),
                               write=SimpleNamespace(job_action="rejected", created=1, resolved_old=0),
                               record_path="x")

    monkeypatch.setattr(svc, "board", board)
    monkeypatch.setattr(svc, "store", SimpleNamespace(mark=lambda *a: None))
    monkeypatch.setattr(svc.groups, "exists", lambda: False)
    monkeypatch.setattr(svc, "run_job", fake_run_job)

    monkeypatch.setattr(svc.adapter, "connect", lambda: FakeClient("annotation", "in progress"))
    svc.process_job(1, manual=True)
    assert ran == [1] and board.get(1)["status"] == "done" and board.get(1)["errors"] == 1

    svc.process_job(2)                                     # automatic path: not submitted -> nothing
    assert ran == [1]

    monkeypatch.setattr(svc.adapter, "connect", lambda: FakeClient("validation", "new"))
    svc.process_job(3, manual=True)
    assert ran == [1] and board.get(3)["status"] == "skipped" and "validation" in board.get(3)["message"]


def test_page_script_has_the_run_dialog(api):
    js = api.c.get("/qc-api/static/qc-status.js").text
    assert "qc-fab" in js and "/qc-api/my-jobs" in js and "/qc-api/run" in js and "Tiến hành QC Auto" in js
    # one-click QC of the open job, from its annotation workspace
    assert "qc-job-btn" in js and "QC job này" in js and "cvat-annotation-header-save-button" in js
