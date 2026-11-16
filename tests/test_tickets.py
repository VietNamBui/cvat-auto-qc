"""False-alarm tickets: data layer, who may do what, reporting from a CVAT Issue."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dashboard.auth import Viewer
from qc import storage, tickets

ISSUE_TEXT = """[AUTO-QC] 2 vấn đề trên face_landmark

1. ⛔ Mắt trái có trạng thái che lẫn lộn
   Chi tiết: Cụm điểm có trạng thái occluded lẫn lộn: 2/8 điểm occluded
   Cách sửa: đánh occluded cho cả 8 điểm mắt trái

2. ⚠️ Vị trí các vùng trên mặt bất thường
   Chi tiết: 13 phải ở phía trên 33

Tham khảo:
  • Luật: DMS_008_EYE_CONTOUR, DMS_011_EYE_PLACEMENT
  • Guideline: Guideline 2.A"""


def test_rules_in_issue():
    assert tickets.rules_in_issue(ISSUE_TEXT) == ["DMS_008_EYE_CONTOUR", "DMS_011_EYE_PLACEMENT"]
    assert tickets.rules_in_issue("[AUTO-QC] x\n\nTham khảo:\n  • Luật: OUT_OF_IMAGE") == ["OUT_OF_IMAGE"]
    assert tickets.rules_in_issue("no rules here") == []


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "qc.sqlite")
    con = tickets.connect()
    yield con
    con.close()


JOB = {"id": 89, "task_id": 55, "task_name": "DMS", "project_id": 8, "project_name": "Face"}
ISSUE = {"id": 501, "frame": 3, "text": ISSUE_TEXT}


def test_create_dedupe_thread_close_reopen(db):
    rules = [{"id": "DMS_008_EYE_CONTOUR", "desc": "Mắt trái", "severity": "error", "detail": "2/8"}]
    with pytest.raises(tickets.TicketError, match="lý do"):
        tickets.create(db, reporter="ann1", job=JOB, issue=ISSUE, rules=rules, reason="  ")
    [tid] = tickets.create(db, reporter="ann1", job=JOB, issue=ISSUE, rules=rules, reason="Mắt bị kính che thật")
    # reporting the same Issue/rule again while open: same ticket, reason added to the thread
    assert tickets.create(db, reporter="ann1", job=JOB, issue=ISSUE, rules=rules, reason="Bổ sung") == [tid]
    tickets.add_message(db, tid, "buivi", "dev", "Đã xem, đang kiểm tra")
    t = tickets.get(db, tid)
    assert (t["status"], t["frame"], t["project_name"], t["last_role"]) == ("open", 3, "Face", "dev")
    assert [m["role"] for m in t["messages"]] == ["annotator", "annotator", "dev"]
    tickets.close(db, tid, "buivi", "fixed", "Đã sửa ngưỡng")
    t = tickets.get(db, tid)
    assert t["status"] == "closed" and t["resolution"] == "fixed" and t["messages"][-1]["role"] == "system"
    summary = tickets.by_rule(db)[0]
    assert {k: summary[k] for k in ("rule_id", "open", "total", "fixed")} == {
        "rule_id": "DMS_008_EYE_CONTOUR", "open": 0, "total": 1, "fixed": 1}
    tickets.reopen(db, tid, "buivi")
    assert tickets.get(db, tid)["status"] == "open"
    assert [x["id"] for x in tickets.search(db, reporter="ann1")] == [tid]
    assert tickets.search(db, reporter="someone-else") == []


# ------------------------------------------------------------------- API

class FakeCvat:
    """qc_bot view of CVAT: job 89 has one AUTO-QC Issue on frame 3."""

    def __init__(self):
        issue = SimpleNamespace(id=501, frame=3)
        job = SimpleNamespace(id=89, task_id=55, project_id=8, get_issues=lambda: [issue])
        self.jobs = SimpleNamespace(retrieve=lambda jid: job)
        self.tasks = SimpleNamespace(retrieve=lambda tid: SimpleNamespace(name="DMS - drowsy driver"))
        self.projects = SimpleNamespace(retrieve=lambda pid: SimpleNamespace(name="DMS - Face landmark 50 điểm"))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def api(db, monkeypatch):
    from service import app as svc

    who = {"v": Viewer(None)}
    access = {"jobs": {89}}
    monkeypatch.setattr(svc, "current_viewer", lambda request: who["v"])
    monkeypatch.setattr(svc, "cvat_get_as_user",
                        lambda path, sid, csrf: {} if int(path.rstrip("/").split("/")[-1]) in access["jobs"] else None)
    monkeypatch.setattr(svc.adapter, "connect", lambda: FakeCvat())
    monkeypatch.setattr(svc, "issue_comments", lambda client, iid: ["[AUTO-QC] 🔁 Vẫn còn ...", ISSUE_TEXT])
    c = TestClient(svc.app)
    c.who, c.access = who, access
    return c


def test_report_from_cvat_issue_and_conversation(api):
    body = {"job_id": 89, "text": ISSUE_TEXT}
    assert api.post("/qc-api/tickets/context", json=body).status_code == 401           # not logged in
    api.who["v"] = Viewer("ann1")
    ctx = api.post("/qc-api/tickets/context", json=body).json()
    assert ctx["frame"] == 3 and [r["id"] for r in ctx["rules"]] == ["DMS_008_EYE_CONTOUR", "DMS_011_EYE_PLACEMENT"]
    assert ctx["rules"][0]["desc"] and ctx["rules"][0]["ticket"] is None

    bad = api.post("/qc-api/tickets", json=body | {"rules": ["OUT_OF_IMAGE"], "reason": "x"})
    assert bad.status_code == 400                                                      # rule not in this Issue
    r = api.post("/qc-api/tickets", json=body | {"rules": ["DMS_008_EYE_CONTOUR"], "reason": "Kính che mắt"})
    tid = r.json()["ids"][0]
    assert api.post("/qc-api/tickets/context", json=body).json()["rules"][0]["ticket"] == {"id": tid}

    t = api.get(f"/qc-api/tickets/{tid}").json()
    assert (t["reporter"], t["job_id"], t["task_name"], t["frame"]) == ("ann1", 89, "DMS - drowsy driver", 3)

    # another annotator: cannot see it; cannot report on a job they cannot access
    api.who["v"] = Viewer("ann2")
    assert api.get(f"/qc-api/tickets/{tid}").status_code == 403
    assert api.get("/qc-api/tickets", params={"scope": "all"}).status_code == 403
    api.access["jobs"] = set()
    assert api.post("/qc-api/tickets/context", json=body).status_code == 403

    # dev answers and closes; the annotator then sees the reply and cannot write to a closed ticket
    api.who["v"] = Viewer("buivi", is_superuser=True)
    assert api.get("/qc-api/tickets/counts").json()["dev_waiting"] == 1
    all_ = api.get("/qc-api/tickets", params={"scope": "all"}).json()
    assert all_["by_rule"][0]["rule_id"] == "DMS_008_EYE_CONTOUR" and all_["by_rule"][0]["open"] == 1
    api.post(f"/qc-api/tickets/{tid}/messages", json={"body": "Đúng là rule sai khi đeo kính"})
    api.who["v"] = Viewer("ann1")
    assert api.get("/qc-api/tickets/counts").json()["mine_new"] == 1
    assert api.post(f"/qc-api/tickets/{tid}/close", json={"resolution": "fixed"}).status_code == 403
    api.who["v"] = Viewer("buivi", is_superuser=True)
    closed = api.post(f"/qc-api/tickets/{tid}/close", json={"resolution": "fixed", "note": "Đã thêm điều kiện kính"})
    assert closed.json()["status"] == "closed"
    api.who["v"] = Viewer("ann1")
    assert api.post(f"/qc-api/tickets/{tid}/messages", json={"body": "cảm ơn"}).status_code == 409
    mine = api.get("/qc-api/tickets").json()["tickets"]
    assert [x["id"] for x in mine] == [tid] and mine[0]["status"] == "closed"
