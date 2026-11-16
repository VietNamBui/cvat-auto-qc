import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from service import app as svc


def payload(state="completed", stage="annotation", sender="annotator1", changes=None, event="update:job"):
    changes = changes if changes is not None else {"state": {"from": "in progress", "to": state}}
    return {
        "event": event,
        "webhook_id": 1,
        "job": {"id": 34, "state": state, "stage": stage},
        "sender": {"username": sender},
        "changes": changes,
        # CVAT: before_update holds the same (dirty) fields as changes
        "before_update": {k: v["from"] for k, v in changes.items()},
    }


@pytest.mark.parametrize("p, expected", [
    (payload(), True),
    (payload(sender="qc_bot"), False),                     # loop guard
    (payload(stage="validation"), False),                  # reviewer finished
    (payload(state="rejected"), False),
    (payload(changes={"assignee": {"from": None, "to": 3}}), False),  # other field changed
    (payload(changes={"state": {"from": "completed", "to": "completed"}}), False),
    (payload(event="create:job"), False),
])
def test_should_run(p, expected):
    assert svc.should_run(p, "qc_bot")[0] is expected


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(svc, "SECRET", "s3cret")
    monkeypatch.setattr(svc, "PAYLOAD_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(svc, "AUTO_RUN", True)   # the webhook tests describe the automatic mode
    monkeypatch.setattr(svc, "process_job", lambda job_id, manual=False: calls.append(job_id))
    c = TestClient(svc.app)
    c.calls = calls
    return c


def signed(body: bytes, secret="s3cret"):
    return {"X-Signature-256": "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest(),
            "Content-Type": "application/json"}


def test_webhook_accepts_signed_submission(client):
    body = json.dumps(payload()).encode()
    r = client.post("/webhook", content=body, headers=signed(body))
    assert r.status_code == 200 and r.json()["accepted"] is True
    assert client.calls == [34]


def test_webhook_rejects_bad_signature(client):
    body = json.dumps(payload()).encode()
    r = client.post("/webhook", content=body, headers=signed(body, "wrong"))
    assert r.status_code == 401 and client.calls == []


def test_webhook_ignores_bot_event(client):
    body = json.dumps(payload(sender="qc_bot")).encode()
    r = client.post("/webhook", content=body, headers=signed(body))
    assert r.json()["accepted"] is False and client.calls == []


def test_status_endpoint(client, monkeypatch):
    from service.status import StatusBoard

    board = StatusBoard()
    monkeypatch.setattr(svc, "board", board)
    monkeypatch.setattr("service.status._latest_runs", lambda ids: {})
    monkeypatch.setattr("service.status._run_counts", lambda ids: {34: 2})
    board.set(34, "running")
    body = json.dumps(payload()).encode()
    client.post("/webhook", content=body, headers=signed(body))  # queues job 34 again
    r = client.get("/qc-api/status", params={"jobs": "34,99,abc"}).json()
    assert r["jobs"]["34"]["status"] == "queued"
    assert r["jobs"]["34"]["runs"] == 2  # two finished runs; the badge shows "lần 3"
    assert "99" not in r["jobs"]


def test_run_counts_from_storage(tmp_path, monkeypatch):
    from qc import storage
    from service import status

    db = tmp_path / "qc.sqlite"
    monkeypatch.setattr(storage, "DB_PATH", db)
    monkeypatch.setattr(storage.connect, "__defaults__", (db,))
    for t in ("2026-11-07T10:00:00+07:00", "2026-11-07T11:00:00+07:00"):
        storage.save_run({"time": t, "job_id": 5, "summary": {}, "violations": [], "write": None}, path=db)
    assert status._run_counts([5, 6]) == {5: 2}
    assert status.StatusBoard().get_many([5])[5]["runs"] == 2


def test_badge_script_served(client):
    r = client.get("/qc-api/static/qc-status.js")
    assert r.status_code == 200 and "qc-badge" in r.text
    assert r.headers["cache-control"] == "no-cache"  # browsers must pick up new versions
    assert client.get("/qc-api/status", params={"jobs": "1"}).headers["cache-control"] == "no-store"


def test_ping(client):
    body = json.dumps({"event": "ping", "webhook_id": 1}).encode()
    assert client.post("/webhook", content=body, headers=signed(body)).json()["event"] == "ping"
