"""Rule groups: scope matching, which rules run, safe edits, API permissions, service wiring."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dashboard.auth import Viewer
from qc import groups, rule_store

REPO_RULES = Path(__file__).parent.parent / "rules"


@pytest.fixture
def rules(tmp_path, monkeypatch):
    for p in REPO_RULES.glob("*.yaml"):
        if p.name != groups.GROUPS_FILE:
            shutil.copy2(p, tmp_path / p.name)
    monkeypatch.setattr(rule_store, "RULES_DIR", tmp_path)
    d = groups.create("Chung", {"all": True}, ["OUT_OF_IMAGE", "BOX_TOO_SMALL"], "t", 0, tmp_path)
    d = groups.create("Face", {"projects": [8]}, ["DMS_001_EYEBROW_ORDER", "DMS_002_EYEBROW_SIDE_SWAP"], "t", d["rev"], tmp_path)
    return tmp_path


def ids(rules_):
    return [r.id for r in rules_]


@pytest.mark.parametrize("scope, job, expected", [
    ({"all": True}, (1, 2, 3), True),
    ({"projects": [8]}, (8, 55, 89), True),
    ({"tasks": [55]}, (8, 55, 89), True),
    ({"jobs": [89]}, (8, 55, 89), True),
    ({"projects": [9], "tasks": [56], "jobs": [90]}, (8, 55, 89), False),
    ({}, (8, 55, 89), False),                       # nothing selected: never runs
    ({"projects": [8]}, (None, 54, 77), False),      # task without project
])
def test_scope(scope, job, expected):
    assert groups.in_scope(groups._scope(scope), *job) is expected


def test_job_runs_union_of_switched_on_rules_of_matching_groups(rules):
    got, matched = groups.rules_for_job(8, 55, 89, rules)
    assert [g["name"] for g in matched] == ["Chung", "Face"]
    assert set(ids(got)) == {"OUT_OF_IMAGE", "BOX_TOO_SMALL", "DMS_001_EYEBROW_ORDER", "DMS_002_EYEBROW_SIDE_SWAP"}
    assert all(r.enabled for r in got)
    assert set(ids(groups.rules_for_job(7, 52, 86, rules)[0])) == {"OUT_OF_IMAGE", "BOX_TOO_SMALL"}

    d = groups.load(rules)
    d = groups.set_rule("g2", "DMS_001_EYEBROW_ORDER", False, "t", d["rev"], rules)
    assert "DMS_001_EYEBROW_ORDER" not in ids(groups.rules_for_job(8, 55, 89, rules)[0])
    d = groups.update("g1", "t", d["rev"], enabled=False, rules_dir=rules)
    # group "Chung" off -> its rules do not run; only DMS-002 (still on in "Face") is left
    assert ids(groups.rules_for_job(8, 55, 89, rules)[0]) == ["DMS_002_EYEBROW_SIDE_SWAP"]


def test_rule_switched_on_in_one_group_runs_even_if_off_in_another(rules):
    d = groups.load(rules)
    d = groups.add_rules("g2", ["OUT_OF_IMAGE"], "t", d["rev"], enabled=False, rules_dir=rules)
    assert "OUT_OF_IMAGE" in ids(groups.rules_for_job(8, 55, 89, rules)[0])


def test_edits_are_validated_versioned_and_logged(rules):
    d = groups.load(rules)
    with pytest.raises(groups.GroupError) as e:
        groups.set_rule("g1", "OUT_OF_IMAGE", False, "t", d["rev"] - 1, rules)   # stale page
    assert e.value.status == 409
    with pytest.raises(groups.GroupError, match="không có trong thư viện"):
        groups.add_rules("g1", ["NOPE"], "t", d["rev"], rules_dir=rules)
    with pytest.raises(groups.GroupError, match="Đã có group"):
        groups.create("chung", {}, [], "t", d["rev"], rules)
    with pytest.raises(groups.GroupError, match="trống"):
        groups.create("  ", {}, [], "t", d["rev"], rules)
    assert groups.load(rules)["rev"] == d["rev"]            # failed edits wrote nothing

    d = groups.remove_rule("g1", "BOX_TOO_SMALL", "buivi", d["rev"], rules)
    assert [r["id"] for r in groups.load(rules)["groups"][0]["rules"]] == ["OUT_OF_IMAGE"]
    log = [json.loads(x) for x in (rules / "changelog.jsonl").read_text(encoding="utf-8").splitlines()]
    assert log[-1]["action"] == "group_remove_rule" and log[-1]["user"] == "buivi"
    assert any(p.name.endswith("_buivi_groups.yaml") for p in (rules / ".history").iterdir())
    d = groups.delete("g2", "t", d["rev"], rules)
    assert [g["id"] for g in groups.load(rules)["groups"]] == ["g1"]
    d = groups.create("Mới", {"jobs": [89]}, [], "t", d["rev"], rules)
    assert d["_result"] == "g3"                              # ids never reused


@pytest.fixture
def api(rules, monkeypatch):
    from service import app as svc

    who = {"v": Viewer(None)}
    monkeypatch.setattr(svc, "current_viewer", lambda request: who["v"])
    c = TestClient(svc.app)
    c.who = who
    return c


def test_api_reads_for_everyone_and_writes_for_admins_only(api):
    r = api.get("/qc-api/groups").json()
    assert [g["name"] for g in r["groups"]] == ["Chung", "Face"]
    body = {"rev": r["rev"], "enabled": False}
    assert api.patch("/qc-api/groups/g1", json=body).status_code == 401
    api.who["v"] = Viewer("annotator1", is_superuser=False)
    assert api.patch("/qc-api/groups/g1", json=body).status_code == 403
    api.who["v"] = Viewer("buivi", is_superuser=True)
    r2 = api.patch("/qc-api/groups/g1", json=body)
    assert r2.status_code == 200 and r2.json()["groups"][0]["enabled"] is False
    assert api.patch("/qc-api/groups/g1", json=body).status_code == 409     # old rev
    rev = r2.json()["rev"]
    r3 = api.post("/qc-api/groups/g1/rules", json={"rev": rev, "ids": ["DUPLICATE_BOX"]}).json()
    assert "DUPLICATE_BOX" in [x["id"] for x in r3["groups"][0]["rules"]]
    r4 = api.delete("/qc-api/groups/g1/rules/DUPLICATE_BOX", params={"rev": r3["rev"]})
    assert r4.status_code == 200
    r5 = api.post("/qc-api/groups", json={"rev": r4.json()["rev"], "name": "OMS", "scope": {"projects": [9]}})
    assert r5.status_code == 200 and r5.json()["created"] == "g3"
    assert api.get("/qc-api/me").json() == {"username": "buivi", "logged_in": True, "can_edit": True}


def test_service_skips_jobs_without_any_group(rules, monkeypatch):
    from service import app as svc

    job = SimpleNamespace(stage="annotation", state="completed", project_id=3, task_id=9, updated_date="t1")
    client = SimpleNamespace(jobs=SimpleNamespace(retrieve=lambda _id: job))

    class Conn:
        def __enter__(self):
            return client

        def __exit__(self, *a):
            return False

    d = groups.load(rules)
    groups.update("g1", "t", d["rev"], enabled=False, rules_dir=rules)   # only "Chung" covered project 3
    calls, marks = [], []
    monkeypatch.setattr(svc.adapter, "connect", lambda: Conn())
    monkeypatch.setattr(svc, "run_job", lambda *a, **k: calls.append(k))
    monkeypatch.setattr(svc.store, "mark", lambda jid, stamp: marks.append(jid))
    svc.process_job(123)
    assert calls == [] and marks == [123] and svc.board.get(123)["status"] == "skipped"

    d = groups.load(rules)
    groups.update("g1", "t", d["rev"], enabled=True, rules_dir=rules)
    monkeypatch.setattr(svc, "run_job", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop")))
    seen = {}
    monkeypatch.setattr(svc, "run_job", lambda c, jid, label, **k: seen.update(label=label, rules=k["rules"]) or (_ for _ in ()).throw(RuntimeError("stop")))
    svc.process_job(124)
    assert seen["label"] == "group: Chung" and {r.id for r in seen["rules"]} == {"OUT_OF_IMAGE", "BOX_TOO_SMALL"}
