"""QC service: runs QC on the jobs people choose, and serves the QC Auto pages.

Run:   python -m uvicorn service.app:app --host 0.0.0.0 --port 8000

How QC starts:
- By hand (default): the "QC Auto" button on the CVAT pages lists the user's jobs
  (GET /qc-api/my-jobs); the user ticks some and starts QC on them (POST /qc-api/run).
- Automatically, only with QC_AUTO_RUN=true: as soon as an annotator submits a job
  (CVAT webhook http://host.docker.internal:8000/webhook, event update:job, secret =
  WEBHOOK_SECRET, plus a polling watcher). Events caused by the bot itself are ignored.

Either way the request is answered at once and QC runs in a background thread.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

from dashboard.auth import Viewer, cvat_get_as_user, viewer_from_session  # noqa: E402
from qc import adapter, groups, library, rule_store, stats, storage, tickets  # noqa: E402
from qc.issue_writer import PREFIX, issue_comments  # noqa: E402
from qc.runner import bot_username, run_job  # noqa: E402
from service.status import StatusBoard  # noqa: E402
from service.watcher import JobStateStore, Watcher  # noqa: E402

RULES = os.getenv("QC_RULES", "rules/rules.yaml")
SECRET = os.getenv("WEBHOOK_SECRET", "")
PAYLOAD_DIR = Path(os.getenv("QC_PAYLOAD_DIR", "out/webhooks"))
INCLUDE_WARNINGS = os.getenv("QC_ISSUE_WARNINGS", "true").lower() == "true"
ON_PASS = os.getenv("QC_ON_PASS", "validation")  # validation | none
# QC is started by people: the "QC Auto" button on the CVAT pages (POST /qc-api/run).
# QC_AUTO_RUN=true brings back the old behaviour: QC as soon as an annotator submits a job
# (webhook + watcher).
AUTO_RUN = os.getenv("QC_AUTO_RUN", "false").lower() == "true"
# With QC_AUTO_RUN: poll the whole CVAT instance for submitted jobs (tasks without webhook).
WATCH = os.getenv("QC_WATCH", "true").lower() == "true"
MAX_RUN_JOBS = 50  # jobs one "run QC" request may start
MY_JOBS_MAX_PAGES = 50  # pages of 100 jobs read for the "run QC" picker (5000 jobs)
WATCH_INTERVAL = float(os.getenv("QC_WATCH_INTERVAL", "5"))

store = JobStateStore()
board = StatusBoard()
STATIC_DIR = Path(__file__).resolve().parent / "static"

for _stream in (sys.stdout, sys.stderr):  # Vietnamese log lines on Windows consoles/files
    try:
        _stream.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
log = logging.getLogger("auto_qc")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

@asynccontextmanager
async def lifespan(_app):
    watcher = None
    if AUTO_RUN and WATCH:
        watcher = Watcher(adapter.connect, store, process_job, WATCH_INTERVAL,
                          on_queued=lambda job_id: board.set(job_id, "queued"))
        watcher.start()
    yield
    if watcher:
        watcher.stop()


app = FastAPI(title="CVAT Auto QC", lifespan=lifespan)
_job_locks: dict[int, threading.Lock] = {}
_locks_guard = threading.Lock()


def verify_signature(body: bytes, header: str | None) -> bool:
    if not SECRET:
        return True  # no secret configured (dev only)
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(SECRET.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


def should_run(payload: dict, bot: str) -> tuple[bool, str]:
    """Decide whether this event is "an annotator just submitted the job"."""
    if payload.get("event") != "update:job":
        return False, f"event {payload.get('event')!r} bỏ qua"
    sender = (payload.get("sender") or {}).get("username")
    if sender == bot:
        return False, "thay đổi do chính bot gây ra"
    job = payload.get("job") or {}
    if job.get("stage") != "annotation":
        return False, f"stage={job.get('stage')} (chỉ chạy ở stage annotation)"
    if job.get("state") != "completed":
        return False, f"state={job.get('state')} (chỉ chạy khi completed)"
    # Newer CVAT sends "changes" ({field: {from, to}}); older only "before_update" ({field: old}).
    if "changes" in payload:
        change = (payload.get("changes") or {}).get("state")
        if change is None:
            return False, "state không phải trường vừa thay đổi"
        if change.get("from") == "completed":
            return False, "state không đổi"
    elif "state" not in (payload.get("before_update") or {}):
        return False, "state không phải trường vừa thay đổi"
    return True, "job vừa được nộp"


def _save_payload(payload: dict) -> None:
    """Keep raw payloads to inspect the real structure (depends on the CVAT version)."""
    PAYLOAD_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{datetime.now():%Y%m%d_%H%M%S_%f}_{payload.get('event', 'unknown').replace(':', '_')}.json"
    (PAYLOAD_DIR / name).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def process_job(job_id: int, manual: bool = False) -> None:
    """Run QC on one job. ``manual``: started by a person (any state of the annotation stage);
    otherwise by the webhook / watcher, only for a job that was just submitted."""
    with _locks_guard:
        lock = _job_locks.setdefault(job_id, threading.Lock())
    if not lock.acquire(blocking=False):
        log.info("job %s: QC đang chạy, bỏ qua event trùng", job_id)
        return
    started_by = (board.get(job_id) or {}).get("by")  # set by POST /qc-api/run
    try:
        with adapter.connect() as client:
            current = client.jobs.retrieve(job_id)
            if manual and current.stage != "annotation":
                board.set(job_id, "skipped", finished=board_now(),
                          message=f"Job đang ở stage {current.stage}: chỉ QC job ở stage annotation")
                return
            if not manual and (current.stage, current.state) != ("annotation", "completed"):
                log.info("job %s: không còn ở trạng thái đã nộp (%s/%s), bỏ qua",
                         job_id, current.stage, current.state)
                if (board.get(job_id) or {}).get("status") == "queued":
                    board.set(job_id, "none")
                return
            rules, label = None, RULES
            if groups.exists():
                # rule groups decide which rules run on this job (rules/groups.yaml)
                rules, matched = groups.rules_for_job(current.project_id, current.task_id, job_id)
                label = "group: " + (", ".join(g["name"] for g in matched) or "-")
                if not rules:
                    log.info("job %s: không có group rule nào (đang bật, có rule bật) áp dụng, bỏ qua QC", job_id)
                    board.set(job_id, "skipped", finished=board_now(),
                              message="Không có group rule nào đang bật áp dụng cho job này")
                    store.mark(job_id, str(current.updated_date))
                    return
            log.info("job %s: bắt đầu QC (%s, %d rule)", job_id, label, len(rules) if rules is not None else -1)
            board.set(job_id, "running")
            try:
                out = run_job(client, job_id, label, rules=rules, write=True, triggered_by=started_by,
                              include_warnings=INCLUDE_WARNINGS, on_pass=ON_PASS)
            except Exception:
                # Remember this version anyway: retry only when the job changes again.
                store.mark(job_id, str(current.updated_date))
                raise
            store.mark(job_id, str(client.jobs.retrieve(job_id).updated_date))
        w = out.write
        board.set(job_id, "done", finished=board_now(), errors=len(out.result.errors),
                  warnings=len(out.result.warnings), action=w.job_action, issues=w.created)
        log.info(
            "job %s: %d error, %d warning | đóng %d Issue cũ, tạo %d Issue | job -> %s | %s",
            job_id, len(out.result.errors), len(out.result.warnings),
            w.resolved_old, w.created, w.job_action, out.record_path,
        )
        for e in out.result.rule_errors:
            log.warning("job %s: lỗi luật %s: %s", job_id, e.rule_id, e.message.splitlines()[0])
    except Exception as e:
        board.set(job_id, "failed", finished=board_now(), message=str(e)[:200])
        log.exception("job %s: QC thất bại", job_id)
    finally:
        lock.release()


def board_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@app.get("/qc-api/status")
def qc_status(jobs: str = Query("", description="comma-separated job ids")):
    """Live QC status for the CVAT UI badges (served same-origin under localhost:8080/qc-api)."""
    ids = [int(x) for x in jobs.split(",") if x.strip().isdigit()][:200]
    return {"now": board_now(), "auto": AUTO_RUN,
            "jobs": {str(k): v for k, v in board.get_many(ids).items()}}


@app.get("/qc-api/library")
def qc_library():
    """Rules + algorithms for the "Rule & thuật toán" page (read live from the rule files)."""
    return library.build()


# --------------------------------------------------------------------------- rule groups API
# Read: anyone. Write: CVAT superusers only, identified by the CVAT session cookie the browser
# sends to this same origin (localhost:8080). Every write carries the `rev` it was based on.

_viewer_cache: dict[tuple, tuple[float, Viewer]] = {}


def current_viewer(request: Request) -> Viewer:
    sid, csrf = request.cookies.get("sessionid"), request.cookies.get("csrftoken")
    if not sid:
        return Viewer(None)
    hit = _viewer_cache.get((sid, csrf))
    if hit and time.monotonic() - hit[0] < 60:
        return hit[1]
    v = viewer_from_session(sid, csrf)
    _viewer_cache[(sid, csrf)] = (time.monotonic(), v)
    return v


def _editor(request: Request) -> str:
    v = current_viewer(request)
    if not v.logged_in:
        raise HTTPException(status_code=401, detail="Hãy đăng nhập CVAT để sửa group rule")
    if not v.can_edit_rules:
        raise HTTPException(status_code=403, detail="Chỉ admin CVAT được sửa group rule")
    return v.username or "unknown"


def _groups_call(fn, *args, **kwargs):
    try:
        return groups.public(fn(*args, **kwargs))
    except groups.GroupError as e:
        raise HTTPException(status_code=e.status, detail=str(e))


class GroupIn(BaseModel):
    rev: int
    name: str
    scope: dict = {}
    rules: list[str] = []


class GroupPatch(BaseModel):
    rev: int
    name: str | None = None
    enabled: bool | None = None
    scope: dict | None = None


class RulesIn(BaseModel):
    rev: int
    ids: list[str]
    enabled: bool = True


class RulePatch(BaseModel):
    rev: int
    enabled: bool


@app.get("/qc-api/me")
def qc_me(request: Request):
    v = current_viewer(request)
    return {"username": v.username, "logged_in": v.logged_in, "can_edit": v.can_edit_rules}


@app.get("/qc-api/groups")
def list_groups():
    return groups.public(groups.load())


@app.post("/qc-api/groups")
def create_group(body: GroupIn, request: Request):
    return _groups_call(groups.create, body.name, body.scope, body.rules, _editor(request), body.rev)


@app.patch("/qc-api/groups/{gid}")
def patch_group(gid: str, body: GroupPatch, request: Request):
    return _groups_call(groups.update, gid, _editor(request), body.rev,
                        name=body.name, enabled=body.enabled, scope=body.scope)


@app.delete("/qc-api/groups/{gid}")
def delete_group(gid: str, request: Request, rev: int = Query(...)):
    return _groups_call(groups.delete, gid, _editor(request), rev)


@app.post("/qc-api/groups/{gid}/rules")
def add_group_rules(gid: str, body: RulesIn, request: Request):
    return _groups_call(groups.add_rules, gid, body.ids, _editor(request), body.rev, enabled=body.enabled)


@app.patch("/qc-api/groups/{gid}/rules/{rid}")
def patch_group_rule(gid: str, rid: str, body: RulePatch, request: Request):
    return _groups_call(groups.set_rule, gid, rid, body.enabled, _editor(request), body.rev)


@app.delete("/qc-api/groups/{gid}/rules/{rid}")
def delete_group_rule(gid: str, rid: str, request: Request, rev: int = Query(...)):
    return _groups_call(groups.remove_rule, gid, rid, _editor(request), rev)


# --------------------------------------------------------------------------- false-alarm tickets
# Annotators report an [AUTO-QC] error they think is wrong (button in the CVAT Issue dialog);
# devs (CVAT superusers) answer and close. Identity always comes from the CVAT session.

def _logged_in(request: Request) -> Viewer:
    v = current_viewer(request)
    if not v.logged_in:
        raise HTTPException(status_code=401, detail="Hãy đăng nhập CVAT")
    return v


def _norm_text(s: str) -> str:
    return " ".join((s or "").split())


def _resolve_issue(request: Request, job_id: int, text: str) -> tuple[Viewer, dict, dict]:
    """The reporter, the job (checked with the reporter's own session) and the bot Issue they saw."""
    v = _logged_in(request)
    if not (text or "").startswith(PREFIX):
        raise HTTPException(status_code=400, detail="Chỉ báo lỗi được cho Issue của AUTO-QC")
    if cvat_get_as_user(f"/api/jobs/{int(job_id)}", request.cookies.get("sessionid"),
                        request.cookies.get("csrftoken")) is None:
        raise HTTPException(status_code=403, detail=f"Bạn không có quyền xem job #{job_id}")
    want = _norm_text(text)
    with adapter.connect() as client:
        job = client.jobs.retrieve(int(job_id))
        found = None
        for issue in job.get_issues():   # the text may be a later comment (new problems of a re-run)
            if any(_norm_text(c) == want for c in issue_comments(client, issue.id)):
                found = issue
                break
        if found is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy Issue này trong job (có thể QC vừa chạy lại)")
        task = client.tasks.retrieve(job.task_id)
        project = client.projects.retrieve(job.project_id) if job.project_id else None
    job_info = {"id": job.id, "task_id": job.task_id, "task_name": task.name, "project_id": job.project_id,
                "project_name": project.name if project else None}
    return v, job_info, {"id": found.id, "frame": found.frame, "text": text}


def _rule_infos(job_id: int, frame: int, rule_ids: list[str]) -> list[dict]:
    """Description of each rule + what QC found on that frame (latest run of the job)."""
    lib = {r["id"]: r for r in library.build()["rules"]}
    con = storage.connect()
    try:
        run = con.execute("SELECT MAX(id) FROM runs WHERE job_id = ?", (job_id,)).fetchone()[0]
        out = []
        for rid in rule_ids:
            found = [m for (m,) in con.execute(
                "SELECT message FROM violations WHERE run_id = ? AND frame = ? AND rule_id = ?", (run, frame, rid))]
            r = lib.get(rid, {})
            out.append({"id": rid, "desc": r.get("desc") or rid, "severity": r.get("sev"),
                        "detail": "; ".join(dict.fromkeys(found)) or None})
        return out
    finally:
        con.close()


class TicketContextIn(BaseModel):
    job_id: int
    text: str


class TicketIn(TicketContextIn):
    rules: list[str]
    reason: str


class MessageIn(BaseModel):
    body: str


class CloseIn(BaseModel):
    resolution: str
    note: str = ""


@app.post("/qc-api/tickets/context")
def ticket_context(body: TicketContextIn, request: Request):
    """What the "Báo lỗi" form needs: rules of this Issue and the reporter's open tickets on them."""
    v, job, issue = _resolve_issue(request, body.job_id, body.text)
    rule_ids = tickets.rules_in_issue(body.text)
    con = tickets.connect()
    try:
        mine = {r["rule_id"]: r for r in tickets.search(con, reporter=v.username, status="open")
                if r["job_id"] == job["id"] and r["issue_id"] == issue["id"]}
    finally:
        con.close()
    return {"issue_id": issue["id"], "frame": issue["frame"], "job": job, "reporter": v.username,
            "rules": [{**r, "ticket": ({"id": mine[r["id"]]["id"]} if r["id"] in mine else None)}
                      for r in _rule_infos(job["id"], issue["frame"], rule_ids)]}


@app.post("/qc-api/tickets")
def create_ticket(body: TicketIn, request: Request):
    v, job, issue = _resolve_issue(request, body.job_id, body.text)
    allowed = tickets.rules_in_issue(body.text)
    bad = [r for r in body.rules if r not in allowed]
    if bad:
        raise HTTPException(status_code=400, detail=f"Rule không có trong Issue này: {', '.join(bad)}")
    rules = _rule_infos(job["id"], issue["frame"], list(dict.fromkeys(body.rules)))
    con = tickets.connect()
    try:
        ids = tickets.create(con, reporter=v.username, job=job, issue=issue, rules=rules, reason=body.reason)
    except tickets.TicketError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    finally:
        con.close()
    log.info("ticket %s: %s báo lỗi %s (job %s, frame %s)", ids, v.username, body.rules, job["id"], issue["frame"])
    return {"ids": ids}


def _can_see(v: Viewer, t: dict) -> bool:
    return v.can_edit_rules or t["reporter"] == v.username


@app.get("/qc-api/tickets")
def list_tickets(request: Request, scope: str = "mine", status: str = "", rule: str = ""):
    v = _logged_in(request)
    if scope == "all" and not v.can_edit_rules:
        raise HTTPException(status_code=403, detail="Chỉ dev (admin CVAT) xem được mọi ticket")
    con = tickets.connect()
    try:
        rows = tickets.search(con, reporter=None if scope == "all" else v.username, status=status or None,
                              rule_id=rule or None)
        summary = tickets.by_rule(con) if scope == "all" else None
    finally:
        con.close()
    return {"tickets": rows, "by_rule": summary, "resolutions": tickets.RESOLUTIONS}


@app.get("/qc-api/tickets/counts")
def ticket_counts(request: Request):
    """Badge of the "Ticket lỗi" menu: replies waiting for this user."""
    v = current_viewer(request)
    if not v.logged_in:
        return {"mine_new": 0, "dev_waiting": 0}
    con = tickets.connect()
    try:
        mine = tickets.search(con, reporter=v.username, status="open")
        waiting = tickets.search(con, status="open") if v.can_edit_rules else []
    finally:
        con.close()
    return {"mine_new": sum(1 for t in mine if t["last_role"] == "dev"),
            "dev_waiting": sum(1 for t in waiting if t["last_role"] == "annotator")}


def _load_ticket(con, request: Request, tid: int) -> tuple[Viewer, dict]:
    v = _logged_in(request)
    try:
        t = tickets.get(con, tid)
    except tickets.TicketError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    if not _can_see(v, t):
        raise HTTPException(status_code=403, detail="Bạn không xem được ticket này")
    return v, t


@app.get("/qc-api/tickets/{tid}")
def get_ticket(tid: int, request: Request):
    con = tickets.connect()
    try:
        return _load_ticket(con, request, tid)[1] | {"resolutions": tickets.RESOLUTIONS}
    finally:
        con.close()


@app.post("/qc-api/tickets/{tid}/messages")
def reply_ticket(tid: int, body: MessageIn, request: Request):
    con = tickets.connect()
    try:
        v, t = _load_ticket(con, request, tid)
        if t["status"] != "open":
            raise HTTPException(status_code=409, detail="Ticket đã đóng. Dev có thể mở lại nếu cần trao đổi tiếp.")
        role = "annotator" if v.username == t["reporter"] else "dev"
        tickets.add_message(con, tid, v.username, role, body.body)
        return tickets.get(con, tid) | {"resolutions": tickets.RESOLUTIONS}
    except tickets.TicketError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    finally:
        con.close()


@app.post("/qc-api/tickets/{tid}/close")
def close_ticket(tid: int, body: CloseIn, request: Request):
    user = _editor(request)
    con = tickets.connect()
    try:
        _load_ticket(con, request, tid)
        tickets.close(con, tid, user, body.resolution, body.note)
        return tickets.get(con, tid) | {"resolutions": tickets.RESOLUTIONS}
    except tickets.TicketError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    finally:
        con.close()


@app.post("/qc-api/tickets/{tid}/reopen")
def reopen_ticket(tid: int, request: Request):
    user = _editor(request)
    con = tickets.connect()
    try:
        _load_ticket(con, request, tid)
        tickets.reopen(con, tid, user)
        return tickets.get(con, tid) | {"resolutions": tickets.RESOLUTIONS}
    finally:
        con.close()


_tree_cache: dict = {"t": 0.0, "data": None}


@app.get("/qc-api/cvat/tree")
def cvat_tree(refresh: bool = False):
    """CVAT projects -> tasks -> jobs, to choose the scope of a rule group (cached 30 s)."""
    if not refresh and _tree_cache["data"] and time.monotonic() - _tree_cache["t"] < 30:
        return _tree_cache["data"]
    try:
        with adapter.connect() as client:
            projects, tasks, jobs = client.projects.list(), client.tasks.list(), client.jobs.list()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Không đọc được danh sách từ CVAT: {e}")
    by_task: dict[int, list] = {}
    for j in sorted(jobs, key=lambda j: j.id):
        by_task.setdefault(j.task_id, []).append({
            "id": j.id, "stage": j.stage, "state": j.state,
            "assignee": getattr(j.assignee, "username", None) if j.assignee else None})
    task_out = lambda t: {"id": t.id, "name": t.name, "project_id": t.project_id, "jobs": by_task.get(t.id, [])}  # noqa: E731
    data = {
        "projects": [{"id": p.id, "name": p.name,
                      "tasks": [task_out(t) for t in sorted(tasks, key=lambda t: t.id) if t.project_id == p.id]}
                     for p in sorted(projects, key=lambda p: -p.id)],
        "tasks_without_project": [task_out(t) for t in sorted(tasks, key=lambda t: -t.id) if not t.project_id],
    }
    _tree_cache.update(t=time.monotonic(), data=data)
    return data


# --------------------------------------------------------------------------- dashboard
# Numbers for the Dashboard tab of the QC Auto page (qc/stats.py), for logged-in CVAT users.

def _rules_for_dashboard() -> tuple[list[dict], set[str] | None]:
    """(rules that have code, ids switched on in at least one enabled rule group)."""
    meta = [{"id": r.id, "desc": r.description or "", "sev": r.severity} for r in rule_store.read_rules()]
    if not groups.exists():
        return meta, None
    on = {r["id"] for g in groups.load()["groups"] if g["enabled"] for r in g["rules"] if r["enabled"]}
    return meta, on


@app.get("/qc-api/dashboard")
def qc_dashboard(request: Request, days: int = 0, project: str = ""):
    _logged_in(request)
    meta, on = _rules_for_dashboard()
    data = stats.build(days=days if days > 0 else None, project=project or None, rules_meta=meta, enabled_rules=on)
    # coverage: annotation jobs of CVAT that never had a QC run (QC is started by hand: easy to forget)
    try:
        tree = cvat_tree()
    except HTTPException:
        tree = None
    if tree is not None:
        done = {r[0] for r in _all_qc_job_ids()}
        todo = []
        for p in [*tree["projects"], {"name": None, "tasks": tree["tasks_without_project"]}]:
            if project and (p["name"] or stats.NO_PROJECT) != project:
                continue
            for t in p["tasks"]:
                todo += [{"id": j["id"], "task_id": t["id"], "task": t["name"], "project": p["name"], "state": j["state"]}
                         for j in t["jobs"] if j["stage"] == "annotation" and j["id"] not in done]
        total = sum(1 for p in [*tree["projects"], {"name": None, "tasks": tree["tasks_without_project"]}]
                    if not project or (p["name"] or stats.NO_PROJECT) == project
                    for t in p["tasks"] for j in t["jobs"] if j["stage"] == "annotation")
        data["coverage"] = {"total": total, "never": len(todo), "jobs": sorted(todo, key=lambda j: -j["id"])[:100]}
    else:
        data["coverage"] = None
    return data


def _all_qc_job_ids() -> list[tuple]:
    with storage.connect(storage.DB_PATH) as con:
        return con.execute("SELECT DISTINCT job_id FROM runs WHERE job_id IS NOT NULL").fetchall()


@app.get("/qc-api/dashboard/jobs/{job_id}")
def qc_dashboard_job(job_id: int, request: Request):
    _logged_in(request)
    data = stats.job_detail(job_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} chưa có lần QC nào")
    return data


# --------------------------------------------------------------------------- run QC by hand
# The "QC Auto" button on the CVAT pages: the user ticks jobs and starts QC on them.
# "Their" jobs are the jobs CVAT shows them: the list is read from CVAT with the *browser's*
# session (annotators see the jobs they work on, admins see every job), and a job can only be
# started if that same session can open it.

def _not_runnable(job: dict) -> str | None:
    """Why QC cannot be started on this CVAT job, or None."""
    if job.get("type") not in (None, "annotation"):
        return "Job ground truth: không QC"
    if job.get("stage") != "annotation":
        return f"Job đang ở stage {job.get('stage')}: chỉ QC job ở stage annotation"
    return None


def _assignee(job: dict) -> str | None:
    return (job.get("assignee") or {}).get("username")


@app.get("/qc-api/my-jobs")
def my_jobs(request: Request):
    """Jobs the viewer can see in CVAT (newest first), with the last QC status of each."""
    v = _logged_in(request)
    sid, csrf = request.cookies.get("sessionid"), request.cookies.get("csrftoken")
    # CVAT caps page_size, so follow the pages until there is no "next" (bounded, in case of a huge
    # instance); a page that fails after the first keeps what was read and reports the rest as "more".
    rows: list[dict] = []
    total = 0
    for page in range(1, MY_JOBS_MAX_PAGES + 1):
        data = cvat_get_as_user(f"/api/jobs?page_size=100&page={page}&sort=-id&type=annotation",
                                sid, csrf, timeout=15)
        if data is None:
            if page == 1:
                raise HTTPException(status_code=502, detail="Không đọc được danh sách job từ CVAT")
            break
        rows.extend(data.get("results") or [])
        total = int(data.get("count") or 0)
        if not data.get("next") or len(rows) >= total:
            break
    qc = board.get_many([j["id"] for j in rows])
    jobs = [{
        "id": j["id"], "task_id": j.get("task_id"), "task": j.get("task_name"),
        "project_id": j.get("project_id"), "project": j.get("project_name"),
        "stage": j.get("stage"), "state": j.get("state"), "assignee": _assignee(j),
        "frames": j.get("frame_count"), "blocked": _not_runnable(j), "qc": qc.get(j["id"]),
    } for j in rows]
    return {"username": v.username, "jobs": jobs, "more": max(0, total - len(rows))}


class RunIn(BaseModel):
    jobs: list[int]


@app.post("/qc-api/run")
def run_qc(body: RunIn, request: Request, background: BackgroundTasks):
    """Start QC on the chosen jobs (in the background, one after the other)."""
    v = _logged_in(request)
    ids = list(dict.fromkeys(body.jobs))
    if not ids:
        raise HTTPException(status_code=400, detail="Chưa chọn job nào")
    if len(ids) > MAX_RUN_JOBS:
        raise HTTPException(status_code=400, detail=f"Mỗi lần chỉ chạy tối đa {MAX_RUN_JOBS} job")
    sid, csrf = request.cookies.get("sessionid"), request.cookies.get("csrftoken")
    queued, refused = [], []
    for job_id in ids:
        job = cvat_get_as_user(f"/api/jobs/{job_id}", sid, csrf)
        if not job:
            reason = "Không tìm thấy job, hoặc bạn không có quyền xem job này"
        elif (board.get(job_id) or {}).get("status") in ("queued", "running"):
            reason = "Job này đang được QC"
        else:
            reason = _not_runnable(job)
        if reason:
            refused.append({"id": job_id, "reason": reason})
            continue
        board.set(job_id, "queued", by=v.username)
        background.add_task(process_job, job_id, True)
        queued.append(job_id)
    log.info("%s yêu cầu QC: chạy %s, từ chối %s", v.username, queued, [r["id"] for r in refused])
    return {"queued": queued, "refused": refused}


app.mount("/qc-api/static", StaticFiles(directory=STATIC_DIR), name="qc-static")


@app.middleware("http")
async def no_stale_qc_assets(request: Request, call_next):
    """The badge script URL never changes (it is injected into CVAT's index.html), so tell
    browsers to revalidate it on every page load (cheap: ETag -> 304) instead of keeping
    an outdated copy; status answers must never be cached at all.

    QC pages are shown in a frame inside CVAT, whose page is cross-origin isolated (COEP):
    a framed document must declare COEP itself and allow same-origin embedding."""
    response = await call_next(request)
    path = request.url.path
    if path.startswith("/qc-api/static/"):
        response.headers["Cache-Control"] = "no-cache"
        if path.endswith(".html"):
            response.headers["Cross-Origin-Embedder-Policy"] = "credentialless"
            response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    elif path.startswith("/qc-api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/health")
def health():
    return {"status": "ok", "rules": RULES, "bot": bot_username(), "signed": bool(SECRET),
            "watch": WATCH, "watch_interval": WATCH_INTERVAL}


@app.post("/webhook")
async def webhook(request: Request, background: BackgroundTasks):
    body = await request.body()
    if not verify_signature(body, request.headers.get("X-Signature-256")):
        log.warning("chữ ký webhook không hợp lệ")
        raise HTTPException(status_code=401, detail="invalid signature")
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="invalid json")
    _save_payload(payload)

    if payload.get("event") == "ping":
        log.info("ping từ webhook %s", payload.get("webhook_id"))
        return {"ok": True, "event": "ping"}

    job_id = (payload.get("job") or {}).get("id")
    if not AUTO_RUN:
        return {"accepted": False, "job_id": job_id,
                "reason": "QC tự động đang tắt: chạy QC bằng nút QC Auto trên CVAT"}
    run, reason = should_run(payload, bot_username())
    log.info("event %s job %s: %s", payload.get("event"), job_id, reason)
    if run and job_id is not None:
        board.set(int(job_id), "queued")
        background.add_task(process_job, int(job_id))
    return {"accepted": run, "reason": reason, "job_id": job_id}
