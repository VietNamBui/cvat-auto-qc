"""False-alarm tickets: an annotator reports that an [AUTO-QC] error is wrong, devs answer and close.

Stored next to the QC results (out/qc.sqlite):

  tickets          one ticket per (reported Issue, rule): who, when, where (project/task/job/frame),
                   the Issue text as the annotator saw it, the QC detail, the reason, status
  ticket_messages  conversation between the annotator (role "annotator") and devs (role "dev");
                   the reason is the first message, closing/reopening adds a "system" message

Only plain data access lives here; who may do what is decided by the service (service/app.py).
"""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from pathlib import Path

from qc import storage
from qc.rules_config import RULE_ID_RE

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created      TEXT NOT NULL,
    updated      TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'open',      -- open | closed
    reporter     TEXT NOT NULL,
    job_id       INTEGER NOT NULL,
    task_id      INTEGER,
    task_name    TEXT,
    project_id   INTEGER,
    project_name TEXT,
    frame        INTEGER,
    rule_id      TEXT NOT NULL,
    rule_desc    TEXT,
    severity     TEXT,
    issue_id     INTEGER,
    issue_text   TEXT,
    detail       TEXT,                              -- QC finding(s) of this rule on that frame
    reason       TEXT NOT NULL,
    resolution   TEXT,                              -- fixed | not_a_bug | other (when closed)
    closed_by    TEXT,
    closed_at    TEXT
);
CREATE INDEX IF NOT EXISTS ix_ticket_rule ON tickets(rule_id);
CREATE INDEX IF NOT EXISTS ix_ticket_reporter ON tickets(reporter);
CREATE TABLE IF NOT EXISTS ticket_messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id  INTEGER NOT NULL REFERENCES tickets(id) ON DELETE CASCADE,
    time       TEXT NOT NULL,
    author     TEXT NOT NULL,
    role       TEXT NOT NULL,                       -- annotator | dev | system
    body       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_msg_ticket ON ticket_messages(ticket_id);
"""

RESOLUTIONS = {
    "fixed": "Rule báo sai: dev đã sửa rule",
    "not_a_bug": "Rule báo đúng: annotation cần sửa",
    "other": "Khác",
}
REASON_MAX = 2000


class TicketError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    con = storage.connect(path or storage.DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def rules_in_issue(text: str) -> list[str]:
    """Rule ids written by the bot in the Issue ("  • Luật: EYE_OCC, DUPLICATE_BOX")."""
    for line in (text or "").splitlines():
        m = re.match(r"^\s*•?\s*Luật:\s*(.+)$", line)
        if m:
            return [r for r in (x.strip() for x in m.group(1).split(",")) if RULE_ID_RE.match(r)]
    return []


# --------------------------------------------------------------------------- writes

def create(con: sqlite3.Connection, *, reporter: str, job: dict, issue: dict, rules: list[dict],
           reason: str) -> list[int]:
    """One ticket per rule. Re-reporting the same Issue/rule while a ticket is open adds the
    reason to that ticket instead of opening a duplicate. Returns the ticket ids."""
    reason = (reason or "").strip()
    if not reason:
        raise TicketError("Hãy ghi lý do vì sao bạn thấy lỗi này không đúng")
    if len(reason) > REASON_MAX:
        raise TicketError(f"Lý do dài quá {REASON_MAX} ký tự")
    if not rules:
        raise TicketError("Hãy chọn ít nhất một rule bị báo sai")
    ids, t = [], now()
    for r in rules:
        old = con.execute(
            "SELECT id FROM tickets WHERE reporter=? AND job_id=? AND issue_id IS ? AND rule_id=? AND status='open'",
            (reporter, job["id"], issue.get("id"), r["id"])).fetchone()
        if old:
            add_message(con, old["id"], reporter, "annotator", reason)
            ids.append(old["id"])
            continue
        cur = con.execute(
            """INSERT INTO tickets (created, updated, status, reporter, job_id, task_id, task_name, project_id,
                   project_name, frame, rule_id, rule_desc, severity, issue_id, issue_text, detail, reason)
               VALUES (?,?,'open',?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (t, t, reporter, job["id"], job.get("task_id"), job.get("task_name"), job.get("project_id"),
             job.get("project_name"), issue.get("frame"), r["id"], r.get("desc"), r.get("severity"),
             issue.get("id"), issue.get("text"), r.get("detail"), reason))
        tid = cur.lastrowid
        con.execute("INSERT INTO ticket_messages (ticket_id, time, author, role, body) VALUES (?,?,?,?,?)",
                    (tid, t, reporter, "annotator", reason))
        ids.append(tid)
    con.commit()
    return ids


def add_message(con: sqlite3.Connection, tid: int, author: str, role: str, body: str) -> None:
    body = (body or "").strip()
    if not body:
        raise TicketError("Nội dung trả lời đang trống")
    if len(body) > REASON_MAX:
        raise TicketError(f"Nội dung dài quá {REASON_MAX} ký tự")
    t = now()
    con.execute("INSERT INTO ticket_messages (ticket_id, time, author, role, body) VALUES (?,?,?,?,?)",
                (tid, t, author, role, body))
    con.execute("UPDATE tickets SET updated=? WHERE id=?", (t, tid))
    con.commit()


def close(con: sqlite3.Connection, tid: int, user: str, resolution: str, note: str = "") -> None:
    if resolution not in RESOLUTIONS:
        raise TicketError("Hãy chọn kết quả xử lý")
    t = now()
    if note.strip():
        add_message(con, tid, user, "dev", note)
    con.execute("UPDATE tickets SET status='closed', resolution=?, closed_by=?, closed_at=?, updated=? WHERE id=?",
                (resolution, user, t, t, tid))
    con.execute("INSERT INTO ticket_messages (ticket_id, time, author, role, body) VALUES (?,?,?,?,?)",
                (tid, t, user, "system", f"Đã đóng ticket · {RESOLUTIONS[resolution]}"))
    con.commit()


def reopen(con: sqlite3.Connection, tid: int, user: str) -> None:
    t = now()
    con.execute("UPDATE tickets SET status='open', resolution=NULL, closed_by=NULL, closed_at=NULL, updated=? "
                "WHERE id=?", (t, tid))
    con.execute("INSERT INTO ticket_messages (ticket_id, time, author, role, body) VALUES (?,?,?,?,?)",
                (tid, t, user, "system", "Đã mở lại ticket"))
    con.commit()


# --------------------------------------------------------------------------- reads

_LIST = """
SELECT t.*, (SELECT COUNT(*) FROM ticket_messages m WHERE m.ticket_id = t.id AND m.role != 'system') AS messages,
       (SELECT m.role FROM ticket_messages m WHERE m.ticket_id = t.id AND m.role != 'system'
         ORDER BY m.id DESC LIMIT 1) AS last_role
FROM tickets t
"""


def get(con: sqlite3.Connection, tid: int) -> dict:
    row = con.execute(_LIST + " WHERE t.id = ?", (tid,)).fetchone()
    if row is None:
        raise TicketError(f"Không có ticket #{tid}", 404)
    out = dict(row)
    out["messages"] = [dict(m) for m in con.execute(
        "SELECT id, time, author, role, body FROM ticket_messages WHERE ticket_id=? ORDER BY id", (tid,))]
    return out


def search(con: sqlite3.Connection, *, reporter: str | None = None, status: str | None = None,
           rule_id: str | None = None) -> list[dict]:
    where, args = [], []
    if reporter is not None:
        where.append("t.reporter = ?"); args.append(reporter)  # noqa: E702
    if status in ("open", "closed"):
        where.append("t.status = ?"); args.append(status)  # noqa: E702
    if rule_id:
        where.append("t.rule_id = ?"); args.append(rule_id)  # noqa: E702
    sql = _LIST + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY t.updated DESC, t.id DESC"
    return [dict(r) for r in con.execute(sql, args)]


def by_rule(con: sqlite3.Connection) -> list[dict]:
    """Reported rules: how many tickets (open / total), reporters, last report."""
    rows = con.execute("""
        SELECT rule_id, MAX(rule_desc) AS rule_desc, MAX(severity) AS severity,
               SUM(status = 'open') AS open, COUNT(*) AS total, COUNT(DISTINCT reporter) AS reporters,
               COUNT(DISTINCT job_id) AS jobs, MAX(created) AS last_report,
               SUM(resolution = 'fixed') AS fixed, SUM(resolution = 'not_a_bug') AS not_a_bug
        FROM tickets GROUP BY rule_id ORDER BY open DESC, last_report DESC""")
    return [dict(r) for r in rows]
