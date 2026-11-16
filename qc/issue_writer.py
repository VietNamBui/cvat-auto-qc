"""Write QC results back to CVAT: Issues on the right frame/position, then move the job.

One Issue per problem (one rule on one object on one frame). Each violation has a stable code
(rule + hash of rule, frame, object, points), written in the Issue ("Mã lỗi: ..."), so a new
run is compared with the Issues still open from the previous runs:

  same problems still there   -> the Issue stays open, comment "🔁 Vẫn còn ..."
  some fixed / some new        -> the Issue stays open, comment listing what changed (+ new codes)
  nothing left                 -> comment "✅ Đã sửa ..." then the Issue is resolved
  problems not seen before     -> a new Issue, unless the same problem (same code, same frame) was
                                  closed earlier BY THE BOT ("✅ Đã sửa"): that Issue is reopened,
                                  comment "🔁 Xuất hiện lại" (one history per problem)

Only open Issues owned by the bot and starting with PREFIX are touched (never human Issues).
Issues written before the codes existed are matched by frame + rule ids, then get their codes.
Then: errors -> job state "rejected"; no errors -> stage "validation" unless on_pass="none".
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from cvat_sdk.api_client import models

from qc.engine import QCResult
from qc.model import JobData, Violation

PREFIX = "[AUTO-QC]"
FRAME_LEVEL_BOX = 60.0  # px, Issue box for violations without a position
MIN_BOX = 8.0  # px, minimum Issue box size so it is clickable


CODES_LABEL = "Mã lỗi"
_CODES_RE = re.compile(r"^\s*•?\s*" + CODES_LABEL + r":\s*(.+)$")
_RULES_RE = re.compile(r"^\s*•?\s*Luật:\s*(.+)$")


@dataclass
class WriteSummary:
    resolved_old: int = 0      # Issues resolved: their problems are gone (or no longer matched)
    created: int = 0
    kept: int = 0              # still open, same problems ("Vẫn còn")
    updated: int = 0           # still open, some problems fixed and / or new ones added
    reopened: int = 0          # closed by the bot earlier, the same problem is back
    truncated: int = 0  # violation groups not written because of max_issues
    job_action: str = "none"  # rejected | validation | none
    issue_ids: list[int] = field(default_factory=list)   # bot Issues open after this run


def violation_code(v: Violation) -> str:
    """Stable code of one problem: same rule, frame, object and points -> same code."""
    key = f"{v.rule_id}|{v.frame}|{v.shape_uid or ''}|{','.join(sorted(v.point_names))}"
    return f"{v.rule_id}#{hashlib.sha1(key.encode()).hexdigest()[:8]}"


OBJECT_PREFIX = "obj:"
_OBJECT_RE = re.compile(OBJECT_PREFIX + r"([0-9a-f]{8})")


def object_code(frame: int | None, uid: str | None, rule_id: str | None = None) -> str:
    """Code of what an Issue is about: one problem = one rule on one object on one frame. Written next
    to the problem codes so that a problem whose details change (other points suspected after a
    partial fix) stays on the same Issue instead of being closed as fixed and opened again."""
    key = f"{frame}|{uid or ''}" + (f"|{rule_id}" if rule_id else "")
    return OBJECT_PREFIX + hashlib.sha1(key.encode()).hexdigest()[:8]


def _rule_of(code: str) -> str:
    return code.split("#", 1)[0]


def _comment_rows(client, issue_id: int) -> list:
    """Every comment of an Issue (id, message, ...), oldest first."""
    page, _ = client.api_client.comments_api.list(issue_id=issue_id, page_size=500, sort="id")
    return list(page.results)


def _comments(client, issue_id: int) -> list[str]:
    return [c.message for c in _comment_rows(client, issue_id)]


def issue_comments(client, issue_id: int) -> list[str]:
    return _comments(client, issue_id)


@dataclass
class BotIssue:
    """An open bot Issue of the job, with what it currently reports."""

    id: int
    frame: int
    codes: set[str]          # from the latest "Mã lỗi" line; empty for Issues written before codes
    rules: set[str]          # from the "Luật" lines and the codes (match when the codes changed)
    obj: str | None = None   # object code (Issues written before it existed: None)
    head_id: int | None = None   # first comment: what CVAT shows on the Issue label / tooltip
    head: str = ""


def _parse(comments: list[str]) -> tuple[set[str], set[str], str | None]:
    codes: set[str] = set()
    rules: set[str] = set()
    obj = None
    for text in comments:
        for line in text.splitlines():
            m = _CODES_RE.match(line)
            if m:
                codes = {c for c in re.split(r"[\s,]+", m.group(1)) if "#" in c}   # the latest line wins
                rules |= {_rule_of(c) for c in codes}
                o = _OBJECT_RE.search(m.group(1))
                obj = OBJECT_PREFIX + o.group(1) if o else obj
            m = _RULES_RE.match(line)
            if m:
                rules |= {r.strip() for r in m.group(1).split(",") if r.strip()}
    return codes, rules, obj


FIXED_MARK = PREFIX + " ✅"


def bot_issues(client, job_id: int, bot_username: str) -> tuple[list[BotIssue], list[BotIssue]]:
    """Issues of this job owned by the bot and starting with PREFIX (never human Issues):
    (open ones, ones the bot itself closed as fixed and that carry codes: they may be reopened).
    An Issue resolved by a person is left alone."""
    open_, closed = [], []
    for issue in client.jobs.retrieve(job_id).get_issues():
        owner = issue.owner.username if issue.owner else None
        if owner != bot_username:
            continue
        rows = _comment_rows(client, issue.id)
        comments = [c.message for c in rows]
        if not comments or not comments[0].startswith(PREFIX):
            continue
        codes, rules, obj = _parse(comments)
        found = BotIssue(issue.id, issue.frame, codes, rules, obj, getattr(rows[0], "id", None), comments[0])
        if not issue.resolved:
            open_.append(found)
        elif codes and comments[-1].startswith(FIXED_MARK):
            closed.append(found)
    return open_, closed


def open_bot_issues(client, job_id: int, bot_username: str) -> list[BotIssue]:
    return bot_issues(client, job_id, bot_username)[0]


@dataclass
class SyncPlan:
    keep: list[tuple[BotIssue, list[Violation]]] = field(default_factory=list)      # same problems
    # (issue, violations, codes fixed, violations new, codes moved to an Issue of their own)
    update: list[tuple[BotIssue, list[Violation], list[str], list[Violation], list[str]]] = field(default_factory=list)
    resolve: list[BotIssue] = field(default_factory=list)
    reopen: list[tuple[BotIssue, list[Violation], list[str], list[Violation]]] = field(default_factory=list)
    create: list[tuple[tuple, list[Violation]]] = field(default_factory=list)


def _score(issue: BotIssue, key: tuple, vs: list[Violation], codes: set[str]) -> tuple | None:
    """How well an Issue matches a group of this run (one rule on one object on one frame), best
    first: shared codes (exactly the same problem), then the same rule on the same object (the
    problem is still there but its details changed, e.g. other points suspected after a partial
    fix), then the same rule only for Issues that do not record what they are about (older Issues)."""
    if key[0] != issue.frame:
        return None
    shared = len(issue.codes & codes)
    same_obj = issue.obj is not None and issue.obj == object_code(key[0], key[1], key[2])
    rules = len(issue.rules & {v.rule_id for v in vs})
    if shared or same_obj or (rules and issue.obj is None):
        return shared, same_obj, rules
    return None


def plan_sync(old: list[BotIssue], groups: dict[tuple, list[Violation]],
              closed: list[BotIssue] | None = None) -> SyncPlan:
    """Pair each open Issue with the group of this run that has the same problems (see _score).
    update entries carry (issue, all violations of the group, codes no longer found, violations
    with codes not in the Issue); the message tells "changed" apart from "fixed" + "new"."""
    plan = SyncPlan()
    codes = {key: {violation_code(v) for v in vs} for key, vs in groups.items()}
    every = set().union(*codes.values()) if codes else set()     # an Issue's problem may now have its own Issue
    pairs = []
    for issue in old:
        for key, vs in groups.items():
            score = _score(issue, key, vs, codes[key])
            if score:
                pairs.append((score, issue.id, key, issue))
    used_issues, used_groups = set(), set()
    for score, _, key, issue in sorted(pairs, key=lambda p: (tuple(-x for x in p[0]), p[1])):
        if issue.id in used_issues or key in used_groups:
            continue
        used_issues.add(issue.id)
        used_groups.add(key)
        vs = groups[key]
        if issue.codes and issue.codes == codes[key]:
            plan.keep.append((issue, vs))
        else:
            gone = issue.codes - codes[key]
            fixed, moved = sorted(gone - every), sorted(gone & every)   # moved: still found, on another Issue
            # an Issue written before codes existed: its problems are the same ones, not new ones
            new = [v for v in vs if violation_code(v) not in issue.codes] if issue.codes else []
            plan.update.append((issue, vs, fixed, new, moved))
    plan.resolve = [i for i in old if i.id not in used_issues]
    # a problem the bot closed earlier comes back (same frame, shared code): reopen that Issue
    reopened = set()
    for key, vs in groups.items():
        if key in used_groups:
            continue
        scored = [(s, i.id, i) for i in closed or [] if i.id not in reopened
                  for s in [_score(i, key, vs, codes[key])] if s and (s[0] or s[1])]   # never on the rule alone
        if not scored:
            continue
        best = max(scored, key=lambda t: (t[0], t[1]))[2]
        reopened.add(best.id)
        used_groups.add(key)
        plan.reopen.append((best, vs, sorted(best.codes - codes[key]),
                            [v for v in vs if violation_code(v) not in best.codes]))
    plan.create = [(key, vs) for key, vs in groups.items() if key not in used_groups]
    return plan


def _issue_box(vs: list[Violation], job: JobData, frame: int) -> list[float]:
    info = job.frames.get(frame)
    w = float(info.width) if info and info.width else None
    h = float(info.height) if info and info.height else None
    boxes = [v.position for v in vs if v.position and all(math.isfinite(x) for x in v.position)]
    if boxes:
        x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    else:
        x1, y1, x2, y2 = 0.0, 0.0, FRAME_LEVEL_BOX, FRAME_LEVEL_BOX
    if x2 - x1 < MIN_BOX:
        cx = (x1 + x2) / 2
        x1, x2 = cx - MIN_BOX / 2, cx + MIN_BOX / 2
    if y2 - y1 < MIN_BOX:
        cy = (y1 + y2) / 2
        y1, y2 = cy - MIN_BOX / 2, cy + MIN_BOX / 2
    if w and h:  # keep the Issue inside the image
        x1, x2 = max(0.0, min(x1, w - 1)), max(1.0, min(x2, w))
        y1, y2 = max(0.0, min(y1, h - 1)), max(1.0, min(y2, h))
    return [x1, y1, x2, y2]


def dashboard_link(job_id: int | None) -> str | None:
    """Link to this job on the Dashboard tab of the QC Auto page (QC_DASHBOARD_URL = address of
    the page, e.g. http://localhost:8080/qc-api/static/qc-auto.html)."""
    base = os.getenv("QC_DASHBOARD_URL", "").rstrip("/")
    return f"{base}#dashboard/job-{job_id}" if base and job_id is not None else None


ICON = {"error": "⛔", "warning": "⚠️"}  # ⛔ must fix · ⚠️ check again


BULLET = "  • "


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _detail(v: Violation) -> str:
    pts = f" (điểm {', '.join(v.point_names)})" if v.point_names and len(v.point_names) <= 6 else ""
    return f"{v.message}{pts}"


def _references(vs: list[Violation]) -> list[str]:
    """Rule ids, guideline references and the dashboard link: for whoever needs to look it up."""
    lines = ["Tham khảo:", BULLET + "Luật: " + ", ".join(dict.fromkeys(v.rule_id for v in vs))]
    guideline = [v.source for v in vs if v.source and v.source.startswith("Guideline")]
    if guideline:
        lines.append(BULLET + "Guideline: " + "; ".join(dict.fromkeys(guideline)))
    link = dashboard_link(vs[0].job_id)
    if link:
        lines.append(BULLET + "Xem tổng hợp: " + link)
    return lines


def _codes_line(vs: list[Violation]) -> str:
    return (BULLET + CODES_LABEL + ": " + " ".join(sorted({violation_code(v) for v in vs})) +
            " · đối tượng " + object_code(vs[0].frame, vs[0].shape_uid, vs[0].rule_id))


def _when() -> str:
    return datetime.now().astimezone().strftime("%H:%M %d/%m/%Y")


def _still_message(vs: list[Violation]) -> str:
    n = len(vs)
    return (f"{PREFIX} 🔁 Vẫn còn ở lần QC {_when()}: " + (f"{n} vấn đề" if n > 1 else "vấn đề") +
            " ở trên chưa được sửa.")


def _listing(vs: list[Violation]) -> list[str]:
    lines = []
    for i, v in enumerate(sorted(vs, key=lambda v: (v.severity != "error", v.rule_id)), 1):
        lines.append(f"{i}. {ICON.get(v.severity, '')} {v.title or v.rule_id}")
        lines.append(f"   Chi tiết: {_detail(v)}")
        if v.hint:
            lines.append(f"   Cách sửa: {_cap(v.hint)}")
    return lines + [""]


def _changed_message(vs: list[Violation], fixed: list[str], new: list[Violation], moved: list[str] = ()) -> str:
    """A rule whose old code is gone but which still reports this object (other points, other
    numbers) is "changed": still there, not "fixed" + "new". `moved`: problems of an Issue written
    when one Issue held several problems; they are still found, now on an Issue of their own."""
    changed_rules = {_rule_of(c) for c in fixed} & {v.rule_id for v in new}
    changed = [v for v in new if v.rule_id in changed_rules]
    fixed = [c for c in fixed if _rule_of(c) not in changed_rules]
    new = [v for v in new if v.rule_id not in changed_rules]
    still = len(vs) - len(new) - len(changed)
    head = [f"đã sửa {len(fixed)}"] if fixed else []
    head += [f"tách {len(moved)}"] if moved else []
    head += [f"thay đổi {len(changed)}"] if changed else []
    head += [f"còn {still}"] if still else []
    head += [f"mới {len(new)}"] if new else []
    lines = [f"{PREFIX} 🔁 Lần QC {_when()}: " + ", ".join(head) + " vấn đề", ""]
    if fixed:
        lines += ["Đã sửa:"] + [BULLET + f"{_rule_of(code)} (mã {code})" for code in fixed] + [""]
    if moved:
        lines += ["Tách sang Issue riêng (mỗi vấn đề một Issue, vẫn chưa sửa):"] + \
                 [BULLET + f"{_rule_of(code)} (mã {code})" for code in moved] + [""]
    if changed:
        lines += ["Vẫn còn nhưng đã thay đổi (chi tiết hiện tại):"] + _listing(changed)
    if new:
        lines += ["Vấn đề mới:"] + _listing(new)
    lines += ["Tham khảo:"]
    if new or changed:
        lines.append(BULLET + "Luật: " + ", ".join(dict.fromkeys(v.rule_id for v in changed + new)))
    lines.append(_codes_line(vs))
    return "\n".join(lines)


def _reopened_message(vs: list[Violation], fixed: list[str], new: list[Violation]) -> str:
    """The problem closed earlier is found again: same layout as a change, with its own head line."""
    body = _changed_message(vs, fixed, new).split("\n", 1)[1]
    n = len(vs)
    return (f"{PREFIX} 🔁 Xuất hiện lại ở lần QC {_when()}: " + (f"{n} vấn đề" if n > 1 else "vấn đề") +
            " ở trên được QC tìm thấy lại, Issue được mở lại.\n" + body)


def _fixed_message() -> str:
    return f"{PREFIX} ✅ Đã sửa ở lần QC {_when()}: QC không còn thấy vấn đề này."


def _issue_message(vs: list[Violation]) -> str:
    """Annotator-facing text: what is wrong, how to fix it, then the technical references.

    Plain text with sections, bullets and indentation (CVAT shows comments as plain text and
    keeps line breaks). The first line is what CVAT shows on the collapsed Issue, so it names
    the problem. The CVAT page script (qc-status.js) re-renders this layout as rich HTML.
    """
    vs = sorted(vs, key=lambda v: (v.severity != "error", v.rule_id))
    label = next((v.label for v in vs if v.label), None)
    if len(vs) == 1:
        v = vs[0]
        lines = [f"{PREFIX} {ICON.get(v.severity, '')} {v.title or v.rule_id}", ""]
        if v.hint:
            lines += ["Cách sửa:", BULLET + _cap(v.hint), ""]
        lines += ["Chi tiết:", BULLET + _cap(_detail(v))]
        if label:
            lines.append(BULLET + f"Object: {label}")
        lines.append("")
    else:
        # one line per problem right under the head line: the CVAT tooltip shows only the first
        # lines of the Issue, so every problem must be named there, details come after
        lines = [f"{PREFIX} {len(vs)} vấn đề" + (f" trên {label}" if label else "")]
        lines += [BULLET + f"{ICON.get(v.severity, '')} {v.title or v.rule_id}" +
                  (f" (điểm {', '.join(v.point_names)})" if v.point_names and len(v.point_names) <= 6 else "")
                  for v in vs]
        lines.append("")
        for i, v in enumerate(vs, 1):
            lines.append(f"{i}. {ICON.get(v.severity, '')} {v.title or v.rule_id}")
            lines.append(f"   Chi tiết: {_detail(v)}")
            if v.hint:
                lines.append(f"   Cách sửa: {_cap(v.hint)}")
            lines.append("")
    lines += _references(vs)
    lines.append(_codes_line(vs))
    return "\n".join(lines)


def group_violations(result: QCResult, include_warnings: bool = True) -> dict[tuple, list[Violation]]:
    groups: dict[tuple, list[Violation]] = defaultdict(list)
    for v in result.violations:
        if v.severity == "warning" and not include_warnings:
            continue
        if v.frame is None:
            continue
        groups[(v.frame, v.shape_uid or "", v.rule_id)].append(v)     # one Issue per problem
    # errors first, then by frame
    return dict(sorted(groups.items(), key=lambda kv: (all(v.severity != "error" for v in kv[1]), kv[0][0])))


def write_results(
    client,
    job: JobData,
    result: QCResult,
    bot_username: str,
    *,
    include_warnings: bool = True,
    max_issues: int = 200,
    on_pass: str = "validation",  # "validation" | "none"
    move_job: bool = True,
) -> WriteSummary:
    assert job.job_id is not None
    summary = WriteSummary()
    api = client.api_client

    def comment(issue_id: int, text: str) -> None:
        api.comments_api.create(models.CommentWriteRequest(issue=issue_id, message=text))

    def refresh(issue: BotIssue, vs: list[Violation]) -> None:
        """The first comment is what CVAT shows on the Issue (label, tooltip): keep it equal to the
        problems found now, and the Issue box around them. What changed stays in the later comments."""
        text = _issue_message(vs)
        if issue.head_id is None or issue.head == text:
            return
        api.comments_api.partial_update(
            issue.head_id, patched_comment_write_request=models.PatchedCommentWriteRequest(message=text))
        api.issues_api.partial_update(
            issue.id, patched_issue_write_request=models.PatchedIssueWriteRequest(
                position=_issue_box(vs, job, issue.frame)))

    groups = group_violations(result, include_warnings)
    open_, closed = bot_issues(client, job.job_id, bot_username)
    plan = plan_sync(open_, groups, closed)

    for issue, vs in plan.keep:
        refresh(issue, vs)
        comment(issue.id, _still_message(vs))
        summary.kept += 1
        summary.issue_ids.append(issue.id)
    for issue, vs, fixed, new, moved in plan.update:
        refresh(issue, vs)
        comment(issue.id, _changed_message(vs, fixed, new, moved))
        summary.updated += 1
        summary.issue_ids.append(issue.id)
    for issue in plan.resolve:
        comment(issue.id, _fixed_message())
        api.issues_api.partial_update(
            issue.id, patched_issue_write_request=models.PatchedIssueWriteRequest(resolved=True))
        summary.resolved_old += 1
    for issue, vs, fixed, new in plan.reopen:
        api.issues_api.partial_update(
            issue.id, patched_issue_write_request=models.PatchedIssueWriteRequest(resolved=False))
        refresh(issue, vs)
        comment(issue.id, _reopened_message(vs, fixed, new))
        summary.reopened += 1
        summary.issue_ids.append(issue.id)

    items = plan.create
    summary.truncated = max(0, len(items) - max_issues)
    for (frame, _uid, _rule), vs in items[:max_issues]:
        issue = api.issues_api.create(
            models.IssueWriteRequest(
                frame=frame, position=_issue_box(vs, job, frame), job=job.job_id, message=_issue_message(vs)
            )
        )[0]
        summary.created += 1
        summary.issue_ids.append(issue.id)

    if summary.truncated and items:
        first_frame = items[0][0][0]
        client.api_client.issues_api.create(
            models.IssueWriteRequest(
                frame=first_frame, position=_issue_box([], job, first_frame), job=job.job_id,
                message=f"{PREFIX} Còn {summary.truncated} nhóm lỗi khác không được tạo Issue "
                        f"(giới hạn {max_issues}). Chạy CLI để xem đủ danh sách.",
            )
        )
        summary.created += 1

    if move_job:
        cvat_job = client.jobs.retrieve(job.job_id)
        if result.has_errors:
            cvat_job.update(models.PatchedJobWriteRequest(state="rejected"))
            summary.job_action = "rejected"
        elif on_pass == "validation":
            cvat_job.update(models.PatchedJobWriteRequest(stage="validation", state="new"))
            summary.job_action = "validation"
    return summary
