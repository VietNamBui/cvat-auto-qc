"""Rule engine: runs the rules, in the order given, on normalized job data.

The engine holds no domain knowledge. For each rule it runs the rule class (qc/rules/) and
wraps its findings as Violations. A rule naming points / attributes the job schema does not
have raises ValueError: reported as an error of that rule, the others go on.

Cascading errors: an object that got an *error* is "tainted"; rules that declare
`skip_tainted: true` and run later do not look at it (one root mistake, one report).
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field

from qc.context import CheckContext
from qc.model import Finding, JobData, Shape, Violation
from qc.rules import RULE_CLASSES
from qc.rule_hints import title_and_hint
from qc.rules_config import Rule

POINT_PAD = 4.0  # px around a single point when computing an Issue position


@dataclass
class RuleError:
    rule_id: str
    message: str


@dataclass
class QCResult:
    job_id: int | None
    violations: list[Violation] = field(default_factory=list)
    rule_errors: list[RuleError] = field(default_factory=list)
    rules_run: list[str] = field(default_factory=list)
    rules_disabled: list[str] = field(default_factory=list)
    rules_not_applicable: list[str] = field(default_factory=list)  # bound label absent from the job
    skipped_tainted: int = 0  # (rule, object) pairs skipped: the object already had an error
    # Rules with the 4 QC outcomes: objects checked without problem, and objects that could not be judged.
    passed: list[dict] = field(default_factory=list)
    not_evaluable: list[dict] = field(default_factory=list)

    @property
    def errors(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == "error"]

    @property
    def warnings(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == "warning"]

    @property
    def has_errors(self) -> bool:
        return bool(self.errors)

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "summary": {
                "errors": len(self.errors),
                "warnings": len(self.warnings),
                "rules_run": len(self.rules_run),
                "rule_errors": len(self.rule_errors),
                "skipped_tainted": self.skipped_tainted,
            },
            "violations": [v.to_dict() for v in self.violations],
            "rule_errors": [{"rule_id": e.rule_id, "message": e.message} for e in self.rule_errors],
            "rules_run": self.rules_run,
            "rules_disabled": self.rules_disabled,
            "rules_not_applicable": self.rules_not_applicable,
            "passed": self.passed,
            "not_evaluable": self.not_evaluable,
        }


def _position(shape: Shape | None, point_names: list[str]) -> tuple[float, float, float, float] | None:
    if shape is None:
        return None
    if point_names and shape.type == "skeleton":
        pts = [p for p in (shape.point(n) for n in point_names) if p is not None and not p.outside]
        if pts:
            xs, ys = [p.x for p in pts], [p.y for p in pts]
            return (min(xs) - POINT_PAD, min(ys) - POINT_PAD, max(xs) + POINT_PAD, max(ys) + POINT_PAD)
    return shape.bbox()


def _to_violation(f: Finding, rule: Rule, job: JobData) -> Violation:
    title, hint = title_and_hint(rule.title, rule.hint, rule.description)
    title, hint = f.title or title, f.hint or hint      # a rule may word one case on its own
    return Violation(
        title=title,
        hint=hint,
        rule_id=rule.id,
        severity=rule.severity,
        message=f.message,
        frame=f.frame,
        shape_uid=f.shape.uid if f.shape else None,
        label=f.shape.label if f.shape else None,
        point_names=list(f.point_names),
        position=f.position or _position(f.shape, list(f.point_names)),
        source=rule.source,
        template=rule.template,
        job_id=job.job_id,
        measures=dict(f.measures),
    )


def _outcome(f: Finding, rule: Rule) -> dict:
    """A PASS / NOT_EVALUABLE outcome: kept in the result, never turned into an Issue."""
    return {"rule_id": rule.id, "frame": f.frame, "shape_uid": f.shape.uid if f.shape else None,
            "label": f.shape.label if f.shape else None, "point_names": list(f.point_names),
            "message": f.message, "measures": dict(f.measures)}


def run(job: JobData, rules: list[Rule]) -> QCResult:
    result = QCResult(job_id=job.job_id)
    tainted: set[tuple[int, str]] = set()

    for rule in rules:
        if not rule.enabled:
            result.rules_disabled.append(rule.id)
            continue
        if any(lb not in job.labels for lb in rule.params.labels_used()):
            result.rules_not_applicable.append(rule.id)
            continue

        ctx = CheckContext(job, tainted, rule.skip_tainted)
        try:
            cls = rule.cls or RULE_CLASSES[rule.id]
            findings = list(cls().run(job, ctx))
        except ValueError as e:  # the rule names points / attributes / values the job does not have
            result.rule_errors.append(RuleError(rule.id, f"cấu hình rule không hợp lệ: {e}"))
            continue
        except Exception as e:  # one broken check must not stop the whole QC run
            result.rule_errors.append(
                RuleError(rule.id, f"lỗi khi chạy check: {e!r}\n{traceback.format_exc(limit=3)}")
            )
            continue

        result.rules_run.append(rule.id)
        result.skipped_tainted += ctx.skipped
        for f in findings:
            if f.status == "pass":
                result.passed.append(_outcome(f, rule))
                continue
            if f.status == "not_evaluable":
                result.not_evaluable.append(_outcome(f, rule))
                continue
            v = _to_violation(f, rule, job)
            result.violations.append(v)
            # An *error* makes the object unreliable for the skip_tainted rules that run later.
            if rule.severity == "error" and f.shape is not None:
                tainted.add((f.shape.frame, f.shape.uid))

    sev_order = {"error": 0, "warning": 1}
    result.violations.sort(
        key=lambda v: (v.frame if v.frame is not None else -1, sev_order[v.severity], v.rule_id)
    )
    return result
