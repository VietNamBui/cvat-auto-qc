"""Run QC on one CVAT job (or on a saved raw dump) and print the violations.

Examples:
    python cli.py --job 12
    python cli.py --job 12 --save-raw tests/fixtures/job_12.json
    python cli.py --from-file tests/fixtures/job_12.json --json out/job_12_qc.json
    python cli.py --list-rules

Exit codes: 0 = no error-level violation, 1 = has errors, 2 = config/connection problem.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qc import adapter, engine
from qc.algorithms import ALGORITHMS
from qc.rules import RULE_CLASSES
from qc.rules_config import RuleConfigError, load_rules

DEFAULT_RULES = "rules/rules.yaml"


def _print_report(job, result) -> None:
    head = f"Job {job.job_id}" if job.job_id is not None else "Job"
    print(
        f"{head}: {len(job.frames)} frame, {len(job.shapes)} object | "
        f"{len(result.errors)} error, {len(result.warnings)} warning | "
        f"{len(result.rules_run)} luật chạy, {len(result.rules_disabled)} tắt"
    )
    if result.rules_not_applicable:
        print(f"  Không áp dụng (job không có label tương ứng): {', '.join(result.rules_not_applicable)}")
    for e in result.rule_errors:
        print(f"  [LỖI LUẬT] {e.rule_id}: {e.message.splitlines()[0]}")
    if result.skipped_tainted:
        print(f"  ({result.skipped_tainted} lượt kiểm bị bỏ qua do object đã có lỗi error từ rule chạy trước)")

    current = object()
    for v in result.violations:
        if v.frame != current:
            current = v.frame
            info = job.frames.get(v.frame) if v.frame is not None else None
            print(f"\nFrame {v.frame}" + (f" ({info.name})" if info else ""))
        where = " ".join(x for x in (v.label or "", v.shape_uid or "") if x)
        pts = f" [{','.join(v.point_names)}]" if v.point_names else ""
        src = f"  <- {v.source}" if v.source else ""
        target = f"{where}{pts}: " if where or pts else ""
        print(f"  {v.severity.upper():7} {v.rule_id:22} {target}{v.message}{src}")
    if not result.violations:
        print("Không phát hiện vi phạm.")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except AttributeError:
            pass

    ap = argparse.ArgumentParser(description="CVAT Auto QC")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--job", type=int, help="CVAT job id")
    src.add_argument("--from-file", help="raw dump saved with --save-raw")
    ap.add_argument("--rules", default=DEFAULT_RULES, help=f"rule file (default {DEFAULT_RULES})")
    ap.add_argument("--save-raw", help="save the raw CVAT data to this path (for offline tests)")
    ap.add_argument("--json", help="write the result as JSON to this path")
    ap.add_argument("--list-rules", action="store_true", help="list the rule classes and algorithm traits")
    ap.add_argument("--write-issues", action="store_true",
                    help="(with --job) resolve old [AUTO-QC] Issues, create new ones and move the job")
    ap.add_argument("--no-move", action="store_true", help="with --write-issues: do not change job stage/state")
    args = ap.parse_args(argv)
    if args.write_issues and args.job is None:
        ap.error("--write-issues cần --job")

    if args.list_rules:
        print("Rules (qc/rules/):")
        for rid, cls in sorted(RULE_CLASSES.items()):
            print(f"  {rid:28} {', '.join(cls.algorithms()):22} {cls.code_ref()}")
        print("Algorithms (qc/algorithms/):")
        for name, trait in sorted(ALGORITHMS.items()):
            doc = (trait.__doc__ or "").strip().splitlines()
            print(f"  {name:22} {trait.__name__:26} {doc[0] if doc else ''}")
        return 0
    if args.job is None and not args.from_file:
        ap.error("cần --job hoặc --from-file")

    try:
        rules = load_rules(args.rules)
    except RuleConfigError as e:
        print(e, file=sys.stderr)
        return 2

    try:
        if args.from_file:
            raw = adapter.load_raw(args.from_file)
        else:
            with adapter.connect() as client:
                raw = adapter.fetch_raw(client, args.job)
    except Exception as e:
        print(f"Không lấy được dữ liệu job: {e}", file=sys.stderr)
        return 2
    if args.save_raw:
        adapter.save_raw(raw, args.save_raw)
        print(f"Đã lưu dữ liệu thô: {args.save_raw}")

    job = adapter.from_raw(raw)
    result = engine.run(job, rules)
    _print_report(job, result)

    if args.write_issues:
        from qc.runner import run_job

        with adapter.connect() as client:
            out = run_job(client, args.job, args.rules, write=True, raw=raw, move_job=not args.no_move)
        s = out.write
        print(f"\nCVAT: giữ {s.kept} Issue (vẫn còn), cập nhật {s.updated}, mở lại {s.reopened}, đóng {s.resolved_old} (đã sửa), "
              f"tạo {s.created} Issue mới, job -> {s.job_action}")
        print(f"Đã lưu kết quả: {out.record_path}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    return 1 if result.has_errors else 0


if __name__ == "__main__":
    sys.exit(main())
