"""READ-ONLY dry run of selected QC rules on a CVAT job: prints the results, changes nothing.

    python scripts/dryrun_rules.py --job 93 --rules DMS_001_EYEBROW_ORDER DMS_002_EYEBROW_SIDE_SWAP DMS_003_EYEBROW_SHAPE
    python scripts/dryrun_rules.py --from-file job93.json --rules ... --inject

What it does: reads the job through the API (GET only: job, meta, labels, annotations), runs the
rules in memory and prints every outcome. It never imports the Issue writer, the runner or the
storage, so it cannot create / close Issues, move the job, edit annotations, touch the rule groups
or overwrite saved QC results; the end of main() checks that none of them got imported.

--inject also runs the rules on in-memory copies of the job with planted mistakes (eyebrows, nose,
eyes; for DMS-009 a simulated independent "eye closed" evidence). Nothing is sent back to CVAT.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qc import adapter, dms_face, engine  # noqa: E402
from qc.model import JobData  # noqa: E402
from qc.rules import RULE_CLASSES  # noqa: E402
from qc.rules_config import Rule, RuleParams  # noqa: E402

FORBIDDEN = ("qc.issue_writer", "qc.runner", "qc.storage", "qc.groups")
DEFAULT_RULES = ("DMS_001_EYEBROW_ORDER", "DMS_002_EYEBROW_SIDE_SWAP", "DMS_003_EYEBROW_SHAPE")


def rules_for(ids) -> list[Rule]:
    """The engine's view of the rule classes (severity warning, as in rules/rules.yaml)."""
    out = []
    for rid in ids:
        cls = RULE_CLASSES[rid]
        out.append(Rule(id=rid, template=(cls.algorithms() or [""])[0], severity="warning", cls=cls,
                        params=RuleParams(labels=list(cls.labels))))
    return out


def frame_status(result, rule_id: str) -> dict[int, str]:
    """Per frame: WARNING/ERROR > NOT_EVALUABLE > PASS (a frame with any unjudged object is not PASS)."""
    st: dict[int, str] = {}
    rank = {"PASS": 0, "NOT_EVALUABLE": 1, "WARNING": 2, "ERROR": 3}

    def put(frame, s):
        if frame is not None and (frame not in st or rank[s] > rank[st[frame]]):
            st[frame] = s
    for p in result.passed:
        if p["rule_id"] == rule_id:
            put(p["frame"], "PASS")
    for n in result.not_evaluable:
        if n["rule_id"] == rule_id:
            put(n["frame"], "NOT_EVALUABLE")
    for v in result.violations:
        if v.rule_id == rule_id:
            put(v.frame, "ERROR" if v.severity == "error" else "WARNING")
    return st


def report(job: JobData, result, rule_ids, title: str, verbose_pass: bool = False) -> dict:
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")
    summary = {}
    for rid in rule_ids:
        st = frame_status(result, rid)
        counts = Counter(st.values())
        errors = [e for e in result.rule_errors if e.rule_id == rid]
        summary[rid] = {"frames": dict(counts), "violations": sum(v.rule_id == rid for v in result.violations),
                        "not_evaluable": sum(n["rule_id"] == rid for n in result.not_evaluable),
                        "passed": sum(p["rule_id"] == rid for p in result.passed), "errors": len(errors),
                        "not_applicable": rid in result.rules_not_applicable}
        print(f"\n--- {rid}  |  frame: PASS {counts['PASS']}, WARNING {counts['WARNING'] + counts['ERROR']}, "
              f"NOT_EVALUABLE {counts['NOT_EVALUABLE']}, chưa có đối tượng {len(job.frames) - len(st)}"
              f"  |  lỗi thực thi {len(errors)}{'  |  KHÔNG ÁP DỤNG (thiếu label)' if summary[rid]['not_applicable'] else ''}")
        for e in errors:
            print(f"  [LỖI THỰC THI] {e.message}")
        for v in sorted((v for v in result.violations if v.rule_id == rid), key=lambda v: (v.frame, v.label or "")):
            print(f"  [{v.severity.upper()}] job {job.job_id} · frame {v.frame} · {v.label} · điểm {', '.join(v.point_names) or '-'}")
            print(f"      {v.message}")
            print(f"      số đo: {json.dumps(v.measures, ensure_ascii=False)}")
        for n in sorted((n for n in result.not_evaluable if n["rule_id"] == rid), key=lambda n: (n["frame"], n["label"] or "")):
            print(f"  [NOT_EVALUABLE] frame {n['frame']} · {n['label']} · {n['message']}")
        if verbose_pass:
            for p in sorted((p for p in result.passed if p["rule_id"] == rid), key=lambda p: (p["frame"], p["label"] or "")):
                print(f"  [PASS] frame {p['frame']} · {p['label']} · {json.dumps(p['measures'], ensure_ascii=False)}")
    return summary


# ------------------------------------------------------------------ planted mistakes (in memory only)
def _brow(job, frame, label):
    return next(s for s in job.shapes if s.frame == frame and s.label == label)


def inject_point_swap(job, frame, label, a, b):
    s = _brow(job, frame, label)
    pa, pb = s.point(a), s.point(b)
    pa.x, pa.y, pb.x, pb.y = pb.x, pb.y, pa.x, pa.y
    return f"frame {frame}: đổi chỗ điểm {a} và {b} của {label}"


def inject_label_swap(job, frame):
    """The annotator put the long_may_trai skeleton on the other eyebrow and vice versa
    (0 lands on the outer end of the other brow: 0<->9, 1<->8, ... 4<->5)."""
    left, right = _brow(job, frame, dms_face.EYEBROW_LEFT), _brow(job, frame, dms_face.EYEBROW_RIGHT)
    lpos = {p.name: (p.x, p.y) for p in left.points}
    rpos = {p.name: (p.x, p.y) for p in right.points}
    for p in left.points:
        p.x, p.y = rpos[str(9 - int(p.name))]
    for p in right.points:
        p.x, p.y = lpos[str(9 - int(p.name))]
    return f"frame {frame}: hoán đổi long_may_trai và long_may_phai"


EYE_SWAP = {"14": "26", "15": "25", "16": "24", "17": "23", "18": "22", "19": "29", "20": "28", "21": "27"}
EYE_SWAP.update({v: k for k, v in EYE_SWAP.items()})


def inject_eye_swap(job, frame):
    """mat_trai drawn on the other eye and the reverse (outer corner on the outer corner: 14<->26, ...)."""
    left, right = _brow(job, frame, dms_face.EYE_LEFT), _brow(job, frame, dms_face.EYE_RIGHT)
    lpos = {p.name: (p.x, p.y) for p in left.points}
    rpos = {p.name: (p.x, p.y) for p in right.points}
    for p in left.points:
        p.x, p.y = rpos[EYE_SWAP[p.name]]
    for p in right.points:
        p.x, p.y = lpos[EYE_SWAP[p.name]]
    return f"frame {frame}: hoán đổi mat_trai và mat_phai"


def inject_reverse(job, frame, label):
    """Number a whole eyebrow backwards (0..4 -> 4..0): same polyline, no kink, no crossing."""
    s = _brow(job, frame, label)
    names = dms_face.PART_POINTS[label]
    pos = {p.name: (p.x, p.y) for p in s.points}
    for p in s.points:
        p.x, p.y = pos[names[len(names) - 1 - names.index(p.name)]]
    return f"frame {frame}: đánh số ngược cả {label} ({names[0]}..{names[-1]} -> {names[-1]}..{names[0]})"


def _nose(job, frame):
    return _brow(job, frame, dms_face.NOSE)


def inject_nose_sideways(job, frame, name, fraction):
    """Move a nose point perpendicular to the bridge by `fraction` x its length (DMS-004)."""
    n = _nose(job, frame)
    a, b = n.point("10"), n.point("13")
    dx, dy = b.x - a.x, b.y - a.y
    length = (dx * dx + dy * dy) ** 0.5
    p = n.point(name)
    p.x += -dy / length * fraction * length
    p.y += dx / length * fraction * length
    return f"frame {frame}: dời điểm {name} của song_mui sang bên {fraction:.0%} chiều dài ({fraction * length:.1f} px)"


def inject_nose_close(job, frame, name, towards, fraction):
    """Move a nose point along the bridge until it is `fraction` of a segment away from its neighbour (DMS-005)."""
    n = _nose(job, frame)
    p, q = n.point(name), n.point(towards)
    p.x, p.y = q.x + (p.x - q.x) * fraction, q.y + (p.y - q.y) * fraction
    return f"frame {frame}: đặt điểm {name} sát điểm {towards} (còn {fraction:.0%} khoảng cách cũ)"


def inject_nose_swap(job, frame, a, b):
    n = _nose(job, frame)
    pa, pb = n.point(a), n.point(b)
    pa.x, pa.y, pb.x, pb.y = pb.x, pb.y, pa.x, pa.y
    return f"frame {frame}: đổi chỗ điểm {a} và {b} của song_mui"


def inject_nose_reverse(job, frame):
    inject_nose_swap(job, frame, "10", "13")
    inject_nose_swap(job, frame, "11", "12")
    return f"frame {frame}: đánh số ngược cả song_mui (10..13 -> 13..10)"


def inject_corner_inside(job, frame, label, corner, a, b):
    """DMS-007: put an eye corner in the middle of the contour (between lid points a and b)."""
    s = _brow(job, frame, label)
    p, pa, pb = s.point(corner), s.point(a), s.point(b)
    p.x, p.y = (pa.x + pb.x) / 2, (pa.y + pb.y) / 2
    return f"frame {frame}: đặt điểm {corner} ({label}) vào trong (giữa {a} và {b})"


def inject_lid_cross(job, frame, label, a, b):
    """DMS-008: swap an upper lid point with the facing lower one (the two lids cross)."""
    inject_point_swap(job, frame, label, a, b)
    return f"frame {frame}: đổi chỗ điểm {a} ↔ {b} của {label} (viền trên / dưới bắt chéo)"


def inject_shift_point(job, frame, label, name, dx, dy):
    """Move one point of a part by (dx, dy) px."""
    p = _brow(job, frame, label).point(name)
    p.x, p.y = p.x + dx, p.y + dy
    return f"frame {frame}: dời điểm {name} của {label} {dx:+g}, {dy:+g} px"


def inject_closed_evidence(job, frame, label):
    """DMS-009: an independent source (simulated) says the eye is closed while the lids stay open."""
    s = _brow(job, frame, label)
    job.features.setdefault(dms_face.EYE_STATE_EVIDENCE, {})[(frame, s.uid)] = {
        "state": "closed", "source": "bằng chứng giả lập (kiểm thử)", "reliable": True}
    return f"frame {frame}: nguồn độc lập giả lập báo {label} đang nhắm, các cặp mí vẫn mở như annotation"


def inject_lid_collapse(job, frame, label, upper, lower):
    """DMS-010: one lid pair only: the upper point is put 1 px from the facing lower point."""
    s = _brow(job, frame, label)
    pu, pl = s.point(upper), s.point(lower)
    old = ((pu.x - pl.x) ** 2 + (pu.y - pl.y) ** 2) ** 0.5
    pu.x, pu.y = pl.x, pl.y - 1
    return f"frame {frame}: kéo riêng điểm {upper} xuống sát {lower} ({label}, {old:.0f} px → 1 px)"


def inject_eye_transform(job, frame, label, scale=1.0, shift=(0.0, 0.0)):
    """DMS-011: scale an eye around its centre and / or shift it."""
    s = _brow(job, frame, label)
    cx, cy = sum(p.x for p in s.points) / len(s.points), sum(p.y for p in s.points) / len(s.points)
    for p in s.points:
        p.x, p.y = cx + (p.x - cx) * scale + shift[0], cy + (p.y - cy) * scale + shift[1]
    return f"frame {frame}: {label} " + (f"phóng to × {scale:g}" if scale != 1 else f"dời {shift[0]:+g}, {shift[1]:+g} px")


def inject_shift(job, frame, label, name, fraction, towards_eye: bool):
    """Move one point perpendicular to the brow by `fraction` x brow length, up (away from the
    same-side eye) or down (towards it)."""
    s = _brow(job, frame, label)
    names = dms_face.PART_POINTS[label]
    a, b = s.point(names[0]), s.point(names[-1])
    dx, dy = b.x - a.x, b.y - a.y
    length = (dx * dx + dy * dy) ** 0.5
    nx, ny = -dy / length, dx / length
    eye = [p for p in _brow(job, frame, dms_face.SAME_SIDE_EYE[label]).points if not p.outside]
    ex, ey = sum(p.x for p in eye) / len(eye), sum(p.y for p in eye) / len(eye)
    p = s.point(name)
    if (ex - p.x) * nx + (ey - p.y) * ny < 0:   # make n point towards the eye
        nx, ny = -nx, -ny
    sign = 1 if towards_eye else -1
    p.x += sign * nx * fraction * length
    p.y += sign * ny * fraction * length
    return (f"frame {frame}: dời điểm {name} của {label} {'xuống (về phía mắt)' if towards_eye else 'lên (về phía trán)'} "
            f"{fraction:.0%} độ dài lông mày ({fraction * length:.1f} px)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="READ-ONLY dry run of QC rules (no write to CVAT)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--job", type=int)
    src.add_argument("--from-file")
    ap.add_argument("--rules", nargs="+", default=list(DEFAULT_RULES))
    ap.add_argument("--inject", action="store_true", help="also run on in-memory copies with planted mistakes")
    ap.add_argument("--show-pass", action="store_true")
    ap.add_argument("--save-raw", help="keep the fetched data in this local file (read-only copy)")
    args = ap.parse_args(argv)

    if args.from_file:
        raw = adapter.load_raw(args.from_file)
    else:
        client = adapter.connect()
        try:
            raw = adapter.fetch_raw(client, args.job)   # GET requests only
        finally:
            try:
                client.logout()
            except Exception:
                pass
    if args.save_raw:
        adapter.save_raw(raw, args.save_raw)
    job = adapter.from_raw(raw)

    labels = {name: (spec.type, spec.sublabels) for name, spec in job.labels.items()}
    print(f"Job {job.job_id} · task {job.task_id} · project {job.project_id} · stage {job.stage} · state {job.state}")
    print(f"Frame: {len(job.frames)} · đối tượng: {len(job.shapes)} · "
          f"{dict(Counter(s.label for s in job.shapes))}")
    for name in (dms_face.FACE_BOX, *dms_face.SKELETONS):
        want = list(dms_face.PART_POINTS.get(name, ()))
        have = labels.get(name)
        ok = have is not None and (name == dms_face.FACE_BOX or list(have[1]) == want)
        print(f"  label {name:14} {'OK ' if ok else 'KHÁC'} {have}")
    faces = dms_face.faces(job)
    per = defaultdict(int)
    for ff in faces.values():
        for f in ff.faces:
            per[f.how] += 1
    print(f"Ghép skeleton theo người: {dict(per)} · không ghép được: {sum(len(ff.unassigned) for ff in faces.values())}")

    rules = rules_for(args.rules)
    out = {"baseline": report(job, engine.run(job, rules), args.rules, "BASELINE (dữ liệu gốc, chỉ đọc)", args.show_pass)}

    if args.inject:
        cases = []
        frames = sorted(job.frames)
        mid = frames[len(frames) // 2]
        j1 = copy.deepcopy(job)
        j1.features.clear()
        notes = [inject_point_swap(j1, frames[2], dms_face.EYEBROW_LEFT, "1", "2"),
                 inject_point_swap(j1, frames[9], dms_face.EYEBROW_RIGHT, "8", "9"),
                 inject_reverse(j1, frames[7], dms_face.EYEBROW_RIGHT),
                 inject_reverse(j1, frames[13], dms_face.EYEBROW_LEFT)]
        cases.append(("LỖI GIẢ LẬP DMS-001 · " + "; ".join(notes), j1))
        j2 = copy.deepcopy(job)
        j2.features.clear()
        notes = [inject_label_swap(j2, frames[5]), inject_eye_swap(j2, frames[12]),
                 inject_label_swap(j2, frames[16]) + " + " + inject_eye_swap(j2, frames[16])]
        cases.append(("LỖI GIẢ LẬP DMS-002 · " + "; ".join(notes), j2))
        j3 = copy.deepcopy(job)
        j3.features.clear()
        notes = [inject_shift(j3, mid, dms_face.EYEBROW_LEFT, "2", 0.15, towards_eye=False),
                 inject_shift(j3, frames[15], dms_face.EYEBROW_RIGHT, "7", 0.15, towards_eye=True)]
        cases.append(("LỖI GIẢ LẬP DMS-003 · " + "; ".join(notes), j3))
        j4 = copy.deepcopy(job)
        j4.features.clear()
        notes = [inject_nose_sideways(j4, frames[4], "12", 0.15),
                 inject_nose_close(j4, frames[8], "11", "12", 0.15),
                 inject_nose_swap(j4, frames[12], "11", "12"),
                 inject_nose_reverse(j4, frames[16])]
        cases.append(("LỖI GIẢ LẬP DMS-004/005/006 · " + "; ".join(notes), j4))
        j5 = copy.deepcopy(job)
        j5.features.clear()
        notes = [inject_corner_inside(j5, frames[3], dms_face.EYE_LEFT, "18", "16", "20"),
                 inject_lid_cross(j5, frames[6], dms_face.EYE_LEFT, "16", "20"),
                 inject_closed_evidence(j5, frames[9], dms_face.EYE_LEFT),
                 inject_lid_collapse(j5, frames[12], dms_face.EYE_RIGHT, "24", "28"),
                 inject_eye_transform(j5, frames[15], dms_face.EYE_LEFT, scale=1.35),
                 inject_eye_transform(j5, frames[17], dms_face.EYE_RIGHT, shift=(0, 12)),
                 inject_eye_transform(j5, frames[7], dms_face.EYE_RIGHT, shift=(0, 18))]
        cases.append(("LỖI GIẢ LẬP DMS-007…011 · " + "; ".join(notes), j5))
        if any(s.label == dms_face.LIP_OUTER for s in job.shapes):
            j6 = copy.deepcopy(job)
            j6.features.clear()
            notes = [inject_corner_inside(j6, frames[4], dms_face.LIP_OUTER, "30", "31", "33"),
                     inject_lid_cross(j6, frames[6], dms_face.LIP_OUTER, "32", "40"),
                     inject_shift_point(j6, frames[12], dms_face.LIP_INNER, "47", 12, 0),
                     inject_shift_point(j6, frames[16], dms_face.LIP_OUTER, "38", 0, 12)]
            cases.append(("LỖI GIẢ LẬP DMS-012…016 · " + "; ".join(notes), j6))
        for title, j in cases:
            out[title] = report(j, engine.run(j, rules), args.rules, title)

    leaked = [m for m in FORBIDDEN if m in sys.modules]
    print("\nKiểm tra chỉ-đọc: " + ("KHÔNG import module ghi (issue_writer / runner / storage / groups)" if not leaked
                                    else f"CẢNH BÁO: đã import {leaked}"))
    return 1 if leaked else 0


if __name__ == "__main__":
    sys.exit(main())
