"""Annotator-facing Issue text."""

from qc.issue_writer import PREFIX, _issue_message, object_code, violation_code
from qc.model import Violation
from qc.rule_hints import title_and_hint


# title / hint written per rule in rules/rules.yaml
TEXT = {
    "BOX_TOO_SMALL": ("Box quá nhỏ", "kéo box to hơn, hoặc xóa nếu vẽ nhầm."),
    "DUPLICATE_BOX": ("Bị vẽ trùng", "hai object cùng loại gần như chồng khít nhau, xóa bớt một cái."),
    "EYE_OCC": ("Cụm điểm mắt có trạng thái che lẫn lộn", "đánh occluded cho cả 9 điểm mắt, hoặc bỏ occluded cho cả 9 điểm."),
}


def v(rule_id, severity, message, **kw):
    title, hint = TEXT[rule_id]
    return Violation(rule_id=rule_id, severity=severity, message=message, frame=0, shape_uid="s1",
                     label="drivable_area", title=title, hint=hint, job_id=16, **kw)


def test_single_violation_layout(monkeypatch):
    monkeypatch.setenv("QC_DASHBOARD_URL", "http://localhost:8080/qc-api/static/qc-auto.html")
    box = v("BOX_TOO_SMALL", "error", "1.9 × 1.1 px (tối thiểu 2 × 2)", source="base: box quá nhỏ")
    msg = _issue_message([box])
    assert msg.splitlines() == [
        f"{PREFIX} ⛔ Box quá nhỏ",  # what CVAT shows on the collapsed Issue
        "",
        "Cách sửa:",
        "  • Kéo box to hơn, hoặc xóa nếu vẽ nhầm.",
        "",
        "Chi tiết:",
        "  • 1.9 × 1.1 px (tối thiểu 2 × 2)",
        "  • Object: drivable_area",
        "",
        "Tham khảo:",
        "  • Luật: BOX_TOO_SMALL",  # base source is not repeated
        "  • Xem tổng hợp: http://localhost:8080/qc-api/static/qc-auto.html#dashboard/job-16",
        "  • Mã lỗi: " + violation_code(box)    # identifies the problem across QC runs
        + " · đối tượng " + object_code(box.frame, box.shape_uid, box.rule_id),
    ]
    assert "s1" not in msg  # internal ids are not shown to annotators


def test_several_violations_numbered_errors_first(monkeypatch):
    monkeypatch.delenv("QC_DASHBOARD_URL", raising=False)
    msg = _issue_message([
        v("DUPLICATE_BOX", "warning", "trùng với object khác"),
        v("EYE_OCC", "error", "2/9 điểm occluded", source="Guideline mục 3.4",
          point_names=["12", "13"]),
    ])
    lines = msg.splitlines()
    assert lines[0] == f"{PREFIX} 2 vấn đề trên drivable_area"
    # every problem named in the first lines (the CVAT tooltip shows only those)
    assert lines[1:3] == ["  • ⛔ Cụm điểm mắt có trạng thái che lẫn lộn (điểm 12, 13)", "  • ⚠️ Bị vẽ trùng"]
    assert lines[4] == "1. ⛔ Cụm điểm mắt có trạng thái che lẫn lộn"
    assert lines[5] == "   Chi tiết: 2/9 điểm occluded (điểm 12, 13)"
    assert lines[6].startswith("   Cách sửa: Đánh occluded")
    assert lines[8] == "2. ⚠️ Bị vẽ trùng"
    assert lines[-4:-1] == ["Tham khảo:", "  • Luật: EYE_OCC, DUPLICATE_BOX", "  • Guideline: Guideline mục 3.4"]
    assert lines[-1].startswith("  • Mã lỗi: DUPLICATE_BOX#") and " EYE_OCC#" in lines[-1]


def test_title_falls_back_to_the_description():
    assert title_and_hint("Đèn quá nhỏ", "bỏ qua đèn xa", "mô tả") == ("Đèn quá nhỏ", "bỏ qua đèn xa")
    assert title_and_hint(None, None, "Box nhỏ bất thường") == ("Box nhỏ bất thường", "")
    assert title_and_hint() == ("Lỗi", "")


def test_every_live_rule_has_its_own_title_and_hint():
    """Algorithms only measure: the annotator-facing text belongs to each rule (rules/rules.yaml)."""
    from pathlib import Path

    from qc import rule_store

    for r in rule_store.read_rules(Path(__file__).parent.parent / "rules"):
        assert r.title and r.hint, r.id
