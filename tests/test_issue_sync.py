"""Re-runs keep the same Issue for a problem that is still there, resolve only what was fixed,
and create Issues only for new problems (qc/issue_writer.py). A fake CVAT client records every call."""

from types import SimpleNamespace

from qc import issue_writer
from qc.engine import QCResult
from qc.issue_writer import PREFIX, violation_code, write_results
from qc.model import FrameInfo, JobData, Violation

BOT = "qc_bot"


class FakeCvat:
    def __init__(self):
        self.issues = {}        # id -> SimpleNamespace(id, frame, resolved, owner, comments)
        self.next_id = 100
        self.jobs = SimpleNamespace(retrieve=self._job)
        self.api_client = SimpleNamespace(
            issues_api=SimpleNamespace(create=self._create, partial_update=self._patch),
            comments_api=SimpleNamespace(list=self._list, create=self._comment, partial_update=self._edit))

    # --- CVAT API surface used by the writer
    def _job(self, job_id):
        return SimpleNamespace(get_issues=lambda: list(self.issues.values()), update=lambda req: None)

    def _create(self, req):
        issue = self.add(req.frame, req.message, BOT)
        issue.position = req.position
        return issue, None

    def _patch(self, issue_id, patched_issue_write_request):
        req = patched_issue_write_request
        for field in ("resolved", "position"):
            if getattr(req, field, None) is not None:
                setattr(self.issues[issue_id], field, getattr(req, field))

    def _list(self, issue_id, page_size, sort):
        return SimpleNamespace(results=[SimpleNamespace(id=issue_id * 1000 + k, message=m)
                                        for k, m in enumerate(self.issues[issue_id].comments)]), None

    def _edit(self, comment_id, patched_comment_write_request):
        self.issues[comment_id // 1000].comments[comment_id % 1000] = patched_comment_write_request.message

    def _comment(self, req):
        self.issues[req.issue].comments.append(req.message)

    # --- helpers for the tests
    def add(self, frame, message, owner):
        self.next_id += 1
        issue = SimpleNamespace(id=self.next_id, frame=frame, resolved=False,
                                owner=SimpleNamespace(username=owner), comments=[message])
        self.issues[issue.id] = issue
        return issue

    def open_ids(self):
        return sorted(i.id for i in self.issues.values() if not i.resolved)


def v(rule, frame, uid, points=(), severity="warning"):
    return Violation(rule_id=rule, severity=severity, message=f"{rule} at {frame}", frame=frame, shape_uid=uid,
                     label="long_may_trai", point_names=list(points), position=(10, 10, 50, 50), job_id=93,
                     title=f"Lỗi {rule}", hint="sửa lại")


JOB = JobData(93, {f: FrameInfo(f, f"{f}", 1280, 1024) for f in range(5)}, [], {})


def qc(*violations):
    client_result = QCResult(job_id=93, violations=list(violations))
    return client_result


def run(cvat, *violations):
    return write_results(cvat, JOB, qc(*violations), BOT, move_job=False)


def test_codes_are_stable_and_written_in_the_issue():
    a = v("DMS_003_EYEBROW_SHAPE", 0, "s1", ["1"])
    assert violation_code(a) == violation_code(v("DMS_003_EYEBROW_SHAPE", 0, "s1", ["1"]))
    assert violation_code(a) != violation_code(v("DMS_003_EYEBROW_SHAPE", 1, "s1", ["1"]))
    cvat = FakeCvat()
    s = run(cvat, a)
    assert (s.created, s.kept, s.resolved_old) == (1, 0, 0)
    text = cvat.issues[s.issue_ids[0]].comments[0]
    assert text.startswith(PREFIX) and f"Mã lỗi: {violation_code(a)}" in text


def test_problem_not_fixed_keeps_its_issue_open():
    cvat = FakeCvat()
    a = v("DMS_003_EYEBROW_SHAPE", 0, "s1", ["1"])
    first = run(cvat, a).issue_ids[0]
    s = run(cvat, a)
    assert (s.created, s.kept, s.updated, s.resolved_old) == (0, 1, 0, 0)
    assert cvat.open_ids() == [first] and s.issue_ids == [first]
    assert "🔁 Vẫn còn ở lần QC" in cvat.issues[first].comments[-1]


def test_fixed_problem_is_commented_then_resolved():
    cvat = FakeCvat()
    first = run(cvat, v("DMS_003_EYEBROW_SHAPE", 0, "s1", ["1"])).issue_ids[0]
    s = run(cvat)
    assert (s.resolved_old, s.created) == (1, 0) and cvat.issues[first].resolved
    assert "✅ Đã sửa ở lần QC" in cvat.issues[first].comments[-1]


def test_each_problem_has_its_own_issue_on_the_same_object():
    """Job 93 #187: DMS-015 (point 31) and DMS-016 (point 30) on the same moi_ngoai were merged into one
    Issue. Each problem (rule on an object) has its own Issue, box and fix."""
    cvat = FakeCvat()
    a, b, c = v("DMS_003_EYEBROW_SHAPE", 0, "s1", ["1"]), v("DMS_001_EYEBROW_ORDER", 0, "s1", ["2", "3"]), \
        v("DMS_002_EYEBROW_SIDE_SWAP", 0, "s1")
    s = run(cvat, a, b)
    assert s.created == 2 and len(cvat.open_ids()) == 2
    heads = sorted(cvat.issues[i].comments[0].splitlines()[0] for i in s.issue_ids)
    assert heads == [f"{PREFIX} ⚠️ Lỗi DMS_001_EYEBROW_ORDER", f"{PREFIX} ⚠️ Lỗi DMS_003_EYEBROW_SHAPE"]
    ia = next(i for i in s.issue_ids if "DMS_003" in cvat.issues[i].comments[0])
    ib = next(i for i in s.issue_ids if "DMS_001" in cvat.issues[i].comments[0])
    s = run(cvat, a, c)                       # b fixed, c new, a still there
    assert (s.kept, s.resolved_old, s.created) == (1, 1, 1) and cvat.issues[ib].resolved and ia in s.issue_ids


def test_issue_holding_several_problems_is_split_without_calling_them_fixed():
    """An Issue written when one Issue held all the problems of an object: the problems still found move
    to Issues of their own, the old Issue keeps one and says the others moved (not "Đã sửa")."""
    cvat = FakeCvat()
    a = v("DMS_015_LIP_CORRESPONDENCE", 0, "s7", ["31"])
    b = v("DMS_016_MOUTH_SHAPE", 0, "s7", ["30"])
    legacy = cvat.add(0, PREFIX + " 2 vấn đề trên moi_ngoai\n\nTham khảo:\n  • Mã lỗi: "
                      f"{violation_code(a)} {violation_code(b)} · đối tượng {issue_writer.object_code(0, 's7')}", BOT)
    s = run(cvat, a, b)
    assert (s.updated, s.created, s.resolved_old) == (1, 1, 0) and len(cvat.open_ids()) == 2
    note = legacy.comments[-1]
    assert "tách 1" in note and "Tách sang Issue riêng" in note and "Đã sửa" not in note
    assert legacy.comments[0].count("Lỗi DMS_01") == 1                  # its head now names one problem only
    assert run(cvat, a, b).kept == 2


def test_new_object_gets_a_new_issue_and_others_are_untouched():
    cvat = FakeCvat()
    human = cvat.add(0, "Chỗ này cần xem lại", "reviewer")
    done = cvat.add(2, PREFIX + " cũ đã đóng", BOT)
    done.resolved = True
    first = run(cvat, v("DMS_003_EYEBROW_SHAPE", 0, "s1", ["1"])).issue_ids[0]
    s = run(cvat, v("DMS_003_EYEBROW_SHAPE", 0, "s1", ["1"]), v("DMS_002_EYEBROW_SIDE_SWAP", 1, "s7"))
    assert (s.kept, s.created) == (1, 1) and first in s.issue_ids
    assert not human.resolved and human.comments == ["Chỗ này cần xem lại"] and done.comments == [PREFIX + " cũ đã đóng"]


def test_issues_written_before_codes_are_matched_by_frame_and_rule():
    cvat = FakeCvat()
    old_same = cvat.add(0, PREFIX + " ⚠️ Đường lông mày gấp khúc\n\nTham khảo:\n  • Luật: DMS_003_EYEBROW_SHAPE", BOT)
    old_gone = cvat.add(1, PREFIX + " ⚠️ Lông mày đổi bên\n\nTham khảo:\n  • Luật: DMS_002_EYEBROW_SIDE_SWAP", BOT)
    a = v("DMS_003_EYEBROW_SHAPE", 0, "s1", ["1"])
    s = run(cvat, a)
    assert (s.updated, s.resolved_old, s.created) == (1, 1, 0)
    assert not old_same.resolved and f"Mã lỗi: {violation_code(a)}" in old_same.comments[-1]   # now has its code
    assert ": còn 1 vấn đề" in old_same.comments[-1] and "mới" not in old_same.comments[-1]
    assert old_gone.resolved
    assert run(cvat, a).kept == 1                                                               # from now on: "Vẫn còn"


def test_parse_takes_the_latest_codes():
    codes, rules, obj = issue_writer._parse([
        PREFIX + " x\n  • Luật: A, B\n  • Mã lỗi: A#11111111 B#22222222",
        PREFIX + " 🔁 Lần QC: đã sửa 1\n  • Mã lỗi: A#11111111 · đối tượng obj:0123abcd"])
    assert codes == {"A#11111111"} and rules == {"A", "B"} and obj == "obj:0123abcd"


def test_same_problem_with_other_points_stays_on_its_issue():
    """Job 93 #166/#167: frame 4, DMS-005 suspected point 12, the annotator moved points, now 12 and 13
    are suspected. Same rule, same object: one Issue, commented "thay đổi", never "Đã sửa"."""
    cvat = FakeCvat()
    before = v("DMS_005_NOSE_SPACING", 4, "s141", ["12"])
    after = v("DMS_005_NOSE_SPACING", 4, "s141", ["12", "13"])
    first = run(cvat, before).issue_ids[0]
    assert issue_writer.object_code(4, "s141", "DMS_005_NOSE_SPACING") in cvat.issues[first].comments[0]
    s = run(cvat, after)
    assert (s.updated, s.resolved_old, s.created) == (1, 0, 0) and cvat.open_ids() == [first]
    note = cvat.issues[first].comments[-1]
    assert ": thay đổi 1 vấn đề" in note and "Đã sửa" not in note and "Vấn đề mới" not in note
    assert "Vẫn còn nhưng đã thay đổi" in note and "(điểm 12, 13)" in note and violation_code(after) in note
    assert run(cvat, after).kept == 1                                     # then the usual "Vẫn còn"


def test_issue_head_and_box_follow_the_current_details_of_its_problem():
    """The first comment (what the CVAT label / tooltip shows) and the box are those of the problem as
    found now; the history stays in the later comments."""
    cvat = FakeCvat()
    a = v("DMS_005_NOSE_SPACING", 4, "s141", ["12"])
    first = run(cvat, a).issue_ids[0]
    b = v("DMS_005_NOSE_SPACING", 4, "s141", ["12", "13"])
    b.message, b.position = "đoạn 12-13 quá ngắn", (5, 5, 80, 90)
    s = run(cvat, b)
    assert (s.updated, s.created) == (1, 0) and cvat.open_ids() == [first]
    assert "Đoạn 12-13 quá ngắn (điểm 12, 13)" in cvat.issues[first].comments[0]
    assert cvat.issues[first].position == [5.0, 5.0, 80.0, 90.0]
    assert "thay đổi 1" in cvat.issues[first].comments[-1]


def test_another_rule_on_the_same_object_is_another_issue():
    cvat = FakeCvat()
    first = run(cvat, v("DMS_002_EYEBROW_SIDE_SWAP", 3, "s106")).issue_ids[0]
    s = run(cvat, v("DMS_011_EYE_PLACEMENT", 3, "s106"))
    assert (s.resolved_old, s.created) == (1, 1) and cvat.issues[first].resolved


def test_same_rule_on_another_object_is_a_different_problem():
    cvat = FakeCvat()
    first = run(cvat, v("DMS_001_EYEBROW_ORDER", 0, "s1", ["2"])).issue_ids[0]
    s = run(cvat, v("DMS_001_EYEBROW_ORDER", 0, "s2", ["7"]))             # s1 fixed, s2 wrong now
    assert (s.resolved_old, s.created, s.updated) == (1, 1, 0) and cvat.issues[first].resolved


def test_issues_written_before_object_codes_follow_their_rule():
    cvat = FakeCvat()
    old = v("DMS_005_NOSE_SPACING", 4, "s141", ["12"])
    legacy = cvat.add(4, PREFIX + " ⚠️ Khoảng cách\n\nTham khảo:\n  • Mã lỗi: " + violation_code(old), BOT)
    s = run(cvat, v("DMS_005_NOSE_SPACING", 4, "s141", ["12", "13"]))
    assert (s.updated, s.resolved_old, s.created) == (1, 0, 0) and not legacy.resolved
    assert "thay đổi 1" in legacy.comments[-1]
    assert issue_writer.object_code(4, "s141", "DMS_005_NOSE_SPACING") in legacy.comments[-1]


def test_closed_problem_back_with_other_points_reopens_its_issue():
    cvat = FakeCvat()
    first = run(cvat, v("DMS_004_NOSE_STRAIGHT", 3, "s9", ["11"])).issue_ids[0]
    run(cvat)
    s = run(cvat, v("DMS_004_NOSE_STRAIGHT", 3, "s9", ["12"]))
    assert (s.reopened, s.created) == (1, 0) and cvat.open_ids() == [first]
    assert "Xuất hiện lại" in cvat.issues[first].comments[-1]


def test_problem_back_after_the_bot_closed_it_reopens_the_same_issue():
    """Job 93 #156: closed as fixed while a rule could not see it, then found again -> no second Issue."""
    cvat = FakeCvat()
    a = v("DMS_002_EYEBROW_SIDE_SWAP", 1, "s9988")
    first = run(cvat, a).issue_ids[0]
    assert run(cvat).resolved_old == 1 and cvat.issues[first].resolved
    s = run(cvat, a)
    assert (s.reopened, s.created) == (1, 0) and cvat.open_ids() == [first]
    assert "🔁 Xuất hiện lại ở lần QC" in cvat.issues[first].comments[-1]
    assert f"Mã lỗi: {violation_code(a)}" in cvat.issues[first].comments[-1]
    assert run(cvat, a).kept == 1                                         # then the usual "Vẫn còn"


def test_issue_closed_by_a_person_is_not_reopened():
    cvat = FakeCvat()
    a = v("DMS_003_EYEBROW_SHAPE", 0, "s1", ["1"])
    first = run(cvat, a).issue_ids[0]
    cvat.issues[first].resolved = True                                    # the annotator resolved it, no bot comment
    s = run(cvat, a)
    assert (s.reopened, s.created) == (0, 1) and cvat.issues[first].resolved
