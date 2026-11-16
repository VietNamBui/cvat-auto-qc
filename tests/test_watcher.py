from types import SimpleNamespace

from service import watcher as w


def job(id, updated):
    return SimpleNamespace(id=id, updated_date=updated)


def test_poll_runs_new_and_changed_jobs_only(tmp_path, monkeypatch):
    store = w.JobStateStore(tmp_path / "state.json")
    listed = [job(1, "t1"), job(2, "t1")]
    monkeypatch.setattr(w, "submitted_jobs", lambda client: listed)
    ran = []

    assert w.poll_once(None, store, ran.append) == [1, 2]
    store.mark(1, "t1")
    store.mark(2, "t1")
    assert w.poll_once(None, store, ran.append) == []  # already processed

    listed[0] = job(1, "t2")  # annotator resubmitted job 1
    assert w.poll_once(None, store, ran.append) == [1]


def test_new_jobs_reported_as_queued_before_running(tmp_path, monkeypatch):
    store = w.JobStateStore(tmp_path / "state.json")
    monkeypatch.setattr(w, "submitted_jobs", lambda client: [job(1, "t"), job(2, "t")])
    events = []
    w.poll_once(None, store, lambda j: events.append(("run", j)), lambda j: events.append(("queued", j)))
    assert events == [("queued", 1), ("queued", 2), ("run", 1), ("run", 2)]


def test_state_persists(tmp_path):
    p = tmp_path / "state.json"
    w.JobStateStore(p).mark(7, "t9")
    assert w.JobStateStore(p).seen(7, "t9")
    assert not w.JobStateStore(p).seen(7, "t10")
