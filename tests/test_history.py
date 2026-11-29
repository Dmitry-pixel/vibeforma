"""History: capped JSONL ring, clearing, undo guard, no text in the log."""
import inspect
import json
import sys
import time
import types

import history
import main


def test_entries_survive_a_restart(tmp_path):
    path = str(tmp_path / "history.jsonl")
    first = history.History(path)
    first.add("hello world")

    second = history.History(path)
    records = second.load()
    assert len(records) == 1
    assert records[0]["text"] == "hello world"
    assert records[0]["chars"] == 11


def test_history_keeps_the_last_hundred(tmp_path):
    store = history.History(str(tmp_path / "history.jsonl"))
    for i in range(105):
        store.add(f"text {i:03d}")
    records = store.load()
    assert len(records) == history.MAX_RECORDS
    assert records[0]["text"] == "text 005"
    assert records[-1]["text"] == "text 104"


def test_clear_removes_the_file(tmp_path):
    path = tmp_path / "history.jsonl"
    store = history.History(str(path))
    store.add("hello")
    assert path.exists()

    assert store.clear() is True
    assert not path.exists()
    assert store.load() == []


def test_delete_removes_one_entry(tmp_path):
    store = history.History(str(tmp_path / "history.jsonl"))
    store.add("one")
    store.add("two")
    first = store.load()[0]
    assert store.delete(first["ts"]) is True
    assert [r["text"] for r in store.load()] == ["two"]


def test_two_takes_in_one_clock_tick_get_distinct_stamps(tmp_path,
                                                         monkeypatch):
    """A coarse clock must not let two takes share a stamp.

    The stamp addresses the record on delete: equal stamps would remove the
    wrong entry, so ``add`` keeps the ring's stamps strictly increasing.
    """
    store = history.History(str(tmp_path / "history.jsonl"))

    class Frozen:
        @staticmethod
        def time():
            return 1000.0

    monkeypatch.setattr(history, "time", Frozen)
    store.add("one")
    store.add("two")
    records = store.load()
    assert records[0]["ts"] != records[1]["ts"]
    assert store.delete(records[0]["ts"]) is True
    assert [r["text"] for r in store.load()] == ["two"]


def test_delete_addresses_the_record_after_the_ring_shifts(tmp_path,
                                                           monkeypatch):
    """F74: a full ring must not make a removal hit another record.

    The shown entry is addressed by its stamp: after the cap drops the
    oldest takes, deleting the stamp of a still-shown entry removes that
    entry, and the stamp of a dropped one reports a miss.
    """
    store = history.History(str(tmp_path / "history.jsonl"))
    tick = [1000.0]

    class Stepped:
        @staticmethod
        def time():
            tick[0] += 1.0
            return tick[0]

    monkeypatch.setattr(history, "time", Stepped)
    stamps = {}
    for i in range(history.MAX_RECORDS + 3):
        text = f"text {i:03d}"
        store.add(text)
        stamps[text] = tick[0]

    records = store.load()
    assert len(records) == history.MAX_RECORDS
    assert records[0]["text"] == "text 003"

    assert store.delete(stamps["text 050"]) is True
    texts = [r["text"] for r in store.load()]
    assert "text 050" not in texts
    assert texts[0] == "text 003"
    assert len(texts) == history.MAX_RECORDS - 1

    assert store.delete(stamps["text 000"]) is False
    assert len(store.load()) == history.MAX_RECORDS - 1


def test_delete_reports_a_missing_record(tmp_path):
    store = history.History(str(tmp_path / "history.jsonl"))
    store.add("one")
    assert store.delete(123456789.0) is False
    assert [r["text"] for r in store.load()] == ["one"]


def test_add_reports_a_failed_write(tmp_path, monkeypatch):
    """F77: a take that did not reach the file is named to the caller."""
    path = tmp_path / "history.jsonl"
    store = history.History(str(path))
    assert store.add("first") is True

    def locked(*args, **kwargs):
        raise OSError("history.jsonl is locked")

    monkeypatch.setattr(history.os, "replace", locked)
    assert store.add("second") is False
    assert [r["text"] for r in store.load()] == ["first"]


def test_clear_reports_a_locked_file(tmp_path, monkeypatch):
    """F77: a cleanup that did not happen must not look successful."""
    path = tmp_path / "history.jsonl"
    store = history.History(str(path))
    store.add("hello")

    def locked(*args, **kwargs):
        raise PermissionError("locked by another process")

    monkeypatch.setattr(history.os, "remove", locked)
    assert store.clear() is False
    assert path.exists()
    assert [r["text"] for r in store.load()] == ["hello"]


def test_broken_lines_are_skipped(tmp_path):
    path = tmp_path / "history.jsonl"
    path.write_text('{"ts": 1, "text": "ok", "chars": 2}\nnot json\n',
                    encoding="utf-8")
    records = history.History(str(path)).load()
    assert [r["text"] for r in records] == ["ok"]


def test_invalid_utf8_does_not_break_history(tmp_path):
    """F78: one line of broken bytes is skipped the way broken JSON is."""
    path = tmp_path / "history.jsonl"
    good = b'{"ts": 1, "text": "ok", "chars": 2}\n'
    path.write_bytes(good + b'{"ts": 2, "text": "br\xffken", "chars": 7}\n'
                     + good)
    store = history.History(str(path))
    assert [r["text"] for r in store.load()] == ["ok", "ok"]
    assert store.add("more") is True
    assert [r["text"] for r in history.History(str(path)).load()] == [
        "ok", "ok", "more"]


def test_app_name_is_optional(tmp_path):
    store = history.History(str(tmp_path / "history.jsonl"))
    store.add("hello", app="editor")
    store.add("world")
    records = store.load()
    assert records[0].get("app") == "editor"
    assert "app" not in records[1]


def test_undo_allowed_guards():
    last = {"hwnd": 7, "ts": 100.0}
    assert history.undo_allowed(None, 100.0, 7) == "none"
    assert history.undo_allowed(last, 110.0, 8) == "other_window"
    assert history.undo_allowed(last, 131.0, 7) == "late"
    assert history.undo_allowed(last, 130.0, 7) == "ok"
    assert history.undo_allowed(last, 100.5, 7) == "ok"


def test_history_module_never_logs_the_text():
    source = inspect.getsource(history)
    assert "logging" not in source
    assert ".info(" not in source
    assert ".warning(" not in source


class FakeStore:
    def __init__(self):
        self.calls = []
        self.result = True

    def add(self, text, app="", way="insert"):
        self.calls.append((text, app))
        return self.result

    def load(self):
        return []


class RecordingLog:
    def __init__(self):
        self.warnings = []

    def warning(self, message, *args):
        self.warnings.append(str(message) % args if args else str(message))


def make_service(enabled, app=False, title="editor"):
    svc = main.Service.__new__(main.Service)
    svc.cfg = {"history": enabled, "history_app": app}
    svc.history = FakeStore()
    svc._target_title = title
    svc.log = None
    return svc


def test_remember_writes_only_when_history_is_on():
    off = make_service(False)
    off._remember("hello")
    assert off.history.calls == []

    on = make_service(True)
    on._remember("hello")
    assert on.history.calls == [("hello", "")]


def test_remember_stores_the_app_only_on_request():
    with_app = make_service(True, app=True, title="editor")
    with_app._remember("hello")
    assert with_app.history.calls == [("hello", "editor")]


def test_remember_logs_a_silent_write_failure():
    """F77: a refused add() reaches the log, not only a raising one."""
    svc = make_service(True)
    svc.log = RecordingLog()
    svc.history.result = False
    svc._remember("hello")
    assert svc.history.calls == [("hello", "")]
    assert any("History write failed" in w for w in svc.log.warnings)


def test_remember_stays_quiet_when_the_write_reached_the_file():
    svc = make_service(True)
    svc.log = RecordingLog()
    svc._remember("hello")
    assert svc.log.warnings == []


def test_file_format_is_jsonl(tmp_path):
    path = tmp_path / "history.jsonl"
    store = history.History(str(path))
    store.add("hello")
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["text"] == "hello"


def make_undo_service(monkeypatch, foreground, last):
    calls = []
    fake = types.ModuleType("insert")
    fake.get_foreground_hwnd = lambda: foreground
    fake.send_undo = lambda: calls.append("undo")
    fake.copy_text = lambda value: calls.append(("copy", value))
    monkeypatch.setitem(sys.modules, "insert", fake)
    svc = main.Service.__new__(main.Service)
    svc.cfg = {"locale": "en"}
    svc.log = None
    svc.live = {"last": "", "last_ts": 0.0}
    svc.tray = None
    svc._last_insert = last
    return svc, calls


def test_undo_skips_a_foreign_window(monkeypatch):
    svc, calls = make_undo_service(
        monkeypatch, 99, {"hwnd": 7, "ts": time.time()})
    message = svc.undo_last()
    assert calls == []
    assert message


def test_undo_runs_in_the_same_window(monkeypatch):
    svc, calls = make_undo_service(
        monkeypatch, 7, {"hwnd": 7, "ts": time.time()})
    svc.undo_last()
    assert calls == ["undo"]


def test_undo_skips_a_late_request(monkeypatch):
    svc, calls = make_undo_service(
        monkeypatch, 7, {"hwnd": 7, "ts": time.time() - 31})
    svc.undo_last()
    assert calls == []


def test_restore_puts_the_previous_clipboard_back(monkeypatch):
    svc, calls = make_undo_service(
        monkeypatch, 7, {"hwnd": 7, "ts": time.time(),
                         "prev": "old", "prev_known": True})
    svc.restore_last_clipboard()
    assert calls == [("copy", "old")]
