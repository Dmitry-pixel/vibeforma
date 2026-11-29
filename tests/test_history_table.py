"""History table: row cells, phrase filtering, delete and clear wiring."""
import json
import logging
import os
import sys
import time
import types

import pytest

if sys.platform != "win32":
    pytest.skip("settings_window uses Windows APIs", allow_module_level=True)

import tkinter as tk

import history
import i18n
import settings_window


def test_row_formats_timestamp_chars_app_and_one_line_text():
    record = {"ts": 1795186994, "text": "first\nsecond", "chars": 12,
              "app": "Editor"}

    stamp, chars, app, text = settings_window.history_row(record)

    assert stamp == time.strftime("%Y-%m-%d %H:%M",
                                  time.localtime(1795186994))
    assert chars == 12
    assert app == "Editor"
    assert text == "first second"


def test_row_falls_back_to_text_length():
    _stamp, chars, app, text = settings_window.history_row({"text": "abc"})

    assert chars == 3
    assert app == ""
    assert text == "abc"


def test_search_matches_text_case_insensitively():
    record = {"text": "Нужно сделать таблицу", "app": "ZCode"}

    assert settings_window.history_matches(record, "таблиц")
    assert settings_window.history_matches(record, "zcode")
    assert not settings_window.history_matches(record, "блокнот")


def test_empty_query_matches_everything():
    assert settings_window.history_matches({"text": "x"}, "  ")


# -- delete and clear wiring (card-389: F74, F77) ----------------------------


class UiService:
    """The service side of the table: the real History behind thin calls."""

    def __init__(self, store):
        self.history = store
        self.cfg = {"locale": "en", "model": "small", "language": "en",
                    "history": True, "dictionary": []}
        self.state = "idle"
        self.live = {}
        self.tray = None

    def history_records(self):
        return self.history.load()

    def history_delete(self, ts):
        return self.history.delete(ts)

    def history_clear(self):
        return self.history.clear()

    def tr(self, key, **kw):
        return i18n.t(self.cfg, key, **kw)


class HistoryHost(settings_window.SettingsWindow):
    """Only the History tab, built on a bare class shell (card-267 pattern)."""

    def __init__(self, root, svc):
        self.win = root
        self.svc = svc
        self.cfg = svc.cfg
        self.log = logging.getLogger("test-history-table")
        self.tr = svc.tr
        self._px = lambda value: int(round(value))
        self.rows = {}
        self._search_index = []
        self._frame_key = {}
        frame = tk.Frame(root)
        self._frame_key[frame] = "history"
        frame.pack()
        self._build_history_tab(frame)


def write_store(tmp_path, *entries):
    """A store with fixed stamps: one JSONL line per (ts, text) pair."""
    path = tmp_path / "history.jsonl"
    lines = [json.dumps({"ts": ts, "text": text, "chars": len(text)})
             for ts, text in entries]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return history.History(str(path))


@pytest.fixture(scope="module")
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display for a live Tk widget test")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture()
def host_factory(tk_root):
    built = []

    def build(store):
        host = HistoryHost(tk_root, UiService(store))
        built.append(host)
        return host

    yield build
    for host in built:
        for child in host.win.winfo_children():
            child.destroy()


def test_delete_clicks_pass_the_record_stamp_not_the_row_index(
        tmp_path, host_factory):
    """F74: the table addresses each shown entry by its own stamp."""
    store = write_store(tmp_path, (100.0, "a"), (200.0, "b"))
    host = host_factory(store)
    host._refresh_history()

    seen = []
    real = host.svc.history_delete
    host.svc.history_delete = lambda ts: (seen.append(ts), real(ts))[1]
    host.his_tree.selection_set("1")
    host._delete_selected()

    assert seen == [200.0]
    assert [r["text"] for r in store.load()] == ["a"]
    assert host.his_status.cget("text") == host.tr("history.deleted")


def test_a_failed_delete_is_named_in_the_status(tmp_path, host_factory,
                                                monkeypatch):
    """F77: a deletion that did not reach the disk is not called deleted."""
    store = write_store(tmp_path, (100.0, "a"))
    host = host_factory(store)
    host._refresh_history()
    monkeypatch.setattr(store, "_write", lambda items: False)

    host.his_tree.selection_set("0")
    host._delete_selected()

    assert host.his_status.cget("text") == host.tr("history.delete_failed")
    assert [r["text"] for r in store.load()] == ["a"]


def test_a_failed_clear_is_named_in_the_status(tmp_path, host_factory,
                                               monkeypatch):
    """F77: a locked file must not let the table claim a cleanup."""
    store = write_store(tmp_path, (100.0, "a"))
    host = host_factory(store)
    host._refresh_history()
    monkeypatch.setattr(
        settings_window, "messagebox",
        types.SimpleNamespace(askyesno=lambda *a, **k: True))

    def locked(*args, **kwargs):
        raise PermissionError("locked by another process")

    monkeypatch.setattr(os, "remove", locked)
    host._clear_history()

    assert host.his_status.cget("text") == host.tr("history.clear_failed")
    assert [r["text"] for r in store.load()] == ["a"]
