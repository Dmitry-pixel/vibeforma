"""Autostart (card-382 F31/F32): quote-safe paths, honest logs, no HUD stall."""
import subprocess
import sys
import threading
import time

import pytest

from vibeforma import util


class RecordLog:
    """A logger stand-in that keeps the (level, text) lines for assertions."""

    def __init__(self):
        self.lines = []

    def info(self, fmt, *args):
        self.lines.append(("info", fmt % args if args else fmt))

    def warning(self, fmt, *args):
        self.lines.append(("warning", fmt % args if args else fmt))

    def exception(self, fmt, *args):
        self.lines.append(("warning", fmt % args if args else fmt))


@pytest.fixture
def autostart_dirs(monkeypatch, tmp_path):
    """Point the shortcut and its inputs at tmp_path; the real Startup is safe."""
    home = tmp_path / "O'Brien"           # the F32 profile name shape
    lnk = home / "Startup" / "VibeForma.lnk"
    monkeypatch.setattr(util, "AUTOSTART_LNK", str(lnk))
    monkeypatch.setattr(util, "AUTOSTART_TARGET", str(home / "pythonw.exe"))
    monkeypatch.setattr(util, "AUTOSTART_ARGS", '"main.py"')
    monkeypatch.setattr(util, "SERVICE_DIR", str(home))
    log = RecordLog()
    monkeypatch.setattr(util, "setup_logging", lambda console: log)
    return lnk, log


def wait_worker(timeout=60.0):
    thread = util._AUTOSTART_THREAD
    assert thread is not None, "ensure_autostart started no worker"
    thread.join(timeout)
    assert not thread.is_alive(), "the autostart worker did not finish"


# -- F32: the command itself --------------------------------------------------

def test_command_doubles_apostrophes_in_every_path():
    args = '"' + r"C:\O'Brien\main.py" + '"'
    cmd = util.build_autostart_command(
        r"C:\Users\O'Brien\Start Menu\Programs\Startup\VibeForma.lnk",
        r"C:\O'Brien\pythonw.exe", args, r"C:\O'Brien")
    assert r"'C:\Users\O''Brien\Start Menu\Programs\Startup\VibeForma.lnk'" in cmd
    assert r"'C:\O''Brien\pythonw.exe'" in cmd
    assert r"'C:\O''Brien'" in cmd
    assert r"""Arguments='"C:\O''Brien\main.py"'""" in cmd
    assert "'C:\\Users\\O'Brien" not in cmd   # no unescaped literal remains


@pytest.mark.skipif(sys.platform != "win32",
                    reason="PowerShell must create a real .lnk")
def test_apostrophe_path_creates_the_shortcut_for_real(autostart_dirs):
    lnk, log = autostart_dirs
    lnk.parent.mkdir(parents=True)
    (lnk.parent.parent / "pythonw.exe").write_text("", encoding="ascii")

    util.ensure_autostart(True)
    wait_worker()

    assert lnk.is_file(), "PowerShell broke on the apostrophe path"
    assert ("info", "Autostart shortcut created") in log.lines


# -- F32: the log tells the truth ---------------------------------------------

def test_failing_powershell_is_logged_as_not_created(autostart_dirs, monkeypatch):
    lnk, log = autostart_dirs

    def failed_run(args, **kwargs):
        return subprocess.CompletedProcess(args, 1, "", "Cannot bind argument")

    monkeypatch.setattr(util.subprocess, "run", failed_run)

    util.ensure_autostart(True)
    wait_worker()

    assert not lnk.exists()
    assert ("info", "Autostart shortcut created") not in log.lines
    assert any("not created" in text for _level, text in log.lines)


def test_zero_exit_without_the_lnk_is_still_a_failure(autostart_dirs, monkeypatch):
    lnk, log = autostart_dirs

    def lying_run(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(util.subprocess, "run", lying_run)

    util.ensure_autostart(True)
    wait_worker()

    assert not lnk.exists()
    assert ("info", "Autostart shortcut created") not in log.lines
    assert any("not created" in text for _level, text in log.lines)


def test_success_path_creates_the_lnk_and_logs_created(autostart_dirs, monkeypatch):
    lnk, log = autostart_dirs

    def good_run(args, **kwargs):
        lnk.parent.mkdir(parents=True, exist_ok=True)
        lnk.write_text("lnk", encoding="ascii")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(util.subprocess, "run", good_run)

    util.ensure_autostart(True)
    wait_worker()

    assert lnk.is_file()
    assert ("info", "Autostart shortcut created") in log.lines


def test_timeout_is_logged_and_reported_honestly(autostart_dirs, monkeypatch):
    lnk, log = autostart_dirs

    def timeout_run(args, **kwargs):
        raise subprocess.TimeoutExpired(args, 30)

    monkeypatch.setattr(util.subprocess, "run", timeout_run)

    util.ensure_autostart(True)
    wait_worker()

    assert not lnk.exists()
    assert ("info", "Autostart shortcut created") not in log.lines
    assert any("Autostart management" in text for _level, text in log.lines)


def test_removal_deletes_the_lnk(autostart_dirs):
    lnk, log = autostart_dirs
    lnk.parent.mkdir(parents=True)
    lnk.write_text("x", encoding="ascii")

    util.ensure_autostart(False)
    wait_worker()

    assert not lnk.exists()
    assert ("info", "Autostart shortcut removed") in log.lines


# -- F31: the caller never waits ----------------------------------------------

def test_ensure_autostart_returns_before_powershell_finishes(autostart_dirs,
                                                             monkeypatch):
    lnk, log = autostart_dirs
    entered = threading.Event()

    def slow_run(args, **kwargs):
        entered.set()
        time.sleep(2.0)
        lnk.parent.mkdir(parents=True, exist_ok=True)
        lnk.write_text("lnk", encoding="ascii")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(util.subprocess, "run", slow_run)

    started = time.perf_counter()
    util.ensure_autostart(True)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.5, "ensure_autostart blocked the calling thread"
    assert entered.wait(5.0), "the worker never ran PowerShell"
    wait_worker()
    assert lnk.is_file()
    assert ("info", "Autostart shortcut created") in log.lines
