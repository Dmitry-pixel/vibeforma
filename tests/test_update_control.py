"""The header update control: button, status row, the two actions, and the
service side behind them (card-354 F51/F53 regressions)."""
import json
import logging
import subprocess
import threading
import types

import pytest

tk = pytest.importorskip("tkinter")


def _root():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display for a live Tk widget test")
    root.withdraw()
    return root


class _FakeService:
    def __init__(self, state="idle", tag=""):
        self.update_check_state = state
        self.update_check_tag = tag
        self.live = {}
        self.calls = []

    def check_updates_now(self):
        self.calls.append("check")
        self.update_check_state = "checking"

    def apply_pending_update(self):
        self.calls.append("apply")
        self.update_check_state = "applying"
        return True

    def dismiss_pending_update(self):
        self.calls.append("dismiss")
        self.update_check_state = "idle"
        self.update_check_tag = ""


def _tr(key, **kw):
    if kw:
        return key + " " + " ".join(str(value) for value in kw.values())
    return key


@pytest.fixture()
def panel():
    import update_control

    root = _root()
    header = tk.Frame(root)
    header.pack(fill="x")
    search = tk.Frame(root)
    search.pack(fill="x")
    svc = _FakeService()
    control = update_control.UpdateControl(
        header, svc=svc, tr=_tr, px=lambda n: n, version="0.4.2",
        bg="#16181D", fg="#D5D9E0", dim="#9AA3B0",
        field_bg="#22262E", accent="#2E86DE", before=search)
    control.refresh()
    root.update_idletasks()
    yield root, svc, control
    root.destroy()


def test_button_starts_idle_in_the_header(panel):
    _root_, _svc, control = panel
    assert control.button.cget("text") == "updates.check"
    assert str(control.button.cget("state")) == "normal"
    assert control.version == "0.4.2"


def test_idle_hides_the_status_row(panel):
    _root_, _svc, control = panel
    assert control.row.winfo_manager() == ""


def test_check_button_asks_the_service(panel):
    _root_, svc, control = panel
    control.button.invoke()
    assert svc.calls == ["check"]
    assert control.status.cget("text") == "updates.checking"
    assert str(control.button.cget("state")) == "disabled"


def test_checking_disables_the_button(panel):
    _root_, svc, control = panel
    svc.update_check_state = "checking"
    control.refresh()
    assert control.row.winfo_manager() == "pack"
    assert control.status.cget("text") == "updates.checking"
    assert str(control.button.cget("state")) == "disabled"
    assert control.button.cget("text") == "updates.checking"
    assert control.download.winfo_manager() == ""


def test_latest_reports_the_running_version(panel):
    _root_, svc, control = panel
    svc.update_check_state = "latest"
    svc.update_check_tag = "0.4.2"
    control.refresh()
    assert control.status.cget("text") == "updates.latest 0.4.2"
    assert str(control.button.cget("state")) == "normal"
    assert control.download.winfo_manager() == ""


def test_found_offers_download_and_later(panel):
    _root_, svc, control = panel
    svc.update_check_state = "found"
    svc.update_check_tag = "v0.4.3"
    control.refresh()
    assert control.status.cget("text") == "updates.available v0.4.3"
    assert control.download.winfo_manager() == "pack"
    assert control.later.winfo_manager() == "pack"


def test_download_and_later_call_the_service(panel):
    _root_, svc, control = panel
    svc.update_check_state = "found"
    svc.update_check_tag = "v0.4.3"
    control.refresh()

    control.download.invoke()

    assert svc.calls == ["apply"]
    assert control.status.cget("text") == "updates.applying v0.4.3"
    assert str(control.button.cget("state")) == "disabled"

    svc.update_check_state = "found"
    svc.update_check_tag = "v0.4.3"
    control.refresh()
    control.later.invoke()

    assert svc.calls == ["apply", "dismiss"]
    assert control.row.winfo_manager() == ""


def test_deferred_keeps_the_offer_visible(panel):
    _root_, svc, control = panel
    svc.update_check_state = "deferred"
    svc.update_check_tag = "v0.4.3"
    control.refresh()
    assert control.status.cget("text") == "updates.deferred"
    assert control.download.winfo_manager() == "pack"
    assert control.later.winfo_manager() == "pack"
    assert str(control.button.cget("state")) == "normal"


def test_source_checkout_explains_and_keeps_the_button(panel):
    _root_, svc, control = panel
    svc.update_check_state = "source_checkout"
    svc.update_check_tag = "v0.4.4"
    control.refresh()
    assert control.status.cget("text") == "updates.source_checkout"
    assert control.row.winfo_manager() == "pack"
    assert control.download.winfo_manager() == ""
    assert control.later.winfo_manager() == ""
    assert str(control.button.cget("state")) == "normal"


def test_applying_disables_the_button(panel):
    _root_, svc, control = panel
    svc.update_check_state = "applying"
    svc.update_check_tag = "v0.4.3"
    control.refresh()
    assert control.status.cget("text") == "updates.applying v0.4.3"
    assert str(control.button.cget("state")) == "disabled"
    assert control.download.winfo_manager() == ""


# -- the running row: a spinner and the install clock ------------------------
def test_a_checking_row_spins(panel):
    root, svc, control = panel
    svc.update_check_state = "checking"
    control.refresh()
    root.update_idletasks()
    assert control.spinner.winfo_manager() == "pack"
    svc.update_check_state = "latest"
    svc.update_check_tag = "0.4.2"
    control.refresh()
    root.update_idletasks()
    assert control.spinner.winfo_manager() == ""
    assert control._spinning is False


def test_applying_names_the_download_and_spins(panel):
    _root_, svc, control = panel
    svc.update_check_state = "applying"
    svc.update_check_tag = "v0.4.3"
    control.refresh()
    assert control.button.cget("text") == "updates.applying_button"
    assert control.spinner.winfo_manager() == "pack"


def test_applying_counts_the_clock_from_the_published_stamp(panel):
    import time

    _root_, svc, control = panel
    svc.update_check_state = "applying"
    svc.update_check_tag = "v0.4.3"
    svc.live["update_started"] = time.monotonic() - 65
    control.refresh()
    text = control.status.cget("text")
    assert text.startswith("updates.applying v0.4.3")
    assert text.endswith("01:05")


def test_format_elapsed_reads_minutes_and_hours():
    import update_control

    assert update_control.format_elapsed(0) == "00:00"
    assert update_control.format_elapsed(65) == "01:05"
    assert update_control.format_elapsed(3661) == "1:01:01"
    assert update_control.format_elapsed(-5) == "00:00"


def test_error_and_install_failed_are_shown(panel):
    _root_, svc, control = panel
    svc.update_check_state = "error"
    control.refresh()
    assert control.status.cget("text") == "updates.failed"
    assert control.row.winfo_manager() == "pack"
    assert control.download.winfo_manager() == ""

    svc.update_check_state = "install_failed"
    svc.update_check_tag = "v0.4.3"
    control.refresh()
    assert control.status.cget("text") == "updates.install_failed v0.4.3"
    assert control.download.winfo_manager() == ""


def test_installed_no_restart_has_its_own_line(panel):
    """F55: the panel row for a relaunch that never started must name the
    installed-but-not-restarted state, not the install failure."""
    _root_, svc, control = panel
    svc.update_check_state = "installed_no_restart"
    svc.update_check_tag = "v0.4.3"
    control.refresh()
    assert control.status.cget("text") == "updates.installed_no_restart v0.4.3"
    assert control.row.winfo_manager() == "pack"
    assert control.download.winfo_manager() == ""
    assert str(control.button.cget("state")) == "normal"


# ---------------------------------------------------------------------------
# Service side behind the control (no Tk needed). The network, the bootstrap
# process and the restart worker are all faked: nothing is downloaded and
# nothing is installed here.
RELEASE = {
    "tag": "v9.9.9",
    "version": (9, 9, 9),
    "zip": "https://test/VibeForma-9.9.9.zip",
    "sums": "https://test/SHA256SUMS",
}


def _service():
    import config
    import main

    cfg = dict(config.DEFAULTS)
    cfg["auto_update"] = "notify"
    log = logging.getLogger("test-update-control-service")
    log.addHandler(logging.NullHandler())
    svc = main.Service(cfg, log)
    svc.state = main.STATE_IDLE
    return svc


class _SyncThread:
    """threading.Thread stand-in: start() runs the target on the spot."""

    def __init__(self, target=None, args=(), kwargs=None, daemon=None):
        self._target = target
        self._args = tuple(args or ())
        self._kwargs = dict(kwargs or {})

    def start(self):
        self._target(*self._args, **self._kwargs)

    def join(self, timeout=None):
        pass  # start() already finished the target


def _inline_threads(monkeypatch):
    from vibeforma import update_ops

    monkeypatch.setattr(update_ops, "threading",
                        types.SimpleNamespace(Thread=_SyncThread,
                                              Event=threading.Event))


def _fake_release_bytes(monkeypatch):
    import hashlib

    import updater

    payload = b"release-bytes"
    digest = hashlib.sha256(payload).hexdigest()

    def fake_download(url, dest, timeout=300):
        if url.endswith(".zip"):
            with open(dest, "wb") as handle:
                handle.write(payload)
        else:
            with open(dest, "w", encoding="ascii") as handle:
                handle.write(digest + "  VibeForma-9.9.9.zip\n")

    monkeypatch.setattr(updater, "download_file", fake_download)


class _Proc:
    """subprocess.Popen stand-in; once=True makes the first timed wait time out."""

    pid = 4321

    def __init__(self, once=False, returncode=0):
        self._times_out = once
        self._returncode = returncode
        self.returncode = None
        self.kills = []

    def communicate(self, timeout=None):
        if self._times_out and timeout is not None:
            self._times_out = False
            raise subprocess.TimeoutExpired(["powershell"], timeout)
        self.returncode = self._returncode
        return ("out", "err")

    def kill(self):
        self.kills.append("kill")


def _install_service_dir(monkeypatch, tmp_path, marker):
    from vibeforma import update_ops

    service_dir = tmp_path / "svc"
    service_dir.mkdir(exist_ok=True)
    (service_dir / update_ops.INSTALL_MARKER_NAME).write_text(
        json.dumps(marker), encoding="ascii")
    monkeypatch.setattr(update_ops, "SERVICE_DIR", str(service_dir))
    return service_dir


def _fake_bootstrap(monkeypatch, proc):
    from vibeforma import update_ops

    calls = []

    def fake_popen(cmd, **kwargs):
        calls.append(("popen", list(cmd)))
        return proc

    def fake_run(cmd, **kwargs):
        calls.append(("run", list(cmd)))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(update_ops.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(update_ops.subprocess, "run", fake_run)
    return calls


def _start_update(monkeypatch, svc, calls_restart):
    monkeypatch.setattr(svc, "_source_checkout", lambda: False)
    monkeypatch.setattr(svc, "_restart_after_update",
                        lambda tag: calls_restart.append(tag))
    svc.pending_update = dict(RELEASE)
    assert svc.apply_pending_update() is True


def test_manual_check_survives_a_non_oserror_failure(monkeypatch):
    """F51: IncompleteRead is not OSError. The manual check still runs in a
    worker thread, and that thread must not die first: the header would stay
    "checking" with a disabled button until a successful pass or a restart."""
    import http.client

    def broken():
        raise http.client.IncompleteRead(b"partial response")

    import updater

    monkeypatch.setattr(updater, "latest_release", broken)
    _inline_threads(monkeypatch)
    svc = _service()

    svc.check_updates_now()

    assert svc.update_check_state == "error"
    assert svc.update_check_tag == ""

    # a background failure keeps the old clearing rule: error returns to idle
    svc.check_updates()
    assert svc.update_check_state == "idle"


def test_install_timeout_kills_the_tree_and_the_marker_decides(monkeypatch, tmp_path):
    """F53: the timeout must kill the whole process tree and return the
    worker. A bootstrap that finished the install but lingered in a child
    process is a success (the marker says so), not install_failed."""
    _install_service_dir(monkeypatch, tmp_path,
                         {"complete": True, "version": "9.9.9"})
    calls = _fake_bootstrap(monkeypatch, _Proc(once=True))
    _fake_release_bytes(monkeypatch)
    _inline_threads(monkeypatch)
    svc = _service()
    restarts = []
    _start_update(monkeypatch, svc, restarts)

    taskkills = [argv for kind, argv in calls if kind == "run"]
    assert taskkills, "the timeout must kill the process tree"
    assert taskkills[0][0] == "taskkill"
    assert "/T" in taskkills[0] and "/F" in taskkills[0]
    assert "4321" in taskkills[0]
    assert restarts == ["v9.9.9"]
    assert svc.update_check_state == "idle"
    assert svc.pending_update is None
    assert svc._update_busy is False
    assert svc.state == "idle"


def test_install_timeout_without_a_finished_install_reports_failure(monkeypatch,
                                                                    tmp_path):
    """F53, the other half: the marker decides, not the timeout. The marker
    the bootstrap left says incomplete, so this stays a failure with the
    guard set, the worker returned and the tree killed."""
    _install_service_dir(monkeypatch, tmp_path,
                         {"complete": False, "version": "9.9.9"})
    calls = _fake_bootstrap(monkeypatch, _Proc(once=True))
    _fake_release_bytes(monkeypatch)
    _inline_threads(monkeypatch)
    svc = _service()
    restarts = []
    _start_update(monkeypatch, svc, restarts)

    assert [argv for kind, argv in calls if kind == "run"]
    assert restarts == []
    assert svc.update_check_state == "install_failed"
    assert svc._update_failed is True
    assert svc.pending_update["tag"] == "v9.9.9"
    assert svc._update_busy is False
    assert svc.state == "idle"


def test_bootstrap_return_code_still_decides_without_a_timeout(monkeypatch, tmp_path):
    """The Popen rewrite keeps the plain outcome: exit 0 installs and
    restarts, a non-zero exit is the same failure the old code reported."""
    _install_service_dir(monkeypatch, tmp_path,
                         {"complete": False, "version": "1.0.0"})
    _fake_bootstrap(monkeypatch, _Proc(once=False, returncode=0))
    _fake_release_bytes(monkeypatch)
    _inline_threads(monkeypatch)
    svc = _service()
    restarts = []
    _start_update(monkeypatch, svc, restarts)

    assert restarts == ["v9.9.9"]
    assert svc.update_check_state == "idle"

    # and a non-zero exit fails without touching the marker
    _fake_bootstrap(monkeypatch, _Proc(once=False, returncode=3))
    _install_service_dir(monkeypatch, tmp_path,
                         {"complete": True, "version": "9.9.9"})
    svc2 = _service()
    restarts2 = []
    _start_update(monkeypatch, svc2, restarts2)

    assert restarts2 == []
    assert svc2.update_check_state == "install_failed"


def test_installed_but_not_restarted_is_not_install_failed(monkeypatch, tmp_path):
    """F55 end to end: the bootstrap exits 0 (installed), the relaunch spawn
    fails; the state must be installed_no_restart, the pending release is
    gone, the service stays up and the guard still blocks auto retries."""
    _install_service_dir(monkeypatch, tmp_path,
                         {"complete": False, "version": "1.0.0"})
    _fake_bootstrap(monkeypatch, _Proc(once=False, returncode=0))
    _fake_release_bytes(monkeypatch)
    _inline_threads(monkeypatch)
    svc = _service()
    monkeypatch.setattr(svc, "_source_checkout", lambda: False)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    monkeypatch.setattr(svc, "_pythonw_path", lambda: None)
    stopped = []
    monkeypatch.setattr(svc, "shutdown", lambda: stopped.append(True))
    svc.pending_update = dict(RELEASE)

    assert svc.apply_pending_update() is True

    assert svc.update_check_state == "installed_no_restart"
    assert svc.pending_update is None
    assert svc._update_failed is True
    assert svc._update_busy is False
    assert svc.state == "idle"
    assert not stopped
