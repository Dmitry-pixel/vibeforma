"""Installer logic with a substituted subprocess (no venv, pip or network)."""
import json
import os
import shutil
import subprocess
import sys

import pytest

import install


def test_detect_compute_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(install.shutil, "which", lambda _name: None)

    assert install.detect_compute(False) == ("cpu", "int8")


def test_detect_compute_uses_cuda_when_nvidia_smi_exists(monkeypatch):
    monkeypatch.setattr(install.shutil, "which", lambda _name: "C:/nvidia-smi.exe")

    assert install.detect_compute(False) == ("cuda", "float16")


def test_force_cpu_wins(monkeypatch):
    monkeypatch.setattr(install.shutil, "which", lambda _name: "C:/nvidia-smi.exe")

    assert install.detect_compute(True) == ("cpu", "int8")


@pytest.mark.windows
def test_unknown_model_is_rejected(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", [
        "install.py", "--model", "bogus", "--target", str(tmp_path / "vf"),
        "--log", str(tmp_path / "install.log")])

    assert install.main() == 1
    assert "Unknown model" in capsys.readouterr().out


@pytest.mark.windows
def test_dry_run_writes_nothing(monkeypatch, tmp_path):
    target = tmp_path / "vf"
    monkeypatch.setattr(sys, "argv", [
        "install.py", "--dry-run", "--model", "small", "--target", str(target),
        "--log", str(tmp_path / "install.log")])

    assert install.main() == 0
    assert not target.exists()


@pytest.mark.windows
def test_dry_run_without_log_creates_no_log_folder(monkeypatch, tmp_path):
    local = tmp_path / "local"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setattr(sys, "argv", [
        "install.py", "--dry-run", "--model", "small",
        "--target", str(tmp_path / "vf")])

    assert install.main() == 0
    assert not (local / "VibeForma").exists()


@pytest.mark.windows
def test_install_uses_the_substituted_subprocess(monkeypatch, tmp_path):
    target = tmp_path / "vf"
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(install.subprocess, "run", fake_run)
    monkeypatch.setattr(install, "write_uninstall_entry", lambda *a, **k: True)
    monkeypatch.setattr(sys, "argv", [
        "install.py", "--model", "small", "--target", str(target),
        "--no-run", "--log", str(tmp_path / "install.log")])

    assert install.main() == 0

    assert (target / "config.json").exists()
    assert (target / "main.py").exists()
    assert (target / "test_ru.wav").exists()
    flat = [" ".join(str(part) for part in call)
            for call in calls if isinstance(call, list)]
    assert any("-m pip install" in line for line in flat)
    assert any("-m venv" in line for line in flat)
    assert any("powershell" in line for line in flat)


class RecordingLog:
    """Collects the lines the installer would print; writes no file."""

    def __init__(self):
        self.lines = []

    def write(self, message=""):
        self.lines.append(message)


# -- the GigaAM dependency step (card-398) ----------------------------------

# the step asks the .venv interpreter, never the installer's own run
PROBE = ["vp.exe", "-c", "import sys; print('%d.%d' % sys.version_info[:2])"]
CPU_INDEX = ["--extra-index-url", "https://download.pytorch.org/whl/cpu"]


def test_gigaam_step_is_skipped_below_python_311(monkeypatch, tmp_path):
    """The installer runs 3.14 here: the 3.10 answer belongs to the .venv."""
    import install_steps

    ran = []

    def fake_run(cmd, log, **kwargs):
        ran.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "3.10\n", "")

    monkeypatch.setattr(install_steps, "run_logged", fake_run)
    log = RecordingLog()

    assert install.gigaam_install(str(tmp_path), "vp.exe", log) is True

    assert ran == [PROBE]
    assert install_steps.GIGAAM_SKIP_LINE in log.lines
    assert install_steps.GIGAAM_SKIP_LINE == (
        "GigaAM: Python 3.11+ required, step skipped")


def test_gigaam_step_installs_the_lock_with_the_target_python(
        monkeypatch, tmp_path):
    import install_steps

    seen = []

    def fake_run(cmd, log, **kwargs):
        seen.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "3.11\n", "")

    monkeypatch.setattr(install_steps, "run_logged", fake_run)
    log = RecordingLog()

    assert install.gigaam_install(str(tmp_path), "vp.exe", log) is True

    assert seen == [PROBE, ["vp.exe", "-m", "pip", "install",
                            "--disable-pip-version-check", "-r",
                            str(tmp_path / "requirements-gigaam.txt"),
                            *CPU_INDEX]]
    # a successful step writes no warning of its own
    assert log.lines == []


def test_gigaam_step_reads_the_venv_not_the_installer_version(
        monkeypatch, tmp_path):
    """An installer on 3.10 still installs when the reused .venv is 3.11+."""
    import install_steps

    monkeypatch.setattr(install_steps.sys, "version_info", (3, 10, 14))
    seen = []

    def fake_run(cmd, log, **kwargs):
        seen.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "3.11\n", "")

    monkeypatch.setattr(install_steps, "run_logged", fake_run)
    log = RecordingLog()

    assert install.gigaam_install(str(tmp_path), "vp.exe", log) is True

    assert seen[0] == PROBE
    assert "requirements-gigaam.txt" in " ".join(seen[1])
    assert install_steps.GIGAAM_SKIP_LINE not in log.lines


def test_gigaam_step_failure_is_a_warning_not_a_stop(monkeypatch, tmp_path):
    import install_core
    import install_steps

    def boom(cmd, log, **kwargs):
        if "-c" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "3.11\n", "")
        raise install_core.CommandFailed("pip install -r ...", 1, "no wheel")

    monkeypatch.setattr(install_steps, "run_logged", boom)
    log = RecordingLog()

    assert install.gigaam_install(str(tmp_path), "vp.exe", log) is False

    warning = next(line for line in log.lines
                   if "GigaAM dependencies were not installed" in line)
    assert "command exited with code 1" in warning
    assert "Whisper" in warning


def test_a_failed_version_probe_skips_pip(monkeypatch, tmp_path):
    """An unanswerable probe is soft: no pip call, a named warning, no raise."""
    import install_core
    import install_steps

    ran = []

    def boom(cmd, log, **kwargs):
        ran.append(list(cmd))
        raise install_core.CommandFailed(PROBE[2], 1, "no such file")

    monkeypatch.setattr(install_steps, "run_logged", boom)
    log = RecordingLog()

    assert install.gigaam_install(str(tmp_path), "vp.exe", log) is False

    assert ran == [PROBE]
    warning = next(line for line in log.lines
                   if "GigaAM dependencies were not installed" in line)
    assert "command exited with code 1" in warning
    assert "Whisper" in warning


def test_garbage_from_the_probe_is_a_warning_not_a_stop(monkeypatch, tmp_path):
    """A probe that answers something unparsable never reaches pip either."""
    import install_steps

    monkeypatch.setattr(
        install_steps, "run_logged",
        lambda cmd, log, **kwargs: subprocess.CompletedProcess(cmd, 0, "", ""))
    log = RecordingLog()

    assert install.gigaam_install(str(tmp_path), "vp.exe", log) is False

    assert any("GigaAM dependencies were not installed" in line
               for line in log.lines)
    assert install_steps.GIGAAM_SKIP_LINE not in log.lines


@pytest.mark.windows
def test_the_gigaam_step_runs_after_the_base_dependencies(
        monkeypatch, tmp_path):
    target = tmp_path / "vf"
    calls = []

    def fake_run(args, **kwargs):
        calls.append(" ".join(str(part) for part in args))
        if "-c" in args:
            return subprocess.CompletedProcess(args, 0, "3.11\n", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(install.subprocess, "run", fake_run)
    monkeypatch.setattr(install, "write_uninstall_entry", lambda *a, **k: True)
    monkeypatch.setattr(install, "detect_compute", lambda cpu: ("cpu", "int8"))
    monkeypatch.setattr(sys, "argv", [
        "install.py", "--model", "small", "--target", str(target),
        "--no-run", "--log", str(tmp_path / "install.log")])

    assert install.main() == 0

    base_at = next(i for i, line in enumerate(calls)
                   if "requirements.txt" in line
                   and "requirements-gigaam" not in line)
    gigaam_at = next(i for i, line in enumerate(calls)
                     if "requirements-gigaam.txt" in line)
    assert base_at < gigaam_at
    text = (tmp_path / "install.log").read_text(encoding="utf-8")
    assert "[step] GigaAM (pip)" in text


@pytest.mark.windows
def test_selftest_flag_runs_the_service_gate(monkeypatch, tmp_path):
    target = tmp_path / "vf"
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(install.subprocess, "run", fake_run)
    monkeypatch.setattr(install, "write_uninstall_entry", lambda *a, **k: True)
    monkeypatch.setattr(sys, "argv", [
        "install.py", "--model", "small", "--target", str(target),
        "--no-run", "--selftest", "--log", str(tmp_path / "install.log")])

    assert install.main() == 0

    flat = [" ".join(str(part) for part in call)
            for call in calls if isinstance(call, list)]
    assert any("main.py --selftest" in line for line in flat)


def test_default_log_path_fresh_logs_lives_outside_the_target(tmp_path, monkeypatch):
    """The default log must not sit in the target: a failed run deletes it."""
    local = tmp_path / "localappdata"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    target = tmp_path / "vf"

    default = os.path.abspath(install.log_path_default())

    assert default.endswith(os.path.join("logs", install.INSTALL_LOG_NAME))
    assert default.startswith(os.path.abspath(str(local)))
    assert os.path.commonpath([default, os.path.abspath(str(target))]) \
        != os.path.abspath(str(target))


@pytest.mark.windows
def test_default_log_fresh_logs_is_not_written_into_the_target(
        monkeypatch, tmp_path):
    local = tmp_path / "localappdata"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    target = tmp_path / "vf"
    monkeypatch.setattr(sys, "argv", [
        "install.py", "--model", "small", "--language", "xx",
        "--target", str(target), "--no-run"])

    assert install.main() == 1

    assert not target.exists()
    assert not (target / "logs").exists()
    assert (local / "VibeForma" / "logs" / "install.log").is_file()


def test_log_close_fresh_logs_releases_a_log_inside_the_target(tmp_path):
    """An open handle keeps logs/install.log locked, so rmtree cannot pass."""
    target = tmp_path / "vf"
    log = install.InstallLog(os.path.join(str(target), "logs", "install.log"))
    log.start()
    log.write("written inside the target")

    log.close()
    log.close()          # safe on a repeated call
    unstarted = install.InstallLog(os.path.join(str(tmp_path), "idle.log"))
    unstarted.close()    # safe before start()

    shutil.rmtree(str(target))
    assert not target.exists()


def test_log_close_fresh_logs_keeps_the_lines_written_while_closed(tmp_path):
    path = tmp_path / "install.log"
    log = install.InstallLog(str(path))
    log.start()
    log.write("before the cleanup")
    log.close()
    log.write("buffered during the cleanup")
    log.start()
    log.write("after the cleanup")
    log.close()

    text = path.read_text(encoding="utf-8")
    assert text.index("before the cleanup") < text.index("buffered during the cleanup")
    assert text.index("buffered during the cleanup") < text.index("after the cleanup")


def test_run_logged_reads_children_as_utf8_utf_paths(monkeypatch):
    """The pipe must be UTF-8: a Cyrillic path echoed by pip/venv is UTF-8."""
    import install_core

    seen = []

    def fake_run(args, **kwargs):
        seen.append(kwargs)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(install_core.subprocess, "run", fake_run)

    install.run_logged([sys.executable, "-c", "pass"], install.InstallLog(persist=False))

    kwargs = seen[0]
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert kwargs["text"] is True or kwargs.get("universal_newlines") is True
    expected = dict(os.environ)
    expected["PYTHONIOENCODING"] = "utf-8"
    assert kwargs["env"] == expected


def test_run_logged_augments_a_given_env_utf_paths(monkeypatch):
    """A caller-supplied env is extended with PYTHONIOENCODING, not replaced."""
    import install_core

    seen = []

    def fake_run(args, **kwargs):
        seen.append(kwargs)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(install_core.subprocess, "run", fake_run)

    install.run_logged([sys.executable, "-c", "pass"],
                       install.InstallLog(persist=False), env={"VF_ONLY": "1"})

    assert seen[0]["env"] == {"VF_ONLY": "1", "PYTHONIOENCODING": "utf-8"}


def test_run_logged_decodes_cyrillic_without_error_utf_paths():
    """No UnicodeDecodeError on a cp1251 locale: 0x90 is undefined there."""
    code = "import sys; sys.stdout.buffer.write(sys.argv[1].encode('utf-8'))"
    cyrillic = "\u0410\u043d\u0430\u0442\u043e\u043b\u0438\u0439"

    result = install.run_logged([sys.executable, "-c", code, cyrillic],
                                install.InstallLog(persist=False))

    assert result.stdout.strip() == cyrillic


# ---------------------------------------------------------------------------
# card-354 F52: config.json may name a CT2 model folder (or a repo id whose
# snapshot sits in the shared Hugging Face cache). An unattended update runs
# without --model and must keep that value: no dialog, no catalog default
# download, no disk reservation for a model that is already on disk. Nothing
# here touches the network: the heavy steps are recorders, the subprocess is
# substituted.
def _local_model_update_run(monkeypatch, tmp_path, configured_model):
    """Run an unattended update over an install whose config names a model;
    return (rc, target, step names that ran)."""
    target = tmp_path / "vf"
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps({"model": configured_model, "language": "en"}),
        encoding="utf-8")
    (target / install.INSTALL_MARKER).write_text("{}", encoding="ascii")

    seen = []

    def record(name, result=None):
        def _fake(*args, **kwargs):
            seen.append(name)
            return result

        return _fake

    def fake_run(args, **kwargs):
        seen.append("subprocess")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(install, "choose_setup",
                        record("choose_setup",
                               {"model": "small", "language": "en"}))
    monkeypatch.setattr(install, "default_model", record("default_model", "small"))
    monkeypatch.setattr(install, "check_disk", record("check_disk", 1))
    monkeypatch.setattr(install, "model_step", record("model_step"))
    monkeypatch.setattr(install, "ask_console", record("ask_console", True))
    monkeypatch.setattr(install.subprocess, "run", fake_run)
    monkeypatch.setattr(install, "write_uninstall_entry", lambda *a, **k: True)
    monkeypatch.setattr(sys, "argv", [
        "install.py", "--target", str(target), "--no-run",
        "--log", str(tmp_path / "install.log")])

    return install.main(), target, seen


@pytest.mark.windows
def test_update_keeps_a_configured_ct2_folder(monkeypatch, tmp_path):
    model_dir = tmp_path / "my-models" / "my-ct2"
    model_dir.mkdir(parents=True)
    (model_dir / "model.bin").write_bytes(b"weights")

    rc, target, seen = _local_model_update_run(monkeypatch, tmp_path, str(model_dir))

    assert rc == 0
    for name in ("choose_setup", "default_model", "check_disk", "model_step"):
        assert name not in seen, f"{name} ran for a model already on disk"
    marker = json.loads((target / install.INSTALL_MARKER).read_text(encoding="utf-8"))
    assert marker["model"] == str(model_dir)
    assert marker["complete"] is True
    config = json.loads((target / "config.json").read_text(encoding="utf-8"))
    assert config["model"] == str(model_dir)


@pytest.mark.windows
def test_update_keeps_a_repo_id_cached_by_hugging_face(monkeypatch, tmp_path):
    cache = tmp_path / "hf-cache"
    snapshot = cache / "models--someone--my-repo" / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").write_bytes(b"weights")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))

    rc, target, seen = _local_model_update_run(monkeypatch, tmp_path,
                                               "someone/my-repo")

    assert rc == 0
    for name in ("choose_setup", "default_model", "check_disk", "model_step"):
        assert name not in seen, f"{name} ran for a cached repo id"
    marker = json.loads((target / install.INSTALL_MARKER).read_text(encoding="utf-8"))
    assert marker["model"] == "someone/my-repo"


@pytest.mark.windows
def test_a_missing_model_folder_still_takes_the_normal_path(monkeypatch, tmp_path):
    """A folder value whose model.bin is gone is not a local model: the
    update must not silently keep a broken value out of the disk gate."""
    gone = tmp_path / "my-models" / "gone-ct2"

    rc, _target, seen = _local_model_update_run(monkeypatch, tmp_path, str(gone))

    assert rc == 0
    assert "choose_setup" in seen   # unattended: it falls back to the default
    assert "check_disk" in seen
    assert "model_step" in seen


@pytest.mark.windows
def test_dry_run_with_a_folder_config_plans_without_crashing(monkeypatch, tmp_path):
    model_dir = tmp_path / "my-models" / "my-ct2"
    model_dir.mkdir(parents=True)
    (model_dir / "model.bin").write_bytes(b"weights")
    target = tmp_path / "vf"
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps({"model": str(model_dir)}), encoding="utf-8")
    (target / install.INSTALL_MARKER).write_text("{}", encoding="ascii")
    monkeypatch.setattr(sys, "argv", [
        "install.py", "--dry-run", "--target", str(target),
        "--log", str(tmp_path / "install.log")])

    assert install.main() == 0


# ---------------------------------------------------------------------------
# card-403: a service run from the sources keeps its runtime next to the code
# (app/config.py puts DATA_DIR in app/), so copy_app must take the product
# entries and leave config.json, statistics, history, locks, logs, models and
# recorded audio behind. The target config comes from the config step.
def live_source(tmp_path):
    """An app/ tree that ran once: the product entries plus its runtime state."""
    source = tmp_path / "src"
    (source / "assets").mkdir(parents=True)
    (source / "assets" / "icon.ico").write_text("icon", encoding="utf-8")
    (source / "main.py").write_text("print('main')\n", encoding="utf-8")
    (source / "uninstall.py").write_text("print('uninstall')\n", encoding="utf-8")
    (source / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    (source / "config.json").write_text(
        json.dumps({"model": "large-v3", "language": "ru"}), encoding="utf-8")
    (source / "stats.json").write_text('{"words": 10}', encoding="utf-8")
    (source / "history.jsonl").write_text('{"text": "x"}\n', encoding="utf-8")
    (source / "corrections.json").write_text("{}", encoding="utf-8")
    (source / "service.lock").write_text("1234", encoding="utf-8")
    (source / "status.json").write_text("{}", encoding="utf-8")
    (source / "location.json").write_text("{}", encoding="utf-8")
    (source / "history_audio").mkdir()
    (source / "history_audio" / "x.wav").write_bytes(b"RIFF")
    (source / "logs").mkdir()
    (source / "logs" / "app.log").write_text("log", encoding="utf-8")
    (source / "models").mkdir()
    return source


def fake_installer_run(args, **kwargs):
    out = "3.11\n" if "-c" in args else ""
    return subprocess.CompletedProcess(args, 0, out, "")


def quiet_install(monkeypatch, target, tmp_path):
    """Substitute the subprocess and the side-effect steps of install.main."""
    monkeypatch.setattr(install.subprocess, "run", fake_installer_run)
    monkeypatch.setattr(install, "write_uninstall_entry", lambda *a, **k: True)
    monkeypatch.setattr(install, "detect_compute", lambda cpu: ("cpu", "int8"))
    monkeypatch.setattr(install, "windows_language", lambda: "en")
    monkeypatch.setattr(sys, "argv", [
        "install.py", "--model", "small", "--target", str(target),
        "--no-run", "--log", str(tmp_path / "install.log")])
    return install.main()


@pytest.mark.windows
def test_copy_app_takes_the_product_not_the_whole_source_tree(
        monkeypatch, tmp_path):
    import install_steps

    source = live_source(tmp_path)
    monkeypatch.setattr(install_steps, "APP_DIR", str(source))
    target = tmp_path / "vf"

    install_steps.copy_app(str(target))

    names = set(os.listdir(str(target)))
    assert {"main.py", "uninstall.py", "requirements.txt", "assets"} <= names
    assert (target / "assets" / "icon.ico").is_file()
    for name in ("config.json", "stats.json", "history.jsonl",
                 "corrections.json", "service.lock", "status.json",
                 "location.json", "history_audio", "logs", "models"):
        assert name not in names, f"{name} came from the source's runtime"


@pytest.mark.windows
def test_a_fresh_target_gets_the_config_step_not_the_source_config(
        monkeypatch, tmp_path):
    import install_steps

    source = live_source(tmp_path)
    monkeypatch.setattr(install_steps, "APP_DIR", str(source))
    target = tmp_path / "vf"

    assert quiet_install(monkeypatch, target, tmp_path) == 0

    cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
    assert cfg["model"] == "small"
    assert cfg["device"] == "cpu"
    assert cfg["compute_type"] == "int8"
    assert cfg["language"] == "en"


@pytest.mark.windows
def test_a_reinstall_keeps_the_targets_model_and_language(
        monkeypatch, tmp_path):
    import install_steps

    source = live_source(tmp_path)
    monkeypatch.setattr(install_steps, "APP_DIR", str(source))
    target = tmp_path / "vf"
    target.mkdir()
    (target / "main.py").write_text("old main\n", encoding="utf-8")
    (target / "run.cmd").write_text("old run\n", encoding="utf-8")
    (target / "config.json").write_text(json.dumps({
        "model": "large-v3", "device": "cuda", "compute_type": "float16",
        "language": "ru"}), encoding="utf-8")

    assert quiet_install(monkeypatch, target, tmp_path) == 0

    cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
    assert cfg["model"] == "large-v3"
    assert cfg["language"] == "ru"
    # the code is the product's, the device is fixed by the machine
    assert (target / "main.py").read_text(encoding="utf-8") == "print('main')\n"
    assert cfg["device"] == "cpu"
    assert cfg["compute_type"] == "int8"
