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
