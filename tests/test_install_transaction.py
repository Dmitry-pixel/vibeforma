"""Installer as a transaction: preflight, stop on first error, log, rollback."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import install
import uninstall
from install_env import (
    KEEP_DATA_DIRS,
    KEEP_DATA_FILES,
    KEEP_DATA_LEFTOVERS,
    target_state,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolate_installer(monkeypatch):
    """Never touch the real old folder or the real Settings > Apps key."""
    monkeypatch.setattr(install, "legacy_detected", lambda path=None: None)
    monkeypatch.setattr(install, "write_uninstall_entry", lambda *a, **k: True)


class FakeRun:
    """Stand-in for subprocess.run: green unless a marker matches a failure."""

    def __init__(self, failures=(), on_call=None, venv_python="3.11.9"):
        self.calls = []
        self.failures = list(failures)
        self.on_call = on_call
        self.venv_python = venv_python

    def __call__(self, args, **kwargs):
        args = list(args)
        self.calls.append(args)
        line = " ".join(str(part) for part in args)
        # a -c probe answers like the child would; the GigaAM step reads the
        # version of the .venv interpreter from it
        out = f"{self.venv_python}\n" if "-c" in args else ""
        if self.on_call is not None:
            self.on_call(args, line)
        for marker, code, message in self.failures:
            if marker in line:
                return subprocess.CompletedProcess(args, code, "", message)
        return subprocess.CompletedProcess(args, 0, out, "")


def install_argv(monkeypatch, target, log, *extra):
    monkeypatch.setattr(sys, "argv", [
        "install.py", "--model", "small", "--target", str(target),
        "--no-run", "--log", str(log), *extra])


def flat_calls(fake):
    return [" ".join(str(part) for part in call) for call in fake.calls]


def shortcuts_called(fake):
    return any("powershell" in line for line in flat_calls(fake))


def venv_probe(target):
    """Create the venv marker a successful `python -m venv` would create."""
    vp = target / ".venv" / "Scripts" / "python.exe"
    vp.parent.mkdir(parents=True, exist_ok=True)
    vp.write_text("", encoding="ascii")
    return vp


@pytest.mark.parametrize("marker,title", [
    ("-m pip install", "Dependencies (pip)"),
    ("local_dir=dest", "Model small"),
])
@pytest.mark.windows
def test_failure_stops_before_shortcuts_and_launch(
        monkeypatch, tmp_path, capsys, marker, title):
    target, log = tmp_path / "vf", tmp_path / "install.log"
    install_argv(monkeypatch, target, log)
    fake = FakeRun(failures=[(marker, 1, "ERROR: simulated failure")])
    monkeypatch.setattr(install.subprocess, "run", fake)
    launched = []
    monkeypatch.setattr(install.os, "startfile",
                        lambda path: launched.append(path), raising=False)

    assert install.main() == 1

    assert not target.exists()
    assert not shortcuts_called(fake)
    assert launched == []
    text = log.read_text(encoding="utf-8")
    assert f"[step] {title}" in text
    assert "simulated failure" in text
    assert f"Installation stopped at step '{title}'" in text
    assert "partial installation removed" in text
    out = capsys.readouterr().out
    assert str(log) in out


@pytest.mark.windows
def test_failure_cleans_an_existing_empty_folder(monkeypatch, tmp_path):
    target, log = tmp_path / "vf", tmp_path / "install.log"
    target.mkdir()
    install_argv(monkeypatch, target, log)
    fake = FakeRun(failures=[("-m pip install", 1, "boom")])
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 1

    assert target.is_dir()
    assert list(target.iterdir()) == []


@pytest.mark.windows
def test_failure_in_a_created_target_removes_the_folder_whole(
        monkeypatch, tmp_path):
    """A first install that fails leaves no folder behind, as before."""
    target, log = tmp_path / "vf", tmp_path / "install.log"
    install_argv(monkeypatch, target, log)
    fake = FakeRun(failures=[("-m pip install", 1, "boom")])
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 1

    assert not target.exists()


@pytest.mark.windows
def test_failure_in_a_keep_data_residue_folder_keeps_the_user_data(
        monkeypatch, tmp_path):
    """A failed reinstall gives back the folder uninstall --keep-data left."""
    target, log = tmp_path / "vf", tmp_path / "install.log"
    (target / "history_audio").mkdir(parents=True)
    (target / "models" / "small").mkdir(parents=True)
    (target / "logs").mkdir()
    (target / "config.json").write_text(
        '{"model": "large-v3"}', encoding="utf-8")
    (target / "history.jsonl").write_text('{"ts": 1}\n', encoding="utf-8")
    (target / "history_audio" / "x.wav").write_bytes(b"RIFF")
    (target / "models" / "small" / "model.bin").write_bytes(b"weights")
    (target / "logs" / "install.log").write_text("old run\n", encoding="utf-8")
    install_argv(monkeypatch, target, log)
    fake = FakeRun(failures=[("-m pip install", 1, "boom")])
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 1

    # the failed pass is rolled back: its code, venv and marker are gone
    assert not (target / "main.py").exists()
    assert not (target / ".venv").exists()
    assert not (target / install.INSTALL_MARKER).exists()
    assert target_state(target) == "fresh"
    # the user's data the uninstaller promised is still there
    assert (target / "config.json").read_text(encoding="utf-8") == (
        '{"model": "large-v3"}')
    assert (target / "history.jsonl").read_text(encoding="utf-8") == (
        '{"ts": 1}\n')
    assert (target / "history_audio" / "x.wav").read_bytes() == b"RIFF"
    assert (target / "models" / "small" / "model.bin").read_bytes() == (
        b"weights")
    assert (target / "logs" / "install.log").read_text(encoding="utf-8") == (
        "old run\n")
    assert "partial installation removed" in log.read_text(encoding="utf-8")


@pytest.mark.windows
def test_default_target_does_not_trip_over_its_own_log(monkeypatch, tmp_path):
    local = tmp_path / "local"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    target = local / "VibeForma"
    # The default log path resolves to target\logs\install.log at run time;
    # the target is passed explicitly so the test never writes to the profile.
    monkeypatch.setattr(sys, "argv", [
        "install.py", "--model", "small", "--language", "en", "--no-run",
        "--target", str(target)])
    fake = FakeRun()
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 0

    assert (target / "main.py").is_file()
    log_text = (target / "logs" / "install.log").read_text(encoding="utf-8")
    assert "OK (fresh install)" in log_text


@pytest.mark.windows
def test_protected_target_is_refused_before_any_write(monkeypatch, tmp_path):
    target = tmp_path / "Windows"
    log = tmp_path / "install.log"
    monkeypatch.setenv("windir", str(target))
    install_argv(monkeypatch, target, log)
    fake = FakeRun()
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 1

    assert not target.exists()
    assert fake.calls == []
    text = log.read_text(encoding="utf-8")
    assert "protected" in text
    assert "Preflight failed" in text
    assert "Nothing was written" in text


@pytest.mark.windows
def test_existing_install_is_restored_after_a_failed_step(
        monkeypatch, tmp_path):
    target, log = tmp_path / "vf", tmp_path / "install.log"
    target.mkdir()
    (target / "main.py").write_text("old main", encoding="utf-8")
    (target / "run.cmd").write_text("old run", encoding="utf-8")
    (target / "config.json").write_text(
        '{"model": "large-v3"}', encoding="utf-8")
    install_argv(monkeypatch, target, log)
    fake = FakeRun(failures=[("-m pip install", 1, "pip failed")])
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 1

    assert (target / "main.py").read_text(encoding="utf-8") == "old main"
    assert (target / "run.cmd").read_text(encoding="utf-8") == "old run"
    assert (target / "config.json").read_text(encoding="utf-8") == (
        '{"model": "large-v3"}')
    assert not (target / "audio.py").exists()
    assert not shortcuts_called(fake)
    text = log.read_text(encoding="utf-8")
    assert "previous files restored" in text


@pytest.mark.windows
def test_rerun_after_a_model_failure_resumes_and_finishes(
        monkeypatch, tmp_path):
    target, log = tmp_path / "vf", tmp_path / "install.log"
    target.mkdir()
    (target / "main.py").write_text("old main", encoding="utf-8")
    (target / "run.cmd").write_text("old run", encoding="utf-8")
    (target / "config.json").write_text(
        '{"model": "large-v3"}', encoding="utf-8")
    install_argv(monkeypatch, target, log)
    first = FakeRun(failures=[("local_dir=dest", 1, "no network")],
                    on_call=lambda args, line: (
                        venv_probe(target) if "-m venv" in line else None))
    monkeypatch.setattr(install.subprocess, "run", first)

    assert install.main() == 1
    assert any("-m venv" in line for line in flat_calls(first))

    second = FakeRun()
    monkeypatch.setattr(install.subprocess, "run", second)
    assert install.main() == 0

    assert not any("-m venv" in line for line in flat_calls(second))
    assert shortcuts_called(second)
    config = json.loads(
        (target / "config.json").read_text(encoding="utf-8"))
    assert config["model"] == "large-v3"
    marker = json.loads(
        (target / install.INSTALL_MARKER).read_text(encoding="utf-8"))
    assert marker["complete"] is True
    done = install.installer_text(install.installer_language(), "done")
    assert done in log.read_text(encoding="utf-8")


@pytest.mark.windows
def test_dry_run_plans_without_writing(monkeypatch, tmp_path):
    target, log = tmp_path / "vf", tmp_path / "install.log"
    install_argv(monkeypatch, target, log, "--dry-run")
    fake = FakeRun()
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 0

    assert not target.exists()
    assert fake.calls == []
    text = log.read_text(encoding="utf-8")
    assert "[preflight]" in text
    assert "Plan ready" in text


def test_python_version_gate():
    install.check_python_version((3, 10))
    install.check_python_version((3, 14))
    for version in ((3, 9), (3, 15)):
        with pytest.raises(install.InstallError, match="Python"):
            install.check_python_version(version)


def test_windows_build_gate(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert install.check_windows(build=install.WINDOWS_MIN_BUILD)
    with pytest.raises(install.InstallError, match="build"):
        install.check_windows(build=install.WINDOWS_MIN_BUILD - 1)


def test_architecture_gate():
    assert install.check_arch("AMD64") == "amd64"
    assert install.check_arch("ARM64") == "arm64"
    with pytest.raises(install.InstallError, match="architecture"):
        install.check_arch("i686")


def test_disk_gate():
    install.check_disk("C:/vf", "small", available=10 * 1024 ** 3)
    with pytest.raises(install.InstallError, match="free space"):
        install.check_disk("C:/vf", "large-v3", available=1024 ** 3)


def test_target_state(tmp_path):
    target = tmp_path / "vf"
    assert install.target_state(target) == "fresh"
    target.mkdir()
    assert install.target_state(target) == "fresh"
    (target / "main.py").write_text("", encoding="utf-8")
    (target / "run.cmd").write_text("", encoding="utf-8")
    assert install.target_state(target) == "existing"
    other = tmp_path / "other"
    other.mkdir()
    (other / "notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(install.InstallError, match="not empty"):
        install.target_state(other)


def test_install_ps1_has_no_main_branch_fallback():
    text = (ROOT / "install.ps1").read_text(encoding="utf-8")
    assert "refs/heads/main" not in text
    assert "codeload.github.com" not in text
    assert "No released VibeForma build" in text


def test_target_state_fresh_logs_only_folder_is_not_a_blocker(tmp_path):
    """A failed run may leave its log folder behind; the target stays fresh."""
    target = tmp_path / "vf"
    (target / "logs").mkdir(parents=True)
    assert install.target_state(target) == "fresh"
    (target / "logs" / "install.log").write_text("run stopped", encoding="utf-8")
    assert install.target_state(target) == "fresh"
    (target / "notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(install.InstallError, match="not empty"):
        install.target_state(target)


def test_target_state_fresh_logs_path_but_not_a_folder(tmp_path):
    target = tmp_path / "vf"
    target.mkdir()
    (target / "logs").write_text("a file, not the log folder", encoding="utf-8")
    with pytest.raises(install.InstallError, match="not empty"):
        install.target_state(target)


def test_keep_data_residue_names_match_the_uninstaller():
    """The accepted residue is exactly what --keep-data leaves (F76)."""
    assert set(KEEP_DATA_FILES) == set(uninstall.DATA_FILES)
    assert set(KEEP_DATA_DIRS) == set(uninstall.DATA_DIRS)
    assert set(KEEP_DATA_LEFTOVERS) <= set(uninstall.SELF_FILES)


def test_target_state_fresh_after_a_keep_data_uninstall(tmp_path):
    """The uninstaller's promise: a reinstall reuses the kept data (F76)."""
    target = tmp_path / "vf"
    target.mkdir()
    for name in KEEP_DATA_FILES:
        (target / name).write_text("{}", encoding="utf-8")
        (target / (name + ".tmp")).write_text("{}", encoding="utf-8")
    for name in KEEP_DATA_DIRS:
        (target / name).mkdir()
    (target / "logs" / "install.log").write_text("run stopped", encoding="utf-8")

    assert target_state(target) == "fresh"


def test_target_state_leftover_code_is_not_keep_data_residue(tmp_path):
    """A folder holding someone's .py is foreign, not an uninstalled product."""
    target = tmp_path / "vf"
    target.mkdir()
    (target / "config.json").write_text("{}", encoding="utf-8")
    (target / "notes.py").write_text("mine", encoding="utf-8")
    with pytest.raises(install.InstallError, match="not empty"):
        install.target_state(target)


def test_target_state_residue_data_name_as_a_file_is_refused(tmp_path):
    """models/ is a folder of the product; a file with that name is not residue."""
    target = tmp_path / "vf"
    target.mkdir()
    (target / "models").write_text("not the models folder", encoding="utf-8")
    with pytest.raises(install.InstallError, match="not empty"):
        install.target_state(target)


@pytest.mark.windows
def test_reinstall_into_a_keep_data_residue_folder_reuses_the_data(
        monkeypatch, tmp_path):
    """End to end: the leftover folder installs and its data survives (F76)."""
    target, log = tmp_path / "vf", tmp_path / "install.log"
    target.mkdir()
    (target / "config.json").write_text('{"hotwords": "VibeForma"}',
                                        encoding="utf-8")
    (target / "history.jsonl").write_text('{"ts": 1}\n', encoding="utf-8")
    (target / "models" / "payload.bin").parent.mkdir()
    (target / "models" / "payload.bin").write_bytes(b"model")
    (target / "logs").mkdir()
    install_argv(monkeypatch, target, log)
    fake = FakeRun()
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 0

    assert "OK (fresh install)" in log.read_text(encoding="utf-8")
    assert (target / "main.py").is_file()
    assert (target / "history.jsonl").read_text(encoding="utf-8") == '{"ts": 1}\n'
    assert (target / "models" / "payload.bin").read_bytes() == b"model"


@pytest.mark.windows
def test_a_failed_reinstall_into_a_residue_folder_still_allows_a_rerun(
        monkeypatch, tmp_path):
    """The cleanup must leave the residue acceptable to target_state again."""
    target, log = tmp_path / "vf", tmp_path / "install.log"
    (target / "models" / "small").mkdir(parents=True)
    (target / "logs").mkdir()
    (target / "config.json").write_text(
        '{"model": "large-v3"}', encoding="utf-8")
    (target / "history.jsonl").write_text('{"ts": 1}\n', encoding="utf-8")
    (target / "models" / "small" / "model.bin").write_bytes(b"weights")
    install_argv(monkeypatch, target, log)
    first = FakeRun(failures=[("-m pip install", 1, "boom")])
    monkeypatch.setattr(install.subprocess, "run", first)

    assert install.main() == 1
    assert target_state(target) == "fresh"

    second = FakeRun()
    monkeypatch.setattr(install.subprocess, "run", second)
    assert install.main() == 0

    assert (target / "main.py").is_file()
    assert (target / "history.jsonl").read_text(encoding="utf-8") == '{"ts": 1}\n'
    assert (target / "models" / "small" / "model.bin").read_bytes() == (
        b"weights")


@pytest.mark.windows
def test_a_model_the_failed_pass_downloaded_leaves_the_existing_models(
        monkeypatch, tmp_path):
    """models/ a user already had stays; what this pass put there goes."""
    target, log = tmp_path / "vf", tmp_path / "install.log"
    (target / "models").mkdir(parents=True)
    (target / "models" / "keep.bin").write_bytes(b"mine")
    (target / "config.json").write_text(
        '{"model": "large-v3"}', encoding="utf-8")
    install_argv(monkeypatch, target, log)
    fetched = []

    def on_call(args, line):
        if "local_dir=dest" in line:
            dest = Path(args[-1])
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "model.bin").write_bytes(b"downloaded")
            fetched.append(dest)

    fake = FakeRun(failures=[("powershell", 1, "no shell")],
                   on_call=on_call)
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 1

    assert fetched
    assert (target / "models" / "keep.bin").read_bytes() == b"mine"
    assert not (target / "models" / "small").exists()
    assert not (target / "main.py").exists()


@pytest.mark.windows
def test_a_foreign_folder_is_still_refused_before_any_write(
        monkeypatch, tmp_path):
    """Accepting residue must not turn the gate into an blanket overwrite."""
    target, log = tmp_path / "vf", tmp_path / "install.log"
    target.mkdir()
    (target / "config.json").write_text("{}", encoding="utf-8")
    (target / "ledger.xlsx").write_bytes(b"my books")
    install_argv(monkeypatch, target, log)
    fake = FakeRun()
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 1

    assert (target / "ledger.xlsx").is_file()
    assert not (target / "main.py").exists()
    assert fake.calls == []
    assert "Preflight failed" in log.read_text(encoding="utf-8")


@pytest.mark.windows
def test_failed_run_fresh_logs_left_behind_still_allows_a_rerun(
        monkeypatch, tmp_path):
    """A log inside the target must not keep the folder from being cleaned."""
    target = tmp_path / "vf"
    log = target / "logs" / "install.log"
    install_argv(monkeypatch, target, log)
    first = FakeRun(failures=[("-m pip install", 1, "boom")])
    monkeypatch.setattr(install.subprocess, "run", first)

    assert install.main() == 1
    assert install.target_state(target) == "fresh"
    assert not (target / "main.py").exists()
    assert "partial installation removed" in log.read_text(encoding="utf-8")

    second = FakeRun()
    monkeypatch.setattr(install.subprocess, "run", second)
    assert install.main() == 0

    assert (target / "main.py").is_file()
    marker = json.loads(
        (target / install.INSTALL_MARKER).read_text(encoding="utf-8"))
    assert marker["complete"] is True


@pytest.mark.windows
def test_install_rollback_restores_the_old_marker(monkeypatch, tmp_path):
    """After a failed attempt the marker carries the old install again."""
    target, log = tmp_path / "vf", tmp_path / "install.log"
    target.mkdir()
    (target / "main.py").write_text("old main", encoding="utf-8")
    (target / "run.cmd").write_text("old run", encoding="utf-8")
    (target / "config.json").write_text(
        '{"model": "large-v3"}', encoding="utf-8")
    old = {"product": "VibeForma", "version": "0.0.0-old",
           "model": "large-v3", "device": "cpu",
           "created": "2026-01-01T00:00:00",
           "installed": "2026-01-01T00:00:00", "complete": True}
    marker_path = target / install.INSTALL_MARKER
    marker_path.write_text(json.dumps(old), encoding="utf-8")

    # prove the order the fix depends on: at the moment run() writes the
    # incomplete marker, the on-disk marker is still the old one, so the
    # backup (taken before this call) captured the old version and model
    overwritten = []
    real_write_marker = install.write_marker

    def spy_write_marker(mark_target, model, device, complete):
        if not complete:
            data = json.loads(marker_path.read_text(encoding="utf-8"))
            overwritten.append((data["version"], data["complete"]))
        return real_write_marker(mark_target, model, device,
                                 complete=complete)

    monkeypatch.setattr(install, "write_marker", spy_write_marker)
    install_argv(monkeypatch, target, log)
    fake = FakeRun(failures=[("-m pip install", 1, "pip failed")])
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 1

    assert overwritten == [("0.0.0-old", True)]
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker["version"] == "0.0.0-old"
    assert marker["model"] == "large-v3"
    assert marker["complete"] is True


@pytest.mark.windows
def test_install_rollback_keeps_backup_when_restore_fails(
        monkeypatch, tmp_path):
    """A restore that raises OSError must not delete the backup folder."""
    target, log = tmp_path / "vf", tmp_path / "install.log"
    target.mkdir()
    (target / "main.py").write_text("old main", encoding="utf-8")
    (target / "run.cmd").write_text("old run", encoding="utf-8")
    (target / "config.json").write_text(
        '{"model": "large-v3"}', encoding="utf-8")
    install_argv(monkeypatch, target, log)
    fake = FakeRun(failures=[("-m pip install", 1, "pip failed")])
    monkeypatch.setattr(install.subprocess, "run", fake)

    # only the restore copies a backup file back into the target under its
    # original name; copy_app and the backup itself use other source paths
    real_copy2 = install.shutil.copy2
    old_main = str(target / "main.py")

    def flaky_copy2(src, dst, *copy_args, **copy_kwargs):
        if ("vibeforma-install-backup-" in str(src)
                and str(dst) == old_main):
            raise OSError("simulated: the old install cannot be written back")
        return real_copy2(src, dst, *copy_args, **copy_kwargs)

    monkeypatch.setattr(install.shutil, "copy2", flaky_copy2)

    assert install.main() == 1

    text = log.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert "existing install detected - rollback is ready" in text

    def path_after(marker):
        row = next(row for row in lines if marker in row)
        return row.split(marker, 1)[1].strip()

    assert "rollback failed" in text
    made_at = path_after("product entries in ")
    kept_at = path_after("backup kept at: ")
    normcase = install.os.path.normcase
    assert normcase(kept_at) == normcase(made_at)
    assert install.os.path.isdir(kept_at)
    assert (Path(kept_at) / "main.py").read_text(encoding="utf-8") == (
        "old main")


@pytest.mark.windows
def test_rollback_repeats_the_gigaam_step(monkeypatch, tmp_path):
    """The wheels the attempt installed went with .venv: rebuild them too."""
    target, log = tmp_path / "vf", tmp_path / "install.log"
    target.mkdir()
    (target / "main.py").write_text("old main", encoding="utf-8")
    (target / "run.cmd").write_text("old run", encoding="utf-8")
    (target / "config.json").write_text(
        '{"model": "large-v3"}', encoding="utf-8")
    install_argv(monkeypatch, target, log)
    fake = FakeRun(failures=[("local_dir=dest", 1, "no network")],
                   on_call=lambda args, line: (
                       venv_probe(target) if "-m venv" in line else None))
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 1

    gigaam_pip = [line for line in flat_calls(fake)
                  if "requirements-gigaam.txt" in line]
    # once in the attempt (after the base dependencies), once in the
    # rebuild of .venv against the restored requirements
    assert len(gigaam_pip) == 2
    lines = log.read_text(encoding="utf-8").splitlines()
    logged = [i for i, row in enumerate(lines)
              if "requirements-gigaam.txt" in row and " -r " in row]
    assert len(logged) == 2
    restored = next(i for i, row in enumerate(lines)
                    if "previous files restored" in row)
    rebuilt = next(i for i, row in enumerate(lines)
                   if ".venv rebuilt from the restored requirements" in row)
    assert logged[0] < restored < logged[1] < rebuilt


@pytest.mark.windows
def test_a_failed_gigaam_step_still_finishes_the_install(
        monkeypatch, tmp_path):
    """A missing wheel leaves Whisper working and never stops the chain."""
    target, log = tmp_path / "vf", tmp_path / "install.log"
    install_argv(monkeypatch, target, log)
    fake = FakeRun(failures=[("requirements-gigaam.txt", 1, "no wheel")])
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 0

    text = log.read_text(encoding="utf-8")
    assert "GigaAM dependencies were not installed" in text
    assert "the install continues; dictation stays on Whisper" in text
    marker = json.loads(
        (target / install.INSTALL_MARKER).read_text(encoding="utf-8"))
    assert marker["complete"] is True
    assert shortcuts_called(fake)


@pytest.mark.windows
def test_python_310_skips_the_gigaam_step_and_finishes(monkeypatch, tmp_path):
    """torch 2.15 has no cp310 wheel: the step is named and the run goes on."""
    import install_steps

    target, log = tmp_path / "vf", tmp_path / "install.log"
    install_argv(monkeypatch, target, log)
    # the reused .venv carries Python 3.10 whatever runs the installer
    fake = FakeRun(venv_python="3.10.14")
    monkeypatch.setattr(install.subprocess, "run", fake)

    assert install.main() == 0

    assert install_steps.GIGAAM_SKIP_LINE in log.read_text(encoding="utf-8")
    assert not any("requirements-gigaam.txt" in line for line in flat_calls(fake))
    marker = json.loads(
        (target / install.INSTALL_MARKER).read_text(encoding="utf-8"))
    assert marker["complete"] is True


@pytest.mark.windows
def test_install_rollback_rebuilds_venv_from_old_requirements(
        monkeypatch, tmp_path):
    """The rollback recreates .venv against the restored old requirements."""
    target, log = tmp_path / "vf", tmp_path / "install.log"
    target.mkdir()
    (target / "main.py").write_text("old main", encoding="utf-8")
    (target / "run.cmd").write_text("old run", encoding="utf-8")
    (target / "config.json").write_text(
        '{"model": "large-v3"}', encoding="utf-8")
    (target / "requirements.txt").write_text(
        "old-dep==1.0\n", encoding="utf-8")
    install_argv(monkeypatch, target, log)
    fake = FakeRun(failures=[("local_dir=dest", 1, "no network")])
    monkeypatch.setattr(install.subprocess, "run", fake)
    monkeypatch.setattr(install, "detect_compute",
                        lambda force_cpu: ("cpu", "int8"))
    calls = []

    def restored_already():
        text = Path(log).read_text(encoding="utf-8")
        return "previous files restored" in text

    def fake_make_venv(mark_target, venv_python, lg):
        calls.append(("make_venv", restored_already(),
                      (Path(mark_target) / ".venv").exists()))
        Path(venv_python).parent.mkdir(parents=True, exist_ok=True)
        Path(venv_python).write_text("", encoding="ascii")

    def fake_pip_install(mark_target, venv_python, dev, lg):
        req = install.os.path.join(str(mark_target),
                                   install.requirements_file(dev))
        calls.append(("pip_install", restored_already(), req))

    monkeypatch.setattr(install, "make_venv", fake_make_venv)
    monkeypatch.setattr(install, "pip_install", fake_pip_install)

    assert install.main() == 1

    # the rollback calls (after the restore) are make_venv, then pip_install,
    # and the .venv the attempt had built is gone before make_venv runs
    rollback_calls = [entry for entry in calls if entry[1]]
    assert [entry[0] for entry in rollback_calls] == [
        "make_venv", "pip_install"]
    assert rollback_calls[0][2] is False
    req_path = Path(rollback_calls[1][2])
    assert req_path.name == "requirements.txt"
    assert req_path.read_text(encoding="utf-8") == "old-dep==1.0\n"

    # the old files are back and the order in the log is restore, then rebuild
    assert (target / "main.py").read_text(encoding="utf-8") == "old main"
    assert not (target / install.INSTALL_MARKER).exists()
    lines = log.read_text(encoding="utf-8").splitlines()
    stop = next(i for i, row in enumerate(lines)
                if "Installation stopped at step" in row)
    restored = next(i for i, row in enumerate(lines)
                    if "previous files restored" in row)
    rebuilt = next(i for i, row in enumerate(lines)
                   if ".venv rebuilt from the restored requirements" in row)
    assert stop < restored < rebuilt
