"""Uninstaller: the installed inventory, --keep-data, and removal safety."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

import uninstall
from install_env import target_state

# Every top-level entry a finished install holds: what the installer copies
# from app/, what it adds, and what the first run leaves behind.
INSTALL_FILES = (
    "main.py", "config.json", "run.cmd", "uninstall.cmd", "uninstall.py",
    "mcp.cmd", "requirements.txt", "requirements-cuda.txt",
    "requirements.in", "requirements-cuda.in",
    "requirements-gigaam.txt", "requirements-gigaam.in", "test_ru.wav",
    ".vibeforma-install.json", "service.lock", "status.json",
    "location.json", "history.jsonl", "stats.json", "corrections.json",
)
INSTALL_DIRS = ("assets", "gigaam", "locales", "vibeforma", "models", "logs",
                "history_audio", ".venv", "__pycache__")
# Read once: the windows fixture patches sys.platform for main(), and a
# junction can only be created on the real Windows.
REAL_WINDOWS = sys.platform == "win32"


@pytest.fixture(autouse=True)
def no_system_side_effects(monkeypatch):
    """Never touch real shortcuts or the registry from a test."""
    monkeypatch.setattr(uninstall, "remove_shortcuts", lambda target: True)
    monkeypatch.setattr(uninstall, "remove_uninstall_entry", lambda: True)


@pytest.fixture
def windows(monkeypatch):
    """main() refuses other platforms; the file work itself is portable."""
    monkeypatch.setattr(uninstall.sys, "platform", "win32")


def service_target(tmp_path):
    """A folder with every top-level entry a finished install holds."""
    target = tmp_path / "VibeForma"
    target.mkdir()
    for name in INSTALL_FILES:
        (target / name).write_text("x", encoding="utf-8")
    for name in INSTALL_DIRS:
        folder = target / name
        folder.mkdir()
        (folder / "payload.bin").write_text("x", encoding="utf-8")
    return target


def junction(link, target):
    """A directory junction, or None when this machine refuses to make one."""
    if not REAL_WINDOWS:
        return None
    result = subprocess.run(  # noqa: S603 - fixed argv, temp dirs only
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],  # noqa: S607
        capture_output=True)
    return link if result.returncode == 0 else None


def test_removal_plan_covers_every_installed_entry(tmp_path):
    target = service_target(tmp_path)

    names = {Path(item).name
             for item in uninstall.removal_plan(str(target), keep_data=False)}

    assert set(INSTALL_FILES) - set(uninstall.SELF_FILES) <= names
    assert set(INSTALL_DIRS) <= names


def test_removal_plan_defers_the_uninstaller_files(tmp_path):
    target = service_target(tmp_path)

    names = {Path(item).name
             for item in uninstall.removal_plan(str(target), keep_data=False)}

    # F71: the batch stays while cmd.exe reads it (its removal is
    # handed to a detached cleanup after the pause), the script stays until
    # the whole pass succeeded, so a failed run is repeatable.
    assert not {"uninstall.cmd", "uninstall.py"} & names
    assert set(uninstall.SELF_FILES) == {"uninstall.cmd", "uninstall.py"}


def test_removal_plan_covers_every_app_module(tmp_path):
    target = tmp_path / "VibeForma"
    target.mkdir()
    app = Path(__file__).resolve().parents[1] / "app"
    modules = sorted(path.name for path in app.glob("*.py"))
    for name in modules:
        (target / name).write_text("x", encoding="utf-8")

    names = {Path(item).name
             for item in uninstall.removal_plan(str(target), keep_data=False)}

    assert set(modules) - {"uninstall.py"} <= names
    assert "uninstall.py" not in names


def test_the_vendored_gigaam_package_and_its_lock_are_removed(tmp_path):
    # card-398: app/gigaam/ and both lock files are part of the product, so
    # an uninstall that keeps the user's data still takes them away.
    assert {"requirements-gigaam.txt", "requirements-gigaam.in"} <= set(
        uninstall.SERVICE_FILES)
    assert "gigaam" in uninstall.SERVICE_DIRS
    target = service_target(tmp_path)

    names = {Path(item).name for item in
             uninstall.removal_plan(str(target), keep_data=True)}

    assert {"gigaam", "requirements-gigaam.txt",
            "requirements-gigaam.in"} <= names


def test_removal_plan_keeps_user_data_by_default(tmp_path):
    target = service_target(tmp_path)

    names = {Path(item).name
             for item in uninstall.removal_plan(str(target), keep_data=True)}

    assert not {"config.json", "history.jsonl", "stats.json", "corrections.json",
                "models", "logs", "history_audio"} & names
    assert {"vibeforma", "mcp.cmd", "requirements.in",
            "requirements-cuda.in"} <= names


def test_remove_data_removes_the_folder(windows, tmp_path):
    target = service_target(tmp_path)

    assert uninstall.main(["--target", str(target), "--remove-data",
                           "--yes"]) == 0

    assert not target.exists()


def test_removed_folder_is_a_fresh_install_for_the_installer(windows, tmp_path):
    target = service_target(tmp_path)
    assert target_state(str(target)) == "existing"

    assert uninstall.main(["--target", str(target), "--remove-data",
                           "--yes"]) == 0

    assert target_state(str(target)) == "fresh"


def test_an_empty_folder_is_a_fresh_install(tmp_path):
    target = tmp_path / "empty"
    target.mkdir()

    assert target_state(str(target)) == "fresh"


def test_keep_data_keeps_models_and_config(windows, capsys, tmp_path):
    target = service_target(tmp_path)

    assert uninstall.main(["--target", str(target), "--keep-data",
                           "--yes"]) == 0

    assert (target / "models" / "payload.bin").is_file()
    assert (target / "config.json").is_file()
    assert (target / "history.jsonl").is_file()
    assert (target / "stats.json").is_file()
    assert (target / "corrections.json").is_file()
    assert (target / "logs" / "payload.bin").is_file()
    assert (target / "history_audio" / "payload.bin").is_file()
    assert not (target / "vibeforma").exists()
    assert not (target / "mcp.cmd").exists()
    assert not (target / "requirements.in").exists()
    assert not (target / "requirements-cuda.in").exists()
    assert not (target / ".venv").exists()
    assert not (target / ".vibeforma-install.json").exists()
    assert not (target / "status.json").exists()
    assert not (target / "location.json").exists()
    assert not (target / "service.lock").exists()
    assert not (target / "uninstall.cmd").exists()
    assert not (target / "uninstall.py").exists()
    assert "Kept your data" in capsys.readouterr().out


def test_a_second_run_finds_nothing_to_remove(windows, capsys, tmp_path):
    target = service_target(tmp_path)

    assert uninstall.main(["--target", str(target), "--remove-data",
                           "--yes"]) == 0
    assert not target.exists()

    assert uninstall.main(["--target", str(target), "--remove-data",
                           "--yes"]) == 0
    assert "nothing to remove" in capsys.readouterr().out


def test_missing_files_are_not_an_error(windows, tmp_path):
    target = tmp_path / "VibeForma"
    target.mkdir()
    (target / ".vibeforma-install.json").write_text("{}", encoding="utf-8")

    assert uninstall.main(["--target", str(target), "--remove-data",
                           "--yes"]) == 0

    assert not target.exists()


def test_a_file_of_the_user_is_kept_and_named(windows, capsys, tmp_path):
    target = service_target(tmp_path)
    (target / "notes.txt").write_text("mine", encoding="utf-8")

    assert uninstall.main(["--target", str(target), "--remove-data",
                           "--yes"]) == 0

    assert (target / "notes.txt").read_text(encoding="utf-8") == "mine"
    assert not (target / "config.json").exists()
    assert "notes.txt" in capsys.readouterr().out


def test_a_folder_that_is_not_ours_is_refused(windows, capsys, tmp_path):
    target = tmp_path / "documents"
    target.mkdir()
    (target / "notes.txt").write_text("mine", encoding="utf-8")

    assert uninstall.main(["--target", str(target), "--remove-data",
                           "--yes"]) == 1

    assert (target / "notes.txt").is_file()


def test_delete_paths_refuses_a_path_outside_the_folder(tmp_path):
    target = tmp_path / "VibeForma"
    target.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.txt").write_text("mine", encoding="utf-8")

    failed = uninstall.delete_paths([str(outside / "precious.txt")],
                                    str(target))

    assert failed
    assert (outside / "precious.txt").is_file()


def test_a_junction_is_removed_without_its_target(tmp_path):
    target = tmp_path / "VibeForma"
    target.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.txt").write_text("mine", encoding="utf-8")
    link = junction(target / "models", outside)
    if link is None:
        pytest.skip("this machine cannot create a junction")

    assert uninstall.delete_paths([str(link)], str(target)) == []

    assert not os.path.lexists(link)
    assert (outside / "precious.txt").is_file()


def test_a_nested_junction_is_not_followed(tmp_path):
    target = tmp_path / "VibeForma"
    target.mkdir()
    package = target / "vibeforma"
    package.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.txt").write_text("mine", encoding="utf-8")
    link = junction(package / "assets", outside)
    if link is None:
        pytest.skip("this machine cannot create a junction")

    assert uninstall.delete_paths([str(package)], str(target)) == []

    assert not os.path.lexists(package)
    assert (outside / "precious.txt").is_file()


def test_a_junction_in_the_plan_is_not_followed(windows, tmp_path):
    target = service_target(tmp_path)
    (target / "models" / "payload.bin").unlink()
    (target / "models").rmdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.txt").write_text("mine", encoding="utf-8")
    link = junction(target / "models", outside)
    if link is None:
        pytest.skip("this machine cannot create a junction")

    assert uninstall.main(["--target", str(target), "--remove-data",
                           "--yes"]) == 0

    assert not target.exists()
    assert (outside / "precious.txt").is_file()


def test_running_inside_venv_is_detected(monkeypatch, tmp_path):
    target = tmp_path / "VibeForma"
    venv_python = target / ".venv" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="ascii")
    monkeypatch.setattr(uninstall.sys, "executable", str(venv_python))

    assert uninstall.running_inside_venv(str(target))

    system_python = tmp_path / "Python" / "python.exe"
    system_python.parent.mkdir()
    system_python.write_text("", encoding="ascii")
    monkeypatch.setattr(uninstall.sys, "executable", str(system_python))

    assert not uninstall.running_inside_venv(str(target))


# The autouse fixture patches uninstall.remove_shortcuts for the tests
# above; bind the real function here so the new ones can generate a body.
from uninstall import remove_shortcuts as real_remove_shortcuts  # noqa: E402


class _NoPowerShell:
    """Stand-in for uninstall.subprocess: answers without running anything."""

    @staticmethod
    def run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, "SHORTCUTS_REMOVED 0", "")


def _link_body(monkeypatch, tmp_path, target):
    """The ps1 body remove_shortcuts builds for target; powershell never runs."""
    captured = {}

    def fake_write_ps1(body):
        captured["body"] = body
        script = tmp_path / "remove_links.ps1"
        script.write_text(body, encoding="utf-8")
        return str(script)

    monkeypatch.setattr(uninstall, "write_ps1", fake_write_ps1)
    monkeypatch.setattr(uninstall, "subprocess", _NoPowerShell)
    assert real_remove_shortcuts(target)
    return captured["body"]


def _like_operand(body):
    """The text between the quotes of the -like operand."""
    line = next(ln for ln in body.splitlines() if "-like" in ln)
    marker = '-like "'
    quoted = line[line.index(marker) + len(marker):]
    assert quoted.endswith('") {')  # the operand is still one quoted string
    return quoted[:-len('") {')]


SPECIAL_TARGET = 'C:\\Vibe `a$b"[c]d'


def test_ps_escape_special_target_generates_escaped_literal(monkeypatch, tmp_path):
    body = _link_body(monkeypatch, tmp_path, SPECIAL_TARGET)

    # exact fragment: brackets wrapped for -like, the backtick doubled
    # for the pattern engine and again for the string, backtick/$/quote
    # escaped for the string, backslashes single as -like matches them
    assert '-like "*C:\\Vibe ````a`$b`"[[]c[]]d*"' in body
    assert "SHORTCUTS_REMOVED" in body


def test_ps_escape_special_target_keeps_one_string_literal(monkeypatch, tmp_path):
    operand = _like_operand(_link_body(monkeypatch, tmp_path, SPECIAL_TARGET))

    # every quote, dollar and backtick inside the literal is part of an
    # escape sequence: drop the sequences and none of them is left
    stripped = operand.replace("``", "").replace("`$", "").replace('`"', "")
    assert "`" not in stripped
    assert "$" not in stripped
    assert '"' not in stripped
    # the path stays one literal and its backslashes stay single
    assert operand.startswith("*C:\\Vibe")


def test_ps_escape_plain_target_body_is_the_single_slash_body(monkeypatch, tmp_path):
    plain = r"C:\Users\me\VibeForma"

    body = _link_body(monkeypatch, tmp_path, plain)

    expected = (uninstall.REMOVE_LINKS_PS
                .replace("__LNK__", uninstall.SERVICE_LNK)
                .replace("__TARGET__", plain))
    assert body == expected
    assert "\\\\" not in _like_operand(body)


def _powershell_like(operand, probed, tmp_path):
    """Judge the generated operand against a literal path in real PowerShell."""
    if not REAL_WINDOWS or shutil.which("powershell") is None:
        pytest.skip("PowerShell -like verification needs Windows and powershell")
    script = tmp_path / "check_like.ps1"
    script.write_text("$p = @'\n" + probed + "\n'@\n"
                      "if ($p -like \"" + operand + "\") { 'MATCH' } "
                      "else { 'NOMATCH' }\n", encoding="utf-8")
    result = subprocess.run(  # noqa: S603 - fixed argv, temp file only
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",  # noqa: S607
         "-File", str(script)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_like_operand_matches_the_installed_path_in_powershell(monkeypatch, tmp_path):
    # F70: the shortcut's real TargetPath must match the generated pattern
    plain = r"C:\Users\me\VibeForma"
    operand = _like_operand(_link_body(monkeypatch, tmp_path, plain))

    out = _powershell_like(operand,
                           plain + r"\.venv\Scripts\pythonw.exe", tmp_path)

    assert "MATCH" in out


def test_like_operand_matches_a_special_path_in_powershell(monkeypatch, tmp_path):
    operand = _like_operand(_link_body(monkeypatch, tmp_path, SPECIAL_TARGET))

    out = _powershell_like(operand, SPECIAL_TARGET + r"\main.py", tmp_path)

    assert "MATCH" in out



# --- F71: the launcher batch must survive its own removal pass -----------

BATCH_CMD = Path(__file__).resolve().parents[1] / "app" / "uninstall.cmd"


def _batch_lines():
    """The launcher batch text; reading it as ASCII also keeps it ASCII."""
    return BATCH_CMD.read_text(encoding="ascii").splitlines()


def test_batch_marks_its_run_so_the_script_leaves_the_batch_alone():
    run_line = next(ln for ln in _batch_lines()
                    if ln.startswith("%PY%") and "uninstall.py" in ln)

    assert "--from-batch" in run_line


def test_batch_hands_its_own_removal_past_the_pause():
    lines = _batch_lines()
    pause_at = next(i for i, ln in enumerate(lines) if ln.strip() == "pause")
    cleaner_at = next(i for i, ln in enumerate(lines) if "%~f0" in ln)

    # F71: nothing before the exit may delete the file cmd.exe is reading.
    # The removal is a short detached PowerShell started after the pause and
    # only on the success code; exit /b stays the last line of the batch.
    assert cleaner_at > pause_at
    cleaner = lines[cleaner_at]
    assert cleaner.startswith('if "%RC%"=="0"')
    assert "start" in cleaner and "powershell" in cleaner
    earlier = [ln.strip() for ln in lines[:cleaner_at]
               if not ln.strip().lower().startswith("rem")]
    assert not [ln for ln in earlier
                if ln.lower().startswith("del ") or "Remove-Item" in ln]
    assert lines[-1].strip() == "exit /b %RC%"


def test_from_batch_leaves_the_launcher_to_the_batch(windows, tmp_path):
    target = service_target(tmp_path)

    assert uninstall.main(["--target", str(target), "--remove-data",
                           "--from-batch", "--yes"]) == 0

    assert (target / "uninstall.cmd").is_file()
    assert not (target / "uninstall.py").exists()
    launcher = target / "uninstall.cmd"
    launcher.unlink()
    assert not list(target.iterdir())


@pytest.mark.skipif(not REAL_WINDOWS,
                    reason="Windows keeps an open file undeletable")
def test_a_failed_pass_keeps_the_uninstaller_for_a_retry(windows, tmp_path):
    target = service_target(tmp_path)
    handle = (target / "models" / "payload.bin").open("ab")

    try:
        rc = uninstall.main(["--target", str(target), "--remove-data",
                             "--yes"])
    finally:
        handle.close()

    assert rc == 1
    assert (target / "uninstall.cmd").is_file()
    assert (target / "uninstall.py").is_file()


def _usable_launcher():
    """True when uninstall.cmd would find a Python it can run."""
    for argv in (["py", "-3"], ["python"]):
        try:
            probe = subprocess.run(argv + ["-c", "import sys"],  # noqa: S603
                                   capture_output=True, timeout=60)
        except OSError:
            continue
        if probe.returncode == 0:
            return True
    return False


def _wait_gone(path, timeout=15.0):
    """True when the detached cleanup has removed the path by now."""
    deadline = time.time() + timeout
    while time.time() < deadline and path.exists():
        time.sleep(0.25)
    return not path.exists()


def _run_batch(folder, stub_exit):
    shutil.copy(BATCH_CMD, folder / "uninstall.cmd")
    (folder / "uninstall.py").write_text(
        "import os, sys\n"
        "print('STUB-RAN', sys.argv[1:])\n"
        "os.remove(sys.argv[0])\n"
        f"sys.exit({stub_exit})\n",
        encoding="ascii")
    return subprocess.run(  # noqa: S603 - fixed argv over temp folders
        ["cmd", "/c", str(folder / "uninstall.cmd")],  # noqa: S607
        input="\n", capture_output=True, text=True, timeout=120,
        # the batch speaks through the console OEM code page
        errors="replace", cwd=str(folder.parent))


@pytest.mark.skipif(not REAL_WINDOWS, reason="the batch tail is a Windows feature")
def test_batch_removes_itself_after_the_pause_on_success(tmp_path):
    if not _usable_launcher():
        pytest.skip("no Python the batch launcher can find")
    folder = tmp_path / "ok"
    folder.mkdir()

    result = _run_batch(folder, 0)

    assert "STUB-RAN ['--from-batch']" in result.stdout
    assert result.returncode == 0
    assert _wait_gone(folder / "uninstall.cmd")
    assert _wait_gone(folder)


@pytest.mark.skipif(not REAL_WINDOWS, reason="the batch tail is a Windows feature")
def test_batch_keeps_itself_when_the_uninstaller_fails(tmp_path):
    if not _usable_launcher():
        pytest.skip("no Python the batch launcher can find")
    folder = tmp_path / "fail"
    folder.mkdir()

    result = _run_batch(folder, 3)

    assert result.returncode == 3
    assert (folder / "uninstall.cmd").is_file()
    time.sleep(4)  # a started cleanup would have fired by now
    assert (folder / "uninstall.cmd").is_file()


# --- F72: a live service blocks the removal before anything is touched ----


def _dead_pid():
    """A pid that was ours and is gone now."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_service_running_reads_the_lock_pid_and_the_status_heartbeat(tmp_path):
    target = tmp_path / "VibeForma"
    target.mkdir()
    assert uninstall.service_running(str(target)) == 0

    (target / "service.lock").write_text("not a pid", encoding="ascii")
    assert uninstall.service_running(str(target)) == 0

    (target / "service.lock").write_text(str(_dead_pid()), encoding="ascii")
    assert uninstall.service_running(str(target)) == 0

    (target / "service.lock").write_text(str(os.getpid()), encoding="ascii")
    assert uninstall.service_running(str(target)) == os.getpid()

    (target / "service.lock").unlink()
    (target / "status.json").write_text(
        json.dumps({"state": "idle", "pid": os.getpid()}), encoding="utf-8")
    assert uninstall.service_running(str(target)) == os.getpid()

    (target / "status.json").write_text("[1, 2]", encoding="utf-8")
    assert uninstall.service_running(str(target)) == 0


def test_a_live_service_blocks_removal_before_anything_is_touched(
        windows, capsys, tmp_path, monkeypatch):
    target = service_target(tmp_path)
    (target / "service.lock").write_text(str(os.getpid()), encoding="ascii")
    touched = []
    monkeypatch.setattr(uninstall, "remove_shortcuts",
                        lambda _target: touched.append("shortcuts") or True)
    monkeypatch.setattr(uninstall, "remove_uninstall_entry",
                        lambda: touched.append("entry") or True)

    assert uninstall.main(["--target", str(target), "--remove-data",
                           "--yes"]) == 1

    assert touched == []
    assert "running" in capsys.readouterr().out.lower()
    for name in ("run.cmd", "uninstall.cmd", "uninstall.py", "main.py",
                 ".vibeforma-install.json", "service.lock"):
        assert (target / name).is_file()


def test_a_stale_lock_does_not_block_removal(windows, tmp_path):
    target = service_target(tmp_path)
    (target / "service.lock").write_text(str(_dead_pid()), encoding="ascii")

    assert uninstall.main(["--target", str(target), "--remove-data",
                           "--yes"]) == 0

    assert not target.exists()


# --- F79: the protected folder itself is protected, not only below it -----


def test_the_protected_folder_itself_is_protected(tmp_path, monkeypatch):
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "Program Files"))
    (tmp_path / "Windows").mkdir()
    (tmp_path / "Program Files").mkdir()

    assert uninstall.protected_reason(
        str(tmp_path / "Windows")) == "the Windows system folder"
    assert uninstall.protected_reason(
        str(tmp_path / "Windows" / "System32")) == "the Windows system folder"
    assert uninstall.protected_reason(
        str(tmp_path / "Program Files")) == "Program Files"


def test_main_refuses_the_protected_folder_itself(windows, monkeypatch,
                                                  capsys, tmp_path):
    fake = tmp_path / "Windows"
    fake.mkdir()
    (fake / ".vibeforma-install.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("SystemRoot", str(fake))

    assert uninstall.main(["--target", str(fake), "--remove-data",
                           "--yes"]) == 1

    assert "Refusing" in capsys.readouterr().out
    assert (fake / ".vibeforma-install.json").is_file()


# --- F80: --keep-data runs without the question ---------------------------


def test_keep_data_does_not_ask(windows, tmp_path, monkeypatch):
    target = service_target(tmp_path)

    def must_not_ask(*_args):
        raise AssertionError("--keep-data still asked the confirmation")

    monkeypatch.setattr(uninstall, "input", must_not_ask, raising=False)

    assert uninstall.main(["--target", str(target), "--keep-data"]) == 0

    assert (target / "config.json").is_file()
    assert not (target / "run.cmd").exists()
    assert not (target / "uninstall.cmd").exists()


def test_the_default_run_still_asks_and_a_no_cancels(windows, capsys,
                                                     tmp_path, monkeypatch):
    target = service_target(tmp_path)
    monkeypatch.setattr(uninstall, "input", lambda *_args: "n", raising=False)

    assert uninstall.main(["--target", str(target)]) == uninstall.CANCELLED

    assert "Cancelled" in capsys.readouterr().out
    for name in ("run.cmd", "config.json", "uninstall.cmd", "uninstall.py"):
        assert (target / name).is_file()
