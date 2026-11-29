"""Installer steps: copy, venv, dependency and model steps, plan."""
import contextlib
import datetime
import json
import os
import shutil
import sys
import tempfile

from install_core import (
    APP_DIR,
    DOWNLOAD_SNIPPET,
    INSTALL_MARKER,
    LNKS,
    MODEL_GB,
    PROBE_SNIPPET,
    PRODUCT_DIRS,
    PRODUCT_FILES,
    REPO_DIR,
    SOURCE_SKIP_FILES,
    InstallError,
    app_version,
    run_logged,
    step,
)
from install_system import legacy_detected


def write_marker(target, model, device, complete):
    path = os.path.join(target, INSTALL_MARKER)
    previous = {}
    try:
        with open(path, encoding="utf-8") as handle:
            previous = json.load(handle)
    except (OSError, ValueError):
        previous = {}
    now = datetime.datetime.now().isoformat(timespec="seconds")
    data = {
        "product": "VibeForma",
        "version": app_version(),
        "model": model,
        "device": device,
        "created": previous.get("created", now),
        "installed": now,
        "complete": bool(complete),
    }
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except OSError as error:
        raise InstallError(f"cannot write the install marker: {error}") from None
    return path


def product_entries(target):
    """Top-level files and folders that belong to the product."""
    entries = []
    try:
        names = os.listdir(target)
    except OSError:
        return entries
    for name in names:
        path = os.path.join(target, name)
        if os.path.isdir(path):
            if name in PRODUCT_DIRS:
                entries.append(name)
        elif name.endswith(".py") or name in PRODUCT_FILES:
            entries.append(name)
    return sorted(entries)


def backup_target(target, log):
    folder = tempfile.mkdtemp(prefix="vibeforma-install-backup-")
    names = product_entries(target)
    # the install marker is not a product entry, but it must ride in the
    # backup too: after a rollback the old version and complete flag have to
    # come back, not the ones the failed attempt wrote over them
    if os.path.isfile(os.path.join(target, INSTALL_MARKER)):
        names.append(INSTALL_MARKER)
    try:
        for name in names:
            source = os.path.join(target, name)
            destination = os.path.join(folder, name)
            if os.path.isdir(source):
                shutil.copytree(source, destination)
            else:
                shutil.copy2(source, destination)
    except OSError as error:
        shutil.rmtree(folder, ignore_errors=True)
        raise InstallError(f"cannot back up the existing install: {error}") from None
    log.write(f"   backup of {len(names)} product entries in {folder}")
    return folder, names


def restore_target(target, folder, names):
    """Put the backed-up product entries back, drop files a failed run added."""
    for name in product_entries(target):
        if name in names:
            continue
        path = os.path.join(target, name)
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    for name in names:
        source = os.path.join(folder, name)
        destination = os.path.join(target, name)
        if os.path.isdir(destination):
            shutil.rmtree(destination)
        elif os.path.exists(destination):
            os.remove(destination)
        if os.path.isdir(source):
            shutil.copytree(source, destination)
        else:
            shutil.copy2(source, destination)


def rollback_existing(target, backup, device, log, *,
                      make_venv, pip_install, gigaam_install):
    """Restore the old install after a failed attempt and rebuild its .venv.

    make_venv, pip_install and gigaam_install arrive as arguments, not
    through an import of this module: the installer tests patch the names in
    the install module, so only call-site references reach the rollback path.
    Returns True when the backup folder must survive the run.
    """
    folder, names = backup
    try:
        restore_target(target, folder, names)
        log.write("   previous files restored")
    except OSError as restore_error:
        # the restore stopped halfway: the backup folder is the only
        # copy of the old install left, so it must survive the run
        log.write(f"   [X] rollback failed: {restore_error}")
        log.write(f"   backup kept at: {folder}")
        return True
    if INSTALL_MARKER not in names:
        # the old install had no marker: do not leave the
        # incomplete marker of the failed attempt behind
        with contextlib.suppress(OSError):
            os.remove(os.path.join(target, INSTALL_MARKER))
    # pip installed the attempt's dependencies into .venv while
    # the restored code and requirements are the old ones:
    # rebuild the venv so the two match again
    vp = os.path.join(target, ".venv", "Scripts", "python.exe")
    shutil.rmtree(os.path.join(target, ".venv"),
                  ignore_errors=True)
    try:
        make_venv(target, vp, log)
        pip_install(target, vp, device, log)
        # the wheels the attempt had installed went with .venv: the restored
        # install needs its own GigaAM step again; a failure is a warning
        gigaam_install(target, vp, log)
        log.write("   .venv rebuilt from the restored requirements")
    except (InstallError, OSError) as rebuild_error:
        # the old files are already back in place; keep the
        # backup alive as the second copy while it is still there
        log.write("   [X] rollback: venv rebuild failed: "
                  f"{rebuild_error}")
        log.write(f"   backup kept at: {folder}")
        return True
    return False


def target_snapshot(target):
    """Paths that stand in a target before a run, relative and normcased.

    cleanup_fresh compares this snapshot with the folder after a failed run:
    a path absent from it was written by this pass and goes back out, a path
    present in it belongs to the user and stays.
    """
    paths = set()
    for root, dirs, files in os.walk(target):
        for name in dirs + files:
            path = os.path.join(root, name)
            paths.add(os.path.normcase(os.path.relpath(path, target)))
    return paths


def cleanup_fresh(target, created, before):
    """Undo a failed install: the whole folder, or only this run's additions.

    created: the folder did not exist before the run, so it goes whole.
    before: target_snapshot(target) taken before the first write. In an
    existing folder only the paths absent from it are removed, so a failed
    reinstall over a keep-data residue gives the folder back as the
    uninstaller promised (config.json, history.jsonl, stats.json,
    corrections.json, models, logs, history_audio). A model or a log this
    run wrote into an already standing models/ or logs/ was made by the
    product in this pass, not by the user, and goes with the pass.
    """
    if created:
        shutil.rmtree(target, ignore_errors=True)
        return
    known = before or set()
    for root, dirs, files in os.walk(target, topdown=False):
        for name in files + dirs:
            path = os.path.join(root, name)
            if os.path.normcase(os.path.relpath(path, target)) in known:
                continue
            with contextlib.suppress(OSError):
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.remove(path)


def fresh_cleanup(target, created, state):
    """Return the removal of a failed fresh pass, the log handle included.

    The snapshot has to stand before the first write (marker, copy), so it is
    taken here, while the folder still holds only what stood there before this
    run. A created folder goes whole; an existing install rolls back over its
    backup and is given no snapshot. The returned callable closes the log
    first: a live handle keeps logs/install.log locked on Windows and
    rmtree(ignore_errors=True) leaves the folder behind.
    """
    before = None if created or state == "existing" else target_snapshot(target)

    def remove(log):
        log.close()
        cleanup_fresh(target, created, before)
        log.start()

    return remove


def copy_app(target):
    """Copy the product files of app/, never the source's live runtime.

    A service run from the sources keeps its state next to the code
    (app/config.py puts DATA_DIR there): config.json, stats.json,
    history.jsonl, corrections.json, the locks and status files, logs/,
    models/ and history_audio/. A copytree handed all of that to the target,
    so the copy takes PRODUCT_FILES, the top-level modules and PRODUCT_DIRS
    and leaves the rest of the source where it is. config.json and
    test_ru.wav are not the source's: the config step writes the first, the
    separate copy_test_wav step brings the second.
    """
    os.makedirs(target, exist_ok=True)
    with os.scandir(APP_DIR) as entries:
        for entry in entries:
            destination = os.path.join(target, entry.name)
            if entry.is_dir():
                if entry.name in PRODUCT_DIRS:
                    shutil.copytree(
                        entry.path, destination, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            elif entry.name.endswith(".py") or (
                    entry.name in PRODUCT_FILES
                    and entry.name not in SOURCE_SKIP_FILES):
                shutil.copy2(entry.path, destination)


def copy_test_wav(target):
    src = os.path.join(REPO_DIR, "test_ru.wav")
    if not os.path.isfile(src):
        raise InstallError("test_ru.wav is missing from the release")
    shutil.copy2(src, os.path.join(target, "test_ru.wav"))


def make_venv(target, vp, log):
    if os.path.exists(vp):
        log.write("   .venv already exists - reusing it")
        return
    run_logged([sys.executable, "-m", "venv",
                os.path.join(target, ".venv")], log)


def requirements_file(device):
    """Base dependencies, plus the CUDA wheels only on a CUDA machine."""
    return "requirements-cuda.txt" if device == "cuda" else "requirements.txt"


def pip_install(target, vp, device, log):
    name = requirements_file(device)
    log.write(f"   dependencies: {name}")
    run_logged([vp, "-m", "pip", "install", "--disable-pip-version-check",
                "-r", os.path.join(target, name)], log)


# torch 2.15 ships no cp310 wheel, so the GigaAM step needs this floor; the
# installer itself accepts Python 3.10 for Whisper.
GIGAAM_MIN_PYTHON = (3, 11)
GIGAAM_SKIP_LINE = "GigaAM: Python 3.11+ required, step skipped"
GIGAAM_VERSION_PROBE = "import sys; print('%d.%d' % sys.version_info[:2])"
# torch==2.15.0+cpu lives on the CPU index only, never on PyPI
GIGAAM_INDEX_URL = "https://download.pytorch.org/whl/cpu"


def gigaam_install(target, vp, log):
    """Install the GigaAM dependencies; never a reason to fail the install.

    The vendored app/gigaam/ package imports these wheels. A failure leaves
    the engine unavailable and Whisper untouched, so the reason is written
    as a warning and the chain goes on. Returns True when the wheels are in
    place or the step was skipped by the Python floor, False on a failure.

    The floor is read from the .venv interpreter, not from the running
    installer: make_venv reuses an existing .venv as it is, and an update
    over an old install carries that .venv's older Python. A probe that
    cannot answer is a soft failure, so pip is never called blind.
    """
    try:
        probe = run_logged(
            [vp, "-c", GIGAAM_VERSION_PROBE], log,
            label="python -c <probe the .venv Python version>")
        version = tuple(int(part) for part in
                        (probe.stdout or "").strip().split("."))
        if version < GIGAAM_MIN_PYTHON:
            log.write(GIGAAM_SKIP_LINE)
            return True
        run_logged([vp, "-m", "pip", "install",
                    "--disable-pip-version-check", "-r",
                    os.path.join(target, "requirements-gigaam.txt"),
                    "--extra-index-url", GIGAAM_INDEX_URL], log)
    except (InstallError, OSError, ValueError) as error:
        log.write(f"   [!] GigaAM dependencies were not installed: {error}; "
                  "the engine stays unavailable, dictation continues on Whisper")
        return False
    return True


def gigaam_step(target, vp, log):
    """The GigaAM step as the install chain logs it; never raises.

    A soft failure is not an [OK], so this wrapper stays out of the generic
    step(): the step is optional by design and says so in its own lines.
    """
    log.write("")
    log.write("[step] GigaAM (pip) - torch, torchaudio and the package deps")
    if not gigaam_install(target, vp, log):
        log.write("   [!] the install continues; dictation stays on Whisper")
        return False
    log.write("   [OK]")
    return True


def model_step(target, model, vp, log):
    dest = os.path.join(target, "models", model.replace("/", "--"))
    if os.path.exists(os.path.join(dest, "model.bin")):
        log.write(f"   model already present in {dest}")
        return
    probe = run_logged(
        [vp, "-c", PROBE_SNIPPET, model], log,
        label=f"python -c <probe the Hugging Face cache for {model}>")
    if "CACHED" in (probe.stdout or ""):
        log.write("   model already in the shared Hugging Face cache - "
                  "the service will load it offline")
        return
    log.write(f"   downloading to {dest} (first-time install, the only step "
              "using the network)")
    run_logged(
        [vp, "-c", DOWNLOAD_SNIPPET, model, dest], log,
        label=f"python -c <download {model} to {dest}>")


def write_config(target, model, device, compute, language, log, ask=None):
    """Write a fresh config, or fix the device of an existing one.

    A config left with device=cuda on a machine without CUDA is the exact
    trap the audit found: the service would fail to start. On an interactive
    run the change is confirmed; an unattended run (the updater's reinstall)
    applies it and writes the reason to the log.
    """
    path = os.path.join(target, "config.json")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as handle:
                cfg = json.load(handle)
        except (OSError, ValueError):
            cfg = {}
        changed = {}
        if cfg.get("device") != device:
            changed["device"] = (cfg.get("device"), device)
        if cfg.get("compute_type") != compute:
            changed["compute_type"] = (cfg.get("compute_type"), compute)
        if changed:
            question = ", ".join(f"{k}: {old} -> {new}"
                                 for k, (old, new) in changed.items())
            if ask is not None and not ask(question):
                log.write(f"   config.json kept as is (detected: {question})")
                return False
            cfg.update({"device": device, "compute_type": compute})
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(cfg, handle, ensure_ascii=False, indent=2)
            log.write(f"   config.json updated ({question})")
        if not cfg.get("language"):
            cfg["language"] = language
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(cfg, handle, ensure_ascii=False, indent=2)
            log.write(f"   config.json: language={language} (it was missing)")
        else:
            log.write("   config.json already exists - model and language kept")
        return True
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"model": model, "device": device,
                       "compute_type": compute,
                       "language": language, "locale": "auto"},
                      handle, ensure_ascii=False, indent=2)
    except OSError as error:
        raise InstallError(f"cannot write config.json: {error}") from None
    log.write(f"   device={device} compute_type={compute} "
              f"language={language} locale=auto")
    return True


def run_selftest(target, vp, log):
    result = run_logged([vp, os.path.join(target, "main.py"), "--selftest"],
                        log, cwd=target)
    return result.returncode


def plan(target, model, device, language, dry_run, log):
    """Print the step list; in dry-run nothing is executed."""
    step(log, "Copy app/ into the service folder",
         f"copytree app/ -> {target}", dry_run=dry_run)
    step(log, "Test WAV",
         f"copy test_ru.wav -> {target}\\test_ru.wav (needed by --selftest)", dry_run=dry_run)
    legacy = legacy_detected()
    step(log, "Old install",
         f"copy config, hotwords and models from {legacy} if present; "
         "drop the old shortcuts" if legacy else "no WhisperDictation folder found",
         dry_run=dry_run)
    step(log, "Virtual environment .venv",
         f"python -m venv {target}\\.venv", dry_run=dry_run)
    step(log, "Dependencies (pip)",
         f".venv pip install -r {requirements_file(device)} ("
         + ("base + CUDA wheels" if device == "cuda" else "base only; no CUDA wheels")
         + ")", dry_run=dry_run)
    step(log, "GigaAM (pip)",
         ".venv pip install -r requirements-gigaam.txt (torch and torchaudio "
         "from the CPU wheel index, ~1.6 GB; skipped below Python 3.11, and a "
         "failure never stops the install)", dry_run=dry_run)
    step(log, f"Model {model}",
         "probe the Hugging Face cache; if missing, download to "
         f"{target}\\models\\{model} (~{MODEL_GB[model]:.1f} GB, the only step using the network)", dry_run=dry_run)
    step(log, "config.json",
         f"write model, device={device}, compute_type for {device}, "
         f"language={language} (fix the device of an existing config)",
         dry_run=dry_run)
    step(log, "Shortcuts",
         f"desktop + startup + Start menu: {LNKS[0]} -> pythonw.exe main.py, "
         "icon app/assets/icon.ico", dry_run=dry_run)
    step(log, "Settings > Apps",
         "per-user uninstall entry: uninstall.cmd",
         dry_run=dry_run)
