"""Installer steps: copy, venv, dependency and model steps, plan."""
import contextlib
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import model_catalog
import model_files
import model_store

import install_env
from install_core import (
    APP_DIR,
    INSTALL_MARKER,
    LNKS,
    MODEL_GB,
    PROBE_SNIPPET,
    PRODUCT_DIRS,
    PRODUCT_FILES,
    REPO_DIR,
    SOURCE_SKIP_FILES,
    CommandFailed,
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


# The Whisper fetch child of the model store: it mirrors the cache probe,
# then downloads into the target's models folder, printing "PROGRESS done
# total" lines the installer streams into its progress dict (card-432).
# The text carries "local_dir=dest": the transaction tests key on it.
MODELS_PROGRESS_SNIPPET = """import os, sys
from huggingface_hub import snapshot_download
name, dest = sys.argv[1], sys.argv[2]
overrides = {"large-v3-turbo": "dropbox-dash/faster-whisper-large-v3-turbo"}
repo = name if "/" in name else overrides.get(name, "Systran/faster-whisper-%s" % name)
def _report(stage):
    done = int(stage.get("downloaded") or 0)
    total = int(stage.get("indexed_size") or 0)
    print("PROGRESS %d %d" % (done, max(total, done, 1)), flush=True)
snapshot_download(repo, local_dir=dest, progress_callback=_report)
mb = os.path.getsize(os.path.join(dest, "model.bin")) / (1024 * 1024)
print("DOWNLOADED model.bin %.0f MB" % mb)
"""


def _whisper_runner(vp, log):
    """The installer's Whisper fetcher: a venv child running huggingface_hub.

    Returns "already" (with a shared detail on the progress dict) when the
    cache probe finds the snapshot: no second copy, the service loads it
    offline; otherwise the child downloads and prints PROGRESS lines. A
    pipe cannot always be opened for the child - a stand-in interpreter in
    tests, an odd console - then the same command runs plainly through the
    logged ``subprocess.run`` path, without live percentages; the outcome
    is identical (card-432).
    """
    def run(entry, root, progress, cancel):
        dest = model_files.whisper_dir(root, entry.id)
        probe = run_logged(
            [vp, "-c", PROBE_SNIPPET, entry.id], log,
            label=f"python -c <probe the Hugging Face cache for {entry.id}>")
        if "CACHED" in (probe.stdout or ""):
            progress.update(phase="done", name=entry.id, detail="shared")
            return "already"
        if cancel is not None and cancel.is_set():
            raise model_store.DownloadCancelled(entry.id)
        cmd = [vp, "-c", MODELS_PROGRESS_SNIPPET, entry.id, dest]
        try:
            _stream_child(cmd, log, progress, entry, dest, cancel)
        except OSError:
            run_logged(cmd, log,
                       label=f"python -c <download {entry.id} to {dest}>")
            if cancel is not None and cancel.is_set():
                shutil.rmtree(dest, ignore_errors=True)
                raise model_store.DownloadCancelled(entry.id) from None
            return "downloaded"
        return "downloaded"
    return run


def _stream_child(cmd, log, progress, entry, dest, cancel):
    """Run the fetch child, stream its PROGRESS lines, honor cancel."""
    log.write(f"   $ python -c <download {entry.id} to {dest}>")
    proc = subprocess.Popen(  # noqa: S603 - fixed argument lists, no shell
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace")

    def _reader():
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("PROGRESS "):
                parts = line.split()
                if len(parts) == 3:
                    try:
                        done, total = int(parts[1]), int(parts[2])
                        progress.update(phase="download", name=entry.id,
                                        done=done, total=max(done, total))
                    except ValueError:
                        pass
            elif line:
                log.write(f"   {line}")

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    while proc.poll() is None:
        if cancel is not None and cancel.is_set():
            proc.terminate()
            break
        time.sleep(0.1)
    reader.join(timeout=5)
    if cancel is not None and cancel.is_set():
        proc.wait(timeout=10)
        shutil.rmtree(dest, ignore_errors=True)
        raise model_store.DownloadCancelled(entry.id)
    tail = (proc.stderr.read() if proc.stderr is not None else "") or ""
    log.write(f"   rc={proc.returncode}")
    if proc.returncode != 0:
        shown = "\n   ".join(tail.strip().splitlines()[-12:])
        if shown:
            log.write(f"   {shown}")
        raise CommandFailed(f"download {entry.id}", proc.returncode, tail)
    progress.update(phase="done", name=entry.id)


def models_step(target, models, vp, log, gigaam_ready=True):
    """Download the selected set through the shared store; list what is ready.

    Every model is its own logged step; the one progress window spans them,
    running the downloads in a thread it polls. A cancelled download is a
    soft outcome inside its step: the staging goes, the id is named, the
    set continues. GigaAM weights wait for a passed GigaAM step - skipped
    or failed, they come on the engine's first enable instead and the
    install goes on with a named line (card-432).
    """
    root = os.path.join(target, "models")
    picked = [e for e in (model_catalog.by_id(m) for m in models) if e]
    ordered = ([e for e in picked if e.engine == "whisper"]
               + [e for e in picked if e.engine != "whisper"])
    if not any(e.engine == "whisper" for e in picked):
        # a GigaAM-only set: no Whisper step, no Hugging Face probe (card-436)
        log.write("   no Whisper model selected")
    window = install_env.ProgressWindow(log=log)
    ready = []
    runner = _whisper_runner(vp, log)

    def _fetch_one(entry, cancel):
        try:
            outcome = model_store.download(
                entry, root, progress=window.progress, cancel=cancel,
                runner=runner if entry.engine == "whisper" else None)
        except model_store.DownloadCancelled:
            log.write(f"   [!] {entry.id}: "
                      + install_env.installer_text(window.ui,
                                                   "download_cancelled"))
            return
        except model_store.SlotTaken as error:
            # the slots filled between the preflight and this download: a
            # named refusal in the log, never a traceback (card-456)
            log.write(f"   [!] {entry.id}: {error}")
            return
        ready.append(entry.id)
        if outcome == "downloaded":
            log.write(f"   {entry.id}: downloaded")
        elif str(window.progress.get("detail") or "") == "shared":
            log.write(f"   {entry.id} is already in the shared Hugging Face "
                      "cache - the service will load it offline")
        else:
            log.write(f"   {entry.id} is already on disk under {root}")

    def _fetch_all():
        for entry in ordered:
            if entry.engine == "gigaam" and not gigaam_ready:
                log.write(f"   GigaAM weights skipped: the GigaAM step did "
                          f"not pass; {entry.id} downloads on first enable")
                continue
            cancel = threading.Event()
            window.arm(cancel)
            window.progress.clear()
            window.progress.update(phase="download", name=entry.id,
                                   done=0, total=0, detail="")
            dest = (model_files.gigaam_root(root) if entry.engine == "gigaam"
                    else model_files.whisper_dir(root, entry.id))
            step(log, f"Model {entry.id}",
                 f"download to {dest} (~{entry.gb:.1f} GB)",
                 action=lambda e=entry, c=cancel: _fetch_one(e, c))
        return list(ready)

    return window.wait(_fetch_all) or []


def write_config(target, model, device, compute, language, log, ask=None,
                 gigaam_model="", input_device=None):
    """Write a fresh config, or fix the device of an existing one.

    A config left with device=cuda on a machine without CUDA is the exact
    trap the audit found: the service would fail to start. On an interactive
    run the change is confirmed; an unattended run (the updater's reinstall)
    applies it and writes the reason to the log. A fresh config also names
    the active GigaAM checkpoint of the set that downloaded and the chosen
    microphone ("" is the system default, card-456); an existing config
    keeps its model, its checkpoint and its weights untouched. Its
    input_device changes only on an explicit choice: None (no microphone
    question was asked) never overwrites the stored value with the empty
    system default, and the write does not depend on the device answer.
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
        wrote = False
        if changed:
            question = ", ".join(f"{k}: {old} -> {new}"
                                 for k, (old, new) in changed.items())
            if ask is not None and not ask(question):
                log.write(f"   config.json kept as is (detected: {question})")
            else:
                cfg.update({"device": device, "compute_type": compute})
                wrote = True
                log.write(f"   config.json updated ({question})")
        if input_device is not None and cfg.get("input_device", "") != input_device:
            cfg["input_device"] = str(input_device or "")
            wrote = True
            log.write("   config.json: input_device="
                      + (cfg["input_device"] or "system default"))
        if not cfg.get("language"):
            cfg["language"] = language
            wrote = True
            log.write(f"   config.json: language={language} (it was missing)")
        if not wrote:
            log.write("   config.json already exists - model and language kept")
            return True
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(cfg, handle, ensure_ascii=False, indent=2)
        except OSError as error:
            raise InstallError(f"cannot write config.json: {error}") from None
        return True
    data = {"model": model, "device": device, "compute_type": compute,
            "language": language, "locale": "auto",
            "input_device": input_device if input_device is not None else ""}
    if gigaam_model:
        data["gigaam_model"] = gigaam_model
    if not model:
        # a GigaAM-only set starts on the engine its weights serve
        data["engine"] = "gigaam"
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
    except OSError as error:
        raise InstallError(f"cannot write config.json: {error}") from None
    log.write(f"   device={device} compute_type={compute} "
              f"language={language} locale=auto "
              f"input_device={data['input_device'] or 'system default'}")
    return True


def run_selftest(target, vp, log):
    result = run_logged([vp, os.path.join(target, "main.py"), "--selftest"],
                        log, cwd=target)
    return result.returncode


def plan(target, models, device, language, dry_run, log):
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
    for model in models or []:
        entry = model_catalog.by_id(model)
        if entry is not None and entry.engine == "gigaam":
            step(log, f"Model {model}",
                 f"download from the GigaAM CDN to {target}\\models\\gigaam "
                 f"(~{entry.gb:.1f} GB)", dry_run=dry_run)
            continue
        gb = entry.gb if entry else MODEL_GB.get(model, 0.0)
        step(log, f"Model {model}",
             "probe the Hugging Face cache; if missing, download to "
             f"{target}\\models\\{model} (~{gb:.1f} GB, the only step "
             "using the network)", dry_run=dry_run)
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
