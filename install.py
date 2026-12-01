"""VibeForma - local installer (stdlib only; heavy deps go into the venv).

Usage:
  install.cmd                     one-click (double click)
  python install.py               same as install.cmd
  python install.py --model large-v3
  python install.py --models large-v3-turbo,v4_rnnt
  python install.py --language ru
  python install.py --dry-run     show the plan without executing
  python install.py --cpu         force CPU (int8): no CUDA wheels

Without explicit --model/--models/--input-device the installer asks: a Tk
dialog (one dropdown per engine, the microphone and the language) on an
interactive run - large-v3-turbo and v4_rnnt selected on any machine; the
configured model when config.json already exists (a catalog name, or a CT2
folder / Hugging Face repo id already on disk); the same defaults silently
on an unattended run. --model installs exactly that one Whisper model, no
window (the updater's contract); --models takes one model per engine and
--input-device the microphone. Language: Windows locale, en as fallback.

The install is a transaction. The environment is checked before anything is
written; the first failed step stops the chain (no shortcuts, no config, no
launch); a fresh install removes what it created, an existing install is
restored from a backup. Every step and error tail goes to install.log in
%LOCALAPPDATA%\\VibeForma\\logs (override with --log).
"""
import argparse
import json
import os
import shutil
import subprocess  # noqa: F401 - tests patch install.subprocess
import sys

from install_core import (
    APP_DIR,
    DEFAULT_MODEL,
    DEFAULT_MODEL_CPU,
    DEFAULT_TARGET,
    DOWNLOAD_SNIPPET,
    FREE_SPACE_HEADROOM_GB,
    INSTALL_LOG_NAME,
    INSTALL_MARKER,
    LEGACY_DIR_NAME,
    LEGACY_LINKS_PS,
    LNKS,
    LOG_TAIL_LINES,
    MODEL_GB,
    MODELS,
    OWN_DIRS,
    PROBE_SNIPPET,
    PRODUCT_DIRS,
    PRODUCT_FILES,
    PYTHON_MAX_EXCLUSIVE,
    PYTHON_MIN,
    REPO_DIR,
    SHORTCUTS_PS,
    SUPPORTED_ARCH,
    UNINSTALL_KEY,
    UNINSTALL_VALUE_NAME,
    WINDOWS_MIN_BUILD,
    CommandFailed,
    InstallError,
    InstallLog,
    StepFailed,
    _quote,
    _tail,
    app_version,
    log_path_default,
    model_description,
    run_logged,
    say,
    step,
    write_ps1,
)
from install_env import (
    INSTALLER_TEXTS,
    _canon,
    _existing_ancestor,
    active_gigaam,
    active_whisper,
    add_model_flags,
    ask_console,
    check_arch,
    check_disk,
    check_python_version,
    check_windows,
    check_writable,
    choose_setup,
    choose_target,
    default_choice,
    default_model,
    detect_compute,
    free_bytes,
    hf_hub_cache_dir,
    installer_language,
    installer_text,
    language_from_locale,
    log_model_plan,
    looks_like_install,
    model_is_local,
    models_from_args,
    protected_reason,
    stdin_tty,
    supported_languages,
    target_state,
    windows_language,
)
from install_steps import (
    backup_target,
    cleanup_fresh,
    copy_app,
    copy_test_wav,
    fresh_cleanup,
    gigaam_install,
    gigaam_step,
    make_venv,
    models_step,
    pip_install,
    plan,
    product_entries,
    requirements_file,
    restore_target,
    rollback_existing,
    run_selftest,
    write_config,
    write_marker,
)
from install_system import (
    legacy_detected,
    legacy_dir,
    make_shortcuts,
    migrate_legacy,
    remove_legacy_shortcuts,
    remove_uninstall_entry,
    run_service,
    service_command,
    uninstall_entry_values,
    write_uninstall_entry,
)

__all__ = [
    APP_DIR, CommandFailed, DEFAULT_MODEL, DEFAULT_MODEL_CPU, DEFAULT_TARGET,
    DOWNLOAD_SNIPPET, FREE_SPACE_HEADROOM_GB, INSTALLER_TEXTS, INSTALL_LOG_NAME,
    INSTALL_MARKER, InstallError, InstallLog, LEGACY_DIR_NAME, LEGACY_LINKS_PS,
    LNKS, LOG_TAIL_LINES, MODELS, MODEL_GB, OWN_DIRS, PROBE_SNIPPET,
    PRODUCT_DIRS, PRODUCT_FILES, PYTHON_MAX_EXCLUSIVE, PYTHON_MIN, REPO_DIR,
    SHORTCUTS_PS, SUPPORTED_ARCH, StepFailed, UNINSTALL_KEY,
    UNINSTALL_VALUE_NAME, WINDOWS_MIN_BUILD, _canon, _existing_ancestor,
    _quote, _tail, active_gigaam, active_whisper, add_model_flags, app_version,
    ask_console, backup_target, check_arch, check_disk, check_python_version,
    check_windows, check_writable, choose_setup, choose_target, cleanup_fresh,
    copy_app, copy_test_wav, default_choice, default_model, detect_compute,
    free_bytes, fresh_cleanup, gigaam_install, gigaam_step, hf_hub_cache_dir,
    installer_language, installer_text, language_from_locale, legacy_detected,
    legacy_dir, log_model_plan, log_path_default, looks_like_install,
    make_shortcuts, make_venv, migrate_legacy, model_description, model_is_local,
    models_from_args, models_step, pip_install, plan, product_entries,
    protected_reason, remove_legacy_shortcuts, remove_uninstall_entry,
    requirements_file, restore_target, rollback_existing, run_logged,
    run_selftest, run_service, say, service_command, stdin_tty, step,
    supported_languages, target_state, uninstall_entry_values, windows_language,
    write_config, write_marker, write_ps1, write_uninstall_entry,
]


def run(args, log):
    version = app_version()
    log.write("VibeForma {} - installation{}".format(version, "  (dry-run: plan only)" if args.dry_run else ""))
    log.write(f"Log: {log.path}" if log.persist else "Log: not written (dry-run)")
    if sys.platform != "win32":
        log.start()
        log.write("[X] The installer targets Windows 10/11.")
        return 1

    target = os.path.abspath(os.path.expandvars(args.target))
    device, compute = detect_compute(args.cpu)
    language = (args.language or "").strip().lower() or windows_language()
    if language not in supported_languages():
        log.start()
        log.write("[X] Unknown language {} - available: {}".format(
            language, ", ".join(supported_languages())))
        return 1

    local_model = False
    try:
        choice = models_from_args(args)
    except InstallError as error:
        log.start()
        log.write(f"[X] {error}")
        return 1
    if choice is None:
        # no explicit flag: the config keeps its model, the wizard asks
        choice = {}
        cfg_path = os.path.join(target, "config.json")
        configured = None
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, encoding="utf-8") as f:
                    configured = json.load(f).get("model")
            except (OSError, ValueError):
                configured = None
            if configured in MODELS:
                log.write(f"Existing config found - model {configured}")
                choice = {"models": [configured], "model": configured, "gigaam_model": "", "language": ""}
            elif configured and not args.dry_run and model_is_local(configured):
                # a CT2 folder or a cached repo id: keep it, and neither
                # download the catalog default nor reserve space for it
                # (card-354 F52)
                log.write(f"Existing config found - local model {configured}")
                local_model = True
                choice = {"models": [], "model": configured, "gigaam_model": "", "language": ""}
        if not choice and not args.dry_run:
            choice = choose_setup(log, device, language)
            if choice is None:
                log.start()
                log.write(installer_text(installer_language(), "cancelled"))
                return 0
        if not choice:
            choice = default_choice()  # dry-run: plan only, no dialog
    models = choice.get("models") or []
    language = choice.get("language") or language
    model = choice.get("model") or ""
    gigaam_model = ""

    log.write(f"Target folder: {target}")
    log_model_plan(log, choice, device, compute, local_model)
    log.write("-" * 62)

    created = not os.path.exists(target)
    try:
        check_windows()
        check_arch()
        check_python_version()
        reason = protected_reason(target)
        if reason:
            raise InstallError(
                f"the target {target} is protected ({reason}); choose a normal folder "
                "such as the default")
        state = target_state(target)
        if models:
            # the disk gate sizes the whole download before the first write
            check_disk(target, models)
        if not args.dry_run:
            check_writable(target)
    except InstallError as error:
        log.start()
        log.write(f"[X] Preflight failed: {error}")
        log.write("Nothing was written.")
        if created and os.path.exists(target):
            # drop the handle first: a locked logs/install.log makes the
            # cleanup leave the target behind and block the next run
            log.close()
            shutil.rmtree(target, ignore_errors=True)
        return 1
    log.start()
    log.write("[preflight] Windows build, architecture, Python, target folder "
              f"and disk: OK ({state} install)")

    if args.dry_run:
        plan(target, models, device, language, True, log)
        log.write("")
        log.write("-" * 62)
        log.write("Plan ready (dry-run - nothing was executed).")
        return 0

    backup = None
    keep_backup = False
    remove_fresh = fresh_cleanup(target, created, state)
    try:
        if state == "existing":
            # the backup runs before write_marker: taken after it, the
            # snapshot would already hold the failed attempt's marker
            backup = backup_target(target, log)
            log.write("   existing install detected - rollback is ready")
        write_marker(target, model, device, complete=False)

        step(log, "Copy app/ into the service folder",
             f"copytree app/ -> {target}", lambda: copy_app(target))
        step(log, "Test WAV", "copy test_ru.wav",
             lambda: copy_test_wav(target))
        legacy = legacy_detected()
        if legacy:
            step(log, "Old install",
                 f"copy config, hotwords and models from {legacy}",
                 lambda: migrate_legacy(target, legacy, log, model=model))
        else:
            log.write("")
            log.write("[step] Old install - no WhisperDictation folder found")
        step(log, "Virtual environment .venv", "python -m venv",
             lambda: make_venv(target, os.path.join(
                 target, ".venv", "Scripts", "python.exe"), log))
        vp = os.path.join(target, ".venv", "Scripts", "python.exe")
        step(log, "Dependencies (pip)",
             f"pip install -r {requirements_file(device)}",
             lambda: pip_install(target, vp, device, log))
        # its own log block: a soft failure keeps Whisper and names the reason
        gigaam_ok = gigaam_step(target, vp, log)
        if local_model:
            log.write("")
            log.write(f"[step] Model {model} - stays as configured, "
                      "no probe, no download")
        else:
            # the set through the shared store; the active pair is what landed
            ready = models_step(target, models, vp, log, gigaam_ready=gigaam_ok) or []
            model = active_whisper(ready)
            gigaam_model = active_gigaam(ready)
        step(log, "config.json", "write or fix model, device and language",
             lambda: write_config(target, model, device, compute, language,
                                  log, ask=ask_console, gigaam_model=gigaam_model,
                                  input_device=choice.get("input_device")))
        step(log, "Shortcuts", "desktop + startup + Start menu",
             lambda: make_shortcuts(target, log))
        if legacy:
            step(log, "Old shortcuts", "drop the WhisperDictation shortcuts",
                 lambda: remove_legacy_shortcuts(log, legacy))
        step(log, "Settings > Apps", "per-user uninstall entry",
             lambda: write_uninstall_entry(target, log, version=version))
        if args.selftest:
            step(log, "Selftest", "main.py --selftest (model, WAV, clipboard)",
                 lambda: run_selftest(target, vp, log))
        if args.no_run:
            log.write("")
            log.write("[step] Launch the service - skipped (--no-run)")
        else:
            step(log, "Launch the service", "start run.cmd (tray + panel)",
                 lambda: run_service(target))
    except StepFailed as error:
        log.write("")
        log.write(f"[X] Installation stopped at step '{error.title}': {error.reason}")
        if backup is not None:
            keep_backup = rollback_existing(
                target, backup, device, log, make_venv=make_venv,
                pip_install=pip_install, gigaam_install=gigaam_install)
        else:
            remove_fresh(log)
            log.write("   partial installation removed")
        log.write(f"Log: {log.path}")
        return 1
    except InstallError as error:
        log.write(f"[X] Installation could not start: {error}")
        if state == "fresh":
            remove_fresh(log)
        log.write(f"Log: {log.path}")
        return 1
    finally:
        # a rollback that failed halfway leaves the backup as the only copy
        # of the old install: then it is kept, not deleted
        if backup is not None and not keep_backup:
            shutil.rmtree(backup[0], ignore_errors=True)

    try:
        write_marker(target, model, device, complete=True)
    except InstallError as error:
        log.write(f"[X] {error}")
        log.write(f"Log: {log.path}")
        return 1
    log.write("")
    log.write("-" * 62)
    log.write(installer_text(installer_language(), "done"))
    log.write(f"Log: {log.path}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="VibeForma installer")
    add_model_flags(ap)
    ap.add_argument("--language", default="",
                    help="recognition language code (default: the Windows "
                         "locale; en when it has no matching code)")
    ap.add_argument("--target", default="",
                    help="service folder; default: ask in a console, "
                         "%%LOCALAPPDATA%%\\VibeForma when unattended")
    ap.add_argument("--dry-run", action="store_true",
                    help="show the plan without executing")
    ap.add_argument("--no-run", action="store_true",
                    help="do not launch the service at the end")
    ap.add_argument("--selftest", action="store_true",
                    help="run app/main.py --selftest after a successful install")
    ap.add_argument("--cpu", action="store_true",
                    help="force CPU (int8) even when CUDA is present")
    ap.add_argument("--log", default="",
                    help="install log path (default: "
                         "%%LOCALAPPDATA%%\\VibeForma\\logs\\install.log)")
    args = ap.parse_args()
    if not args.target.strip():
        args.target = choose_target()
    # the default log lives outside the target folder, so a failed run can
    # always remove what it created; an explicit --log keeps priority
    log_path = args.log or log_path_default()
    log = InstallLog(log_path if (args.log or not args.dry_run) else None,
                     persist=not args.dry_run or bool(args.log))
    try:
        return run(args, log)
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
