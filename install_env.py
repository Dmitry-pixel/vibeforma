"""Installer environment: languages, texts, preflight checks, target."""
import ast
import contextlib
import ctypes
import os
import platform
import shutil
import sys
import threading
import time

import model_store
from model_catalog import (
    LANGUAGE_MODELS,
    active_gigaam,
    active_whisper,
    by_id,
    default_gigaam,
    default_whisper,
    for_engine,
)
from model_files import hf_hub_cache_dir as hf_hub_cache_dir  # re-export
from model_files import hf_snapshot_present

from install_core import (
    APP_DIR,
    DEFAULT_MODEL,
    DEFAULT_TARGET,
    FREE_SPACE_HEADROOM_GB,
    INSTALL_MARKER,
    PYTHON_MAX_EXCLUSIVE,
    PYTHON_MIN,
    SUPPORTED_ARCH,
    WINDOWS_MIN_BUILD,
    InstallError,
    model_description,
    say,
)

ALL_MODEL_IDS = ", ".join(entry.id for entry in LANGUAGE_MODELS)


def default_models():
    """The ids the wizard pre-ticks and an unattended run takes (card-432).

    large-v3-turbo and v4_rnnt on any machine, CUDA or not: the CPU hint is
    a text, it never moves a checkbox.
    """
    return [default_whisper(), default_gigaam()]


def _choice(models, language, input_device=None):
    """One answer shape for the dialog, the console and the flags alike.

    ``input_device`` stays None when no microphone question was asked (the
    unattended path and a bare --model): an existing config then keeps its
    stored value, while "" is the explicit system default (card-456).
    """
    return {"models": list(models), "model": active_whisper(models),
            "gigaam_model": active_gigaam(models), "language": language,
            "input_device": input_device}


def supported_languages():
    """The LANGS tuple from app/config.py, read without importing the app."""
    try:
        with open(os.path.join(APP_DIR, "config.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError):
        return ()
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(getattr(t, "id", "") == "LANGS" for t in node.targets)
                and isinstance(node.value, (ast.Tuple, ast.List))):
            values = []
            for item in node.value.elts:
                if isinstance(item, ast.Constant) and isinstance(item.value, str):
                    values.append(item.value)
            return tuple(values)
    return ()


def language_from_locale(locale):
    """Recognition code from a Windows locale name; en when unsure."""
    if not locale:
        return "en"
    code = locale.replace("_", "-").split("-")[0].strip().lower()
    supported = supported_languages()
    if code in supported:
        return code
    return "en"


def windows_language():
    """The user's Windows locale, e.g. 'ru-RU'; 'en' off Windows or on error."""
    if sys.platform != "win32":
        return "en"
    try:
        kernel32 = ctypes.windll.kernel32
        size = 85
        buffer = ctypes.create_unicode_buffer(size)
        if kernel32.GetUserDefaultLocaleName(buffer, size):
            return language_from_locale(buffer.value)
    except (AttributeError, OSError):
        pass
    return "en"


def default_model(device):
    """The Whisper default of every machine: large-v3-turbo, CUDA or not.

    ``device`` stays in the signature for callers and old commands; card-432
    retired the small-on-CPU substitution, so the value answers the same
    either way.
    """
    return DEFAULT_MODEL


def model_is_local(value):
    """Whether a config model value names a model already on this machine.

    Two shapes: a CT2 model folder with model.bin, or a repo id whose
    snapshot in the shared Hugging Face cache has model.bin (the walk moved
    to ``model_files``, one rule for the installer and the store). The
    updater passes no --model, so without this a person working from their
    own model folder got the catalog default downloaded and disk-checked on
    every update (card-354 F52). Catalog names are the caller's business.
    """
    raw = str(value or "").strip()
    if not raw:
        return False
    folder = os.path.abspath(os.path.expandvars(os.path.expanduser(raw)))
    if os.path.isdir(folder) and os.path.isfile(os.path.join(folder, "model.bin")):
        return True
    return hf_snapshot_present(raw)


# Installer UI: ru on a Russian Windows, en everywhere else (fallback en).
# Log lines and step titles stay English on purpose - they are diagnostics
# read by maintainers, not by the person installing.


INSTALLER_TEXTS = {
    "en": {
        "title": "VibeForma - setup",
        "heading": "Choose the model to install",
        "hint": ("It downloads once and runs locally; "
                 "you can switch models later in Settings."),
        "models_heading": "Choose one model per engine",
        "models_hint": ('The selected model of each list downloads during '
                        'the install; "Do not download" leaves that engine '
                        'out. You can switch models later in Settings.'),
        "no_download": "Do not download",
        "whisper_group": "Whisper",
        "gigaam_group": "GigaAM",
        "whisper_where_gpu": ("Recognition runs on the GPU "
                              "(CTranslate2 CUDA wheels are installed)."),
        "whisper_where_cpu": ("Recognition runs on the CPU "
                              "(no CTranslate2 CUDA wheels)."),
        "gigaam_where_cpu": ("Recognition runs on the CPU: the installer "
                             "puts the CPU build of torch. GPU torch is a "
                             "separate decision."),
        "cpu_hint": (" No CUDA found - recognition goes to the CPU; "
                     "small is the lighter model, pick it in the list when "
                     "speed matters."),
        "gigaam_line": ("GigaAM checkpoints (v4_rnnt - more accurate, "
                        "v4_ctc - faster; Russian and English): the selected "
                        "one will download now, the others on the first "
                        "enable; switch the engine in Settings \u203a "
                        "Model & language."),
        "language_label": "Recognition language:",
        "language_hint": ("The model recognizes exactly this language; "
                          "you can switch it later in the tray or Settings."),
        "mic_label": "Microphone:",
        "mic_system_default": "System default",
        "install": "Install",
        "cancel": "Cancel",
        "no_models_selected": "select at least one model",
        "console_choose": "Choose the model to install:",
        "console_number": "Number [1-{n}] (Enter = {default}): ",
        "console_whisper": ("Whisper model [0 = do not download, 1-{n}] "
                            "(Enter = {default}): "),
        "console_gigaam": ("GigaAM model [0 = do not download, 1-{n}] "
                           "(Enter = {default}): "),
        "console_mic": ("Microphone [0 = system default, 1-{n}] "
                        "(Enter = {default}): "),
        "console_language": "Recognition language [en, ru, ...] (Enter = {language}): ",
        "unattended": "   no console attached - using {model} / {language}",
        "cancelled": "Installation cancelled - no model chosen.",
        "progress_line": "{name}: {done} of {total} MB ({percent} %)",
        "cancel_download": "Cancel",
        "download_cancelled": "cancelled, skipped",
        "unknown_model": "Unknown model {model} - available: {available}",
        "unknown_mic": "Unknown microphone {device} - using the system default",
        "one_model_per_engine": ("one_model_per_engine: the {engine} engine "
                                 "takes one model per install, not {first} "
                                 "and {second}"),
        "no_space": ("not enough free space: {need:.1f} GB needed, "
                     "{available:.1f} GB available"),
        "done": ("Done. Hotkey: Ctrl+Alt+Space (by default). "
                 "Tray icon + monitoring panel are up."),
    },
    "ru": {
        "title": "VibeForma - \u0443\u0441\u0442\u0430\u043d\u043e\u0432\u043a\u0430",
        "heading": "\u0412\u044b\u0431\u0435\u0440\u0438\u0442\u0435 \u043c\u043e\u0434\u0435\u043b\u044c \u0434\u043b\u044f \u0443\u0441\u0442\u0430\u043d\u043e\u0432\u043a\u0438",
        "hint": ("\u041e\u043d\u0430 \u0441\u043a\u0430\u0447\u0435\u0442\u0441\u044f \u043e\u0434\u0438\u043d \u0440\u0430\u0437 \u0438 \u0440\u0430\u0431\u043e\u0442\u0430\u0435\u0442 \u043b\u043e\u043a\u0430\u043b\u044c\u043d\u043e; "
                 "\u043c\u043e\u0434\u0435\u043b\u044c \u043c\u043e\u0436\u043d\u043e \u0441\u043c\u0435\u043d\u0438\u0442\u044c \u043f\u043e\u0437\u0436\u0435 \u0432 \u043d\u0430\u0441\u0442\u0440\u043e\u0439\u043a\u0430\u0445."),
        "models_heading": "\u0412\u044b\u0431\u0435\u0440\u0438\u0442\u0435 \u043f\u043e \u043e\u0434\u043d\u043e\u0439 \u043c\u043e\u0434\u0435\u043b\u0438 \u043d\u0430 \u0434\u0432\u0438\u0436\u043e\u043a",
        "models_hint": ("\u0412\u044b\u0431\u0440\u0430\u043d\u043d\u0430\u044f \u043c\u043e\u0434\u0435\u043b\u044c \u0438\u0437 \u043a\u0430\u0436\u0434\u043e\u0433\u043e \u0441\u043f\u0438\u0441\u043a\u0430 \u0441\u043a\u0430\u0447\u0430\u0435\u0442\u0441\u044f \u0432\u043e \u0432\u0440\u0435\u043c\u044f \u0443\u0441\u0442\u0430\u043d\u043e\u0432\u043a\u0438; \u00ab\u041d\u0435 \u0441\u043a\u0430\u0447\u0438\u0432\u0430\u0442\u044c\u00bb \u043e\u0441\u0442\u0430\u0432\u043b\u044f\u0435\u0442 \u0434\u0432\u0438\u0436\u043e\u043a \u0431\u0435\u0437 \u0437\u0430\u0433\u0440\u0443\u0437\u043a\u0438. \u041c\u043e\u0434\u0435\u043b\u044c \u043c\u043e\u0436\u043d\u043e \u043c\u0435\u043d\u044f\u0442\u044c \u043f\u043e\u0437\u0436\u0435 \u0432 \u043d\u0430\u0441\u0442\u0440\u043e\u0439\u043a\u0430\u0445."),
        "no_download": "\u041d\u0435 \u0441\u043a\u0430\u0447\u0438\u0432\u0430\u0442\u044c",
        "whisper_group": "Whisper",
        "gigaam_group": "GigaAM",
        "whisper_where_gpu": ("\u0420\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0432\u0430\u043d\u0438\u0435 \u043f\u043e\u0439\u0434\u0451\u0442 \u043d\u0430 GPU "
                              "(\u0443\u0441\u0442\u0430\u043d\u043e\u0432\u043b\u0435\u043d\u044b CUDA-\u043a\u043e\u043b\u0451\u0441\u0430 CTranslate2)."),
        "whisper_where_cpu": ("\u0420\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0432\u0430\u043d\u0438\u0435 \u043f\u043e\u0439\u0434\u0451\u0442 \u043d\u0430 CPU "
                              "(CUDA-\u043a\u043e\u043b\u0451\u0441 CTranslate2 \u043d\u0435\u0442)."),
        "gigaam_where_cpu": ("\u0420\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0432\u0430\u043d\u0438\u0435 \u043f\u043e\u0439\u0434\u0451\u0442 \u043d\u0430 CPU: \u0443\u0441\u0442\u0430\u043d\u043e\u0432\u0449\u0438\u043a "
                             "\u0441\u0442\u0430\u0432\u0438\u0442 CPU-\u0441\u0431\u043e\u0440\u043a\u0443 torch. torch \u0441 CUDA - "
                             "\u043e\u0442\u0434\u0435\u043b\u044c\u043d\u043e\u0435 \u0440\u0435\u0448\u0435\u043d\u0438\u0435."),
        "cpu_hint": (" CPU \u043d\u0435 \u043d\u0430\u0439\u0434\u0435\u043d\u0430 - \u0440\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0432\u0430\u043d\u0438\u0435 \u043f\u043e\u0439\u0434\u0451\u0442 \u043d\u0430 \u043f\u0440\u043e\u0446\u0435\u0441\u0441\u043e\u0440; "
                     "small \u043b\u0435\u0433\u0447\u0435, \u0432\u044b\u0431\u0435\u0440\u0438\u0442\u0435 \u0435\u0433\u043e \u0432 \u0441\u043f\u0438\u0441\u043a\u0435, \u0435\u0441\u043b\u0438 \u0432\u0430\u0436\u043d\u0430 \u0441\u043a\u043e\u0440\u043e\u0441\u0442\u044c."),
        "gigaam_line": ("\u0427\u0435\u043a\u043f\u043e\u0438\u043d\u0442\u044b GigaAM (v4_rnnt - \u0442\u043e\u0447\u043d\u0435\u0435, v4_ctc - "
                        "\u0431\u044b\u0441\u0442\u0440\u0435\u0435; \u0440\u0443\u0441\u0441\u043a\u0438\u0439 \u0438 \u0430\u043d\u0433\u043b\u0438\u0439\u0441\u043a\u0438\u0439): \u0432\u044b\u0431\u0440\u0430\u043d\u043d\u044b\u0439 \u0441\u043a\u0430\u0447\u0430\u0435\u0442\u0441\u044f \u0441\u0435\u0439\u0447\u0430\u0441, \u043e\u0441\u0442\u0430\u043b\u044c\u043d\u044b\u0435 - \u043f\u0440\u0438 \u043f\u0435\u0440\u0432\u043e\u043c \u0432\u043a\u043b\u044e\u0447\u0435\u043d\u0438\u0438; \u0432\u043a\u043b\u044e\u0447\u0430\u0435\u0442\u0441\u044f \u0432 \u043d\u0430\u0441\u0442\u0440\u043e\u0439\u043a\u0430\u0445 \u203a "
                        "\u00ab\u041c\u043e\u0434\u0435\u043b\u044c \u0438 \u044f\u0437\u044b\u043a\u00bb."),
        "language_label": "\u042f\u0437\u044b\u043a \u0440\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0432\u0430\u043d\u0438\u044f:",
        "language_hint": ("\u041c\u043e\u0434\u0435\u043b\u044c \u0440\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0451\u0442 \u0440\u043e\u0432\u043d\u043e \u044d\u0442\u043e\u0442 \u044f\u0437\u044b\u043a; "
                          "\u0435\u0433\u043e \u043c\u043e\u0436\u043d\u043e \u0441\u043c\u0435\u043d\u0438\u0442\u044c \u043f\u043e\u0437\u0436\u0435 \u0432 \u0442\u0440\u0435\u0435 \u0438\u043b\u0438 \u043d\u0430\u0441\u0442\u0440\u043e\u0439\u043a\u0430\u0445."),
        "mic_label": "\u041c\u0438\u043a\u0440\u043e\u0444\u043e\u043d:",
        "mic_system_default": "\u041f\u043e \u0443\u043c\u043e\u043b\u0447\u0430\u043d\u0438\u044e \u0432 \u0441\u0438\u0441\u0442\u0435\u043c\u0435",
        "install": "\u0423\u0441\u0442\u0430\u043d\u043e\u0432\u0438\u0442\u044c",
        "cancel": "\u041e\u0442\u043c\u0435\u043d\u0430",
        "no_models_selected": "\u0432\u044b\u0431\u0435\u0440\u0438\u0442\u0435 \u0445\u043e\u0442\u044f \u0431\u044b \u043e\u0434\u043d\u0443 \u043c\u043e\u0434\u0435\u043b\u044c",
        "console_choose": "\u0412\u044b\u0431\u0435\u0440\u0438\u0442\u0435 \u043c\u043e\u0434\u0435\u043b\u044c \u0434\u043b\u044f \u0443\u0441\u0442\u0430\u043d\u043e\u0432\u043a\u0438:",
        "console_number": "\u041d\u043e\u043c\u0435\u0440 [1-{n}] (Enter = {default}): ",
        "console_whisper": ("\u041c\u043e\u0434\u0435\u043b\u044c Whisper [0 = \u043d\u0435 \u0441\u043a\u0430\u0447\u0438\u0432\u0430\u0442\u044c, 1-{n}] "
                            "(Enter = {default}): "),
        "console_gigaam": ("\u041c\u043e\u0434\u0435\u043b\u044c GigaAM [0 = \u043d\u0435 \u0441\u043a\u0430\u0447\u0438\u0432\u0430\u0442\u044c, 1-{n}] "
                           "(Enter = {default}): "),
        "console_mic": ("\u041c\u0438\u043a\u0440\u043e\u0444\u043e\u043d [0 = \u043f\u043e \u0443\u043c\u043e\u043b\u0447\u0430\u043d\u0438\u044e \u0432 \u0441\u0438\u0441\u0442\u0435\u043c\u0435, 1-{n}] "
                        "(Enter = {default}): "),
        "console_language": "\u042f\u0437\u044b\u043a \u0440\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0432\u0430\u043d\u0438\u044f [en, ru, ...] (Enter = {language}): ",
        "unattended": "   \u043a\u043e\u043d\u0441\u043e\u043b\u044c \u043d\u0435 \u043f\u043e\u0434\u043a\u043b\u044e\u0447\u0435\u043d\u0430 - \u0431\u0435\u0440\u0443 {model} / {language}",
        "cancelled": "\u0423\u0441\u0442\u0430\u043d\u043e\u0432\u043a\u0430 \u043e\u0442\u043c\u0435\u043d\u0435\u043d\u0430 - \u043c\u043e\u0434\u0435\u043b\u044c \u043d\u0435 \u0432\u044b\u0431\u0440\u0430\u043d\u0430.",
        "progress_line": "{name}: {done} \u0438\u0437 {total} \u041c\u0411 ({percent} %)",
        "cancel_download": "\u041e\u0442\u043c\u0435\u043d\u0430",
        "download_cancelled": "\u043e\u0442\u043c\u0435\u043d\u0435\u043d\u043e, \u043f\u0440\u043e\u043f\u0443\u0449\u0435\u043d\u043e",
        "unknown_model": "\u041d\u0435\u0438\u0437\u0432\u0435\u0441\u0442\u043d\u0430\u044f \u043c\u043e\u0434\u0435\u043b\u044c {model} - \u0434\u043e\u0441\u0442\u0443\u043f\u043d\u044b: {available}",
        "unknown_mic": "\u041d\u0435\u0438\u0437\u0432\u0435\u0441\u0442\u043d\u044b\u0439 \u043c\u0438\u043a\u0440\u043e\u0444\u043e\u043d {device} - \u0431\u0435\u0440\u0443 \u0441\u0438\u0441\u0442\u0435\u043c\u043d\u044b\u0439 \u043f\u043e \u0443\u043c\u043e\u043b\u0447\u0430\u043d\u0438\u044e",
        "one_model_per_engine": ("one_model_per_engine: \u0434\u0432\u0438\u0436\u043e\u043a {engine} \u043f\u0440\u0438\u043d\u0438\u043c\u0430\u0435\u0442 \u043e\u0434\u043d\u0443 \u043c\u043e\u0434\u0435\u043b\u044c \u0437\u0430 \u0443\u0441\u0442\u0430\u043d\u043e\u0432\u043a\u0443, \u0430 \u043d\u0435 {first} \u0438 {second}"),
        "no_space": ("\u043d\u0435 \u0445\u0432\u0430\u0442\u0430\u0435\u0442 \u0441\u0432\u043e\u0431\u043e\u0434\u043d\u043e\u0433\u043e \u043c\u0435\u0441\u0442\u0430: \u043d\u0443\u0436\u043d\u043e {need:.1f} \u0413\u0411, "
                     "\u0441\u0432\u043e\u0431\u043e\u0434\u043d\u043e {available:.1f} \u0413\u0411"),
        "done": ("\u0413\u043e\u0442\u043e\u0432\u043e. \u0413\u043e\u0440\u044f\u0447\u0430\u044f \u043a\u043b\u0430\u0432\u0438\u0448\u0430: Ctrl+Alt+Space (\u043f\u043e \u0443\u043c\u043e\u043b\u0447\u0430\u043d\u0438\u044e). "
                 "\u0418\u043a\u043e\u043d\u043a\u0430 \u0432 \u0442\u0440\u0435\u0435 \u0438 \u043f\u0430\u043d\u0435\u043b\u044c \u043c\u043e\u043d\u0438\u0442\u043e\u0440\u0438\u043d\u0433\u0430 \u0437\u0430\u043f\u0443\u0449\u0435\u043d\u044b."),
    },
}


def installer_language(locale=None):
    """Installer UI language from a Windows locale; en is the fallback."""
    raw = str(locale if locale is not None else windows_language() or "")
    code = raw.replace("_", "-").split("-")[0].strip().lower()
    return "ru" if code == "ru" else "en"


def installer_text(lang, key, **kw):
    """A user-facing installer string; an unknown key falls back to en."""
    table = INSTALLER_TEXTS.get(lang) or INSTALLER_TEXTS["en"]
    text = table.get(key)
    if text is None:
        text = INSTALLER_TEXTS["en"].get(key, key)
    return text.format(**kw) if kw else text


def stdin_tty():
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except Exception:  # noqa: BLE001 - the probe falls back instead of failing the install
        return False


def choose_target(ask=None, interactive=None):
    """Where to install: a console question, the default when unattended."""
    tty = stdin_tty() if interactive is None else interactive
    if not tty:
        return DEFAULT_TARGET
    asker = input if ask is None else ask
    question = (f"Папка установки"
                f" [{DEFAULT_TARGET}]: ")
    try:
        answer = asker(question)
    except EOFError:
        return DEFAULT_TARGET
    answer = (answer or "").strip().strip('"').strip("'")
    if not answer:
        return DEFAULT_TARGET
    return os.path.abspath(os.path.expanduser(os.path.expandvars(answer)))


def whisper_where(device, ui=None):
    """Where Whisper recognition runs, as one line beside its group.

    GPU when the CTranslate2 CUDA wheels went in (requirements-cuda), CPU
    otherwise. A signature only: it installs nothing and moves no dropdown.
    """
    lang = ui or installer_language()
    key = "whisper_where_gpu" if device == "cuda" else "whisper_where_cpu"
    return installer_text(lang, key)


def gigaam_where(ui=None):
    """Where GigaAM runs: the CPU build of torch the installer pins.

    GPU torch is a separate decision and a separate card; this is the
    warning the wizard shows, not a new install route (card-432).
    """
    return installer_text(ui or installer_language(), "gigaam_where_cpu")


class WaveInCapsW(ctypes.Structure):
    """WAVEINCAPSW of winmm: the name of one capture endpoint (MME)."""

    _fields_ = [
        ("wMid", ctypes.c_ushort),
        ("wPid", ctypes.c_ushort),
        ("vDriverVersion", ctypes.c_uint),
        ("szPname", ctypes.c_wchar * 32),
        ("dwFormats", ctypes.c_uint),
        ("wChannels", ctypes.c_ushort),
        ("wReserved1", ctypes.c_ushort),
    ]


def input_devices():
    """Capture endpoint names from winmm - the list the system Python can read.

    The master opens before the product's .venv exists and sounddevice lives
    only there, so the list comes from winmm through ctypes (card-456). It
    returns the MME name, byte for byte the name sounddevice reports for the
    same endpoint, so ``config.find_input_device`` finds the stored value
    later. Off Windows or with no capture endpoint the list is empty and the
    wizard offers the system default alone. Tests substitute this function,
    never the hardware.
    """
    if sys.platform != "win32":
        return []
    try:
        winmm = ctypes.windll.winmm
        count = int(winmm.waveInGetNumDevs())
        caps_of = winmm.waveInGetDevCapsW
        # UINT_PTR, LPWAVEINCAPSW, UINT: the device id is a pointer-sized
        # argument on x64, so it may not ride the default C int
        caps_of.argtypes = [ctypes.c_size_t, ctypes.POINTER(WaveInCapsW),
                            ctypes.c_uint]
        caps_of.restype = ctypes.c_uint
    except (AttributeError, OSError, ValueError):
        return []
    names = []
    for index in range(count):
        caps = WaveInCapsW()
        opened = caps_of(index, ctypes.byref(caps), ctypes.sizeof(caps))
        if opened == 0 and caps.szPname:
            names.append(str(caps.szPname))
    return names


def _console_pick(engine, raw, ui, write):
    """One console answer as a catalog id of this engine.

    Empty keeps the engine's default, "0" is the "do not download" entry,
    a number is that engine's list position (numbering restarts per engine),
    an id is itself. An unknown answer is named and answers None: the caller
    asks again, so a typo never becomes a silent default.
    """
    raw = raw.strip()
    if not raw:
        return default_whisper() if engine == "whisper" else default_gigaam()
    entries = for_engine(engine)
    if raw == "0":
        return ""
    if raw.isdigit() and 1 <= int(raw) <= len(entries):
        return entries[int(raw) - 1].id
    entry = by_id(raw)
    if entry is not None and entry.engine == engine:
        return entry.id
    write("   [!] " + installer_text(ui, "unknown_model", model=raw,
                                     available=", ".join(e.id for e in entries)))
    return None


def _console_mic(raw, names, ui, write):
    """One console answer as the input_device value.

    None is "no microphone question answered" (Enter): an existing config
    keeps its stored value. "0" is the explicit system default, the empty
    value config.find_input_device reads; a number or a name is a device.
    """
    raw = raw.strip()
    if not raw:
        return None
    if raw == "0":
        return ""
    if raw.isdigit() and 1 <= int(raw) <= len(names):
        return names[int(raw) - 1]
    if raw in names:
        return raw
    write("   [!] " + installer_text(ui, "unknown_mic", device=raw))
    return ""


def _choose_dialog(tk, root, ui, device, language):
    """The wizard: one dropdown per engine, the microphone, the language.

    Each list holds the engine's models plus "do not download" (card-456):
    one value each, large-v3-turbo and v4_rnnt preselected, and a GigaAM-only
    or Whisper-only set stays reachable through the "do not download" entry.
    Both lists at "do not download" is not a choice: the window stays open
    with the reason (card-436). The microphone list is the winmm read and
    "System default" is the empty value config.find_input_device already
    understands; a microphone menu left untouched answers None, so an
    existing config keeps its stored device instead of being blanked.
    Returns the choice dict, or None when the window closed without Install.
    """
    root.title(installer_text(ui, "title"))
    root.configure(bg="#16181D")
    root.resizable(False, False)
    tk.Label(root, text=installer_text(ui, "models_heading"),
             font=("Segoe UI", 11, "bold"), fg="#8FB8E8",
             bg="#16181D").pack(fill="x", padx=16, pady=(12, 2))
    hint = installer_text(ui, "models_hint")
    if device == "cpu":
        hint += installer_text(ui, "cpu_hint")
    tk.Label(root, text=hint,
             font=("Segoe UI", 9), fg="#7A8290", bg="#16181D",
             wraplength=370, justify="left").pack(fill="x", padx=16)
    no_download = installer_text(ui, "no_download")
    picked = {}
    for engine, label_key, where in (
            ("whisper", "whisper_group", whisper_where(device, ui)),
            ("gigaam", "gigaam_group", gigaam_where(ui))):
        group = tk.Frame(root, bg="#16181D")
        group.pack(fill="x", padx=16, pady=(10, 0))
        tk.Label(group, text=installer_text(ui, label_key),
                 font=("Segoe UI", 10, "bold"), fg="#D5D9E0",
                 bg="#16181D").pack(anchor="w")
        tk.Label(group, text=where, font=("Segoe UI", 8), fg="#7A8290",
                 bg="#16181D", wraplength=370,
                 justify="left").pack(anchor="w", padx=(2, 0))
        row = tk.Frame(group, bg="#16181D")
        row.pack(fill="x", padx=(2, 0), pady=(4, 0))
        default = default_whisper() if engine == "whisper" else default_gigaam()
        var = tk.StringVar(value=default)
        picked[engine] = var
        menu = tk.OptionMenu(row, var,
                             *[e.id for e in for_engine(engine)], no_download)
        menu.configure(font=("Segoe UI", 10), bg="#22262E", fg="#D5D9E0",
                       activebackground="#2A2F38", highlightthickness=0)
        menu.pack(side="left")
    tk.Label(root, text=installer_text(ui, "gigaam_line"),
             font=("Segoe UI", 9), fg="#7A8290", bg="#16181D",
             wraplength=370, justify="left").pack(fill="x", padx=16,
                                                  pady=(8, 0))
    system_default = installer_text(ui, "mic_system_default")
    mic_var = tk.StringVar(value=system_default)
    mic_touched = {"value": False}
    mic_var.trace_add("write", lambda *_args: mic_touched.update(value=True))
    mic_row = tk.Frame(root, bg="#16181D")
    mic_row.pack(fill="x", padx=16, pady=(10, 0))
    tk.Label(mic_row, text=installer_text(ui, "mic_label"),
             font=("Segoe UI", 10), fg="#D5D9E0",
             bg="#16181D").pack(side="left")
    mic_menu = tk.OptionMenu(mic_row, mic_var, system_default, *input_devices())
    mic_menu.configure(font=("Segoe UI", 10), bg="#22262E", fg="#D5D9E0",
                       activebackground="#2A2F38", highlightthickness=0)
    mic_menu.pack(side="left")
    codes = supported_languages() or (language,)
    lang_var = tk.StringVar(value=language)
    lang_row = tk.Frame(root, bg="#16181D")
    lang_row.pack(fill="x", padx=16, pady=(10, 0))
    tk.Label(lang_row, text=installer_text(ui, "language_label"),
             font=("Segoe UI", 10), fg="#D5D9E0",
             bg="#16181D").pack(side="left")
    lang_menu = tk.OptionMenu(lang_row, lang_var, *codes)
    lang_menu.configure(font=("Segoe UI", 10), bg="#22262E", fg="#D5D9E0",
                        activebackground="#2A2F38", highlightthickness=0)
    lang_menu.pack(side="left")
    tk.Label(root, text=installer_text(ui, "language_hint"),
             font=("Segoe UI", 8), fg="#7A8290", bg="#16181D",
             wraplength=370, justify="left").pack(fill="x", padx=16)
    result = {}

    def _install():
        # one value per engine; both "do not download" is no choice (card-436)
        ids = []
        for var in picked.values():
            value = str(var.get())
            if value != no_download and by_id(value) is not None:
                ids.append(value)
        if not ids:
            warn.configure(text=installer_text(ui, "no_models_selected"))
            return
        # untouched: no microphone question was answered, an existing config
        # keeps its stored value (a fresh one gets "" anyway)
        mic_value = None
        if mic_touched["value"]:
            mic = str(mic_var.get())
            mic_value = "" if mic == system_default else mic
        result["choice"] = _choice(ids, lang_var.get(), mic_value)
        root.destroy()

    btns = tk.Frame(root, bg="#16181D")
    btns.pack(fill="x", pady=(10, 12))
    warn = tk.Label(btns, text="", font=("Segoe UI", 9),
                    fg="#E8A87A", bg="#16181D", wraplength=220,
                    justify="left")
    warn.pack(side="left", padx=(16, 0))
    tk.Button(btns, text=installer_text(ui, "install"), command=_install,
              width=10, bg="#2E86DE", fg="white", relief="flat",
              activebackground="#1B6EC2",
              activeforeground="white").pack(side="right", padx=(4, 16))
    tk.Button(btns, text=installer_text(ui, "cancel"), command=root.destroy,
              width=10, bg="#22262E", fg="#D5D9E0", relief="flat",
              activebackground="#2A2F38",
              activeforeground="#D5D9E0").pack(side="right")
    root.update_idletasks()
    sw_, sh_ = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"+{(sw_ - root.winfo_reqwidth()) // 2}+{max(60, (sh_ - root.winfo_reqheight()) // 3)}")
    root.mainloop()
    return result.get("choice")  # None when cancelled


def choose_setup(log=None, device="cuda", language="en"):
    """Interactive model, microphone and language pick without flags.

    A Tk dialog with one dropdown per engine (card-456): large-v3-turbo and
    v4_rnnt selected on any machine, CUDA or not, "do not download" leaving
    an engine out, and the placement lines beside the groups saying where
    recognition runs. The console fallback repeats the two numbered lists
    and the microphone; the defaults answer silently with no console (the
    updater's reinstall path). The dialog closes before anything downloads.
    """
    write = log.write if log is not None else say
    ui = installer_language()
    defaults = default_models()
    if not stdin_tty():
        write(installer_text(ui, "unattended", model=defaults[0],
                             language=language))
        return _choice(defaults, language)
    # crisp dialog at Windows scaling >100% (the app does the same in main.py)
    with contextlib.suppress(Exception):
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception:  # noqa: BLE001 - the probe falls back instead of failing the install
        root = None
    if root is not None:
        return _choose_dialog(tk, root, ui, device, language)
    # console fallback (tty, no Tk)
    names = input_devices()
    system_default = installer_text(ui, "mic_system_default")
    write("")
    write(installer_text(ui, "models_heading"))
    picks = []
    for engine, label_key, where in (
            ("whisper", "whisper_group", whisper_where(device, ui)),
            ("gigaam", "gigaam_group", gigaam_where(ui))):
        write(f"  {installer_text(ui, label_key)}: {where}")
        write(f"    0. {installer_text(ui, 'no_download')}")
        for i, entry in enumerate(for_engine(engine), 1):
            write(f"    {i}. {entry.id:<20} ~{entry.gb:.1f} GB   "
                  f"{model_description(entry.id, ui)}")
        default = (default_whisper() if engine == "whisper"
                   else default_gigaam())
        while True:
            raw = input(installer_text(ui, "console_" + engine,
                                       n=len(for_engine(engine)),
                                       default=default)).strip()
            pick = _console_pick(engine, raw, ui, write)
            if pick is not None:
                break
        if pick:
            picks.append(pick)
    write(installer_text(ui, "gigaam_line"))
    if not picks:
        # zero models across both engines is still not a choice (card-436)
        write("   [!] " + installer_text(ui, "no_models_selected"))
        picks = defaults
    raw = input(installer_text(ui, "console_mic", n=len(names),
                               default=system_default)).strip()
    mic = _console_mic(raw, names, ui, write)
    chosen = input(installer_text(ui, "console_language",
                                  language=language)).strip().lower()
    if chosen not in supported_languages():
        chosen = language
    return _choice(picks, chosen, mic)


def add_model_flags(parser):
    """The model-selection flags (--model help moved here, card-432)."""
    parser.add_argument("--model", default="",
                        help="the active Whisper model; one model, the "
                             "dialog never opens (default: ask - "
                             f"{DEFAULT_MODEL} and {default_gigaam()} "
                             "selected on any machine)")
    parser.add_argument("--models", default="",
                        help="language models to download, at most one id "
                             "per engine separated by commas "
                             f"({ALL_MODEL_IDS}); like --model, it closes "
                             "the dialog")
    parser.add_argument("--input-device", default=None,
                        help="default microphone: a device name or its "
                             "substring saved as input_device; an empty "
                             "value is the system default; like --model "
                             "and --models, it closes the dialog")


def _one_per_engine(ids):
    """Refuse a second model of one engine by name, before any write.

    card-456: one model per engine; --model and --models together obey the
    same rule, and the refusal names the engine and both ids.
    """
    for engine in ("whisper", "gigaam"):
        group = [one for one in ids
                 if (entry := by_id(one)) is not None
                 and entry.engine == engine]
        if len(group) > 1:
            raise InstallError(installer_text(
                installer_language(), "one_model_per_engine",
                engine=engine, first=group[0], second=group[1]))


def models_from_args(args):
    """The explicit flag selection in the dialog's shape.

    None when no flag is given (the caller decides between the dialog and
    the defaults). --model alone is card-430's contract: exactly one Whisper
    model, no window, no GigaAM weights. --models takes at most one model
    per engine (card-456): a second of one engine is refused by name before
    anything is written. --input-device alone closes the window on the
    default pair and carries the chosen microphone. An unknown id raises
    before anything is written.
    """
    ids = []
    for part in str(getattr(args, "models", "") or "").split(","):
        part = part.strip()
        if part and part not in ids:
            ids.append(part)
    single = str(getattr(args, "model", "") or "").strip()
    if single and single not in ids:
        ids.append(single)
    input_device = getattr(args, "input_device", None)
    if not ids and input_device is None:
        return None
    for one in ids:
        if by_id(one) is None:
            raise InstallError(
                f"Unknown model {one} - available: {ALL_MODEL_IDS}")
    _one_per_engine(ids)
    picked = [e.id for e in LANGUAGE_MODELS if e.id in ids] or default_models()
    return _choice(picked, "", input_device)


def default_choice():
    """The wizard defaults without a dialog: dry-run plans and probes."""
    return _choice(default_models(), "")


def log_model_plan(log, choice, device, compute, local_model=False):
    """The one honest plan line: what downloads, how much, where it runs."""
    language = choice.get("language") or ""
    if local_model:
        log.write(f"Model: {choice.get('model') or ''} (already on disk, "
                  f"nothing to download)   Device: {device} ({compute})   "
                  f"Language: {language}")
        return
    picked = [e for e in LANGUAGE_MODELS if e.id in (choice.get("models") or [])]
    parts = ", ".join(f"{e.id} (~{e.gb:.1f} GB)" for e in picked) or "none"
    total = sum(e.gb for e in picked)
    log.write(f"Models: {parts}   total ~{total:.1f} GB   "
              f"Device: {device} ({compute})   Language: {language}")


class ProgressWindow:
    """One download window with the size, the percent and a cancel button.

    The setup dialog's root is destroyed before any download, so this
    window builds its own; without Tk or without a display it degrades to
    progress lines in the install log, never a crash. The worker thread
    fills the store-shaped progress dict, the window polls it on ``after``
    ticks, and Cancel arms the current download's event only - one object
    per download, two roots never open together (card-432).
    """

    def __init__(self, log=None, poll_ms=120):
        self.log = log
        self.progress = {}
        self.poll_ms = max(20, int(poll_ms))
        self.ui = installer_language()
        self._cancel = None
        self._label = None

    def arm(self, cancel):
        """The event the Cancel button arms for the download in flight."""
        self._cancel = cancel

    def request_cancel(self):
        if self._cancel is not None:
            self._cancel.set()

    def line(self):
        """The progress as one localized text; empty until bytes are known."""
        data = self.progress
        name = str(data.get("name") or "")
        done = int(data.get("done") or 0)
        total = int(data.get("total") or 0)
        if not name or total <= 0:
            return ""
        return installer_text(self.ui, "progress_line", name=name,
                              done=done // 1048576, total=total // 1048576,
                              percent=min(100, done * 100 // total))

    def refresh(self):
        """Push the progress line into the label; return the text."""
        text = self.line()
        if text and self._label is not None:
            with contextlib.suppress(Exception):
                self._label.configure(text=text)
        return text

    def wait(self, worker):
        """Run ``worker`` in a thread, show its progress, return its value.

        A worker failure surfaces here (the caller's thread), not in the
        window; the download set is the worker's business.
        """
        result = {}
        thread = threading.Thread(target=self._drive, args=(worker, result),
                                  daemon=True)
        thread.start()
        if not self._window(thread):
            self._poll_log(thread)
        thread.join()
        if "error" in result:
            raise result["error"]
        return result.get("value")

    @staticmethod
    def _drive(worker, result):
        try:
            result["value"] = worker()
        except BaseException as error:  # noqa: BLE001 - re-raised in the caller's thread
            result["error"] = error

    def _window(self, thread):
        """The Tk path; False when no console is attached, no Tk, no display."""
        if not stdin_tty():
            # an unattended run (and every test) gets log lines, never a window
            return False
        try:
            import tkinter as tk
            root = tk.Tk()
        except Exception:  # noqa: BLE001 - the log fallback is the honest degradation
            return False
        shown = False
        try:
            root.title(installer_text(self.ui, "title"))
            root.configure(bg="#16181D")
            root.resizable(False, False)
            self._label = tk.Label(root, text="", font=("Segoe UI", 10),
                                   fg="#D5D9E0", bg="#16181D",
                                   wraplength=370, justify="left")
            self._label.pack(fill="x", padx=16, pady=(14, 4))
            tk.Button(root, text=installer_text(self.ui, "cancel_download"),
                      command=self.request_cancel, width=10, bg="#22262E",
                      fg="#D5D9E0", relief="flat",
                      activebackground="#2A2F38",
                      activeforeground="#D5D9E0").pack(pady=(4, 14))
            shown = True

            def _tick():
                self.refresh()
                if not thread.is_alive():
                    # the last line lands on screen and stays for one poll
                    # before the window goes: a destroy in the same pass
                    # closes over the final text, unread
                    root.after(self.poll_ms, root.destroy)
                    return
                root.after(self.poll_ms, _tick)

            root.after(self.poll_ms, _tick)
            root.mainloop()
        except tk.TclError:
            # no usable display, or the app died with an event still in
            # flight: a window that was shown owes no log lines
            return shown
        finally:
            self._label = None
            with contextlib.suppress(Exception):
                root.destroy()
        return True

    def _poll_log(self, thread):
        last = None
        while thread.is_alive():
            text = self.line()
            if text and text != last:
                self._note(text)
                last = text
            time.sleep(self.poll_ms / 1000.0)
        text = self.line()
        if text and text != last:
            self._note(text)

    def _note(self, text):
        (self.log.write if self.log is not None else say)(text)


def ask_console(question):
    """Yes/no on a console; a closed console means 'yes' (unattended)."""
    if not stdin_tty():
        return True
    try:
        return input(f"   {question} [Y/n]: ").strip().lower() not in ("n", "no")
    except EOFError:
        return True


def detect_compute(force_cpu):
    """CUDA if nvidia-smi is present, otherwise CPU (int8)."""
    if force_cpu or shutil.which("nvidia-smi") is None:
        return "cpu", "int8"
    return "cuda", "float16"


def check_windows(build=None):
    if sys.platform != "win32":
        raise InstallError("this installer targets Windows 10/11")
    if build is None:
        build = sys.getwindowsversion().build
    if build < WINDOWS_MIN_BUILD:
        raise InstallError(
            f"Windows 10 build {WINDOWS_MIN_BUILD} or newer is required "
            f"(found build {build})")
    return build


def check_arch(machine=None):
    name = (machine or platform.machine()).lower()
    if name not in SUPPORTED_ARCH:
        raise InstallError(
            f"unsupported architecture {name} (x64 or ARM64 is required)")
    return name


def check_python_version(info=None):
    version = tuple((info or sys.version_info)[:2])
    if version < PYTHON_MIN or version >= PYTHON_MAX_EXCLUSIVE:
        wanted = (
            f"{PYTHON_MIN[0]}.{PYTHON_MIN[1]}-"
            f"{PYTHON_MAX_EXCLUSIVE[0]}.{PYTHON_MAX_EXCLUSIVE[1] - 1}")
        raise InstallError(
            f"Python {wanted} is required (found {version[0]}.{version[1]})")
    return version


def _canon(path):
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def protected_reason(target):
    """A human-readable reason when the target is a system or profile folder."""
    path = _canon(target)
    drive, _rest = os.path.splitdrive(path)
    if drive and path == _canon(drive + os.sep):
        return "a drive root"
    folders = (
        ("SystemRoot", "the Windows system folder"),
        ("windir", "the Windows system folder"),
        ("ProgramFiles", "Program Files"),
        ("ProgramFiles(x86)", "Program Files (x86)"),
        ("ProgramData", "ProgramData"),
    )
    for variable, label in folders:
        value = os.environ.get(variable)
        if not value:
            continue
        base = _canon(value)
        if path == base or path.startswith(base + os.sep):
            return label
    profile = os.environ.get("USERPROFILE") or os.path.expanduser("~")
    if path == _canon(profile):
        return "your user profile folder"
    return None


def looks_like_install(target):
    """Old installs are flat (main.py); a release copy may keep app/main.py."""
    for main in ("main.py", os.path.join("app", "main.py")):
        if (os.path.isfile(os.path.join(target, main))
                and os.path.isfile(os.path.join(target, "run.cmd"))):
            return True
    return False


# What ``app/uninstall.py --keep-data`` leaves in the folder: the user's data
# (uninstall.py DATA_FILES/DATA_DIRS, each written atomically so its .tmp
# companion can stay) plus the uninstaller's own two files while the batch's
# detached cleanup is still pending. Tests assert this set against
# uninstall.py so the promise and the installer cannot drift apart (F76).
KEEP_DATA_FILES = ("config.json", "history.jsonl", "stats.json",
                   "corrections.json")
KEEP_DATA_DIRS = ("models", "logs", "history_audio")
KEEP_DATA_LEFTOVERS = ("uninstall.cmd", "uninstall.py")


def _is_keep_data_residue(target, entries):
    """True when only keep-data residue stands in the folder.

    A keep-data uninstall removes the marker, run.cmd and every .py, so the
    folder no longer looks like an install; it is not foreign either, and
    reinstalling into it reuses the data (the uninstaller's promise). A name
    that the product keeps as a folder must be a folder.
    """
    allowed = set(KEEP_DATA_FILES) | set(KEEP_DATA_DIRS) | set(KEEP_DATA_LEFTOVERS)
    allowed |= {name + ".tmp" for name in KEEP_DATA_FILES}
    if not entries or not set(entries) <= allowed:
        return False
    for name in entries:
        if name in KEEP_DATA_DIRS and not os.path.isdir(os.path.join(target, name)):
            return False
    return True


def target_state(target):
    """'fresh' for a missing or empty folder, 'existing' for our install."""
    if not os.path.exists(target):
        return "fresh"
    if not os.path.isdir(target):
        raise InstallError("the target exists and is not a folder")
    try:
        entries = os.listdir(target)
    except OSError as error:
        raise InstallError(f"the target folder cannot be read: {error}") from None
    if not entries:
        return "fresh"
    # a failed run leaves only its log folder behind; the install itself was
    # cleaned up, so the target is reusable and must not block a rerun
    if (len(entries) == 1 and entries[0] == "logs"
            and os.path.isdir(os.path.join(target, "logs"))):
        return "fresh"
    if os.path.isfile(os.path.join(target, INSTALL_MARKER)):
        return "existing"
    if looks_like_install(target):
        return "existing"
    if _is_keep_data_residue(target, entries):
        return "fresh"
    raise InstallError(
        "the target folder is not empty and does not look like a VibeForma "
        "install; choose an empty folder or the existing install folder")


def _existing_ancestor(path):
    probe = os.path.abspath(path)
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return probe


def free_bytes(path):
    return shutil.disk_usage(_existing_ancestor(path)).free


def check_disk(target, models, available=None):
    """Space for the whole selected set plus headroom, before the first write.

    ``models`` is the id set of both engines (a single id still passes); the
    sum is checked once here, not per download: by the time the store runs,
    the app, the venv and pip have already been written (card-432).

    The store's slots are read here too (card-456): a model that would be a
    second one on its engine, or a third on disk, is refused by name before
    the first write instead of surfacing as a download-time refusal. An
    entry already on disk (or shared in the Hugging Face cache) takes none,
    exactly as ``model_store.download`` answers it.
    """
    ids = (models,) if isinstance(models, str) else tuple(models)
    root = os.path.join(target, "models")
    total = 0.0
    for one in ids:
        entry = by_id(one)
        if entry is not None:
            total += entry.gb
            try:
                if model_store.state(entry, root) not in ("on_disk", "shared"):
                    model_store.check_slot(entry, root)
            except model_store.SlotTaken as error:
                raise InstallError(str(error)) from None
    need = int((total + FREE_SPACE_HEADROOM_GB) * 1024 ** 3)
    if available is None:
        try:
            available = free_bytes(target)
        except OSError as error:
            raise InstallError(
                f"cannot read free space for {target}: {error}") from None
    if available < need:
        raise InstallError(
            f"not enough free space: {need / 1024 ** 3:.1f} GB needed, {available / 1024 ** 3:.1f} GB available")
    return available


def check_writable(target):
    probe = os.path.join(target, ".vibeforma-write-test")
    try:
        os.makedirs(target, exist_ok=True)
        with open(probe, "w", encoding="ascii") as handle:
            handle.write("ok")
        os.remove(probe)
    except OSError as error:
        with contextlib.suppress(OSError):
            os.remove(probe)
        raise InstallError(f"the target folder is not writable: {error}") from None
