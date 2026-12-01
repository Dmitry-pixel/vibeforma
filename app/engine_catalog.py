"""Dictation engine registry: what exists here and why a choice fell back.

Whisper ships with the product and stays the fallback for every path that
did not ask for another engine. GigaAM is optional: its package is not a
dependency of this venv (it pins wheels that have no Python 3.14 build), so
presence is decided at read time by ``importlib.util.find_spec``, never by a
guess, and every refusal carries its reason key for the UI to localize.

Dictation and the HTTP API read this registry: the API's active engine uses
the same package probe for availability, while files, history retry and the
model manager stay on Whisper (card-385, card-428, card-458).
"""
from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

WHISPER = "whisper"
GIGAAM = "gigaam"
DEFAULT_ENGINE = WHISPER
# The checkpoints the package ships, and the languages each was trained for.
# The set belongs to the checkpoint: v4 understands Russian and English, and
# Multilingual-v2 understands twenty-one languages. A pinned language outside
# the loaded checkpoint's set never reaches it (card-431).
GIGAAM_MODELS = ("v4_rnnt", "v4_ctc", "multilingual_v2_rnnt")
DEFAULT_GIGAAM_MODEL = "v4_rnnt"
GIGAAM_MODEL_LANGUAGES: dict[str, tuple[str, ...]] = {
    "v4_rnnt": ("ru", "en"),
    "v4_ctc": ("ru", "en"),
    "multilingual_v2_rnnt": (
        "ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka", "hy",
        "ro", "tk", "az", "tg", "de", "it", "nl", "pl", "pt", "tt",
    ),
}


def gigaam_languages(model_id: object = None) -> tuple[str, ...]:
    """The languages one checkpoint takes; ``None`` means the default one.

    An unknown id answers an empty tuple: the code knows no such checkpoint,
    so it never guesses a wider set for it.
    """
    if model_id is None:
        model_id = DEFAULT_GIGAAM_MODEL
    return GIGAAM_MODEL_LANGUAGES.get(str(model_id), ())


@dataclass(frozen=True)
class Engine:
    id: str
    label_key: str
    languages: tuple[str, ...]   # empty = every language of config.LANGS
    requires: tuple[str, ...]    # importlib.util.find_spec checks each


ENGINES = (
    Engine(WHISPER, "engine.whisper", (), ()),
    # The default checkpoint's set; the loaded one decides at read time.
    Engine(GIGAAM, "engine.gigaam", gigaam_languages(),
           ("gigaam", "torch")),
)


def get(engine_id: str) -> Engine | None:
    """The registry entry for an id; None when the id is not known."""
    for item in ENGINES:
        if item.id == str(engine_id or "").strip().lower():
            return item
    return None


def probe(engine_id: str,
          find: Callable[[str], object] | None = None) -> tuple[bool, str]:
    """Whether this engine's packages are importable here; if not, which is.

    ``find`` is injectable for the tests; it defaults to
    ``importlib.util.find_spec``, which reports None for an absent package
    and can raise ImportError/ValueError on a broken one. Either answer
    names the missing requirement, never the traceback.
    """
    engine = get(engine_id)
    if engine is None:
        return False, "engine.reason.unknown"
    finder = find if find is not None else importlib.util.find_spec
    for name in engine.requires:
        try:
            found = finder(name)
        except (ImportError, ValueError):
            found = None
        if found is None:
            return False, f"engine.reason.{name}_missing"
    return True, ""


def supports_language(engine_id: str, language: object,
                      model: object = None) -> bool:
    """Whether this engine recognizes the pinned language.

    GigaAM's set comes from the checkpoint named by ``model`` (``None`` is
    the default checkpoint), so the same engine takes two languages on v4
    and twenty-one on Multilingual-v2. An empty ``languages`` covers every
    entry of ``config.LANGS``. An unknown engine supports nothing: its id
    already fell back to Whisper.
    """
    engine = get(engine_id)
    if engine is None:
        return False
    code = str(language or "").strip().lower()
    if engine.id == GIGAAM:
        return code in gigaam_languages(model)
    if not engine.languages:
        return True
    return code in engine.languages


def choose(cfg: dict[str, Any],
           probe: Callable[[str], tuple[bool, str]] = probe) -> tuple[str, str]:
    """The engine id this config gets, plus the fallback reason (or empty).

    A missing or empty value, an unknown id, an absent package and an
    unsupported language all return ``whisper`` with the key naming why, so
    the UI and the log state the same reason the choice was made on.
    """
    wanted = str((cfg or {}).get("engine") or "").strip().lower()
    if not wanted:
        wanted = DEFAULT_ENGINE
    engine = get(wanted)
    if engine is None:
        return WHISPER, "engine.reason.unknown"
    ok, reason = probe(wanted)
    if not ok:
        return WHISPER, reason
    if not supports_language(wanted, (cfg or {}).get("language"),
                             (cfg or {}).get("gigaam_model")):
        return WHISPER, "engine.reason.language"
    return wanted, ""


def create(cfg: dict[str, Any], log: Any,
           probe: Callable[[str], tuple[bool, str]] = probe) -> tuple[Any, str]:
    """Build the dictation engine this config chose; never an empty hand.

    Returns (engine, reason): reason is the fallback reason when one applied
    and the returned engine is then Whisper. The engine object is created
    unloaded; the caller loads it in its own thread.
    """
    wanted, reason = choose(cfg, probe=probe)
    if reason:
        log.warning("Engine %s unavailable (%s); dictation uses %s",
                    str((cfg or {}).get("engine") or DEFAULT_ENGINE),
                    reason, wanted)
    if wanted == GIGAAM:
        import asr_gigaam
        return asr_gigaam.GigaAMEngine(cfg, log), reason
    import asr
    return asr.ASR(cfg, log), reason
