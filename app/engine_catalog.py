"""Dictation engine registry: what exists here and why a choice fell back.

Whisper ships with the product and stays the fallback for every path that
did not ask for another engine. GigaAM is optional: its package is not a
dependency of this venv (it pins wheels that have no Python 3.14 build), so
presence is decided at read time by ``importlib.util.find_spec``, never by a
guess, and every refusal carries its reason key for the UI to localize.

Only dictation reads this registry: files, the HTTP API, the history retry
and the model manager stay on Whisper (card-385).
"""
from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

WHISPER = "whisper"
GIGAAM = "gigaam"
DEFAULT_ENGINE = WHISPER
# GigaAM v4 is trained for these two; a pinned other language never reaches it.
GIGAAM_LANGUAGES = ("ru", "en")


@dataclass(frozen=True)
class Engine:
    id: str
    label_key: str
    languages: tuple[str, ...]   # empty = every language of config.LANGS
    requires: tuple[str, ...]    # importlib.util.find_spec checks each


ENGINES = (
    Engine(WHISPER, "engine.whisper", (), ()),
    Engine(GIGAAM, "engine.gigaam", GIGAAM_LANGUAGES, ("gigaam", "torch")),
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


def supports_language(engine_id: str, language: object) -> bool:
    """Whether this engine recognizes the pinned language.

    An empty ``languages`` covers every entry of ``config.LANGS``. An
    unknown engine supports nothing: its id already fell back to Whisper.
    """
    engine = get(engine_id)
    if engine is None:
        return False
    if not engine.languages:
        return True
    return str(language or "").strip().lower() in engine.languages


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
    if not supports_language(wanted, (cfg or {}).get("language")):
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
