"""One reference for the shipped models: names, sizes and wording.

Both the service (config, settings) and the installer read this file, so a
model is added or renamed in exactly one place. The wording lives in the
locale JSON files (``models.desc.<name>``).

``LANGUAGE_MODELS`` is the one list of every language model both engines
offer (card-432): the installer builds its checkbox groups from it, the
settings surface reads the same sizes. The GigaAM file rules (URLs, hashes)
live in ``model_files``, not here: reading this catalog never pulls a package
that needs torch, and ``config`` imports this module.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import engine_catalog

MODELS = ("large-v3", "large-v3-turbo", "medium", "small")
MODEL_GB = {"large-v3": 3.1, "large-v3-turbo": 1.6, "medium": 1.5, "small": 0.5}
DEFAULT_MODEL = "large-v3-turbo"
DEFAULT_MODEL_CPU = "small"

# Canonical CT2 conversions that live outside Systran (Systran has no turbo
# repo; mobiuslabsgmbh/faster-whisper-large-v3-turbo redirects to dropbox-dash).
REPO_OVERRIDES = {
    "large-v3-turbo": "dropbox-dash/faster-whisper-large-v3-turbo",
}


def repo_id(name: str) -> str:
    """Hugging Face repo id for a short model name."""
    if "/" in name:
        return name
    return REPO_OVERRIDES.get(name, f"Systran/faster-whisper-{name}")

LOCALES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locales")


def description(name: str, lang: str = "en") -> str:
    """Model blurb from the shipped locale; English is the fallback."""

    def blurb(code: str) -> str:
        path = os.path.join(LOCALES_DIR, code + ".json")
        try:
            with open(path, encoding="utf-8") as f:
                return str(json.load(f).get(f"models.desc.{name}") or "")
        except (OSError, ValueError):
            return ""

    return blurb(lang) or blurb("en") or ""


@dataclass(frozen=True)
class LanguageModel:
    """One language model the installer or the settings can fetch."""

    engine: str            # "whisper" | "gigaam"
    id: str                # the catalog id (a Whisper name, a GigaAM checkpoint)
    gb: float              # approximate size, shown to the person
    languages: tuple[str, ...] | None  # None = every code of config.LANGS
    source: str            # HF repo id (Whisper) or checkpoint id (GigaAM)
    bytes: int | None = None  # exact size when the download knows it


# The seven language models of both engines (card-432). Whisper sizes are the
# MODEL_GB table; GigaAM v4 checkpoints are ~464 MB per the upstream README
# and Multilingual-v2 is 1.57 GB with the exact .ckpt byte count on record.
LANGUAGE_MODELS: tuple[LanguageModel, ...] = tuple(
    LanguageModel("whisper", name, MODEL_GB[name], None, repo_id(name))
    for name in MODELS
) + (
    LanguageModel("gigaam", "v4_rnnt", 0.46,
                  engine_catalog.gigaam_languages("v4_rnnt"), "v4_rnnt"),
    LanguageModel("gigaam", "v4_ctc", 0.46,
                  engine_catalog.gigaam_languages("v4_ctc"), "v4_ctc"),
    LanguageModel("gigaam", "multilingual_v2_rnnt", 1.57,
                  engine_catalog.gigaam_languages("multilingual_v2_rnnt"),
                  "multilingual_v2_rnnt", bytes=1574887968),
)


def by_id(model_id: str) -> LanguageModel | None:
    """The catalog entry for an id; None when no such model ships."""
    for entry in LANGUAGE_MODELS:
        if entry.id == str(model_id or "").strip():
            return entry
    return None


def for_engine(engine: str) -> tuple[LanguageModel, ...]:
    """The entries of one engine, in catalog order."""
    return tuple(e for e in LANGUAGE_MODELS if e.engine == engine)


def default_whisper() -> str:
    """The pre-ticked Whisper model: the product default on any machine.

    ``DEFAULT_MODEL_CPU`` stays the lighter recommendation in a CPU hint,
    but the wizard never preselects it (card-432): large-v3-turbo runs on
    CPU int8 too, and the person unticks it, not the installer swapping it.
    """
    return DEFAULT_MODEL


def default_gigaam() -> str:
    """The pre-ticked GigaAM checkpoint on any machine."""
    return engine_catalog.DEFAULT_GIGAAM_MODEL


def active_whisper(ids: list[str] | tuple[str, ...]) -> str:
    """The active Whisper model of a set: the default when present, else
    the first present, else "" (a GigaAM-only install)."""
    known = [i for i in ids if (e := by_id(i)) is not None and e.engine == "whisper"]
    if DEFAULT_MODEL in known:
        return DEFAULT_MODEL
    return known[0] if known else ""


def active_gigaam(ids: list[str] | tuple[str, ...]) -> str:
    """The active GigaAM checkpoint of a set: v4_rnnt when present, else the
    first present, else the default (its weights then come on first enable)."""
    known = [i for i in ids if (e := by_id(i)) is not None and e.engine == "gigaam"]
    if default_gigaam() in known:
        return default_gigaam()
    return known[0] if known else default_gigaam()


