"""The active dictation engine and model the local HTTP API serves.

One listener answers one set of addresses; a request never selects an engine
or a model (card-458). The engine is the config's own ``engine`` (empty means
Whisper) and the model is that engine's configured checkpoint: ``model`` for
Whisper, ``gigaam_model`` for GigaAM. The API never downloads weights, because
a request must not turn into a 464 MB transfer.

Whisper is offered only on an install that has one (its active model is set in
the config); GigaAM is offered when its package, torch and the configured
checkpoint are all on disk. Either way ``engines[]`` in ``/capabilities`` and
location.json is a reference of what can answer now, never a choice: a request
that names a model or an engine gets a named refusal.
Engines live in the service's slots (``Service.acquire``): one model per
engine in memory, shared with dictation and settings, so a later switch
reuses the same weights instead of loading a second copy.
"""
from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Callable
from typing import Any

import asr_gigaam
import config
import engine_catalog
import model_catalog
import model_files
import model_store
from config import LANGS

WHISPER = engine_catalog.WHISPER
GIGAAM = engine_catalog.GIGAAM
WHISPER_FORMATS = ("json", "text", "srt", "vtt", "verbose_json")
GIGAAM_FORMATS = ("json", "text")

# Module-level seams: the tests replace these without importing torch or the
# GigaAM package itself, and without touching a real models folder.
probe = engine_catalog.probe
weights_ready = asr_gigaam.weights_ready
whisper_folder_ready = model_store.whisper_folder_ready


def models_root() -> str:
    """The product's models folder, read at call time so tests can move it."""
    return str(config.MODELS_DIR)


def gigaam_model(cfg: dict[str, Any]) -> str:
    """The GigaAM checkpoint the config keeps active; "" when none is chosen.

    An empty value is an engine that cannot answer (card-457): the API never
    substitutes the package's own default checkpoint for the person's choice.
    """
    return str(cfg.get("gigaam_model") or "").strip()


def gigaam_languages(cfg: dict[str, Any]) -> tuple[str, ...]:
    """The languages the configured checkpoint takes."""
    return engine_catalog.gigaam_languages(gigaam_model(cfg))


def gigaam_supports(cfg: dict[str, Any], language: object) -> bool:
    """Whether the configured checkpoint takes this language."""
    return engine_catalog.supports_language(GIGAAM, language,
                                            gigaam_model(cfg))


def active_engine(cfg: dict[str, Any]) -> str:
    """The dictation engine a request runs on: ``cfg.engine``, empty is Whisper.

    The active value is the config's own choice, never the registry's language
    fallback and never the request's (card-458).
    """
    return str(cfg.get("engine") or WHISPER).strip().lower()


def active_model(engine_id: str, cfg: dict[str, Any]) -> str:
    """The model the config keeps active for one engine; "" when none."""
    if str(engine_id or "").strip().lower() == GIGAAM:
        return gigaam_model(cfg)
    return str(cfg.get("model") or "").strip()


def active_pair(cfg: dict[str, Any]) -> tuple[str, str]:
    """The engine and model every request works with (card-458)."""
    engine = active_engine(cfg)
    return engine, active_model(engine, cfg)


def _weights_on_disk(model: str) -> bool:
    """Whether this checkpoint is already on disk.

    A broken or unreadable folder is a missing checkpoint here, not a 500:
    the API answers a named refusal instead.
    """
    try:
        return bool(weights_ready(model))
    except Exception:  # noqa: BLE001 - an unreadable folder is unavailable
        return False


def build_gigaam(cfg: dict[str, Any], log: Any) -> Any:
    """Build the GigaAM engine; a seam for the tests, one call per load."""
    return asr_gigaam.GigaAMEngine(cfg, log)


def gigaam_available(cfg: dict[str, Any]) -> bool:
    """Whether the optional engine can answer now without a download."""
    ok, _reason = probe(GIGAAM)
    if not ok:
        return False
    model = gigaam_model(cfg)
    return bool(model) and _weights_on_disk(model)


def whisper_installed(cfg: dict[str, Any]) -> bool:
    """Whether this install has a Whisper engine at all (card-450).

    The config's active model is the single source of truth: an empty value
    is a GigaAM-only install, not a Whisper whose weights merely went
    missing. ``engine_entry`` for Whisper must never be reached when this is
    false, so the API never promises a channel that cannot load.
    """
    return bool(str(cfg.get("model") or "").strip())


def available(cfg: dict[str, Any]) -> list[str]:
    """The engines that can answer now, as a reference, never a choice.

    Whisper appears only on an install that has one; a GigaAM-only config
    lists GigaAM alone (card-450). The order is the registry's own, and the
    request's language has no say: the active engine is ``cfg.engine``
    (card-458).
    """
    out: list[str] = []
    if whisper_installed(cfg):
        out.append(WHISPER)
    if gigaam_available(cfg):
        out.append(GIGAAM)
    return out


def _model_installed(engine_id: str, model_id: str) -> bool:
    """Whether the product's own folder holds this model's weights.

    The shared HF cache is not the product's copy (Spec's call in card-435):
    only ``on_disk`` answers yes. Nothing here downloads.
    """
    if engine_id == GIGAAM:
        return _weights_on_disk(model_id)
    try:
        return bool(whisper_folder_ready(models_root(), model_id))
    except Exception:  # noqa: BLE001 - an unreadable folder is not installed
        return False


def _disk_size(engine_id: str, model_id: str) -> int | None:
    """Bytes the product's folder really holds for this model, None if no."""
    root = models_root()
    total = 0
    if engine_id == GIGAAM:
        folder = model_files.gigaam_root(root)
        try:
            for name in model_files.weight_files(model_id):
                total += os.path.getsize(os.path.join(folder, name))
        except OSError:
            return None
    else:
        folder = model_files.whisper_dir(root, model_id)
        if not os.path.isdir(folder):
            return None
        for dirpath, _names, filenames in os.walk(folder):
            for name in filenames:
                with contextlib.suppress(OSError):
                    total += os.path.getsize(os.path.join(dirpath, name))
    return total or None


def _folder_bytes(value: str) -> int | None:
    """Bytes under a configured model folder, when the path names one."""
    folder = os.path.expandvars(os.path.expanduser(str(value or "").strip()))
    if not folder or not os.path.isdir(folder):
        return None
    total = 0
    for dirpath, _names, filenames in os.walk(folder):
        for name in filenames:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(dirpath, name))
    return total or None


def _model_formats(engine_id: str) -> list[str]:
    return list(GIGAAM_FORMATS if engine_id == GIGAAM else WHISPER_FORMATS)


def _active_entry(engine_id: str, model_id: str) -> dict[str, Any]:
    """The record of an active model the catalog does not list (card-435).

    A hand-configured folder, repo id or ``whisper-1`` is installed by the
    service's own use of it; without a record it would fall out of its
    engine's own ``default_model`` list.
    """
    if engine_id == GIGAAM:
        installed = _weights_on_disk(model_files.canonical(model_id))
        size_bytes = _disk_size(engine_id, model_id) if installed else None
        languages = list(engine_catalog.gigaam_languages(
            model_files.canonical(model_id)))
    else:
        installed = True
        size_bytes = _folder_bytes(model_id)
        languages = list(LANGS)
    return {
        "id": model_id,
        "label": os.path.basename(os.path.normpath(model_id)) or model_id,
        "state": "installed" if installed else "absent",
        "size_bytes": size_bytes,
        "size_gb": round(size_bytes / 1e9, 2) if size_bytes else 0.0,
        "languages": languages,
        "formats": _model_formats(engine_id),
    }


def model_entries(cfg: dict[str, Any], engine_id: str) -> list[dict[str, Any]]:
    """Per-model facts for one engine, in catalog order.

    ``/capabilities`` and location.json publish these (card-435): every
    model of the engine with its id, label, on-disk state, size, languages
    and formats. An active model outside the catalog joins the list last so
    ``default_model`` is always one of them.
    """
    entries: list[dict[str, Any]] = []
    for entry in model_catalog.for_engine(engine_id):
        installed = _model_installed(engine_id, entry.id)
        size_bytes = _disk_size(engine_id, entry.id) if installed \
            else entry.bytes
        entries.append({
            "id": entry.id,
            "label": model_catalog.description(entry.id) or entry.id,
            "state": "installed" if installed else "absent",
            "size_bytes": size_bytes,
            "size_gb": entry.gb,
            "languages": list(entry.languages or LANGS),
            "formats": _model_formats(engine_id),
        })
    active = active_model(engine_id, cfg)
    if active:
        known = model_files.canonical(active) if engine_id == GIGAAM else active
        if known not in [str(item["id"]) for item in entries]:
            entries.append(_active_entry(engine_id, active))
    return entries


def engine_entry(cfg: dict[str, Any], engine_id: str) -> dict[str, Any]:
    """The facts a harness reads about one engine, a reference not a choice.

    ``models`` lists every model of the engine as a state (card-435);
    ``default_model`` names the active one. There is no per-engine entry
    point (card-458): ``base_url`` lives once at the top of ``/capabilities``
    and location.json. The top-level ``model`` and ``languages`` describe the
    engine's active model.
    """
    wanted = str(engine_id or "").strip().lower()
    if wanted == GIGAAM:
        active = gigaam_model(cfg)
        model = f"gigaam/{active}" if active else "gigaam"
        languages = list(gigaam_languages(cfg))
        if len(languages) == 2:
            label = "GigaAM (RU/EN)"
        elif languages:
            label = f"GigaAM ({len(languages)} languages)"
        else:
            label = "GigaAM"
        gigaam = True
    elif wanted == WHISPER:
        active = str(cfg.get("model") or "")
        model = active
        languages = list(LANGS)
        label = "Whisper"
        gigaam = False
    else:
        raise EngineRefusal(400, "engine_unknown", wanted, "unknown",
                            "engine must be whisper or gigaam")
    return {
        "id": wanted,
        "label": label,
        "model": model,
        "models": model_entries(cfg, wanted),
        "default_model": active,
        "languages": languages,
        "formats": _model_formats(wanted),
        "word_timestamps": not gigaam,
        "prompt": not gigaam,
        "temperature": not gigaam,
        "clip_timestamps": not gigaam,
        # Both engines take /jobs now (card-437): the queue names the engine
        # per job; the channel options above stay Whisper's own.
        "jobs": True,
    }


def api_base_url(port: int) -> str:
    """The one loopback entry point every client calls (card-458)."""
    return f"http://127.0.0.1:{int(port)}/v1"


def model_not_selectable(cfg: dict[str, Any]) -> EngineRefusal:
    """A request tried to choose a model: the choice lives in Settings."""
    engine, model = active_pair(cfg)
    return EngineRefusal(
        400, "model_not_selectable",
        message=("the model is a setting, not a request field: the active "
                 f"engine is {engine} and the active model is "
                 f"{model or 'none'}"),
        active_engine=engine, active_model=model)


def engine_not_selectable(cfg: dict[str, Any]) -> EngineRefusal:
    """A request tried to choose an engine: the choice lives in Settings."""
    engine, model = active_pair(cfg)
    return EngineRefusal(
        400, "engine_not_selectable",
        message=("the engine is a setting, not a request field: the active "
                 f"engine is {engine} and the active model is "
                 f"{model or 'none'}"),
        active_engine=engine, active_model=model)


def api_retired(cfg: dict[str, Any]) -> EngineRefusal:
    """An old per-engine channel: the one address is ``/v1`` (card-458)."""
    engine, model = active_pair(cfg)
    return EngineRefusal(
        410, "api_retired",
        message="the per-engine channels are retired: call /v1",
        active_engine=engine, active_model=model, address="/v1")


class EngineRefusal(Exception):
    """A named refusal: the caller gets a status, a code and a reason."""

    def __init__(self, status: int, code: str, engine: str = "",
                 reason: str = "", message: str = "",
                 model: str = "", active_engine: str | None = None,
                 active_model: str | None = None,
                 address: str | None = None) -> None:
        self.status = int(status)
        self.code = str(code)
        self.engine = str(engine)
        self.reason = str(reason)
        self.model = str(model)
        self.active_engine = active_engine
        self.active_model = active_model
        self.address = address
        self.message = str(message or code)
        super().__init__(self.message)

    def payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": False,
            "error": self.message,
            "code": self.code,
        }
        if self.engine:
            out["engine"] = self.engine
        if self.model:
            out["model"] = self.model
        if self.reason:
            out["reason"] = self.reason
        # The active pair is always published, even when the active model is
        # still unknown: an empty name is the truth, not an omission.
        if self.active_engine is not None:
            out["active_engine"] = self.active_engine
        if self.active_model is not None:
            out["active_model"] = self.active_model
        if self.address is not None:
            out["address"] = self.address
        return out


def _probe_message(reason: str) -> str:
    if reason == "engine.reason.torch_missing":
        return "torch is not installed"
    if reason == "engine.reason.gigaam_missing":
        return "the gigaam package is not installed"
    return "GigaAM is not available"


def _probe_refusal(reason: str) -> EngineRefusal:
    return EngineRefusal(409, "engine_unavailable", GIGAAM,
                         "gigaam_not_installed", _probe_message(reason))


def whisper_not_installed_refusal() -> EngineRefusal:
    """The one named answer for Whisper on an install without one.

    ``ApiEngines.check`` and the file-mode endpoints share it (card-450): the
    reason is ``whisper_not_installed``, matching the service's own file-mode
    refusal, and it comes before any loader call.
    """
    return EngineRefusal(503, "engine_not_installed", WHISPER,
                         "whisper_not_installed",
                         "Whisper is not installed on this machine")


class ApiEngines:
    """The lazy registry one HTTP server uses.

    Engines come from the service's slots (``Service.acquire``): one model
    per engine in memory, shared with dictation and settings. A host without
    slots (an embedder's bare object) still gets one build per model here.
    """

    def __init__(self, cfg: dict[str, Any], svc: Any, log: Any,
                 on_built: Callable[[str], None] | None = None) -> None:
        self.cfg = cfg
        self.svc = svc
        self.log = log
        self._lock = threading.Lock()
        self._built: dict[str, Any] = {}
        self._built_model: dict[str, str] = {}
        # Called after a successful lazy build, so the published engine
        # reference stops lagging behind an engine that just became real.
        self._on_built = on_built

    def check(self) -> str:
        """Validate that the active engine can answer; returns its id.

        This is the cheap check every request runs before it reads a body,
        decodes audio or claims the idle slot: it reads package and checkpoint
        presence but does not load GigaAM. The engine is ``cfg.engine`` and the
        model is its configured checkpoint (card-458); a request has no say.
        """
        wanted = active_engine(self.cfg)
        if wanted == WHISPER:
            # An install with no Whisper at all refuses by name before any
            # loader call; an installed Whisper that is still coming keeps the
            # loading answer. An unavailable GigaAM is never a reason to swap in.
            if not whisper_installed(self.cfg):
                raise whisper_not_installed_refusal()
            if getattr(self.svc, "asr", None) is None:
                raise EngineRefusal(503, "engine_not_ready", WHISPER,
                                    "loading", "the model is loading")
            return WHISPER
        if wanted != GIGAAM:
            raise EngineRefusal(400, "engine_unknown", wanted, "unknown",
                                "engine must be whisper or gigaam")
        ok, reason = probe(GIGAAM)
        if not ok:
            raise _probe_refusal(reason)
        model = active_model(GIGAAM, self.cfg)
        if not model:
            raise EngineRefusal(
                409, "engine_unavailable", GIGAAM, "checkpoint_missing",
                "no GigaAM checkpoint is chosen: pick one in Settings")
        if not _weights_on_disk(model):
            raise EngineRefusal(
                409, "engine_unavailable", GIGAAM, "weights_missing",
                "GigaAM weights are not on disk: load GigaAM in Settings "
                "once to download them")
        return GIGAAM

    def get(self) -> Any:
        """The loaded engine for the active engine and model, through the slot."""
        wanted = self.check()
        model = active_model(wanted, self.cfg)
        slot_model = getattr(self.svc, "slot_model", None)
        before = str(slot_model(wanted) if callable(slot_model) else "")
        engine = self._acquire(wanted, model)
        if before != model and self._on_built is not None:
            self._on_built(wanted)
        return engine

    def _acquire(self, engine_id: str, model_id: str) -> Any:
        acquire = getattr(self.svc, "acquire", None)
        if callable(acquire):
            return acquire(engine_id, model_id)
        return self._build_local(engine_id, model_id)

    def _build_local(self, engine_id: str, model_id: str) -> Any:
        """The fallback for a host without slots: build once, keep here."""
        if engine_id == WHISPER:
            return getattr(self.svc, "asr", None)
        held = self._built.get(GIGAAM)
        if held is not None and self._built_model.get(GIGAAM) == model_id:
            return held
        with self._lock:
            active = getattr(self.svc, "dictation_asr", None)
            if (_engine_model(active) == f"gigaam/{model_id}"
                    and self._built_model.get(GIGAAM) != model_id):
                self._built[GIGAAM] = active
                self._built_model[GIGAAM] = model_id
                return active
            try:
                engine = build_gigaam(
                    {**self.cfg, "gigaam_model": model_id}, self.log)
                engine.load()
            except Exception as e:
                self.log.exception("GigaAM API channel failed to load: %s", e)
                raise EngineRefusal(
                    409, "engine_unavailable", GIGAAM, "load_failed",
                    f"GigaAM failed to load: {e}") from e
            self._built[GIGAAM] = engine
            self._built_model[GIGAAM] = model_id
            return engine

    def transcribe(self, audio: Any, language: str | None = None) -> str:
        """Recognize one buffer on the active engine and its model."""
        wanted = self.check()
        engine = self.get()
        if wanted == GIGAAM:
            return str(engine.transcribe(audio, verbose=False,
                                         language=language))
        return str(engine.transcribe(audio))


def _engine_model(engine: Any) -> str:
    """The model a loaded engine reports, empty for None."""
    return str(getattr(engine, "model_name", "") or "")
