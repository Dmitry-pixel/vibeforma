"""Settings applied to the live service and the model switch."""
from __future__ import annotations

import contextlib
import gc
import os
import secrets
import shutil
import subprocess
import sys
import threading
from typing import TYPE_CHECKING, Any

import asr
import asr_gigaam
import config
import engine_catalog
import errors
import model_catalog
import model_files
import model_folders
import model_store
from config import save

from . import STATE_IDLE, STATE_LOADING, STATE_RECORDING
from .base import ServiceHost
from .http_api import publish_location, start_http_api
from .util import ensure_autostart

# The Whisper fetch child of the settings list (card-433). The service may
# run under pythonw, where the hub's progress bar has no stream, and the
# store itself must stay stdlib; so the fetch goes to a plain child of this
# venv printing "PROGRESS done total" lines, the same shape the installer's
# runner uses. install_steps is the installer's file (not in APP_FILES):
# the app keeps its own copy of this snippet, not an import.
MODELS_PROGRESS_SNIPPET = """import os, sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
def _report(stage):
    done = int(stage.get("downloaded") or 0)
    total = int(stage.get("indexed_size") or 0)
    print("PROGRESS %d %d" % (done, max(total, done, 1)), flush=True)
snapshot_download(repo, local_dir=dest, progress_callback=_report)
mb = os.path.getsize(os.path.join(dest, "model.bin")) / (1024 * 1024)
print("DOWNLOADED model.bin %.0f MB" % mb)
"""


def _stream_progress(progress: dict[str, Any], model_id: str,
                     line: str) -> None:
    """Turn one "PROGRESS done total" child line into a polled-dict tick."""
    parts = line.split()
    if len(parts) < 3 or parts[0] != "PROGRESS":
        return
    try:
        done = int(parts[1])
        total = int(parts[2])
    except ValueError:
        return
    progress.update(phase="download", name=model_id, done=done,
                    total=max(total, done, 1))


def whisper_download_runner(entry: Any, root: str, progress: dict[str, Any],
                            cancel: threading.Event | None) -> str:
    """Fetch one CT2 folder with a child of this venv (card-433).

    ``model_store.download`` hands Whisper entries here and fails without a
    runner (the fetch needs the venv's huggingface_hub, not this process).
    A cancel kills the child and removes the partial folder; a failed or
    incomplete child leaves nothing: a half download never reads as a model.
    """
    dest = model_files.whisper_dir(root, str(entry.id))
    cmd = [sys.executable, "-c", MODELS_PROGRESS_SNIPPET,
           str(entry.source), dest]
    try:
        proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace")
    except OSError as exc:
        raise model_store.DownloadFailed(
            f"the Whisper fetcher for {entry.id} could not start") from exc
    cancelled = False
    returncode = -1
    try:
        stream = proc.stdout
        if stream is None:
            raise model_store.DownloadFailed(
                f"the Whisper fetcher for {entry.id} has no progress pipe")
        for line in stream:
            if cancel is not None and cancel.is_set():
                cancelled = True
                break
            _stream_progress(progress, str(entry.id), line)
        if not cancelled and cancel is not None and cancel.is_set():
            # Pulled between the last line and the exit: a cancel, not a
            # child failure, and its half folder goes with it.
            cancelled = True
        if not cancelled:
            returncode = proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()
            with contextlib.suppress(Exception):
                proc.wait()
    if cancelled:
        shutil.rmtree(dest, ignore_errors=True)
        raise model_store.DownloadCancelled(str(entry.id))
    if returncode != 0 or not os.path.isfile(
            os.path.join(dest, "model.bin")):
        shutil.rmtree(dest, ignore_errors=True)
        raise model_store.DownloadFailed(
            f"the Whisper model {entry.id} did not download")
    return "downloaded"


def _model_bytes(entry: Any, root: str) -> int:
    """Bytes the product owns for one entry under the models root."""
    total = 0
    if entry.engine == "gigaam":
        folder = model_files.gigaam_root(root)
        for name in model_files.weight_files(str(entry.id)):
            path = os.path.join(folder, name)
            with contextlib.suppress(OSError):
                total += os.path.getsize(path)
        return total
    for dirpath, _dirnames, filenames in os.walk(
            model_files.whisper_dir(root, str(entry.id))):
        for name in filenames:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(dirpath, name))
    return total


class SettingsOps(ServiceHost):
    # The dictation engine field (card-385): the core initializes it in
    # __init__. self.asr mirrors the Whisper slot rather than holding a model
    # of its own (card-435): the file queue takes its engine per job, so a
    # released checkpoint leaves no holder behind. The HTTP API chooses an
    # engine and a model per request (card-428, card-435) and shares the
    # service's engine slots: one loaded model per engine, everywhere.
    dictation_asr: Any
    engine_slot: dict[str, Any]
    _engine_slot_model: dict[str, str]
    # The CLI pipe (card-396): the core initializes it in __init__; settings
    # save publishes whether the channel listens.
    pipe: Any
    # The model manager of the settings list (card-433): one download runs
    # at a time, and its cancel event is what cancel_download pulls.
    _model_cancel: threading.Event | None = None
    _model_busy: bool = False

    if TYPE_CHECKING:
        # Implemented by the service core.
        def dictation_engine(self) -> Any: ...

        def acquire(self, engine_id: str, model_id: str) -> Any: ...

        def slot_model(self, engine_id: str) -> str: ...

    def open_settings(self, tab: str | None = None) -> None:
        """Tray/HUD request: the HUD (main thread) opens the dialog."""
        self._ensure_hud()
        self.live["settings_tab"] = tab
        self.live["open_settings"] = True

    def open_doctor(self) -> None:
        """Tray request: the HUD opens the support report window."""
        self._ensure_hud()
        self.live["open_doctor"] = True

    def apply_settings(self, new_cfg: dict[str, Any]) -> None:
        """Save and apply to the live service; called from the HUD thread.

        Autostart is handed to its own worker thread, so this never waits on
        PowerShell; the worker logs the verified shortcut outcome.
        """
        old_hotkey = self.cfg.get("hotkey")
        old_hold = bool(self.cfg.get("hold_to_talk", False))
        old_dev = self.cfg.get("input_device")
        old_api = bool(self.cfg.get("http_api"))
        old_port = int(self.cfg.get("http_port") or 8787)
        self.cfg.update(new_cfg)   # same dict object — recorder reads it live
        save(self.cfg)
        self.log.info("Settings saved: silence=%s ms, autostop=%s, "
                      "paste=%s, hotkey=%s, device=%s, language=%s, locale=%s",
                      self.cfg["silence_ms"], self.cfg["auto_stop"],
                      self.cfg["paste_method"], self.cfg["hotkey"],
                      self.cfg["input_device"], self.cfg.get("language"),
                      self.cfg.get("locale"))
        self.set_last(self.tr("notify.saved"))
        ensure_autostart(bool(self.cfg.get("autostart", True)))
        if ((self.cfg["hotkey"] != old_hotkey
             or bool(self.cfg.get("hold_to_talk", False)) != old_hold)
                and self.hotkey):
            import hotkey as hotkey_mod
            new_hotkey = hotkey_mod.make_hotkey(
                self.cfg["hotkey"], bool(self.cfg.get("hold_to_talk", False)),
                self.on_hotkey, self.on_hotkey_press, self.on_hotkey_release,
                self.log)
            try:
                # The new listener starts first: a failed start leaves the
                # old hotkey alive instead of leaving none.
                new_hotkey.start()
            except Exception:
                self.log.exception("Hotkey %s did not start - keeping %s",
                                   self.cfg["hotkey"], old_hotkey)
                self.cfg["hotkey"] = old_hotkey
                self.cfg["hold_to_talk"] = old_hold
                save(self.cfg)
                if self.tray:
                    self.tray.notify(self.tr("notify.hotkey_failed",
                                             combo=self.cfg["hotkey"]))
            else:
                old_listener, self.hotkey = self.hotkey, new_hotkey
                try:
                    old_listener.stop()
                except Exception as e:  # noqa: BLE001 - old listener teardown is best-effort
                    # The old listener is replaced either way; a failure to
                    # stop it is only worth a line in the log.
                    self.log.debug("Old hotkey stop: %s", e)
        if (self.cfg["input_device"] != old_dev
                and self.state == STATE_RECORDING and self.tray):
            self.tray.notify(self.tr("notify.device_next"))
        self._apply_http_api(old_api, old_port)

    def _apply_http_api(self, old_api: bool, old_port: int) -> None:
        """Start or stop the local API without a restart.

        The form's server reads the token from config.json; when the switch is
        turned on and no token exists yet, one is minted here. A port change
        restarts the listener; a failure to bind is reported, never fatal.
        """
        want = bool(self.cfg.get("http_api"))
        port = int(self.cfg.get("http_port") or 8787)
        if not want:
            if self.http_server is not None:
                self.http_server.shutdown()
                self.http_server.server_close()
                self.http_server = None
                self.log.info("HTTP API: stopped")
            # The API no longer needs its own engine: keep it only when
            # dictation is the one holding it.
            self._drop_http_engine(engine_catalog.GIGAAM)
            publish_location(self.log, port=port, api="off", cfg=self.cfg,
                             pipe_started=self.pipe is not None)
            return
        if not str(self.cfg.get("http_token") or "").strip():
            self.cfg["http_token"] = secrets.token_urlsafe(24)
            save(self.cfg)
            self.log.info("HTTP API: token generated")
        if self.http_server is not None and old_api and port == old_port:
            publish_location(self.log,
                             port=int(self.http_server.server_address[1]),
                             api="on", cfg=self.cfg,
                             pipe_started=self.pipe is not None)
            return
        if self.http_server is not None:
            self.http_server.shutdown()
            self.http_server.server_close()
            self.http_server = None
        self.http_server = start_http_api(self.cfg, self, self.log)
        actual = (int(self.http_server.server_address[1])
                  if self.http_server is not None else port)
        publish_location(self.log, port=actual,
                         api="on" if self.http_server is not None else "error",
                         cfg=self.cfg, pipe_started=self.pipe is not None)
        if self.http_server is None and self.tray:
            self.tray.notify(self.tr("notify.http_api_failed", port=port))

    def _drop_http_engine(self, engine_id: str) -> None:
        """Release an engine only the API was holding.

        The slots are shared with dictation (card-435): an engine the live
        dictation or the file mode still answers on keeps its weights, and
        only the API's own copy leaves memory here.
        """
        slot = getattr(self, "engine_slot", None)
        if not isinstance(slot, dict):
            return
        engine = slot.get(engine_id)
        if (engine is None or engine is self.dictation_asr
                or engine is getattr(self, "asr", None)):
            return
        del slot[engine_id]
        models = getattr(self, "_engine_slot_model", None)
        if isinstance(models, dict):
            models.pop(engine_id, None)
        unload = getattr(engine, "unload", None)
        if callable(unload):
            with contextlib.suppress(Exception):
                unload()
        del engine
        gc.collect()

    def _whisper_engine(self) -> Any:
        """The Whisper a human switch runs on, taken from the slot when empty.

        ``self.asr`` mirrors the slot (card-435): after a request moved it to
        another checkpoint the holder is empty, and the person's own switch
        brings the config's model back through the same slot instead of
        building a second one.
        """
        engine = getattr(self, "asr", None)
        if engine is not None:
            return engine
        model = str(self.cfg.get("model") or "").strip()
        if not model:
            return None
        try:
            return self.acquire(engine_catalog.WHISPER, model)
        except Exception as e:  # the switch names the reason it cannot run
            self.log.exception("Whisper engine reload failed: %s", e)
            return None

    def _sync_whisper_slot(self) -> None:
        """Record what a human switch loaded, so the slot keeps naming RAM.

        ``switch_model`` and ``reload_model`` swap the model inside one engine
        (their own download semantics, unchanged here); the slot holds that
        engine under the old name, so the record moves with the engine and
        /capabilities never reports a checkpoint that is no longer in memory.
        """
        engine = getattr(self, "asr", None)
        loaded = str(getattr(engine, "model_name", "") or "").strip()
        if engine is None or not loaded:
            return
        if self.cfg.get("model") != loaded:
            # The engine was built from a copy of the config: the switch wrote
            # its own copy, so the shared config follows the model in memory.
            self.cfg["model"] = loaded
        slot = getattr(self, "engine_slot", None)
        models = getattr(self, "_engine_slot_model", None)
        if isinstance(slot, dict) and isinstance(models, dict):
            slot[engine_catalog.WHISPER] = engine
            models[engine_catalog.WHISPER] = loaded

    def set_model(self, name: str) -> None:
        if self.state != STATE_IDLE:
            if self.tray:
                self.tray.notify(self.tr("notify.wait_cycle"))
            return
        if (getattr(self, "asr", None) is None
                and "model" in self.cfg
                and not str(self.cfg.get("model") or "").strip()):
            # A GigaAM-only install (card-449): no Whisper in the slot and no
            # config model to recover one from, so the switch has nothing to
            # run on. The refusal is named here, before the thread and before
            # any engine call: no save, no download in disguise (card-451).
            # The download button of the language-model list is the one
            # visible path (card-433).
            self._publish_model_switch(
                name, False, "model.whisper_not_installed")
            if self.tray:
                self.tray.notify(self.tr("model.whisper_not_installed"))
            return

        def _load() -> None:
            self._set_state(STATE_LOADING)
            # A first-time download that never finished is named as one: the
            # person checks the network and picks the model again, while a
            # weights error keeps the old wording. Either way reload keeps the
            # previous model serving, so the service returns to idle like the
            # settings and engine paths do; STATE_ERROR here would mute the
            # hotkey for a model that still works.
            notified = "notify.model_ok"
            reason = ""
            try:
                engine = self._whisper_engine()
                if engine is None:
                    raise RuntimeError("no Whisper engine to switch")
                engine.switch_model(name)
                self._sync_whisper_slot()
            except asr.ModelDownloadError as error:
                self.log.warning("Model %s did not download: %s", name, error)
                notified = "notify.model_download_failed"
                reason = "notify.model_download_failed"
            except Exception as error:
                self.log.exception("Model %s failed to load: %s", name, error)
                notified = "notify.model_failed"
                reason = "notify.model_failed"
            save(self.cfg)
            self._publish_model_switch(name, notified == "notify.model_ok",
                                       reason)
            self._set_state(STATE_IDLE)
            if self.tray:
                self.tray.notify(self.tr(notified, name=name))
        threading.Thread(target=_load, daemon=True).start()

    def _publish_model_switch(self, name: str, ok: bool, reason: str) -> None:
        """Record the switch outcome for the settings window (card-407).

        The window reads this after a save and puts the Active model field
        back on the model that is really serving, naming the cause. A reason
        that is a locale key is spelled out there; any other text stays in
        the journal. The live view belongs to the service core, so a bare
        settings host simply has no window to inform.
        """
        live = getattr(self, "live", None)
        if live is None:
            return
        live["model_switch"] = {"name": name, "ok": ok, "reason": reason}

    # -- dictation engine (card-385) ----------------------------------------
    def current_engine(self) -> str:
        return str(self.cfg.get("engine") or engine_catalog.DEFAULT_ENGINE)

    def engine_choices(self) -> list[tuple[str, str, bool]]:
        """(id, label, enabled) for the tray; an unavailable one names why."""
        out: list[tuple[str, str, bool]] = []
        for item in engine_catalog.ENGINES:
            ok, reason = engine_catalog.probe(item.id)
            if (ok and item.id == engine_catalog.WHISPER
                    and "model" in self.cfg
                    and not str(self.cfg.get("model") or "").strip()):
                # Whisper with no model of its own has nothing to load here:
                # the same kind of unavailability a missing package names
                # (card-451).
                ok, reason = False, "engine.not_installed"
            if (ok and item.id == engine_catalog.GIGAAM
                    and "gigaam_model" in self.cfg
                    and not str(self.cfg.get("gigaam_model") or "").strip()):
                # The checkpoint was deleted (card-457): without a value the
                # switch would silently take the package default and fetch
                # it, so the engine reads unavailable until a model is picked.
                ok, reason = False, "engine.gigaam_not_installed"
            label = self.tr(item.label_key)
            if not ok:
                label += " \u2014 " + self.tr(reason)
            out.append((item.id, label, ok))
        return out

    def set_engine(self, name: str) -> None:
        """Engine choice from the tray submenu; the load runs in background.

        The same cycle gate as the model switch (``set_model``): the chunk
        worker reads ``dictation_engine()`` on every piece, so a switch
        mid-take would end a phrase that started on one engine with the
        other's words, and the GigaAM weights load must not land between
        pieces of a take either.
        """
        if self.state != STATE_IDLE:
            if self.tray:
                self.tray.notify(self.tr("notify.wait_cycle"))
            return
        threading.Thread(target=self._set_engine_worker, args=(name,),
                         daemon=True).start()

    def _set_engine_worker(self, name: str) -> None:
        """One dictation-engine switch: probe, load, save; a failure keeps Whisper.

        The switch touches dictation only: the file queue takes its Whisper per
        job from the same slot, the HTTP API chooses per request, and a refused
        or failed load leaves the config value exactly where it was - the
        reason lands in the notification. Both branches go through the engine
        slot (card-435): a model the API already loaded is reused, never
        doubled, and a replaced one leaves memory and every holder's name.
        """
        ok, reason = engine_catalog.probe(name)
        if (ok and name == engine_catalog.WHISPER
                and "model" in self.cfg
                and not str(self.cfg.get("model") or "").strip()):
            # A GigaAM-only install has no Whisper model to switch to: the
            # refusal names it before any load, and the config keeps the
            # engine the service can actually serve (card-451).
            ok, reason = False, "engine.not_installed"
        if (ok and name == engine_catalog.GIGAAM
                and "gigaam_model" in self.cfg
                and not str(self.cfg.get("gigaam_model") or "").strip()):
            # The GigaAM checkpoint was deleted (card-457): the load would
            # fall back to the package default and download it in disguise.
            ok, reason = False, "engine.gigaam_not_installed"
        if ok and not engine_catalog.supports_language(
                name, self.cfg.get("language"),
                self.cfg.get("gigaam_model")):
            ok, reason = False, "engine.reason.language"
        if not ok:
            if self.tray:
                self.tray.notify(self.tr(
                    "notify.engine_unavailable",
                    engine=self.tr("engine." + name),
                    reason=self.tr(reason)))
            return
        self._set_state(STATE_LOADING)
        old = self.dictation_asr
        try:
            if name == engine_catalog.WHISPER:
                # The gate above refused an empty config model, so the slot
                # answers with the config's Whisper: adopting the service's
                # holder or rebuilding it, and releasing whatever model an
                # API request left in it (card-435, card-451).
                model = str(self.cfg.get("model") or "").strip()
                self.dictation_asr = self.acquire(
                    engine_catalog.WHISPER, model)
                if not bool(self.cfg.get("http_api")):
                    # No channel needs GigaAM now: release its weights unless
                    # dictation was the one holding them.
                    self._drop_http_engine(engine_catalog.GIGAAM)
            else:
                model = str(self.cfg.get("gigaam_model")
                            or asr_gigaam.DEFAULT_MODEL)
                # One holder per engine (card-435): the slot answers with the
                # config's checkpoint, loading it only when another one sits
                # in memory.
                self.dictation_asr = self.acquire(engine_catalog.GIGAAM,
                                                  model)
            self.cfg["engine"] = name
            save(self.cfg)
            self._set_state(STATE_IDLE)
            if self.tray:
                self.tray.notify(self.tr("notify.engine_ok",
                                         engine=self.tr("engine." + name)))
            if (name == engine_catalog.WHISPER and old is not None
                    and old is not self.asr):
                # Coming back to Whisper releases the second engine's weights
                # (~0.5 GB) once this frame's name is the last reference.
                del old
                gc.collect()
        except Exception as e:  # any failure keeps the engine that was serving
            self.log.exception("Dictation engine switch failed: %s", e)
            whisper = getattr(self, "asr", None)
            # When the slot holds no Whisper in RAM, the engine that was
            # serving dictation keeps it; cfg never moved to the refused name.
            self.dictation_asr = whisper if whisper is not None else old
            self._set_state(STATE_IDLE)
            if self.tray:
                if whisper is not None:
                    self.tray.notify(
                        self.tr("notify.engine_failed", error=str(e)))
                elif old is not None:
                    self.tray.notify(
                        self.tr("notify.engine_failed_kept", error=str(e)))
                else:
                    self.tray.notify(self.tr(
                        "notify.engine_failed_no_whisper", error=str(e)))

    # -- GigaAM checkpoint (card-400) ---------------------------------------
    def set_gigaam_model(self, name: str) -> None:
        """GigaAM checkpoint choice from settings; the load runs in background.

        The same cycle gate as the engine switch: the decode holds the model
        and a swap between pieces of a take would answer one phrase with two
        checkpoints. Dictation must already run on GigaAM - the Whisper
        engine has its own switch (``switch_model``) and must never take a
        GigaAM id.
        """
        if self.state != STATE_IDLE:
            if self.tray:
                self.tray.notify(self.tr("notify.wait_cycle"))
            return
        threading.Thread(target=self._set_gigaam_model_worker, args=(name,),
                         daemon=True).start()

    def _set_gigaam_model_worker(self, name: str) -> None:
        """One checkpoint swap through the engine slot; failure keeps the old.

        The slot builds the new checkpoint from a copy of the config, then
        releases the weights of the one it replaces (card-435), so the
        API, the settings and dictation keep naming a single loaded model.
        ``reload_model`` is no longer the switch path here: it writes cfg
        in place and answers with the old object on failure. The config
        moves only after the new weights loaded; a refused or failed load
        restores the old name, saves only when the value really moved, and
        names the failure in the tray.
        """
        engine = getattr(self, "dictation_asr", None)
        if (self.current_engine() != engine_catalog.GIGAAM
                or engine is None or engine is self.asr):
            if self.tray:
                self.tray.notify(self.tr(
                    "notify.gigaam_model_unavailable",
                    engine=self.tr("engine." + self.current_engine())))
            return
        if not model_files.weights_ready(name, config.MODELS_DIR):
            # Settings never fetch a checkpoint in disguise: the download
            # button of the language-model list is the one visible path
            # (card-433), so an absent checkpoint refuses with its name.
            self._publish_model_manager("switch", name, False,
                                        "absent_switch")
            if self.tray:
                self.tray.notify(self.tr("model.absent_switch", name=name))
            return
        old = self.cfg.get("gigaam_model")
        self._set_state(STATE_LOADING)
        loaded: Any = None
        try:
            loaded = self.acquire(engine_catalog.GIGAAM, name)
        except Exception as e:  # any failure keeps the old checkpoint serving
            self.log.exception("GigaAM model switch failed: %s", e)
        if loaded is None:
            if old is not None and self.cfg.get("gigaam_model") != old:
                self.cfg["gigaam_model"] = old
                save(self.cfg)
            self._set_state(STATE_IDLE)
            if self.tray:
                self.tray.notify(self.tr("notify.gigaam_model_failed",
                                         name=name))
            return
        self.dictation_asr = loaded
        self.cfg["gigaam_model"] = name
        save(self.cfg)
        self._set_state(STATE_IDLE)
        if self.tray:
            self.tray.notify(self.tr("notify.gigaam_model_ok", name=name))

    def switch_model(self, new_name: str, keep_old: bool,
                     progress: dict[str, Any]) -> None:
        """Settings-driven switch: download -> load -> (maybe) remove old.

        progress is a plain dict polled by the ModelSwitchDialog on the HUD
        thread (phase/name/detail/cache_note).
        """
        threading.Thread(target=self._switch_model_worker,
                         args=(new_name, keep_old, progress), daemon=True).start()

    def _switch_model_worker(self, new_name: str, keep_old: bool,
                             progress: dict[str, Any]) -> None:
        import os as os_mod
        import shutil
        try:
            if self.state != STATE_IDLE:
                progress.update(phase="busy")
                return
            old = self.cfg["model"]
            if new_name == old:
                self._publish_model_switch(new_name, True, "")
                progress.update(phase="done", name=new_name)
                return
            import asr as asr_mod
            progress.update(phase="download", name=new_name)
            try:
                asr_mod._resolve_model(new_name, self.log)
            except Exception as e:
                self.log.exception("Model download failed: %s", e)
                # A first-time download that never finished keeps the wording
                # card-408 ships; a broken local folder is a load failure, not
                # a download one.
                reason = ("notify.model_download_failed"
                          if isinstance(e, asr_mod.ModelDownloadError)
                          else "notify.model_failed")
                self._publish_model_switch(new_name, False, reason)
                progress.update(phase="error",
                                detail=errors.text(self.cfg, "model", e))
                return
            progress.update(phase="load", name=new_name)
            engine = self._whisper_engine()
            ok = engine is not None and bool(engine.reload_model(new_name))
            if not ok:
                # reload_model had already set the new name; put the old back.
                self.cfg["model"] = old
                save(self.cfg)
                self._publish_model_switch(new_name, False,
                                           "notify.model_failed")
                progress.update(phase="error",
                                detail=errors.text(self.cfg, "model",
                                                   RuntimeError("load failed")))
                return
            self._sync_whisper_slot()
            save(self.cfg)
            self._publish_model_switch(new_name, True, "")
            if not keep_old:
                from config import MODELS_DIR
                # A user model folder is never a deletion target: the switch
                # forgets the old model, it does not touch the person's files
                # (card-264). Only a downloaded copy under MODELS_DIR goes.
                target = model_folders.removal_target(old, MODELS_DIR)
                if target is None:
                    progress["local_note"] = old
                    self.log.info(
                        "Previous model %s is a local folder - kept on disk",
                        old)
                else:
                    progress.update(phase="remove", name=old)
                    if os_mod.path.isdir(target):
                        shutil.rmtree(target, ignore_errors=True)
                        self.log.info("Old model removed: %s", target)
                    else:
                        progress["cache_note"] = old
                        self.log.info(
                            "Old model %s lives in the shared HF cache — untouched",
                            old)
            progress.update(phase="done", name=new_name)
            if self.tray:
                self.tray.notify(self.tr("notify.model_ok", name=new_name))
        except Exception as e:
            self.log.exception("Model switch failed: %s", e)
            self._publish_model_switch(
                new_name, str(self.cfg.get("model") or "") == new_name, "")
            progress.update(phase="error",
                            detail=errors.text(self.cfg, "model", e))

    # -- the language-model list (card-433) -----------------------------------
    def _publish_model_manager(self, op: str, name: str, ok: bool,
                               code: str = "", detail: str = "",
                               **extra: Any) -> None:
        """Record a model-manager outcome for the settings window.

        The window reads ``live["model_manager"]`` right after an operation,
        the same way it reads ``live["model_switch"]`` after a switch; a
        service host without a window simply has nothing to inform. A slot
        refusal adds its own fields (``engine``, ``reason``, ``occupant``,
        ``advice``), so the window names what to remove instead of showing
        the store's English text (card-457).
        """
        live = getattr(self, "live", None)
        if live is None:
            return
        record = {"op": op, "name": name, "ok": ok,
                  "code": code, "detail": detail}
        record.update({key: value for key, value in extra.items() if value})
        live["model_manager"] = record

    def download_model(self, model_id: str,
                       progress: dict[str, Any]) -> None:
        """Fetch one catalog model into MODELS_DIR in the background.

        The same cycle gate as the model switch: a several-gigabyte fetch
        must not cross a dictation take. ``progress`` is a plain dict the
        window polls (phases download / done / error / cancelled / busy).
        """
        if self.state != STATE_IDLE or self._model_busy:
            progress.update(phase="busy")
            return
        threading.Thread(target=self._download_model_worker,
                         args=(model_id, progress), daemon=True).start()

    def cancel_download(self) -> None:
        """Pull the cancel event of the download in flight, if there is one."""
        cancel = self._model_cancel
        if cancel is not None:
            cancel.set()

    def _download_model_worker(self, model_id: str,
                               progress: dict[str, Any]) -> None:
        entry = model_catalog.by_id(model_id)
        if entry is None:
            progress.update(phase="error", name=model_id,
                            detail="not in the catalog")
            self._publish_model_manager("download", model_id, False,
                                        "UnknownModel")
            return
        root = config.MODELS_DIR
        cancel = threading.Event()
        self._model_cancel = cancel
        self._model_busy = True
        try:
            try:
                outcome = model_store.download(
                    entry, root, progress=progress, cancel=cancel,
                    runner=whisper_download_runner)
            except model_store.DownloadCancelled:
                self.log.info("Model download cancelled: %s", model_id)
                if entry.engine == "whisper":
                    # A partial folder of the cancelled child goes too: an
                    # interrupted download never reads as a model.
                    shutil.rmtree(model_files.whisper_dir(root, entry.id),
                                  ignore_errors=True)
                progress.update(phase="cancelled", name=model_id)
                self._publish_model_manager("download", model_id, False,
                                            "Cancelled")
                return
            except model_store.DownloadFailed as exc:
                self.log.warning("Model %s did not download: %s",
                                 model_id, exc)
                if isinstance(exc, model_store.SlotTaken):
                    # The window refuses by name, not by the store's English
                    # text: which engine's slot is taken and what occupies it
                    # are the facts it localizes (card-457).
                    progress.update(phase="error", name=model_id,
                                    code=exc.code, engine=exc.engine,
                                    reason=exc.reason, occupant=exc.occupant,
                                    advice=exc.advice)
                    self._publish_model_manager(
                        "download", model_id, False, exc.code, str(exc),
                        engine=exc.engine, reason=exc.reason,
                        occupant=exc.occupant, advice=exc.advice)
                    return
                progress.update(phase="error", name=model_id, detail=str(exc))
                self._publish_model_manager("download", model_id, False,
                                           exc.code, str(exc))
                return
            already = outcome == "already"
            self._adopt_downloaded_model(entry)
            progress.update(phase="done", name=model_id,
                            detail="already" if already else "ok")
            self._publish_model_manager("download", model_id, True,
                                        "already" if already else "")
        finally:
            self._model_busy = False
            self._model_cancel = None

    def _adopt_downloaded_model(self, entry: Any) -> None:
        """Write a fetched model into its engine's config value (card-457).

        The list's choice is the engine's model from then on: one model per
        engine lives on disk, so a fetch happens only when that engine has
        none, and the pair must name what was fetched. The engine that is
        not dictating is written directly: its own switch refuses while the
        other engine runs dictation.
        """
        key = "gigaam_model" if entry.engine == "gigaam" else "model"
        if str(self.cfg.get(key) or "") == str(entry.id):
            return
        self.cfg[key] = entry.id
        save(self.cfg)
        self.log.info("Model %s is now the %s model of the config",
                      entry.id, entry.engine)

    def _forget_deleted_model(self, entry: Any) -> None:
        """Clear an engine's config value when it named the removed model.

        Only the value the entry answered for is cleared: removing one of
        the extra models of an old install leaves the engine's own choice
        alone. An empty value makes the engine unavailable, so the deleted
        engine is neither offered by the window nor promised by the API.
        """
        key = "gigaam_model" if entry.engine == "gigaam" else "model"
        value = str(self.cfg.get(key) or "")
        if value not in (str(entry.id), str(entry.source)):
            return
        self.cfg[key] = ""
        save(self.cfg)
        self.log.info("Model %s removed: the %s model is now unset",
                      entry.id, entry.engine)

    def delete_model(self, model_id: str) -> dict[str, Any]:
        """Remove a product-downloaded model; every refusal names its code.

        ``model_store.delete`` answers a bare bool, so the reason is built
        here from the disk state and the config: the model of the current
        dictation is ``ModelInUse`` (switch the engine first), a model
        sitting only in the shared Hugging Face cache is ``CacheOnly`` (the
        product did not download it there, and the shared cache stays
        untouched), one with no files at all is ``ModelNotOnDisk``. The
        other engine's model is removable even while the first one dictates;
        its config value is cleared once its files go, so the pair stays
        consistent and the API stops promising the deleted engine (card-457).
        A success reports the bytes freed under MODELS_DIR; a user CT2 folder
        is never a row of this list.
        """
        entry = model_catalog.by_id(model_id)
        if entry is None:
            return {"ok": False, "code": "UnknownModel", "freed": 0}
        if self.state != STATE_IDLE:
            return {"ok": False, "code": "Busy", "freed": 0}
        if self.current_engine() == engine_catalog.GIGAAM:
            active = {str(self.cfg.get("gigaam_model") or "")}
        else:
            active = {str(self.cfg.get("model") or "")}
        if entry.id in active or entry.source in active:
            self._publish_model_manager("delete", model_id, False,
                                        "ModelInUse")
            return {"ok": False, "code": "ModelInUse", "freed": 0}
        root = config.MODELS_DIR
        state = model_files.state(entry, root)
        if state == "shared":
            self.log.info(
                "Model %s lives in the shared Hugging Face cache - the "
                "product did not download it there, the cache stays",
                model_id)
            self._publish_model_manager("delete", model_id, False,
                                        "CacheOnly")
            return {"ok": False, "code": "CacheOnly", "freed": 0}
        if state != "on_disk":
            return {"ok": False, "code": "ModelNotOnDisk", "freed": 0}
        freed = _model_bytes(entry, root)
        if not model_store.delete(entry, root, active):
            self.log.warning("Model %s refused removal", model_id)
            return {"ok": False, "code": "ModelNotOnDisk", "freed": 0}
        self._forget_deleted_model(entry)
        self.log.info("Removed downloaded model %s (%d bytes freed under "
                      "MODELS_DIR)", model_id, freed)
        self._publish_model_manager("delete", model_id, True, "")
        return {"ok": True, "code": "", "freed": freed}
