"""Settings applied to the live service and the model switch."""
from __future__ import annotations

import gc
import secrets
import threading
from typing import TYPE_CHECKING, Any

import asr
import engine_catalog
import errors
import model_folders
from config import save

from . import STATE_IDLE, STATE_LOADING, STATE_RECORDING
from .base import ServiceHost
from .http_api import publish_location, start_http_api
from .util import ensure_autostart


class SettingsOps(ServiceHost):
    # The dictation engine field (card-385): the core initializes it in
    # __init__ and keeps self.asr for the file mode and the API.
    dictation_asr: Any
    # The CLI pipe (card-396): the core initializes it in __init__; settings
    # save publishes whether the channel listens.
    pipe: Any

    if TYPE_CHECKING:
        # Implemented by the service core.
        def dictation_engine(self) -> Any: ...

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

    def set_model(self, name: str) -> None:
        if self.state != STATE_IDLE:
            if self.tray:
                self.tray.notify(self.tr("notify.wait_cycle"))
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
                self.asr.switch_model(name)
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

        The switch touches dictation only: ``self.asr`` stays the file-mode
        and API engine, and a refused or failed load leaves the config value
        exactly where it was - the reason lands in the notification.
        """
        ok, reason = engine_catalog.probe(name)
        if ok and not engine_catalog.supports_language(
                name, self.cfg.get("language")):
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
                self.dictation_asr = self.asr
            else:
                extra, _ = engine_catalog.create(
                    {**self.cfg, "engine": name}, self.log)
                extra.load()
                self.dictation_asr = extra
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
        except Exception as e:  # any failure keeps Whisper serving dictation
            self.log.exception("Dictation engine switch failed: %s", e)
            self.dictation_asr = self.asr
            self._set_state(STATE_IDLE)
            if self.tray:
                self.tray.notify(self.tr("notify.engine_failed", error=str(e)))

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
        """One checkpoint swap: load, save; a failure keeps the previous one.

        ``reload_model`` writes ``cfg["gigaam_model"]`` itself after the new
        weights loaded; the name is written and saved here too, so a service
        whose engine answered without touching the config still lands the
        choice. A refused or failed load restores the old name, saves only
        when the value really moved, and names the failure in the tray.
        """
        engine = getattr(self, "dictation_asr", None)
        if (self.current_engine() != engine_catalog.GIGAAM
                or engine is None or engine is self.asr):
            if self.tray:
                self.tray.notify(self.tr(
                    "notify.gigaam_model_unavailable",
                    engine=self.tr("engine." + self.current_engine())))
            return
        old = self.cfg.get("gigaam_model")
        self._set_state(STATE_LOADING)
        ok = False
        try:
            ok = bool(engine.reload_model(name))
        except Exception as e:  # any failure keeps the old checkpoint serving
            self.log.exception("GigaAM model switch failed: %s", e)
        if not ok:
            if old is not None and self.cfg.get("gigaam_model") != old:
                self.cfg["gigaam_model"] = old
                save(self.cfg)
            self._set_state(STATE_IDLE)
            if self.tray:
                self.tray.notify(self.tr("notify.gigaam_model_failed",
                                         name=name))
            return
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
            ok = self.asr.reload_model(new_name)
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
