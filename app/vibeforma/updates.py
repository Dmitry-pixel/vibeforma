"""Background release check."""
from __future__ import annotations

import threading
import time
from typing import Any

from . import STATE_IDLE
from .base import ServiceHost

DEFAULT_UPDATE_INTERVAL_H = 2


def interval_seconds(cfg: dict[str, Any]) -> float:
    """The configured check interval; 2 h when the key is missing or broken.

    A non-numeric update_interval_h (null, a string, a list) must not kill
    the checker thread: the parse is guarded the same way as the model
    update interval, and a broken value falls back to the default (F56).
    """
    try:
        hours = float(cfg.get("update_interval_h", DEFAULT_UPDATE_INTERVAL_H))
    except (TypeError, ValueError):
        hours = float(DEFAULT_UPDATE_INTERVAL_H)
    return max(1.0, hours) * 3600.0


def start_update_checker(cfg: dict[str, Any], svc: ServiceHost,
                         log: Any) -> None:
    """First pass shortly after startup, then every update_interval_h hours
    (the settings checkbox turns it off)."""
    def _loop() -> None:
        time.sleep(90)
        while True:
            try:
                if cfg.get("update_check", True) and svc.state == STATE_IDLE:
                    svc.check_updates()
            except Exception as e:  # noqa: BLE001 - one failed check must not stop the loop
                log.debug("Update check: %s", e)
            time.sleep(interval_seconds(cfg))
    threading.Thread(target=_loop, daemon=True).start()
