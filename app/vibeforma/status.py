"""status.json: the running instance's state, read by ``--status``.

The file is a convenience for scripts, not a source of truth: the service
writes it on every state change, a failed write never reaches the recorder.
Freshness is the only sign of life ``--status`` has, so this module keeps
re-publishing the last state while the publishing process lives (F25): a
service that idles without a state change still answers.
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from typing import Any

from config import DATA_DIR, VERSION

STATUS_MAX_AGE_S = 60.0   # a --status answer older than this is not an answer
HEARTBEAT_S = STATUS_MAX_AGE_S / 3.0   # a live service renews inside the window

_beat_path = ""
_beat_payload: dict[str, Any] = {}
_beat_lock = threading.Lock()
_beat_thread: threading.Thread | None = None


def status_path() -> str:
    """Where the service publishes its state."""
    return os.path.join(DATA_DIR, "status.json")


def write_status(path: str, state: str, version: str = VERSION,
                 pid: int | None = None, now: float | None = None) -> bool:
    """Write the state atomically; a failure is reported, never raised.

    The temporary file keeps a reader from seeing a half-written JSON; the
    replace is atomic on Windows and POSIX alike, and its name is unique per
    writer so two publishers cannot collide on it.
    """
    payload = {
        "state": str(state),
        "version": str(version),
        "pid": os.getpid() if pid is None else int(pid),
        "ts": time.time() if now is None else float(now),
    }
    if not _publish(path, payload):
        return False
    if now is None:
        # A caller that stamps the clock is a harness or a replay, not a
        # running service: only a publish of the present keeps a beat going.
        _arm_heartbeat(path, payload)
    return True


def _publish(path: str, payload: dict[str, Any]) -> bool:
    """Write one payload to the status path; a failure is never raised."""
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, path)
    except (OSError, ValueError):
        with contextlib.suppress(OSError):
            os.remove(tmp)
        return False
    return True


def _arm_heartbeat(path: str, payload: dict[str, Any]) -> None:
    """Remember what this process published and keep it fresh until it ends."""
    global _beat_thread, _beat_path, _beat_payload
    with _beat_lock:
        _beat_path = path
        _beat_payload = payload
        if _beat_thread is None:
            _beat_thread = threading.Thread(target=_beat_loop, daemon=True,
                                            name="vibeforma-status-heartbeat")
            _beat_thread.start()


def _beat_loop() -> None:
    while True:
        time.sleep(HEARTBEAT_S)
        _beat()


def _beat() -> None:
    """Re-publish the last state with the present time: no state changed."""
    with _beat_lock:
        path = _beat_path
        payload = dict(_beat_payload)
    if not path or not payload:
        return
    if not os.path.exists(path):
        # Somebody removed the file (an uninstall, a cleanup): a service does
        # not push a status back onto a reader that stopped asking for it.
        return
    payload["ts"] = time.time()
    _publish(path, payload)


def read_status(path: str, max_age_s: float = STATUS_MAX_AGE_S,
                now: float | None = None) -> dict[str, Any] | None:
    """The published state when it is well-formed and fresh, None otherwise."""
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            return None
        state = payload.get("state")
        ts = float(payload.get("ts") or 0)
        int(payload.get("pid") or 0)
    except (OSError, TypeError, ValueError):
        return None
    if not isinstance(state, str) or not state.strip():
        return None
    moment = time.time() if now is None else float(now)
    # A timestamp from the future is as untrustworthy as a stale one.
    if abs(moment - ts) > max_age_s:
        return None
    return payload
