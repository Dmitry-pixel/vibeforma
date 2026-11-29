"""The take timeline: one log line naming where a take's seconds went.

Standard library only: the service reads it, the tests read it and the card's
gate probe imports it without the product's other modules. Every field is a
number or a name - never the dictation's text, its hotwords or a window title.

A long take leaves three traces: the ``Take timeline:`` line (every stage of
the take), the ``Take stall:`` line (the state at the ready text) and a
stack dump of every thread, written into the same journal file. The stall
pair fires only when the ready text took longer than ``STALL_THRESHOLD_S``.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

TIMELINE_PREFIX = "Take timeline:"
STALL_PREFIX = "Take stall:"
# The ready text later than this is a stall: the take names its state and
# every thread's stack, so the wait has a place in the journal.
STALL_THRESHOLD_S = 15.0
# A VAD frame counts as speech at or above this probability (the recorder's
# own auto-stop reads the same model, so the reading is the service's).
TAIL_VOICED_THRESHOLD = 0.5
POWER_UNKNOWN = "unknown"
GPU_UNAVAILABLE = "unavailable"

Pass = tuple[str, int, int, float]
Snapshot = dict[str, Any]


@dataclass
class TakeTimeline:
    """One take's stage readings; a missing reading is None, never a zero.

    ``first_segment_s`` and ``tail_voiced_s`` are None when the take has no
    such reading at all: a zero there would claim a measured silence.
    ``passes`` holds one group per final pass in execution order, each with
    that pass's own wall time; the tail pass's wall time is the one the top
    level splits into ``lock_wait``, ``decode`` and ``language``.
    """

    record_s: float = 0.0
    tail_s: float = 0.0
    chunks: int = 0
    chunk_wait_s: float = 0.0
    lock_wait_s: float = 0.0
    first_segment_s: float | None = None
    decode_s: float = 0.0
    language_s: float = 0.0
    post_s: float = 0.0
    stop_to_ready_s: float = 0.0
    cpu_s: float = 0.0
    passes: Sequence[Pass] = field(default_factory=tuple)
    tail_voiced_s: float | None = None
    model: str = ""
    device: str = ""


def _seconds(value: float | None) -> str:
    """Seconds with two decimals and the unit, or '-' when there is none."""
    if value is None:
        return "-"
    return f"{max(0.0, float(value)):.2f}s"


def _count(value: Any) -> str:
    """A whole count as a bare number; an unreadable value reads 0."""
    try:
        return str(max(0, int(value)))
    except (TypeError, ValueError):
        return "0"


def _name(value: Any, empty: str = "-") -> str:
    """One bare token: spaces read as '_' so the line keeps its pairs."""
    text = str(value if value is not None else "").strip()
    return text.replace(" ", "_") if text else empty


def format_timeline(t: TakeTimeline) -> str:
    """The take's one INFO line: every stage in the card's key order.

    Seconds of the top level carry the unit (``%.2f`` + ``s``), the ratio
    does not, a pass is ``name:segments:chars:seconds`` with a bare number of
    seconds, and a reading the take does not have stays '-'.
    """
    tail_s = max(0.0, float(t.tail_s or 0.0))
    decode_s = max(0.0, float(t.decode_s or 0.0))
    rtf = f"{decode_s / tail_s:.2f}" if tail_s > 0.0 else "-"
    groups = ",".join(
        f"{name}:{int(segments)}:{int(chars)}:{float(seconds):.2f}"
        for name, segments, chars, seconds in (t.passes or ())
    ) or "-"
    pairs = (
        ("record", _seconds(t.record_s)),
        ("tail", _seconds(t.tail_s)),
        ("chunks", _count(t.chunks)),
        ("chunk_wait", _seconds(t.chunk_wait_s)),
        ("lock_wait", _seconds(t.lock_wait_s)),
        ("first_segment", _seconds(t.first_segment_s)),
        ("decode", _seconds(t.decode_s)),
        ("language", _seconds(t.language_s)),
        ("post", _seconds(t.post_s)),
        ("stop_to_ready", _seconds(t.stop_to_ready_s)),
        ("rtf", rtf),
        ("cpu", _seconds(t.cpu_s)),
        ("passes", groups),
        ("tail_voiced", _seconds(t.tail_voiced_s)),
        ("model", _name(t.model)),
        ("device", _name(t.device)),
        ("dump", "1" if float(t.stop_to_ready_s or 0.0) > STALL_THRESHOLD_S
         else "0"),
    )
    return TIMELINE_PREFIX + " " + " ".join(f"{key}={value}"
                                            for key, value in pairs)


def format_stall(snapshot: Snapshot | None) -> str:
    """The stall line: the state snapshot as one pair list.

    A key the caller did not fill keeps its place and reads its honest
    absence: 0 queued pieces, an unknown lock or power state, a GPU that did
    not answer.
    """
    snap = dict(snapshot or {})
    pairs = (
        ("chunks_queued", _count(snap.get("chunks_queued", 0))),
        ("model_lock", _name(snap.get("model_lock"), POWER_UNKNOWN)),
        ("power", _name(snap.get("power"), POWER_UNKNOWN)),
        ("gpu", _name(snap.get("gpu"), GPU_UNAVAILABLE)),
    )
    return STALL_PREFIX + " " + " ".join(f"{key}={value}"
                                         for key, value in pairs)


class _PowerStatus(ctypes.Structure):
    """SYSTEM_POWER_STATUS: the AC line flag and the battery readings."""

    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


POWER_LINES = {0: "battery", 1: "ac", 255: POWER_UNKNOWN}


def power_state() -> str:
    """AC or battery from GetSystemPowerStatus; 'unknown' where unavailable."""
    if os.name != "nt":
        return POWER_UNKNOWN
    try:
        status = _PowerStatus()
        ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    except Exception:  # noqa: BLE001 - an unreadable power state is unknown
        return POWER_UNKNOWN
    if not ok:
        return POWER_UNKNOWN
    return POWER_LINES.get(int(status.ACLineStatus), POWER_UNKNOWN)


GPU_QUERY = ("--query-gpu=name,memory.used,memory.total",
             "--format=csv,noheader,nounits")


def gpu_state(timeout: float = 2.0) -> str:
    """'<name>:<used>/<total>MiB' of the first GPU, or 'unavailable'.

    ``nvidia-smi`` is asked for one reading; a missing tool, a timeout and an
    unparsable answer all mean the same absence, never a guess.
    """
    executable = shutil.which("nvidia-smi")
    if not executable:
        return GPU_UNAVAILABLE
    try:
        result = subprocess.run(  # noqa: S603 - a fixed local query, no shell
            [executable, *GPU_QUERY],
            capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return GPU_UNAVAILABLE
    lines = (result.stdout or "").strip().splitlines()
    if not lines:
        return GPU_UNAVAILABLE
    parts = [part.strip() for part in lines[0].split(",")]
    if len(parts) != 3:
        return GPU_UNAVAILABLE
    name, used, total = parts
    try:
        used_mib = int(float(used))
        total_mib = int(float(total))
    except ValueError:
        return GPU_UNAVAILABLE
    return f"{name.replace(' ', '_')}:{used_mib}/{total_mib}MiB"


def _log_stream(log: Any) -> Any:
    """The open file behind a logger, or None when it writes nowhere."""
    for handler in list(getattr(log, "handlers", None) or ()):
        stream = getattr(handler, "stream", None)
        if stream is None or not hasattr(stream, "fileno"):
            continue
        try:
            stream.fileno()
        except (OSError, ValueError):
            continue
        return stream
    parent = getattr(log, "parent", None)
    if parent is not None:
        return _log_stream(parent)
    return None


def dump_stacks(log: Any) -> bool:
    """Append every thread's stack to the journal; a failure costs nothing.

    ``faulthandler`` writes into the log's own file, beside the stall line,
    so the waiting point of every thread reads in place. No file handler, a
    closed stream or a refusing dump answer False and leave the take alone.
    """
    try:
        import faulthandler
        stream = _log_stream(log)
        if stream is None:
            return False
        with contextlib.suppress(Exception):
            stream.flush()
        faulthandler.dump_traceback(file=stream, all_threads=True)
        with contextlib.suppress(Exception):
            stream.flush()
        return True
    except Exception:  # noqa: BLE001 - a dump never costs the dictation
        return False


class StallWatch:
    """One take from the stop to its ready text: a late take leaves a trace.

    ``state`` returns the snapshot for ``format_stall``; it is read only when
    the take is late, so a fast take pays nothing. The watch fires at most
    once per start, and neither a broken reader nor a refused dump raises.
    """

    def __init__(self, log: Any, state: Callable[[], Snapshot]) -> None:
        self._log = log
        self._state = state
        self._lock = threading.Lock()
        self._stop_ts: float | None = None
        self._fired = False

    def start(self, now: float | None = None) -> None:
        """The recording stopped: the clock starts here."""
        with self._lock:
            self._stop_ts = time.monotonic() if now is None else float(now)
            self._fired = False

    def elapsed(self, now: float | None = None) -> float:
        """Seconds since the stop; 0 when the watch was never started."""
        with self._lock:
            stop_ts = self._stop_ts
        if stop_ts is None:
            return 0.0
        end = time.monotonic() if now is None else float(now)
        return max(0.0, end - stop_ts)

    def stop(self, now: float | None = None) -> bool:
        """The text is ready: a late take writes the stall line and stacks."""
        with self._lock:
            stop_ts = self._stop_ts
            self._stop_ts = None
            if stop_ts is None or self._fired:
                return False
            end = time.monotonic() if now is None else float(now)
            if end - stop_ts <= STALL_THRESHOLD_S:
                return False
            self._fired = True
        try:
            snapshot = self._state()
        except Exception:  # noqa: BLE001 - a broken reader never costs the take
            snapshot = {}
        try:
            self._log.info(format_stall(snapshot))
        except Exception:  # noqa: BLE001 - the journal must not cost the text
            return True
        dump_stacks(self._log)
        return True
