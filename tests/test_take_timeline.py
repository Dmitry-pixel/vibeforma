"""The take timeline: one line per dictation naming where its seconds went.

The formatter, the stall line, the counting HUD caption and the worker's own
line are read here without Tk and without an engine: the shape is the card's
proof, the numbers of a real take are the journal's.
"""
from __future__ import annotations

import logging
import sys
import time
import types
from pathlib import Path

import hud
import numpy as np
import pytest
import timeline
from vibeforma import STATE_IDLE, STATE_PROCESSING, STATE_RECORDING
from vibeforma.service import Service, _tail_voiced_s

KEYS = (
    "record", "tail", "chunks", "chunk_wait", "lock_wait", "first_segment",
    "decode", "language", "post", "stop_to_ready", "rtf", "cpu", "passes",
    "tail_voiced", "model", "device", "dump",
)
STALL_KEYS = ("chunks_queued", "model_lock", "power", "gpu")
TIMELINE_PREFIX = "Take timeline: "
STALL_PREFIX = "Take stall: "
SR = 16000


def _sample(**over):
    fields = dict(
        record_s=38.0, tail_s=2.4, chunks=2, chunk_wait_s=0.0,
        lock_wait_s=19.8, first_segment_s=27.6, decode_s=27.51,
        language_s=0.38, post_s=0.05, stop_to_ready_s=47.74, cpu_s=4.1,
        passes=[("chunk", 2, 24, 11.2), ("chunk", 1, 12, 18.0),
                ("tail", 1, 12, 27.51)],
        tail_voiced_s=0.0, model="large-v3-turbo", device="cuda",
    )
    fields.update(over)
    return timeline.TakeTimeline(**fields)


def _values(line):
    """One line as key -> value, keeping the pair order for the order test."""
    assert "\n" not in line
    assert line.startswith(TIMELINE_PREFIX)
    pairs = []
    for token in line[len(TIMELINE_PREFIX):].split(" "):
        assert "=" in token
        pairs.append(tuple(token.split("=", 1)))
    return pairs


def _seconds(value):
    assert value.endswith("s"), value
    return float(value[:-1])


def test_the_line_carries_every_stage_in_the_card_order():
    pairs = _values(timeline.format_timeline(_sample()))
    assert [key for key, _ in pairs] == list(KEYS)


def test_the_readings_keep_their_units_and_their_names():
    values = dict(_values(timeline.format_timeline(_sample())))
    assert _seconds(values["record"]) == 38.0
    assert _seconds(values["tail"]) == 2.4
    assert values["chunks"] == "2"
    assert _seconds(values["chunk_wait"]) == 0.0
    assert _seconds(values["lock_wait"]) == 19.8
    assert _seconds(values["first_segment"]) == 27.6
    assert _seconds(values["decode"]) == 27.51
    assert _seconds(values["language"]) == 0.38
    assert _seconds(values["post"]) == 0.05
    assert _seconds(values["stop_to_ready"]) == 47.74
    assert values["rtf"] == f"{27.51 / 2.4:.2f}"
    assert _seconds(values["cpu"]) == 4.1
    assert _seconds(values["tail_voiced"]) == 0.0
    assert values["model"] == "large-v3-turbo"
    assert values["device"] == "cuda"


def test_passes_keep_the_take_order_with_their_own_numbers():
    values = dict(_values(timeline.format_timeline(_sample())))
    groups = values["passes"].split(",")
    assert len(groups) == 3
    names = []
    for group in groups:
        name, segments, chars, seconds = group.split(":")
        names.append(name)
        int(segments)
        int(chars)
        float(seconds)
    assert names == ["chunk", "chunk", "tail"]


def test_a_missing_reading_stays_a_dash_never_a_zero():
    values = dict(_values(timeline.format_timeline(_sample(
        tail_s=0.0, decode_s=0.0, first_segment_s=None, tail_voiced_s=None,
        chunks=0, passes=[]))))
    assert values["rtf"] == "-"
    assert values["first_segment"] == "-"
    assert values["tail_voiced"] == "-"
    assert values["passes"] == "-"


def test_the_dump_flag_follows_the_fifteen_second_threshold():
    assert timeline.STALL_THRESHOLD_S == 15.0
    slow = dict(_values(timeline.format_timeline(_sample())))
    assert slow["dump"] == "1"
    fast = dict(_values(timeline.format_timeline(_sample(
        decode_s=2.0, lock_wait_s=0.0, first_segment_s=2.1,
        stop_to_ready_s=3.1, cpu_s=2.2))))
    assert fast["dump"] == "0"


def test_the_stall_line_names_the_state_snapshot():
    line = timeline.format_stall({
        "chunks_queued": 3,
        "model_lock": "busy",
        "power": "battery",
        "gpu": "NVIDIA GeForce RTX 4070 Laptop GPU:2345/8188MiB",
    })
    assert "\n" not in line
    assert line.startswith(STALL_PREFIX)
    values = dict(token.split("=", 1)
                  for token in line[len(STALL_PREFIX):].split(" "))
    assert values["chunks_queued"] == "3"
    assert values["model_lock"] == "busy"
    assert values["power"] == "battery"
    assert values["gpu"].startswith("NVIDIA_GeForce_RTX_4070_Laptop_GPU:")
    assert values["gpu"].endswith("/8188MiB")


def test_an_empty_stall_snapshot_still_names_every_key():
    line = timeline.format_stall({})
    assert line.startswith(STALL_PREFIX)
    for key in STALL_KEYS:
        assert key + "=" in line


def test_the_stall_watch_fires_once_and_a_refused_dump_never_raises():
    log = _RecordingLog()
    snapshot = {"chunks_queued": 1, "model_lock": "busy", "power": "ac",
                "gpu": "unavailable"}
    watch = timeline.StallWatch(log, lambda: snapshot)
    watch.start(100.0)
    assert watch.stop(110.0) is False            # under the threshold
    watch.start(200.0)
    assert watch.stop(216.0) is True             # late: line and stacks
    assert watch.stop(230.0) is False            # once per take
    stalls = [line for line in log.lines if line.startswith(STALL_PREFIX)]
    assert len(stalls) == 1
    assert "model_lock=busy" in stalls[0]
    assert "power=ac" in stalls[0]


def test_a_broken_state_reader_never_costs_the_stall_line():
    log = _RecordingLog()

    def state():
        raise RuntimeError("no snapshot")

    watch = timeline.StallWatch(log, state)
    watch.start(10.0)
    assert watch.stop(30.0) is True
    assert log.lines[-1].startswith(STALL_PREFIX)


def test_dump_stacks_reaches_the_journal_file(tmp_path):
    logger = logging.getLogger("take-timeline-stacks")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    path = tmp_path / "service.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    logger.addHandler(handler)
    try:
        assert timeline.dump_stacks(logger) is True
        handler.flush()
        text = path.read_text(encoding="utf-8")
    finally:
        handler.close()
        logger.removeHandler(handler)
    assert "thread" in text.lower()


def _translator(strings):
    def tr(key, **kw):
        text = strings.get(key, key)
        return text.format(**kw) if kw else text
    return tr


def test_the_hud_caption_counts_seconds_once_the_number_reaches_the_cap():
    assert hud.PROG_CAP == 96.0
    strings = {"hud.recognizing": "RECOGNIZING",
               "hud.recognizing_over": "RECOGNIZING {seconds} s"}
    tr = _translator(strings)
    assert hud.recognizing_label(0.2, tr) == strings["hud.recognizing"]
    late = hud.recognizing_label(60.0, tr)
    assert "60" in late
    assert "{" not in late
    assert hud.recognizing_label(59.0, tr) != late


def test_the_progress_paint_uses_the_counting_caption():
    source = Path(hud.__file__).read_text(encoding="utf-8")
    body = source[source.index("def _paint_progress"):
                  source.index("def _tick_progress")]
    assert "recognizing_label" in body


class _RecordingLog:
    def __init__(self):
        self.lines = []

    def info(self, fmt, *args):
        self.lines.append(fmt % args if args else str(fmt))

    def warning(self, fmt, *args):
        self.lines.append(fmt % args if args else str(fmt))

    def debug(self, fmt, *args):
        self.lines.append(fmt % args if args else str(fmt))

    def exception(self, fmt, *args):
        self.lines.append(fmt % args if args else str(fmt))


class _TailRecorder:
    def had_speech(self):
        return True


class _FakeAsr:
    """One final pass: the phrase comes back, the readings are plausible."""

    def __init__(self, text="the secret phrase"):
        self.text = text
        self.model_name = "large-v3-turbo"
        self.last_segments = []
        self.last_language_hint = None
        self.last_timings = {}

    def transcribe(self, samples, verbose=True, *, partial=False):
        self.last_timings = {
            "lock_wait_s": 0.5,
            "decode_s": 1.5,
            "language_s": 0.1,
            "first_segment_at": time.monotonic(),
            "segments": 1.0,
            "chars": float(len(self.text)),
        }
        return self.text


def _service():
    cfg = {
        "locale": "en",
        "dictionary": [],
        "hud_privacy": False,
        "notify_text": False,
        "history": False,
        "continuous": True,
        "device": "cuda",
    }
    svc = Service(cfg, _RecordingLog())
    svc.stats = None
    return svc


def _fake_insert(monkeypatch):
    calls = []
    fake = types.ModuleType("insert")
    fake.RESULT_COPIED = "copied"
    fake.RESULT_CANCELLED = "cancelled"
    fake.get_foreground_hwnd = lambda: 0
    fake.insert_text = lambda text, **kwargs: calls.append(text) or "inserted"
    monkeypatch.setitem(sys.modules, "insert", fake)
    return calls


def test_one_timeline_line_per_dictation_without_the_phrase(monkeypatch):
    svc = _service()
    svc.asr = _FakeAsr("the secret phrase")
    svc.state = STATE_PROCESSING
    inserts = _fake_insert(monkeypatch)

    svc._transcribe_worker(np.zeros(SR // 10, dtype=np.float32),
                           _TailRecorder())

    assert inserts == ["the secret phrase"]
    lines = svc.log.lines
    timelines = [line for line in lines if line.startswith(TIMELINE_PREFIX)]
    assert len(timelines) == 1
    assert "the secret phrase" not in "\n".join(lines)
    values = dict(token.split("=", 1)
                  for token in timelines[0][len(TIMELINE_PREFIX):].split(" "))
    assert _seconds(values["lock_wait"]) == 0.5
    assert _seconds(values["decode"]) == 1.5
    assert values["tail_voiced"] == "-"          # no VAD in this service
    assert values["model"] == "large-v3-turbo"
    assert values["device"] == "cuda"
    assert values["passes"].startswith("tail:0:")
    assert svc.live["state"] == STATE_IDLE


class _ChunkAsr:
    """Every call is one final pass; the chunk passes run on their worker."""

    def __init__(self, texts):
        self.texts = list(texts)
        self.model_name = "large-v3-turbo"
        self.last_segments = []
        self.last_language_hint = None
        self.last_timings = {}

    def transcribe(self, samples, verbose=True, *, partial=False):
        text = self.texts.pop(0) if self.texts else ""
        self.last_timings = {
            "lock_wait_s": 0.0, "decode_s": 0.2, "language_s": 0.0,
            "first_segment_at": time.monotonic(), "segments": 1.0,
            "chars": float(len(text)),
        }
        return text


def test_a_chunked_take_lists_every_final_pass_with_the_tail_last(monkeypatch):
    svc = _service()
    svc.asr = _ChunkAsr(["first piece", "second piece", "the tail"])
    svc.state = STATE_RECORDING
    inserts = _fake_insert(monkeypatch)

    assert svc._on_audio_chunk(np.full(SR, 0.1, dtype=np.float32))
    assert svc._on_audio_chunk(np.full(SR, 0.1, dtype=np.float32))
    worker = svc._finish_chunks()
    svc.state = STATE_PROCESSING

    svc._transcribe_worker(np.zeros(SR // 2, dtype=np.float32),
                           _TailRecorder(), worker)

    timelines = [line for line in svc.log.lines
                 if line.startswith(TIMELINE_PREFIX)]
    assert len(timelines) == 1
    values = dict(token.split("=", 1)
                  for token in timelines[0][len(TIMELINE_PREFIX):].split(" "))
    names = [group.split(":")[0] for group in values["passes"].split(",")]
    assert names == ["chunk", "chunk", "tail"]
    assert values["chunks"] == "2"
    assert _seconds(values["first_segment"]) >= 0.0
    assert inserts == ["first piece second piece the tail"]


def test_a_take_without_a_final_pass_leaves_no_timeline_line():
    svc = _service()
    svc.asr = _FakeAsr("unused")

    svc._transcribe_worker(None, _TailRecorder())

    assert not [line for line in svc.log.lines
                if line.startswith(TIMELINE_PREFIX)]


class _Vad:
    def __init__(self, prob):
        self.prob = prob
        self.calls = 0

    def __call__(self, window, num_samples=0):
        self.calls += 1
        return [self.prob]


def test_tail_voiced_counts_only_the_speech_frames():
    pytest.importorskip("audio")
    vad = _Vad(0.9)
    seconds = _tail_voiced_s(np.zeros(512 * 4, dtype=np.float32), vad)
    assert vad.calls == 4
    assert seconds == pytest.approx(4 * 512 / SR)


def test_tail_voiced_reads_no_vad_as_no_reading():
    assert _tail_voiced_s(np.zeros(512 * 4, dtype=np.float32), None) is None

    class _Broken:
        def __call__(self, window, num_samples=0):
            raise RuntimeError("vad failed")

    assert _tail_voiced_s(np.zeros(512 * 4, dtype=np.float32), _Broken()) is None
