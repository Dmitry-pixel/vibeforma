"""Recording cues: a real WAV through the output device, Beep as the fallback."""
import sys
import threading
import time
import wave

import pytest

from vibeforma import util


class _TakeLog:
    """A logger stand-in that keeps the take's warning lines for assertions."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def info(self, fmt: str, *args: object) -> None:
        pass

    def debug(self, fmt: str, *args: object) -> None:
        pass

    def warning(self, fmt: str, *args: object) -> None:
        self.warnings.append(fmt % args if args else fmt)

    def exception(self, fmt: str, *args: object) -> None:
        self.warnings.append(fmt % args if args else fmt)


def _take_recorder(log, on_chunk=None, **cfg_over):
    """A Recorder that never opened a device, for the buffer-only paths."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("sounddevice")
    audio = pytest.importorskip("audio")
    cfg = {"continuous": True, "max_record_s": 120, "silence_ms": 2000,
           "auto_stop": True}
    cfg.update(cfg_over)
    return audio, audio.Recorder(
        cfg, log,
        lambda _window, num_samples=0: np.zeros(1, dtype=np.float32),
        lambda _reason: None, on_chunk=on_chunk)


# -- the take buffer: a chunk rejected during stop() reaches the result ----
def test_a_chunk_rejected_mid_stop_lands_in_the_final_buffer():
    """The card-354 F1 race, judged by its outcome: the receiver blocks for
    3 s and then rejects the chunk, and stop() arrives while the handoff is
    still open. The monitor join alone is 2 s, so the piece is returned by
    stop() only because stop() waits the handoff out and drains it from the
    live buffer: the rejected speech must be in the final audio, not parked
    in an internal list nobody reads."""
    np = pytest.importorskip("numpy")
    log = _TakeLog()
    entered = threading.Event()
    release = threading.Event()
    delivered = []

    def slow_reject(chunk):
        delivered.append(chunk)
        entered.set()
        release.wait(10.0)     # the receiver sits on the chunk for 3 s
        return False

    audio, rec = _take_recorder(log, slow_reject)
    frame = audio.FRAME
    rec._frames = [np.full(frame, 0.5, dtype=np.float32) for _ in range(40)]
    rec._chunk_samples = 40 * frame
    rec._voice_end = 40 * frame
    rec._voiced_samples = 40 * frame
    rec._take_frames = []

    handoff = threading.Thread(target=lambda: rec._flush_chunk(40 * frame, 0),
                               daemon=True)
    handoff.start()
    assert entered.wait(5.0), "the chunk was never handed off"
    threading.Timer(3.0, release.set).start()   # past stop()'s 2 s join

    buf = rec.stop()

    assert buf is not None
    assert len(delivered) == 1 and len(delivered[0]) == 40 * frame
    # The whole rejected piece is in the audio stop() returned.
    assert int(np.count_nonzero(buf >= 0.4)) == 40 * frame
    assert rec._take_frames == []               # no dead parking channel
    assert log.warnings == []                   # nothing was lost, nothing claimed
    handoff.join(5.0)
    assert not handoff.is_alive()


def test_stop_gives_up_a_receiver_past_the_wait_and_says_lost(monkeypatch):
    """When the settle window runs out with the handoff still open, stop()
    must return on time (bounded by the wait, not by the hung receiver) and
    the eventual rejection must be logged as lost. An honest loss at the
    limit is the accepted fallback; claiming the chunk was kept is not
    (card-354 F1)."""
    np = pytest.importorskip("numpy")
    log = _TakeLog()
    entered = threading.Event()
    release = threading.Event()

    def hung_reject(chunk):
        entered.set()
        release.wait(30.0)
        return False

    audio, rec = _take_recorder(log, hung_reject)
    monkeypatch.setattr(audio, "CHUNK_HANDOFF_WAIT_S", 0.3)
    frame = audio.FRAME
    rec._frames = [np.full(frame, 0.5, dtype=np.float32) for _ in range(10)]
    rec._chunk_samples = 10 * frame
    rec._voice_end = 10 * frame
    rec._voiced_samples = 10 * frame
    rec._take_frames = []

    handoff = threading.Thread(target=lambda: rec._flush_chunk(10 * frame, 0),
                               daemon=True)
    handoff.start()
    assert entered.wait(5.0), "the chunk was never handed off"

    started = time.perf_counter()
    buf = rec.stop()
    elapsed = time.perf_counter() - started
    assert elapsed < 1.5                        # bounded by the wait, not the hang
    assert buf is None                          # the take held nothing else

    release.set()                               # the receiver answers too late
    handoff.join(5.0)
    assert not handoff.is_alive()
    assert rec._take_frames == []               # nothing parked in a dead list
    assert any("Continuous chunk lost" in w for w in log.warnings)
    assert not any("kept for the final pass" in w for w in log.warnings)


def test_an_instant_reject_still_returns_to_the_live_buffer():
    """Without the drain race a rejected chunk is handed back to the live
    buffer unchanged, so it is cut again on the next pass (the F1 branch must
    not run when the take is still open)."""
    np = pytest.importorskip("numpy")
    log = _TakeLog()
    audio, rec = _take_recorder(log, lambda chunk: False)
    frame = audio.FRAME
    rec._frames = [np.full(frame, 0.5, dtype=np.float32) for _ in range(5)]
    rec._chunk_samples = 5 * frame
    rec._voice_end = 5 * frame
    rec._voiced_samples = 5 * frame

    rec._flush_chunk(5 * frame, 0)

    assert len(rec._frames) == 5               # handed back to the live buffer
    assert rec._take_frames == []              # never reaches the F1 branch
    assert log.warnings == []


# -- the config limits: a string must not break the auto-stop (F5) ---------
def test_numeric_string_take_limits_are_coerced():
    """A number written as a string in a hand-edited config.json is compared
    as a number, so the length limit still closes the take (card-354 F5)."""
    log = _TakeLog()
    stops: list[str] = []
    audio, rec = _take_recorder(log, None, continuous=False,
                                max_record_s="3")
    rec.on_auto_stop = stops.append
    rec._source = "microphone"
    rec._continuous = False
    rec._t_start = time.monotonic() - 5.0   # 5 s past a 3 s limit

    rec._check_timeouts()

    assert stops == ["limit"]


def test_non_numeric_take_limits_fall_back_to_the_defaults():
    """A non-number where a limit belongs must not raise inside the monitor
    (which would silently disable the auto-stop and fill the log with
    tracebacks); it falls back to the default and still closes the take
    (card-354 F5)."""
    log = _TakeLog()
    stops: list[str] = []
    audio, rec = _take_recorder(log, None, continuous=False,
                                max_record_s="x", silence_ms="y")
    rec.on_auto_stop = stops.append
    rec._source = "microphone"
    rec._continuous = False
    rec._t_start = time.monotonic() - 200.0   # past the 120 s default

    rec._check_timeouts()

    assert stops == ["limit"]

    # The silence limit takes the same route: a non-number falls back to the
    # 2000 ms default and a long pause closes a continuous take.
    quiet: list[str] = []
    _audio, rec2 = _take_recorder(log, None, continuous=True,
                                 max_record_s="x", silence_ms="y")
    rec2.on_auto_stop = quiet.append
    rec2._source = "microphone"
    rec2._continuous = True
    rec2._t_start = time.monotonic() - 10.0
    rec2._has_speech = True
    rec2._t_last_voice = time.monotonic() - 5.0   # 5 s quiet > 2000 ms default

    rec2._check_timeouts()

    assert quiet == ["silence"]


# -- live publication for the HUD speech dot (card-383, audit F6) ---------
def test_the_take_publishes_level_and_vad_and_stop_clears_them():
    """The HUD dot reads live["vad"]: _ingest publishes both values every
    frame, and stop() leaves no stale probability lit after the take."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("sounddevice")
    audio = pytest.importorskip("audio")
    log = _TakeLog()
    live = {"level": 0.0, "vad": 0.0}
    prob = [0.8]
    frame = audio.FRAME
    rec = audio.Recorder(
        {"continuous": True, "silence_ms": 2000}, log,
        lambda _window, num_samples=0: np.array(prob, dtype=np.float32),
        lambda _reason: None, live_state=live)
    rec._t_start = time.monotonic()
    rec._source = "microphone"

    rec._ingest(np.full(frame, 0.25, dtype=np.float32))
    assert live["vad"] == pytest.approx(0.8)
    assert live["level"] == pytest.approx(0.25)

    prob[0] = 0.1
    rec._ingest(np.full(frame, 0.01, dtype=np.float32))
    assert live["vad"] < 0.5

    buf = rec.stop()

    assert buf is not None
    assert live["level"] == 0.0
    assert live["vad"] == 0.0


class _FakeWinsound:
    """Stands in for the winsound module; records what was played."""

    SND_FILENAME = 0x00020000
    SND_ASYNC = 0x0001
    SND_NODEFAULT = 0x0002

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.played: list[tuple[str, int]] = []
        self.beeps: list[tuple[int, int]] = []

    def PlaySound(self, path: str, flags: int) -> None:
        if self.fail:
            raise RuntimeError("no output device")
        self.played.append((path, flags))

    def Beep(self, freq: int, dur_ms: int) -> None:
        self.beeps.append((freq, dur_ms))


class _InlineThread:
    """Runs the target at start(), so a threaded cue is testable."""

    def __init__(self, target, daemon=None) -> None:
        self.target = target

    def start(self) -> None:
        self.target()


@pytest.fixture
def fake_winsound(monkeypatch, tmp_path):
    fake = _FakeWinsound()
    monkeypatch.setitem(sys.modules, "winsound", fake)
    monkeypatch.setattr(util.tempfile, "gettempdir", lambda: str(tmp_path))
    return fake


def _drain() -> None:
    """Wait until the player thread has played everything it was given."""
    util._CUE_QUEUE.join()


def test_the_start_cue_plays_a_two_note_wav(fake_winsound):
    util.cue("start")
    _drain()

    assert len(fake_winsound.played) == 1
    path, flags = fake_winsound.played[0]
    assert flags & fake_winsound.SND_FILENAME
    assert flags & fake_winsound.SND_NODEFAULT
    # Synchronous on the player thread: the call returns after the tone has
    # been rendered, so a device reset is a logged failure, not silence.
    assert not flags & fake_winsound.SND_ASYNC
    with wave.open(path, "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == util._CUE_RATE
        note = int(util._CUE_RATE * util._CUE_NOTE_MS / 1000)
        assert wav.getnframes() == 2 * note


def test_the_stop_cue_is_a_different_file(fake_winsound):
    util.cue("start")
    util.cue("stop")
    _drain()

    start_path = fake_winsound.played[0][0]
    stop_path = fake_winsound.played[1][0]
    assert start_path != stop_path
    assert "start" in start_path
    assert "stop" in stop_path


def test_a_failing_playback_falls_back_to_the_pc_speaker(monkeypatch, tmp_path):
    fake = _FakeWinsound(fail=True)
    monkeypatch.setitem(sys.modules, "winsound", fake)
    monkeypatch.setattr(util.tempfile, "gettempdir", lambda: str(tmp_path))
    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(util, "beep", lambda freq, dur: calls.append((freq, dur)))

    util._play_cue("stop")

    assert calls == [(900, 120)]


def test_an_unknown_cue_is_a_programming_error(fake_winsound):
    with pytest.raises(ValueError):
        util.cue("pause")
    assert fake_winsound.played == []


def test_the_caller_never_waits_for_the_sound(fake_winsound, monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow(kind: str) -> None:
        started.set()
        release.wait(2.0)

    monkeypatch.setattr(util, "_play_cue", slow)
    question = time.perf_counter()
    util.cue("start")
    asked = time.perf_counter() - question
    assert started.wait(2.0)
    release.set()
    _drain()
    # The hotkey thread hands the cue over; the player waits on the device.
    assert asked < 0.2


def test_beep_plays_a_wav_instead_of_the_pc_speaker(fake_winsound, monkeypatch):
    monkeypatch.setattr(util.threading, "Thread", _InlineThread)

    util.beep(440, 50)

    assert fake_winsound.beeps == []
    path, flags = fake_winsound.played[-1]
    assert "beep-440" in path
    assert flags & fake_winsound.SND_FILENAME
