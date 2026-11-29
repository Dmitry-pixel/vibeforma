"""The GigaAM dictation engine over a stand-in package module.

The package is vendored under app/ (card-398), but torch is not in this venv
and none may be installed: every test that loads substitutes
sys.modules["gigaam"] and sys.modules["gigaam.model"], and only the CUDA test
also substitutes torch. The pure decode tests hand the engine a fake model
directly.
"""
import os
import sys
import types
import wave

import pytest

np = pytest.importorskip("numpy")

import asr_gigaam  # noqa: E402 - imports numpy; skip the module first


class FakeLog:
    def __init__(self):
        self.lines = []

    def info(self, fmt, *args):
        self.lines.append(fmt % args if args else str(fmt))

    def debug(self, fmt, *args):
        self.lines.append(fmt % args if args else str(fmt))

    def warning(self, fmt, *args):
        self.lines.append(fmt % args if args else str(fmt))

    def exception(self, fmt, *args):
        self.lines.append(fmt % args if args else str(fmt))


class _Model:
    """The package's model: transcribe(path) answers the scripted heads."""

    def __init__(self, *results):
        self.results = list(results)
        self.paths = []

    def transcribe(self, path):
        self.paths.append(path)
        if not self.results:
            raise AssertionError("the fake model was asked once too often")
        return self.results.pop(0)


def _head(text):
    return types.SimpleNamespace(text=text)


def _two_heads(e2e, raw=None):
    """A v4_rnnt answer: the dict of both heads the package returns."""
    return {"e2e": _head(e2e), "raw": _head(raw if raw is not None else e2e)}


def _fake_gigaam(monkeypatch):
    """sys.modules stand-ins; returns (module, gigaam.model, calls, created)."""
    calls = []
    created = []

    def load_model(model_id, **kwargs):
        calls.append((model_id, kwargs))
        if load_model.fail:
            raise RuntimeError("checkpoint missing")
        model = _Model()
        created.append(model)
        return model

    load_model.fail = False
    gigaam = types.ModuleType("gigaam")
    gigaam.load_model = load_model
    model_mod = types.ModuleType("gigaam.model")
    model_mod.load_audio = lambda path: ("ffmpeg", path)  # the stand-in
    gigaam.model = model_mod
    monkeypatch.setitem(sys.modules, "gigaam", gigaam)
    monkeypatch.setitem(sys.modules, "gigaam.model", model_mod)
    return gigaam, model_mod, calls, created


def _engine(**cfg):
    base = {"language": "ru", "device": "cpu", "gigaam_model": "v4_rnnt",
            "hotwords": ""}
    base.update(cfg)
    return asr_gigaam.GigaAMEngine(base, FakeLog())


def _audio(seconds=1.0):
    return np.zeros((int(seconds * asr_gigaam.SAMPLE_RATE),),
                    dtype=np.float32)


# -- loading ---------------------------------------------------------------

def test_load_uses_cpu_and_disables_fp16(monkeypatch, tmp_path):
    monkeypatch.setattr(asr_gigaam, "MODELS_DIR", str(tmp_path))
    _gigaam, _model_mod, calls, created = _fake_gigaam(monkeypatch)
    eng = _engine()

    eng.load()

    (model_id, kwargs), = calls
    assert model_id == "v4_rnnt"
    assert kwargs["device"] == "cpu"
    assert kwargs["fp16_encoder"] is False
    # A first download goes into a staging folder beside the model folder and
    # moves into ``gigaam`` once the load returned (card-408).
    assert os.path.dirname(kwargs["download_root"]) == str(tmp_path)
    assert os.path.basename(kwargs["download_root"]).startswith("gigaam-")
    assert eng.model is created[0]


def test_load_on_cuda_enables_fp16(monkeypatch, tmp_path):
    monkeypatch.setattr(asr_gigaam, "MODELS_DIR", str(tmp_path))
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", torch)
    _gigaam, _model_mod, calls, _created = _fake_gigaam(monkeypatch)
    eng = _engine(device="cuda")

    eng.load()

    (_model_id, kwargs), = calls
    assert kwargs["device"] == "cuda"
    assert kwargs["fp16_encoder"] is True


def test_load_on_a_cpu_machine_never_asks_for_cuda(monkeypatch, tmp_path):
    # The config may name cuda while the machine has no torch at all:
    # the probe falls to cpu, it never raises and never blocks the load.
    monkeypatch.setattr(asr_gigaam, "MODELS_DIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", None)
    _gigaam, _model_mod, calls, _created = _fake_gigaam(monkeypatch)
    eng = _engine(device="cuda")

    eng.load()

    (_model_id, kwargs), = calls
    assert kwargs["device"] == "cpu"
    assert kwargs["fp16_encoder"] is False


def test_load_on_the_cpu_caps_torch_threads(monkeypatch, tmp_path):
    # A short take's windows leave a half-core-count pool synchronizing more
    # than computing; the cap is set before the model is built (card-429).
    monkeypatch.setattr(asr_gigaam, "MODELS_DIR", str(tmp_path))
    torch = types.ModuleType("torch")
    threads, interop = [], []
    torch.set_num_threads = threads.append
    torch.set_num_interop_threads = interop.append
    monkeypatch.setitem(sys.modules, "torch", torch)
    _gigaam, _model_mod, _calls, _created = _fake_gigaam(monkeypatch)
    eng = _engine()

    eng.load()

    assert threads == [asr_gigaam.CPU_THREADS]
    assert interop == [1]


def test_load_on_cuda_leaves_the_torch_pool_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(asr_gigaam, "MODELS_DIR", str(tmp_path))
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    threads, interop = [], []
    torch.set_num_threads = threads.append
    torch.set_num_interop_threads = interop.append
    monkeypatch.setitem(sys.modules, "torch", torch)
    _gigaam, _model_mod, _calls, _created = _fake_gigaam(monkeypatch)
    eng = _engine(device="cuda")

    eng.load()

    assert threads == []
    assert interop == []


def test_load_replaces_the_ffmpeg_reader(monkeypatch, tmp_path):
    monkeypatch.setattr(asr_gigaam, "MODELS_DIR", str(tmp_path))
    _gigaam, model_mod, _calls, _created = _fake_gigaam(monkeypatch)
    eng = _engine()

    eng.load()

    assert model_mod.load_audio is asr_gigaam.read_wav_16k


# -- the decode surface ----------------------------------------------------

def test_transcribe_writes_16k_mono_16bit_and_removes_the_file():
    checked = []

    class WaveCheckingModel:
        def __init__(self):
            self.paths = []

        def transcribe(self, path):
            self.paths.append(path)
            with wave.open(path, "rb") as handle:
                checked.append((handle.getnchannels(),
                                handle.getsampwidth(),
                                handle.getframerate(),
                                handle.getnframes()))
            return _two_heads("hello there")

    eng = _engine()
    eng.model = WaveCheckingModel()
    audio = np.linspace(-0.5, 0.5, asr_gigaam.SAMPLE_RATE,
                        dtype=np.float32)

    text = eng.transcribe(audio)

    assert text == "hello there"
    assert checked == [(1, 2, 16000, asr_gigaam.SAMPLE_RATE)]
    assert eng.model.paths
    for path in eng.model.paths:
        assert not os.path.isfile(path)


def test_heads_take_e2e():
    eng = _engine()
    eng.model = _Model(_two_heads("Privet, mir.", "privet mir"))

    assert eng.transcribe(_audio()) == "Privet, mir."


def test_single_head_result_is_accepted():
    eng = _engine()
    eng.model = _Model(_head("one head text"), "plain string answer")

    assert eng.transcribe(_audio()) == "one head text"
    assert eng.transcribe(_audio()) == "plain string answer"


def test_empty_audio_returns_empty_without_the_model():
    eng = _engine()
    eng.model = _Model()  # no scripted answer: one call would raise

    assert eng.transcribe(_audio(0.0)) == ""
    assert eng.model.paths == []
    assert eng.last_segments == []


def test_a_take_longer_than_30s_is_cut_into_windows():
    eng = _engine()
    eng.model = _Model(_two_heads("first part"), _two_heads("second part"))
    audio = _audio(31.0)

    text = eng.transcribe(audio)

    assert len(eng.model.paths) == 2
    assert text == "first part second part"


def test_foreign_language_is_refused_before_the_model():
    eng = _engine(language="de")  # model None too: the language check wins
    with pytest.raises(ValueError, match="de"):
        eng.transcribe(_audio())


def test_an_unloaded_engine_is_refused_with_a_named_error():
    eng = _engine()  # language ru, model never loaded
    with pytest.raises(RuntimeError, match="GigaAM is not loaded"):
        eng.transcribe(_audio())


# -- the readings the service depends on -----------------------------------

def test_final_pass_records_segments_and_timings():
    eng = _engine()
    eng.model = _Model(_two_heads("two words here"))

    text = eng.transcribe(_audio(2.0))

    assert text == "two words here"
    assert len(eng.last_segments) == 1
    assert eng.last_segments[0].start == 0.0
    assert eng.last_segments[0].end == pytest.approx(2.0)
    assert eng.last_segments[0].text == "two words here"
    assert eng.last_language_hint is None  # GigaAM has no language detection
    timings = eng.last_timings
    assert set(timings) == {"lock_wait_s", "decode_s", "language_s",
                            "first_segment_at", "segments", "chars"}
    assert timings["language_s"] == 0.0
    assert timings["segments"] == 1.0
    assert timings["chars"] == float(len("two words here"))
    assert timings["first_segment_at"] > 0.0


def test_partial_leaves_them_alone():
    eng = _engine()
    eng.model = _Model(_two_heads("preview"), _two_heads("final take"))
    eng.last_segments = ["keep"]
    eng.last_language_hint = {"keep": True}
    eng.last_timings = {"keep": 1.0}

    assert eng.transcribe(_audio(), partial=True) == "preview"
    assert eng.last_segments == ["keep"]
    assert eng.last_language_hint == {"keep": True}
    assert eng.last_timings == {"keep": 1.0}

    assert eng.transcribe(_audio()) == "final take"
    assert eng.last_segments != ["keep"]


def test_a_partial_yields_while_the_model_is_busy():
    # The preview is the HUD's luxury; a final is the take the person waits
    # for. A busy model drops the preview instead of queueing it (card-429).
    eng = _engine()
    model = _Model(_two_heads("final take"))
    eng.model = model
    eng._lock.acquire()
    try:
        assert eng.transcribe(_audio(), partial=True) == ""
        assert model.paths == []
    finally:
        eng._lock.release()
    assert eng.transcribe(_audio()) == "final take"


# -- the lock, the name, the switch ----------------------------------------

def test_model_busy_sees_a_held_lock():
    eng = _engine()
    assert eng.model_busy() is False       # no model is never busy
    eng.model = _Model()
    assert eng.model_busy() is False
    eng._lock.acquire()
    try:
        assert eng.model_busy() is True
    finally:
        eng._lock.release()
    assert eng.model_busy() is False


def test_reload_model_swaps_and_names_the_model(monkeypatch, tmp_path):
    monkeypatch.setattr(asr_gigaam, "MODELS_DIR", str(tmp_path))
    _gigaam, _model_mod, calls, created = _fake_gigaam(monkeypatch)
    eng = _engine()
    eng.load()

    assert eng.reload_model("v4_ctc") is True

    assert eng.model is created[-1]
    assert eng.cfg["gigaam_model"] == "v4_ctc"
    assert eng.model_name == "gigaam/v4_ctc"
    assert calls[-1][0] == "v4_ctc"
    assert calls[-1][1]["device"] == "cpu"


def test_reload_model_keeps_the_old_on_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(asr_gigaam, "MODELS_DIR", str(tmp_path))
    gigaam, _model_mod, _calls, created = _fake_gigaam(monkeypatch)
    eng = _engine()
    eng.load()
    gigaam.load_model.fail = True

    assert eng.reload_model("v4_ctc") is False
    assert eng.model is created[0]
    assert eng.cfg["gigaam_model"] == "v4_rnnt"

    assert eng.reload_model("v9_rnnt") is False   # not in the catalog
    assert eng.model is created[0]


def test_model_name_names_the_head():
    eng = _engine()
    assert eng.model_name == "gigaam/v4_rnnt"
