"""The GigaAM dictation engine over a stand-in package module.

The package is vendored under app/, but torch is not in this venv
and none may be installed: every test that loads substitutes
sys.modules["gigaam"] and sys.modules["gigaam.model"], and only the tests
that read the memory slot also substitute torch. The pure decode tests hand
the engine a fake model directly.

VAD is not under test here by default: an autouse fixture answers None, so
the take reaches the model unchanged; the VAD-focused tests patch the
method they exercise.
"""
import os
import sys
import types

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


@pytest.fixture(autouse=True)
def _no_vad(monkeypatch):
    """Keep the dictation tests on the model path, not on a real VAD."""
    monkeypatch.setattr(asr_gigaam.GigaAMEngine, "speech_intervals",
                        lambda self, audio, pad_s=0.2: None)


class _Model:
    """The package's model: transcribe(path, **kwargs) answers the scripted heads."""

    def __init__(self, *results):
        self.results = list(results)
        self.paths = []
        self.kwargs = []

    def transcribe(self, path, **kwargs):
        self.paths.append(path)
        self.kwargs.append(kwargs)
        if not self.results:
            raise AssertionError("the fake model was asked once too often")
        return self.results.pop(0)


class _AudioReadingModel(_Model):
    """A model that reads the swapped in-memory reader, like the package does."""

    def __init__(self, *results):
        super().__init__(*results)
        self.sizes = []

    def transcribe(self, path, **kwargs):
        self.sizes.append(int(asr_gigaam.read_memory_audio(path).shape[0]))
        return super().transcribe(path, **kwargs)


def _word(text, start, end):
    return types.SimpleNamespace(text=text, start=start, end=end)


def _head(text, words=None):
    return types.SimpleNamespace(text=text, words=words)


def _two_heads(e2e, raw=None, e2e_words=None, raw_words=None):
    """A v4_rnnt answer: the dict of both heads the package returns."""
    return {"e2e": _head(e2e, e2e_words),
            "raw": _head(raw if raw is not None else e2e, raw_words)}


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


def _fake_torch(monkeypatch):
    """torch is absent from the venv; the memory reader needs from_numpy only."""
    torch = types.ModuleType("torch")
    torch.from_numpy = lambda array: np.asarray(array)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


def _engine(**cfg):
    base = {"language": "ru", "device": "cpu", "gigaam_model": "v4_rnnt",
            "hotwords": ""}
    base.update(cfg)
    return asr_gigaam.GigaAMEngine(base, FakeLog())


def _audio(seconds=1.0):
    return np.zeros((int(seconds * asr_gigaam.SAMPLE_RATE),),
                    dtype=np.float32)


def _filled(seconds=1.0, value=0.1):
    return np.full((int(seconds * asr_gigaam.SAMPLE_RATE),), value,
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
    # moves into ``gigaam`` once the load returned.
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
    # than computing; the cap is set before the model is built.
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

    assert model_mod.load_audio is asr_gigaam.read_memory_audio


# -- the decode surface ----------------------------------------------------

def test_decode_reads_the_take_from_the_memory_slot(monkeypatch):
    # No temporary WAV ever reaches the disk: the package's reader answers
    # from the thread-local slot the engine fills right before the call.
    _fake_torch(monkeypatch)

    def _no_temp(*_args, **_kwargs):
        raise AssertionError("the decode must not create a temporary file")

    monkeypatch.setattr(asr_gigaam.tempfile, "mkstemp", _no_temp)
    eng = _engine()
    eng.model = _AudioReadingModel(_two_heads("hello there"))
    audio = np.linspace(-0.5, 0.5, asr_gigaam.SAMPLE_RATE, dtype=np.float32)

    text = eng.transcribe(audio)

    assert text == "hello there"
    assert eng.model.sizes == [asr_gigaam.SAMPLE_RATE]
    assert asr_gigaam._AUDIO.audio is None


def test_model_gets_word_timestamps_and_the_e2e_words():
    first = _word(" first", 0.2, 0.5)
    raw = _word(" raw", 0.0, 0.1)
    eng = _engine()
    eng.model = _Model(_two_heads("first", e2e_words=[first],
                                  raw_words=[raw]))

    text = eng.transcribe(_audio(1.0))

    assert text == "first"
    assert eng.model.kwargs[0]["word_timestamps"] is True
    # A plain checkpoint has no language_embedding: the keyword is absent.
    assert "language" not in eng.model.kwargs[0]
    words = eng.last_segments[0].words
    assert [(w.text, w.start, w.end, w.probability) for w in words] == [
        (" first", 0.2, 0.5, None)]


def test_words_of_the_second_window_are_shifted_by_thirty_seconds():
    first = _word(" first", 0.5, 1.0)
    second = _word(" second", 0.2, 0.6)
    eng = _engine()
    eng.model = _Model(
        _two_heads("first", e2e_words=[first]),
        _two_heads("second", e2e_words=[second]))

    text = eng.transcribe(_audio(31.0))

    assert text == "first second"
    assert len(eng.model.paths) == 2
    words = eng.last_segments[0].words
    assert [w.text for w in words] == [" first", " second"]
    assert words[0].start == pytest.approx(0.5)
    assert words[1].start == pytest.approx(30.2)
    assert words[1].end == pytest.approx(30.6)


def test_a_remainder_shorter_than_the_feature_window_does_not_lose_the_chunk():
    # 30 s of samples is not a whole number of 32 ms frames: a chunk cut at
    # the cap is 480256 samples, and the split leaves a 256-sample remainder.
    # torch.stft refuses a window that short (n_fft=320), and the error used
    # to abort the whole chunk — every earlier window with it. The remainder
    # holds no word, so it is dropped and the full window's text survives.
    eng = _engine()
    eng.model = _Model(_two_heads("first"))
    audio = _audio(30.0 + 256 / asr_gigaam.SAMPLE_RATE)

    text = eng.transcribe(audio)

    assert text == "first"
    assert len(eng.model.paths) == 1


def test_without_word_timestamps_no_words_are_taken():
    word = _word(" w", 0.0, 0.1)
    eng = _engine()
    eng.model = _Model(_head("plain", [word]))

    text, words = eng._decode(_audio(), "ru", word_timestamps=False)

    assert text == "plain"
    assert words == []
    assert eng.model.kwargs[0]["word_timestamps"] is False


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


def test_a_window_repeating_the_previous_one_is_dropped():
    eng = _engine()
    eng.model = _Model(_two_heads("same words"), _two_heads("same words"))

    text = eng.transcribe(_audio(31.0))

    assert text == "same words"
    assert len(eng.model.paths) == 2


def test_foreign_language_is_refused_before_the_model():
    eng = _engine(language="de")  # model None too: the language check wins
    with pytest.raises(ValueError) as caught:
        eng.transcribe(_audio())
    assert str(caught.value) == "gigaam v4_rnnt takes ru, en: de"


def test_an_unloaded_engine_is_refused_with_a_named_error():
    eng = _engine()  # language ru, model never loaded
    with pytest.raises(RuntimeError, match="GigaAM is not loaded"):
        eng.transcribe(_audio())


# -- VAD: silence cutting and the repeat filter ----------------------------

def test_vad_intervals_trim_the_take_before_the_model(monkeypatch):
    _fake_torch(monkeypatch)
    eng = _engine()
    eng.model = _AudioReadingModel(_two_heads("speech"))
    monkeypatch.setattr(eng, "speech_intervals",
                        lambda audio, pad_s=0.2: [(1000, 2000)])

    assert eng.transcribe(np.zeros(3000, dtype=np.float32)) == "speech"

    assert eng.model.sizes == [1000]


def test_no_speech_never_asks_the_model(monkeypatch):
    eng = _engine()
    eng.model = _Model()
    monkeypatch.setattr(eng, "speech_intervals",
                        lambda audio, pad_s=0.2: [])

    assert eng.transcribe(_audio(2.0)) == ""

    assert eng.model.paths == []
    assert eng.last_segments == []
    assert eng.last_timings["segments"] == 0.0
    assert eng.last_timings["chars"] == 0.0


def test_absent_vad_leaves_the_take_unchanged(monkeypatch):
    _fake_torch(monkeypatch)
    eng = _engine()
    eng.model = _AudioReadingModel(_two_heads("all of it"))
    monkeypatch.setattr(eng, "speech_intervals",
                        lambda audio, pad_s=0.2: None)

    assert eng.transcribe(np.zeros(3000, dtype=np.float32)) == "all of it"

    assert eng.model.sizes == [3000]


def test_the_loop_filter_folds_only_a_whole_repeated_ngram():
    eng = _engine()

    assert eng._collapse_loops("buy buy buy buy") == "buy"
    assert eng._collapse_loops(
        "hello there hello there hello there") == "hello there"
    assert eng._collapse_loops("one two three") == "one two three"
    assert eng._collapse_loops("yes yes no") == "yes yes no"


# -- native streaming of a live preview ------------------------------------

class _Streaming:
    instances = []

    def __init__(self, model, **kwargs):
        self.model = model
        self.kwargs = kwargs
        self.fed = []
        self.resets = 0
        _Streaming.instances.append(self)

    def reset_state(self):
        self.resets += 1

    def transcribe_partial(self, waveform, final=False):
        self.fed.append(int(waveform.shape[0]))
        return _head(f" part{len(self.fed)}")


def _streaming_engine(monkeypatch, streaming=_Streaming):
    _fake_torch(monkeypatch)
    gigaam = types.ModuleType("gigaam")
    gigaam.GigaAMStreaming = streaming
    eng = _engine()
    eng._gigaam = gigaam
    eng.model = _Model(_two_heads("final"))
    return eng


def test_streaming_feeds_only_the_new_samples(monkeypatch):
    _Streaming.instances.clear()
    eng = _streaming_engine(monkeypatch)
    base = _filled(0.1, 0.1)

    eng.transcribe(base, partial=True)
    stream = _Streaming.instances[-1]
    assert stream.fed == [base.shape[0]]
    assert stream.kwargs["word_timestamps"] is True

    grown = np.concatenate([base, _filled(0.05, 0.1)])
    eng.transcribe(grown, partial=True)
    assert stream.fed == [base.shape[0], int(0.05 * 16000)]


def test_streaming_resets_on_a_break_and_feeds_the_whole_snapshot(monkeypatch):
    _Streaming.instances.clear()
    eng = _streaming_engine(monkeypatch)
    base = _filled(0.1, 0.1)
    eng.transcribe(base, partial=True)
    stream = _Streaming.instances[-1]

    broken = _filled(0.1, 0.7)
    eng.transcribe(broken, partial=True)

    assert stream.resets == 1
    assert stream.fed == [base.shape[0], broken.shape[0]]
    assert _Streaming.instances == [stream]


def test_streaming_session_is_dropped_after_the_final_pass(monkeypatch):
    _Streaming.instances.clear()
    eng = _streaming_engine(monkeypatch)

    eng.transcribe(_filled(0.1, 0.1), partial=True)
    assert eng._stream is not None
    assert eng.transcribe(_audio(1.0)) == "final"
    assert eng._stream is None


def test_streaming_is_dropped_on_unload_and_model_switch(monkeypatch):
    _Streaming.instances.clear()
    eng = _streaming_engine(monkeypatch)

    eng.transcribe(_filled(0.1, 0.1), partial=True)
    eng.unload()
    assert eng._stream is None


def test_streaming_fallback_warns_once_and_keeps_dictation(monkeypatch):
    class _BrokenStreaming:
        def __init__(self, *_args, **_kwargs):
            raise ValueError("Streaming requires Conv1d subsampling.")

    eng = _streaming_engine(monkeypatch, streaming=_BrokenStreaming)
    eng.model = _Model(_two_heads("one"), _two_heads("two"))

    assert eng.transcribe(_filled(0.1, 0.1), partial=True) == "one"
    assert eng.transcribe(_filled(0.1, 0.1), partial=True) == "two"

    warnings = [line for line in eng.log.lines
                if "streaming is unavailable" in line]
    assert len(warnings) == 1
    assert eng._stream_broken is True


def test_streaming_text_is_bounded_to_a_short_tail(monkeypatch):
    class _LongStreaming(_Streaming):
        def transcribe_partial(self, waveform, final=False):
            self.fed.append(int(waveform.shape[0]))
            return _head(" ".join(["word"] * 200))

    _Streaming.instances.clear()
    eng = _streaming_engine(monkeypatch, streaming=_LongStreaming)

    text = eng.transcribe(_filled(0.1, 0.1), partial=True)

    assert len(text) <= asr_gigaam.STREAM_TAIL_CHARS


# -- batched file inference ------------------------------------------------

def test_transcribe_batch_uses_one_forward_and_returns_words(monkeypatch):
    _fake_torch(monkeypatch)

    class _Dataset:
        @staticmethod
        def collate(wavs):
            lengths = np.asarray([len(wav) for wav in wavs])
            batch = np.zeros((len(wavs), int(max(lengths))), dtype=np.float32)
            for index, wav in enumerate(wavs):
                batch[index, :len(wav)] = wav
            return batch, lengths

    utils = types.ModuleType("gigaam.utils")
    utils.AudioDataset = _Dataset
    gigaam = types.ModuleType("gigaam")
    gigaam.utils = utils
    monkeypatch.setitem(sys.modules, "gigaam", gigaam)
    monkeypatch.setitem(sys.modules, "gigaam.utils", utils)

    class _BatchModel:
        language_embedding = None

        def __init__(self):
            self.forwards = []

        def parameters(self):
            return iter(())

        def forward(self, batch, lengths, language=None):
            self.forwards.append((len(batch), language))
            return batch, lengths

        def _decode(self, _encoded, _encoded_lengths, _lengths,
                    word_timestamps):
            assert word_timestamps is True
            return {"e2e": [("one", [_word(" one", 0.1, 0.2)]),
                            ("two", [_word(" two", 0.3, 0.4)])]}

    eng = _engine()
    eng.model = _BatchModel()

    results = eng.transcribe_batch([_audio(0.1), _audio(0.2)],
                                   language="ru")

    assert eng.model.forwards == [(2, "ru")]
    assert [text for text, _words in results] == ["one", "two"]
    assert results[0][1][0].text == " one"
    assert results[0][1][0].start == pytest.approx(0.1)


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
    # for. A busy model drops the preview instead of queueing it.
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


# -- the third checkpoint and its own language set -------------------------

def test_multilingual_checkpoint_is_in_the_catalog():
    assert "multilingual_v2_rnnt" in asr_gigaam.MODELS
    assert len(asr_gigaam.languages_for("multilingual_v2_rnnt")) == 21
    assert "kk" in asr_gigaam.languages_for("multilingual_v2_rnnt")
    assert asr_gigaam.languages_for("v4_ctc") == ("ru", "en")


def test_multilingual_transcribe_passes_the_language_to_the_model():
    class LanguageModel:
        """A language-conditioned dual-head model."""

        language_embedding = object()

        def __init__(self):
            self.calls = []

        def transcribe(self, path, **kwargs):
            self.calls.append(kwargs.get("language"))
            return _head("hello")

    eng = _engine(gigaam_model="multilingual_v2_rnnt", language="kk")
    eng.model = LanguageModel()

    assert eng.transcribe(_audio()) == "hello"
    assert eng.model.calls == ["kk"]


def test_multilingual_accepts_every_tag():
    accepted = asr_gigaam.languages_for("multilingual_v2_rnnt")
    assert len(accepted) == 21
    for tag in accepted:
        eng = _engine(gigaam_model="multilingual_v2_rnnt", language=tag)
        eng.model = _Model(_head("ok"))
        assert eng.transcribe(_audio()) == "ok"


def test_multilingual_foreign_language_names_checkpoint_and_set():
    eng = _engine(gigaam_model="multilingual_v2_rnnt", language="sv")
    with pytest.raises(ValueError) as caught:
        eng.transcribe(_audio())

    message = str(caught.value)
    assert "multilingual_v2_rnnt" in message
    assert "sv" in message
    assert "kk" in message


def test_v4_ctc_is_called_without_a_language():
    class PlainModel:
        """GigaAMASR: transcribe takes no language keyword."""

        def __init__(self):
            self.calls = 0

        def transcribe(self, path, **kwargs):
            assert "language" not in kwargs
            self.calls += 1
            return _head("plain")

    eng = _engine(gigaam_model="v4_ctc", language="ru")
    eng.model = PlainModel()

    assert eng.transcribe(_audio()) == "plain"
    assert eng.model.calls == 1


def test_multilingual_weights_need_both_tokenizers(tmp_path):
    (tmp_path / "multilingual_v2_rnnt.ckpt").write_bytes(b"weights")
    assert asr_gigaam._weights_ready(
        str(tmp_path), "multilingual_v2_rnnt") is False
    (tmp_path / "multilingual_v2_rnnt_raw_tokenizer.model").write_bytes(b"t")
    assert asr_gigaam._weights_ready(
        str(tmp_path), "multilingual_v2_rnnt") is False
    (tmp_path / "multilingual_v2_rnnt_e2e_tokenizer.model").write_bytes(b"t")
    assert asr_gigaam._weights_ready(
        str(tmp_path), "multilingual_v2_rnnt") is True
    # v4_ctc ships one head and needs no tokenizer beside the .ckpt.
    (tmp_path / "v4_ctc.ckpt").write_bytes(b"weights")
    assert asr_gigaam._weights_ready(str(tmp_path), "v4_ctc") is True


def test_multilingual_partial_drop_removes_every_checkpoint_file(tmp_path):
    for name in asr_gigaam.weight_files("multilingual_v2_rnnt"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "v4_ctc.ckpt").write_bytes(b"another checkpoint")
    log = FakeLog()

    asr_gigaam._drop_partial(str(tmp_path), "multilingual_v2_rnnt", log)

    assert not any((tmp_path / name).exists()
                   for name in asr_gigaam.weight_files(
                       "multilingual_v2_rnnt"))
    assert (tmp_path / "v4_ctc.ckpt").exists()
    assert log.lines == []
