"""The engine choice on the live service (card-385).

Whisper stays on self.asr for files, the HTTP API and the model manager;
dictation follows self.dictation_asr. A switch that cannot load returns the
person to Whisper with a named reason - it never leaves the service loading,
never edits the config and never reaches the network.

The gigaam package is vendored under app/ (card-398) and torch is absent
from this venv: the availability check is either the real one (the package
is found, torch is the missing requirement) or a monkeypatched one, never
installed.
"""
import gc
import threading
import time
import types
import weakref

import engine_catalog
import pytest
import vibeforma.actions as actions_mod
import vibeforma.settings_ops as settings_ops
from vibeforma.service import Service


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


class FakeTray:
    def __init__(self):
        self.messages = []
        self.states = []

    def notify(self, msg, title="VibeForma"):
        self.messages.append(str(msg))

    def set_state(self, state):
        self.states.append(state)


class FakeEngine:
    """Stand-in dictation engine with the shape the service reads."""

    def __init__(self, name):
        self.name = name
        self.loaded = False
        self.cfg = {}
        self.last_segments = []
        self.last_timings = {}
        self.last_language_hint = None

    def load(self):
        self.loaded = True


@pytest.fixture(autouse=True)
def _no_save(monkeypatch):
    """Config saves go to a list; no test touches the real config.json."""
    calls = []

    def fake_save(cfg):
        calls.append(dict(cfg))

    monkeypatch.setattr(settings_ops, "save", fake_save)
    monkeypatch.setattr(actions_mod, "save", fake_save)
    return calls


def _service(**cfg):
    base = {"locale": "en", "language": "en", "engine": "whisper",
            "hotkey": "F2", "dictionary": [], "snippets": [],
            "history": False}
    base.update(cfg)
    svc = Service(base, FakeLog())
    svc.asr = FakeEngine("whisper")
    return svc


# -- the entrance the dictation path reads ---------------------------------

def test_dictation_engine_is_whisper_by_default():
    svc = _service()
    assert svc.dictation_asr is None
    assert svc.dictation_engine() is svc.asr


def test_dictation_engine_prefers_the_extra_engine():
    svc = _service()
    extra = FakeEngine("gigaam")
    svc.dictation_asr = extra
    assert svc.dictation_engine() is extra


# -- the tray choice --------------------------------------------------------

def test_engine_choices_name_the_reason_and_disable():
    svc = _service()
    choices = svc.engine_choices()
    assert choices[0] == ("whisper", "Whisper", True)
    engine_id, label, enabled = choices[1]
    assert engine_id == "gigaam"
    assert not enabled
    # The real probe on this venv: the gigaam package is vendored, torch is
    # not installed, and the label names the missing requirement.
    assert "GigaAM (RU/EN)" in label
    assert "torch is not installed" in label


# -- switching ---------------------------------------------------------------

def test_set_engine_refuses_an_unavailable_engine(monkeypatch):
    svc = _service()
    svc.tray = FakeTray()
    monkeypatch.setattr(engine_catalog, "probe",
                        lambda _id: (False, "engine.reason.torch_missing"))

    svc._set_engine_worker("gigaam")

    assert svc.cfg["engine"] == "whisper"
    assert svc.dictation_asr is None
    assert len(svc.tray.messages) == 1
    assert "torch is not installed" in svc.tray.messages[0]
    assert "GigaAM (RU/EN)" in svc.tray.messages[0]


def test_set_engine_refuses_a_language_the_engine_cannot_take(monkeypatch):
    # The package is there; the pinned language is not its language.
    svc = _service(language="de")
    svc.tray = FakeTray()
    monkeypatch.setattr(engine_catalog, "probe", lambda _id: (True, ""))

    svc._set_engine_worker("gigaam")

    assert svc.cfg["engine"] == "whisper"
    assert svc.dictation_asr is None
    assert len(svc.tray.messages) == 1
    assert "language not supported" in svc.tray.messages[0]


def test_set_engine_loads_and_saves(monkeypatch):
    svc = _service()
    svc.tray = FakeTray()
    fake = FakeEngine("gigaam")
    handed = []

    def create(cfg, log):
        handed.append(cfg)
        return fake, ""

    monkeypatch.setattr(engine_catalog, "probe", lambda _id: (True, ""))
    monkeypatch.setattr(engine_catalog, "create", create)

    svc._set_engine_worker("gigaam")

    assert fake.loaded
    assert svc.dictation_asr is fake
    assert svc.cfg["engine"] == "gigaam"
    # The engine gets a copy: the shared config never carries the switch
    # before it is proven to load.
    assert handed[0]["engine"] == "gigaam"
    assert svc.state == "idle"
    assert any("Dictation engine: GigaAM (RU/EN)" in m
               for m in svc.tray.messages)


def test_set_engine_failure_keeps_whisper(monkeypatch, _no_save):
    svc = _service()
    svc.tray = FakeTray()

    def boom(cfg, log):
        raise RuntimeError("no weights, no network")

    monkeypatch.setattr(engine_catalog, "probe", lambda _id: (True, ""))
    monkeypatch.setattr(engine_catalog, "create", boom)

    svc._set_engine_worker("gigaam")

    assert svc.cfg["engine"] == "whisper"
    assert svc.dictation_asr is svc.asr
    assert svc.state == "idle"
    assert len(svc.tray.messages) == 1
    assert "no weights, no network" in svc.tray.messages[0]
    assert "Dictation stays on Whisper" in svc.tray.messages[0]
    assert _no_save == []        # a failed switch saves nothing


def test_set_engine_waits_for_the_cycle(monkeypatch):
    # The gate of set_model, here too: the chunk worker reads
    # dictation_engine() on every piece, so a switch that started mid-take
    # would finish the phrase on the other engine with a mixed text.
    svc = _service()
    svc.tray = FakeTray()
    svc.state = "recording"
    started: list = []

    class FakeThread:
        def __init__(self, target=None, args=(), daemon=None):
            self.target = target
            started.append(self)

        def start(self):
            pass

    worker_calls: list = []
    monkeypatch.setattr(settings_ops.threading, "Thread", FakeThread)
    monkeypatch.setattr(svc, "_set_engine_worker",
                        lambda name: worker_calls.append(name))

    svc.set_engine("gigaam")

    assert started == []
    assert worker_calls == []
    assert svc.cfg["engine"] == "whisper"
    assert svc.dictation_asr is None
    assert svc.state == "recording"
    assert svc.tray.messages == ["Wait for the current cycle to finish"]


# -- the language gate -------------------------------------------------------

def test_set_language_refuses_a_foreign_language_for_gigaam(_no_save):
    svc = _service(engine="gigaam")
    svc.tray = FakeTray()

    svc.set_language("de")

    assert svc.cfg["language"] == "en"
    assert _no_save == []        # the language never reached the config
    assert len(svc.tray.messages) == 1
    assert "ru and en" in svc.tray.messages[0]
    assert "GigaAM" in svc.tray.messages[0]


def test_set_language_allows_ru_and_en(_no_save):
    svc = _service(engine="gigaam")
    svc.tray = FakeTray()

    svc.set_language("ru")

    assert svc.cfg["language"] == "ru"
    assert svc.tray.messages == ["Recognition language: ru"]
    assert len(_no_save) == 1

    svc.set_language("en")
    assert svc.cfg["language"] == "en"


# -- the configured checkpoint widens the set (card-431) -------------------

def test_set_language_accepts_a_multilingual_tag(_no_save):
    svc = _service(engine="gigaam", gigaam_model="multilingual_v2_rnnt")
    svc.tray = FakeTray()

    svc.set_language("de")

    assert svc.cfg["language"] == "de"
    assert svc.tray.messages == ["Recognition language: de"]
    assert len(_no_save) == 1


def test_set_engine_accepts_a_multilingual_language(monkeypatch):
    svc = _service(language="de", gigaam_model="multilingual_v2_rnnt")
    svc.tray = FakeTray()
    fake = FakeEngine("gigaam")

    monkeypatch.setattr(engine_catalog, "probe", lambda _id: (True, ""))
    monkeypatch.setattr(engine_catalog, "create",
                        lambda cfg, log: (fake, ""))

    svc._set_engine_worker("gigaam")

    assert fake.loaded
    assert svc.dictation_asr is fake
    assert svc.cfg["engine"] == "gigaam"


# -- engine slots: one model per engine in memory (card-435) ----------------

class SlotEngine:
    """An engine double that answers the slot's load and release calls."""

    def __init__(self, name):
        self.model_name = name
        self.loaded = False
        self.unloaded = False
        self.cfg = {}
        self.last_segments = []
        self.last_timings = {}
        self.last_language_hint = None

    def load(self):
        self.loaded = True

    def unload(self):
        self.unloaded = True


def _slot_service(monkeypatch, **cfg):
    """A service whose slot builds doubles, counted per model."""
    svc = _service(**cfg)
    built = []

    def build(engine_id, model_id):
        engine = SlotEngine(f"{engine_id}/{model_id}")
        built.append(engine)
        return engine

    monkeypatch.setattr(svc, "_slot_build", build)
    return svc, built


def test_slot_per_model_second_acquire_unloads_the_first(monkeypatch):
    svc, built = _slot_service(monkeypatch, engine="gigaam",
                               gigaam_model="v4_rnnt")

    first = svc.acquire("gigaam", "v4_rnnt")
    second = svc.acquire("gigaam", "multilingual_v2_rnnt")

    assert len(built) == 2                      # the factory was named twice
    assert first.unloaded is True               # the first left memory
    assert second.loaded is True
    assert svc.engine_slot["gigaam"] is second
    assert svc.slot_model("gigaam") == "multilingual_v2_rnnt"


def test_slot_per_model_same_id_reuses_the_object(monkeypatch):
    svc, built = _slot_service(monkeypatch)

    first = svc.acquire("gigaam", "v4_rnnt")
    second = svc.acquire("gigaam", "v4_rnnt")

    assert first is second
    assert len(built) == 1


def test_slot_per_model_dictation_reloads_the_config_model(monkeypatch):
    svc, built = _slot_service(monkeypatch, engine="gigaam",
                               gigaam_model="v4_rnnt")
    dictation = svc.acquire("gigaam", "v4_rnnt")
    svc.dictation_asr = dictation

    # An API request moves the slot to another checkpoint (card-435)...
    svc.acquire("gigaam", "v4_ctc")
    assert dictation.unloaded is True
    assert svc.dictation_asr is None            # it names the model it lost

    # ...and the next piece loads the config's own model through the slot.
    engine = svc.ensure_dictation_engine()
    assert engine is svc.engine_slot["gigaam"]
    assert svc.slot_model("gigaam") == "v4_rnnt"
    assert len(built) == 3
    assert built[-1].model_name == "gigaam/v4_rnnt"


def test_slot_per_model_build_shields_the_shared_config(monkeypatch):
    svc = _service(engine="gigaam", gigaam_model="v4_rnnt")
    handed = []

    def create(cfg, log):
        handed.append(cfg)
        return SlotEngine("gigaam/" + cfg["gigaam_model"]), ""

    monkeypatch.setattr(engine_catalog, "create", create)

    engine = svc.acquire("gigaam", "multilingual_v2_rnnt")
    # GigaAMEngine.reload_model writes its own cfg: it is a copy (card-435),
    # so a request's model choice never rewrites the person's setting.
    engine.cfg["gigaam_model"] = "written-in-place"

    assert handed[0] is not svc.cfg
    assert handed[0]["gigaam_model"] == "multilingual_v2_rnnt"
    assert svc.cfg["gigaam_model"] == "v4_rnnt"


def test_slot_per_model_whisper_adopts_the_file_engine(monkeypatch):
    svc = _service(model="large-v3-turbo")
    whisper = SlotEngine("large-v3-turbo")
    whisper.loaded = True
    svc.asr = whisper
    built = []
    monkeypatch.setattr(svc, "_slot_build",
                        lambda engine_id, model_id: built.append(
                            SlotEngine(f"{engine_id}/{model_id}")) or built[-1])

    engine = svc.acquire("gigaam", "v4_ctc")     # the API takes GigaAM
    assert engine is built[0]
    assert svc.acquire("whisper", "large-v3-turbo") is whisper
    assert svc.engine_slot["whisper"] is whisper
    assert len(built) == 1                        # Whisper was adopted, not built


def test_slot_per_model_settings_switch_goes_through_the_slot(monkeypatch):
    svc, built = _slot_service(monkeypatch, engine="gigaam",
                               gigaam_model="v4_rnnt")
    svc.tray = FakeTray()

    monkeypatch.setattr(engine_catalog, "probe", lambda _id: (True, ""))

    svc._set_engine_worker("gigaam")

    assert svc.dictation_asr is svc.engine_slot["gigaam"]
    assert len(built) == 1                        # no second instance
    assert svc.slot_model("gigaam") == "v4_rnnt"


# -- the holders of the file mode (card-435, the queue's seam) ---------------

class HolderEngine:
    """A Whisper double with ``asr.ASR``'s shape: no unload, so a release is
    the caller's reference count; it swaps its model inside its own cfg copy."""

    def __init__(self, model):
        self.cfg = {"model": model, "device": "cpu", "compute_type": "int8"}
        self.loaded = False
        self.file_calls = 0

    @property
    def model_name(self):
        return str(self.cfg.get("model") or "")

    def load(self):
        self.loaded = True

    def switch_model(self, name):
        self.cfg["model"] = name

    def reload_model(self, name):
        self.switch_model(name)
        return True

    def transcribe_file(self, _path, **_kwargs):
        from transcript import Segment
        self.file_calls += 1
        yield Segment(0.0, 1.0, "first phrase")


def _holder_service(monkeypatch, model="large-v3-turbo"):
    """A service whose holder and slot both start on the config's Whisper."""
    svc, built = _slot_service(monkeypatch, model=model, file_roots=[],
                               job_keep_s=3600)
    holder = HolderEngine(model)
    holder.load()
    svc.asr = holder
    svc.dictation_asr = holder
    svc.engine_slot["whisper"] = holder
    svc._engine_slot_model["whisper"] = model
    return svc, built


def _job_state(job, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and job.state == "queued":
        time.sleep(0.02)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and job.state == "running":
        time.sleep(0.02)
    return job.state


def test_slot_per_model_whisper_switch_leaves_no_holder(monkeypatch):
    import asr as asr_mod

    assert not hasattr(asr_mod.ASR, "unload")     # release is by reference count

    svc, built = _holder_service(monkeypatch)
    old = svc.asr
    ref = weakref.ref(old)

    other = svc.acquire("whisper", "large-v3")

    assert svc.asr is None                         # the holder follows the slot
    assert svc.dictation_asr is None               # dictation names what it lost
    assert svc.slot_model("whisper") == "large-v3"
    assert svc.engine_slot["whisper"] is other
    assert len(built) == 1                         # the replaced one is not kept
    del old
    gc.collect()
    assert ref() is None                           # the old model left memory
    assert svc.cfg["model"] == "large-v3-turbo"    # the choice never edited settings


def test_slot_per_model_config_model_returns_to_the_holder(monkeypatch):
    svc, built = _holder_service(monkeypatch)
    svc.acquire("whisper", "large-v3")             # a request moved the slot
    assert svc.asr is None

    engine = svc.ensure_dictation_engine()         # the next piece asks for its own

    assert engine is svc.dictation_asr is svc.engine_slot["whisper"]
    assert svc.asr is engine                       # the holder mirrors the slot again
    assert svc.slot_model("whisper") == "large-v3-turbo"
    assert svc.cfg["model"] == "large-v3-turbo"
    assert [e.model_name for e in built] == [
        "whisper/large-v3", "whisper/large-v3-turbo"]


def test_slot_per_model_file_queue_takes_its_engine_per_job(monkeypatch, tmp_path):
    """The queue holds no engine: every job asks the slot, and a job already
    running finishes on the engine it took (card-435)."""
    import file_jobs

    svc, built = _holder_service(monkeypatch)
    holder = svc.asr

    def build(engine_id, model_id):
        engine = HolderEngine(f"{engine_id}/{model_id}")
        engine.load()
        built.append(engine)
        return engine

    monkeypatch.setattr(svc, "_slot_build", build)
    taken = []

    def provider(engine_id, model_id):
        taken.append(svc.file_engine(engine_id, model_id))
        return taken[-1]

    queue = file_jobs.FileJobs(svc.cfg, provider, FakeLog())
    source = tmp_path / "clip.wav"
    source.write_bytes(b"RIFF")
    try:
        first = queue.submit(str(source))
        assert _job_state(first) == "done", first.error
        assert len(taken) == 1 and holder.file_calls == 1
        assert first.engine_model == "large-v3-turbo"

        # A request moves the slot between jobs; the queue never held either.
        svc.acquire("whisper", "large-v3")
        assert svc.slot_model("whisper") == "large-v3"
        second = queue.submit(str(source))
        assert _job_state(second) == "done", second.error
        assert len(taken) == 2 and holder.file_calls == 1
        assert taken[1] is svc.engine_slot["whisper"] is svc.asr
        assert svc.slot_model("whisper") == "large-v3-turbo"
        assert svc.cfg["model"] == "large-v3-turbo"
    finally:
        queue.shutdown()


def test_slot_per_model_running_job_finishes_on_its_engine(monkeypatch, tmp_path):
    """The slot may move to another model mid-job: the segments already started
    still come from the engine the job took, and no second copy is built."""
    import file_jobs

    release = threading.Event()

    class Slow(HolderEngine):
        def transcribe_file(self, _path, **_kwargs):
            from transcript import Segment
            self.file_calls += 1
            yield Segment(0.0, 1.0, "first phrase")
            release.wait(5)
            yield Segment(1.0, 2.0, "second phrase")

    svc, built = _slot_service(monkeypatch, model="large-v3-turbo",
                               file_roots=[], job_keep_s=3600)
    slow = Slow("large-v3-turbo")
    svc.asr = slow
    svc.engine_slot["whisper"] = slow
    svc._engine_slot_model["whisper"] = "large-v3-turbo"
    queue = file_jobs.FileJobs(svc.cfg, svc.file_engine, FakeLog())
    source = tmp_path / "clip.wav"
    source.write_bytes(b"RIFF")
    try:
        job = queue.submit(str(source))
        deadline = time.monotonic() + 5
        while slow.file_calls == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert slow.file_calls == 1                # the job took its engine

        svc.acquire("whisper", "large-v3")         # another model moves in
        assert svc.asr is None
        assert built[0].loaded is True             # the queue never loaded it twice

        release.set()
        assert _job_state(job) == "done"
        assert len(job.segments) == 2              # both pieces on the first engine
        assert slow.file_calls == 1                # never re-entered, never replaced
        assert svc.slot_model("whisper") == "large-v3"
    finally:
        release.set()
        queue.shutdown()


def test_slot_per_model_settings_switch_moves_the_slot_record(monkeypatch):
    """``set_model`` swaps the model inside one engine; the slot record and the
    shared config follow, so /capabilities never names a model that left RAM."""
    svc, _built = _holder_service(monkeypatch)
    holder = svc.asr
    svc.state = "idle"

    class InlineThread:
        def __init__(self, target=None, args=(), daemon=None):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(settings_ops.threading, "Thread", InlineThread)
    svc.tray = FakeTray()

    svc.set_model("large-v3")

    assert holder.model_name == "large-v3"
    assert svc.slot_model("whisper") == "large-v3"
    assert svc.engine_slot["whisper"] is holder     # no second engine appeared
    assert svc.cfg["model"] == "large-v3"


def test_slot_per_model_settings_switch_after_a_foreign_choice(monkeypatch):
    """The person's switch brings the config model back through the slot first,
    then records what it loaded (card-435)."""
    svc, built = _holder_service(monkeypatch)
    svc.state = "idle"

    def build(engine_id, model_id):
        engine = HolderEngine(f"{engine_id}/{model_id}")
        engine.load()
        built.append(engine)
        return engine

    monkeypatch.setattr(svc, "_slot_build", build)
    svc.acquire("whisper", "large-v3")              # a request emptied the holder
    assert svc.asr is None

    class InlineThread:
        def __init__(self, target=None, args=(), daemon=None):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(settings_ops.threading, "Thread", InlineThread)
    svc.tray = FakeTray()

    svc.set_model("medium")

    assert svc.asr is svc.engine_slot["whisper"]
    assert svc.slot_model("whisper") == "medium"
    assert svc.cfg["model"] == "medium"
    assert len(built) == 2                          # the slot's, then the holder's
    assert built[-1] is svc.asr and built[-1].model_name == "medium"


# -- a GigaAM-only install: no Whisper is built, loaded or looked for --------
# (card-449): config engine=gigaam with an empty model is a legal state. The
# service starts on the loaded checkpoint, dictation keeps its pieces, and the
# file mode answers a named refusal instead of pretending a model is coming.

class GigaamDictationEngine:
    """The loaded checkpoint's shape for a take cut into pieces."""

    def __init__(self, name):
        self.model_name = name
        self.loaded = False
        self.cfg = {"hotwords": ""}
        self.last_segments = []
        self.last_timings = {}
        self.last_language_hint = None
        self.chunks = []

    def load(self):
        self.loaded = True

    def transcribe(self, chunk, **_kwargs):
        self.chunks.append(len(chunk))
        return f"piece {len(self.chunks)}"


class TakeRecorder:
    """The recorder's backpressure seam: it only notes that a piece is done."""

    def __init__(self):
        self.ready = 0

    def chunk_ready(self):
        self.ready += 1


def _gigaam_only_service(monkeypatch, *, choice=None, create_error="", **cfg):
    """A service whose config names no Whisper, with every download shielded.

    ``asr.ASR`` is replaced by a refusal, so a startup that touched the
    Whisper engine would fail the test rather than download weights.
    """
    import asr as asr_mod
    import faster_whisper.vad as vad_mod

    base = {"locale": "en", "language": "ru", "hotkey": "F2", "dictionary": [],
            "snippets": [], "history": False, "model": "",
            "engine": "gigaam", "gigaam_model": "v4_rnnt"}
    base.update(cfg)
    svc = Service(base, FakeLog())

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Whisper was built on a GigaAM-only startup")

    monkeypatch.setattr(asr_mod, "ASR", forbidden)
    monkeypatch.setattr(vad_mod, "get_vad_model", lambda: object())
    monkeypatch.setattr(engine_catalog, "choose",
                        choice or (lambda _cfg: (engine_catalog.GIGAAM, "")))
    built = []

    def create(engine_cfg, log):
        if create_error:
            raise RuntimeError(create_error)
        engine = GigaamDictationEngine(f"gigaam/{engine_cfg['gigaam_model']}")
        built.append(engine)
        return engine, ""

    monkeypatch.setattr(engine_catalog, "create", create)
    return svc, built


def _inline_threads(monkeypatch, module):
    real_thread = module.threading.Thread   # taken before the patch below

    class InlineThread:
        """Runs its target in place, except the forever worker loop.

        The file queue's ``_loop`` never ends (card-437 builds the queue on
        this startup); inlined it would keep the caller from returning, so
        that one worker stays a real daemon thread.
        """

        def __init__(self, target=None, args=(), daemon=None, **_kwargs):
            self.target = target
            self.args = args
            self.thread = None
            self.inline = getattr(target, "__name__", "") != "_loop"

        def start(self):
            if self.inline:
                self.target(*self.args)
            else:
                self.thread = real_thread(target=self.target,
                                          args=self.args, daemon=True)
                self.thread.start()

        def join(self, timeout=None):
            if self.thread is not None:
                self.thread.join(timeout)

    monkeypatch.setattr(module.threading, "Thread", InlineThread)


def test_gigaam_only_start_dictates_on_the_loaded_checkpoint(monkeypatch):
    import vibeforma.service as service_mod

    svc, built = _gigaam_only_service(monkeypatch)
    svc.tray = FakeTray()
    _inline_threads(monkeypatch, service_mod)

    try:
        svc.load_model_async()

        assert svc.asr is None                       # no Whisper holder exists
        assert svc.dictation_asr is built[0] is svc.engine_slot["gigaam"]
        assert svc.dictation_engine() is built[0]    # the take answers on GigaAM
        assert built[0].loaded is True               # the slot loaded the checkpoint
        assert svc.slot_model("gigaam") == "v4_rnnt"
        assert svc.vad is not None                   # the recorder still gets its VAD
        assert svc.state == "idle"                   # the service came up, not error
        assert svc.cfg["engine"] == "gigaam"         # the choice stayed as it was
        assert svc.cfg["model"] == ""                # the empty value is a state
        assert svc.tray.messages == ["Ready to dictate: F2"]
        assert svc.file_jobs is not None             # the file mode rides it (437)
    finally:
        if svc.file_jobs is not None:
            svc.file_jobs.shutdown()


def test_gigaam_only_startup_journal_names_no_whisper(monkeypatch):
    svc, _built = _gigaam_only_service(monkeypatch)

    svc._load_without_whisper()

    # Every line the Whisper path writes (asr.load's folder search, its
    # download, its load notice, and the service's warm-up) stays unwritten;
    # Whisper is named nowhere, not even as a thing this install lacks.
    journal = " ".join(svc.log.lines)
    for needle in ("Whisper", "Warm-up", "Downloading model", "model.bin",
                   "Using model folder", "Model loaded"):
        assert needle not in journal
    # Card-437: a loaded GigaAM checkpoint opens the file mode, so the
    # refusal line card-449 wrote on this startup is no longer there.
    assert "File mode unavailable" not in journal
    assert svc.file_jobs is not None
    assert svc.asr is None
    svc.file_jobs.shutdown()


def test_gigaam_only_probe_refusal_is_named_and_keeps_the_choice(monkeypatch):
    def whisper_fallback(_cfg):
        return engine_catalog.WHISPER, "engine.reason.torch_missing"

    svc, built = _gigaam_only_service(monkeypatch, choice=whisper_fallback)
    svc.tray = FakeTray()

    svc._load_without_whisper()

    assert svc.state == "error"
    assert built == []                           # nothing was built or fetched
    assert svc.asr is None and svc.dictation_asr is None
    assert svc.cfg["engine"] == "gigaam"         # no silent rewrite to Whisper
    assert svc.cfg["model"] == ""
    assert svc.tray.messages == [
        "GigaAM failed to start: torch is not installed. "
        "Dictation is unavailable: there is no Whisper on this "
        "installation."]


def test_gigaam_only_load_failure_is_named_without_a_whisper_fallback(
        monkeypatch, _no_save):
    svc, _built = _gigaam_only_service(monkeypatch,
                                       create_error="no weights, no network")
    svc.tray = FakeTray()

    svc._load_without_whisper()

    assert svc.state == "error"
    assert svc.asr is None and svc.dictation_asr is None
    assert svc.cfg["engine"] == "gigaam"
    assert _no_save == []                        # the config was never rewritten
    assert "no weights, no network" in svc.tray.messages[0]
    assert "stays on Whisper" not in svc.tray.messages[0]
    assert "Dictation is unavailable" in svc.tray.messages[0]


def test_gigaam_only_file_mode_opens_on_the_loaded_checkpoint(monkeypatch):
    """Card-437 lifts card-449's refusal: the loaded checkpoint takes files."""
    import gigaam_files
    import model_files
    monkeypatch.setattr(model_files, "weights_ready", lambda *_a, **_k: True)
    svc, built = _gigaam_only_service(monkeypatch)

    svc._load_without_whisper()

    try:
        assert svc.file_jobs is not None         # the queue runs on the GigaAM
        assert svc.file_mode_refusal() == ""
        adapter = svc.file_engine("gigaam", "v4_rnnt")
        assert isinstance(adapter, gigaam_files.GigaAMFiles)
        # The adapter rides the slot's engine: no second holder of it.
        assert adapter.engine is built[0] is svc.dictation_asr
        assert svc.file_engine("gigaam", "v4_rnnt") is adapter
    finally:
        if svc.file_jobs is not None:
            svc.file_jobs.shutdown()


def test_file_mode_refuses_only_without_any_file_engine(monkeypatch):
    """Neither Whisper nor a loaded GigaAM keeps the named refusal (449/437)."""
    from file_jobs import FileModeUnavailable
    svc, _built = _gigaam_only_service(monkeypatch)

    with pytest.raises(FileModeUnavailable) as caught:
        svc.start_file_mode()

    assert caught.value.reason == "whisper_not_installed"
    assert svc.file_jobs is None


def test_file_gigaam_adapter_leaves_with_the_released_engine(monkeypatch):
    """The card-437 adapter cache never outlives the slot's engine."""
    import gigaam_files
    import model_files
    monkeypatch.setattr(model_files, "weights_ready", lambda *_a, **_k: True)
    svc, _built = _gigaam_only_service(monkeypatch)
    svc.dictation_asr = svc.acquire("gigaam", "v4_rnnt")

    adapter = svc.file_engine("gigaam", "v4_rnnt")
    assert isinstance(adapter, gigaam_files.GigaAMFiles)
    assert svc.file_engine("gigaam", "v4_rnnt") is adapter

    svc.acquire("gigaam", "v4_ctc")             # the slot moved on
    assert svc._file_gigaam.get("v4_rnnt") is None
    assert svc.file_engine("gigaam", "v4_ctc").model_id == "v4_ctc"


def test_gigaam_only_chunk_take_survives_the_piece_boundaries(monkeypatch):
    svc, built = _gigaam_only_service(monkeypatch)
    svc._load_without_whisper()
    engine = built[0]
    svc.state = "recording"
    svc.recorder = TakeRecorder()
    svc._reset_chunks()

    assert svc._on_audio_chunk(b"\0" * 3200) is True
    assert svc._on_audio_chunk(b"\0" * 3200) is True
    worker = svc._finish_chunks()
    assert worker is not None
    worker.join(5)

    assert engine.chunks == [3200, 3200]         # both pieces reached the engine
    assert svc._take_chunks.texts == ["piece 1", "piece 2"]
    assert svc.live["partial"] == "piece 1 piece 2"
    assert svc.recorder.ready == 2


def test_gigaam_only_voice_model_switch_is_not_silently_dropped(monkeypatch):
    # The old gate read the Whisper holder, so a spoken model switch died
    # without a word; now the switch is refused before any load and names
    # the reason card-451 ships, without a config save or a download.
    svc, _built = _gigaam_only_service(monkeypatch)
    svc._load_without_whisper()
    svc.tray = FakeTray()
    _inline_threads(monkeypatch, settings_ops)
    svc._pending_model = "large-v3-turbo"

    svc._maybe_apply_pending_model()

    assert svc._pending_model == ""              # the request was consumed
    assert svc.state == "idle"                   # and it came back, not stalled
    assert svc.cfg["model"] == ""                # the config never moved
    assert svc.tray.messages == [svc.tr("model.whisper_not_installed")]


# -- history retranscription on a GigaAM-only install (card-453) --------------
# The saved take is re-read by the active dictation engine; no temporary
# Whisper is built or looked for. A named Whisper model is a refusal, and an
# install with Whisper keeps the temporary engine and its release.

class DictationReplay:
    """The live GigaAM shape: one pass over the take, weights stay loaded."""

    def __init__(self, text="read again"):
        self.model = object()
        self.model_name = "gigaam/v4_rnnt"
        self.text = text
        self.calls = []
        self.unloads = 0

    def retranscribe(self, samples):
        self.calls.append(len(samples))
        return self.text

    def unload(self):
        self.unloads += 1


class BombAsr:
    """A Whisper build on a GigaAM-only install is a failed test."""

    built: list[dict] = []

    def __init__(self, cfg, log):
        BombAsr.built.append(dict(cfg))
        raise AssertionError("Whisper was built on a GigaAM-only install")


class TempAsr:
    """A temporary Whisper the history retry builds, asks and must release."""

    built: list[dict] = []
    instances: list = []

    def __init__(self, cfg, log):
        self.cfg = dict(cfg)
        self.model = None
        TempAsr.built.append(dict(cfg))
        TempAsr.instances.append(self)

    def load(self):
        self.model = object()

    def transcribe_array(self, samples, duration, *, language=None,
                         initial_prompt=None):
        return iter([types.SimpleNamespace(text="fresh "),
                     types.SimpleNamespace(text="text")])


def _audio_or_skip():
    """The audio module wants a live backend; only these tests need it."""
    try:
        import audio as audio_mod
    except Exception:  # noqa: BLE001 - a host without an audio backend skips
        pytest.skip("the audio backend cannot initialize here")
    return audio_mod


def _take(audio_mod):
    """A deterministic 16 kHz float32 take (a quiet tone)."""
    import numpy as np

    count = int(audio_mod.SAMPLE_RATE * 0.2)
    t = np.arange(count, dtype=np.float32) / audio_mod.SAMPLE_RATE
    return (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def _history_retranscribe_service(tmp_path, monkeypatch, **cfg):
    """A service whose history folder sits under tmp_path, ready for a pass."""
    import vibeforma.service as service_mod

    monkeypatch.setattr(service_mod, "DATA_DIR", str(tmp_path))
    base = {"locale": "en", "language": "ru", "hotkey": "F2",
            "dictionary": [], "snippets": [], "history": True,
            "history_audio": True, "model": "", "engine": "gigaam",
            "gigaam_model": "v4_rnnt"}
    base.update(cfg)
    svc = Service(base, FakeLog())
    svc.state = "idle"
    svc.asr = None
    svc.tray = None
    return svc


def test_history_retranscribe_on_gigaam_only_uses_the_live_engine(
        tmp_path, monkeypatch):
    import asr as asr_mod

    audio_mod = _audio_or_skip()
    svc = _history_retranscribe_service(tmp_path, monkeypatch)
    engine = DictationReplay()
    svc.dictation_asr = engine
    svc.tray = FakeTray()
    take = _take(audio_mod)
    svc.history.add("old text", wav=audio_mod.wav_bytes(take))
    BombAsr.built = []
    monkeypatch.setattr(asr_mod, "ASR", BombAsr)

    text = svc.retranscribe_last(prompt="a Whisper-only hint")

    assert text == "read again"
    assert svc.live["draft"] == "read again"
    assert svc.live["last"] == svc.tr("history.retranscribed", n=10)
    assert engine.calls == [len(take)]           # the live engine read the take
    assert engine.unloads == 0                   # and kept its weights
    assert engine.model is not None
    assert BombAsr.built == []                   # no Whisper was built
    assert any("gigaam/v4_rnnt" in line for line in svc.log.lines)
    assert svc.tray.messages == [svc.tr("history.retranscribed", n=10)]


def test_history_retranscribe_named_whisper_model_is_refused(
        tmp_path, monkeypatch):
    import asr as asr_mod

    audio_mod = _audio_or_skip()
    svc = _history_retranscribe_service(tmp_path, monkeypatch)
    engine = DictationReplay()
    svc.dictation_asr = engine
    svc.tray = FakeTray()
    svc.history.add("old text", wav=audio_mod.wav_bytes(_take(audio_mod)))
    BombAsr.built = []
    monkeypatch.setattr(asr_mod, "ASR", BombAsr)

    assert svc.retranscribe_last("small") == ""

    assert svc.live["last"] == svc.tr("model.whisper_not_installed")
    assert any("whisper_not_installed" in line for line in svc.log.lines)
    assert engine.calls == []                    # the live engine was not asked
    assert BombAsr.built == []                   # no Whisper was built
    assert svc.tray.messages == [svc.tr("model.whisper_not_installed")]


def test_history_retranscribe_without_saved_sound_names_it_first(
        tmp_path, monkeypatch):
    svc = _history_retranscribe_service(tmp_path, monkeypatch)
    engine = DictationReplay()
    svc.dictation_asr = engine
    svc.history.add("text only")

    assert svc.retranscribe_last() == ""

    assert svc.live["last"] == svc.tr("history.no_audio")
    assert engine.calls == []                    # no engine was reached


def test_history_retranscribe_on_a_whisper_install_builds_and_releases(
        tmp_path, monkeypatch):
    import asr as asr_mod

    audio_mod = _audio_or_skip()
    svc = _history_retranscribe_service(
        tmp_path, monkeypatch, model="large-v3-turbo", engine="whisper")
    svc.history.add("old text", wav=audio_mod.wav_bytes(_take(audio_mod)))
    TempAsr.built = []
    TempAsr.instances = []
    monkeypatch.setattr(asr_mod, "ASR", TempAsr)

    text = svc.retranscribe_last("small", "new prompt")

    assert text == "fresh text"
    assert svc.live["draft"] == "fresh text"
    assert TempAsr.built[-1]["model"] == "small"
    assert TempAsr.instances[-1].model is None   # the weights went at once
