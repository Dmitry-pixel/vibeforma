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
