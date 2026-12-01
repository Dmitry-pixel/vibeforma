"""The dictation engine rows on the Model tab (card-400).

The settings window knows the engine: a row marks the current one, names the
reason an unavailable one is disabled, and asks the service for the switch in
its own thread. The GigaAM checkpoint row is live only while dictation runs on
GigaAM and goes through ``set_gigaam_model`` with the same cycle gate, the
same rollback and a named notification. The language menu is exactly the set
of the live checkpoint (card-433): two languages on v4, twenty-one on
Multilingual-v2; the language stays shared by dictation and files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import config
import i18n
import pytest
from vibeforma import STATE_IDLE, STATE_RECORDING
from vibeforma import settings_ops as settings_ops_module
from vibeforma.settings_ops import SettingsOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "app" / "settings_window.py"
OPS = ROOT / "app" / "vibeforma" / "settings_ops.py"
LOCALES = ROOT / "app" / "locales"

# "GigaAM understands ru and en" in Russian; code stays ASCII (prohibition 19).
RU_LANG_BLOCKED = (
    "GigaAM \u043f\u043e\u043d\u0438\u043c\u0430\u0435\u0442 ru \u0438 en")

KEYS = (
    "settings.g_engine",
    "settings.note_engine",
    "settings.gigaam_g",
    "settings.gigaam_model",
    "settings.note_gigaam_model",
    "settings.gigaam_off",
    "settings.lang_blocked",
    "settings.note_lang_gigaam",
    "gigaam.model.v4_rnnt",
    "gigaam.model.v4_ctc",
    "model.scope_whisper",
    "notify.gigaam_model_ok",
    "notify.gigaam_model_failed",
    "notify.gigaam_model_unavailable",
)


def _source() -> str:
    return SOURCE.read_text(encoding="utf-8")


def _method(text: str, name: str) -> str:
    block = text[text.index("def " + name):]
    return block.split("\n    def ")[0]


def _catalog(lang: str) -> dict:
    with open(LOCALES / f"{lang}.json", encoding="utf-8") as handle:
        return json.load(handle)


# -- stubs ------------------------------------------------------------------
class _Log:
    """Logger stub: records lines, never writes to disk."""

    def __init__(self):
        self.lines = []

    def _add(self, level, fmt, *args):
        self.lines.append((level, fmt % args if args else str(fmt)))

    def info(self, fmt, *args):
        self._add("info", fmt, *args)

    def warning(self, fmt, *args):
        self._add("warning", fmt, *args)

    def debug(self, fmt, *args):
        self._add("debug", fmt, *args)

    def exception(self, fmt, *args):
        self._add("error", fmt, *args)


class _Tray:
    def __init__(self):
        self.messages = []

    def notify(self, msg, title="VibeForma"):
        self.messages.append(str(msg))


class _DictationEngine:
    """The GigaAM object the settings host keeps in its slot (card-435).

    ``result`` and ``raises`` stand for an engine that refuses or fails the
    switch: the slot hands them to the worker as a refusal or an exception.
    """

    def __init__(self, cfg: dict, result=True, raises=False):
        self.cfg = cfg
        self.result = result
        self.raises = raises


class _WhisperEngine:
    def __init__(self):
        self.loaded = []

    def reload_model(self, name):
        self.loaded.append(name)
        return True


class _Host(SettingsOps):
    """The settings part of the service without the rest of it.

    Card-435 moved the engine switches onto ``Service.acquire``: this host
    answers the same protocol with a plain slot that hands out its own
    engines, counting every acquisition.
    """

    def __init__(self, cfg: dict, asr=None, dictation_asr=None):
        self.cfg = cfg
        self.asr = asr
        self.dictation_asr = dictation_asr
        self.log = _Log()
        self.state = STATE_IDLE
        self.states = []
        self.tray = None
        self.engine_slot: dict = {}
        self._engine_slot_model: dict = {}
        self.acquired: list = []

    def _set_state(self, state):
        self.state = state
        self.states.append(state)

    def slot_model(self, engine_id):
        return str(self._engine_slot_model.get(engine_id, ""))

    def acquire(self, engine_id, model_id):
        self.acquired.append((engine_id, model_id))
        engine = self.dictation_asr if engine_id == "gigaam" else self.asr
        if engine is None:
            raise RuntimeError("nothing to acquire")
        if getattr(engine, "raises", False):
            raise RuntimeError("the checkpoint is unreadable")
        if not getattr(engine, "result", True):
            return None
        self.engine_slot[engine_id] = engine
        self._engine_slot_model[engine_id] = model_id
        return engine


@pytest.fixture(autouse=True)
def _no_save(monkeypatch):
    """Config saves go to a list; no test touches the real config.json."""
    calls = []

    def fake_save(cfg):
        calls.append(dict(cfg))

    monkeypatch.setattr(settings_ops_module, "save", fake_save)
    return calls


@pytest.fixture(autouse=True)
def _checkpoint_weights_present(monkeypatch):
    """The switch tests exercise the load/rollback path (card-400); card-433
    added an on-disk gate before the load, so these stand the weights present
    and keep their original intent. The refusal itself is tested in
    test_settings_models.py."""
    import model_files

    monkeypatch.setattr(model_files, "weights_ready",
                        lambda model_id, root: True)


def _gigaam_host(**cfg):
    base = {"locale": "en", "language": "en", "engine": "gigaam",
            "gigaam_model": "v4_rnnt"}
    base.update(cfg)
    whisper = _WhisperEngine()
    engine = _DictationEngine(base)
    host = _Host(base, asr=whisper, dictation_asr=engine)
    host.tray = _Tray()
    return host, engine


# -- the service path -------------------------------------------------------
def test_the_checkpoint_choice_runs_in_the_background(monkeypatch):
    host, _engine = _gigaam_host()
    started = []

    class _Thread:
        def __init__(self, target=None, args=(), daemon=None):
            self.target = target
            self.args = args
            self.daemon = daemon
            started.append(self)

        def start(self):
            pass

    monkeypatch.setattr(settings_ops_module.threading, "Thread", _Thread)

    host.set_gigaam_model("v4_ctc")

    assert len(started) == 1
    assert started[0].target == host._set_gigaam_model_worker
    assert started[0].args == ("v4_ctc",)
    assert started[0].daemon is True


def test_a_busy_cycle_refuses_the_checkpoint_switch():
    host, _engine = _gigaam_host()
    host.state = STATE_RECORDING

    host.set_gigaam_model("v4_ctc")

    assert host.cfg["gigaam_model"] == "v4_rnnt"
    assert host.acquired == []
    assert host.tray.messages == ["Wait for the current cycle to finish"]


def test_the_switch_loads_saves_and_names_the_model(_no_save):
    host, engine = _gigaam_host()

    host._set_gigaam_model_worker("v4_ctc")

    # The switch goes through the slot (card-435): one engine object, no
    # second instance, and the config is written once, after the load.
    assert host.acquired == [("gigaam", "v4_ctc")]
    assert host.dictation_asr is host.engine_slot["gigaam"] is engine
    assert host.cfg["gigaam_model"] == "v4_ctc"
    assert _no_save[-1]["gigaam_model"] == "v4_ctc"
    assert len([s for s in _no_save
                if s.get("gigaam_model") == "v4_ctc"]) == 1
    assert host.state == STATE_IDLE
    assert host.tray.messages == ["GigaAM model: v4_ctc"]


def test_a_refused_switch_restores_the_previous_name(_no_save):
    host, engine = _gigaam_host()
    engine.result = False

    host._set_gigaam_model_worker("v4_ctc")

    assert host.acquired == [("gigaam", "v4_ctc")]
    assert host.cfg["gigaam_model"] == "v4_rnnt"
    assert host.state == STATE_IDLE
    assert len(host.tray.messages) == 1
    assert "did not load" in host.tray.messages[0]
    assert "previous one stays" in host.tray.messages[0]
    assert all(saved.get("gigaam_model") != "v4_ctc" for saved in _no_save)
    assert host.dictation_asr is engine      # the old checkpoint stays held


def test_a_failed_load_rolls_the_config_back_too(_no_save):
    host, engine = _gigaam_host()
    engine.raises = True

    host._set_gigaam_model_worker("v4_ctc")

    assert host.cfg["gigaam_model"] == "v4_rnnt"
    assert host.state == STATE_IDLE
    assert len(host.tray.messages) == 1
    assert "did not load" in host.tray.messages[0]
    # A failed swap leaves nothing new on disk and nothing new in the slot.
    assert all(saved.get("gigaam_model") != "v4_ctc" for saved in _no_save)
    assert host.slot_model("gigaam") == ""


def test_whisper_never_takes_a_gigaam_checkpoint(_no_save):
    whisper = _WhisperEngine()
    cfg = {"locale": "en", "language": "en", "engine": "whisper",
           "gigaam_model": "v4_rnnt"}
    host = _Host(cfg, asr=whisper, dictation_asr=whisper)
    host.tray = _Tray()

    host._set_gigaam_model_worker("v4_ctc")

    assert whisper.loaded == []
    assert host.acquired == []
    assert cfg["gigaam_model"] == "v4_rnnt"
    assert host.state == STATE_IDLE
    assert len(host.tray.messages) == 1
    assert "not on Whisper" in host.tray.messages[0]
    assert _no_save == []


# -- a GigaAM-only install (card-451) ---------------------------------------
def _gigaam_only_host():
    """The card-449 state: GigaAM dictation, no Whisper in memory, no model.

    Every Whisper refusal is named, the config never moves, nothing loads.
    """
    base = {"locale": "en", "language": "en", "engine": "gigaam",
            "gigaam_model": "v4_rnnt", "model": ""}
    engine = _DictationEngine(base)
    host = _Host(base, asr=None, dictation_asr=engine)
    host.live = {}
    host.tray = _Tray()
    return host, engine


def test_gigaam_only_model_switch_refuses_before_any_thread(_no_save,
                                                           monkeypatch):
    host, _engine = _gigaam_only_host()
    started = []

    class _Thread:
        def __init__(self, target=None, args=(), daemon=None):
            started.append((target, args))

        def start(self):
            raise AssertionError("the refusal must not reach the thread")

    monkeypatch.setattr(settings_ops_module.threading, "Thread", _Thread)

    host.set_model("large-v3-turbo")

    assert started == []
    assert host.states == []
    assert _no_save == []
    assert host.cfg["model"] == ""
    assert host.live["model_switch"] == {
        "name": "large-v3-turbo", "ok": False,
        "reason": "model.whisper_not_installed"}
    assert host.tray.messages == [host.tr("model.whisper_not_installed")]


def test_gigaam_only_engine_switch_refuses_whisper_and_saves_nothing(
        _no_save):
    host, _engine = _gigaam_only_host()

    host._set_engine_worker("whisper")

    assert host.cfg["engine"] == "gigaam"
    assert _no_save == []
    assert host.states == []
    assert host.acquired == []
    assert len(host.tray.messages) == 1
    assert "Whisper" in host.tray.messages[0]
    assert host.tr("engine.not_installed") in host.tray.messages[0]


def test_a_failed_switch_without_whisper_keeps_the_serving_engine(
        _no_save, monkeypatch):
    """Card-452: no Whisper in RAM means no "stays on Whisper" promise."""
    host, engine = _gigaam_only_host()
    engine.raises = True
    monkeypatch.setattr(settings_ops_module.engine_catalog, "probe",
                        lambda _id: (True, ""))

    host._set_engine_worker("gigaam")

    assert host.cfg["engine"] == "gigaam"
    assert host.dictation_asr is engine
    assert _no_save == []
    assert host.state == STATE_IDLE
    assert len(host.tray.messages) == 1
    assert "the checkpoint is unreadable" in host.tray.messages[0]
    assert "previous engine" in host.tray.messages[0]
    assert "stays on Whisper" not in host.tray.messages[0]


def test_gigaam_only_engine_choices_disable_whisper_with_the_reason():
    host, _engine = _gigaam_only_host()

    rows = {engine_id: (label, enabled)
            for engine_id, label, enabled in host.engine_choices()}

    label, enabled = rows["whisper"]
    assert enabled is False
    assert host.tr("engine.not_installed") in label


def test_a_named_whisper_model_keeps_its_switch_paths(_no_save):
    """The gates read the empty model, not the engine name (cards-435/449):
    a config that names a model still switches through the slot as before."""
    base = {"locale": "en", "language": "en", "engine": "gigaam",
            "gigaam_model": "v4_rnnt", "model": "large-v3"}
    whisper = _WhisperEngine()
    host = _Host(base, asr=None, dictation_asr=_DictationEngine(base))
    host.live = {}
    host.tray = _Tray()
    host.acquire = lambda engine_id, model_id: (
        host.acquired.append((engine_id, model_id)) or whisper)

    host._set_engine_worker("whisper")

    assert host.cfg["engine"] == "whisper"
    assert host.acquired == [("whisper", "large-v3")]
    assert _no_save and _no_save[-1]["engine"] == "whisper"


# -- the settings source ----------------------------------------------------
def test_the_engine_rows_live_on_the_model_tab():
    text = _source()
    tab = _method(text, "_build_model_tab")
    for name in ("self._build_engine_block", "self._build_model_block",
                 "model.scope_whisper", "self._build_lang_menu",
                 "self._refresh_dictation_rows"):
        assert name in tab, name
    # The model of the chosen engine lives in the block under the engine row
    # (card-407): both variants are built there, only one is gridded.
    block = _method(text, "_build_model_block")
    assert "self._build_gigaam_block" in block
    assert "self._build_whisper_model_block" in block
    assert "self._show_engine_model" in block
    engine = _method(text, "_build_engine_block")
    assert "settings.g_engine" in engine
    assert "self.v_engine" in engine
    assert "engine_buttons" in engine
    gigaam = _method(text, "_build_gigaam_block")
    assert "self.gigaam_name" in gigaam
    assert "self.v_gigaam" in gigaam
    assert "self._refresh_gigaam_row" in gigaam


def test_the_engine_switch_goes_through_the_service():
    pick = _method(_source(), "_on_engine_pick")
    assert "set_engine" in pick
    assert "self.v_engine" in pick


def test_the_checkpoint_choice_goes_through_the_service():
    pick = _method(_source(), "_on_language_model_pick")
    assert "_download_language_model" in pick
    assert "_select_language_model" in pick
    select = _method(_source(), "_select_language_model")
    assert "set_gigaam_model" in select
    assert "gigaam_model" in select


def test_save_redraws_the_rows_for_the_saved_language():
    save = _method(_source(), "_save")
    assert "self._refresh_dictation_rows(force=True)" in save


def test_the_service_exposes_the_gated_checkpoint_switch():
    text = OPS.read_text(encoding="utf-8")
    worker = _method(text, "_set_gigaam_model_worker")
    assert 'self.cfg["gigaam_model"] = name' in worker
    assert "save(self.cfg)" in worker
    assert "notify.gigaam_model_failed" in worker
    assert "engine_catalog.GIGAAM" in worker
    # The switch runs through the shared engine slot (card-435).
    assert "self.acquire(" in worker


# -- the labels -------------------------------------------------------------
def test_every_new_key_is_localized():
    for lang in ("en", "ru"):
        catalog = _catalog(lang)
        missing = [key for key in KEYS
                   if not str(catalog.get(key, "")).strip()]
        assert not missing, (lang, missing)


def test_the_reason_for_a_blocked_language_is_exact():
    assert _catalog("ru")["settings.lang_blocked"] == RU_LANG_BLOCKED
    assert _catalog("en")["settings.lang_blocked"] == (
        "GigaAM understands ru and en")


@pytest.mark.windows
def test_engines_note_names_one_entry_point():
    from settings_window import engines_note

    text = engines_note(
        8787, ["gigaam", "whisper"],
        lambda engine_id: {"gigaam": "GigaAM", "whisper": "Whisper"}[engine_id])

    assert "GigaAM" in text and "Whisper" in text
    assert "http://127.0.0.1:8787/v1" in text
    assert text.count("http://") == 1
    assert "/gigaam/v1" not in text and "/whisper/v1" not in text

    alone = engines_note(8787, ["whisper"], lambda _engine_id: "Whisper")

    assert alone == "Whisper - http://127.0.0.1:8787/v1"


def test_the_language_note_says_the_language_is_shared():
    for lang in ("en", "ru"):
        note = _catalog(lang)["settings.note_lang_gigaam"]
        assert "ru" in note and "en" in note
        assert "GigaAM" in note
        # The reason names the shared language of dictation and files.
        assert "files" in note or "file" in note or "\u0444\u0430\u0439\u043b" in note


def test_the_checkpoint_labels_name_their_trade_off():
    en = _catalog("en")
    assert "v4_rnnt" in en["gigaam.model.v4_rnnt"]
    assert "accurate" in en["gigaam.model.v4_rnnt"]
    assert "v4_ctc" in en["gigaam.model.v4_ctc"]
    assert "faster" in en["gigaam.model.v4_ctc"]


# -- the Model tab on a live Tk root --------------------------------------
class _ServiceStub:
    """Only what the tab reads off the service."""

    def __init__(self, choices):
        self.choices = list(choices)
        self.engine_calls = []
        self.gigaam_calls = []

    def engine_choices(self):
        return list(self.choices)

    def set_engine(self, name):
        self.engine_calls.append(name)

    def set_gigaam_model(self, name):
        self.gigaam_calls.append(name)


@pytest.fixture(scope="module")
def tk_env():
    if sys.platform != "win32":
        pytest.skip("settings_window uses Windows APIs")
    pytest.importorskip("numpy")   # the model tab reads asr through folders
    tk = pytest.importorskip("tkinter")
    import settings_window
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display for a live Tk widget test")
    root.withdraw()
    yield tk, settings_window, root
    root.destroy()


@pytest.fixture()
def make_tab(tk_env):
    tk, settings_module, root = tk_env

    def build(cfg, choices):
        for child in root.winfo_children():
            child.destroy()

        class _ModelHost(settings_module.SettingsWindow):
            """Only the Model tab, built on a bare class shell."""

            def __init__(self):
                self.win = root
                self.cfg = cfg
                self.svc = _ServiceStub(choices)
                self.tr = lambda key, **kw: i18n.t(cfg, key, **kw)
                self._px = lambda value: int(round(value))
                self.rows = {}
                self._search_index = []
                self._frame_key = {}
                self.log = _Log()
                frame = tk.Frame(root)
                self._frame_key[frame] = "model"
                frame.pack()
                self._build_model_tab(frame)

        return _ModelHost()

    yield build
    for child in root.winfo_children():
        child.destroy()


EN_CFG = {"locale": "en", "model": "small"}
BOTH = [("whisper", "Whisper", True), ("gigaam", "GigaAM (RU/EN)", True)]
GIGAAM_OFF = [("whisper", "Whisper", True),
              ("gigaam", "GigaAM (RU/EN) \u2014 the gigaam package is not "
                         "installed", False)]


def _states(menu):
    end = menu.index("end")
    if end is None:
        return []
    return [str(menu.entrycget(i, "state")) for i in range(end + 1)]


def _labels(menu):
    end = menu.index("end")
    if end is None:
        return []
    return [str(menu.entrycget(i, "label")) for i in range(end + 1)]


def test_the_engine_row_marks_the_current_one(make_tab):
    tab = make_tab({**EN_CFG, "language": "en", "engine": "whisper"}, BOTH)

    assert tab.v_engine.get() == "whisper"
    assert str(tab.engine_buttons["whisper"].cget("state")) == "normal"
    assert str(tab.engine_buttons["gigaam"].cget("state")) == "normal"


def test_an_unavailable_engine_is_disabled_with_its_reason(make_tab):
    tab = make_tab({**EN_CFG, "language": "en", "engine": "whisper"}, GIGAAM_OFF)

    button = tab.engine_buttons["gigaam"]
    assert str(button.cget("state")) == "disabled"
    assert "the gigaam package is not installed" in button.cget("text")


def test_a_language_the_engine_cannot_take_disables_it(make_tab):
    tab = make_tab({**EN_CFG, "language": "de", "engine": "whisper"}, BOTH)

    button = tab.engine_buttons["gigaam"]
    assert str(button.cget("state")) == "disabled"
    assert "language not supported" in button.cget("text")


def test_a_click_on_the_engine_row_asks_the_service(make_tab):
    tab = make_tab({**EN_CFG, "language": "en", "engine": "whisper"}, BOTH)

    tab.v_engine.set("gigaam")
    tab._on_engine_pick()

    assert tab.svc.engine_calls == ["gigaam"]


def test_clicking_the_current_engine_asks_nothing(make_tab):
    tab = make_tab({**EN_CFG, "language": "en", "engine": "whisper"}, BOTH)

    tab._on_engine_pick()

    assert tab.svc.engine_calls == []


def test_a_pending_switch_keeps_the_mark_while_the_engine_loads(make_tab):
    tab = make_tab({**EN_CFG, "language": "en", "engine": "whisper"}, BOTH)
    tab.svc.state = "loading"

    tab.v_engine.set("gigaam")
    tab._on_engine_pick()
    tab._refresh_dictation_rows()

    # The first GigaAM load downloads its weights: the mark follows the
    # choice in flight instead of snapping back to the previous engine.
    assert tab.v_engine.get() == "gigaam"
    assert tab.cfg["engine"] == "whisper"

    # Settled: the config now names it, the pending flag goes.
    tab.cfg["engine"] = "gigaam"
    tab.svc.state = "idle"
    tab._refresh_dictation_rows()

    assert tab.v_engine.get() == "gigaam"
    assert tab._engine_pending == ""


def test_gigaam_narrows_the_language_menu_to_the_checkpoint_set(make_tab):
    tab = make_tab({**EN_CFG, "language": "ru", "engine": "gigaam"}, BOTH)

    labels = _labels(tab.lang_menu)
    states = _states(tab.lang_menu)

    # Card-433: the menu is exactly the checkpoint's set (v4 takes ru+en),
    # not LANGS with the rest disabled -- the wider tags belong to
    # Multilingual-v2 and are checked in test_settings_models.py.
    assert len(labels) == 2
    assert states == ["normal", "normal"]
    assert any(label.endswith(config.LANG_NAMES["ru"]) for label in labels)
    assert any(label.endswith(config.LANG_NAMES["en"]) for label in labels)
    assert "ru and en" in tab.lang_note.cget("text")


def test_whisper_keeps_every_language_reachable(make_tab):
    tab = make_tab({**EN_CFG, "language": "ru", "engine": "whisper"}, BOTH)

    assert _states(tab.lang_menu) == ["normal"] * len(config.LANGS)


def test_a_blocked_language_is_never_picked(make_tab):
    tab = make_tab({**EN_CFG, "language": "ru", "engine": "gigaam"}, BOTH)
    before = tab.v_lang.get()

    tab._pick_language("de")

    assert tab.v_lang.get() == before


def test_the_gigaam_row_is_live_whatever_the_dictation_engine(make_tab):
    # The checkpoint chooser belongs to the language-model block (card-457):
    # it manages the inactive engine's model too, so dictation running on
    # Whisper never disables the GigaAM row.
    for engine in ("whisper", "gigaam"):
        tab = make_tab({**EN_CFG, "language": "en", "engine": engine,
                        "gigaam_model": "v4_ctc"}, BOTH)
        assert tab.gigaam_name.cget("text") == tab.tr("gigaam.model.v4_ctc")
        assert (str(tab.language_pickers["gigaam"]["button"].cget("state"))
                == "normal")


def test_the_gigaam_block_names_the_stored_choice(make_tab):
    tab = make_tab({**EN_CFG, "language": "en", "engine": "gigaam",
                    "gigaam_model": "v4_ctc"}, BOTH)

    assert tab.v_gigaam.get() == tab.tr("gigaam.model.v4_ctc")
    assert tab.gigaam_name.cget("text") == tab.tr("gigaam.model.v4_ctc")


def test_a_switch_made_elsewhere_redraws_the_open_tab(make_tab):
    tab = make_tab({**EN_CFG, "language": "en", "engine": "whisper"}, BOTH)
    box = tab.engine_box

    tab.cfg["engine"] = "gigaam"
    tab._refresh_dictation_rows()

    assert tab.v_engine.get() == "gigaam"
    assert tab.gigaam_name.cget("text") == tab.tr("gigaam.model.v4_rnnt")
    assert _states(tab.lang_menu).count("normal") == 2
    # The open tab is reconfigured, never rebuilt.
    assert tab.engine_box is box
    assert tab.win.winfo_exists()
