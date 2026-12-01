"""Settings dialog geometry: the window fits the content and stays on screen.

Regression checks for the wave-5 audit findings ride here too: the module
docstring, the reset coverage and the dictionary/device tabs (F64, F66, F67,
F69). The live tab tests build one tab on a bare Tk root, as in
test_app_profiles_tab.py.
"""
import json
import re
import sys
from pathlib import Path

import pytest
import window_layout as wl

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "app" / "settings_window.py"
LOCALES = ROOT / "app" / "locales"


def _source():
    return SOURCE.read_text(encoding="utf-8")


def _method(text, name):
    block = text[text.index("def " + name):]
    return block.split("\n    def ")[0]


def test_minimum_size_wins_over_small_content():
    assert wl.fit_size(300, 200, 1920, 1080) == (wl.MIN_W, wl.MIN_H)


def test_content_larger_than_minimum_is_kept():
    width = wl.MIN_W + 100
    assert wl.fit_size(width, 600, 1920, 1080) == (width, 600)


def test_tall_content_stops_at_the_preferred_height():
    width = wl.MIN_W + 100
    assert wl.fit_size(width, 3000, 1920, 1080) == (width, wl.PREFERRED_H)


def test_oversized_content_is_clamped_to_the_screen():
    w, h = wl.fit_size(4000, 3000, 1920, 1080)
    assert w == 1920 - wl.SCREEN_MARGIN_X
    assert h <= 1080 - wl.SCREEN_MARGIN_Y


def test_scaled_minimum_and_margins():
    w, h = wl.fit_size(100, 100, 1707, 960, scale=1.5)
    assert (w, h) == (round(wl.MIN_W * 1.5), round(wl.MIN_H * 1.5))
    w, h = wl.fit_size(4000, 4000, 1707, 960, scale=1.5)
    assert w <= 1707 - round(wl.SCREEN_MARGIN_X * 1.5)
    assert h <= 960 - round(wl.SCREEN_MARGIN_Y * 1.5)


def test_centered_on_screen():
    assert wl.place_xy(800, 600, 1920, 1080) == (560, 240)


def test_never_negative_on_a_small_screen():
    assert wl.place_xy(1200, 900, 600, 500) == (0, 0)


# -- F69: the module docstring names every sidebar section -------------------
def test_the_docstring_counts_the_sections_it_lists():
    text = _source()
    docstring = text.split('"""', 2)[1]
    assert "nine sections" in docstring
    pane = _method(text, "_create_panes")
    title_keys = sorted(set(re.findall(r'"tabs\.[a-z]+"', pane)))
    assert len(title_keys) == 9


def test_the_docstring_lists_each_sidebar_section_by_name():
    text = _source()
    docstring = text.split('"""', 2)[1]
    pane = _method(text, "_create_panes")
    catalog = json.loads((LOCALES / "en.json").read_text(encoding="utf-8"))
    for key in sorted(set(re.findall(r'"tabs\.[a-z]+"', pane))):
        name = catalog[key.strip('"')]
        assert name in docstring, (key, name)


# -- F67: reset returns text_rules and http_api to DEFAULTS ------------------
def test_reset_covers_text_rules_and_http_api():
    reset = _method(_source(), "_reset")
    assert 'self.v_text_rules.set(d["text_rules"])' in reset
    assert 'self.v_http.set(d["http_api"])' in reset


def test_defaults_carry_the_two_reset_targets():
    config_src = (ROOT / "app" / "config.py").read_text(encoding="utf-8")
    assert '"text_rules":' in config_src
    assert '"http_api":' in config_src


# -- F64: adding a pair touches only the window draft ------------------------
def test_the_dictionary_draft_is_what_save_writes():
    save = _method(_source(), "_save")
    assert 'c["dictionary"] = dictionary.normalize(self.dictionary)' in save


def test_no_dictionary_add_reads_the_pair_back_from_the_live_config():
    text = _source()
    for name in ("_add_suggestion", "_pair_from_selected"):
        block = _method(text, name)
        assert 'dictionary.normalize(self.cfg.get("dictionary"))' not in block
    assert "add_pair(self.cfg" not in text


# -- the tabs on a live Tk root ----------------------------------------------
def _lazy_modules():
    """settings_window and i18n; this window is Windows-only."""
    if sys.platform != "win32":
        pytest.skip("settings_window uses Windows APIs")
    import i18n
    import settings_window
    return i18n, settings_window


@pytest.fixture(scope="module")
def tk_root():
    if sys.platform != "win32":
        pytest.skip("settings_window uses Windows APIs")
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        # A fresh Tk() right after another module destroyed its root can hit
        # the Tcl interpreter re-init ("invalid command name tcl_findLibrary");
        # one retry clears it, so these rows are checked, not skipped.
        try:
            root = tk.Tk()
        except tk.TclError:
            pytest.skip("no display for a live Tk widget test")
    root.withdraw()
    yield root
    root.destroy()


def _clear_root(root):
    for child in root.winfo_children():
        child.destroy()


def _dictionary_host(root, cfg):
    i18n, settings_window = _lazy_modules()
    tk = pytest.importorskip("tkinter")

    class Host(settings_window.SettingsWindow):
        def __init__(self):
            self.win = root
            self.cfg = cfg
            self.tr = lambda key, **kw: i18n.t(cfg, key, **kw)
            self._px = lambda value: int(round(value))
            self.rows = {}
            self._search_index = []
            self._frame_key = {}
            frame = tk.Frame(root)
            self._frame_key[frame] = "dictionary"
            frame.pack()
            self._build_dictionary_tab(frame)

    return Host()


def _record_host(root, cfg, devices):
    """The record tab alone: the input device moved there (card-407)."""
    import types
    i18n, settings_window = _lazy_modules()
    tk = pytest.importorskip("tkinter")

    class Host(settings_window.SettingsWindow):
        def __init__(self):
            self.win = root
            self.cfg = cfg
            self.tr = lambda key, **kw: i18n.t(cfg, key, **kw)
            self._px = lambda value: int(round(value))
            self.rows = {}
            self._search_index = []
            self._frame_key = {}
            self.svc = types.SimpleNamespace(
                input_device_names=lambda: list(devices))
            frame = tk.Frame(root)
            self._frame_key[frame] = "record"
            frame.pack()
            self._build_record_tab(frame)

    return Host()


class _FakeStatus:
    def __init__(self):
        self.text = None

    def configure(self, **kw):
        self.text = kw.get("text")


@pytest.fixture()
def dictionary_tab(tk_root, monkeypatch):
    _i18n, settings_window = _lazy_modules()
    monkeypatch.setattr(settings_window.dictlearn, "suggestions",
                        lambda: [{"from": "vibra", "to": "VibeForma",
                                  "count": 3}])
    cfg = {"locale": "en", "dictionary": [{"from": "old", "to": "Old"}],
           "snippets": [], "app_profiles": []}
    host = _dictionary_host(tk_root, cfg)
    yield host
    _clear_root(tk_root)


def _draft_pairs(host):
    return {entry["from"]: entry["to"] for entry in host.dictionary}


def test_adding_a_suggestion_pair_leaves_the_live_config_as_is(dictionary_tab):
    host = dictionary_tab
    saved = host.cfg["dictionary"]
    host.dictionary = host.dictionary + [{"from": "teh", "to": "the"}]
    host.sug_list.selection_set(0)
    host._add_suggestion()
    assert host.cfg["dictionary"] is saved
    assert host.cfg["dictionary"] == [{"from": "old", "to": "Old"}]


def test_adding_a_suggestion_pair_keeps_unsaved_draft_edits(dictionary_tab):
    host = dictionary_tab
    host.dictionary = host.dictionary + [{"from": "teh", "to": "the"}]
    host.sug_list.selection_set(0)
    host._add_suggestion()
    assert _draft_pairs(host) == {"old": "Old", "teh": "the",
                                  "vibra": "VibeForma"}
    assert host.dic_list.get("end") == "vibra  ->  VibeForma"


def test_adding_a_suggestion_pair_replaces_the_draft_entry_in_place(
        dictionary_tab):
    host = dictionary_tab
    host.dictionary = [{"from": "Vibra", "to": "stale"}]
    host.sug_list.selection_set(0)
    host._add_suggestion()
    assert host.dictionary == [{"from": "vibra", "to": "VibeForma"}]


def test_pair_from_history_goes_to_the_draft_not_the_config(
        dictionary_tab, monkeypatch):
    _i18n, settings_window = _lazy_modules()
    host = dictionary_tab
    host.his_status = _FakeStatus()
    host._selected_history = lambda: ("0", {"text": "use the mic"})
    seen = {}

    def fake_dialog(parent, tr, from_text, cfg=None, save=None):
        seen["cfg"] = cfg
        seen["save"] = save
        seen["from_text"] = from_text
        return settings_window.dictlearn.add_pair(cfg, save, "mic", "Mike")

    monkeypatch.setattr(settings_window.dictlearn, "pair_dialog", fake_dialog)
    host.dictionary = host.dictionary + [{"from": "teh", "to": "the"}]
    host._pair_from_selected()
    assert seen["cfg"] is not host.cfg
    assert seen["save"] is not None
    assert seen["from_text"] == "use the mic"
    assert host.cfg["dictionary"] == [{"from": "old", "to": "Old"}]
    assert _draft_pairs(host) == {"old": "Old", "teh": "the", "mic": "Mike"}


def test_pair_from_history_cancelling_changes_nothing(dictionary_tab,
                                                      monkeypatch):
    _i18n, settings_window = _lazy_modules()
    host = dictionary_tab
    host.his_status = _FakeStatus()
    host._selected_history = lambda: ("0", {"text": "use the mic"})
    before = [dict(entry) for entry in host.dictionary]
    monkeypatch.setattr(settings_window.dictlearn, "pair_dialog",
                        lambda *args, **kw: False)
    host._pair_from_selected()
    assert host.dictionary == before


# -- F66: a saved device that is absent is kept, not erased ------------------
def _saved_device(root, input_device, devices):
    host = _record_host(root, {"locale": "en",
                               "input_device": input_device}, devices)
    try:
        # The exact expression _save uses to resolve the dropdown value.
        chosen = host._device_by_name.get(
            host.v_device.get(), host.v_device.get()).strip()
        return host.v_device.get(), chosen, host._device_default
    finally:
        _clear_root(root)


def test_a_missing_device_stays_listed_under_its_own_name(tk_root):
    shown, chosen, default_label = _saved_device(
        tk_root, "USB Mic", ["Built-in Mic"])
    assert shown == "USB Mic"
    assert shown != default_label
    assert chosen == "USB Mic"


def test_a_present_device_is_selected_by_name(tk_root):
    shown, chosen, _default_label = _saved_device(
        tk_root, "Built-in Mic", ["Built-in Mic"])
    assert shown == "Built-in Mic"
    assert chosen == "Built-in Mic"


def test_an_empty_device_stays_the_system_default(tk_root):
    shown, chosen, default_label = _saved_device(tk_root, "", ["Built-in Mic"])
    assert shown == default_label
    assert chosen == ""


def _model_tab_host(root, cfg, models_dir, monkeypatch):
    """The Model tab built live on a bare root, over a temp models folder."""
    import types
    i18n, settings_window = _lazy_modules()
    tk = pytest.importorskip("tkinter")
    monkeypatch.setattr(settings_window, "MODELS_DIR", str(models_dir))

    class Host(settings_window.SettingsWindow):
        def __init__(self):
            self.win = root
            self.cfg = cfg
            self.tr = lambda key, **kw: i18n.t(cfg, key, **kw)
            self._px = lambda value: int(round(value))
            self.rows = {}
            self._search_index = []
            self._frame_key = {}
            self.log = types.SimpleNamespace(
                debug=lambda *a: None, exception=lambda *a: None)
            self.svc = types.SimpleNamespace(
                live={}, pending_model_update={}, model_update_state="idle",
                engine_choices=lambda: [("whisper", "Whisper", True),
                                        ("gigaam", "GigaAM", True)],
                input_device_names=lambda: ["Built-in Mic"])
            frame = tk.Frame(root)
            self._frame_key[frame] = "model"
            frame.pack()
            self._build_model_tab(frame)

    return Host()


def test_the_model_tab_builds_live_with_two_pickers(tk_root, tmp_path,
                                                    monkeypatch):
    """The whole Model tab builds on a live root and draws both pickers.

    A regression check that the two per-engine dropdowns are wired into the
    tab without breaking the build (card-457): every engine has one picker
    over its catalog with a size, the leftover list stands beside them, and
    the active-model blocks still exist.
    """
    i18n, settings_window = _lazy_modules()
    import model_catalog
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf-cache"))
    cfg = {"locale": "en", "language": "en", "engine": "whisper",
           "model": "large-v3-turbo", "gigaam_model": "v4_rnnt",
           "model_folders": []}
    host = _model_tab_host(tk_root, cfg, tmp_path / "models", monkeypatch)
    try:
        assert set(host.language_pickers) == {"whisper", "gigaam"}
        for engine in ("whisper", "gigaam"):
            menu = host.language_pickers[engine]["menu"]
            end = menu.index("end")
            labels = ([str(menu.entrycget(i, "label"))
                       for i in range(end + 1)] if end is not None else [])
            assert len(labels) == len(model_catalog.for_engine(engine))
            for entry, label in zip(model_catalog.for_engine(engine), labels,
                                    strict=True):
                assert entry.id in label
                assert i18n.t(cfg, "model.size_gb", gb=entry.gb) in label
        assert hasattr(host, "other_model_rows")
        # The tab still builds on the live window; the header pill is drawn.
        assert host.win.winfo_exists()
        assert hasattr(host, "whisper_box") and hasattr(host, "gigaam_box")
    finally:
        _clear_root(tk_root)


# -- the Whisper state line without a model (card-451) -----------------------
def test_the_whisper_state_line_names_the_missing_choice():
    """The active-model block has one state line; on an empty model it must
    name the missing choice instead of reading a disk state for no model."""
    update = _method(_source(), "_update_model_desc")
    assert "settings.whisper_not_selected" in update
    assert "model_state_key" in update   # a real pick still reads its files
