"""T7: hotkey validation, safe defaults, and the microphone test path.

No tkinter, no pynput, no model: the pure helpers and the service's test
branch are checked with substituted transcribers and modules.
"""
import logging
import pathlib
import re
import sys
import threading
import types

import keymap
import main
import onboarding
import pytest

# Names pynput resolves inside brackets; a bare character is any single letter.
PYNPUT_NAMES = {
    "alt", "alt_gr", "backspace", "caps_lock", "cmd", "ctrl", "delete",
    "down", "end", "enter", "esc", "home", "insert", "left", "meta", "num_lock",
    "pause", "print", "right", "scroll_lock", "shift", "space", "super", "tab",
    "up",
    *(f"f{number}" for number in range(1, 26)),
}


@pytest.fixture(autouse=True)
def fake_keyboard(monkeypatch):
    """A deterministic pynput backend: other test files substitute their own.

    The rule is pynput's own: a single character bare, a known name inside
    brackets, nothing else. A permissive stand-in would let a bracketed
    letter through and the wizard would never see what the backend refuses.
    """
    keyboard = types.ModuleType("pynput.keyboard")

    class HotKey:
        @staticmethod
        def parse(combo):
            if not combo:
                raise ValueError(combo)
            parts = combo.split("+")
            for part in parts:
                if len(part) == 1:
                    continue
                if (len(part) > 2 and part[0] == "<" and part[-1] == ">"
                        and part[1:-1] in PYNPUT_NAMES):
                    continue
                raise ValueError(combo)
            return parts

    keyboard.HotKey = HotKey
    pynput = types.ModuleType("pynput")
    pynput.keyboard = keyboard
    monkeypatch.setitem(sys.modules, "pynput", pynput)
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard)


class FakeASR:
    def __init__(self, text):
        self.text = text

    def transcribe(self, buf, verbose=True):
        return self.text


class FakeRec:
    def had_speech(self):
        return True


def make_service(text="hello"):
    svc = main.Service.__new__(main.Service)
    svc.cfg = {"notify_text": False}
    svc.log = logging.getLogger("test-onboarding")
    svc.live = {"state": main.STATE_PROCESSING, "partial": "",
                "level": 0.0, "test_text": "", "test_state": ""}
    svc.state = main.STATE_PROCESSING
    svc._state_lock = threading.Lock()
    svc._cancel_evt = threading.Event()
    svc.cancel_watcher = None
    svc.tray = None
    svc.pending_update = None
    svc._update_busy = False
    svc._running = True
    svc._test_mode = True
    svc.asr = FakeASR(text)
    return svc


def test_valid_combo_is_accepted():
    ok, code, warning = onboarding.validate_hotkey("ctrl+alt+space")
    assert ok is True
    assert code == "ok"
    assert warning == ""


def test_modifiers_only_is_rejected():
    ok, code, _warning = onboarding.validate_hotkey("ctrl+alt+shift")
    assert ok is False
    assert code == "modifiers_only"


def test_empty_hotkey_is_rejected():
    assert onboarding.validate_hotkey("") == (False, "empty", "")
    assert onboarding.validate_hotkey("  +  ") == (False, "empty", "")


def test_reserved_combo_is_warned():
    ok, code, warning = onboarding.validate_hotkey("Alt+F4")
    assert ok is True
    assert code == "ok"
    assert warning == "conflict"


def test_two_keys_are_rejected():
    ok, code, _warning = onboarding.validate_hotkey("ctrl+a+b")
    assert ok is False
    assert code == "invalid"


def test_normalize_hotkey():
    assert onboarding.normalize_hotkey("Alt+Ctrl+Space") == "ctrl+alt+space"
    assert onboarding.normalize_hotkey("ctrl+ctrl+alt+x") == "ctrl+alt+x"
    assert onboarding.normalize_hotkey("") == ""


def test_onboarding_needed_by_default():
    assert onboarding.needed({}) is True
    assert onboarding.needed({"onboarding_done": False}) is True
    assert onboarding.needed({"onboarding_done": True}) is False


def test_apply_choices_falls_back_to_safe_values():
    out = onboarding.apply_choices(
        {"hotkey": "ctrl+alt+space", "language": "ru"},
        language="xx", hotkey="ctrl+alt", locale="ru")
    assert out["language"] == "en"
    assert out["hotkey"] == "ctrl+alt+space"
    assert out["locale"] == "ru"
    assert out["onboarding_done"] is True


def test_skip_keeps_current_values():
    cfg = {"hotkey": "ctrl+shift+f9", "language": "de",
           "input_device": "USB Mic", "locale": "auto"}
    out = onboarding.apply_choices(cfg, {})
    assert out["hotkey"] == "ctrl+shift+f9"
    assert out["language"] == "de"
    assert out["input_device"] == "USB Mic"
    assert out["onboarding_done"] is True


def test_mic_test_does_not_insert(monkeypatch):
    bomb = types.ModuleType("insert")

    def _forbidden(*args, **kwargs):
        raise AssertionError("the microphone test must not insert text")

    bomb.insert_text = _forbidden
    monkeypatch.setitem(sys.modules, "insert", bomb)
    svc = make_service("hello world")

    main.Service._transcribe_worker(svc, b"audio", FakeRec())

    assert svc.live["test_text"] == "hello world"
    assert svc.live["test_state"] == "done"
    assert svc._test_mode is False
    assert svc.state == main.STATE_IDLE


def test_mic_test_empty_is_reported(monkeypatch):
    bomb = types.ModuleType("insert")
    bomb.insert_text = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("no insertion"))
    monkeypatch.setitem(sys.modules, "insert", bomb)
    svc = make_service("")

    main.Service._transcribe_worker(svc, b"audio", FakeRec())

    assert svc.live["test_text"] == ""
    assert svc.live["test_state"] == "empty"
    assert svc._test_mode is False


# -- combo aliases ---------------------------------------------------------
# The wizard must take the names a person types ("control", "win", "escape")
# and canonicalize them the same way app/hotkey.py does, from the same table.


def test_validate_hotkey_accepts_hotkey_aliases():
    assert onboarding.validate_hotkey("control+alt+space") == (True, "ok", "")
    assert onboarding.validate_hotkey("win+escape") == (True, "ok", "")


def test_hotkey_aliases_normalize_to_canonical_combos():
    assert onboarding.normalize_hotkey("control+alt+space") == "ctrl+alt+space"
    assert onboarding.normalize_hotkey("win+escape") == "cmd+esc"
    assert onboarding.normalize_hotkey("shift+return") == "shift+enter"


def test_reserved_warning_keeps_hotkey_aliases():
    ok, code, warning = onboarding.validate_hotkey("win+l")
    assert ok is True
    assert code == "ok"
    assert warning == "conflict"


def test_onboarding_imports_no_pynput_for_hotkey_aliases():
    import ast
    import pathlib

    source = pathlib.Path(onboarding.__file__).read_text(encoding="utf-8")
    imported = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert "pynput" not in imported


# -- single-letter keys (F61) ---------------------------------------------
# pynput parses a bare character and a bracketed name only: "<ctrl>+<shift>+<v>"
# is refused, so a plain Ctrl+Shift+V read as invalid in the wizard, the
# settings and the doctor, which all go through validate_hotkey.


def test_combo_to_pynput_leaves_single_letters_bare():
    assert keymap.combo_to_pynput("ctrl+shift+v") == "<ctrl>+<shift>+v"
    assert keymap.combo_to_pynput("cmd+l") == "<cmd>+l"
    assert keymap.combo_to_pynput("Control+Alt+Space") == "<ctrl>+<alt>+<space>"
    assert keymap.combo_to_pynput("shift+f9") == "<shift>+<f9>"


def test_letter_combos_validate():
    assert onboarding.validate_hotkey("ctrl+shift+v") == (True, "ok", "")
    assert onboarding.validate_hotkey("Ctrl+Shift+V") == (True, "ok", "")
    assert onboarding.validate_hotkey("cmd+v") == (True, "ok", "")
    assert onboarding.validate_hotkey("alt+x") == (True, "ok", "")


def test_bracketed_letter_is_refused_by_the_backend():
    # The wizard's refusal of a bracketed letter comes from pynput, not its own
    # rules: this is what the fixed combo_to_pynput no longer produces.
    from pynput import keyboard

    assert keyboard.HotKey.parse("<ctrl>+v")
    with pytest.raises(ValueError):
        keyboard.HotKey.parse("<ctrl>+<v>")


def test_letter_combo_survives_apply_choices():
    out = onboarding.apply_choices({}, hotkey="ctrl+shift+v")
    assert out["hotkey"] == "ctrl+shift+v"
    out = onboarding.apply_choices({"hotkey": "ctrl+alt+space"},
                                   hotkey="cmd+j")
    assert out["hotkey"] == "cmd+j"


def test_a_non_ascii_letter_keeps_being_refused():
    # U+0444 (Cyrillic small ef) keeps its brackets, so pynput still refuses
    # it and a hand-edited combo on another layout falls back to the default.
    letter = chr(0x0444)  # Cyrillic small ef: chr() keeps the code ASCII
    assert keymap.combo_to_pynput("ctrl+" + letter) == "<ctrl>+<" + letter + ">"
    assert onboarding.validate_hotkey("ctrl+" + letter) == (False, "invalid", "")


# -- the microphone test must not freeze the window (F62) -----------------


class FakeWidget:
    def __init__(self, **options):
        self.options = dict(options)

    def configure(self, **options):
        self.options.update(options)

    def cget(self, key):
        return self.options.get(key, "")

    def pack(self, *args, **kwargs):
        return self


class FakeVar:
    def __init__(self, value=""):
        self.value = value

    def set(self, value):
        self.value = value

    def get(self):
        return self.value


class FakeTk:
    """Just enough of the tk module for one wizard step builder."""

    def __init__(self):
        self.menus = []

    def StringVar(self, value=""):  # the tk spelling
        return FakeVar(value)

    def Label(self, *args, **kwargs):
        return FakeWidget(**kwargs)

    def Button(self, *args, **kwargs):
        return FakeWidget(**kwargs)

    def OptionMenu(self, _parent, var, *names, command=None):
        menu = FakeWidget(var=var, names=list(names), command=command)
        self.menus.append(menu)
        return menu


WORDS = {
    "onboarding.level": "Level: {pct}%",
    "onboarding.stop": "Stop",
    "onboarding.test": "Test microphone",
    "onboarding.test_empty": "No speech heard",
    "onboarding.test_failed": "Microphone unavailable",
    "onboarding.test_hint": "Say a short phrase",
    "onboarding.test_recording": "Recording",
    "onboarding.test_wait": "Wait",
    "settings.device": "Device",
    "settings.device_default": "System default",
}


class FakeMicSvc:
    """Records the thread each service call runs on; can block inside them."""

    def __init__(self, inside=None, release=None, devices=("USB Mic",)):
        self.live = {"test_state": "", "test_text": "", "level": 0.0}
        self.inside = inside
        self.release = release
        self.devices = list(devices)
        self.calls = []

    def input_device_names(self):
        return list(self.devices)

    def _enter(self, name):
        self.calls.append((name, threading.get_ident()))
        if self.inside is not None:
            self.inside.set()
        if self.release is not None:
            assert self.release.wait(5)

    def start_mic_test(self):
        self._enter("start")
        self.live["test_state"] = "recording"
        return True

    def stop_mic_test(self):
        self._enter("stop")
        self.live["test_state"] = "done"


def make_window(svc, choices=None):
    window = object.__new__(onboarding.OnboardingWindow)
    window.svc = svc
    window.live = svc.live
    window.tr = lambda key, **kw: WORDS[key].format(**kw) if kw else WORDS[key]
    window.choices = {"input_device": ""} if choices is None else choices
    window.body = FakeWidget()
    window.note = FakeWidget()
    window.v_level = FakeVar()
    window.btn_test = FakeWidget(text="")
    window.test_lbl = FakeWidget(text="")
    window._test_thread = None
    return window


def test_mic_test_start_runs_off_the_tk_thread():
    inside = threading.Event()
    release = threading.Event()
    svc = FakeMicSvc(inside=inside, release=release)
    window = make_window(svc)
    try:
        window._toggle_test()
        assert inside.wait(5), "the button must hand the call to a thread"
        assert svc.calls[0][0] == "start"
        assert svc.calls[0][1] != threading.get_ident()
        assert window.test_lbl.options["text"] == WORDS["onboarding.test_wait"]
    finally:
        release.set()
    window._test_thread.join(5)
    assert svc.live["test_state"] == "recording"


def test_mic_test_stop_runs_off_the_tk_thread():
    inside = threading.Event()
    release = threading.Event()
    svc = FakeMicSvc(inside=inside, release=release)
    svc.live["test_state"] = "recording"
    window = make_window(svc)
    try:
        window._toggle_test()
        assert inside.wait(5)
        assert svc.calls[0][0] == "stop"
        assert svc.calls[0][1] != threading.get_ident()
    finally:
        release.set()
    window._test_thread.join(5)
    assert svc.live["test_state"] == "done"


def test_mic_test_button_ignores_a_repeat_while_a_call_is_in_flight():
    inside = threading.Event()
    release = threading.Event()
    svc = FakeMicSvc(inside=inside, release=release)
    window = make_window(svc)
    try:
        window._toggle_test()
        assert inside.wait(5)
        first = window._test_thread
        window._toggle_test()
        window._toggle_test()
        assert window._test_thread is first
    finally:
        release.set()
    first.join(5)
    assert [name for name, _ident in svc.calls] == ["start"]


# -- the level percent follows the panel scale (F63) ----------------------


def test_level_percent_uses_the_panel_scale():
    assert onboarding.level_percent(0.0) == 0
    assert onboarding.level_percent(0.01) == 12
    assert onboarding.level_percent(0.08) == 96
    assert onboarding.level_percent(0.2) == 100
    assert onboarding.level_percent(None) == 0


def test_wizard_shows_the_panel_percent():
    svc = FakeMicSvc()
    svc.live["test_state"] = "recording"
    svc.live["level"] = 0.08
    window = make_window(svc)
    window._show_test()
    assert window.v_level.value == "Level: 96%"
    assert window.btn_test.options["text"] == WORDS["onboarding.stop"]
    assert window.test_lbl.options["text"] == WORDS["onboarding.test_recording"]


def test_wizard_idle_shows_zero_percent():
    svc = FakeMicSvc()
    svc.live["test_state"] = "done"
    svc.live["test_text"] = "hello"
    window = make_window(svc)
    window._show_test()
    assert window.v_level.value == "Level: 0%"
    assert window.test_lbl.options["text"] == "hello"


def test_level_gain_is_the_gain_the_panel_bar_uses():
    source = (pathlib.Path(onboarding.__file__).parent / "hud.py").read_text(
        encoding="utf-8")
    match = re.search(r'"level", 0\.0\)\) \* ([0-9.]+)', source)
    assert match, "the panel level scale moved; re-read app/hud.py"
    assert float(match.group(1)) == onboarding.LEVEL_GAIN


# -- the system device is labelled (F68) ----------------------------------


def test_microphone_step_labels_the_system_device():
    svc = FakeMicSvc(devices=("USB Mic", "Headset"))
    window = make_window(svc)
    tk = FakeTk()
    window._build_microphone(tk)
    assert tk.menus[0].options["names"] == ["System default", "USB Mic",
                                           "Headset"]
    assert window.v_dev.value == "System default"


def test_microphone_step_maps_the_label_back_to_empty():
    svc = FakeMicSvc(devices=("USB Mic", "Headset"))
    window = make_window(svc)
    tk = FakeTk()
    window._build_microphone(tk)
    command = tk.menus[0].options["command"]
    window.v_dev.value = "Headset"
    command("Headset")
    assert window.choices["input_device"] == "Headset"
    window.v_dev.value = "System default"
    command("System default")
    assert window.choices["input_device"] == ""


def test_microphone_step_shows_the_saved_device():
    svc = FakeMicSvc(devices=("USB Mic",))
    window = make_window(svc, choices={"input_device": "USB Mic"})
    tk = FakeTk()
    window._build_microphone(tk)
    assert window.v_dev.value == "USB Mic"


def test_microphone_step_falls_back_when_a_saved_device_is_gone():
    svc = FakeMicSvc(devices=("USB Mic",))
    window = make_window(svc, choices={"input_device": "Old Mic"})
    tk = FakeTk()
    window._build_microphone(tk)
    assert window.v_dev.value == "System default"
