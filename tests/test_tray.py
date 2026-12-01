"""Tray menu structure: device, model and language items must open submenus.

pystray shows a submenu only when a menu item's action is a Menu instance:
an action that merely returns a list of items is called and thrown away, so
the click does nothing. These tests read the built menu back and assert the
submenu contract, the labels, the actions and the lazy rebuild.
"""
from __future__ import annotations

import importlib
import logging
import sys
import types

import pytest

try:
    import pystray
except ImportError:
    pystray = None


def _fake_pystray() -> types.ModuleType:
    """A stand-in with the menu semantics of pystray 0.19.

    Used only where pystray itself cannot be used: not installed, or no tray
    backend for the platform. It copies the two rules the finding is about -
    ``submenu`` is the action only when that action is a Menu, and a Menu
    built from a single callable re-reads its items on every walk.
    """
    module = types.ModuleType("pystray")

    def resolve(value, *args):
        return value(*args) if callable(value) else value

    class Menu:
        def __init__(self, *items):
            self._items = tuple(items)

        @property
        def items(self):
            if (len(self._items) == 1
                    and not isinstance(self._items[0], MenuItem)
                    and callable(self._items[0])):
                return self._items[0]()
            return self._items

        @property
        def visible(self):
            return bool(self._visible_items())

        def _visible_items(self):
            return tuple(item for item in self.items if item.visible)

        def __iter__(self):
            return iter(self._visible_items())

    class MenuItem:
        def __init__(self, text, action=None, checked=None, radio=False,
                     default=False, visible=True, enabled=True):
            self._text = text
            self._action = action
            self._visible = visible
            self._enabled = enabled

        @property
        def text(self):
            return resolve(self._text, self)

        @property
        def visible(self):
            if isinstance(self._action, Menu):
                return resolve(self._visible, self) and self._action.visible
            return resolve(self._visible, self)

        @property
        def enabled(self):
            return resolve(self._enabled, self)

        @property
        def submenu(self):
            return self._action if isinstance(self._action, Menu) else None

        def __call__(self, icon):
            if isinstance(self._action, Menu):
                return None
            if self._action is None:
                return None
            return self._action(icon, self)

    Menu.SEPARATOR = MenuItem("- - - -", None)

    class Icon:
        def __init__(self, name="icon", icon=None, title="", menu=None,
                     **kwargs):
            self.name = name
            self.icon = icon
            self.title = title
            self.menu = menu

        def run(self, *args, **kwargs):
            raise AssertionError("a test must not start the tray loop")

        def run_detached(self, *args, **kwargs):
            raise AssertionError("a test must not start the tray loop")

        def stop(self, *args, **kwargs):
            pass

        def notify(self, *args, **kwargs):
            pass

    module.Menu = Menu
    module.MenuItem = MenuItem
    module.Icon = Icon
    return module


if pystray is None or sys.platform != "win32":
    # The real Icon registers win32 window classes; elsewhere the stand-in
    # carries the same menu contract without a desktop.
    pystray = _fake_pystray()
    sys.modules["pystray"] = pystray

try:
    import PIL  # noqa: F401
except ImportError:
    # Pillow draws the tray image; the CI dev environment has no Pillow and
    # the menu contract never touches a pixel. A minimal stand-in keeps the
    # module importable there, like the pystray one above.
    pil = types.ModuleType("PIL")
    pil_image = types.ModuleType("PIL.Image")
    pil_draw = types.ModuleType("PIL.ImageDraw")

    class _BlankImage:
        def paste(self, *args, **kwargs):
            return None

        def resize(self, *args, **kwargs):
            return self

    def _new(*args, **kwargs):
        return _BlankImage()

    def _open(*args, **kwargs):
        raise OSError("no image file in the stand-in")

    class _BlankDraw:
        """Any drawing call is a no-op: the tests read the menu, not pixels."""

        def __getattr__(self, name):
            return lambda *a, **k: None

    pil_image.new = _new
    pil_image.open = _open
    pil_image.Image = _BlankImage
    pil_draw.Draw = lambda *args, **kwargs: _BlankDraw()
    pil.Image = pil_image
    pil.ImageDraw = pil_draw
    sys.modules["PIL"] = pil
    sys.modules["PIL.Image"] = pil_image
    sys.modules["PIL.ImageDraw"] = pil_draw

tray = importlib.import_module("tray")

SUBMENU_KEYS = ("tray.input_device", "tray.model", "tray.engine", "tray.lang")


class StubService:
    """The part of the running service the tray menu reads and calls."""

    def __init__(self):
        self.cfg = {"language": "ru", "hotkey": "F2"}
        self.state = "idle"
        self.pending_update = None
        self.devices = ["Mic One", "Mic Two"]
        self.model = "small"
        self.engine = "whisper"
        self.engine_items = [
            ("whisper", "Whisper", True),
            ("gigaam", "GigaAM (RU/EN)", True),
        ]
        self.calls: list[tuple[str, str]] = []

    def tr(self, key, **values):
        return key

    def input_device_names(self):
        return list(self.devices)

    def is_current_device(self, name):
        return name == self.devices[0]

    def set_device_by_name(self, name):
        self.calls.append(("device", name))

    def current_model(self):
        return self.model

    def set_model(self, name):
        self.calls.append(("model", name))

    def current_engine(self):
        return self.engine

    def engine_choices(self):
        return list(self.engine_items)

    def set_engine(self, name):
        self.calls.append(("engine", name))

    def set_gigaam_model(self, name):
        self.calls.append(("gigaam_model", name))

    def set_language(self, code):
        self.calls.append(("lang", code))

    def __getattr__(self, name):
        # The other menu entries open dialogs this test never reaches.
        return lambda *args, **values: None


@pytest.fixture
def menu():
    service = StubService()
    icon = tray.Tray(service, logging.getLogger("test_tray")).icon
    yield service, icon.menu
    # pystray registers a window class named after id(icon) at construction
    # and unregisters it only in the run() loop this test never starts. The
    # icon is garbage after the test, and a later object can reuse its id()
    # while the class is still registered: RegisterClassEx then answers 1410
    # ("class already exists") and the tray fixture breaks at random. Release
    # the class with the icon.
    unregister = getattr(icon, "_unregister_class", None)
    atom = getattr(icon, "_atom", None)
    if unregister is not None and atom is not None:
        unregister(atom)


def pick(menu, key):
    """The one item of this menu labelled with this i18n key."""
    matches = [item for item in menu if item.text == key]
    assert len(matches) == 1, key
    return matches[0]


@pytest.mark.parametrize("key", SUBMENU_KEYS)
def test_the_picks_carry_a_pystray_menu(menu, key):
    """Without a Menu as the action pystray shows no submenu at all."""
    item = pick(menu[1], key)
    assert isinstance(item.submenu, pystray.Menu)
    assert item.submenu.visible
    children = list(item.submenu)
    assert children
    assert all(isinstance(child, pystray.MenuItem) for child in children)


def test_device_submenu_lists_devices_and_selects_one(menu):
    service, root = menu
    children = list(pick(root, "tray.input_device").submenu)
    for child, name in zip(children, service.devices, strict=True):
        assert name in child.text
    children[1](None)
    assert service.calls == [("device", "Mic Two")]


def test_device_submenu_marks_the_active_device(menu):
    service, root = menu
    children = list(pick(root, "tray.input_device").submenu)
    assert children[0].text.endswith(service.devices[0])
    assert children[0].text != service.devices[0]
    assert children[1].text == service.devices[1]


def test_device_submenu_names_the_devices_of_the_next_opening(menu):
    service, root = menu
    service.devices = ["Alone"]
    children = list(pick(root, "tray.input_device").submenu)
    assert len(children) == 1
    assert "Alone" in children[0].text


def test_device_submenu_without_devices_is_an_unusable_placeholder(menu):
    service, root = menu
    service.devices = []
    children = list(pick(root, "tray.input_device").submenu)
    assert [child.text for child in children] == ["tray.no_devices"]
    assert not children[0].enabled


def _whisper_items(children):
    return list(children)[:len(tray.MODELS)]


def _gigaam_items(children):
    return [child for child in children if "gigaam.model." in child.text]


def test_model_submenu_lists_the_catalog_and_switches_model(menu):
    service, root = menu
    children = _whisper_items(pick(root, "tray.model").submenu)
    for child, name in zip(children, tray.MODELS, strict=True):
        assert child.text.endswith(name)
    children[0](None)
    assert service.calls == [("model", tray.MODELS[0])]


def test_model_submenu_marks_the_current_model(menu):
    service, root = menu
    children = _whisper_items(pick(root, "tray.model").submenu)
    current = list(tray.MODELS).index(service.model)
    assert children[current].text != tray.MODELS[current]
    assert children[current].text.endswith(tray.MODELS[current])
    assert [child.text for i, child in enumerate(children) if i != current] == [
        name for i, name in enumerate(tray.MODELS) if i != current]


def test_model_submenu_names_the_gigaam_checkpoints_and_switches(menu):
    service, root = menu
    children = _gigaam_items(pick(root, "tray.model").submenu)
    import model_catalog
    ids = [entry.id for entry in model_catalog.for_engine("gigaam")]
    assert len(children) == len(ids)
    for child, checkpoint in zip(children, ids, strict=True):
        assert checkpoint in child.text
    children[1](None)
    assert service.calls == [("gigaam_model", ids[1])]


def test_model_submenu_marks_the_active_gigaam_checkpoint(menu):
    service, root = menu
    service.cfg["gigaam_model"] = "v4_ctc"
    children = _gigaam_items(pick(root, "tray.model").submenu)
    marked = [child.text for child in children if child.text.startswith("•")]
    assert len(marked) == 1
    assert "v4_ctc" in marked[0]


def test_engine_submenu_lists_engines_and_switches(menu):
    service, root = menu
    children = list(pick(root, "tray.engine").submenu)
    assert len(children) == len(service.engine_items)
    for child, (_engine_id, label, _ok) in zip(
            children, service.engine_items, strict=True):
        assert child.text.endswith(label)
    children[1](None)
    assert service.calls == [("engine", service.engine_items[1][0])]


def test_engine_submenu_marks_the_current_engine(menu):
    service, root = menu
    children = list(pick(root, "tray.engine").submenu)
    current = [e for e, _l, _ok in service.engine_items].index(service.engine)
    assert children[current].text != service.engine_items[current][1]
    assert children[current].text.endswith(service.engine_items[current][1])
    others = [child.text for i, child in enumerate(children) if i != current]
    assert others == [label for i, (_e, label, _ok)
                      in enumerate(service.engine_items) if i != current]


def test_engine_submenu_disables_an_unavailable_engine(menu):
    service, root = menu
    service.engine_items = [
        ("whisper", "Whisper", True),
        ("gigaam",
         "GigaAM (RU/EN) \u2014 the gigaam package is not installed", False),
    ]
    children = list(pick(root, "tray.engine").submenu)
    assert children[0].enabled
    assert not children[1].enabled


def test_language_submenu_quick_codes_and_switch(menu):
    service, root = menu
    children = list(pick(root, "tray.lang").submenu)
    assert len(children) == len(tray.LANG_QUICK)
    children[0](None)
    assert service.calls == [("lang", tray.LANG_QUICK[0])]


def test_language_submenu_follows_the_configured_language(menu):
    service, root = menu
    code = tray.LANG_QUICK[2]
    service.cfg["language"] = code
    children = list(pick(root, "tray.lang").submenu)
    name = tray.LANG_NAMES[code]
    assert children[2].text.endswith(name) and children[2].text != name
    assert children[1].text == tray.LANG_NAMES[tray.LANG_QUICK[1]]


def test_plain_actions_are_still_not_submenus(menu):
    _, root = menu
    assert pick(root, "tray.settings").submenu is None


# -- card-354 F89: a failed tray model switch keeps dictation alive -----------


def test_failed_model_switch_returns_to_idle_not_error(monkeypatch):
    """The service must stay idle when a tray switch fails.

    The failed switch keeps the previous model serving and leaves the config
    name as it was, so the worker returns to idle like the settings and
    engine paths do; an error state would mute the hotkey ("Model is not
    ready yet") for a model that still works.
    """
    import time
    import types

    import vibeforma.settings_ops as settings_ops

    import vibeforma

    monkeypatch.setattr(settings_ops, "save", lambda cfg: None)
    notified: list[str] = []
    states: list[str] = []
    ops = settings_ops.SettingsOps()
    ops.cfg = {"model": "small", "locale": "en"}
    ops.log = logging.getLogger("test_tray")
    ops.tray = types.SimpleNamespace(notify=notified.append)

    def failed_switch(name):
        raise RuntimeError("weights are broken")

    ops.asr = types.SimpleNamespace(switch_model=failed_switch)
    ops.state = settings_ops.STATE_IDLE
    ops._set_state = states.append
    ops.tr = lambda key, **kw: key

    ops.set_model("large")

    deadline = time.time() + 5
    while (len(states) < 2 or not notified) and time.time() < deadline:
        time.sleep(0.02)
    assert states == [settings_ops.STATE_LOADING, settings_ops.STATE_IDLE]
    assert vibeforma.STATE_ERROR not in states
    assert notified == ["notify.model_failed"]
    assert ops.cfg["model"] == "small"


def test_successful_model_switch_reports_the_new_model(monkeypatch):
    """The same worker on success: idle, the old model kept, no error."""
    import time
    import types

    import vibeforma.settings_ops as settings_ops

    monkeypatch.setattr(settings_ops, "save", lambda cfg: None)
    notified: list[str] = []
    states: list[str] = []
    ops = settings_ops.SettingsOps()
    ops.cfg = {"model": "small", "locale": "en"}
    ops.log = logging.getLogger("test_tray")
    ops.tray = types.SimpleNamespace(notify=notified.append)

    def switch(name):
        ops.cfg["model"] = name

    ops.asr = types.SimpleNamespace(switch_model=switch)
    ops.state = settings_ops.STATE_IDLE
    ops._set_state = states.append
    ops.tr = lambda key, **kw: key

    ops.set_model("large")

    deadline = time.time() + 5
    while (len(states) < 2 or not notified) and time.time() < deadline:
        time.sleep(0.02)
    assert states == [settings_ops.STATE_LOADING, settings_ops.STATE_IDLE]
    assert notified == ["notify.model_ok"]
    assert ops.cfg["model"] == "large"
