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

SUBMENU_KEYS = ("tray.input_device", "tray.model", "tray.lang")


class StubService:
    """The part of the running service the tray menu reads and calls."""

    def __init__(self):
        self.cfg = {"language": "ru", "hotkey": "F2"}
        self.state = "idle"
        self.pending_update = None
        self.devices = ["Mic One", "Mic Two"]
        self.model = "small"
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

    def set_language(self, code):
        self.calls.append(("lang", code))

    def __getattr__(self, name):
        # The other menu entries open dialogs this test never reaches.
        return lambda *args, **values: None


@pytest.fixture
def menu():
    service = StubService()
    icon = tray.Tray(service, logging.getLogger("test_tray")).icon
    return service, icon.menu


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


def test_model_submenu_lists_the_catalog_and_switches_model(menu):
    service, root = menu
    children = list(pick(root, "tray.model").submenu)
    for child, name in zip(children, tray.MODELS, strict=True):
        assert child.text.endswith(name)
    children[0](None)
    assert service.calls == [("model", tray.MODELS[0])]


def test_model_submenu_marks_the_current_model(menu):
    service, root = menu
    children = list(pick(root, "tray.model").submenu)
    current = list(tray.MODELS).index(service.model)
    assert children[current].text != tray.MODELS[current]
    assert children[current].text.endswith(tray.MODELS[current])
    assert [child.text for i, child in enumerate(children) if i != current] == [
        name for i, name in enumerate(tray.MODELS) if i != current]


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
