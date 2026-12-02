"""Tests for the VibeForma window brand icon and Windows AppUserModelID."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"


def test_brand_assets_exist():
    assert (APP_DIR / "assets" / "icon.ico").is_file()
    assert (APP_DIR / "assets" / "icon.png").is_file()


def test_brand_icon_applies_ico_and_png(monkeypatch):
    import winfx

    calls: list[tuple[str, object]] = []

    class FakeWin:
        def iconbitmap(self, bitmap=None, default=None):
            if default is not None:
                calls.append(("iconbitmap_default", default))
            if bitmap is not None:
                calls.append(("iconbitmap", bitmap))

        def iconphoto(self, default, image):
            calls.append(("iconphoto", (default, image)))

    fake_photo = object()
    fake_tk = types.SimpleNamespace(
        PhotoImage=lambda master=None, file=None: (calls.append(("PhotoImage", file)), fake_photo)[1],
    )
    monkeypatch.setitem(sys.modules, "tkinter", fake_tk)
    monkeypatch.setattr(winfx, "set_app_id", lambda: True)

    win = FakeWin()
    assert winfx.brand_icon(win) is True

    ico_path = os.path.normpath(str(APP_DIR / "assets" / "icon.ico"))
    png_path = os.path.normpath(str(APP_DIR / "assets" / "icon.png"))
    assert ("iconbitmap_default", ico_path) in [
        (k, os.path.normpath(str(v))) for k, v in calls if k == "iconbitmap_default"
    ]
    assert ("iconbitmap", ico_path) in [
        (k, os.path.normpath(str(v))) for k, v in calls if k == "iconbitmap"
    ]
    assert ("PhotoImage", png_path) in [
        (k, os.path.normpath(str(v))) for k, v in calls if k == "PhotoImage"
    ]
    assert ("iconphoto", (False, fake_photo)) in calls
    assert win._brand_icon_photo is fake_photo


def test_set_app_id_non_windows(monkeypatch):
    import winfx

    monkeypatch.setattr(winfx, "_app_id_set", False)
    monkeypatch.setattr(sys, "platform", "linux")
    assert winfx.set_app_id() is False


def test_set_app_id_windows(monkeypatch):
    import winfx

    recorded: list[str] = []

    class FakeFn:
        argtypes = None
        restype = None

        def __call__(self, app_id: str) -> int:
            recorded.append(app_id)
            return 0

    fake_shell32 = types.SimpleNamespace(SetCurrentProcessExplicitAppUserModelID=FakeFn())
    fake_windll = types.SimpleNamespace(shell32=fake_shell32)
    monkeypatch.setattr(winfx, "_app_id_set", False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(winfx.ctypes, "windll", fake_windll, raising=False)

    assert winfx.set_app_id() is True
    assert recorded == [winfx.APP_USER_MODEL_ID]
    assert winfx.set_app_id() is True
    assert len(recorded) == 1


def test_windows_wire_brand_icon():
    for rel in ("settings_window.py", "hud.py", "onboarding.py", "doctor.py", "dictlearn.py"):
        text = (APP_DIR / rel).read_text(encoding="utf-8")
        assert "winfx.brand_icon(" in text, f"{rel} missing winfx.brand_icon"
