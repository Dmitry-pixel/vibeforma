"""Window chrome that Tk does not expose: rounded corners, dark title bar.

The settings dialog keeps its native frame and asks DWM for rounded
corners and a dark caption (Windows 10 2004+ / Windows 11). The monitoring
panel is borderless, so it gets a rounded window region instead; the region
is rebuilt after every resize. Every call is a no-op outside Windows and
never breaks the window.

Tk hands out the HWND of an inner window; DWM wants the root of that
hierarchy, so every call first walks up with GetAncestor.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import sys

APP_USER_MODEL_ID = "FormaMindPro.VibeForma"
_ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
_ICON_ICO = os.path.join(_ASSETS_DIR, "icon.ico")
_ICON_PNG = os.path.join(_ASSETS_DIR, "icon.png")
_app_id_set = False

_DWMWA_WINDOW_CORNER_PREFERENCE = 33
_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWCP_ROUND = 2
_GA_ROOT = 2
_GWL_EXSTYLE = -20
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_APPWINDOW = 0x00040000
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_SWP_FRAMECHANGED = 0x0020


# ponytail: Tk's own DPI reading, one factor per widget; ceiling: base monitor
# scale only; upgrade: GetDpiForWindow per window for mixed-DPI desktops.
def dpi_factor(win) -> float:
    """Windows scaling factor (1.0 at 100%, 1.5 at 150%) for fixed-pixel sizes."""
    try:
        return max(1.0, win.winfo_fpixels("1i") / 96.0)
    except Exception:  # noqa: BLE001 - a closing window must not break a resize
        return 1.0


if sys.platform == "win32":
    _user32 = ctypes.windll.user32
    _dwmapi = ctypes.windll.dwmapi
    _gdi32 = ctypes.windll.gdi32
    _user32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    _user32.GetAncestor.restype = ctypes.c_void_p
    _user32.SetWindowRgn.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_bool]
    _dwmapi.DwmSetWindowAttribute.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                              ctypes.c_void_p, ctypes.c_uint]
    _gdi32.CreateRoundRectRgn.restype = ctypes.c_void_p
    _gdi32.DeleteObject.argtypes = [ctypes.c_void_p]


def _hwnd(win) -> int:
    win.update_idletasks()
    hwnd = int(win.winfo_id())
    root = _user32.GetAncestor(ctypes.c_void_p(hwnd), _GA_ROOT)
    return int(root or hwnd)


def _set_dwm(win, attribute: int, value: int) -> bool:
    data = ctypes.c_int(value)
    result = _dwmapi.DwmSetWindowAttribute(
        ctypes.c_void_p(_hwnd(win)), attribute, ctypes.byref(data),
        ctypes.sizeof(data))
    return result == 0


def round_native(win) -> bool:
    """Ask DWM to round a normally framed window (Windows 11)."""
    if sys.platform != "win32":
        return False
    try:
        return _set_dwm(win, _DWMWA_WINDOW_CORNER_PREFERENCE, _DWMWCP_ROUND)
    except (AttributeError, OSError, ctypes.ArgumentError):
        return False


def dark_title(win) -> bool:
    """Paint the native title bar dark (Windows 10 2004+ and Windows 11)."""
    if sys.platform != "win32":
        return False
    try:
        for attribute in (_DWMWA_USE_IMMERSIVE_DARK_MODE, 19):
            if _set_dwm(win, attribute, 1):
                return True
        return False
    except (AttributeError, OSError, ctypes.ArgumentError):
        return False


def _apply_region(win, radius_px: int) -> bool:
    try:
        width = win.winfo_width()
        height = win.winfo_height()
        if width <= 1 or height <= 1:
            return False
        region = _gdi32.CreateRoundRectRgn(
            0, 0, width + 1, height + 1, radius_px * 2, radius_px * 2)
        if not region:
            return False
        if _user32.SetWindowRgn(ctypes.c_void_p(_hwnd(win)), region, True):
            return True
        _gdi32.DeleteObject(ctypes.c_void_p(region))
        return False
    except (AttributeError, OSError, ctypes.ArgumentError):
        return False


def round_region(win, radius_px: int = 14) -> bool:
    """Round a borderless window by clipping its region (no shadow)."""
    if sys.platform != "win32":
        return False
    return _apply_region(win, radius_px)


def keep_round_region(win, radius_px: int = 14) -> None:
    """Rebuild the clipped region after resizes, debounced and idempotent."""
    if sys.platform != "win32":
        return
    state = {"job": None, "size": (0, 0)}

    def apply(_event=None) -> None:
        if state["job"] is not None:
            with contextlib.suppress(Exception):
                win.after_cancel(state["job"])
        state["job"] = win.after(40, rebuild)

    def rebuild() -> None:
        state["job"] = None
        try:
            size = (win.winfo_width(), win.winfo_height())
        except Exception:  # noqa: BLE001 - the window may be closing
            return
        if size == state["size"]:
            return
        state["size"] = size
        _apply_region(win, radius_px)

    win.bind("<Configure>", apply, add="+")


def set_app_id() -> bool:
    """Bind the process to VibeForma's AppUserModelID on Windows."""
    global _app_id_set
    if sys.platform != "win32":
        return False
    if _app_id_set:
        return True
    try:
        shell32 = ctypes.windll.shell32
        shell32.SetCurrentProcessExplicitAppUserModelID.argtypes = [
            ctypes.c_wchar_p,
        ]
        shell32.SetCurrentProcessExplicitAppUserModelID.restype = ctypes.c_long
        hr = shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        _app_id_set = hr == 0
        return _app_id_set
    except (AttributeError, OSError, ctypes.ArgumentError):
        return False


def brand_icon(win) -> bool:
    """Apply the VibeForma brand icon (.ico / .png) to a Tk or Toplevel window."""
    set_app_id()
    applied = False
    if os.path.isfile(_ICON_ICO):
        with contextlib.suppress(Exception):
            win.iconbitmap(default=_ICON_ICO)
            applied = True
        with contextlib.suppress(Exception):
            win.iconbitmap(_ICON_ICO)
            applied = True
    if os.path.isfile(_ICON_PNG):
        with contextlib.suppress(Exception):
            import tkinter as tk

            photo = tk.PhotoImage(master=win, file=_ICON_PNG)
            win._brand_icon_photo = photo
            win.iconphoto(False, photo)
            applied = True
    return applied


def _set_ex_style(win, add_bits: int, clear_bits: int) -> bool:
    if sys.platform != "win32":
        return False
    try:
        hwnd = _hwnd(win)
        get_long = (
            getattr(_user32, "GetWindowLongPtrW", None)
            or _user32.GetWindowLongW)
        set_long = (
            getattr(_user32, "SetWindowLongPtrW", None)
            or _user32.SetWindowLongW)
        style = int(get_long(ctypes.c_void_p(hwnd), _GWL_EXSTYLE))
        new_style = (style | add_bits) & ~clear_bits
        if new_style != style:
            set_long(ctypes.c_void_p(hwnd), _GWL_EXSTYLE, new_style)
            _user32.SetWindowPos(
                ctypes.c_void_p(hwnd), None, 0, 0, 0, 0,
                _SWP_NOSIZE | _SWP_NOMOVE | _SWP_NOZORDER
                | _SWP_NOACTIVATE | _SWP_FRAMECHANGED)
        return True
    except (AttributeError, OSError, ctypes.ArgumentError, ValueError):
        return False


def hide_from_taskbar(win) -> bool:
    """Keep a floating window out of the Windows taskbar (WS_EX_TOOLWINDOW)."""
    return _set_ex_style(win, _WS_EX_TOOLWINDOW, _WS_EX_APPWINDOW)


def show_in_taskbar(win) -> bool:
    """Ensure a Toplevel window appears in the Windows taskbar (WS_EX_APPWINDOW)."""
    return _set_ex_style(win, _WS_EX_APPWINDOW, _WS_EX_TOOLWINDOW)
