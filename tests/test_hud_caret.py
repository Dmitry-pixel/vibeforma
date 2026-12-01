"""The draft editor's caret and selection must read on the dark live-text field.

Tk draws the caret in the system colour (black on Windows) unless the widget
is told otherwise; on the panel's #1D2027 field that caret is invisible, and
the defect the human reported is exactly this. The test builds the real Text
widget by the same factory the panel uses.
"""
import tkinter as tk

import hud
import pytest


def relative_luminance(color: str) -> float:
    """WCAG relative luminance of a #RRGGBB colour."""
    channels = []
    for i in (1, 3, 5):
        value = int(color[i:i + 2], 16) / 255.0
        channels.append(value / 12.92 if value <= 0.03928
                        else ((value + 0.055) / 1.055) ** 2.4)
    return (0.2126 * channels[0] + 0.7152 * channels[1]
            + 0.0722 * channels[2])


def contrast_ratio(first: str, second: str) -> float:
    a = relative_luminance(first)
    b = relative_luminance(second)
    lighter, darker = max(a, b), min(a, b)
    return (lighter + 0.05) / (darker + 0.05)


@pytest.fixture(scope="module")
def tk_root():
    # One Tk root for the module: a fresh Tk() after a destroyed root can hit
    # the "invalid command name tcl_findLibrary" interpreter re-init bug.
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display for a live Tk widget test")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture()
def field(tk_root):
    widget = hud.make_live_text(tk_root, lambda value: int(round(value)))
    yield widget
    widget.destroy()


def test_caret_is_our_colour_not_the_system_one(field):
    # A system colour reads as a name such as "SystemWindowText"; an explicit
    # one reads as #RRGGBB. The former is what made the caret invisible.
    assert str(field.cget("insertbackground")) == hud.CARET
    assert int(field.cget("insertwidth")) >= hud.CARET_WIDTH


def test_caret_contrasts_with_the_field(field):
    assert contrast_ratio(hud.CARET, hud.TEXT_BG) >= 4.5


def test_selection_reads_white_on_the_accent(field):
    assert str(field.cget("selectbackground")) == hud.SELECT_BG
    assert str(field.cget("selectforeground")) == hud.SELECT_FG
    assert contrast_ratio(hud.SELECT_FG, hud.SELECT_BG) >= 4.5


def test_the_panel_builds_its_field_through_the_factory():
    source = hud.__file__
    with open(source, encoding="utf-8") as handle:
        text = handle.read()
    assert "self.text = make_live_text(self.root, px)" in text
