"""Installer wizard: the GigaAM line is shown and names where to enable it.

The line is the honest branch of card-415: the wizard does not offer an
engine choice, it says GigaAM ships with the app and is switched on in
Settings. Weights are downloaded on the first enable, not by the install.
"""
import sys

import pytest

import install_env


class _Log:
    """Collects log.write() lines, like the installer's fake in test_install."""

    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(text)


def test_gigaam_line_names_both_models_and_the_place():
    assert "gigaam_line" in install_env.INSTALLER_TEXTS["en"]
    assert "gigaam_line" in install_env.INSTALLER_TEXTS["ru"]
    en = install_env.installer_text("en", "gigaam_line")
    ru = install_env.installer_text("ru", "gigaam_line")
    for line in (en, ru):
        assert "GigaAM" in line
        assert "v4_rnnt" in line and "v4_ctc" in line
    assert "Settings" in en and "Model & language" in en
    assert "\u043d\u0430\u0441\u0442\u0440\u043e\u0439\u043a" in ru and "\u041c\u043e\u0434\u0435\u043b\u044c \u0438 \u044f\u0437\u044b\u043a" in ru
    # The line tells where the choice lives, not that weights came with it.
    assert "download on the first enable" in en
    assert "\u043f\u0440\u0438 \u043f\u0435\u0440\u0432\u043e\u043c \u0432\u043a\u043b\u044e\u0447\u0435\u043d\u0438\u0438" in ru


def test_console_fallback_prints_the_gigaam_line(monkeypatch):
    monkeypatch.setattr(install_env, "stdin_tty", lambda: True)
    monkeypatch.setattr(install_env, "installer_language", lambda *a, **k: "en")
    monkeypatch.setitem(sys.modules, "tkinter", None)  # import raises ImportError
    answers = iter(["", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    log = _Log()
    setup = install_env.choose_setup(log=log, device="cpu", language="en")
    assert setup == {"model": install_env.default_model("cpu"), "language": "en"}
    assert install_env.installer_text("en", "gigaam_line") in log.lines


def _collect_texts(tk, widget, out):
    try:
        text = widget.cget("text")
    except tk.TclError:
        text = None
    if text:
        out.append(str(text))
    for child in widget.winfo_children():
        _collect_texts(tk, child, out)


def test_tk_dialog_shows_the_gigaam_line(monkeypatch):
    tk = pytest.importorskip("tkinter")
    roots = []

    class ProbeTk(tk.Tk):
        """A live root that closes itself once the widgets are built."""

        def __init__(self):
            super().__init__()
            self.withdraw()
            self.texts = []
            roots.append(self)

        def mainloop(self, n=0):
            self.update_idletasks()
            _collect_texts(tk, self, self.texts)
            self.destroy()

    def factory():
        for _ in range(2):  # a fresh Tk() can hit the Tcl re-init once
            try:
                return ProbeTk()
            except tk.TclError:
                continue
        pytest.skip("no display for a live Tk widget test")

    monkeypatch.setattr(tk, "Tk", factory)
    monkeypatch.setattr(install_env, "stdin_tty", lambda: True)
    monkeypatch.setattr(install_env, "installer_language", lambda *a, **k: "en")

    def no_console(prompt=""):
        raise AssertionError("Tk dialog fell back to the console")

    monkeypatch.setattr("builtins.input", no_console)
    setup = install_env.choose_setup(log=_Log(), device="cpu", language="en")
    assert setup is None  # closed without pressing Install
    assert len(roots) == 1
    line = install_env.installer_text("en", "gigaam_line")
    assert line in roots[0].texts
