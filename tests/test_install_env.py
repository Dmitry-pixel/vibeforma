"""Installer wizard (card-456): one dropdown per engine, microphone, defaults.

The wizard selects large-v3-turbo and v4_rnnt on any machine (CUDA or not),
offers "do not download" in each list, and writes beside the groups where
recognition runs: Whisper on the GPU when CTranslate2 CUDA wheels are in,
GigaAM on the CPU build of torch. The microphone list comes from winmm on
the system Python, with the system default on top. The console fallback
repeats the two numbered lists and the microphone, Enter keeps a default.
Live-Tk tests skip without a display.
"""
import os
import sys
import threading

import model_files
import pytest

import install_env


class _Log:
    """Collects log.write() lines, like the installer's fake in test_install."""

    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(text)


def _as_english(monkeypatch):
    monkeypatch.setattr(install_env, "installer_language", lambda *a, **k: "en")


# -- texts ------------------------------------------------------------------

def test_gigaam_line_names_both_checkpoints_and_both_moments():
    assert "gigaam_line" in install_env.INSTALLER_TEXTS["en"]
    assert "gigaam_line" in install_env.INSTALLER_TEXTS["ru"]
    en = install_env.installer_text("en", "gigaam_line")
    ru = install_env.installer_text("ru", "gigaam_line")
    for line in (en, ru):
        assert "GigaAM" in line
        assert "v4_rnnt" in line and "v4_ctc" in line
    assert "Settings" in en and "Model & language" in en
    assert "\u043d\u0430\u0441\u0442\u0440\u043e\u0439\u043a" in ru and "\u041c\u043e\u0434\u0435\u043b\u044c \u0438 \u044f\u0437\u044b\u043a" in ru
    # The line keeps its honest branch and adds the selected one: other
    # weights still come on the first enable, the selected one downloads now.
    assert "download now" in en and "first enable" in en
    assert "\u0441\u0435\u0439\u0447\u0430\u0441" in ru  # now
    assert "\u043f\u0440\u0438 \u043f\u0435\u0440\u0432\u043e\u043c \u0432\u043a\u043b\u044e\u0447\u0435\u043d\u0438\u0438" in ru


def test_cpu_hint_is_text_about_the_cpu_and_names_small_in_the_list():
    hint = install_env.installer_text("en", "cpu_hint")
    assert "CPU" in hint and "small" in hint
    assert "list" in hint  # it explains, it never moves a dropdown


def test_placement_lines():
    assert "GPU" in install_env.whisper_where("cuda", "en")
    assert "CTranslate2" in install_env.whisper_where("cuda", "en")
    assert "GPU" not in install_env.whisper_where("cpu", "en")
    assert "CPU" in install_env.whisper_where("cpu", "en")
    where = install_env.gigaam_where("en")
    assert "CPU" in where and "torch" in where
    # the ru warning names the same two things: the CPU torch and the
    # separate decision GPU would be
    assert "CPU" in install_env.gigaam_where("ru")


def test_new_keys_parity_en_and_ru():
    for key in ("models_heading", "whisper_group", "gigaam_group",
                "models_hint", "gigaam_line", "cpu_hint", "no_download",
                "whisper_where_gpu", "whisper_where_cpu", "gigaam_where_cpu",
                "progress_line", "cancel_download", "download_cancelled",
                "unknown_model", "unknown_mic", "no_space",
                "console_whisper", "console_gigaam", "console_mic",
                "mic_label", "mic_system_default", "one_model_per_engine",
                "no_models_selected"):
        assert key in install_env.INSTALLER_TEXTS["en"], key
        assert key in install_env.INSTALLER_TEXTS["ru"], key


# -- defaults ---------------------------------------------------------------

def test_default_model_is_turbo_on_any_machine():
    assert install_env.default_model("cpu") == install_env.DEFAULT_MODEL
    assert install_env.default_model("cuda") == install_env.DEFAULT_MODEL
    assert install_env.default_models() == ["large-v3-turbo", "v4_rnnt"]


def test_default_choice_shape():
    choice = install_env.default_choice()
    assert choice["models"] == ["large-v3-turbo", "v4_rnnt"]
    assert choice["model"] == "large-v3-turbo"
    assert choice["gigaam_model"] == "v4_rnnt"
    assert choice["language"] == ""
    assert choice["input_device"] is None  # no microphone question was asked


def test_unattended_setup_returns_the_default_set(monkeypatch):
    monkeypatch.setattr(install_env, "stdin_tty", lambda: False)
    choice = install_env.choose_setup(_Log(), "cpu", "ru")
    assert choice["models"] == ["large-v3-turbo", "v4_rnnt"]
    assert choice["model"] == "large-v3-turbo"  # CPU changed nothing
    assert choice["language"] == "ru"
    assert choice["input_device"] is None  # the stored value stays untouched


# -- flags as one source ----------------------------------------------------

def test_models_from_args_none_without_flags():
    class Args:
        model = ""
        models = ""
    assert install_env.models_from_args(Args()) is None


def test_models_from_args_model_stays_active_whisper():
    """card-430's contract: --model alone is exactly that one model."""
    class Args:
        model = "small"
        models = ""
    choice = install_env.models_from_args(Args())
    assert choice["models"] == ["small"]
    assert choice["model"] == "small"
    # no checkpoint was selected: active stays the default, weights come later
    assert choice["gigaam_model"] == "v4_rnnt"


def test_models_from_args_comma_list_in_catalog_order():
    class Args:
        model = ""
        models = "v4_rnnt, large-v3 "
    choice = install_env.models_from_args(Args())
    assert choice["models"] == ["large-v3", "v4_rnnt"]
    assert choice["model"] == "large-v3"
    assert choice["gigaam_model"] == "v4_rnnt"


def test_models_from_args_one_model_per_engine_keeps_the_active_pair():
    class Args:
        model = ""
        models = "v4_ctc,large-v3-turbo"
    choice = install_env.models_from_args(Args())
    assert choice["models"] == ["large-v3-turbo", "v4_ctc"]
    assert choice["model"] == "large-v3-turbo"
    assert choice["gigaam_model"] == "v4_ctc"  # the only selected checkpoint


def test_models_from_args_two_models_of_one_engine_are_refused(monkeypatch):
    """card-456: --models takes at most one model per engine, by name."""
    monkeypatch.setattr(install_env, "installer_language", lambda *a, **k: "en")

    class Args:
        model = ""
        models = "large-v3,medium"
    with pytest.raises(install_env.InstallError) as error:
        install_env.models_from_args(Args())
    message = str(error.value)
    assert "one_model_per_engine" in message
    assert "whisper" in message
    assert "large-v3" in message and "medium" in message


def test_models_from_args_model_and_models_obey_the_same_rule(monkeypatch):
    monkeypatch.setattr(install_env, "installer_language", lambda *a, **k: "en")

    class Args:
        model = "small"
        models = "medium,v4_rnnt"
    with pytest.raises(install_env.InstallError, match="one_model_per_engine"):
        install_env.models_from_args(Args())


def test_models_from_args_input_device_closes_on_the_default_pair():
    class Args:
        model = ""
        models = ""
        input_device = "Mic One"
    choice = install_env.models_from_args(Args())
    assert choice["models"] == ["large-v3-turbo", "v4_rnnt"]
    assert choice["input_device"] == "Mic One"
    # an explicit empty value is the system default, not "not asked"
    Args.input_device = ""
    choice = install_env.models_from_args(Args())
    assert choice["input_device"] == ""


def test_models_from_args_rejects_unknown_ids_before_writing():
    class Args:
        model = ""
        models = "large-v3,bogus"
    with pytest.raises(install_env.InstallError) as error:
        install_env.models_from_args(Args())
    assert "bogus" in str(error.value)
    assert "available" in str(error.value)


def test_check_disk_sizes_the_whole_set_and_takes_one_id():
    total = install_env.by_id("large-v3").gb + install_env.by_id("v4_rnnt").gb
    need = int((total + install_env.FREE_SPACE_HEADROOM_GB) * 1024 ** 3)
    install_env.check_disk("C:/vf", ["large-v3", "v4_rnnt"], available=need)
    with pytest.raises(install_env.InstallError, match="free space"):
        install_env.check_disk("C:/vf", ["large-v3", "v4_rnnt"],
                               available=need - 1)
    # a single id still passes (the old call shape, transaction tests)
    install_env.check_disk("C:/vf", "small", available=10 * 1024 ** 3)


def _put_on_disk(target, model_id):
    """Put one model's files under target/models, as the settings would."""
    entry = install_env.by_id(model_id)
    root = os.path.join(str(target), "models")
    if entry.engine == "gigaam":
        folder = model_files.gigaam_root(root)
        os.makedirs(folder, exist_ok=True)
        names = model_files.weight_files(model_id)
    else:
        folder = model_files.whisper_dir(root, model_id)
        os.makedirs(folder, exist_ok=True)
        names = ("model.bin",)
    for name in names:
        with open(os.path.join(folder, name), "wb") as handle:
            handle.write(b"x")


def test_check_disk_refuses_a_third_model_with_the_store_refusal(
        monkeypatch, tmp_path):
    """The keep-data pair plus a third model: named, before the first write."""
    target = tmp_path / "vf"
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf-cache"))
    _put_on_disk(target, "large-v3-turbo")
    _put_on_disk(target, "v4_rnnt")

    with pytest.raises(install_env.InstallError) as error:
        install_env.check_disk(str(target), ["medium"], available=10 * 1024 ** 3)

    message = str(error.value)
    assert "slot_taken" in message
    assert "delete large-v3-turbo first" in message
    # the same pair adds no third model: nothing to refuse
    install_env.check_disk(str(target), ["large-v3-turbo", "v4_rnnt"],
                           available=10 * 1024 ** 3)


def test_log_model_plan_names_the_set_and_the_total():
    log = _Log()
    install_env.log_model_plan(log, install_env.default_choice(),
                               "cpu", "int8")
    line = log.lines[-1]
    assert "large-v3-turbo" in line and "v4_rnnt" in line
    assert "2.1 GB" in line  # 1.6 + 0.46 rounded to one decimal
    assert "cpu" in line


# -- console fallback ---------------------------------------------------------

def test_console_fallback_enter_keeps_the_defaults(monkeypatch):
    monkeypatch.setattr(install_env, "stdin_tty", lambda: True)
    monkeypatch.setattr(install_env, "input_devices", lambda: ["Mic One"])
    _as_english(monkeypatch)
    monkeypatch.setitem(sys.modules, "tkinter", None)  # import raises ImportError
    answers = iter(["", "", "", ""])  # whisper, gigaam, microphone, language
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    log = _Log()
    setup = install_env.choose_setup(log=log, device="cpu", language="en")
    assert setup["models"] == ["large-v3-turbo", "v4_rnnt"]
    assert setup["model"] == "large-v3-turbo"  # CPU did not swap anything
    assert setup["language"] == "en"
    # Enter answered no microphone question: the stored value stays
    assert setup["input_device"] is None
    assert install_env.installer_text("en", "gigaam_line") in log.lines
    # the placement lines are printed with the list
    assert any("GPU" not in line and "CPU" in line for line in log.lines)


def test_console_fallback_numbers_and_names(monkeypatch):
    monkeypatch.setattr(install_env, "stdin_tty", lambda: True)
    monkeypatch.setattr(install_env, "input_devices",
                        lambda: ["Mic One", "Mic Two"])
    _as_english(monkeypatch)
    monkeypatch.setitem(sys.modules, "tkinter", None)
    # 9 is unknown and re-asked; 4 = small, then v4_ctc, mic 1, language ru
    answers = iter(["9", "4", "v4_ctc", "1", "ru"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    log = _Log()
    setup = install_env.choose_setup(log=log, device="cuda", language="en")
    assert setup["models"] == ["small", "v4_ctc"]
    assert setup["model"] == "small"
    assert setup["gigaam_model"] == "v4_ctc"
    assert setup["input_device"] == "Mic One"
    assert setup["language"] == "ru"
    warned = [line for line in log.lines if "[!]" in line]
    assert warned and "9" in warned[0] and "available" in warned[0]


def test_console_mic_zero_is_an_explicit_system_default(monkeypatch):
    """Enter answers no question (None); 0 is a chosen system default ("")."""
    monkeypatch.setattr(install_env, "stdin_tty", lambda: True)
    monkeypatch.setattr(install_env, "input_devices", lambda: ["Mic One"])
    _as_english(monkeypatch)
    monkeypatch.setitem(sys.modules, "tkinter", None)
    answers = iter(["", "", "0", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    setup = install_env.choose_setup(log=_Log(), device="cpu", language="en")
    assert setup["input_device"] == ""


def test_console_fallback_do_not_download_leaves_one_engine_out(monkeypatch):
    monkeypatch.setattr(install_env, "stdin_tty", lambda: True)
    monkeypatch.setattr(install_env, "input_devices", lambda: [])
    _as_english(monkeypatch)
    monkeypatch.setitem(sys.modules, "tkinter", None)
    answers = iter(["0", "", "0", ""])  # whisper skipped; gigaam default
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    setup = install_env.choose_setup(log=_Log(), device="cpu", language="en")
    assert setup["models"] == ["v4_rnnt"]
    assert setup["model"] == ""  # no Whisper weight, no active Whisper model
    assert setup["gigaam_model"] == "v4_rnnt"


def test_console_fallback_keeps_the_gate_when_both_lists_are_empty(monkeypatch):
    monkeypatch.setattr(install_env, "stdin_tty", lambda: True)
    monkeypatch.setattr(install_env, "input_devices", lambda: [])
    _as_english(monkeypatch)
    monkeypatch.setitem(sys.modules, "tkinter", None)
    answers = iter(["0", "0", "", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    log = _Log()
    setup = install_env.choose_setup(log=log, device="cpu", language="en")
    # zero across both engines is refused: the defaults stand, named
    assert setup["models"] == ["large-v3-turbo", "v4_rnnt"]
    assert install_env.installer_text("en", "no_models_selected") in "\n".join(
        log.lines)


# -- live Tk ------------------------------------------------------------------

def _walk_widgets(tk, widget, out):
    out.append(widget)
    try:
        children = widget.winfo_children()
    except tk.TclError:
        children = []
    for child in children:
        _walk_widgets(tk, child, out)


def _probe_tk(monkeypatch, tk, device, press, inputs=("Mic One",), mic=None):
    """Run the dialog in a withdrawn live root; return (setup, captured).

    The four dropdowns are collected in creation order: Whisper, GigaAM,
    microphone, language. Their Tcl variable names let the probe read the
    selected values and, with ``mic``, choose another microphone.
    """
    captured = {}

    class ProbeTk(tk.Tk):
        def __init__(self):
            super().__init__()
            self.withdraw()
            captured["root"] = self

        def mainloop(self, n=0):
            self.update_idletasks()
            widgets = []
            _walk_widgets(tk, self, widgets)
            texts, menus = [], []
            for w in widgets:
                try:
                    text = str(w.cget("text"))
                except tk.TclError:
                    text = ""
                if text:
                    texts.append(text)
                if w.winfo_class() == "Menubutton":
                    var = str(w.cget("textvariable"))
                    menus.append((self.getvar(var) if var else "", var))
                if text == press:
                    captured["press"] = w
            captured["texts"], captured["menus"] = texts, menus
            if mic is not None:
                self.setvar(menus[2][1], mic)
            captured["press"].invoke()  # Install or Cancel

    def factory():
        for _ in range(2):  # a fresh Tk() can hit the Tcl re-init once
            try:
                return ProbeTk()
            except tk.TclError:
                continue
        pytest.skip("no display for a live Tk widget test")

    monkeypatch.setattr(tk, "Tk", factory)
    monkeypatch.setattr(install_env, "stdin_tty", lambda: True)
    monkeypatch.setattr(install_env, "input_devices", lambda: list(inputs))
    _as_english(monkeypatch)

    def no_console(prompt=""):
        raise AssertionError("Tk dialog fell back to the console")

    monkeypatch.setattr("builtins.input", no_console)
    setup = install_env.choose_setup(log=_Log(), device=device, language="en")
    return setup, captured


def test_tk_dialog_selects_turbo_and_v4_rnnt_on_cpu(monkeypatch):
    tk = pytest.importorskip("tkinter")
    setup, got = _probe_tk(monkeypatch, tk, "cpu",
                           install_env.installer_text("en", "install"))
    assert setup["models"] == ["large-v3-turbo", "v4_rnnt"]
    assert setup["model"] == "large-v3-turbo"
    assert setup["gigaam_model"] == "v4_rnnt"
    # the microphone menu was not touched: nothing to overwrite later
    assert setup["input_device"] is None
    values = [value for value, _var in got["menus"]]
    assert values[:2] == ["large-v3-turbo", "v4_rnnt"]  # one per dropdown
    assert values[2] == install_env.installer_text("en", "mic_system_default")
    texts = "\n".join(got["texts"])
    assert "CPU" in texts and install_env.installer_text("en", "cpu_hint") in texts


def test_tk_dialog_on_cuda_reads_gpu_for_whisper_cpu_for_gigaam(monkeypatch):
    tk = pytest.importorskip("tkinter")
    setup, got = _probe_tk(monkeypatch, tk, "cuda",
                           install_env.installer_text("en", "install"))
    assert setup["models"] == ["large-v3-turbo", "v4_rnnt"]
    texts = "\n".join(got["texts"])
    assert install_env.installer_text("en", "whisper_where_gpu") in texts
    assert install_env.installer_text("en", "gigaam_where_cpu") in texts
    assert install_env.installer_text("en", "gigaam_line") in texts


def test_tk_dialog_passes_the_chosen_microphone(monkeypatch):
    tk = pytest.importorskip("tkinter")
    setup, _got = _probe_tk(monkeypatch, tk, "cpu",
                            install_env.installer_text("en", "install"),
                            inputs=("Mic One", "Mic Two"), mic="Mic Two")
    assert setup["input_device"] == "Mic Two"


def test_tk_dialog_explicit_system_default_is_the_empty_value(monkeypatch):
    """Picking "System default" is an answer; leaving it alone is not."""
    tk = pytest.importorskip("tkinter")
    default = install_env.installer_text("en", "mic_system_default")
    setup, _got = _probe_tk(monkeypatch, tk, "cpu",
                            install_env.installer_text("en", "install"),
                            inputs=("Mic One",), mic=default)
    assert setup["input_device"] == ""


def test_tk_dialog_cancel_closes_without_a_choice(monkeypatch):
    tk = pytest.importorskip("tkinter")
    setup, _got = _probe_tk(monkeypatch, tk, "cpu",
                            install_env.installer_text("en", "cancel"))
    assert setup is None


# -- GigaAM only (card-436) -----------------------------------------------------

def test_gigaam_only_plan_prints_the_chosen_set_and_its_total():
    """The dry-run plan line is exactly the selected set and its sum."""
    log = _Log()
    choice = {"models": ["v4_rnnt"], "model": "", "gigaam_model": "v4_rnnt",
              "language": "ru"}
    install_env.log_model_plan(log, choice, "cpu", "int8")
    line = log.lines[-1]
    assert "v4_rnnt" in line
    for other in ("large-v3", "medium", "small"):
        assert other not in line
    assert "total ~0.5 GB" in line  # 0.46 GB, one decimal


def test_gigaam_only_console_fallback_enter_keeps_the_defaults(monkeypatch):
    """The console path is ungated: empty input still answers turbo + v4_rnnt."""
    monkeypatch.setattr(install_env, "stdin_tty", lambda: True)
    monkeypatch.setattr(install_env, "input_devices", lambda: [])
    _as_english(monkeypatch)
    monkeypatch.setitem(sys.modules, "tkinter", None)
    answers = iter(["", "", "", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    setup = install_env.choose_setup(log=_Log(), device="cpu", language="en")
    assert setup["models"] == ["large-v3-turbo", "v4_rnnt"]
    assert setup["model"] == "large-v3-turbo"
    assert setup["gigaam_model"] == "v4_rnnt"


def _probe_empty_gate(monkeypatch, tk):
    """Drive the dialog: both lists to "do not download", press Install,
    keep Whisper skipped and select v4_rnnt, press again. Returns (setup,
    captured): the first press is refused with a reason, the second carries
    the GigaAM-only choice."""
    captured = {}

    class ProbeTk(tk.Tk):
        def __init__(self):
            super().__init__()
            self.withdraw()

        def _widgets(self):
            widgets = []
            _walk_widgets(tk, self, widgets)
            return widgets

        def _texts(self):
            texts = []
            for widget in self._widgets():
                try:
                    text = str(widget.cget("text"))
                except tk.TclError:
                    continue
                if text:
                    texts.append(text)
            return texts

        def _menus(self):
            names = []
            for widget in self._widgets():
                if widget.winfo_class() == "Menubutton":
                    names.append(str(widget.cget("textvariable")))
            return names

        def mainloop(self, n=0):
            self.update_idletasks()
            whisper, gigaam = self._menus()[:2]
            install = next(w for w in self._widgets()
                           if w.winfo_class() == "Button"
                           and str(w.cget("text")) ==
                           install_env.installer_text("en", "install"))
            no_download = install_env.installer_text("en", "no_download")
            self.setvar(whisper, no_download)
            self.setvar(gigaam, no_download)
            install.invoke()
            captured["after_empty"] = self._texts()
            try:
                captured["still_open"] = bool(self.winfo_exists())
            except tk.TclError:
                captured["still_open"] = False
            self.setvar(gigaam, "v4_rnnt")
            install.invoke()

    def factory():
        for _ in range(2):  # a fresh Tk() can hit the Tcl re-init once
            try:
                return ProbeTk()
            except tk.TclError:
                continue
        pytest.skip("no display for a live Tk widget test")

    monkeypatch.setattr(tk, "Tk", factory)
    monkeypatch.setattr(install_env, "stdin_tty", lambda: True)
    monkeypatch.setattr(install_env, "input_devices", lambda: [])
    _as_english(monkeypatch)

    def no_console(prompt=""):
        raise AssertionError("Tk dialog fell back to the console")

    monkeypatch.setattr("builtins.input", no_console)
    setup = install_env.choose_setup(log=_Log(), device="cpu", language="en")
    return setup, captured


def test_gigaam_only_gate_holds_the_window_then_installs_just_v4_rnnt(
        monkeypatch):
    tk = pytest.importorskip("tkinter")
    setup, got = _probe_empty_gate(monkeypatch, tk)
    assert got["still_open"]  # zero models over both lists never closes it
    reason = install_env.installer_text("en", "no_models_selected")
    assert reason in got["after_empty"]
    assert setup["models"] == ["v4_rnnt"]
    assert setup["model"] == ""  # no Whisper weight, no active Whisper model
    assert setup["gigaam_model"] == "v4_rnnt"
    assert setup["input_device"] is None  # untouched keeps the stored value


# -- the progress window ------------------------------------------------------

def test_progress_window_falls_back_to_log_lines(monkeypatch):
    monkeypatch.setattr(install_env, "stdin_tty", lambda: False)
    log = _Log()
    window = install_env.ProgressWindow(log=log, poll_ms=20)

    def worker():
        window.progress.update(phase="download", name="v4_rnnt",
                               done=1048576, total=5242880)
        return "value"

    assert window.wait(worker) == "value"
    line = install_env.installer_text(window.ui, "progress_line",
                                      name="v4_rnnt", done=1, total=5,
                                      percent=20)
    assert line in log.lines


def test_progress_window_cancel_arms_only_the_current_event(monkeypatch):
    monkeypatch.setattr(install_env, "stdin_tty", lambda: False)
    window = install_env.ProgressWindow(log=_Log(), poll_ms=20)
    first, second = threading.Event(), threading.Event()
    window.arm(first)
    window.arm(second)          # the window follows the download in flight
    window.wait(lambda: (window.request_cancel(), second.wait(2))[1])
    assert second.is_set()
    assert not first.is_set()   # one object per download, never global


@pytest.mark.windows
def test_tk_progress_window_shows_progress_and_arms_cancel(monkeypatch):
    tk = pytest.importorskip("tkinter")
    monkeypatch.setattr(install_env, "stdin_tty", lambda: True)
    _as_english(monkeypatch)
    window = install_env.ProgressWindow(poll_ms=10)
    cancel = threading.Event()
    window.arm(cancel)
    seen = {"label": "", "pressed": False}

    class ProbeTk(tk.Tk):
        """Drives the real mainloop by hand: update, look, press Cancel."""

        def mainloop(self, n=0):
            import time as _time
            deadline = _time.time() + 5.0
            while _time.time() < deadline:
                try:
                    if not self.winfo_exists():
                        break
                except tk.TclError:
                    break
                self.update()
                widgets = []
                _walk_widgets(tk, self, widgets)
                for widget in widgets:
                    if widget.winfo_class() == "Label":
                        text = str(widget.cget("text"))
                        if text:
                            seen["label"] = text
                if not seen["pressed"]:
                    for widget in widgets:
                        if (widget.winfo_class() == "Button"
                                and str(widget.cget("text")) ==
                                install_env.installer_text("en",
                                                           "cancel_download")):
                            widget.invoke()
                            seen["pressed"] = True
                            break

    monkeypatch.setattr(tk, "Tk", ProbeTk)

    def worker():
        window.progress.update(phase="download", name="v4_rnnt",
                               done=1048576, total=2097152)
        return cancel.wait(5)

    assert window.wait(worker) is True
    assert seen["pressed"]
    assert seen["label"] == install_env.installer_text(
        "en", "progress_line", name="v4_rnnt", done=1, total=2, percent=50)
