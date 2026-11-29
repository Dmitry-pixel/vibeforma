"""The header's active model name in human words (card-414).

The name rule is checked without a window; the header itself on a bare Tk
root, as test_settings_layout.py does. The verdict on the real window stays
with the person.
"""
import sys

import pytest


def _lazy_modules():
    if sys.platform != "win32":
        pytest.skip("settings_window uses Windows APIs")
    import engine_catalog
    import i18n
    import settings_window
    return i18n, settings_window, engine_catalog


# -- the name in human words -------------------------------------------------
def test_gigaam_checkpoints_are_named():
    _i18n, settings_window, _catalog = _lazy_modules()
    assert settings_window.header_model_name(
        {"engine": "gigaam", "gigaam_model": "v4_rnnt"}) == (
            "GigaAM 4 \u00b7 RNNT")
    assert settings_window.header_model_name(
        {"engine": "gigaam", "gigaam_model": "v4_ctc"}) == (
            "GigaAM 4 \u00b7 CTC")


def test_an_unknown_gigaam_checkpoint_stays_gigaam_4():
    _i18n, settings_window, _catalog = _lazy_modules()
    assert settings_window.header_model_name(
        {"engine": "gigaam", "gigaam_model": "v5_future"}) == "GigaAM 4"
    assert settings_window.header_model_name(
        {"engine": "gigaam"}) == "GigaAM 4"


def test_whisper_catalog_entries_are_named():
    _i18n, settings_window, _catalog = _lazy_modules()
    names = {
        "large-v3-turbo": "Whisper \u00b7 Large 3 Turbo",
        "large-v3": "Whisper \u00b7 Large 3",
        "medium": "Whisper \u00b7 Medium",
        "small": "Whisper \u00b7 Small",
    }
    for model, expected in names.items():
        assert settings_window.header_model_name(
            {"engine": "whisper", "model": model}) == expected


def test_an_empty_model_reads_as_the_default():
    _i18n, settings_window, _catalog = _lazy_modules()
    assert settings_window.header_model_name(
        {}) == "Whisper \u00b7 Large 3 Turbo"
    assert settings_window.header_model_name(
        {"engine": "whisper", "model": ""}) == "Whisper \u00b7 Large 3 Turbo"


def test_a_local_folder_or_repo_id_shows_its_last_segment():
    _i18n, settings_window, _catalog = _lazy_modules()
    assert settings_window.header_model_name(
        {"engine": "whisper", "model": "D:\\models\\my-whisper"}) == (
            "my-whisper")
    assert settings_window.header_model_name(
        {"engine": "whisper", "model": "my-whisper/"}) == "my-whisper"
    assert settings_window.header_model_name(
        {"engine": "whisper",
         "model": "Systran/faster-whisper-large-v3"}) == (
             "faster-whisper-large-v3")


def test_an_unknown_engine_takes_the_whisper_branch():
    _i18n, settings_window, _catalog = _lazy_modules()
    assert settings_window.header_model_name(
        {"engine": "parakeet", "model": "large-v3"}) == (
            "Whisper \u00b7 Large 3")


# -- the header on a live Tk root --------------------------------------------
@pytest.fixture(scope="module")
def tk_root():
    if sys.platform != "win32":
        pytest.skip("settings_window uses Windows APIs")
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        # The same retry as test_settings_layout.py: a fresh Tk() right after
        # another module destroyed its root can hit the Tcl re-init.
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


def _header_host(root, cfg, monkeypatch):
    """The header alone on a bare root; the CUDA probes never load a runtime."""
    i18n, settings_window, _catalog = _lazy_modules()
    pytest.importorskip("tkinter")
    monkeypatch.setattr(settings_window, "cuda_available", lambda: False)
    monkeypatch.setattr(settings_window, "whisper_cuda_devices", lambda: 1)

    class Host(settings_window.SettingsWindow):
        def __init__(self):
            self.win = root
            self.cfg = cfg
            self.tr = lambda key, **kw: i18n.t(cfg, key, **kw)
            self._px = lambda value: int(round(value))
            self._build_header()

    return Host()


def _cfg(**over):
    cfg = {"locale": "en", "engine": "whisper", "model": "large-v3-turbo",
           "gigaam_model": "v4_rnnt", "device": "cuda",
           "compute_type": "float16", "language": "en"}
    cfg.update(over)
    return cfg


@pytest.fixture()
def whisper_header(tk_root, monkeypatch):
    cfg = _cfg()
    host = _header_host(tk_root, cfg, monkeypatch)
    yield host, cfg
    _clear_root(tk_root)


@pytest.fixture()
def gigaam_header(tk_root, monkeypatch):
    cfg = _cfg(engine="gigaam")
    host = _header_host(tk_root, cfg, monkeypatch)
    yield host, cfg
    _clear_root(tk_root)


def test_header_names_the_whisper_model(whisper_header):
    host, _cfg_used = whisper_header
    assert host.header_model.cget("text") == (
        "Whisper \u00b7 Large 3 Turbo")


def test_header_names_the_gigaam_checkpoint(gigaam_header):
    host, _cfg_used = gigaam_header
    assert host.header_model.cget("text") == "GigaAM 4 \u00b7 RNNT"


def test_switching_the_engine_updates_the_header_in_place(whisper_header):
    host, cfg = whisper_header
    cfg.update(engine="gigaam", gigaam_model="v4_ctc")
    host._refresh_header_model()
    assert host.header_model.cget("text") == "GigaAM 4 \u00b7 CTC"
    cfg.update(engine="whisper", model="medium")
    host._refresh_header_model()
    assert host.header_model.cget("text") == "Whisper \u00b7 Medium"


def test_switching_the_gigaam_checkpoint_updates_the_header(gigaam_header):
    host, cfg = gigaam_header
    cfg["gigaam_model"] = "v4_ctc"
    host._refresh_header_model()
    assert host.header_model.cget("text") == "GigaAM 4 \u00b7 CTC"


def test_switching_the_whisper_model_updates_the_header(whisper_header):
    host, cfg = whisper_header
    cfg["model"] = "small"
    host._refresh_header_model()
    assert host.header_model.cget("text") == "Whisper \u00b7 Small"


# -- the pill: big model name, truthful device line --------------------------
def test_the_model_name_is_large_and_bold(whisper_header):
    host, _cfg_used = whisper_header
    font = str(host.header_model.cget("font"))
    assert "13" in font and "bold" in font


def test_the_device_line_is_smaller_than_the_name(whisper_header):
    host, _cfg_used = whisper_header
    assert str(host.header_fact.cget("font")).endswith(" 9")
    assert str(host.header_model.cget("font")) != str(host.header_fact.cget("font"))


def test_whisper_reads_the_ctranslate2_device(whisper_header):
    host, _cfg_used = whisper_header
    assert host.header_fact.cget("text") == "CUDA float16  \u00b7  English"


def test_gigaam_reads_the_cpu_torch_build(gigaam_header):
    host, _cfg_used = gigaam_header
    assert host.header_fact.cget("text") == "CPU  \u00b7  English"


def test_switching_the_engine_updates_the_device_line(whisper_header):
    host, cfg = whisper_header
    cfg.update(engine="gigaam", gigaam_model="v4_ctc")
    host._refresh_header_model()
    assert host.header_fact.cget("text") == "CPU  \u00b7  English"
    cfg["engine"] = "whisper"
    host._refresh_header_model()
    assert host.header_fact.cget("text") == "CUDA float16  \u00b7  English"


def test_the_header_survives_a_narrow_window(tk_root, monkeypatch):
    tk_root.geometry("320x200")
    host = _header_host(tk_root, _cfg(), monkeypatch)
    try:
        tk_root.update_idletasks()
        tk_root.update()
        text = host.header_model.cget("text")
    finally:
        _clear_root(tk_root)
        tk_root.geometry("900x600")
    assert text == "Whisper \u00b7 Large 3 Turbo"
