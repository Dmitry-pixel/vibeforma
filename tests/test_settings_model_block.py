"""The model block, the acceleration line and the input device (card-407).

Pure helpers are checked without a window; the tab tests build one live tab
on a bare Tk root, as test_settings_layout.py does. The verdict on the real
window stays with the person.
"""
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCALES = ROOT / "app" / "locales"


def _lazy_modules():
    if sys.platform != "win32":
        pytest.skip("settings_window uses Windows APIs")
    import engine_catalog
    import i18n
    import settings_window
    return i18n, settings_window, engine_catalog


# -- the acceleration line ---------------------------------------------------
def test_gigaam_reads_the_cpu_torch_build():
    _i18n, settings_window, _catalog = _lazy_modules()
    cfg = {"engine": "gigaam", "device": "cuda", "compute_type": "float16"}
    assert settings_window.engine_accel_label(
        cfg, torch_cuda=False, cuda_devices=1) == "CPU"


def test_gigaam_on_a_cuda_torch_reads_cuda():
    _i18n, settings_window, _catalog = _lazy_modules()
    assert settings_window.engine_accel_label(
        {"engine": "gigaam"}, torch_cuda=True, cuda_devices=0) == "CUDA"


def test_whisper_reads_the_ctranslate2_device():
    _i18n, settings_window, _catalog = _lazy_modules()
    cfg = {"engine": "whisper", "device": "cuda", "compute_type": "float16"}
    assert settings_window.engine_accel_label(
        cfg, torch_cuda=False, cuda_devices=1) == "CUDA float16"


def test_a_stale_cuda_config_reads_as_the_cpu_it_will_use():
    _i18n, settings_window, _catalog = _lazy_modules()
    cfg = {"engine": "whisper", "device": "cuda", "compute_type": "float16"}
    assert settings_window.engine_accel_label(
        cfg, torch_cuda=False, cuda_devices=0) == "CPU"


def test_a_cpu_compute_type_is_named():
    _i18n, settings_window, _catalog = _lazy_modules()
    cfg = {"engine": "whisper", "device": "cpu", "compute_type": "int8"}
    assert settings_window.engine_accel_label(
        cfg, torch_cuda=False, cuda_devices=0) == "CPU int8"


def test_a_gpu_only_compute_type_is_never_claimed_on_cpu():
    _i18n, settings_window, _catalog = _lazy_modules()
    cfg = {"engine": "whisper", "device": "cpu", "compute_type": "float16"}
    assert settings_window.engine_accel_label(
        cfg, torch_cuda=False, cuda_devices=0) == "CPU"


def test_cuda_probe_is_false_without_torch(monkeypatch):
    _i18n, settings_window, _catalog = _lazy_modules()
    monkeypatch.setitem(sys.modules, "torch", None)
    assert settings_window.cuda_available() is False


def test_whisper_cuda_probe_reads_ctranslate2(monkeypatch):
    _i18n, settings_window, _catalog = _lazy_modules()
    fake = types.SimpleNamespace(get_cuda_device_count=lambda: 2)
    monkeypatch.setitem(sys.modules, "ctranslate2", fake)
    assert settings_window.whisper_cuda_devices() == 2


def test_whisper_cuda_probe_is_zero_without_the_runtime(monkeypatch):
    _i18n, settings_window, _catalog = _lazy_modules()
    monkeypatch.setitem(sys.modules, "ctranslate2", None)
    assert settings_window.whisper_cuda_devices() == 0


def test_cuda_probe_follows_torch(monkeypatch):
    _i18n, settings_window, _catalog = _lazy_modules()
    fake = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert settings_window.cuda_available() is True


# -- the state of a model's files -------------------------------------------
def test_a_catalog_model_on_disk_reads_as_ready(tmp_path, monkeypatch):
    _i18n, settings_window, _catalog = _lazy_modules()
    monkeypatch.setattr(settings_window, "MODELS_DIR", str(tmp_path))
    (tmp_path / "large-v3-turbo").mkdir()
    (tmp_path / "large-v3-turbo" / "model.bin").write_bytes(b"weights")
    assert settings_window.model_on_disk("large-v3-turbo") is True
    assert settings_window.model_state_key(
        "large-v3-turbo") == "model.state_on_disk"


def test_a_model_with_no_files_will_be_downloaded(tmp_path, monkeypatch):
    _i18n, settings_window, _catalog = _lazy_modules()
    monkeypatch.setattr(settings_window, "MODELS_DIR", str(tmp_path))
    assert settings_window.model_on_disk("large-v3-turbo") is False
    assert settings_window.model_state_key(
        "large-v3-turbo") == "model.state_download"


def test_a_folder_model_reads_the_folder_itself(tmp_path):
    _i18n, settings_window, _catalog = _lazy_modules()
    folder = tmp_path / "my-model"
    folder.mkdir()
    assert settings_window.model_on_disk(str(folder)) is False
    (folder / "model.bin").write_bytes(b"weights")
    assert settings_window.model_on_disk(str(folder)) is True


def test_a_gigaam_checkpoint_reads_its_weights(tmp_path, monkeypatch):
    _i18n, settings_window, catalog = _lazy_modules()
    import asr_gigaam
    monkeypatch.setattr(asr_gigaam, "MODELS_DIR", str(tmp_path))
    assert settings_window.model_on_disk("v4_rnnt",
                                         catalog.GIGAAM) is False
    folder = tmp_path / "gigaam"
    folder.mkdir()
    folder.joinpath("v4_rnnt.ckpt").write_bytes(b"weights")
    # A dual-head checkpoint is partial without its two tokenizers (card-431).
    assert asr_gigaam.weights_ready("v4_rnnt") is False
    folder.joinpath("v4_rnnt_raw_tokenizer.model").write_bytes(b"tok")
    folder.joinpath("v4_rnnt_e2e_tokenizer.model").write_bytes(b"tok")
    assert asr_gigaam.weights_ready("v4_rnnt") is True
    assert settings_window.model_on_disk("v4_rnnt",
                                         catalog.GIGAAM) is True


def test_the_gigaam_picker_offers_the_third_checkpoint(model_tab):
    _i18n, settings_window, _catalog = _lazy_modules()
    host = model_tab
    # Card-433/457: the picker reads the catalog, so Multilingual-v2 appears
    # beside the two v4 checkpoints without a new list anywhere.
    menu = host.language_pickers["gigaam"]["menu"]
    end = menu.index("end")
    labels = [str(menu.entrycget(i, "label")) for i in range(end + 1)]
    assert any("multilingual_v2_rnnt" in label for label in labels)
    assert "multilingual_v2_rnnt" in host._gigaam_by_name.values()
    assert host.tr("gigaam.model.multilingual_v2_rnnt") in host._gigaam_by_name
    assert (settings_window.GIGAAM_HEADER_NAMES["multilingual_v2_rnnt"]
            == "GigaAM Multilingual-v2 \u00b7 RNNT")


# -- the line after a failed switch -----------------------------------------
def _tr(cfg):
    i18n, _settings_window, _catalog = _lazy_modules()
    return lambda key, **kw: i18n.t(cfg, key, **kw)


def test_a_failed_switch_names_the_model_that_stayed():
    cfg = {"locale": "en"}
    tr = _tr(cfg)
    line = _lazy_modules()[1].switch_failed_line(tr, {
        "name": "large-v3-turbo", "ok": False,
        "current": "small", "reason": "RuntimeError: weights"})
    assert line == tr("model.switch_failed", name="large-v3-turbo",
                      current="small")
    assert "large-v3-turbo" in line
    assert "small" in line


def test_a_download_failure_keeps_the_408_wording():
    cfg = {"locale": "en"}
    tr = _tr(cfg)
    line = _lazy_modules()[1].switch_failed_line(tr, {
        "name": "large-v3-turbo", "ok": False, "current": "small",
        "reason": "notify.model_download_failed"})
    assert tr("notify.model_download_failed",
              name="large-v3-turbo") in line
    assert tr("model.switch_failed", name="large-v3-turbo",
              current="small") in line


# -- the service publishes the outcome --------------------------------------
def _switch_host(cfg, reload_ok):
    import logging

    import vibeforma.settings_ops as settings_ops

    class Engine:
        def reload_model(self, name):
            if reload_ok:
                self.cfg["model"] = name
            return reload_ok

    host = object.__new__(settings_ops.SettingsOps)
    host.cfg = cfg
    host.live = {}
    host.log = logging.getLogger("test.settings")
    host.state = settings_ops.STATE_IDLE
    host.tray = None
    engine = Engine()
    engine.cfg = cfg
    host.asr = engine
    return host, settings_ops


def test_the_service_publishes_a_download_failure(monkeypatch):
    import asr
    cfg = {"locale": "en", "model": "small"}
    host, settings_ops = _switch_host(cfg, reload_ok=True)
    monkeypatch.setattr(settings_ops, "save", lambda _cfg: None)

    def no_download(name, log):
        raise asr.ModelDownloadError(name, "no route")

    monkeypatch.setattr(asr, "_resolve_model", no_download)
    progress = {}
    host._switch_model_worker("large-v3-turbo", True, progress)

    assert host.live["model_switch"] == {
        "name": "large-v3-turbo", "ok": False,
        "reason": "notify.model_download_failed"}
    assert progress["phase"] == "error"
    assert cfg["model"] == "small"


def test_the_service_publishes_a_load_failure(monkeypatch):
    import asr
    cfg = {"locale": "en", "model": "small"}
    host, settings_ops = _switch_host(cfg, reload_ok=False)
    monkeypatch.setattr(settings_ops, "save", lambda _cfg: None)
    monkeypatch.setattr(asr, "_resolve_model",
                        lambda name, log: ("folder", True))
    progress = {}
    host._switch_model_worker("large-v3-turbo", True, progress)

    assert host.live["model_switch"] == {
        "name": "large-v3-turbo", "ok": False, "reason": "notify.model_failed"}
    assert cfg["model"] == "small"


def test_the_service_publishes_a_successful_switch(monkeypatch):
    import asr
    cfg = {"locale": "en", "model": "small"}
    host, settings_ops = _switch_host(cfg, reload_ok=True)
    monkeypatch.setattr(settings_ops, "save", lambda _cfg: None)
    monkeypatch.setattr(asr, "_resolve_model",
                        lambda name, log: ("folder", True))
    progress = {}
    host._switch_model_worker("large-v3-turbo", True, progress)

    assert host.live["model_switch"] == {
        "name": "large-v3-turbo", "ok": True, "reason": ""}
    assert progress["phase"] == "done"


# -- the tabs on a live Tk root ----------------------------------------------
@pytest.fixture(scope="module")
def tk_root():
    if sys.platform != "win32":
        pytest.skip("settings_window uses Windows APIs")
    tk = pytest.importorskip("tkinter")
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


def _fake_svc(cfg, live=None, devices=("Built-in Mic",)):
    return types.SimpleNamespace(
        cfg=cfg,
        live=live if live is not None else {},
        pending_model_update={},
        model_update_state="idle",
        engine_choices=lambda: [("whisper", "Whisper", True),
                                ("gigaam", "GigaAM", True)],
        input_device_names=lambda: list(devices),
        open_onboarding=lambda: None,
    )


def _model_host(root, cfg, live=None):
    import logging
    i18n, settings_window, _catalog = _lazy_modules()
    tk = pytest.importorskip("tkinter")

    class Host(settings_window.SettingsWindow):
        def __init__(self):
            self.win = root
            self.cfg = cfg
            self.svc = _fake_svc(cfg, live)
            self.tr = lambda key, **kw: i18n.t(cfg, key, **kw)
            self._px = lambda value: int(round(value))
            self.log = logging.getLogger("test.settings")
            self.rows = {}
            self._search_index = []
            self._frame_key = {}
            frame = tk.Frame(root)
            self._frame_key[frame] = "model"
            frame.pack()
            self.frame = frame
            self._build_model_tab(frame)

    return Host()


def _tab_host(root, cfg, builder_name, key, devices=("Built-in Mic",)):
    i18n, settings_window, _catalog = _lazy_modules()
    tk = pytest.importorskip("tkinter")

    class Host(settings_window.SettingsWindow):
        def __init__(self):
            self.win = root
            self.cfg = cfg
            self.svc = _fake_svc(cfg, devices=devices)
            self.tr = lambda k, **kw: i18n.t(cfg, k, **kw)
            self._px = lambda value: int(round(value))
            self.rows = {}
            self._search_index = []
            self._frame_key = {}
            self.win_frame = tk.Frame(root)
            self._frame_key[self.win_frame] = key
            self.win_frame.pack()
            getattr(self, builder_name)(self.win_frame)

    return Host()


def _model_cfg(engine="whisper"):
    return {"locale": "en", "language": "en", "engine": engine,
            "model": "small", "gigaam_model": "v4_rnnt",
            "compute_type": "float16", "device": "cuda",
            "model_folders": [], "model_keep_old": True}


@pytest.fixture()
def model_tab(tk_root):
    host = _model_host(tk_root, _model_cfg())
    yield host
    _clear_root(tk_root)


def test_the_whisper_model_and_its_folders_are_the_block(model_tab):
    host = model_tab
    assert host.whisper_box.winfo_manager() == "grid"
    assert host.gigaam_box.winfo_manager() == ""
    assert host.v_model.get() == "small"
    assert hasattr(host, "folder_list")
    assert hasattr(host, "model_update_button")


def test_the_gigaam_engine_shows_its_own_weights_row(model_tab):
    host = model_tab
    folders = host.folder_list
    host._show_engine_model("gigaam")
    assert host.gigaam_box.winfo_manager() == "grid"
    assert host.whisper_box.winfo_manager() == ""
    assert host.gigaam_name.winfo_manager() == "grid"
    assert host.gigaam_state.winfo_manager() == "grid"
    # A regrid of the same widgets: the window is never rebuilt.
    assert host.folder_list is folders
    host._show_engine_model("whisper")
    assert host.whisper_box.winfo_manager() == "grid"
    assert host.gigaam_box.winfo_manager() == ""


# -- the revision proposal while it downloads (card-422) ---------------------
def _offer(host, model, state):
    host.svc.pending_model_update = {model: {}} if model else {}
    host.svc.model_update_state = state
    host._refresh_model_update()


def test_a_fresh_revision_keeps_the_button_live(model_tab):
    host = model_tab
    _offer(host, "small", "found")
    assert host.model_update_button.cget("state") == "normal"
    assert host.model_update_button.cget("text") == host.tr("model.update_now")
    assert host.model_decline_button.cget("state") == "normal"


def test_a_running_update_disables_the_buttons_and_says_so(model_tab):
    host = model_tab
    _offer(host, "small", "updating")
    assert host.model_update_button.cget("state") == "disabled"
    assert host.model_update_button.cget("text") == "Updating\u2026"
    assert host.model_decline_button.cget("state") == "disabled"
    status = host.model_update_status.cget("text")
    assert status == host.tr("model.update_downloading")
    assert "service is busy" not in status


def test_a_finished_update_clears_the_offer_and_the_label(model_tab):
    host = model_tab
    _offer(host, "", "done")
    assert host.model_update_label.cget("text") == ""
    assert host.model_update_button.cget("state") == "disabled"
    assert host.model_decline_button.cget("state") == "disabled"
    assert (host.model_update_status.cget("text")
            == host.tr("model.update_done"))


def test_a_failed_update_brings_the_button_back(model_tab):
    host = model_tab
    _offer(host, "small", "error")
    assert host.model_update_button.cget("state") == "normal"
    assert host.model_update_button.cget("text") == "Update"
    assert (host.model_update_status.cget("text")
            == host.tr("model.update_failed"))


def test_a_programmatic_update_click_is_ignored_while_downloading(model_tab):
    host = model_tab
    calls = []
    host.svc.apply_pending_model_update = lambda model: calls.append(model) or True
    _offer(host, "small", "updating")
    host._update_model_now()
    assert calls == []
    _offer(host, "small", "found")
    host._update_model_now()
    assert calls == ["small"]


def test_a_failed_switch_puts_the_field_back_and_names_the_reason(tk_root):
    cfg = _model_cfg()
    cfg["model"] = "small"
    live = {"model_switch": {"name": "large-v3-turbo", "ok": False,
                             "reason": "notify.model_download_failed"}}
    host = _model_host(tk_root, cfg, live)
    try:
        host.v_model.set("large-v3-turbo")
        host._sync_model_after_switch()
        assert host.v_model.get() == "small"
        text = host.model_status.cget("text")
        tr = _tr(cfg)
        assert tr("model.switch_failed", name="large-v3-turbo",
                  current="small") in text
        assert tr("notify.model_download_failed",
                  name="large-v3-turbo") in text
    finally:
        _clear_root(tk_root)


def test_a_successful_switch_only_mirrors_the_live_model(tk_root):
    cfg = _model_cfg()
    cfg["model"] = "large-v3-turbo"
    live = {"model_switch": {"name": "large-v3-turbo", "ok": True,
                             "reason": ""}}
    host = _model_host(tk_root, cfg, live)
    try:
        host.v_model.set("small")
        host.model_status.configure(text="done")
        host._sync_model_after_switch()
        assert host.v_model.get() == "large-v3-turbo"
        assert host.model_status.cget("text") == "done"
    finally:
        _clear_root(tk_root)


# -- the input device lives on the record tab -------------------------------
def _texts(widget):
    out = []
    for child in widget.winfo_children():
        try:
            text = child.cget("text")
        except Exception:  # noqa: BLE001 - a widget without a text option
            text = ""
        if text:
            out.append(str(text))
        out.extend(_texts(child))
    return out


def test_the_record_tab_carries_the_input_device(tk_root):
    i18n, settings_window, _catalog = _lazy_modules()
    cfg = {"locale": "en", "input_device": ""}
    host = _tab_host(tk_root, cfg, "_build_record_tab", "record")
    try:
        assert host.v_device.get() == host._device_default
        assert i18n.t(cfg, "settings.device") in _texts(host.win_frame)
    finally:
        _clear_root(tk_root)


def test_the_system_tab_no_longer_shows_the_input_device(tk_root):
    i18n, settings_window, _catalog = _lazy_modules()
    cfg = {"locale": "en", "input_device": "USB Mic"}
    host = _tab_host(tk_root, cfg, "_build_system_tab", "system")
    try:
        assert not hasattr(host, "v_device")
        assert i18n.t(cfg, "settings.device") not in _texts(host.win_frame)
    finally:
        _clear_root(tk_root)


# -- the new keys, both languages -------------------------------------------
def test_the_new_keys_are_in_both_locales():
    ru = json.loads((LOCALES / "ru.json").read_text(encoding="utf-8"))
    en = json.loads((LOCALES / "en.json").read_text(encoding="utf-8"))
    for key in ("model.state_on_disk", "model.state_download",
                "model.switch_failed"):
        assert ru.get(key), key
        assert en.get(key), key
    placeholders = ("{name}", "{current}")
    for token in placeholders:
        assert token in ru["model.switch_failed"]
        assert token in en["model.switch_failed"]
    # A download cause reuses the wording card-408 already ships.
    assert "model.switch_download_failed" not in ru
    assert "model.switch_download_failed" not in en
    assert "notify.model_download_failed" in ru
    assert "notify.model_download_failed" in en


# -- a GigaAM-only install (card-451) ---------------------------------------
def test_gigaam_only_tab_marks_no_whisper_model_active(tk_root):
    _i18n, _settings_window, _catalog = _lazy_modules()
    import model_catalog
    cfg = _model_cfg(engine="gigaam")
    cfg["model"] = ""
    host = _model_host(tk_root, cfg)
    try:
        # No Whisper row of the seven is marked active, the model field
        # carries no substituted default, and the state line names what is
        # missing instead of a disk state of no model.
        for entry in model_catalog.LANGUAGE_MODELS:
            if entry.engine == "whisper":
                assert host._language_model_active(entry) is False
        assert host.v_model.get() == ""
        assert host.model_state.cget("text") == host.tr(
            "settings.whisper_not_selected")
        assert host.tr("settings.whisper_not_selected") == \
            "no Whisper model selected"
    finally:
        _clear_root(tk_root)


def test_gigaam_only_refused_switch_returns_to_the_not_selected_line(tk_root):
    cfg = _model_cfg(engine="gigaam")
    cfg["model"] = ""
    live = {"model_switch": {"name": "large-v3", "ok": False,
                             "reason": "model.whisper_not_installed"}}
    host = _model_host(tk_root, cfg, live)
    try:
        host.v_model.set("large-v3")
        host._sync_model_after_switch()
        assert host.v_model.get() == ""
        assert host.model_state.cget("text") == host.tr(
            "settings.whisper_not_selected")
        text = host.model_status.cget("text")
        assert _tr(cfg)("model.whisper_not_installed",
                        name="large-v3") in text
    finally:
        _clear_root(tk_root)


def test_the_card_451_keys_are_in_both_locales():
    ru = json.loads((LOCALES / "ru.json").read_text(encoding="utf-8"))
    en = json.loads((LOCALES / "en.json").read_text(encoding="utf-8"))
    for key in ("settings.whisper_not_selected",
                "model.whisper_not_installed", "engine.not_installed"):
        assert ru.get(key), key
        assert en.get(key), key
    assert en["settings.whisper_not_selected"] == "no Whisper model selected"
    # The card's own Russian wording (prohibition 19: \u escapes).
    assert "\u043c\u043e\u0434\u0435\u043b\u044c Whisper \u043d\u0435 " \
        "\u0432\u044b\u0431\u0440\u0430\u043d\u0430" in ru[
            "settings.whisper_not_selected"]
