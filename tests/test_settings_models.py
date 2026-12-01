"""The language-model surface of the Model tab (card-433, card-457).

Two dropdowns, one per engine, over the installer's own store (card-432):
each lists the engine's catalog with sizes and marks the single model that
lies on disk and goes into dictation. Picking an absent model at a free slot
downloads it; a full slot refuses by name. The model of the other engine is
removable and its config value is cleared; the dictation's own model stays.
Leftovers of older installs stand on their own list and are only removed by
hand. No network, no real weights, and the person's Hugging Face cache is
never read: HF_HUB_CACHE points at a temp folder through the whole file.
"""
from __future__ import annotations

import json
import shutil
import sys
import threading
from pathlib import Path

import model_catalog
import model_files
import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCALES = ROOT / "app" / "locales"

CATALOG_IDS = ["large-v3", "large-v3-turbo", "medium", "small",
               "v4_rnnt", "v4_ctc", "multilingual_v2_rnnt"]
WHISPER_IDS = ["large-v3", "large-v3-turbo", "medium", "small"]
GIGAAM_IDS = ["v4_rnnt", "v4_ctc", "multilingual_v2_rnnt"]

MANAGER_KEYS = ("model.manager_g", "model.manager_note", "model.size_gb",
                "model.state_absent", "model.state_shared", "model.download",
                "model.delete", "model.cancel_download", "model.progress",
                "model.delete_active", "model.delete_done",
                "model.already_on_disk", "model.delete_cache_only",
                "model.download_failed", "model.absent_switch",
                "model.pick_whisper", "model.pick_gigaam",
                "model.choose_entry", "model.others_g", "model.others_note",
                "model.others_empty", "model.slot_taken_engine",
                "model.slot_taken_two")


@pytest.fixture(autouse=True)
def _isolated_shared_cache(tmp_path, monkeypatch):
    """The stdlib cache walk reads a temp folder, never the person's one."""
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf-cache"))


class _Log:
    """Logger stub: records lines, never writes to disk."""

    def __init__(self):
        self.lines = []

    def _add(self, level, fmt, *args):
        self.lines.append((level, fmt % args if args else str(fmt)))

    def info(self, fmt, *args):
        self._add("info", fmt, *args)

    def warning(self, fmt, *args):
        self._add("warning", fmt, *args)

    def debug(self, fmt, *args):
        self._add("debug", fmt, *args)

    def exception(self, fmt, *args):
        self._add("error", fmt, *args)


class _Tray:
    def __init__(self):
        self.messages = []

    def notify(self, msg, title="VibeForma"):
        self.messages.append(str(msg))


def _cfg(**over):
    cfg = {"locale": "en", "language": "en", "engine": "whisper",
           "model": "large-v3-turbo", "gigaam_model": "v4_rnnt"}
    cfg.update(over)
    return cfg


def _whisper_folder(root, name, size=1048576):
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.bin").write_bytes(b"w" * size)
    return folder


def _gigaam_weights(root, checkpoint):
    folder = Path(root) / "gigaam"
    folder.mkdir(parents=True, exist_ok=True)
    for name in model_files.weight_files(checkpoint):
        folder.joinpath(name).write_bytes(b"w" * 512)
    return folder


def _shared_cache(tmp_path, repo):
    snapshot = (tmp_path / "hf-cache" / ("models--" + repo.replace("/", "--"))
                / "snapshots" / "rev-one")
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").write_bytes(b"c" * 4096)
    return snapshot


# -- the service over a temp root -------------------------------------------
def _ops_host(cfg, root, monkeypatch):
    """The settings part of the service with the store rooted at a temp dir."""
    pytest.importorskip("numpy")
    import config
    import vibeforma.settings_ops as ops_module

    from vibeforma import STATE_IDLE

    host = object.__new__(ops_module.SettingsOps)
    host.cfg = cfg
    host.live = {}
    host.log = _Log()
    host.state = STATE_IDLE
    host.tray = None
    host.states = []
    host._set_state = host.states.append
    monkeypatch.setattr(config, "MODELS_DIR", str(root))
    monkeypatch.setattr(ops_module, "save", lambda _cfg: None)
    return host, ops_module


def _inline_threads(monkeypatch, ops_module):
    """The download worker runs inside the test: no waiting on threads."""

    class _Thread:
        def __init__(self, target=None, args=(), daemon=None, **_kwargs):
            self._target = target
            self._args = args

        def start(self):
            self._target(*self._args)

    monkeypatch.setattr(ops_module.threading, "Thread", _Thread)


def test_the_list_carries_the_seven_models_of_both_engines():
    assert [entry.id for entry in model_catalog.LANGUAGE_MODELS] == CATALOG_IDS


def test_deleting_an_inactive_model_frees_its_bytes(tmp_path, monkeypatch):
    root = tmp_path / "models"
    folder = _whisper_folder(root, "medium")
    host, _ops = _ops_host(_cfg(), root, monkeypatch)

    result = host.delete_model("medium")

    assert result == {"ok": True, "code": "", "freed": 1048576}
    assert not folder.exists()
    assert host.live["model_manager"] == {
        "op": "delete", "name": "medium", "ok": True, "code": "",
        "detail": ""}


def test_the_current_dictation_model_cannot_be_deleted(tmp_path, monkeypatch):
    root = tmp_path / "models"
    medium = _whisper_folder(root, "medium")
    host, _ops = _ops_host(_cfg(model="medium"), root, monkeypatch)

    result = host.delete_model("medium")

    assert result == {"ok": False, "code": "ModelInUse", "freed": 0}
    assert medium.is_dir()
    assert host.live["model_manager"]["code"] == "ModelInUse"


def test_the_other_engines_model_is_deleted_and_its_value_cleared(
        tmp_path, monkeypatch):
    root = tmp_path / "models"
    weights = _gigaam_weights(root, "v4_rnnt")
    host, ops_module = _ops_host(_cfg(), root, monkeypatch)
    saved = []
    monkeypatch.setattr(ops_module, "save", lambda cfg: saved.append(dict(cfg)))

    result = host.delete_model("v4_rnnt")

    assert result["ok"] is True
    assert not weights.joinpath("v4_rnnt.ckpt").exists()
    assert host.cfg["gigaam_model"] == ""
    assert saved and saved[-1]["gigaam_model"] == ""


def test_a_repo_id_in_the_config_still_marks_its_row_active(tmp_path,
                                                            monkeypatch):
    root = tmp_path / "models"
    folder = _whisper_folder(root, "medium")
    host, _ops = _ops_host(_cfg(model="Systran/faster-whisper-medium"),
                           root, monkeypatch)

    assert host.delete_model("medium")["code"] == "ModelInUse"
    assert folder.is_dir()


def test_a_shared_cache_only_model_refuses_and_the_cache_stays(tmp_path,
                                                              monkeypatch):
    root = tmp_path / "models"
    snapshot = _shared_cache(tmp_path, "Systran/faster-whisper-large-v3")
    before = (snapshot / "model.bin").read_bytes()
    asked = []
    import model_store
    monkeypatch.setattr(model_store, "delete",
                        lambda *_args, **_kwargs: asked.append(1) or True)
    host, _ops = _ops_host(_cfg(), root, monkeypatch)

    result = host.delete_model("large-v3")

    assert result == {"ok": False, "code": "CacheOnly", "freed": 0}
    assert asked == []                        # the store was never asked
    assert (snapshot / "model.bin").read_bytes() == before
    assert any("shared Hugging Face cache" in line
               for _level, line in host.log.lines)


def test_a_model_with_no_files_anywhere_is_not_on_disk(tmp_path, monkeypatch):
    host, _ops = _ops_host(_cfg(), tmp_path / "models", monkeypatch)

    assert host.delete_model("small")["code"] == "ModelNotOnDisk"


def test_a_users_own_folder_is_never_a_row_or_a_target(tmp_path, monkeypatch):
    folder = tmp_path / "own-ct2"
    folder.mkdir()
    (folder / "model.bin").write_bytes(b"weights")
    host, _ops = _ops_host(_cfg(), tmp_path / "models", monkeypatch)

    assert host.delete_model(str(folder))["code"] == "UnknownModel"
    assert folder.is_dir()                    # card-264: never a target


def test_a_model_on_disk_answers_already_without_waking_a_loader(
        tmp_path, monkeypatch):
    root = tmp_path / "models"
    folder = _whisper_folder(root, "medium")
    host, ops_module = _ops_host(_cfg(), root, monkeypatch)
    _inline_threads(monkeypatch, ops_module)
    loaders = []
    monkeypatch.setattr(ops_module, "whisper_download_runner",
                        lambda *args: loaders.append(args) or "downloaded")
    progress = {}

    host.download_model("medium", progress)

    assert loaders == []                      # no second copy, no loader
    assert progress["phase"] == "done" and progress["detail"] == "already"
    assert host.live["model_manager"] == {
        "op": "download", "name": "medium", "ok": True, "code": "already",
        "detail": ""}
    assert host.cfg["model"] == "medium"      # the pick is the engine's model
    assert list(folder.iterdir()) == [folder / "model.bin"]


def test_a_shared_model_is_adopted_not_duplicated(tmp_path, monkeypatch):
    root = tmp_path / "models"
    snapshot = _shared_cache(tmp_path, "Systran/faster-whisper-medium")
    host, ops_module = _ops_host(_cfg(), root, monkeypatch)
    _inline_threads(monkeypatch, ops_module)
    loaders = []
    monkeypatch.setattr(ops_module, "whisper_download_runner",
                        lambda *args: loaders.append(args) or "downloaded")
    progress = {}

    host.download_model("medium", progress)

    assert loaders == []
    assert not (root / "medium").exists()     # no copy under the root
    assert host.live["model_manager"]["code"] == "already"
    assert host.cfg["model"] == "medium"      # usable where it already lies
    assert (snapshot / "model.bin").is_file()


def test_a_fresh_gigaam_checkpoint_streams_through_the_store(tmp_path,
                                                             monkeypatch):
    root = tmp_path / "models"
    body = b"ckpt" * 512
    import model_store
    monkeypatch.setattr(model_store, "_md5",
                        lambda path: model_files.GIGAAM_MD5["v4_ctc"])

    class _Source:
        def __init__(self, *_args, **_kwargs):
            self._left = body

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read(self, size):
            chunk, self._left = self._left[:size], self._left[size:]
            return chunk

        def info(self):
            return {"Content-Length": str(len(body))}

    monkeypatch.setattr(model_store, "urlopen", _Source)
    host, ops_module = _ops_host(_cfg(), root, monkeypatch)
    _inline_threads(monkeypatch, ops_module)
    saved = []
    monkeypatch.setattr(ops_module, "save", lambda cfg: saved.append(dict(cfg)))
    progress = {}

    host.download_model("v4_ctc", progress)

    assert host.live["model_manager"] == {
        "op": "download", "name": "v4_ctc", "ok": True, "code": "",
        "detail": ""}
    assert (root / "gigaam" / "v4_ctc.ckpt").read_bytes() == body
    assert progress["phase"] == "done"
    assert progress["done"] == len(body)
    assert host.cfg["gigaam_model"] == "v4_ctc"
    assert saved and saved[-1]["gigaam_model"] == "v4_ctc"


def test_a_full_slot_refuses_by_name_and_keeps_the_config(tmp_path,
                                                          monkeypatch):
    root = tmp_path / "models"
    folder = _whisper_folder(root, "large-v3-turbo")
    host, ops_module = _ops_host(_cfg(), root, monkeypatch)
    _inline_threads(monkeypatch, ops_module)
    loaders = []
    monkeypatch.setattr(ops_module, "whisper_download_runner",
                        lambda *args: loaders.append(args) or "downloaded")
    progress = {}

    host.download_model("small", progress)

    assert loaders == []                      # refused before a byte
    assert progress["phase"] == "error"
    assert progress["code"] == "slot_taken"
    assert progress["engine"] == "whisper"
    assert progress["reason"] == "engine_has_model"
    assert progress["occupant"] == "large-v3-turbo"
    assert "delete large-v3-turbo first" in progress["advice"]
    manager = host.live["model_manager"]
    assert manager["ok"] is False
    assert manager["code"] == "slot_taken"
    assert manager["engine"] == "whisper"
    assert manager["occupant"] == "large-v3-turbo"
    assert host.cfg["model"] == "large-v3-turbo"
    assert folder.is_dir()
    assert not (root / "small").exists()


def test_a_cancelled_fetch_clears_the_partial_folder(tmp_path, monkeypatch):
    root = tmp_path / "models"
    host, ops_module = _ops_host(_cfg(), root, monkeypatch)
    _inline_threads(monkeypatch, ops_module)
    import model_store
    dest = root / "medium"

    def half_way(entry, _root, _progress, cancel):
        dest.mkdir(parents=True)
        (dest / "model.bin").write_bytes(b"half a download")
        host.cancel_download()                # the button was pressed
        assert cancel.is_set()
        raise model_store.DownloadCancelled(entry.id)

    monkeypatch.setattr(ops_module, "whisper_download_runner", half_way)
    progress = {}

    host.download_model("medium", progress)

    assert progress["phase"] == "cancelled"
    assert host.live["model_manager"]["code"] == "Cancelled"
    assert not dest.exists()                  # nothing half kept
    assert host._model_cancel is None         # the slot is free again


def test_a_failed_fetch_names_the_failure(tmp_path, monkeypatch):
    root = tmp_path / "models"
    host, ops_module = _ops_host(_cfg(), root, monkeypatch)
    _inline_threads(monkeypatch, ops_module)
    import model_store

    def refuses(entry, _root, _progress, _cancel):
        raise model_store.DownloadFailed("no route")

    monkeypatch.setattr(ops_module, "whisper_download_runner", refuses)
    progress = {}

    host.download_model("large-v3", progress)

    assert progress["phase"] == "error"
    assert progress["detail"] == "no route"
    assert host.live["model_manager"]["code"] == "DownloadFailed"


def test_a_running_take_gates_a_new_download(tmp_path, monkeypatch):
    from vibeforma import STATE_RECORDING
    host, _ops = _ops_host(_cfg(), tmp_path / "models", monkeypatch)
    host.state = STATE_RECORDING
    progress = {}

    host.download_model("small", progress)

    assert progress["phase"] == "busy"
    assert "model_manager" not in host.live


def test_a_running_take_gates_a_delete_too(tmp_path, monkeypatch):
    from vibeforma import STATE_RECORDING
    root = tmp_path / "models"
    folder = _whisper_folder(root, "small")
    host, _ops = _ops_host(_cfg(), root, monkeypatch)
    host.state = STATE_RECORDING

    assert host.delete_model("small")["code"] == "Busy"
    assert folder.is_dir()


def test_cancel_download_pulls_the_event_of_the_download_in_flight(
        tmp_path, monkeypatch):
    host, _ops = _ops_host(_cfg(), tmp_path / "models", monkeypatch)
    event = threading.Event()
    host._model_cancel = event

    host.cancel_download()

    assert event.is_set()


# -- the deleted engine reads unavailable -----------------------------------
def test_a_deleted_gigaam_value_disables_the_engine(tmp_path, monkeypatch):
    host, _ops = _ops_host(_cfg(gigaam_model=""), tmp_path / "models",
                           monkeypatch)
    host.tr = lambda key, **kw: key
    monkeypatch.setattr("engine_catalog.probe", lambda _id: (True, ""))

    rows = {engine_id: (label, enabled)
            for engine_id, label, enabled in host.engine_choices()}

    label, enabled = rows["gigaam"]
    assert enabled is False
    assert "engine.gigaam_not_installed" in label


def test_switching_to_the_deleted_gigaam_engine_refuses(tmp_path, monkeypatch):
    host, _ops = _ops_host(_cfg(gigaam_model=""), tmp_path / "models",
                           monkeypatch)
    host.tr = lambda key, **kw: " ".join([key, *map(str, kw.values())])
    host.tray = _Tray()
    monkeypatch.setattr("engine_catalog.probe", lambda _id: (True, ""))

    host._set_engine_worker("gigaam")

    assert host.cfg["engine"] == "whisper"
    assert len(host.tray.messages) == 1
    assert "engine.gigaam_not_installed" in host.tray.messages[0]


def test_the_deleted_engine_is_not_promised_to_the_api(tmp_path, monkeypatch):
    import vibeforma.api_engines as api_engines
    root = tmp_path / "models"
    _whisper_folder(root, "large-v3-turbo")
    _gigaam_weights(root, "v4_rnnt")
    host, _ops = _ops_host(_cfg(), root, monkeypatch)
    assert host.delete_model("v4_rnnt")["ok"] is True
    monkeypatch.setattr(api_engines, "models_root", lambda: str(root))
    monkeypatch.setattr(api_engines, "probe", lambda _id: (True, ""))
    monkeypatch.setattr(
        api_engines, "weights_ready",
        lambda model: (root / "gigaam" / (model + ".ckpt")).is_file())

    assert api_engines.available(host.cfg) == ["whisper"]


# -- the fetch child (no network: the child is a stand-in) -------------------
class _FakeChild:
    """The fetch child's shape: stdout lines, an exit code, its landings."""

    def __init__(self, lines, returncode=0, lands=()):
        self.stdout = iter(lines)
        self._returncode = returncode
        self._lands = list(lands)
        self.terminated = False

    def wait(self):
        for path in self._lands:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"w" * 16)
        return self._returncode

    def poll(self):
        return self._returncode

    def terminate(self):
        self.terminated = True


def _ops_module():
    pytest.importorskip("numpy")
    import vibeforma.settings_ops
    return vibeforma.settings_ops


def test_the_fetch_child_streams_progress_lines(tmp_path, monkeypatch):
    ops_module = _ops_module()
    root = tmp_path / "models"
    dest = root / "large-v3"
    child = _FakeChild(["PROGRESS 1048576 3145728\n", "noise\n"],
                       0, [dest / "model.bin"])
    monkeypatch.setattr(ops_module.subprocess, "Popen",
                        lambda *_args, **_kwargs: child)
    progress = {}
    entry = model_catalog.by_id("large-v3")

    outcome = ops_module.whisper_download_runner(entry, str(root), progress,
                                                 threading.Event())

    assert outcome == "downloaded"
    assert progress == {"phase": "download", "name": "large-v3",
                        "done": 1048576, "total": 3145728}


def test_a_cancelled_child_leaves_no_folder(tmp_path, monkeypatch):
    import model_store
    ops_module = _ops_module()
    root = tmp_path / "models"
    cancel = threading.Event()
    cancel.set()

    class _Silent:
        stdout = iter([])

        def wait(self):
            return -15

        def poll(self):
            return None

        def terminate(self):
            pass

    monkeypatch.setattr(ops_module.subprocess, "Popen",
                        lambda *_args, **_kwargs: _Silent())
    entry = model_catalog.by_id("large-v3")

    with pytest.raises(model_store.DownloadCancelled):
        ops_module.whisper_download_runner(entry, str(root), {}, cancel)

    assert not (root / "large-v3").exists()


def test_a_failed_child_leaves_no_folder(tmp_path, monkeypatch):
    import model_store
    ops_module = _ops_module()
    root = tmp_path / "models"
    dest = root / "large-v3"
    child = _FakeChild(["noise\n"], 1, [dest / "part.bin"])
    monkeypatch.setattr(ops_module.subprocess, "Popen",
                        lambda *_args, **_kwargs: child)
    entry = model_catalog.by_id("large-v3")

    with pytest.raises(model_store.DownloadFailed):
        ops_module.whisper_download_runner(entry, str(root), {},
                                           threading.Event())

    assert not dest.exists()


# -- the checkpoint switch refuses an absent checkpoint ----------------------
class _Engine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.loaded = []

    def reload_model(self, name):
        self.loaded.append(name)
        self.cfg["gigaam_model"] = name
        return True


def _gigaam_ops(cfg_over, root, monkeypatch):
    pytest.importorskip("numpy")
    import i18n
    host, ops_module = _ops_host(_cfg(**cfg_over), root, monkeypatch)
    engine = _Engine(host.cfg)
    host.asr = object()
    host.dictation_asr = engine
    host.tr = lambda key, **kw: i18n.t(host.cfg, key, **kw)
    # The checkpoint switch runs through the shared engine slot (card-435):
    # this host answers the protocol with its one engine, loading on demand.
    host.engine_slot = {}
    host._engine_slot_model = {}

    def acquire(engine_id, model_id):
        engine.loaded.append(model_id)
        host.engine_slot[engine_id] = engine
        host._engine_slot_model[engine_id] = model_id
        return engine

    host.acquire = acquire
    host.slot_model = lambda engine_id: str(
        host._engine_slot_model.get(engine_id, ""))
    return host, engine, ops_module


def test_switching_to_an_absent_checkpoint_refuses_before_loading(
        tmp_path, monkeypatch):
    host, engine, _ops = _gigaam_ops({"engine": "gigaam"},
                                     tmp_path / "models", monkeypatch)

    host._set_gigaam_model_worker("multilingual_v2_rnnt")

    assert engine.loaded == []                # reload was never reached
    assert host.cfg["gigaam_model"] == "v4_rnnt"
    assert host.live["model_manager"] == {
        "op": "switch", "name": "multilingual_v2_rnnt", "ok": False,
        "code": "absent_switch", "detail": ""}
    assert host.states == []                  # no load cycle was entered


def test_a_checkpoint_on_disk_still_loads(tmp_path, monkeypatch):
    root = tmp_path / "models"
    _gigaam_weights(root, "v4_ctc")
    host, engine, _ops = _gigaam_ops({"engine": "gigaam"}, root, monkeypatch)

    host._set_gigaam_model_worker("v4_ctc")

    assert engine.loaded == ["v4_ctc"]
    assert host.cfg["gigaam_model"] == "v4_ctc"
    assert "model_manager" not in host.live


# -- the tab on a live Tk root -----------------------------------------------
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


def _lazy():
    if sys.platform != "win32":
        pytest.skip("settings_window uses Windows APIs")
    pytest.importorskip("numpy")
    import i18n
    import settings_window
    return i18n, settings_window


class _Svc:
    """Stand-in service over the temp root: records calls, lands files."""

    def __init__(self, cfg, root, answer="downloaded"):
        self.cfg = cfg
        self.root = Path(root)
        self.answer = answer                  # downloaded | already | running
        self.live = {}
        self.state = "idle"
        self.download_calls = []
        self.delete_calls = []
        self.cancels = 0
        self.delete_result = {"ok": True, "code": "", "freed": 1048576}
        self.progress = None
        self.pending_model_update = {}
        self.model_update_state = "idle"

    def engine_choices(self):
        return [("whisper", "Whisper", True), ("gigaam", "GigaAM", True)]

    def input_device_names(self):
        return ["Built-in Mic"]

    def open_onboarding(self):
        pass

    def download_model(self, model_id, progress):
        self.download_calls.append((model_id, progress))
        self.progress = progress
        if self.answer == "running":
            return
        entry = model_catalog.by_id(model_id)
        if self.answer == "slot":
            occupant = "large-v3-turbo"
            progress.update(phase="error", name=model_id, code="slot_taken",
                            engine=entry.engine, reason="engine_has_model",
                            occupant=occupant,
                            advice=f"delete {occupant} first")
            self.live["model_manager"] = {
                "op": "download", "name": model_id, "ok": False,
                "code": "slot_taken", "detail": "slot_taken",
                "engine": entry.engine, "reason": "engine_has_model",
                "occupant": occupant, "advice": f"delete {occupant} first"}
            return
        code = "already" if self.answer == "already" else ""
        if self.answer == "downloaded":
            if entry.engine == "gigaam":
                _gigaam_weights(self.root, model_id)
            else:
                _whisper_folder(self.root, model_id)
            key = "gigaam_model" if entry.engine == "gigaam" else "model"
            self.cfg[key] = model_id
        progress.update(phase="done", name=model_id, detail=code or "ok")
        self.live["model_manager"] = {"op": "download", "name": model_id,
                                      "ok": True, "code": code,
                                      "detail": ""}

    def cancel_download(self):
        self.cancels += 1

    def apply_settings(self, values):
        self.cfg.update(values)

    def delete_model(self, model_id):
        self.delete_calls.append(model_id)
        if self.delete_result.get("ok"):
            entry = model_catalog.by_id(model_id)
            if entry is not None and entry.engine == "gigaam":
                for name in model_files.weight_files(entry.id):
                    path = self.root / "gigaam" / name
                    path.unlink(missing_ok=True)
                key = "gigaam_model"
            else:
                shutil.rmtree(self.root / model_id, ignore_errors=True)
                key = "model"
            if entry is not None and self.cfg.get(key) in (
                    entry.id, entry.source):
                self.cfg[key] = ""
        self.live["model_manager"] = {"op": "delete", "name": model_id,
                                      **self.delete_result}
        return dict(self.delete_result)


def _tab(tk_root, tmp_path, monkeypatch, over=None, prepare=None,
         answer="downloaded", delete_result=None):
    """One Model tab over an empty temp root; the caller closes it."""
    i18n, settings_window = _lazy()
    tk = pytest.importorskip("tkinter")
    root = tmp_path / "models"
    root.mkdir(parents=True, exist_ok=True)
    if prepare is not None:
        prepare(root, tmp_path)
    monkeypatch.setattr(settings_window, "MODELS_DIR", str(root))
    cfg = _cfg(**(over or {}))
    svc = _Svc(cfg, root, answer=answer)
    if delete_result is not None:
        svc.delete_result = delete_result

    class Host(settings_window.SettingsWindow):
        def __init__(self):
            self.win = tk_root
            self.cfg = cfg
            self.svc = svc
            self.tr = lambda key, **kw: i18n.t(cfg, key, **kw)
            self._px = lambda value: int(round(value))
            self.log = _Log()
            self.rows = {}
            self._search_index = []
            self._frame_key = {}
            frame = tk.Frame(tk_root)
            self._frame_key[frame] = "model"
            frame.pack()
            self._build_model_tab(frame)

    host = Host()
    return host, svc, root


def _close(tk_root):
    for child in tk_root.winfo_children():
        child.destroy()


def _menu_labels(menu):
    end = menu.index("end")
    if end is None:
        return []
    return [str(menu.entrycget(i, "label")) for i in range(end + 1)]


def _picker(host, engine):
    return host.language_pickers[engine]


def _marked(host, engine):
    return [label for label in _menu_labels(_picker(host, engine)["menu"])
            if label.startswith("\u2022")]


def _plain(label):
    return label.lstrip("\u2022 ")


def _pick(host, engine, model_id):
    menu = _picker(host, engine)["menu"]
    for index, label in enumerate(_menu_labels(menu)):
        if _plain(label).startswith(model_id + " "):
            menu.invoke(index)
            return
    raise AssertionError((model_id, _menu_labels(menu)))


def test_the_tab_offers_two_pickers_with_catalog_names_and_sizes(
        tk_root, tmp_path, monkeypatch):
    host, _svc, _root = _tab(tk_root, tmp_path, monkeypatch)
    try:
        for engine, ids in (("whisper", WHISPER_IDS),
                            ("gigaam", GIGAAM_IDS)):
            labels = [_plain(label) for label
                      in _menu_labels(_picker(host, engine)["menu"])]
            assert [label.split(" \u2014 ")[0] for label in labels] == ids
            for entry, label in zip(
                    model_catalog.for_engine(engine), labels, strict=True):
                assert label == (
                    f"{entry.id} \u2014 "
                    f"{host.tr('model.size_gb', gb=entry.gb)}")
        assert (_picker(host, "whisper")["button"].cget("text")
                == host.tr("model.choose_entry"))
        assert (_picker(host, "gigaam")["button"].cget("text")
                == host.tr("model.choose_entry"))
    finally:
        _close(tk_root)


def test_each_picker_marks_the_one_model_on_disk(tk_root, tmp_path,
                                                 monkeypatch):
    def prepare(root, _full):
        _whisper_folder(root, "large-v3-turbo")
        _gigaam_weights(root, "v4_rnnt")

    host, _svc, _root = _tab(tk_root, tmp_path, monkeypatch, prepare=prepare)
    try:
        marks = _marked(host, "whisper")
        assert len(marks) == 1
        assert "large-v3-turbo" in marks[0]
        marks = _marked(host, "gigaam")
        assert len(marks) == 1
        assert "v4_rnnt" in marks[0]
        assert (_picker(host, "whisper")["button"].cget("text")
                == _marked(host, "whisper")[0])
        assert (_picker(host, "gigaam")["button"].cget("text")
                == _marked(host, "gigaam")[0])
    finally:
        _close(tk_root)


def test_picking_an_absent_model_at_a_free_slot_downloads_once(
        tk_root, tmp_path, monkeypatch):
    def prepare(root, _full):
        _gigaam_weights(root, "v4_rnnt")

    host, svc, root = _tab(tk_root, tmp_path, monkeypatch, prepare=prepare)
    try:
        assert _marked(host, "whisper") == []
        _pick(host, "whisper", "small")
        assert [call[0] for call in svc.download_calls] == ["small"]
        assert (root / "small" / "model.bin").is_file()
        assert len(_marked(host, "whisper")) == 1
        assert "small" in _marked(host, "whisper")[0]
        assert (_picker(host, "whisper")["button"].cget("text")
                == _marked(host, "whisper")[0])
        assert (host.model_manager_status.cget("text")
                == host.tr("model.state_on_disk"))
        assert host.cfg["model"] == "small"
    finally:
        _close(tk_root)


def test_a_full_slot_refuses_by_name_and_the_mark_stays(tk_root, tmp_path,
                                                         monkeypatch):
    def prepare(root, _full):
        _whisper_folder(root, "large-v3-turbo")
        _gigaam_weights(root, "v4_rnnt")

    host, svc, _root = _tab(tk_root, tmp_path, monkeypatch, prepare=prepare,
                            answer="slot")
    try:
        before = _picker(host, "whisper")["button"].cget("text")
        _pick(host, "whisper", "small")
        assert [call[0] for call in svc.download_calls] == ["small"]
        assert host.model_manager_status.cget("text") == host.tr(
            "model.slot_taken_engine",
            engine=host.tr("engine.whisper"),
            occupant="large-v3-turbo")
        assert "large-v3-turbo" in host.model_manager_status.cget("text")
        assert _picker(host, "whisper")["button"].cget("text") == before
        assert len(_marked(host, "whisper")) == 1
        assert host.cfg["model"] == "large-v3-turbo"
    finally:
        _close(tk_root)


def test_the_other_engines_model_is_removable_and_clears_its_value(
        tk_root, tmp_path, monkeypatch):
    def prepare(root, _full):
        _whisper_folder(root, "large-v3-turbo")
        _gigaam_weights(root, "v4_rnnt")

    host, svc, _root = _tab(tk_root, tmp_path, monkeypatch, prepare=prepare)
    try:
        whisper_delete = _picker(host, "whisper")["delete"]
        gigaam_delete = _picker(host, "gigaam")["delete"]
        assert whisper_delete.cget("state") == "normal"
        assert "switch" in _picker(host, "whisper")["hint"].text.lower()
        assert gigaam_delete.cget("state") == "normal"
        gigaam_delete.invoke()
        assert svc.delete_calls == ["v4_rnnt"]
        assert host.cfg["gigaam_model"] == ""
        assert _marked(host, "gigaam") == []
        assert (_picker(host, "gigaam")["button"].cget("text")
                == host.tr("model.choose_entry"))
        assert host.gigaam_state.cget("text") == host.tr(
            "settings.gigaam_not_selected")
        assert len(_marked(host, "whisper")) == 1
        assert (host.model_manager_status.cget("text")
                == host.tr("model.delete_done",
                           name=host.tr("gigaam.model.v4_rnnt"), mb=1))
    finally:
        _close(tk_root)


def test_deleting_the_active_model_is_refused_with_its_reason(
        tk_root, tmp_path, monkeypatch):
    def prepare(root, _full):
        _whisper_folder(root, "large-v3-turbo")
        _gigaam_weights(root, "v4_rnnt")

    host, svc, root = _tab(
        tk_root, tmp_path, monkeypatch, prepare=prepare,
        delete_result={"ok": False, "code": "ModelInUse", "freed": 0})
    try:
        cells = _picker(host, "whisper")
        assert "switch" in cells["hint"].text.lower()
        cells["delete"].invoke()
        assert svc.delete_calls == ["large-v3-turbo"]
        assert (root / "large-v3-turbo").is_dir()
        assert host.model_manager_status.cget("text") == host.tr(
            "model.delete_active",
            name=host.tr("models.desc.large-v3-turbo"))
    finally:
        _close(tk_root)


def test_leftovers_stand_on_their_own_list_and_are_removed_by_hand(
        tk_root, tmp_path, monkeypatch):
    def prepare(root, _full):
        for name in ("large-v3", "large-v3-turbo", "medium", "small"):
            _whisper_folder(root, name)
        _gigaam_weights(root, "v4_rnnt")

    host, svc, root = _tab(tk_root, tmp_path, monkeypatch, prepare=prepare)
    try:
        assert set(host.other_model_rows) == {"large-v3", "medium", "small"}
        whisper_labels = [_plain(label) for label
                          in _menu_labels(_picker(host, "whisper")["menu"])]
        assert [label.split(" \u2014 ")[0] for label in whisper_labels] == [
            "large-v3-turbo"]
        for name in ("large-v3", "medium", "small"):
            assert (root / name).is_dir()     # nothing was deleted for us
        host.other_model_rows["medium"]["button"].invoke()
        assert svc.delete_calls == ["medium"]
        assert not (root / "medium").exists()
        assert set(host.other_model_rows) == {"large-v3", "small"}
    finally:
        _close(tk_root)


def test_a_running_download_offers_cancel_and_gates_the_rows(
        tk_root, tmp_path, monkeypatch):
    host, svc, _root = _tab(tk_root, tmp_path, monkeypatch, answer="running")
    try:
        _pick(host, "whisper", "medium")
        assert len(svc.download_calls) == 1
        assert host._model_download == "medium"
        assert _picker(host, "whisper")["button"].cget("state") == "disabled"
        assert _picker(host, "gigaam")["button"].cget("state") == "disabled"
        assert host.model_cancel_button.cget("state") == "normal"
        svc.progress.update(phase="download", done=1048576, total=3145728)
        host._poll_language_models(svc.progress)
        assert host.model_manager_status.cget("text") == host.tr(
            "model.progress", name="medium", done=1, total=3, percent=33)
        host.model_cancel_button.invoke()
        assert svc.cancels == 1
        svc.progress.update(phase="cancelled", name="medium")
        host._poll_language_models(svc.progress)
        assert host._model_download == ""
        assert _picker(host, "whisper")["button"].cget("state") == "normal"
        assert host.model_cancel_button.cget("state") == "disabled"
        assert (host.model_manager_status.cget("text")
                == host.tr("model.state_absent"))
    finally:
        _close(tk_root)


def test_gigaam_only_install_marks_no_whisper_model(tk_root, tmp_path,
                                                     monkeypatch):
    host, _svc, _root = _tab(tk_root, tmp_path, monkeypatch,
                             over={"engine": "gigaam", "model": ""})
    try:
        assert _marked(host, "whisper") == []
        assert _picker(host, "whisper")["button"].cget("text") == \
            host.tr("model.choose_entry")
        assert host.v_model.get() == ""
        assert (host.model_state.cget("text")
                == host.tr("settings.whisper_not_selected"))
    finally:
        _close(tk_root)


# -- the language menu follows the checkpoint --------------------------------
def test_multilingual_offers_exactly_its_twenty_one_languages(tk_root,
                                                              tmp_path,
                                                              monkeypatch):
    import config

    host, _svc, _root = _tab(tk_root, tmp_path, monkeypatch, over={
        "engine": "gigaam", "gigaam_model": "multilingual_v2_rnnt",
        "language": "ru"})
    try:
        items = _menu_items(host.lang_menu)
        assert len(items) == 21
        assert all(state == "normal" for _label, state in items)
        labels = [label for label, _state in items]
        assert any(label.endswith(config.LANG_NAMES["kk"])
                   for label in labels)
    finally:
        _close(tk_root)


def _menu_items(menu):
    end = menu.index("end")
    if end is None:
        return []
    return [(str(menu.entrycget(i, "label")), str(menu.entrycget(i, "state")))
            for i in range(end + 1)]


def test_kazakh_is_picked_for_multilingual_and_reaches_the_saved_language(
        tk_root, tmp_path, monkeypatch):
    import config

    host, _svc, _root = _tab(tk_root, tmp_path, monkeypatch, over={
        "engine": "gigaam", "gigaam_model": "multilingual_v2_rnnt",
        "language": "ru"})
    try:
        items = _menu_items(host.lang_menu)
        index = next(i for i, (label, _state) in enumerate(items)
                     if label.endswith(config.LANG_NAMES["kk"]))
        host.lang_menu.invoke(index)
        assert host.v_lang.get() == config.LANG_NAMES["kk"]
        # The exact mapping _save writes into cfg["language"] for the API:
        assert host._lang_by_name[host.v_lang.get()] == "kk"
    finally:
        _close(tk_root)


def test_v4_offers_ru_and_en_only_and_refuses_kazakh(tk_root, tmp_path,
                                                     monkeypatch):
    import config

    host, _svc, _root = _tab(tk_root, tmp_path, monkeypatch, over={
        "engine": "gigaam", "gigaam_model": "v4_rnnt", "language": "ru"})
    try:
        items = _menu_items(host.lang_menu)
        assert len(items) == 2
        assert all(state == "normal" for _label, state in items)
        before = host.v_lang.get()
        host._pick_language("kk")              # not in this checkpoint's set
        assert host.v_lang.get() == before
        assert not any(config.LANG_NAMES["kk"] in label
                       for label, _state in items)
    finally:
        _close(tk_root)


def test_a_pinned_language_outside_the_checkpoint_is_not_erased(tk_root,
                                                                tmp_path,
                                                                monkeypatch):
    import config

    host, _svc, _root = _tab(tk_root, tmp_path, monkeypatch, over={
        "engine": "gigaam", "gigaam_model": "v4_rnnt", "language": "kk"})
    try:
        items = _menu_items(host.lang_menu)
        # ru and en, plus the pinned kk shown disabled with its reason.
        assert len(items) == 3
        assert items[2][1] == "disabled"
        assert config.LANG_NAMES["kk"] in items[2][0]
        assert host.v_lang.get()               # the row keeps its value
    finally:
        _close(tk_root)


def test_a_checkpoint_switch_rebuilds_the_menu_without_an_engine_switch(
        tk_root, tmp_path, monkeypatch):
    host, _svc, _root = _tab(tk_root, tmp_path, monkeypatch, over={
        "engine": "gigaam", "gigaam_model": "v4_rnnt", "language": "ru"})
    try:
        assert len(_menu_items(host.lang_menu)) == 2
        host.cfg["gigaam_model"] = "multilingual_v2_rnnt"
        host._refresh_dictation_rows()
        assert len(_menu_items(host.lang_menu)) == 21
        assert host._gigaam_drawn == "multilingual_v2_rnnt"
        assert (host.lang_note.cget("text")
                == host.tr("settings.note_lang_gigaam"))
    finally:
        _close(tk_root)


# -- one store, no second loader; the keys ship ------------------------------
def test_the_window_never_loads_weights_by_itself():
    text = (ROOT / "app" / "settings_window.py").read_text(encoding="utf-8")
    assert "_resolve_model" not in text
    assert "snapshot_download" not in text


def test_the_manager_keys_ship_in_both_languages():
    for lang in ("en", "ru"):
        catalog = json.loads((LOCALES / f"{lang}.json").read_text(
            encoding="utf-8"))
        missing = [key for key in MANAGER_KEYS
                   if not str(catalog.get(key, "")).strip()]
        assert not missing, (lang, missing)


def test_the_manager_reuses_the_shipped_name_keys():
    en = json.loads((LOCALES / "en.json").read_text(encoding="utf-8"))
    for model_id in ("large-v3", "large-v3-turbo", "medium", "small"):
        assert en.get(f"models.desc.{model_id}"), model_id
    for checkpoint in ("v4_rnnt", "v4_ctc", "multilingual_v2_rnnt"):
        assert en.get(f"gigaam.model.{checkpoint}"), checkpoint
    # card-433: no per-model name keys were introduced.
    assert "model.large-v3" not in en
    assert "model.medium" not in en
    assert "model.small" not in en


def test_the_multilingual_checkpoint_has_its_own_header_name():
    _i18n, settings_window = _lazy()
    name = settings_window.header_model_name(
        {"engine": "gigaam", "gigaam_model": "multilingual_v2_rnnt"})
    assert name == "GigaAM Multilingual-v2 \u00b7 RNNT"
