"""First-time model download without a console (card-408).

The service runs under ``pythonw``: ``sys.stdout`` and ``sys.stderr`` are
``None`` there, and a library progress bar (tqdm under huggingface_hub, the
GigaAM package's own bar) raised ``'NoneType' object has no attribute
'write'`` on the first tick, so the model never arrived and an interrupted
download left a folder the next start read as a model.

Here the hub call is a stub that writes a valid CTranslate2 set: the download
lands in a temporary folder inside ``MODELS_DIR``, moves into ``models/<name>``
only after it validates, and a failure is a ``ModelDownloadError`` naming the
model. The settings switch names a download failure apart from a load failure
(``notify.model_download_failed``). No network, no Tk.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

import asr  # noqa: E402 - asr imports numpy; skip the module first

from vibeforma import settings_ops  # noqa: E402 - the settings seam

# A minimal CTranslate2 header: binary version 6, the model name (length
# includes the trailing null), then the model-spec revision.
CT2_NAME = b"WhisperSpec"
CT2_HEADER = (struct.pack("<I", 6)
              + struct.pack("<H", len(CT2_NAME) + 1)
              + CT2_NAME + b"\x00")
LOCALES = Path(__file__).resolve().parents[1] / "app" / "locales"


class _Log:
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


def _write_model(folder: str | Path) -> Path:
    """A model folder with the files a local CT2 Whisper load needs."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.bin").write_bytes(
        CT2_HEADER + struct.pack("<I", 3) + struct.pack("<I", 0))
    (folder / "config.json").write_text(
        '{"alignment_heads": [[0, 0]]}', encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    (folder / "vocabulary.json").write_text("[]", encoding="utf-8")
    return folder


def _models_dir(tmp_path, monkeypatch) -> Path:
    models = tmp_path / "models"
    monkeypatch.setattr(asr, "MODELS_DIR", str(models))
    monkeypatch.setattr(asr, "_repo_id",
                        lambda name: "Systran/faster-whisper-large-v3")
    return models


def _hub(monkeypatch, *, fail: bool = False):
    """The hub stand-in: a cache miss, then a folder written in one go."""
    def snapshot_download(repo_id, **kwargs):
        if kwargs.get("local_files_only"):
            raise OSError("not in the shared cache")
        target = kwargs.get("local_dir")
        assert target, "a fresh download must name a local_dir"
        if fail:
            Path(target, "model.bin").write_bytes(b"half a download")
            raise OSError("connection reset by peer")
        _write_model(target)
        return target

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)


def _staging_dirs(models: Path) -> list[Path]:
    return [path for path in models.iterdir() if path.name.startswith(".download-")]


def test_a_first_download_lands_in_models_dir(tmp_path, monkeypatch):
    models = _models_dir(tmp_path, monkeypatch)
    _hub(monkeypatch)

    source, offline = asr._resolve_model("large-v3-turbo", _Log())

    assert source == str(models / "large-v3-turbo")
    assert offline is False
    assert asr._model_folder_problem(source) is None
    assert _staging_dirs(models) == []


def test_an_interrupted_download_leaves_no_model(tmp_path, monkeypatch):
    models = _models_dir(tmp_path, monkeypatch)
    _hub(monkeypatch, fail=True)

    with pytest.raises(asr.ModelDownloadError) as caught:
        asr._resolve_model("large-v3-turbo", _Log())

    assert "large-v3-turbo" in str(caught.value)
    assert "connection reset by peer" in str(caught.value)
    assert not (models / "large-v3-turbo").exists()
    assert list(models.iterdir()) == []


def test_a_missing_stdout_does_not_break_the_download(tmp_path, monkeypatch):
    _models_dir(tmp_path, monkeypatch)
    seen = []

    def snapshot_download(repo_id, **kwargs):
        if kwargs.get("local_files_only"):
            raise OSError("not in the shared cache")
        target = kwargs["local_dir"]
        seen.append(sys.stdout)
        sys.stdout.write("  0%|          | 0/1 [00:00<?, ?iB/s]\n")
        sys.stdout.flush()
        _write_model(target)
        return target

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    source, offline = asr._resolve_model("large-v3-turbo", _Log())

    assert seen and seen[0] is not None   # the bar had somewhere to write
    assert sys.stdout is None             # the missing stream is restored
    assert sys.stderr is None
    assert offline is False
    assert asr._model_folder_problem(source) is None


def test_a_broken_local_folder_is_downloaded_again(tmp_path, monkeypatch):
    models = _models_dir(tmp_path, monkeypatch)
    local = _write_model(models / "large-v3-turbo")
    (local / "model.bin").write_bytes(b"")   # a folder left by an old crash
    log = _Log()
    _hub(monkeypatch)

    source, offline = asr._resolve_model("large-v3-turbo", log)

    assert source == str(models / "large-v3-turbo")
    assert offline is False
    assert asr._model_folder_problem(source) is None
    assert any("downloading again" in line for _level, line in log.lines)
    assert _staging_dirs(models) == []


def test_a_full_disk_refuses_the_first_download_before_a_byte(
        tmp_path, monkeypatch):
    models = _models_dir(tmp_path, monkeypatch)
    _write_model(models / "large-v3-turbo")
    calls = []

    def snapshot_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        raise OSError("not in the shared cache")

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)

    with pytest.raises(asr.ModelDownloadError) as caught:
        asr._resolve_model("medium", _Log())

    refused = caught.value
    assert isinstance(refused, asr.ModelSlotTaken)
    assert refused.code == "slot_taken"
    assert refused.reason == "engine_has_model"
    assert "large-v3-turbo" in str(refused)
    assert "delete large-v3-turbo" in str(refused)
    assert [kw.get("local_files_only") for _repo, kw in calls] == [True]
    assert not (models / "medium").exists()


def test_a_shared_model_still_loads_with_the_engine_slot_taken(
        tmp_path, monkeypatch):
    models = _models_dir(tmp_path, monkeypatch)
    _write_model(models / "large-v3-turbo")

    def snapshot_download(repo_id, **kwargs):
        assert kwargs.get("local_files_only")
        return "already in the shared cache"

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)

    source, offline = asr._resolve_model("medium", _Log())

    assert (source, offline) == ("medium", True)
    assert not (models / "medium").exists()


def test_the_download_failure_key_speaks_both_languages():
    texts = {lang: json.loads((LOCALES / f"{lang}.json").read_text(
        encoding="utf-8")) for lang in ("ru", "en")}

    key = "notify.model_download_failed"
    assert key in texts["ru"]
    assert key in texts["en"]
    assert "{name}" in texts["ru"][key]
    assert "{name}" in texts["en"][key]
    # A download failure is never worded as a load failure.
    assert texts["ru"][key] != texts["ru"]["notify.model_failed"]
    assert texts["en"][key] != texts["en"]["notify.model_failed"]


# -- the settings switch names the cause ------------------------------------

class _Tray:
    def __init__(self):
        self.text = []

    def notify(self, text):
        self.text.append(text)


class _InlineThread:
    """Replace ``threading.Thread`` so the worker runs inside the test."""

    def __init__(self, target=None, daemon=None, **_kwargs):
        self._target = target

    def start(self):
        self._target()


class _Asr:
    def __init__(self, error):
        self.error = error
        self.calls = []

    def switch_model(self, name):
        self.calls.append(name)
        raise self.error


def _host(asr_like, monkeypatch):
    monkeypatch.setattr(settings_ops.threading, "Thread", _InlineThread)
    monkeypatch.setattr(settings_ops, "save", lambda cfg: None)
    host = object.__new__(settings_ops.SettingsOps)
    host.cfg = {"locale": "en", "model": "large-v3"}
    host.log = _Log()
    host.state = settings_ops.STATE_IDLE
    host.tray = _Tray()
    host.asr = asr_like
    host.states = []
    host._set_state = host.states.append
    return host


def test_set_model_names_a_download_failure(monkeypatch):
    host = _host(_Asr(asr.ModelDownloadError("large-v3-turbo", "no route")),
                 monkeypatch)

    host.set_model("large-v3-turbo")

    (text,) = host.tray.text
    assert "did not download" in text
    assert "large-v3-turbo" in text
    assert host.cfg["model"] == "large-v3"      # the live model stays
    assert host.states == [settings_ops.STATE_LOADING, settings_ops.STATE_IDLE]


def test_set_model_keeps_the_old_wording_for_a_load_failure(monkeypatch):
    host = _host(_Asr(RuntimeError("weights are broken")), monkeypatch)

    host.set_model("large-v3-turbo")

    (text,) = host.tray.text
    assert "failed to load" in text
    assert host.cfg["model"] == "large-v3"
