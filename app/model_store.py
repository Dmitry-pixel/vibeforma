"""One model store for the installer and the settings (card-432, card-433).

``download`` fetches one catalog entry into an explicit models root with a
progress dict and a cancel event, never a second copy of what is already on
disk or in the shared Hugging Face cache. GigaAM checkpoints stream here
from the Sber CDN with stdlib urllib (the caller's root, the package never
imported); Whisper models come through a runner the caller supplies,
because fetching one needs the venv's huggingface_hub, not this process.

``progress`` is the plain dict the settings dialog already polls
(``settings_ops.switch_model``): ``phase``, ``name``, ``detail``, plus
``done``/``total`` bytes while a download runs. ``cancel`` is a per-download
``threading.Event`` — one object per download, so two models never share a
cancel and the caller can queue them.

The disk slots live here too (card-455): one catalog model per engine and at
most two on disk, read from the files alone (``models_on_disk``), refused by
name before a byte is fetched (``check_slot``).
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import threading
import urllib.request
from collections.abc import Callable
from typing import Any

import model_catalog
import model_files
import model_folders

CHUNK = 262144

# module attribute, not the urllib call site, so a test can substitute the
# stream without any network (the same shape urlopen returns: read/info)
urlopen = urllib.request.urlopen


class DownloadFailed(Exception):
    """The fetched files are not usable; the staging folder was removed."""

    code = "DownloadFailed"


class SlotTaken(DownloadFailed):
    """The disk slots are full: nothing is fetched, the refusal is named.

    ``code`` is the machine name both surfaces pass on (``slot_taken``);
    ``reason`` is the rule that fired (``engine_has_model`` when the entry's
    engine already has a model on disk, ``two_on_disk`` when the catalog
    already holds two), ``occupant`` names what lies there, and ``advice``
    says what to remove. Only a model whose files are on this disk takes a
    slot: one living in the shared Hugging Face cache does not.
    """

    code = "slot_taken"

    def __init__(self, engine: str, reason: str, occupant: str,
                 advice: str) -> None:
        self.engine = engine
        self.reason = reason
        self.occupant = occupant
        self.advice = advice
        if reason == "engine_has_model":
            message = (f"slot_taken: engine_has_model: the {engine} engine "
                       f"already has {occupant} on disk; {advice}")
        else:
            message = (f"slot_taken: two_on_disk: a {engine} model would be "
                       f"the third on disk; {occupant} already lie there; "
                       f"{advice}")
        super().__init__(message)


class DownloadCancelled(Exception):
    """The person cancelled this download; nothing of it was kept."""


def state(entry: model_catalog.LanguageModel, root: str) -> str:
    """on_disk | shared | absent — the store's reading of one entry."""
    return model_files.state(entry, root)


def models_on_disk(root: str) -> list[model_catalog.LanguageModel]:
    """The catalog entries whose files lie on this disk, in catalog order.

    Read from the files alone (``state == "on_disk"``): an entry living only
    in the shared Hugging Face cache takes no slot and is never counted.
    """
    return [entry for entry in model_catalog.LANGUAGE_MODELS
            if model_files.state(entry, root) == "on_disk"]


def check_slot(entry: model_catalog.LanguageModel, root: str) -> None:
    """Refuse a download that would overfill the slots; raises ``SlotTaken``.

    One catalog model per engine and at most two on disk. The entry being
    fetched never counts as its own occupant: replacing it (a broken folder
    downloaded again by the first loader) adds no second model.
    """
    on_disk = [other for other in models_on_disk(root)
               if other.id != entry.id]
    for other in on_disk:
        if other.engine == entry.engine:
            raise SlotTaken(
                entry.engine, "engine_has_model", other.id,
                f"delete {other.id} first")
    if len(on_disk) >= 2:
        holders = ", ".join(other.id for other in on_disk)
        raise SlotTaken(
            entry.engine, "two_on_disk", holders,
            "delete one of them first")


def download(
    entry: model_catalog.LanguageModel,
    root: str,
    progress: dict[str, Any] | None = None,
    cancel: threading.Event | None = None,
    runner: Callable[..., str] | None = None,
) -> str:
    """Fetch one model into the root; returns already | downloaded.

    An entry already on disk (or shared in the HF cache) never wakes the
    loader: a repeat call answers ``already`` without a second copy (the
    progress dict carries ``detail="shared"`` when that was the reason).
    The Whisper engine defers to ``runner(entry, root, progress, cancel)`` —
    the installer passes its venv child, the settings pass theirs; without
    a runner there is no way to fetch one here. GigaAM streams itself, per
    chunk against ``cancel``, and lands its files only after the checksum.
    """
    present = model_files.state(entry, root)
    if present == "on_disk":
        return "already"
    if present == "shared":
        # already usable where it is: no loader call, no second copy
        _tick(progress, phase="done", name=entry.id, detail="shared")
        return "already"
    check_slot(entry, root)
    if entry.engine == "whisper":
        if runner is None:
            raise DownloadFailed(
                f"no downloader was given for the Whisper model {entry.id}")
        return runner(entry, root, progress or {}, cancel)
    _download_gigaam(entry, root, progress, cancel)
    return "downloaded"


def delete(
    entry: model_catalog.LanguageModel,
    root: str,
    active: set[str] | None = None,
) -> bool:
    """Remove the downloaded copy of an entry; refuse while it is active.

    ``active`` is exactly the set of values the caller treats as active - the
    values the service may load next start, so their files stay. Which values
    those are is the caller's decision; the store never reads the config. A
    folder value belongs to the person, never to this store (card-266).
    Returns True when files were removed.
    """
    active = {str(value) for value in (active or ())}
    if entry.engine == "gigaam":
        if entry.id in active:
            return False
        folder = model_files.gigaam_root(root)
        removed = False
        for name in model_files.weight_files(entry.id):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                os.remove(path)
                removed = True
        return removed
    if entry.id in active or entry.source in active:
        return False
    folder = model_files.whisper_dir(root, entry.id)
    if not os.path.isdir(folder):
        return False
    shutil.rmtree(folder, ignore_errors=True)
    return not os.path.isdir(folder)


def _tick(progress: dict[str, Any] | None, **fields: Any) -> None:
    if progress is not None:
        progress.update(**fields)


def _check_cancel(entry_id: str, cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled(entry_id)


def _download_gigaam(
    entry: model_catalog.LanguageModel,
    root: str,
    progress: dict[str, Any] | None,
    cancel: threading.Event | None,
) -> None:
    """Stream one checkpoint (and its tokenizers) in, verify, then land it.

    The staging folder sits inside ``gigaam`` and is removed on any failure
    or cancellation, so a half-downloaded checkpoint never reads as a
    model; the landed files are checked by size and the .ckpt MD5.
    """
    folder = model_files.gigaam_root(root)
    staging = os.path.join(folder, ".staging-" + entry.id)
    shutil.rmtree(staging, ignore_errors=True)
    counter = {"done": 0, "total": 0}
    urls = [model_files.checkpoint_url(entry.id),
            *model_files.tokenizer_urls(entry.id)]
    landed = False
    try:
        os.makedirs(staging, exist_ok=True)
        for url in urls:
            _check_cancel(entry.id, cancel)
            _stream(url, os.path.join(staging, os.path.basename(url)),
                    entry, progress, cancel, counter)
        expected = model_files.GIGAAM_MD5.get(entry.id, "")
        ckpt = os.path.join(staging, model_files.canonical(entry.id) + ".ckpt")
        if expected and _md5(ckpt) != expected:
            raise DownloadFailed(f"GigaAM {entry.id} failed its checksum")
        os.makedirs(folder, exist_ok=True)
        for name in model_files.weight_files(entry.id):
            os.replace(os.path.join(staging, name), os.path.join(folder, name))
        landed = True
        if not model_files.weights_ready(entry.id, root):
            raise DownloadFailed(f"GigaAM {entry.id} landed incomplete")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if landed:
            # moved home and still refused: the half-set goes too, the old
            # install keeps its files, and the next attempt starts clean
            for name in model_files.weight_files(entry.id):
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(folder, name))
        raise
    shutil.rmtree(staging, ignore_errors=True)
    _tick(progress, phase="done", name=entry.id,
          done=counter["done"], total=counter["done"])


def _stream(
    url: str,
    target: str,
    entry: model_catalog.LanguageModel,
    progress: dict[str, Any] | None,
    cancel: threading.Event | None,
    counter: dict[str, int],
) -> None:
    with urlopen(url) as source:
        with contextlib.suppress(TypeError, ValueError):
            counter["total"] += int(source.info().get("Content-Length") or 0)
        _tick(progress, phase="download", name=entry.id,
              done=counter["done"], total=max(counter["total"], 1))
        with open(target, "wb") as out:
            while True:
                _check_cancel(entry.id, cancel)
                chunk = source.read(CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                counter["done"] += len(chunk)
                _tick(progress, phase="download", name=entry.id,
                      done=counter["done"],
                      total=max(counter["total"], counter["done"]))


def _md5(path: str) -> str:
    digest = hashlib.md5()  # noqa: S324 - upstream's published checksum format
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def whisper_folder_ready(root: str, model_id: str) -> bool:
    """Whether the CT2 folder of a Whisper model stands complete in the root."""
    folder = model_files.whisper_dir(root, model_id)
    return os.path.isdir(folder) and model_folders.folder_problem(folder) is None
