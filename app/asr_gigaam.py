"""GigaAM v4 dictation engine (card-385): the optional second engine for ru/en.

Only dictation comes here: the file mode, the HTTP API, the history retry
and the model manager stay on Whisper. ``gigaam.model.transcribe`` accepts a
path only and one take of at most 30 s (the package's LONGFORM_THRESHOLD);
its longform path drags in its own VAD and gives no progress or cancel
between phrases, which is a separate card, not this one.

The package reads audio through ``gigaam.preprocess.load_audio``, which
shells out to ffmpeg - a binary this product does not ship. ``load()``
replaces ``gigaam.model.load_audio`` with our own stdlib WAV reader (one
swap per process): every take is written to a temporary 16-bit mono 16 kHz
WAV and read back by the package through that swap, so no ffmpeg is needed.

What the engine does not report: GigaAM carries no ``avg_logprob``,
``no_speech_prob`` or ``compression_ratio`` readings, so its segments never
flag ``needs_review`` and no word is marked doubtful - the take is trusted
as decoded, and the review stays the person's.
"""
from __future__ import annotations

import contextlib
import gc
import logging
import os
import shutil
import tempfile
import threading
import time
import wave
from typing import Any

import numpy as np
from config import MODELS_DIR
from engine_catalog import GIGAAM_LANGUAGES
from numpy.typing import NDArray
from transcript import Segment
from vibeforma import streams

SAMPLE_RATE = 16000
# The package refuses a take longer than this window; a longer one is cut
# into windows here and the texts are joined (the same bound as the
# package's LONGFORM_THRESHOLD).
MAX_WINDOW_SAMPLES = 30 * SAMPLE_RATE
# Torch's own default is half the logical CPUs (24 on a 32-core machine).
# That many threads thrashes on this model's short windows as soon as any
# other work shares the CPU: a 12.5 s take that decodes in 1.5 s idle took
# 11-17 s with eight cores busy and burned 61-98 CPU-seconds doing it. Four
# threads answer the same take in about 2 s under that load for 6 CPU-s,
# and cost only a tenth of a second on an idle machine.
CPU_THREADS = 4
MODELS = ("v4_rnnt", "v4_ctc")
DEFAULT_MODEL = "v4_rnnt"
# The package's short checkpoint names (its ``_download_model`` table); the
# checkpoint file is what tells a downloaded model from a partial one.
SHORT_NAMES = {"ctc": "v4_ctc", "rnnt": "v4_rnnt",
               "e2e_ctc": "v4_ctc", "e2e_rnnt": "v4_rnnt"}
# v4_rnnt answers with two heads: "e2e" carries punctuation, capitalization
# and digits, "raw" is unpunctuated with numbers spelled out. Dictation takes
# the e2e head.
HEAD = "e2e"


def checkpoint_path(root: str, model_id: str) -> str:
    """The checkpoint file the package caches for ``model_id`` under root."""
    return os.path.join(root, SHORT_NAMES.get(model_id, model_id) + ".ckpt")


def _weights_ready(root: str, model_id: str) -> bool:
    """Whether root already holds usable weights for this checkpoint."""
    try:
        return os.path.getsize(checkpoint_path(root, model_id)) > 0
    except OSError:
        return False


def root() -> str:
    """Where the GigaAM weights live, under the shared models folder."""
    return os.path.join(MODELS_DIR, "gigaam")


def weights_ready(model_id: str) -> bool:
    """Whether the shared folder already holds this checkpoint's weights.

    The settings window asks this for the state row: a checkpoint on disk is
    loaded, anything else is downloaded on the engine's first use (card-407).
    """
    return _weights_ready(root(), str(model_id))


def _keep_weights(staging: str, root: str, log: logging.Logger) -> None:
    """Move the downloaded checkpoint files from the staging folder home."""
    os.makedirs(root, exist_ok=True)
    moved = 0
    for name in os.listdir(staging):
        source = os.path.join(staging, name)
        if not os.path.isfile(source):
            continue
        target = os.path.join(root, name)
        with contextlib.suppress(OSError):
            os.remove(target)
        os.replace(source, target)
        moved += 1
    if not moved:
        log.warning("GigaAM wrote no weights into %s", staging)
    shutil.rmtree(staging, ignore_errors=True)


def _drop_partial(root: str, model_id: str, log: logging.Logger) -> None:
    """Remove a checkpoint a failed load left in the shared folder.

    Nothing else is deleted: a tokenizer without its checkpoint is harmless,
    and the checkpoint's presence is what the next start reads as a model.
    """
    path = checkpoint_path(root, model_id)
    if not os.path.isfile(path):
        return
    try:
        os.remove(path)
    except OSError as error:
        log.warning("Incomplete GigaAM checkpoint %s was not removed: %s",
                    path, error)


def read_wav_16k(path: str) -> Any:
    """A 16 kHz mono 16-bit WAV as a 1-D float32 torch tensor.

    The stand-in for ``gigaam.model.load_audio``: stdlib ``wave`` only, no
    ffmpeg. Anything else is refused by name, not downsampled by guess -
    the only files that reach here are the ones ``_write_wav`` just made.
    """
    import torch

    with wave.open(path, "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        if channels != 1 or width != 2 or rate != SAMPLE_RATE:
            raise ValueError(
                f"gigaam reader wants 16 kHz mono 16-bit WAV, got"
                f" rate={rate} channels={channels} width={width * 8}-bit")
        raw = handle.readframes(handle.getnframes())
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return torch.from_numpy(data)


class GigaAMEngine:
    """The dictation surface of ``asr.ASR`` on GigaAM v4 weights.

    Same entrances as the Whisper engine (``transcribe``,
    ``last_segments``, ``last_timings``, ``model_busy``, ``model_name``,
    ``reload_model``, ``cfg``), so the service reads one shape for both.
    """

    def __init__(self, cfg: dict[str, Any], log: logging.Logger) -> None:
        self.cfg = cfg
        self.log = log
        self.model: Any = None
        self._lock = threading.Lock()
        # The imported package module; the model swap reads load_model from
        # it, so a reload never re-imports.
        self._gigaam: Any = None
        # The last final dictation pass, kept on the same fields the service
        # reads off the Whisper engine. A live partial never touches them.
        self.last_segments: list[Segment] = []
        self.last_language_hint: dict[str, Any] | None = None
        self.last_timings: dict[str, float] = {}

    def _model_id(self) -> str:
        """The GigaAM checkpoint id this engine serves or would load."""
        return str(self.cfg.get("gigaam_model") or DEFAULT_MODEL)

    def _root(self) -> str:
        """Where the GigaAM weights live, under the shared models folder."""
        return root()

    def _device(self) -> str:
        """The torch device string: cuda only when the config wants it and
        the machine has it; anything else is cpu.

        ``torch`` is imported inside: the product venv may hold no torch at
        all, and asking this is never allowed to raise.
        """
        wanted = str(self.cfg.get("device") or "").strip().lower()
        if wanted == "cuda":
            try:
                import torch
                if bool(torch.cuda.is_available()):
                    return "cuda"
            except Exception as exc:  # noqa: BLE001 - an absent torch is cpu
                self.log.debug("GigaAM device probe: %s", exc)
        return "cpu"

    def _limit_torch_threads(self, device: str) -> None:
        """Keep torch from thrashing the CPU: four threads, one inter-op.

        On the CPU torch starts a pool half the logical core count wide, and
        a short take's windows leave those threads synchronizing more than
        computing. The cap is set before the model is built, so its first
        decode already runs small; a machine without torch (the config asks
        for another engine) is left alone, never raised out of a load.
        """
        if device != "cpu":
            return
        try:
            import torch
            torch.set_num_threads(CPU_THREADS)
            # The engine decodes one take at a time by its own lock, so the
            # inter-op pool has nothing to overlap; it can only add threads.
            with contextlib.suppress(RuntimeError):
                torch.set_num_interop_threads(1)
        except Exception as exc:  # noqa: BLE001 - a missing torch is not fatal
            self.log.debug("GigaAM torch thread cap: %s", exc)

    def load(self) -> None:
        """Load once; keep in memory for the whole service lifetime.

        The first call downloads the checkpoint (~464 MB) into
        ``MODELS_DIR/gigaam`` from the Sber CDN; the package reports no
        progress, so the load line in the log is what the person watches.

        A download goes into a staging folder inside ``MODELS_DIR`` and moves
        into ``gigaam`` only after ``load_model`` returned: an interrupted one
        never leaves a folder the next start would read as a model, and the
        package's own progress bar cannot write into the ``None`` streams a
        windowed interpreter has (card-408). ``fp16_encoder`` defaults to True
        in the package and is required False on CPU, so it follows the device
        decided here.
        """
        import gigaam
        import gigaam.model as gigaam_model
        gigaam_model.load_audio = read_wav_16k
        self._gigaam = gigaam
        root = self._root()
        os.makedirs(MODELS_DIR, exist_ok=True)
        model_id = self._model_id()
        with self._lock:
            t0 = time.time()
            device = self._device()
            self._limit_torch_threads(device)
            staging = ""
            if _weights_ready(root, model_id):
                download_root = root
            else:
                staging = tempfile.mkdtemp(prefix="gigaam-", dir=MODELS_DIR)
                download_root = staging
            try:
                with streams.devnull_streams():
                    self.model = gigaam.load_model(
                        model_id,
                        fp16_encoder=device == "cuda",
                        device=device,
                        download_root=download_root,
                    )
                if staging:
                    _keep_weights(staging, root, self.log)
            except Exception:
                if staging:
                    shutil.rmtree(staging, ignore_errors=True)
                    _drop_partial(root, model_id, self.log)
                raise
            self.log.info("GigaAM %s loaded in %.1f s (device=%s)",
                          model_id, time.time() - t0, device)

    def _write_wav(self, path: str, audio: NDArray[np.float32]) -> None:
        """One take as the 16 kHz mono 16-bit WAV the package's reader wants."""
        pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
               * 32767.0).astype(np.int16)
        with wave.open(path, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(SAMPLE_RATE)
            handle.writeframes(pcm.tobytes())

    def _result_text(self, result: Any) -> str:
        """One model answer as text: the e2e head, a bare result, a string."""
        if isinstance(result, dict):
            result = result.get(HEAD)
        if isinstance(result, str):
            return result
        return str(getattr(result, "text", "") or "")

    def _decode(self, audio: NDArray[np.float32]) -> str:
        """The take through the model, window by window, texts joined.

        Each window is a fresh temporary WAV (the package API takes a path
        only) and the file goes in ``finally`` - a take never outlives its
        decode. An empty array is empty text without touching the model.
        """
        if audio.shape[0] <= 0:
            return ""
        pieces: list[str] = []
        for start in range(0, int(audio.shape[0]), MAX_WINDOW_SAMPLES):
            window = audio[start:start + MAX_WINDOW_SAMPLES]
            fd, path = tempfile.mkstemp(prefix="gigaam_", suffix=".wav")
            os.close(fd)
            try:
                self._write_wav(path, window)
                text = self._result_text(self.model.transcribe(path))
            finally:
                with contextlib.suppress(OSError):
                    os.remove(path)
            if text:
                pieces.append(text)
        return " ".join(pieces).strip()

    def _language(self, language: str | None = None) -> str:
        """The pinned language: the job's, else the config's, else English.

        ``auto`` stays out of the contract; a legacy hand-edited value maps
        to English like the dictation path always did.
        """
        lang = str(language or self.cfg.get("language") or "").strip()
        if not lang or lang == "auto":
            return "en"
        return lang

    @property
    def model_name(self) -> str:
        """The model actually loaded; metadata reports this, not a request."""
        return f"gigaam/{self._model_id()}"

    def model_busy(self) -> bool:
        """Whether a recognition pass holds the model right now.

        Read by the stall snapshot; the same non-blocking probe as the
        Whisper engine. An engine without a model is never busy.
        """
        if self.model is None:
            return False
        acquired = self._lock.acquire(blocking=False)
        if acquired:
            self._lock.release()
        return not acquired

    def transcribe(self, audio: NDArray[np.float32], verbose: bool = True, *,
                   partial: bool = False) -> str:
        """Transcribe 16 kHz float32 mono audio; returns stripped text.

        One decode for a live partial and for the final pass alike: GigaAM
        exposes no beam or temperature the dictation presets could widen.
        The final pass records the take on ``last_segments`` (one segment
        over the whole take - the package answers streaming deltas without
        usable timestamps), clears ``last_language_hint`` (GigaAM has no
        language detection) and writes ``last_timings`` for the take
        timeline. A partial never touches them.

        A language outside ru/en is refused before the model is asked, so a
        pinned Ukrainian take says so instead of producing noise.
        """
        entered = time.monotonic()
        if partial and self._lock.locked():
            # A preview must never queue ahead of a final: when the model is
            # taken by a pass that matters, the stale preview is dropped and
            # the next tick tries again.
            return ""
        with self._lock:
            lock_wait = time.monotonic() - entered
            lang = self._language()
            if lang not in GIGAAM_LANGUAGES:
                raise ValueError(f"gigaam recognizes ru and en only: {lang}")
            if self.model is None:
                raise RuntimeError("GigaAM is not loaded")
            t0 = time.time()
            work = time.monotonic()
            text = self._decode(audio)
            decode_s = time.monotonic() - work
            if not partial:
                self.last_segments = ([
                    Segment(0.0, len(audio) / float(SAMPLE_RATE), text)]
                    if text else [])
                self.last_language_hint = None
                self.last_timings = {
                    "lock_wait_s": lock_wait,
                    "decode_s": decode_s,
                    "language_s": 0.0,
                    "first_segment_at": time.monotonic() if text else 0.0,
                    "segments": float(len(self.last_segments)),
                    "chars": float(len(text)),
                }
            if verbose:
                self.log.info(
                    "GigaAM transcription: audio %.1f s, recognition %.2f s",
                    audio.shape[0] / float(SAMPLE_RATE), time.time() - t0)
            return text.strip()

    def retranscribe(self, audio: NDArray[np.float32]) -> str:
        """Read one take again; for GigaAM this is the same single decode.

        The wider pass (beam 10) the Whisper draft retry runs has no GigaAM
        counterpart: the package exposes no beam search to widen, so the
        second reading equals the first. Kept on the surface because the
        service calls it through the same engine shape.
        """
        return self.transcribe(audio)

    def reload_model(self, name: str) -> bool:
        """Swap the GigaAM checkpoint in place; returns success.

        The new model is built first: a failed load keeps the previous one
        serving and leaves ``cfg["gigaam_model"]`` pointing at what is
        actually in memory, so a bad switch never kills dictation outright.
        """
        if name not in MODELS:
            self.log.warning("Unknown GigaAM model: %s", name)
            return False
        if self._gigaam is None:
            self.log.warning("GigaAM is not loaded; model switch refused")
            return False
        self.log.info("Switching GigaAM model to %s", name)
        t0 = time.time()
        try:
            device = self._device()
            loaded = self._gigaam.load_model(
                name,
                fp16_encoder=device == "cuda",
                device=device,
                download_root=self._root(),
            )
        except Exception as e:  # any failure keeps the old model serving
            self.log.exception("GigaAM model switch failed: %s", e)
            return False
        with self._lock:
            old = self.model
            self.model = loaded
            self.cfg["gigaam_model"] = name
        del old
        gc.collect()
        self.log.info("GigaAM model %s loaded in %.1f s", name, time.time() - t0)
        return True
