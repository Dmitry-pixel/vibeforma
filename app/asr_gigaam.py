"""GigaAM engine: the optional second engine for dictation.

Three checkpoints are offered: v4_rnnt and v4_ctc recognize Russian and
English, and multilingual_v2_rnnt recognizes twenty-one languages
(``engine_catalog`` owns the table). Dictation and the HTTP API's GigaAM
channel come here; the file mode, the history retry and the model manager
stay on Whisper.
``gigaam.model.transcribe`` accepts a path only and one take of at most
30 s (the package's LONGFORM_THRESHOLD); its longform path drags in its
own VAD and gives no progress or cancel between phrases, which is a
separate card, not this one.

The package reads audio through ``gigaam.preprocess.load_audio``, which
shells out to ffmpeg - a binary this product does not ship. ``load()``
replaces ``gigaam.model.load_audio`` with our own in-memory reader (one swap
per process): the take is put into a thread-local slot, read back by the
package through that swap, and the slot is cleared in ``finally`` - no
temporary WAV and no ffmpeg. A live preview rides the package's native
``GigaAMStreaming`` session; the file mode batches windows through one
``forward``/``_decode`` pass, with VAD cutting the silence and honoring
``clip_timestamps``.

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
from typing import Any

import engine_catalog
import model_files
import numpy as np
import transcript
from config import MODELS_DIR
from numpy.typing import NDArray
from transcript import Segment
from vibeforma import streams

SAMPLE_RATE = 16000
# The package reads a take through ``load_audio(path)``; the swap installed in
# ``load()`` ignores the path and answers from this thread's slot instead. Two
# engines in one process never share a slot: the slot is thread-local.
MEMORY_AUDIO_PATH = "<memory>"
# A live preview publishes only the tail of the accumulated text: roughly the
# last ten seconds of speech, never the whole take.
STREAM_TAIL_CHARS = 400
# One batched forward never carries more windows than this: the
# file adapter builds batches of the same size and the engine re-checks it.
MAX_BATCH = 8
# The VAD checkpoint the package caches beside the ASR checkpoints.
VAD_CKPT = "vad.ckpt"


class _AudioSlot(threading.local):
    """The take a swapped GigaAM reader may pick up on this thread."""

    audio: Any = None


_AUDIO = _AudioSlot()
# The package refuses a take longer than this window; a longer one is cut
# into windows here and the texts are joined (the same bound as the
# package's LONGFORM_THRESHOLD).
MAX_WINDOW_SAMPLES = 30 * SAMPLE_RATE
# A window must be longer than the feature extractor's n_fft or torch.stft
# refuses it; the shipped checkpoints carry n_fft=320 (20 ms at 16 kHz). A
# 30 s split can leave a remainder below that floor (a 30.016 s take leaves
# 256 samples), and letting the model raise on it aborted every window before
# it and lost the chunk. The remainder cannot hold a word, so only it is
# dropped.
MIN_WINDOW_SAMPLES = 320
# Torch's own default is half the logical CPUs (24 on a 32-core machine).
# That many threads thrashes on this model's short windows as soon as any
# other work shares the CPU: a 12.5 s take that decodes in 1.5 s idle took
# 11-17 s with eight cores busy and burned 61-98 CPU-seconds doing it. Four
# threads answer the same take in about 2 s under that load for 6 CPU-s,
# and cost only a tenth of a second on an idle machine.
CPU_THREADS = 4
MODELS = engine_catalog.GIGAAM_MODELS
DEFAULT_MODEL = engine_catalog.DEFAULT_GIGAAM_MODEL
# v4_rnnt answers with two heads: "e2e" carries punctuation, capitalization
# and digits, "raw" is unpunctuated with numbers spelled out. Dictation takes
# the e2e head.
HEAD = "e2e"
# The file rules (names, dual-head tokenizers, readiness) live in
# ``model_files``, so the installer reads them without
# importing this module (numpy lives here); these wrappers keep the
# engine's surface.


def checkpoint_path(root: str, model_id: str) -> str:
    """The checkpoint file the package caches for ``model_id`` under root.

    ``root`` here is the GigaAM folder itself (``root()`` of this module),
    the layout the engine has always read; ``model_files`` speaks of the
    models root above it.
    """
    return os.path.join(str(root), model_files.canonical(model_id) + ".ckpt")


def weight_files(model_id: str) -> tuple[str, ...]:
    """The files that make one checkpoint ready, by its own head layout.

    A dual-head checkpoint is not ready without both of its tokenizers: the
    package downloads them beside the weights, so counting the .ckpt alone
    would read a half-downloaded folder as a model.
    """
    return tuple(model_files.weight_files(model_id))


def _weights_ready(root: str, model_id: str) -> bool:
    """Whether the GigaAM folder already holds usable weights."""
    try:
        return all(os.path.getsize(os.path.join(str(root), name)) > 0
                   for name in weight_files(model_id))
    except OSError:
        return False


def languages_for(model_id: str | None = None) -> tuple[str, ...]:
    """The languages one checkpoint takes; ``None`` means the default one."""
    return engine_catalog.gigaam_languages(model_id)


def root() -> str:
    """Where the GigaAM weights live, under the shared models folder."""
    return str(model_files.gigaam_root(MODELS_DIR))


def weights_ready(model_id: str) -> bool:
    """Whether the shared folder already holds this checkpoint's weights.

    The settings window asks this for the state row: a checkpoint on disk is
    loaded, anything else is downloaded on the engine's first use.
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
    """Remove the files a failed load left in the shared folder.

    Every file of the checkpoint goes, not only the .ckpt: a dual-head
    checkpoint without its tokenizers is as partial as one without weights,
    and either half would make the next start read a broken model. Files of
    another checkpoint in the same folder are never touched.
    """
    for name in weight_files(model_id):
        path = os.path.join(root, name)
        if not os.path.isfile(path):
            continue
        try:
            os.remove(path)
        except OSError as error:
            log.warning("Incomplete GigaAM file %s was not removed: %s",
                        path, error)


def read_memory_audio(path: str) -> Any:
    """The take already in memory as a 1-D float32 torch tensor.

    The stand-in for ``gigaam.model.load_audio``: the engine fills the
    thread-local slot before ``model.transcribe`` and clears it in
    ``finally``, so no temporary WAV ever reaches the disk and no ffmpeg is
    needed. The path is required by the package's signature and ignored.
    """
    import torch

    data = _AUDIO.audio
    if data is None:
        raise RuntimeError("gigaam reader has no take in memory")
    return torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))


class GigaAMEngine:
    """The dictation surface of ``asr.ASR`` on GigaAM weights.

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
        # The native streaming session of the current live take.
        # It is rebuilt on a language or model change and dropped by the
        # final pass and by unload; a failed build falls back to the
        # windowed in-memory decode for the rest of this engine's life.
        self._stream: Any = None
        self._stream_lang = ""
        self._stream_model = ""
        self._stream_prev: NDArray[np.float32] | None = None
        self._stream_text = ""
        self._stream_broken = False
        # The VAD model loaded beside the ASR checkpoint, when it is on disk.
        self._vad_model: Any = None
        self._vad_lock = threading.Lock()
        self._vad_warned = False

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

        The first call downloads the checkpoint into ``MODELS_DIR/gigaam``
        from the Sber CDN (about 464 MB for v4_rnnt, about 1.57 GB for
        multilingual_v2_rnnt); the package reports no progress, so the load
        line in the log is what the person watches.

        A download goes into a staging folder inside ``MODELS_DIR`` and moves
        into ``gigaam`` only after ``load_model`` returned: an interrupted one
        never leaves a folder the next start would read as a model, and the
        package's own progress bar cannot write into the ``None`` streams a
        windowed interpreter has. ``fp16_encoder`` defaults to True
        in the package and is required False on CPU, so it follows the device
        decided here.
        """
        import gigaam
        import gigaam.model as gigaam_model
        gigaam_model.load_audio = read_memory_audio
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

    def _words_of(self, words: Any, offset_s: float) -> list[transcript.Word]:
        """The package's words on the product's absolute timeline.

        ``gigaam.types.Word`` carries text, start and end only; the product's
        ``transcript.Word`` also keeps a probability, which GigaAM does not
        report, so it stays None.
        """
        out: list[transcript.Word] = []
        for word in words or ():
            out.append(transcript.Word(
                start=float(getattr(word, "start", 0.0)) + offset_s,
                end=float(getattr(word, "end", 0.0)) + offset_s,
                text=str(getattr(word, "text", "") or ""),
                probability=None,
            ))
        return out

    def _parse_result(self, result: Any, *, offset_s: float = 0.0,
                      word_timestamps: bool = True,
                      ) -> tuple[str, list[transcript.Word]]:
        """One model answer as text and words: e2e head, bare result, string."""
        if isinstance(result, dict):
            result = result.get(HEAD)
        if isinstance(result, str):
            return result, []
        text = str(getattr(result, "text", "") or "")
        words = getattr(result, "words", None) if word_timestamps else None
        return text, self._words_of(words, offset_s)

    def _collapse_loops(self, text: str) -> str:
        """One n-gram repeated at least three times collapses to one copy.

        Only a whole text made of one repeated 1-8 word n-gram is folded: a
        normal phrase with a repeated word inside keeps its words. The
        filter guards dictation against GigaAM's repetition loops;
        any other repetition is the speech and is left as decoded.
        """
        tokens = str(text or "").split()
        if len(tokens) < 3:
            return text
        for size in range(1, min(8, len(tokens) // 3) + 1):
            if len(tokens) % size:
                continue
            unit = tokens[:size]
            if all(tokens[index:index + size] == unit
                   for index in range(size, len(tokens), size)):
                self.log.debug("GigaAM loop collapsed: %s x%d",
                               " ".join(unit), len(tokens) // size)
                return " ".join(unit)
        return text

    def _decode(self, audio: NDArray[np.float32], language: str, *,
                word_timestamps: bool = True,
                ) -> tuple[str, list[transcript.Word]]:
        """The take through the model, window by window, texts joined.

        The take is already in memory: the thread-local slot is filled
        before ``model.transcribe`` and cleared in ``finally``, so the
        package's swapped reader never touches a temporary WAV.
        An empty array is empty text without touching the model.

        Words are shifted by the window's absolute start; a window whose
        text exactly repeats the previous non-empty window's text is the
        package's own loop and is dropped. The language tag reaches the
        model only where the checkpoint carries language conditioning
        (``language_embedding`` is not None); a plain checkpoint such as
        v4_ctc has no such parameter and is called without the keyword.
        """
        if audio.shape[0] <= 0:
            return "", []
        takes_language = getattr(self.model, "language_embedding", None) is not None
        # The real checkpoint's own feature floor; a stand-in model without
        # a preprocessor keeps the shipped value.
        floor = MIN_WINDOW_SAMPLES
        try:
            configured = int(getattr(
                getattr(self.model, "preprocessor", None), "n_fft", 0) or 0)
        except (TypeError, ValueError):
            configured = 0
        if configured > 0:
            floor = configured
        pieces: list[str] = []
        words: list[transcript.Word] = []
        previous = ""
        for start in range(0, int(audio.shape[0]), MAX_WINDOW_SAMPLES):
            window = np.ascontiguousarray(
                audio[start:start + MAX_WINDOW_SAMPLES], dtype=np.float32)
            if window.shape[0] <= floor:
                # The tail of the split is shorter than the feature window:
                # there is nothing to read there and no reason to fail the
                # windows that already answered.
                self.log.debug(
                    "GigaAM window is shorter than the feature window; "
                    "dropped (%d samples)", window.shape[0])
                continue
            offset = start / float(SAMPLE_RATE)
            _AUDIO.audio = window
            try:
                kwargs: dict[str, Any] = {
                    "word_timestamps": word_timestamps}
                if takes_language:
                    kwargs["language"] = language
                result = self.model.transcribe(MEMORY_AUDIO_PATH, **kwargs)
            finally:
                _AUDIO.audio = None
            text, window_words = self._parse_result(
                result, offset_s=offset, word_timestamps=word_timestamps)
            text = self._collapse_loops(text)
            if text and text == previous:
                self.log.debug(
                    "GigaAM window repeats the previous one; dropped")
                continue
            if text:
                pieces.append(text)
                words.extend(window_words)
                previous = text
        return " ".join(pieces).strip(), words

    # -- native streaming of a live preview ---------------------------------
    def _forget_stream(self) -> None:
        """Drop the live streaming session and everything it published."""
        self._stream = None
        self._stream_lang = ""
        self._stream_model = ""
        self._stream_prev = None
        self._stream_text = ""

    def _stream_session(self, lang: str, model_id: str) -> Any:
        """The one streaming session of this take, built on first use."""
        if (self._stream is not None
                and self._stream_lang == lang
                and self._stream_model == model_id):
            return self._stream
        self._forget_stream()
        if self._gigaam is None:
            raise RuntimeError("GigaAMStreaming is unavailable")
        self._stream = self._gigaam.GigaAMStreaming(
            self.model, future_context_ms=None, language=lang,
            word_timestamps=True)
        self._stream_lang = lang
        self._stream_model = model_id
        return self._stream

    def _stream_overlap(self, previous: NDArray[np.float32],
                        snapshot: NDArray[np.float32]) -> int:
        """The longest suffix of ``previous`` that opens ``snapshot``."""
        limit = min(int(previous.shape[0]), int(snapshot.shape[0]))
        if limit <= 0:
            return 0
        candidates = np.flatnonzero(previous[-limit:] == snapshot[0])
        if candidates.size > 4096:
            candidates = candidates[-4096:]
        for index in candidates[::-1]:
            length = limit - int(index)
            if length <= 0:
                continue
            if np.array_equal(previous[-length:], snapshot[:length]):
                return length
        return 0

    def _stream_delta(self, snapshot: NDArray[np.float32],
                      ) -> tuple[NDArray[np.float32], bool]:
        """New samples since the previous snapshot; reset when they broke.

        A growing snapshot makes the previous one its prefix, a sliding one
        keeps its tail at the head of the new; anything without an overlap
        is a break and the caller resets the session and feeds it whole.
        """
        previous = self._stream_prev
        if previous is None or previous.shape[0] == 0:
            return snapshot, False
        if (previous.shape[0] <= snapshot.shape[0]
                and np.array_equal(snapshot[:previous.shape[0]], previous)):
            return snapshot[previous.shape[0]:], False
        if (previous.shape[0] >= snapshot.shape[0]
                and np.array_equal(
                    previous[previous.shape[0] - snapshot.shape[0]:],
                    snapshot)):
            return snapshot[:0], False
        overlap = self._stream_overlap(previous, snapshot)
        if overlap:
            return snapshot[overlap:], False
        return snapshot, True

    def _tail(self, text: str) -> str:
        """The last words a live preview may publish (about ten seconds)."""
        value = str(text or "").strip()
        if len(value) <= STREAM_TAIL_CHARS:
            return value
        cut = value[-STREAM_TAIL_CHARS:]
        space = cut.find(" ")
        return cut[space + 1:].strip() if space >= 0 else cut.strip()

    def _stream_feed(self, snapshot: NDArray[np.float32], lang: str,
                     model_id: str) -> str:
        """Feed one snapshot to the streaming session; its published tail."""
        stream = self._stream_session(lang, model_id)
        delta, reset = self._stream_delta(snapshot)
        if reset:
            stream.reset_state()
            self._stream_text = ""
        self._stream_prev = snapshot
        if delta.shape[0] <= 0:
            return self._tail(self._stream_text)
        import torch
        result = stream.transcribe_partial(
            torch.from_numpy(np.ascontiguousarray(delta, dtype=np.float32)))
        text, _words = self._parse_result(result, word_timestamps=False)
        text = str(text or "").strip()
        if text:
            self._stream_text = (f"{self._stream_text} {text}".strip()
                                 if self._stream_text else text)
        return self._tail(self._stream_text)

    def _partial_text(self, audio: NDArray[np.float32], lang: str,
                      model_id: str) -> str:
        """A live preview: native streaming, or the windowed fallback once."""
        if not self._stream_broken:
            try:
                return self._stream_feed(audio, lang, model_id)
            except Exception as exc:  # noqa: BLE001 - the preview never breaks a take
                self._stream_broken = True
                self._forget_stream()
                self.log.warning(
                    "GigaAM streaming is unavailable; windowed decode is "
                    "used: %s", exc)
        text, _words = self._decode(audio, lang, word_timestamps=False)
        return self._tail(text)

    # -- VAD and batched file inference -------------------------------------
    def _vad_warn(self, error: Any) -> None:
        """Name an absent VAD once; fixed windows are the fallback."""
        if self._vad_warned:
            return
        self._vad_warned = True
        self.log.warning(
            "GigaAM VAD is unavailable; fixed windows are used: %s", error)

    def _silero_intervals(self, audio: NDArray[np.float32],
                          pad_s: float) -> list[tuple[int, int]] | None:
        """Silero VAD speech sample ranges, or None when it cannot run."""
        try:
            import gigaam_files
            from faster_whisper.vad import get_speech_timestamps
            rows = get_speech_timestamps(
                np.ascontiguousarray(audio, dtype=np.float32),
                sampling_rate=SAMPLE_RATE,
                max_speech_duration_s=gigaam_files.GIGAAM_CUE_S,
                speech_pad_ms=int(round(max(0.0, float(pad_s)) * 1000)),
            )
        except Exception as exc:  # noqa: BLE001 - an absent VAD is not fatal
            self._vad_warn(exc)
            return None
        return [(int(row["start"]), int(row["end"])) for row in rows]

    def _vad_intervals(self, audio: NDArray[np.float32],
                       ) -> list[tuple[float, float]] | None:
        """The package VAD's speech ranges in seconds, or None on failure."""
        try:
            import torch
            package = self._gigaam
            if package is None:
                import gigaam
                package = gigaam
            with streams.devnull_streams(), self._vad_lock:
                if self._vad_model is None:
                    self._vad_model = package.load_model(
                        "vad", device=self._device(),
                        download_root=self._root())
            import gigaam.vad_utils as vad_utils
            waveform = torch.from_numpy(
                np.ascontiguousarray(audio, dtype=np.float32))
            probs = self._vad_model.speech_probs(waveform).numpy()
            duration = int(audio.shape[0]) / float(SAMPLE_RATE)
            rows: Any = vad_utils.speech_timestamps(
                probs, float(self._vad_model.step_sec), duration)
            return [(float(start), float(end)) for start, end in rows]
        except Exception as exc:  # noqa: BLE001 - fall back to Silero
            self.log.debug("GigaAM VAD unavailable: %s", exc)
            return None

    def speech_intervals(self, audio: NDArray[np.float32],
                         pad_s: float = 0.2) -> list[tuple[int, int]] | None:
        """Speech ranges as sample pairs, padded; None when VAD cannot run.

        The package VAD is used when ``vad.ckpt`` sits in the GigaAM folder;
        otherwise Silero through faster-whisper. Nothing is downloaded here:
        an absent VAD is named once in the log and the caller keeps fixed
        windows. An empty list means the take holds no speech.
        """
        count = int(audio.shape[0])
        if count <= 0:
            return []
        pad = max(0, int(round(max(0.0, float(pad_s)) * SAMPLE_RATE)))
        vad_path = os.path.join(self._root(), VAD_CKPT)
        if os.path.isfile(vad_path):
            vad_rows = self._vad_intervals(audio)
            if vad_rows is not None:
                return [(max(0, int(round(start * SAMPLE_RATE)) - pad),
                         min(count, int(round(end * SAMPLE_RATE)) + pad))
                        for start, end in vad_rows]
        silero_rows = self._silero_intervals(audio, pad_s)
        if silero_rows is None:
            return None
        return [(max(0, start), min(count, end))
                for start, end in silero_rows if end > start]

    def _trim_silence(self, audio: NDArray[np.float32]) -> NDArray[np.float32]:
        """The take from its first to its last speech, pauses kept inside.

        ``None`` from the VAD leaves the take untouched, an empty list is an
        empty take (the model is never asked), and speech ranges widen the
        cut at both ends by the padding ``speech_intervals`` already added.
        """
        if audio.shape[0] <= 0:
            return audio
        intervals = self.speech_intervals(audio)
        if intervals is None:
            return audio
        if not intervals:
            return np.asarray(audio[:0], dtype=np.float32)
        start = max(0, min(int(begin) for begin, _end in intervals))
        end = min(int(audio.shape[0]),
                  max(int(finish) for _begin, finish in intervals))
        if end <= start:
            return np.asarray(audio[:0], dtype=np.float32)
        return np.ascontiguousarray(audio[start:end], dtype=np.float32)

    def transcribe_batch(self, windows: list[NDArray[np.float32]], *,
                         language: str | None = None,
                         word_timestamps: bool = True,
                         ) -> list[tuple[str, list[transcript.Word]]]:
        """Read up to a batch of windows in one forward pass.

        The package pads the windows (``AudioDataset.collate``), runs one
        ``forward`` and one ``_decode``; words are relative to each window,
        so the caller adds the window's absolute start. A stand-in model
        without ``forward``/``_decode`` is read window by window through
        ``transcribe`` instead, which keeps the file mode working on it.
        """
        if not windows:
            return []
        lang = self._language(language)
        model_id = self._model_id()
        accepted = languages_for(model_id)
        if lang not in accepted:
            raise ValueError(
                f"gigaam {model_id} takes {', '.join(accepted)}: {lang}")
        with self._lock:
            if self.model is None:
                raise RuntimeError("GigaAM is not loaded")
            results: list[tuple[str, list[transcript.Word]]] = []
            for offset in range(0, len(windows), MAX_BATCH):
                chunk = [np.ascontiguousarray(window, dtype=np.float32)
                         for window in windows[offset:offset + MAX_BATCH]]
                results.extend(self._batch_once(chunk, lang,
                                                word_timestamps))
            return results

    def _batch_once(self, windows: list[NDArray[np.float32]], lang: str,
                    word_timestamps: bool,
                    ) -> list[tuple[str, list[transcript.Word]]]:
        """One padded forward pass over at most ``MAX_BATCH`` windows."""
        batchable = (callable(getattr(self.model, "forward", None))
                     and callable(getattr(self.model, "_decode", None)))
        if not batchable:
            return [self._decode(window, lang, word_timestamps=word_timestamps)
                    for window in windows]
        try:
            import torch
            from gigaam.utils import AudioDataset
        except Exception as exc:  # noqa: BLE001 - a missing torch is the fallback
            self.log.debug("GigaAM batch path unavailable: %s", exc)
            return [self._decode(window, lang, word_timestamps=word_timestamps)
                    for window in windows]
        tensors = [torch.from_numpy(window) for window in windows]
        batch, lengths = AudioDataset.collate(tensors)
        with contextlib.suppress(Exception):
            device = next(self.model.parameters()).device
            batch = batch.to(device)
            lengths = lengths.to(device)
        encoded, encoded_lengths = self.model.forward(batch, lengths, lang)
        decoded = self.model._decode(
            encoded, encoded_lengths, lengths, word_timestamps)
        items = (decoded.get(HEAD) or []
                 if isinstance(decoded, dict) else decoded)
        out: list[tuple[str, list[transcript.Word]]] = []
        previous = ""
        for text, words in items:
            text = self._collapse_loops(str(text or ""))
            if text and text == previous:
                self.log.debug(
                    "GigaAM window repeats the previous one; dropped")
                text = ""
                words = None
            elif text:
                previous = text
            out.append((text,
                        self._words_of(words, 0.0) if word_timestamps else []))
        return out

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

    def unload(self) -> None:
        """Release the checkpoint's weights; ``load`` can bring them back.

        The engine slots keep one model per engine in memory:
        when a request or a settings switch moves the slot, the replaced
        checkpoint is unloaded here instead of lingering until the process
        ends. The engine object stays usable for a later ``load``.
        """
        with self._lock:
            old = self.model
            self.model = None
            self._forget_stream()
        del old
        gc.collect()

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
                   partial: bool = False,
                   language: str | None = None) -> str:
        """Transcribe 16 kHz float32 mono audio; returns stripped text.

        The take is cut to its first and last speech before anything else:
        an absent VAD leaves it untouched, a silent take answers
        empty without asking the model, and a live partial never touches the
        readings of the last final. A partial rides the native streaming
        session over the new samples of the sliding snapshot; the final pass
        is authoritative - a full in-memory decode by windows, then the
        streaming session is dropped.

        The final pass records the take on ``last_segments`` (one segment
        over the trimmed take with the package's own words when they came),
        clears ``last_language_hint`` (GigaAM has no language detection) and
        writes ``last_timings`` for the take timeline.

        ``language`` is the request's own language when it names one; it
        wins over the config for the HTTP API, while dictation keeps passing
        none. A language outside the loaded checkpoint's set is refused
        before the model is asked, and the refusal names the checkpoint and
        its set, so a pinned Ukrainian take says so instead of producing
        noise.
        """
        entered = time.monotonic()
        if partial and self._lock.locked():
            # A preview must never queue ahead of a final: when the model is
            # taken by a pass that matters, the stale preview is dropped and
            # the next tick tries again.
            return ""
        with self._lock:
            lock_wait = time.monotonic() - entered
            lang = self._language(language)
            model_id = self._model_id()
            accepted = languages_for(model_id)
            if lang not in accepted:
                raise ValueError(
                    f"gigaam {model_id} takes {', '.join(accepted)}: {lang}")
            if self.model is None:
                raise RuntimeError("GigaAM is not loaded")
            t0 = time.time()
            work = time.monotonic()
            trimmed = self._trim_silence(audio)
            if trimmed.shape[0] <= 0:
                decode_s = time.monotonic() - work
                if not partial:
                    self.last_segments = []
                    self.last_language_hint = None
                    self.last_timings = {
                        "lock_wait_s": lock_wait,
                        "decode_s": decode_s,
                        "language_s": 0.0,
                        "first_segment_at": 0.0,
                        "segments": 0.0,
                        "chars": 0.0,
                    }
                if verbose:
                    self.log.info(
                        "GigaAM transcription: audio %.1f s, no speech",
                        audio.shape[0] / float(SAMPLE_RATE))
                return ""
            if partial:
                text = self._partial_text(trimmed, lang, model_id)
                decode_s = time.monotonic() - work
            else:
                try:
                    text, words = self._decode(trimmed, lang)
                finally:
                    # The final pass is authoritative: the streaming
                    # session of the live take never outlives it.
                    self._forget_stream()
                decode_s = time.monotonic() - work
                self.last_segments = ([
                    Segment(0.0, len(trimmed) / float(SAMPLE_RATE), text,
                            words=words or None)]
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
            # The streaming session holds the old checkpoint: a new model is
            # a new session, never a stale one.
            self._forget_stream()
        del old
        gc.collect()
        self.log.info("GigaAM model %s loaded in %.1f s", name, time.time() - t0)
        return True
