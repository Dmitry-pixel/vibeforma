"""GigaAM file mode (card-437): long audio and video through the checkpoint.

The queue knows one file contract: ``transcribe_file(path, ...)`` yields
``Segment`` objects, reports duration and progress, and honors pause and
stop between pieces. Whisper implements it on the dictation engine; this
adapter is the same contract on a GigaAM checkpoint, so a file job never
knows whose engine runs it.

The decode is the product's own PyAV route: a video container hands over
its sound track only - the picture is not decoded, not described, not
read. The file is cut into ``GIGAAM_CUE_S`` blocks and each block is one
engine call: the package reports no timestamps inside a window, so one
window becomes one segment and the subtitle cues are the window bounds.
The whisper-only options (``word_timestamps``, ``initial_prompt``,
``clip_timestamps``) are accepted and never honored silently: the queue
turns them into the job's warnings.

Nothing downloads here. An absent checkpoint and a language outside the
checkpoint's set are named refusals raised before the file is decoded, so
the loader is never reached for a job.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from typing import Any

import engine_catalog
import model_files
import numpy as np
from config import MODELS_DIR
from numpy.typing import NDArray
from transcript import Segment

# The file-mode block of this engine. The package decodes one take of at
# most 30 s and answers one text without inner timestamps, so a block is a
# subtitle cue: Whisper's FILE_CHUNK_S of 600 s would write one cue per ten
# minutes of film. 30 s is this card's product constant, shared with the
# package's own window bound.
GIGAAM_CUE_S = 30.0


class LanguageUnsupported(ValueError):
    """The checkpoint does not recognize this language; it names both.

    The refusal happens before the decode: a Kazakh file on v4_rnnt is a
    wrong choice, not a transcription of noise (card-431's rule, kept for
    files by this card).
    """

    reason = "language_unsupported"

    def __init__(self, model: str, language: str,
                 accepted: tuple[str, ...]) -> None:
        self.model = str(model)
        self.language = str(language)
        self.accepted = tuple(accepted)
        names = ", ".join(self.accepted) or "no known languages"
        super().__init__(
            f"gigaam {self.model} takes {names}: {self.language}")


class ModelUnavailable(ValueError):
    """The checkpoint is not on disk; the file mode never downloads it."""

    reason = "weights_absent"

    def __init__(self, model: str) -> None:
        self.model = str(model)
        super().__init__(f"gigaam/{self.model} is not on disk: the file mode "
                         f"never downloads weights")


class GigaAMFiles:
    """The queue's file contract on a GigaAM checkpoint.

    Wraps the loaded ``asr_gigaam.GigaAMEngine``; the engine object belongs
    to the service's slot (card-435), so this adapter is never a second
    holder of the weights and never loads or unloads anything itself.
    """

    def __init__(self, engine: Any, cfg: dict[str, Any] | None = None,
                 log: logging.Logger | None = None, *,
                 models_dir: str | None = None) -> None:
        self.engine = engine
        self.cfg: dict[str, Any] = dict(cfg if cfg is not None
                                        else getattr(engine, "cfg", None)
                                        or {})
        self.log = log or getattr(engine, "log", None) or \
            logging.getLogger("gigaam_files")
        self.models_dir = str(models_dir if models_dir is not None
                              else MODELS_DIR)

    @property
    def model_id(self) -> str:
        """The checkpoint this adapter runs, in the package's own spelling."""
        return str(model_files.canonical(
            str(self.cfg.get("gigaam_model")
                or engine_catalog.DEFAULT_GIGAAM_MODEL)))

    @property
    def model_name(self) -> str:
        """The name the queue reports as metadata: the engine's own line."""
        return str(getattr(self.engine, "model_name", "")
                   or f"{engine_catalog.GIGAAM}/{self.model_id}")

    def _language(self, language: str | None) -> str:
        """The pinned language: the job's, else the config's, else English.

        The same resolution the dictation path applies; ``auto`` is not a
        GigaAM mode and reads as English here too.
        """
        lang = str(language or self.cfg.get("language") or "").strip()
        if not lang or lang == "auto":
            return "en"
        return lang

    def _refuse_unsupported(self, language: str) -> None:
        """Name the checkpoint and its set before any audio is touched."""
        accepted = engine_catalog.gigaam_languages(self.model_id)
        if language not in accepted:
            raise LanguageUnsupported(self.model_id, language, accepted)

    def _require_weights(self) -> None:
        """Refuse a checkpoint that is not on disk; no loader is called."""
        if not model_files.weights_ready(self.model_id, self.models_dir):
            raise ModelUnavailable(self.model_id)

    def transcribe_window(self, window: NDArray[np.float32],
                          language: str) -> str:
        """One product window through the engine; text only, no pretending.

        The engine's own ``transcribe`` takes the float32 array and owns the
        temporary WAV inside ``_decode``; a second temp-file path is not
        what this adapter is for.
        """
        text = self.engine.transcribe(window, verbose=False,
                                      language=language)
        return str(text or "").strip()

    def transcribe_file(self, path: str, *, language: str | None = None,
                        word_timestamps: bool = False,
                        initial_prompt: str | None = None,
                        clip_timestamps: str | list[float] | None = None,
                        max_s: float | None = None,
                        on_progress: Callable[[float], None] | None = None,
                        on_duration: Callable[[float], None] | None = None,
                        should_pause: Callable[[], bool] | None = None,
                        should_stop: Callable[[], bool] | None = None,
                        ) -> Iterator[Segment]:
        """Yield segments from a media file: one block, one segment.

        The same shape the queue hands to ``asr.ASR.transcribe_file``; the
        whisper-only options change nothing here (the queue records them as
        the job's warnings), and the checks run before any decode: a file
        refused for its language or its checkpoint costs no PyAV work.
        """
        import asr

        if should_stop is not None and should_stop():
            raise asr.AsrCancelled()
        lang = self._language(language)
        self._refuse_unsupported(lang)
        self._require_weights()
        if word_timestamps or initial_prompt or clip_timestamps:
            self.log.info(
                "GigaAM file mode: word timestamps, prompt and clip ranges "
                "belong to Whisper; this job runs the whole file without "
                "them")
        audio, duration = asr.decode_audio_file(path, self.log, max_s=max_s)
        if on_duration is not None:
            on_duration(duration)
        total = max(0.0, float(duration or 0.0))
        samples = int(audio.shape[0])
        if samples <= 0:
            self.log.info("GigaAM file transcription: empty audio")
            if on_progress is not None:
                on_progress(100.0)
            return
        rate = float(asr.TARGET_RATE)
        last_progress = 0.0

        def report(done_s: float) -> None:
            nonlocal last_progress
            if on_progress is None or total <= 0:
                return
            value = min(99.0, max(0.0, done_s / total * 100.0))
            if value <= last_progress:
                return
            last_progress = value
            on_progress(value)

        for start, end in asr.audio_windows(samples, GIGAAM_CUE_S):
            if should_stop is not None and should_stop():
                raise asr.AsrCancelled()
            while should_pause is not None and should_pause():
                # Mirrors the Whisper path: the block in flight finished,
                # the next one waits; a stop wins over the pause.
                time.sleep(0.1)
                if should_stop is not None and should_stop():
                    raise asr.AsrCancelled()
            text = self.transcribe_window(audio[start:end], lang)
            if text:
                # An empty window adds no segment but shifts nothing: the
                # offsets below stay absolute.
                yield Segment(start / rate, end / rate, text)
            report(end / rate)
        if on_progress is not None:
            on_progress(100.0)
