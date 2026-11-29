"""A live preview never queues ahead of a final on either engine's lock.

The preview feeds the HUD while the person is still speaking; the final is
what they wait for after they stop. Both engines hold one model lock, so a
waiting preview used to turn a busy model into an extra queue slot before
the final (card-429). Now a preview yields instead of waiting.
"""
import threading

import pytest

np = pytest.importorskip("numpy")

import asr  # noqa: E402 - imports numpy; skip the module first
import asr_gigaam  # noqa: E402


def test_whisper_preview_yields_while_the_model_is_busy():
    engine = asr.ASR.__new__(asr.ASR)
    engine._lock = threading.Lock()
    engine._lock.acquire()
    try:
        assert engine.transcribe(np.zeros(1600, dtype=np.float32),
                                 partial=True) == ""
    finally:
        engine._lock.release()


def test_the_gigaam_preview_yields_too():
    engine = asr_gigaam.GigaAMEngine.__new__(asr_gigaam.GigaAMEngine)
    engine._lock = threading.Lock()
    engine._lock.acquire()
    try:
        assert engine.transcribe(np.zeros(1600, dtype=np.float32),
                                 partial=True) == ""
    finally:
        engine._lock.release()
