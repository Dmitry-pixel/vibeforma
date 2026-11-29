"""Console-less streams: a service started by ``pythonw`` has no stdout.

A windowed interpreter leaves ``sys.stdout`` and ``sys.stderr`` at ``None``,
and every library that draws a progress bar (tqdm under huggingface_hub, the
GigaAM package's own bar) raises
``AttributeError: 'NoneType' object has no attribute 'write'`` on the first
tick. Two shields live here: the hub's own switch (its environment variable,
set at import, plus ``disable_progress_bars()`` once the package is there),
and a null device swapped in for a stream that is ``None`` around any library
call that writes on its own, restored in ``finally``.
"""
from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Iterator

# The hub reads this once, when ``huggingface_hub.constants`` is imported, so
# the variable is set here, before any import that may pull the package in.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def quiet_hub_progress() -> None:
    """Turn the hub's progress bars off; an absent or old hub keeps its own.

    The environment variable covers a package imported after this module; a
    package already in ``sys.modules`` read it as unset, so the programmatic
    switch is asked for too.
    """
    try:
        from huggingface_hub.utils import disable_progress_bars
    except Exception:  # noqa: BLE001 - no hub, or one without the helper
        return
    with contextlib.suppress(Exception):
        disable_progress_bars()


@contextlib.contextmanager
def devnull_streams() -> Iterator[None]:
    """Give a missing ``sys.stdout``/``sys.stderr`` a null device for a while.

    Only a stream that is ``None`` is replaced: a console the caller has stays
    exactly as it was, so a run from a terminal keeps its progress. Both
    streams are restored in ``finally``, and the null devices opened here are
    closed after the restore.
    """
    saved = (sys.stdout, sys.stderr)
    opened = []
    if saved[0] is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - closed in finally
        opened.append(sys.stdout)
    if saved[1] is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - closed in finally
        opened.append(sys.stderr)
    try:
        yield
    finally:
        sys.stdout, sys.stderr = saved
        for stream in opened:
            with contextlib.suppress(OSError):
                stream.close()
