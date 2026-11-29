"""VibeForma service package.

The entry point stays ``app/main.py`` (the installer and the updater start
that file), while the code lives here: ``service`` (recording, recognition,
insertion), ``http_api``, ``updates``, ``selftest`` and ``app``.

Not fully local: besides the first model download, the default config
reaches the network for a release check on api.github.com (first pass 90 s
after start, then every 2 h while ``update_check`` is on) and a revision
check of installed models on Hugging Face (every 24 h while
``model_update_check`` is on).
"""

STATE_LOADING = "loading"
STATE_IDLE = "idle"
STATE_RECORDING = "recording"
STATE_PROCESSING = "processing"
STATE_PAUSED = "paused"
STATE_ERROR = "error"
STATE_UPDATING = "updating"

__all__ = [
    "STATE_ERROR",
    "STATE_IDLE",
    "STATE_LOADING",
    "STATE_PAUSED",
    "STATE_PROCESSING",
    "STATE_RECORDING",
    "STATE_UPDATING",
]
