"""Global hotkey via pynput; the state machine lives in the service."""
import logging
import queue
import threading

from keymap import combo_to_pynput, combo_tokens, normalize_key
from onboarding import DEFAULT_HOTKEY, normalize_hotkey, validate_hotkey
from pynput import keyboard


def resolved_combo(combo: str, log: logging.Logger) -> str:
    """The configured combo when pynput can take it, else the default.

    A hand-edited config.json can carry an empty, doubled or foreign-letter
    combination. GlobalHotKeys raises on those from inside start(), which
    stops the app before the worker even runs (the settings path already
    wraps start() in a try, but the first start does not), and a hold
    tracker with an empty key set simply never fires. So the combination is
    checked with the same rule the settings window uses before anything is
    launched: an unusable one rolls back to the default with a log line
    instead of an exception. The rollback is normalized too, because the
    parser rejects a repeated key that validate would still accept.
    """
    ok, _code, _warn = validate_hotkey(combo)
    if ok:
        return normalize_hotkey(combo)
    log.warning("Hotkey %r is unusable: using %s instead",
                combo or "", DEFAULT_HOTKEY)
    return normalize_hotkey(DEFAULT_HOTKEY)


def key_token(key: object) -> str:
    """A combo token for a pynput key; a plain token passes through.

    pynput hands over a Key member for named keys and a KeyCode for typed
    characters; only the identity matters here, never the keyboard state.
    """
    if isinstance(key, str):
        return normalize_key(key)
    name = getattr(key, "name", None)
    if isinstance(name, str) and name:
        return normalize_key(name)
    char = getattr(key, "char", None)
    if char and not str(char).isspace():
        return str(char).lower()
    return ""


def parse_combo(combo: str) -> tuple[str, ...]:
    """'Ctrl+Alt+Space' -> ('ctrl', 'alt', 'space'); duplicates dropped."""
    keys: list[str] = []
    for token in combo_tokens(combo):
        if token not in keys:
            keys.append(token)
    return tuple(keys)


class ComboTracker:
    """Pure combo state: key presses in, combo down/up events out.

    No pynput here: the tracker works on tokens, so a test drives it with
    plain strings. Pressing the last missing key of the set opens the combo
    exactly once; auto-repeat sends the same token again and is ignored.
    Releasing any combo key closes it, and a foreign key never changes it.
    """

    def __init__(self, combo: str | list[str] | tuple[str, ...]):
        keys = parse_combo(combo) if isinstance(combo, str) else combo
        self._keys = frozenset(normalize_key(k) for k in keys)
        self._pressed: set[str] = set()
        self._down = False

    @property
    def down(self) -> bool:
        """True while the whole combo is held."""
        return self._down

    @property
    def keys(self) -> frozenset[str]:
        """The tokens the combo is made of."""
        return self._keys

    def press(self, key: object) -> bool:
        """True when this press completed the combo (combo down, once)."""
        token = key_token(key)
        if token not in self._keys or token in self._pressed:
            return False
        self._pressed.add(token)
        if self._down or len(self._pressed) != len(self._keys):
            return False
        self._down = True
        return True

    def release(self, key: object) -> bool:
        """True when releasing this key closed the combo (combo up)."""
        token = key_token(key)
        if token not in self._keys:
            return False
        self._pressed.discard(token)
        if not self._down:
            return False
        self._down = False
        return True

    def reset(self) -> None:
        """Forget held keys without emitting combo up (listener restart)."""
        self._pressed.clear()
        self._down = False


_STOP = object()  # sentinel: the worker drains the queue and exits


class _CallbackWorker:
    """Runs hotkey handlers on a worker thread, off the hook thread.

    Windows silently removes a low-level keyboard hook whose callback
    stays busy longer than LowLevelHooksTimeout (~300 ms), while handlers
    can take seconds (audio open with retries, clipboard reads, recording
    stop joins). Hook callbacks only post here and return at once; the
    worker runs one event at a time in posting order, so every event makes
    exactly one handler call and a slow handler never blocks the listener.
    """

    def __init__(self, name: str, log: logging.Logger):
        self._name = name
        self._log = log
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=self._name)
        self._thread.start()

    def post(self, callback) -> None:
        """Queue one handler call; returns without running it."""
        self._queue.put(callback)

    def dispatch(self, callback, hook_thread) -> None:
        """Post when called on the hook thread; run inline for other callers.

        pynput delivers hook callbacks on the listener thread itself, and
        that thread must never run the handler: a low-level hook whose
        callback stays busy longer than LowLevelHooksTimeout is silently
        removed by Windows. A direct call from any other thread (a test
        driving the callbacks, a manual trigger) keeps synchronous order.
        """
        if threading.current_thread() is hook_thread:
            self.post(callback)
        else:
            callback()

    def stop(self, timeout: float = 2.0) -> None:
        """Let the worker drain queued events, then join it with a timeout."""
        thread, self._thread = self._thread, None
        if thread is None:
            return
        self._queue.put(_STOP)
        thread.join(timeout)
        if thread.is_alive():
            self._log.debug("%s: still busy after stop", self._name)

    def _run(self) -> None:
        while True:
            callback = self._queue.get()
            if callback is _STOP:
                return
            try:
                callback()
            except Exception:  # noqa: BLE001 - a handler error is logged and must not kill the worker
                self._log.exception("%s handler error", self._name)


class Hotkey:
    def __init__(self, combo: str, callback, log: logging.Logger):
        self._raw = combo
        self._combo = combo_to_pynput(combo)
        self._callback = callback
        self._log = log
        self._listener = None
        self._worker = _CallbackWorker("hotkey-worker", log)

    def start(self):
        # Check the combination before the worker and the listener launch:
        # pynput raises on one it cannot parse, and a leaked worker with no
        # listener is worse than a logged rollback to the default.
        self._combo = combo_to_pynput(resolved_combo(self._raw, self._log))
        self._worker.start()
        self._listener = keyboard.GlobalHotKeys({self._combo: self._on})
        self._listener.daemon = True
        self._listener.start()
        self._log.info("Global hotkey: %s", self._combo)

    def stop(self):
        if self._listener:
            self._listener.stop()
        self._worker.stop()

    def _on(self):
        # Hook thread: only hand the event to the worker and return at once.
        self._worker.dispatch(self._call, self._listener)

    def _call(self):
        try:
            self._callback()
        except Exception:  # noqa: BLE001 - a handler error is logged and must not kill the listener
            self._log.exception("Hotkey handler error")


class HoldHotkey:
    """Hold-to-talk listener: combo down -> on_press, combo up -> on_release."""

    def __init__(self, combo: str, on_press, on_release, log: logging.Logger):
        self._raw = combo
        self._combo = combo
        self._tracker = ComboTracker(combo)
        self._on_press = on_press
        self._on_release = on_release
        self._log = log
        self._listener = None
        self._worker = _CallbackWorker("hold-hotkey-worker", log)

    def start(self):
        # An unusable combo would leave the tracker with no keys, so the hold
        # would never fire: the same check the toggle path runs, before the
        # worker starts. A fresh tracker from the safe combination also forgets
        # any key still held from a previous start, as reset() did.
        self._combo = resolved_combo(self._raw, self._log)
        self._tracker = ComboTracker(self._combo)
        self._worker.start()
        self._listener = keyboard.Listener(on_press=self._down,
                                           on_release=self._up)
        self._listener.daemon = True
        self._listener.start()
        self._log.info("Hold hotkey: %s", parse_combo(self._combo))

    def stop(self):
        listener, self._listener = self._listener, None
        if listener is not None:
            try:
                listener.stop()
            except Exception as e:  # noqa: BLE001 - teardown raises engine-specific errors
                self._log.debug("Hold hotkey stop: %s", e)
        self._worker.stop()
        self._tracker.reset()

    def _down(self, key: object, injected: bool = False) -> None:
        # Hook thread: only track the combo and post the event to the worker.
        # pynput reports injected events as well (the app's own Shift+Insert,
        # Ctrl+V, Ctrl+Insert, Ctrl+Z, and any external automation): like
        # GlobalHotKeys in the toggle path, injected presses never open a
        # recording, so an injected release also never closes one.
        if injected:
            return
        if self._tracker.press(key):
            self._worker.dispatch(lambda: self._fire(self._on_press),
                                  self._listener)

    def _up(self, key: object, injected: bool = False) -> None:
        if injected:
            return
        if self._tracker.release(key):
            self._worker.dispatch(lambda: self._fire(self._on_release),
                                  self._listener)

    def _fire(self, callback) -> None:
        # Runs on the worker thread: one call per event, in posting order.
        try:
            callback()
        except Exception:  # noqa: BLE001 - a handler error is logged and must not kill the listener
            self._log.exception("Hold hotkey handler error")


def make_hotkey(combo: str, hold: bool, on_toggle, on_press, on_release,
                log: logging.Logger):
    """The listener the config asks for: hold when true, toggle otherwise."""
    if hold:
        return HoldHotkey(combo, on_press, on_release, log)
    return Hotkey(combo, on_toggle, log)
