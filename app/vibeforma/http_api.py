"""Optional local HTTP API: loopback only, token, dictation and file mode.

The dictation endpoint keeps its old contract: audio/wav, 10 MB, one request
per second, idle only. The file mode adds the OpenAI-compatible
``/v1/audio/transcriptions`` for short files and the job API (``/jobs``) for
long ones, plus ``/capabilities`` for a harness that finds no location file.
"""
from __future__ import annotations

import contextlib
import errno
import hmac
import json
import os
import sys
import tempfile
import threading
import time
import urllib.parse
import wave
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import engine_catalog
from config import (
    CONFIG_PATH,
    DATA_DIR,
    ENTRY_PATH,
    INSTALL_DIR,
    LANGS,
    LAUNCHER_PATH,
    LOG_DIR,
    MODELS,
    PYTHON_PATH,
    VERSION,
)

from . import STATE_IDLE, STATE_PROCESSING, api_engines
from .pipe import pipe_name

HTTP_MAX_BODY = 10 * 1000 * 1000   # bytes accepted for one request
HTTP_MIN_INTERVAL_S = 1.0          # one request per second
HTTP_BODY_CHUNK = 64 * 1024        # bytes held per read of a streamed upload
HTTP_TOKEN_HEADER = "X-VibeForma-Token"  # noqa: S105 - a header name
LOCAL_HOSTS = ("127.0.0.1", "localhost")  # the only Host/Origin names served
FILE_FORMATS = ("txt", "json", "srt", "vtt")
BEARER_PREFIX = "Bearer "   # Authorization: Bearer <http_token>
PROMPT_MAX_CHARS = 1024     # OpenAI-compatible prompt cap for the file mode
FILE_CONTENT_TYPES = {
    "json": "application/json; charset=utf-8",
    "txt": "text/plain; charset=utf-8",
    "srt": "text/plain; charset=utf-8",
    "vtt": "text/vtt; charset=utf-8",
}


def _query_text(query: dict[str, list[str]], key: str,
                default: str = "") -> str:
    """One query value, stripped; the API does not repeat a key."""
    values = query.get(key) or []
    return str(values[0] if values else default).strip()


def _legacy_refusal(path: str, cfg: dict[str, Any],
                    ) -> api_engines.EngineRefusal | None:
    """The named refusal for an address the one API retired.

    ``/whisper/v1`` and ``/gigaam/v1`` (and their roots) are the old channels:
    ``api_retired`` names the one address ``/v1``. ``/whisper/<model>/v1`` and
    ``/gigaam/<model>/v1`` named a checkpoint per connection: the answer is
    ``model_not_selectable``. Anything else under those roots was never a
    route and stays today's 404.
    """
    parts = [p for p in str(path or "").split("/") if p]
    if not parts:
        return None
    engine = parts[0].strip().lower()
    if engine not in (api_engines.WHISPER, api_engines.GIGAAM):
        return None
    rest = parts[1:]
    if not rest:
        return None
    if rest[0].strip().lower() == "v1":
        return api_engines.api_retired(cfg)
    if len(rest) == 1 and rest[0].strip().lower() == "transcribe":
        return api_engines.api_retired(cfg)
    if len(rest) >= 2 and rest[1].strip().lower() == "v1":
        return api_engines.model_not_selectable(cfg)
    return None


def _gigaam_language(value: object) -> str:
    """The language GigaAM is asked for: auto and empty mean English."""
    lang = str(value or "").strip().lower()
    if not lang or lang == "auto":
        return "en"
    return lang


def _check_gigaam_language(language: str, cfg: dict[str, Any]) -> None:
    """Refuse a language the active checkpoint was not trained for.

    The checkpoint is the config's own: a request has no model to
    name, so the language gate always reads the active GigaAM model.
    """
    name = api_engines.gigaam_model(cfg)
    if name and engine_catalog.supports_language(api_engines.GIGAAM,
                                                 language, name):
        return
    accepted = engine_catalog.gigaam_languages(name)
    raise api_engines.EngineRefusal(
        400, "engine_language_unsupported", api_engines.GIGAAM,
        "language",
        f"GigaAM {name} takes {', '.join(accepted)}: {language}")


class _LoopbackServer(ThreadingHTTPServer):
    """A loopback listener that reports a busy port instead of sharing it.

    Windows SO_REUSEADDR lets a second socket bind a port that is already
    listening, and the first listener keeps receiving the traffic. Disabling
    it makes EADDRINUSE real, which is what the free-port fallback needs.
    """
    allow_reuse_address = sys.platform != "win32"


def location_path() -> str:
    """Where a form looks for this install: LOCALAPPDATA is the one place a
    browser-side tool can find without knowing the install folder.

    The environment value is resolved and the result must stay under it: a
    path outside its own base is refused, not repaired.
    """
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or ""
    if not base:
        return ""
    try:
        root = Path(base).resolve()
        target = (root / "VibeForma" / "location.json").resolve()
        target.relative_to(root)
    except (OSError, RuntimeError, ValueError):
        return ""
    return str(target)


LOCATION_HEALTH_TIMEOUT_S = 0.5  # a live owner answers /health within this


def _norm_dir(value: Any) -> str:
    """One install path for comparison: absolute, normalized and case-folded."""
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        return os.path.normcase(os.path.abspath(text))
    except (OSError, ValueError):
        return os.path.normcase(text)


def _pid_alive(pid: int) -> bool:
    """Whether a process exists.

    On Windows os.kill(pid, 0) is not a liveness probe: it can terminate the
    target. OpenProcess with the query right and the exit code is the safe
    read; POSIX keeps the signal-0 probe.
    """
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        import ctypes

        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(
            process_query_limited_information, 0, pid)
        if not handle:
            # Access denied means the process exists but is protected.
            return bool(kernel32.GetLastError() == 5)  # ERROR_ACCESS_DENIED
        try:
            code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == still_active
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _health_responds(port: Any,
                     timeout: float = LOCATION_HEALTH_TIMEOUT_S) -> bool:
    """Whether the location file's port answers /health (any status)."""
    try:
        port_num = int(port)
    except (TypeError, ValueError):
        return False
    if not 0 < port_num < 65536:
        return False
    import http.client

    conn = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port_num,
                                          timeout=timeout)
        conn.request("GET", "/health")
        response = conn.getresponse()
        response.read()
        # 401 is the token gate of a live API; 200 an already-open one.
        return response.status in (200, 401, 403)
    except (OSError, http.client.HTTPException):
        return False
    finally:
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()


def _read_location(path: Path) -> dict[str, Any] | None:
    """The existing file as a dict, or None when absent, empty or broken."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_location(path: Path, payload: dict[str, Any], log: Any) -> bool:
    """Write one location file atomically; False on an OSError."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(path)
    except OSError as e:
        if log:
            log.debug("location.json not written: %s", e)
        return False
    return True


def _owner_alive(existing: dict[str, Any]) -> bool:
    """Whether the instance a location file names is still answering."""
    try:
        pid = int(existing.get("pid") or 0)
    except (TypeError, ValueError):
        pid = 0
    if pid and _pid_alive(pid):
        return True
    # A reused pid no longer belongs to the owner; a live /health does.
    return _health_responds(existing.get("port"))


def _sidecar_path(target: Path, pid: int) -> Path:
    return target.with_name(f"{target.stem}.{pid}.json")


def remove_location(log: Any = None, *, pid: int | None = None) -> None:
    """Clean up on a clean exit: own sidecar, then an owned canonical file.

    The canonical file goes only when it points to this instance (its pid or
    install_dir matches); another live install's pointer is left alone.
    """
    target = location_path()
    if not target:
        return
    own_pid = int(pid if pid is not None else os.getpid())
    canonical = Path(target)
    with contextlib.suppress(OSError):
        _sidecar_path(canonical, own_pid).unlink()
    existing = _read_location(canonical)
    if not isinstance(existing, dict):
        return
    try:
        same_pid = int(existing.get("pid") or 0) == own_pid
    except (TypeError, ValueError):
        same_pid = False
    same_dir = _norm_dir(existing.get("install_dir")) == _norm_dir(INSTALL_DIR)
    if not (same_pid or same_dir):
        return
    try:
        canonical.unlink()
    except OSError as e:
        if log:
            log.debug("location.json not removed: %s", e)


def _int_limit(value: Any, default: int) -> int:
    """A numeric config limit with the API's own coercion.

    config.json is edited by hand, so a typo must not interrupt startup: the
    value is published as an int or as the default, like max_mb() does.
    """
    try:
        return int(value or default)
    except (TypeError, ValueError):
        return default


def publish_location(log: Any = None, *, port: int | None = None,
                     api: str | None = None, cfg: dict[str, Any] | None = None,
                     name: str | None = None,
                     pipe_started: bool = False) -> None:
    """Write everything a harness needs to find and call this service.

    Schema 2 publishes the launcher, the venv python, the entry file, the
    named pipe, the formats and the limits. It carries no secret: the pipe is
    protected by its own DACL, and the HTTP token stays in config.json.
    ``port`` is the port the listener actually bound (a busy preferred port
    falls back to a free one), and ``api`` is ``on``, ``off`` or ``error``.
    With the API on it names the one entry point: ``base_url``,
    the active engine and model, and ``engines[]`` as a reference.
    ``pipe`` and ``file_mode: true`` appear only once the channel is actually
    listening; before that the file says ``file_mode: false`` and names no
    pipe, so a harness never calls a channel that does not exist yet.

    Arbitration: when the canonical file names a different install_dir whose
    owner is still alive, the canonical file is left untouched and this
    instance writes ``location.<pid>.json`` beside it (same schema). A dead
    owner, a matching install_dir or a missing file lets this instance take
    the canonical pointer.
    """
    target = location_path()
    if not target:
        return
    cfg = cfg or {}
    payload: dict[str, Any] = {
        "schema": 2,
        "app": "vibeforma",
        "version": VERSION,
        "launcher": LAUNCHER_PATH,
        "python": PYTHON_PATH,
        "entry": ENTRY_PATH,
        "install_dir": INSTALL_DIR,
        "config": CONFIG_PATH,
        "app_dir": DATA_DIR,
        "pid": os.getpid(),
        "updated": int(time.time()),
        "file_mode": bool(pipe_started),
        "formats": list(FILE_FORMATS),
        "languages": list(LANGS),
        "max_file_mb": _int_limit(cfg.get("file_max_mb"), 4096),
        "max_file_s": _int_limit(cfg.get("file_max_s"), 6 * 3600),
        "max_sync_s": _int_limit(cfg.get("file_max_sync_s"), 900),
    }
    if pipe_started:
        payload["pipe"] = name or pipe_name()
    if port is not None:
        payload["port"] = int(port)
    if api is not None:
        payload["api"] = str(api)
    if api == "on":
        # One entry point: the active engine and model every
        # request works with, and the engines that can answer now as a
        # reference. An engine that would only refuse is never promised.
        engine, model = api_engines.active_pair(cfg)
        payload["active_engine"] = engine
        payload["active_model"] = model
        if port is not None:
            payload["base_url"] = api_engines.api_base_url(int(port))
        payload["engines"] = [
            api_engines.engine_entry(cfg, engine_id)
            for engine_id in api_engines.available(cfg)
        ]
    canonical = Path(target)
    own_pid = int(payload["pid"])
    # Arbitration: a canonical file owned by another live install keeps the
    # pointer; this instance publishes a sidecar beside it instead. A dead
    # owner, a matching install_dir or a missing file lets us take it.
    existing = _read_location(canonical)
    owned_elsewhere = (
        existing is not None
        and _norm_dir(existing.get("install_dir")) != _norm_dir(INSTALL_DIR)
        and _owner_alive(existing)
    )
    if owned_elsewhere:
        _write_location(_sidecar_path(canonical, own_pid), payload, log)
        return
    if _write_location(canonical, payload, log):
        # The canonical file is ours now: our own sidecar is redundant.
        with contextlib.suppress(OSError):
            _sidecar_path(canonical, own_pid).unlink()


def _is_addr_in_use(error: OSError) -> bool:
    """Windows reports WSAEADDRINUSE (10048); POSIX reports errno.EADDRINUSE."""
    return getattr(error, "winerror", None) == 10048 or error.errno in (
        errno.EADDRINUSE, 10048)


def _multipart_header(content_type: str) -> bytes:
    """The synthetic MIME header that turns a raw body into a message."""
    return ("Content-Type: " + content_type + "\r\n"
            "MIME-Version: 1.0\r\n\r\n").encode("utf-8")


def _parse_multipart_file(path: str) -> dict[str, tuple[str, bytes]]:
    """Parse a streamed multipart body from its temp file: field -> (name, bytes).

    The body reached the disk in bounded pieces (``_body_file``) with the MIME
    header written ahead of it, so the socket read never allocates it whole.
    A plain form field has an empty filename.
    """
    with open(path, "rb") as fp:
        message = BytesParser(policy=policy.HTTP).parse(fp)
    fields: dict[str, tuple[str, bytes]] = {}
    if not message.is_multipart():
        raise ValueError("not multipart/form-data")
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename() or ""
        payload = part.get_payload(decode=True) or b""
        if not isinstance(payload, bytes):
            payload = b""
        fields[str(name)] = (str(filename), payload)
    return fields


def _form_text(fields: dict[str, tuple[str, bytes]], key: str,
               default: str = "") -> str:
    item = fields.get(key)
    if item is None:
        return default
    return item[1].decode("utf-8", errors="replace").strip()


def _form_bool(fields: dict[str, tuple[str, bytes]], key: str) -> bool | None:
    """A multipart flag: None when absent, so the configured default applies."""
    raw = _form_text(fields, key, "").lower()
    if not raw:
        return None
    return raw in ("1", "true", "yes", "on")


def _json_bool(value: Any) -> bool | None:
    """A JSON flag: a bool stays as it is, a string is read like a form one."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def start_http_api(cfg: dict[str, Any], svc: Any, log: Any,
                   ) -> ThreadingHTTPServer | None:
    """GET /health, POST /transcribe, /capabilities, /v1 and /jobs.

    Off by default. The key is minted and saved on the first start when it is
    missing; if it cannot be saved the server refuses to start (fail-closed).
    /health says whether the API is up, which model and whether the service is
    idle; the dictation call takes only audio/wav up to 10 MB, one request per
    second, works only while the service is idle, and deletes the temporary
    WAV. Every route listens on 127.0.0.1 and requires the token.
    """
    token = str(cfg.get("http_token") or "").strip()
    if not token:
        # The switch can be on in a config written by hand or by an older build:
        # the key is minted here and saved once, so the form can read it.
        import secrets

        from config import save
        token = secrets.token_urlsafe(24)
        cfg["http_token"] = token
        try:
            save(cfg)
            log.info("HTTP API: token generated and saved")
        except OSError as e:
            cfg.pop("http_token", None)
            log.warning("HTTP API: token could not be saved (%s) — refusing "
                        "to start", e)
            return None
    # The header arrives decoded with surrogate escapes, and compare_digest
    # refuses non-ASCII str: both sides are kept as raw bytes so any wrong
    # token, ASCII or not, answers 401 instead of raising TypeError.
    token_bytes = token.encode("utf-8", "surrogateescape")
    last_call = [0.0]
    # One guard for the rate slot and the idle->processing transition: the
    # check and the claim happen as one step, before any body is read.
    call_slot = threading.Lock()
    # The listener's real port is known only after the bind; the lazy-build
    # callback reads it from here, never from the configured value.
    bound = {"port": 0}

    def publish_engines(_engine_id: str) -> None:
        """A lazy GigaAM build makes a channel real: refresh location.json."""
        publish_location(log, port=bound["port"], api="on", cfg=cfg,
                         pipe_started=getattr(svc, "pipe", None) is not None)

    # One lazy registry per listener: it resolves the active engine and model
    # from the config alone; the engines themselves live in the
    # service's slots, one model per engine in memory, shared with dictation.
    registry = api_engines.ApiEngines(cfg, svc, log,
                                      on_built=publish_engines)

    def max_mb() -> int:
        try:
            return max(1, int(cfg.get("file_max_mb") or 4096))
        except (TypeError, ValueError):
            return 4096

    def max_sync_s() -> float:
        try:
            return max(1.0, float(cfg.get("file_max_sync_s") or 900))
        except (TypeError, ValueError):
            return 900.0

    def jobs_queue() -> Any:
        """The service's real queue; None while the model is still loading.

        A queue is never invented here: one created without an engine turns
        every job into an error and never receives the dictation signal, so
        the endpoints answer 503 until the service has one.
        """
        return getattr(svc, "file_jobs", None)

    def actual_model() -> str:
        """The model the active engine runs; a request never changes it."""
        engine, model = api_engines.active_pair(cfg)
        if engine == api_engines.WHISPER:
            name = str(getattr(getattr(svc, "asr", None), "model_name", "")
                       or "")
            return name or model
        return model

    def set_state(state: str) -> None:
        setter = getattr(svc, "_set_state", None)
        if setter:
            setter(state)
        else:
            svc.state = state

    def service_idle() -> bool:
        return str(getattr(svc, "state", "")) == STATE_IDLE

    def has_dictation_engine() -> bool:
        """Whether at least one channel can answer.

        Readiness is no longer tied to the Whisper holder alone: a GigaAM-only
        install has a loaded engine and must not look like a perpetual load.
        """
        getter = getattr(svc, "dictation_engine", None)
        if callable(getter):
            return getter() is not None
        return (getattr(svc, "dictation_asr", None) is not None
                or getattr(svc, "asr", None) is not None)

    def file_mode_reason() -> str:
        """Why file mode is off, by name; "" when it is available."""
        getter = getattr(svc, "file_mode_refusal", None)
        if not callable(getter):
            return ""
        return str(getter() or "")

    def channel_ready() -> bool:
        """Whether at least one channel can answer now.

        An engine is loaded (Whisper's holder or a GigaAM dictation slot), and
        on an install that has a Whisper file mode the queue is up too. A
        GigaAM-only install has no Whisper queue to wait for, so its loaded
        channel is ready while the file mode names its own refusal.
        """
        if not has_dictation_engine():
            return False
        return not (api_engines.whisper_installed(cfg)
                    and jobs_queue() is None)

    def job_payload(job: Any) -> dict[str, Any]:
        requested_words = getattr(job, "word_timestamps", None)
        applied_words = (bool(requested_words)
                         if requested_words is not None
                         else bool(cfg.get("file_word_timestamps", False)))
        engine = str(getattr(job, "engine", "") or "").strip().lower()
        if engine == api_engines.GIGAAM:
            # GigaAM never fakes word timestamps: the job reports
            # what actually ran, and the warning names why.
            applied_words = False
        active_engine, active_model = api_engines.active_pair(cfg)
        return {
            "id": job.id,
            "state": job.state,
            "progress": round(float(job.progress), 1),
            "source": job.source,
            "language": job.language,
            "engine": engine or active_engine,
            "model": job.engine_model or job.model or active_model,
            "duration_s": round(float(job.duration), 3),
            "segments": len(job.segments),
            "outputs": list(job.outputs),
            "prompt": getattr(job, "prompt", ""),
            "word_timestamps": applied_words,
            "clip_timestamps": getattr(job, "clip_timestamps", ""),
            "warnings": list(getattr(job, "warnings", []) or []),
            "reason": str(getattr(job, "reason", "") or ""),
            "error": job.error,
        }

    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        # -- plumbing ---------------------------------------------------
        def _authorized(self) -> bool:
            given = self.headers.get(HTTP_TOKEN_HEADER, "")
            if not given:
                auth = self.headers.get("Authorization", "")
                if auth.lower().startswith(BEARER_PREFIX.lower()):
                    given = auth[len(BEARER_PREFIX):].strip()
            return bool(given) and hmac.compare_digest(
                given.encode("utf-8", "surrogateescape"), token_bytes)

        def _client_is_local(self) -> bool:
            """Host and browser Origin must name this machine.

            A page on a domain rebound to 127.0.0.1 carries that domain in
            Host and Origin; refusing both before any handler runs keeps the
            API out of reach even if the token leaks to the page's issuer.
            Local tools send the loopback Host and usually no Origin at all.
            """
            bound = int(cast(tuple[str, int], self.server.server_address)[1])
            try:
                host = urllib.parse.urlsplit("//"
                                             + self.headers.get("Host", ""))
                if host.username or host.password:
                    return False
                if host.hostname not in LOCAL_HOSTS:
                    return False
                if host.port not in (None, bound):
                    return False
                origin = self.headers.get("Origin", "")
                not_local = origin and (
                    urllib.parse.urlsplit(origin).hostname not in LOCAL_HOSTS)
                if not_local:
                    return False
            except ValueError:
                return False
            return True

        def _json(self, code: int, payload: dict[str, Any],
                  headers: dict[str, str] | None = None) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type",
                             "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _text(self, code: int, body: str, ctype: str,
                  headers: dict[str, str] | None = None) -> None:
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def _not_ready(self) -> None:
            """A defined answer while the model loads: no job is created."""
            self._json(503, {"ok": False, "loading": True,
                             "error": "model is loading"},
                       headers={"Retry-After": "2"})

        def _jobs_refusal(self) -> None:
            """The file-mode endpoints' answer when there is no queue yet.

            The queue runs on Whisper or on a GigaAM checkpoint the service
            already holds. The service's own accessor names a
            terminal cause (no file engine at all -> the file-mode
            refusal); no reason recorded means the engine is still loading,
            which keeps the retry answer.
            """
            reason = file_mode_reason()
            if reason:
                self._json(503, api_engines.whisper_not_installed_refusal().payload())
                return
            self._not_ready()

        def _drain_body(self) -> None:
            """Read a small unread body, so the answer is not lost to a reset."""
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                length = 0
            if 0 < length <= 1024 * 1024:
                # Draining is best effort: a broken stream is answered anyway.
                with contextlib.suppress(OSError):
                    remaining = length
                    while remaining > 0:
                        chunk = self.rfile.read(min(65536, remaining))
                        if not chunk:
                            break
                        remaining -= len(chunk)

        def _reject(self, code: int, message: str | None = None) -> None:
            """Answer without the unread body: drain a small one first, so the
            client reads the response instead of a connection reset."""
            self._drain_body()
            self.send_error(code, message)

        def _body_file(self, limit: int,
                       content_type: str | None = None) -> str | None:
            """The request body streamed into a temp file in bounded pieces.

            Returns the path (the caller removes it) or None after an answered
            refusal. The declared limit is checked before the first read and
            one chunk (HTTP_BODY_CHUNK) is all that ever sits in memory. When
            ``content_type`` is given, the synthetic MIME header is written
            ahead of the body so the file is a parseable multipart message.
            """
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = -1
            if length <= 0:
                self._reject(411)
                return None
            if length > limit:
                self._reject(413, f"body is larger than {limit} bytes")
                return None
            header = b""
            if content_type is not None:
                try:
                    header = _multipart_header(content_type)
                except UnicodeEncodeError as e:
                    self._json(400, {"ok": False,
                                     "error": f"bad multipart: {e}"})
                    return None
            try:
                fd, path = tempfile.mkstemp(prefix="_http_body_", dir=LOG_DIR)
            except OSError as e:
                self._json(500, {"ok": False, "error": str(e)})
                return None
            try:
                remaining = length
                with os.fdopen(fd, "wb") as f:
                    if header:
                        f.write(header)
                    while remaining > 0:
                        chunk = self.rfile.read(min(HTTP_BODY_CHUNK,
                                                    remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)
            except OSError as e:
                with contextlib.suppress(OSError):
                    os.remove(path)
                self._json(500, {"ok": False, "error": str(e)})
                return None
            return path

        def _engines_payload(self) -> dict[str, Any]:
            """The one entry point, the active pair and the engine reference."""
            port = int(cast(tuple[str, int],
                            self.server.server_address)[1])
            engine, model = api_engines.active_pair(cfg)
            return {
                "base_url": api_engines.api_base_url(port),
                "active_engine": engine,
                "active_model": model,
                "engines": [api_engines.engine_entry(cfg, engine_id)
                            for engine_id in api_engines.available(cfg)],
            }

        # -- GET --------------------------------------------------------
        def do_GET(self) -> None:
            if not self._client_is_local():
                self._reject(403, "host or origin is not local")
                return
            parsed = urllib.parse.urlsplit(self.path)
            route = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            if route == "/health":
                if not self._authorized():
                    self._reject(401, "missing or wrong token")
                    return
                queue = jobs_queue()
                # Readiness follows the loaded engines, not the Whisper
                # holder alone: GigaAM loaded is ready.
                ready = channel_ready()
                refusal = file_mode_reason()
                stats = queue.stats() if queue is not None else {}
                if refusal:
                    file_mode: Any = refusal
                elif ready:
                    file_mode = True
                else:
                    file_mode = "loading"
                self._json(200, {
                    "ok": True,
                    "app": "vibeforma",
                    "api": 1,
                    "port": int(cast(tuple[str, int],
                                     self.server.server_address)[1]),
                    "version": VERSION,
                    "model": api_engines.active_pair(cfg)[1],
                    "language": str(cfg.get("language") or ""),
                    "state": str(svc.state),
                    "file_mode": file_mode,
                    "model_loading": not ready,
                    "dictation_priority": True,
                    "jobs_running": int(stats.get("jobs_running", 0)),
                    "jobs_queued": int(stats.get("jobs_queued", 0)),
                })
                return
            if route == "/capabilities":
                if not self._authorized():
                    self._reject(401, "missing or wrong token")
                    return
                if not channel_ready():
                    self._not_ready()
                    return
                queue = jobs_queue()
                stats = queue.stats() if queue is not None else {}
                refusal = file_mode_reason()
                capabilities_file_mode: Any = refusal if refusal else True
                payload: dict[str, Any] = {
                    "app": "vibeforma",
                    "version": VERSION,
                    "file_mode": capabilities_file_mode,
                    "model": api_engines.active_pair(cfg)[1],
                    "languages": list(LANGS),
                    "language": str(cfg.get("language") or ""),
                    "dictation_priority": True,
                    "jobs_running": int(stats.get("jobs_running", 0)),
                    "jobs_queued": int(stats.get("jobs_queued", 0)),
                    "pipe": pipe_name(),
                    "launcher": LAUNCHER_PATH,
                    "python": PYTHON_PATH,
                    "entry": ENTRY_PATH,
                    **self._engines_payload(),
                }
                # The top-level Whisper file-mode promises ride only when
                # that engine is installed and active with a live file mode:
                # a GigaAM-only install describes itself through its own
                # engine_entry, and an install without Whisper is never
                # promised Whisper.
                if (not refusal
                        and api_engines.active_engine(cfg)
                        == api_engines.WHISPER
                        and api_engines.whisper_installed(cfg)):
                    payload["word_timestamps"] = True
                    payload["prompt"] = True
                    payload["clip_timestamps"] = True
                    payload["formats"] = list(FILE_FORMATS)
                    payload["models"] = list(MODELS)
                    payload["max_file_mb"] = max_mb()
                    payload["max_file_s"] = int(cfg.get("file_max_s")
                                                or 6 * 3600)
                    payload["max_sync_s"] = max_sync_s()
                self._json(200, payload)
                return
            if route.startswith("/jobs/"):
                self._get_job(route, query)
                return
            self._reject(404)

        def _get_job(self, route: str, query: dict[str, list[str]]) -> None:
            if not self._authorized():
                self._reject(401, "missing or wrong token")
                return
            parts = [p for p in route.split("/") if p]
            if len(parts) < 2:
                self._reject(404)
                return
            job_id = parts[1]
            result = len(parts) >= 3 and parts[2] == "result"
            queue = jobs_queue()
            if queue is None:
                self._jobs_refusal()
                return
            job = queue.get(job_id)
            if job is None:
                self._reject(404, "job not found")
                return
            if not result:
                self._json(200, job_payload(job))
                return
            fmt = (query.get("format") or ["txt"])[0].strip().lower()
            if fmt not in FILE_FORMATS:
                self._json(400, {"ok": False, "error": "unknown format"})
                return
            if job.state != "done":
                self._json(409, {"ok": False, "state": job.state,
                                 "error": "job is not done"})
                return
            try:
                body = queue.result(job_id, fmt)
            except (KeyError, ValueError) as e:
                self._json(409, {"ok": False, "error": str(e)})
                return
            self._text(200, body, FILE_CONTENT_TYPES[fmt])

        # -- POST -------------------------------------------------------
        def do_POST(self) -> None:
            if not self._client_is_local():
                self._reject(403, "host or origin is not local")
                return
            parsed = urllib.parse.urlsplit(self.path)
            query = urllib.parse.parse_qs(parsed.query)
            if not self._authorized():
                self._reject(401, "missing or wrong token")
                return
            # The per-engine channels are retired: the named
            # refusal comes before any body is read, decoded or queued.
            legacy = _legacy_refusal(parsed.path, cfg)
            if legacy is not None:
                self._drain_body()
                self._json(legacy.status, legacy.payload())
                return
            if parsed.path == "/jobs":
                self._create_job()
                return
            if parsed.path == "/transcribe":
                self._dictation(query)
                return
            if parsed.path == "/v1/audio/transcriptions":
                self._openai()
                return
            self._reject(404)

        def _dictation(self, query: dict[str, list[str]]) -> None:
            if not self._authorized():
                self._reject(401, "missing or wrong X-VibeForma-Token")
                return
            ctype = (self.headers.get("Content-Type") or "").split(";")[0]
            if ctype.strip().lower() != "audio/wav":
                self._reject(415, "Content-Type must be audio/wav")
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = -1
            if length <= 0:
                self._reject(411)
                return
            if length > HTTP_MAX_BODY:
                self._reject(413, "body is larger than 10 MB")
                return
            wanted = api_engines.active_engine(cfg)
            gigaam_lang = _gigaam_language(cfg.get("language"))
            try:
                # The engine and the model are settings: a query
                # that names either is refused by name, before the body is
                # read and before the engine slot is reached.
                if _query_text(query, "engine"):
                    raise api_engines.engine_not_selectable(cfg)
                if _query_text(query, "model"):
                    raise api_engines.model_not_selectable(cfg)
                registry.check()
                if wanted == api_engines.GIGAAM:
                    _check_gigaam_language(gigaam_lang, cfg)
            except api_engines.EngineRefusal as e:
                # The refusal comes before the body is read: drain a small
                # one so the named answer reaches the client, not a reset.
                self._drain_body()
                self._json(e.status, e.payload())
                return
            tmp = ""
            claimed = False
            try:
                # The rate slot and the idle->processing transition are one
                # guarded step, taken before the body is read: a concurrent
                # request can neither skip the gate nor enter while the state
                # is still being served.
                refused = 0
                with call_slot:
                    now = time.monotonic()
                    if now - last_call[0] < HTTP_MIN_INTERVAL_S:
                        refused = 429
                    elif svc.state != STATE_IDLE:
                        refused = 409
                    else:
                        last_call[0] = now
                        set_state(STATE_PROCESSING)
                        claimed = True
                if refused == 429:
                    self._reject(429, "one request per second")
                    return
                if refused == 409:
                    self._reject(409)
                    return
                fd, tmp = tempfile.mkstemp(prefix="_http_in_", suffix=".wav",
                                           dir=LOG_DIR)
                data = self.rfile.read(length)
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                import audio as audio_mod
                try:
                    audio = audio_mod.load_wav_16k(tmp)
                except (ValueError, RuntimeError, wave.Error) as e:
                    # F85: a crafted WAV (an insane header rate refused before
                    # any allocation, the wrong width or channels) is a bad
                    # request: answer 400 with the loader's reason, never a
                    # generic 500 and never a memory-exhausting resample.
                    self._json(400, {"ok": False,
                                     "error": f"unusable WAV: {e}"})
                    return
                text = registry.transcribe(
                    audio, gigaam_lang if wanted == api_engines.GIGAAM
                    else None)
                self._json(200, {"text": text})
            except api_engines.EngineRefusal as e:
                self._json(e.status, e.payload())
            except Exception as e:  # report, never crash the server
                log.exception("HTTP API error: %s", e)
                self.send_error(500)
            finally:
                if tmp:
                    with contextlib.suppress(OSError):
                        os.remove(tmp)
                if claimed:
                    set_state(STATE_IDLE)

        def _openai(self) -> None:
            if not self._authorized():
                self._reject(401, "missing or wrong token")
                return
            ctype = self.headers.get("Content-Type") or ""
            body_path = self._body_file(max_mb() * 1024 * 1024, ctype)
            if body_path is None:
                return
            try:
                try:
                    fields = _parse_multipart_file(body_path)
                except (ValueError, TypeError) as e:
                    self._json(400, {"ok": False,
                                     "error": f"bad multipart: {e}"})
                    return
                if "file" not in fields or not fields["file"][1]:
                    self._json(400, {"ok": False,
                                     "error": "file field is missing"})
                    return
                # The engine and model are settings: a request
                # that names either is refused with the active pair, before
                # any decode, engine acquire or queue.
                if _form_text(fields, "engine", ""):
                    self._json(400, api_engines.engine_not_selectable(
                        cfg).payload())
                    return
                if _form_text(fields, "model", ""):
                    self._json(400, api_engines.model_not_selectable(
                        cfg).payload())
                    return
                wanted = api_engines.active_engine(cfg)
                try:
                    # The active engine answers or names its state; there is
                    # no second engine to fall back to.
                    registry.check()
                except api_engines.EngineRefusal as e:
                    self._json(e.status, e.payload())
                    return
                import asr as asr_mod
                language = _form_text(fields, "language", "")
                gigaam_lang = _gigaam_language(
                    language or cfg.get("language"))
                if wanted == api_engines.GIGAAM:
                    try:
                        _check_gigaam_language(gigaam_lang, cfg)
                    except api_engines.EngineRefusal as e:
                        self._json(e.status, e.payload())
                        return
                prompt = _form_text(fields, "prompt", "")
                if len(prompt) > PROMPT_MAX_CHARS:
                    self._json(400, {"ok": False,
                                     "error": (f"prompt is longer than "
                                               f"{PROMPT_MAX_CHARS} characters")})
                    return
                raw_temperature = _form_text(fields, "temperature", "")
                temperature = None
                if raw_temperature:
                    try:
                        temperature = float(raw_temperature)
                    except ValueError:
                        self._json(400, {"ok": False,
                                         "error": "temperature must be a number"})
                        return
                    if not 0.0 <= temperature <= 1.0:
                        self._json(400, {"ok": False,
                                         "error": "temperature must be 0.0..1.0"})
                        return
                fmt = (_form_text(fields, "response_format", "json")
                       or "json").lower()
                # verbose is read off the normalized value before the collapse,
                # so Verbose_JSON/VERBOSE_JSON answer the full schema too.
                verbose = fmt == "verbose_json"
                if verbose:
                    fmt = "json"
                if fmt not in ("json", "text", "srt", "vtt"):
                    self._json(400, {"ok": False,
                                     "error": "unknown response_format"})
                    return
                clip = _form_text(fields, "clip_timestamps", "")
                try:
                    clip = asr_mod.format_clip_timestamps(
                        asr_mod.parse_clip_timestamps(clip))
                except ValueError as e:
                    self._json(400, {"ok": False, "error": str(e)})
                    return
                granularities = " ".join((
                    _form_text(fields, "timestamp_granularities[]", ""),
                    _form_text(fields, "timestamp_granularities", ""),
                )).replace(",", " ")
                words_flag = _form_bool(fields, "word_timestamps")
                # An absent field follows the config, like job_payload does;
                # bool(None) used to silence file_word_timestamps on /v1.
                words_on = (bool(words_flag)
                            if words_flag is not None
                            else bool(cfg.get("file_word_timestamps", False)))
                if "word" in granularities.lower().split():
                    words_on = True
                if wanted == api_engines.GIGAAM:
                    if verbose or fmt not in api_engines.GIGAAM_FORMATS:
                        self._json(400, api_engines.EngineRefusal(
                            400, "engine_option_unsupported",
                            api_engines.GIGAAM, "response_format",
                            "GigaAM answers json or text only").payload())
                        return
                    if clip:
                        self._json(400, api_engines.EngineRefusal(
                            400, "engine_option_unsupported",
                            api_engines.GIGAAM, "clip_timestamps",
                            "GigaAM has no clip range").payload())
                        return
                    if (words_flag is True
                            or "word" in granularities.lower().split()):
                        self._json(400, api_engines.EngineRefusal(
                            400, "engine_option_unsupported",
                            api_engines.GIGAAM, "word_timestamps",
                            "GigaAM has no word timestamps").payload())
                        return
                if not service_idle():
                    self._json(409, {"ok": False,
                                     "error": "dictation in progress"})
                    return
                try:
                    engine = registry.get()
                except api_engines.EngineRefusal as e:
                    self._json(e.status, e.payload())
                    return
                if not service_idle():
                    self._json(409, {"ok": False,
                                     "error": "dictation in progress"})
                    return
                filename, data = fields["file"]
                suffix = os.path.splitext(filename)[1] or ".bin"
                tmp = ""
                try:
                    fd, tmp = tempfile.mkstemp(prefix="_file_in_",
                                               suffix=suffix, dir=LOG_DIR)
                    with os.fdopen(fd, "wb") as f:
                        f.write(data)
                    try:
                        audio, duration = asr_mod.decode_audio_file(
                            tmp, log, max_s=max_sync_s())
                    except asr_mod.FileTooLong as e:
                        self._json(413, {
                            "ok": False,
                            "error": (f"file is {e.duration:.0f} s; the "
                                      f"synchronous limit is file_max_sync_s="
                                      f"{max_sync_s():.0f} s — post it to "
                                      "/jobs instead"),
                            "job_endpoint": "/jobs",
                        })
                        return
                    if wanted == api_engines.GIGAAM:
                        text = registry.transcribe(audio, gigaam_lang)
                        if fmt == "text":
                            self._text(200, text,
                                       "text/plain; charset=utf-8")
                        else:
                            self._json(200, {"text": text})
                    else:
                        segments = list(engine.transcribe_array(
                            audio, duration, language=language or None,
                            initial_prompt=prompt or None,
                            temperature=temperature,
                            word_timestamps=words_on,
                            clip_timestamps=clip or None))
                        meta = {"language": language,
                                "model": str(
                                    getattr(engine, "model_name", "")
                                    or actual_model()),
                                "duration": duration}
                        if fmt == "json":
                            if verbose:
                                from transcript import to_json
                                self._text(200, to_json(segments, meta),
                                           FILE_CONTENT_TYPES["json"])
                            else:
                                from transcript import Transcript
                                self._json(
                                    200,
                                    {"text": Transcript(segments).text})
                        elif fmt == "text":
                            from transcript import Transcript
                            self._text(200, Transcript(segments).text,
                                       "text/plain; charset=utf-8")
                        else:
                            from transcript import render
                            self._text(200, render(segments, fmt, meta),
                                       FILE_CONTENT_TYPES[fmt])
                except api_engines.EngineRefusal as e:
                    self._json(e.status, e.payload())
                except Exception as e:  # report, never crash the server
                    log.exception("HTTP file transcription error: %s", e)
                    self._json(500, {"ok": False, "error": str(e)})
                finally:
                    if tmp:
                        with contextlib.suppress(OSError):
                            os.remove(tmp)
            finally:
                with contextlib.suppress(OSError):
                    os.remove(body_path)

        def _create_job(self) -> None:
            if not self._authorized():
                self._reject(401, "missing or wrong token")
                return
            ctype = self.headers.get("Content-Type") or ""
            multipart = ctype.split(";")[0].strip().lower().startswith(
                "multipart/")
            language = ""
            model = ""
            engine = ""
            formats: list[str] = []
            prompt = ""
            word_ts: bool | None = None
            clip_value: str | list[float] | None = None
            filename = ""
            data = b""
            source = ""
            temporary = False
            body_path = self._body_file(max_mb() * 1024 * 1024,
                                        ctype if multipart else None)
            if body_path is None:
                return
            try:
                try:
                    if multipart:
                        fields = _parse_multipart_file(body_path)
                        if "file" not in fields:
                            self._json(400, {"ok": False,
                                             "error": "file field is missing"})
                            return
                        filename, data = fields["file"]
                        language = _form_text(fields, "language", "")
                        model = _form_text(fields, "model", "")
                        engine = _form_text(fields, "engine", "")
                        formats = [f.strip().lower() for f in
                                   _form_text(fields, "formats", "").replace(
                                       " ", ",").split(",") if f.strip()]
                        prompt = _form_text(fields, "prompt", "")
                        word_ts = _form_bool(fields, "word_timestamps")
                        clip_value = _form_text(fields, "clip_timestamps", "")
                    else:
                        with open(body_path, "rb") as fp:
                            payload = json.loads(fp.read().decode("utf-8"))
                        if not isinstance(payload, dict):
                            raise ValueError("JSON body is not an object")
                        source = str(payload.get("path") or "")
                        language = str(payload.get("language") or "")
                        model = str(payload.get("model") or "")
                        engine = str(payload.get("engine") or "")
                        formats = [str(f).lower()
                                   for f in payload.get("formats") or []]
                        prompt = str(payload.get("prompt") or "")
                        word_ts = _json_bool(payload.get("word_timestamps"))
                        clip_value = payload.get("clip_timestamps")
                except (ValueError, TypeError, KeyError) as e:
                    self._json(400, {"ok": False, "error": str(e)})
                    return
            finally:
                with contextlib.suppress(OSError):
                    os.remove(body_path)
            # The engine and model are settings: a job that names
            # either is refused with the active pair, before the queue.
            if str(engine or "").strip():
                self._json(400, api_engines.engine_not_selectable(cfg).payload())
                return
            if str(model or "").strip():
                self._json(400, api_engines.model_not_selectable(cfg).payload())
                return
            if len(prompt) > PROMPT_MAX_CHARS:
                self._json(400, {"ok": False,
                                 "error": (f"prompt is longer than "
                                           f"{PROMPT_MAX_CHARS} characters")})
                return
            import asr as asr_mod
            try:
                clip = asr_mod.format_clip_timestamps(
                    asr_mod.parse_clip_timestamps(clip_value))
            except ValueError as e:
                self._json(400, {"ok": False, "error": str(e)})
                return
            # One job runs on the active engine and its model; an
            # unavailable one names its state instead of swapping in Whisper.
            wanted, model = api_engines.active_pair(cfg)
            try:
                registry.check()
            except api_engines.EngineRefusal as e:
                self._json(e.status, e.payload())
                return
            if multipart:
                # The copy sits in the same error boundary as the neighbouring
                # /v1 path: a full disk or an unusable client suffix answers a
                # JSON error, and a half-written copy is removed, not leaked.
                suffix = os.path.splitext(filename)[1] or ".bin"
                try:
                    fd, source = tempfile.mkstemp(prefix="_file_job_",
                                                  suffix=suffix, dir=LOG_DIR)
                except OSError as e:
                    log.exception("HTTP job copy failed: %s", e)
                    self._json(500, {"ok": False, "error": str(e)})
                    return
                temporary = True
                try:
                    stream = os.fdopen(fd, "wb")
                except OSError as e:
                    # fdopen failed: the descriptor is still unowned here.
                    with contextlib.suppress(OSError):
                        os.close(fd)
                    log.exception("HTTP job copy failed: %s", e)
                    self._json(500, {"ok": False, "error": str(e)})
                    return
                try:
                    with stream:
                        stream.write(data)
                except OSError as e:
                    # The with-block already closed the stream: removing the
                    # descriptor again could close a number another thread
                    # has just been given.
                    with contextlib.suppress(OSError):
                        os.remove(source)
                    source = ""
                    temporary = False
                    log.exception("HTTP job copy failed: %s", e)
                    self._json(500, {"ok": False, "error": str(e)})
                    return
            queue = jobs_queue()
            if queue is None:
                if temporary and source:
                    with contextlib.suppress(OSError):
                        os.remove(source)
                self._jobs_refusal()
                return
            try:
                job = queue.submit(source, language=language, model=model,
                                   engine=wanted,
                                   formats=formats, temporary=temporary,
                                   prompt=prompt, word_timestamps=word_ts,
                                   clip_timestamps=clip)
            except asr_mod.ModelNotInstalled as e:
                if temporary and source:
                    with contextlib.suppress(OSError):
                        os.remove(source)
                self._json(400, {"ok": False, "error": str(e)})
                return
            except (OSError, ValueError) as e:
                if temporary and source:
                    with contextlib.suppress(OSError):
                        os.remove(source)
                self._json(403 if "root" in str(e) or "allowed" in str(e) else 400,
                           {"ok": False, "error": str(e)})
                return
            self._json(202, {"job_id": job.id, "state": job.state,
                             "engine": (str(getattr(job, "engine", "") or "")
                                        or wanted),
                             "model": (str(getattr(job, "model", "") or "")
                                       or model)},
                       headers={"Location": "/jobs/" + job.id})

        # -- DELETE -----------------------------------------------------
        def do_DELETE(self) -> None:
            if not self._client_is_local():
                self._reject(403, "host or origin is not local")
                return
            route = urllib.parse.urlsplit(self.path).path
            if not route.startswith("/jobs/"):
                self._reject(404)
                return
            if not self._authorized():
                self._reject(401, "missing or wrong token")
                return
            parts = [p for p in route.split("/") if p]
            if len(parts) < 2:
                # /jobs/ names no job: 404 before indexing, as _get_job does.
                self._reject(404)
                return
            job_id = parts[1]
            queue = jobs_queue()
            if queue is None:
                self._jobs_refusal()
                return
            job = queue.get(job_id)
            if job is None:
                self._reject(404, "job not found")
                return
            if not queue.cancel(job_id):
                self._json(409, {"ok": False, "error": "job is already finished"})
                return
            # A job cancelled in the queue never reaches the worker, so its
            # cleanup never fires: the upload copy goes with the cancel.
            source = str(getattr(job, "source", "") or "")
            if getattr(job, "temporary", False) and source:
                with contextlib.suppress(OSError):
                    os.remove(source)
            self._json(200, {"ok": True, "job_id": job_id})

        def log_message(self, fmt: str, *args: Any) -> None:
            log.debug("HTTP: " + fmt % args)

    raw_port = cfg.get("http_port")
    try:
        preferred = 8787 if raw_port in (None, "") else int(raw_port)
    except (TypeError, ValueError):
        preferred = 8787
    try:
        server = _LoopbackServer(("127.0.0.1", preferred), Handler)
    except OSError as e:
        if not _is_addr_in_use(e):
            log.warning("HTTP API not started: %s", e)
            return None
        # A fixed default port collides with another local tool on a user's
        # machine: the form still needs an endpoint, so bind a free one and
        # publish the actual port in location.json.
        log.warning("HTTP API: port %d is busy, choosing a free port",
                    preferred)
        try:
            server = _LoopbackServer(("127.0.0.1", 0), Handler)
        except OSError as fallback_error:
            log.warning("HTTP API not started: %s", fallback_error)
            return None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = int(server.server_address[1])
    bound["port"] = port
    log.info("HTTP API: http://127.0.0.1:%d/ (token required)", port)
    return server
