"""HTTP API guards: loopback, token, content type, size, rate, temp file."""
import http.client
import json
import os
import socket
import sys
import threading
import time
import types
import wave

import main
import pytest

TOKEN = "test-token-123"  # noqa: S105 - a test value, not a secret


class FakeASR:
    def transcribe(self, _audio):
        return "hello"


class FakeService:
    def __init__(self):
        self.state = main.STATE_IDLE
        self.asr = FakeASR()
        self.states = []

    def _set_state(self, state):
        self.state = state
        self.states.append(state)


class FakeLog:
    def debug(self, *args):
        pass

    def info(self, *args):
        pass

    def warning(self, *args):
        pass

    def exception(self, *args):
        pass


@pytest.fixture
def service():
    return FakeService()


@pytest.fixture
def server(tmp_path, monkeypatch, service):
    fake_audio = types.ModuleType("audio")
    fake_audio.load_wav_16k = lambda _path: object()
    monkeypatch.setitem(sys.modules, "audio", fake_audio)
    monkeypatch.setattr(main, "LOG_DIR", str(tmp_path))
    import vibeforma.http_api as http_api
    monkeypatch.setattr(http_api, "LOG_DIR", str(tmp_path))

    httpd = main.start_http_api(
        {"http_port": 0, "http_token": TOKEN}, service, FakeLog())
    assert httpd is not None
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def _post(httpd, path="/transcribe", body=b"RIFF", token=TOKEN,
          content_type="audio/wav", length=None):
    port = httpd.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Content-Type": content_type}
    if length is None:
        headers["Content-Length"] = str(len(body))
    else:
        headers["Content-Length"] = str(length)
    if token is not None:
        headers[main.HTTP_TOKEN_HEADER] = token
    try:
        conn.request("POST", path, body=body, headers=headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def _get(httpd, path="/health", token=TOKEN):
    port = httpd.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {}
    if token is not None:
        headers[main.HTTP_TOKEN_HEADER] = token
    try:
        conn.request("GET", path, headers=headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def _delete(httpd, path="/jobs/job-1", token=TOKEN):
    port = httpd.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {}
    if token is not None:
        headers[main.HTTP_TOKEN_HEADER] = token
    try:
        conn.request("DELETE", path, headers=headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def test_listens_on_loopback_only(server):
    assert server.server_address[0] == "127.0.0.1"


def test_health_identifies_the_app_and_actual_port(server):
    status, body = _get(server)

    assert status == 200
    health = json.loads(body)
    assert health["ok"] is True
    assert health["app"] == "vibeforma"
    assert health["api"] == 1
    assert health["port"] == server.server_address[1]


def test_api_falls_back_to_a_free_port_when_the_preferred_one_is_busy(service):
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy = blocker.getsockname()[1]
    httpd = None
    try:
        httpd = main.start_http_api(
            {"http_port": busy, "http_token": TOKEN}, service, FakeLog())
        assert httpd is not None
        assert httpd.server_address[1] != busy
        status, body = _get(httpd)
        assert status == 200
        assert json.loads(body)["port"] == httpd.server_address[1]
    finally:
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        blocker.close()


def test_location_file_names_the_config_and_actual_port(tmp_path, monkeypatch):
    import vibeforma.http_api as http_api

    target = tmp_path / "VibeForma" / "location.json"
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))
    monkeypatch.setattr(http_api, "CONFIG_PATH", str(tmp_path / "config.json"))

    http_api.publish_location(None, port=49321, api="on")

    location = json.loads(target.read_text(encoding="utf-8"))
    assert location["schema"] == 2
    assert location["app"] == "vibeforma"
    assert location["version"]
    assert location["config"] == str(tmp_path / "config.json")
    assert location["port"] == 49321
    assert location["api"] == "on"
    assert "http_token" not in location
    assert "token" not in location


def test_transcribe_returns_json(server):
    status, body = _post(server)

    assert status == 200
    assert json.loads(body)["text"] == "hello"


def test_unknown_path_is_rejected(server):
    status, _ = _post(server, path="/other")

    assert status == 404


def test_busy_service_is_rejected(server, service):
    service.state = main.STATE_RECORDING

    status, _ = _post(server)

    assert status == 409


def test_missing_token_is_rejected(server):
    status, _ = _post(server, token=None)

    assert status == 401


def test_wrong_token_is_rejected(server):
    status, _ = _post(server, token="wrong")  # noqa: S106 - a test value

    assert status == 401


def test_wrong_content_type_is_rejected(server):
    status, _ = _post(server, content_type="application/octet-stream")

    assert status == 415


def test_missing_length_is_rejected(server):
    status, _ = _post(server, body=b"", length=0)

    assert status == 411


def test_oversized_body_is_rejected_without_reading(server):
    status, _ = _post(server, body=b"", length=main.HTTP_MAX_BODY + 1)

    assert status == 413


def test_rate_limit(server):
    first, _ = _post(server)
    second, _ = _post(server)

    assert first == 200
    assert second == 429


def test_temp_wav_is_deleted(server, tmp_path, service):
    status, _ = _post(server)

    assert status == 200
    expected = [main.STATE_PROCESSING, main.STATE_IDLE]
    deadline = time.time() + 2
    # the handler deletes the file and goes idle in finally, after the reply
    while (list(tmp_path.glob("*.wav")) or service.states != expected) \
            and time.time() < deadline:
        time.sleep(0.02)
    assert list(tmp_path.glob("*.wav")) == []
    assert service.states == expected


def test_api_mints_and_saves_a_token_when_missing(service, tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config, "CONFIG_PATH", str(tmp_path / "config.json"))
    cfg = {"http_port": 0}

    httpd = main.start_http_api(cfg, service, FakeLog())
    try:
        assert httpd is not None
        assert cfg["http_token"]
        saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
        assert saved["http_token"] == cfg["http_token"]
    finally:
        httpd.shutdown()
        httpd.server_close()


# -- the agent contract: prompt, words and the clip range -----------------
BOUNDARY = "----vibeforma-test"


def _multipart(fields):
    body = b""
    for name, (filename, payload) in fields.items():
        body += f"--{BOUNDARY}\r\n".encode()
        if filename:
            body += (f'Content-Disposition: form-data; name="{name}"; '
                     f'filename="{filename}"\r\n\r\n').encode()
        else:
            body += (f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                     ).encode()
        body += payload + b"\r\n"
    body += f"--{BOUNDARY}--\r\n".encode()
    return body, f"multipart/form-data; boundary={BOUNDARY}"


class FakeQueue:
    """A job queue that records the contract and reports one job back."""

    def __init__(self):
        self.submitted = None
        self.job = types.SimpleNamespace(
            id="job-1", state="queued", progress=0.0, source="",
            language="", engine_model="fake", duration=0.0, segments=[],
            outputs=[], prompt="", word_timestamps=None,
            clip_timestamps="", temporary=False, error=None)

    def submit(self, source, **kwargs):
        self.submitted = {"source": source, **kwargs}
        self.job.source = source
        self.job.temporary = bool(kwargs.get("temporary", False))
        self.job.prompt = kwargs.get("prompt", "")
        self.job.word_timestamps = kwargs.get("word_timestamps")
        self.job.clip_timestamps = kwargs.get("clip_timestamps", "")
        return self.job

    def get(self, job_id):
        return self.job if job_id == self.job.id else None

    def cancel(self, job_id):
        if job_id != self.job.id or self.job.state not in ("queued",
                                                           "running"):
            return False
        self.job.state = "cancelled"
        return True


def test_jobs_accept_prompt_words_and_clip(server, service):
    queue = FakeQueue()
    service.file_jobs = queue
    body, ctype = _multipart({
        "file": ("clip.wav", b"RIFF"),
        "prompt": ("", b"names: Forma"),
        "word_timestamps": ("", b"true"),
        "clip_timestamps": ("", b"2,5"),
    })

    status, payload = _post(server, path="/jobs", body=body,
                            content_type=ctype)

    assert status == 202, payload
    assert queue.submitted["prompt"] == "names: Forma"
    assert queue.submitted["word_timestamps"] is True
    assert queue.submitted["clip_timestamps"] == "2,5"
    status, payload = _get(server, path="/jobs/job-1")
    job = json.loads(payload)
    assert job["prompt"] == "names: Forma"
    assert job["word_timestamps"] is True
    assert job["clip_timestamps"] == "2,5"


def test_jobs_json_contract_and_refusals(server, service):
    queue = FakeQueue()
    service.file_jobs = queue
    request = {"path": r"D:\audio\a.wav", "prompt": "hint",
               "word_timestamps": True, "clip_timestamps": [2, 5]}

    status, payload = _post(server, path="/jobs",
                            body=json.dumps(request).encode(),
                            content_type="application/json")

    assert status == 202, payload
    assert queue.submitted["prompt"] == "hint"
    assert queue.submitted["word_timestamps"] is True
    assert queue.submitted["clip_timestamps"] == "2,5"

    for bad in ({"clip_timestamps": "5,2"}, {"clip_timestamps": "two,5"},
                {"prompt": "x" * 1025}):
        status, payload = _post(server, path="/jobs",
                                body=json.dumps({**request, **bad}).encode(),
                                content_type="application/json")
        assert status == 400, (bad, payload)


def test_jobs_payload_reports_the_engine_model(server, service):
    # F82: the /jobs payload names the model that actually ran, the same
    # line file_jobs writes into the transcript metadata of that job.
    queue = FakeQueue()
    queue.job.engine_model = "large-v3-turbo"
    service.file_jobs = queue
    body, ctype = _multipart({"file": ("clip.wav", b"RIFF")})

    status, payload = _post(server, path="/jobs", body=body,
                            content_type=ctype)
    assert status == 202, payload
    status, payload = _get(server, path="/jobs/job-1")

    assert json.loads(payload)["model"] == "large-v3-turbo"


class VerboseASR(FakeASR):
    """One segment with the engine readings and one word with probability."""

    def __init__(self):
        self.calls = []

    def transcribe_array(self, _audio, _duration, **kwargs):
        from transcript import Segment, Word
        self.calls.append(kwargs)
        return [Segment(0.0, 1.0, " hello",
                        words=[Word(0.0, 0.5, " hello", 0.75)],
                        avg_logprob=-0.3, compression_ratio=1.2,
                        no_speech_prob=0.05, temperature=0.0)]


def test_v1_verbose_json_matches_the_openai_schema(server, service,
                                                   monkeypatch):
    import asr
    monkeypatch.setattr(asr, "decode_audio_file",
                        lambda *_args, **_kwargs: (object(), 1.0))
    engine = VerboseASR()
    service.asr = engine
    service.file_jobs = object()
    body, ctype = _multipart({
        "file": ("clip.wav", b"RIFF"),
        "response_format": ("", b"verbose_json"),
        "timestamp_granularities[]": ("", b"word"),
        "clip_timestamps": ("", b"0,1"),
    })

    status, payload = _post(server, path="/v1/audio/transcriptions", body=body,
                            content_type=ctype)

    assert status == 200, payload
    answer = json.loads(payload)
    segment = answer["segments"][0]
    assert segment["avg_logprob"] == -0.3
    assert segment["no_speech_prob"] == 0.05
    assert segment["compression_ratio"] == 1.2
    assert segment["temperature"] == 0.0
    assert answer["words"] == [{"word": " hello", "start": 0.0, "end": 0.5,
                                "probability": 0.75}]
    assert engine.calls[0]["word_timestamps"] is True
    assert engine.calls[0]["clip_timestamps"] == "0,1"
    # No prompt in the request: the engine keeps the configured preset.
    assert engine.calls[0]["initial_prompt"] is None


# -- card-354 audit regressions: F36, F37, F38, F39, F40, F41, F43, F45 ----


def _spy_rfile(monkeypatch, block_first_read=False):
    """Replace handler rfile with a recording (optionally blocking) wrapper.

    Returns (sizes, in_read, release): every read(size) the server handlers
    issue is recorded; with block_first_read the first positive read waits on
    release so a test can walk a second request into the open window.
    """
    import socketserver

    sizes = []
    in_read = threading.Event()
    release = threading.Event()
    seen = {"blocked": False}
    # BaseHTTPRequestHandler is a StreamRequestHandler: that is the setup
    # that builds self.rfile, not the one on BaseRequestHandler.
    real_setup = socketserver.StreamRequestHandler.setup

    class _Reader:
        def __init__(self, fp):
            self._fp = fp

        def read(self, size=-1):
            sizes.append(size if size is not None else -1)
            if block_first_read and size and not seen["blocked"]:
                seen["blocked"] = True
                in_read.set()
                release.wait(5)
            return self._fp.read(size)

        def __getattr__(self, name):
            return getattr(self._fp, name)

    def setup(self):
        real_setup(self)
        self.rfile = _Reader(self.rfile)

    monkeypatch.setattr(socketserver.StreamRequestHandler, "setup", setup)
    return sizes, in_read, release


def test_v1_streams_the_upload_in_bounded_reads(server, service, tmp_path,
                                                monkeypatch):
    # F36: the file endpoints must move the body to disk in chunks and check
    # the declared limit first, never allocating the whole body at once.
    import asr
    import vibeforma.http_api as http_api

    monkeypatch.setattr(asr, "decode_audio_file",
                        lambda *_args, **_kwargs: (object(), 1.0))
    service.asr = VerboseASR()
    service.file_jobs = object()
    body, ctype = _multipart({"file": ("clip.wav", b"R" * (300 * 1024))})
    assert len(body) > http_api.HTTP_BODY_CHUNK
    sizes, _in_read, _release = _spy_rfile(monkeypatch)

    status, payload = _post(server, path="/v1/audio/transcriptions",
                            body=body, content_type=ctype)

    assert status == 200, payload
    assert sizes, "the handler never read the body"
    assert max(sizes) <= http_api.HTTP_BODY_CHUNK
    # the handler deletes the body file in finally, after the reply
    deadline = time.time() + 2
    while list(tmp_path.glob("_http_body_*")) and time.time() < deadline:
        time.sleep(0.02)
    assert list(tmp_path.glob("_http_body_*")) == []


def test_cancelled_job_upload_copy_is_removed(server, service):
    # F37: a multipart job cancelled over DELETE never reaches the worker, so
    # the cancel path itself must delete the copy like success and error do.
    queue = FakeQueue()
    service.file_jobs = queue
    body, ctype = _multipart({"file": ("clip.wav", b"RIFF")})

    status, payload = _post(server, path="/jobs", body=body,
                            content_type=ctype)
    assert status == 202, payload
    source = queue.submitted["source"]
    assert queue.submitted["temporary"] is True
    assert os.path.exists(source)

    status, payload = _delete(server, path="/jobs/job-1")
    assert status == 200, payload
    assert queue.job.state == "cancelled"
    deadline = time.time() + 2
    while os.path.exists(source) and time.time() < deadline:
        time.sleep(0.02)
    assert not os.path.exists(source)


def test_jobs_rejects_json_that_is_not_an_object(server, service):
    # F38: valid JSON that is not an object must answer 400, not raise an
    # AttributeError out of the handler and drop the connection.
    service.file_jobs = FakeQueue()

    for raw in (b"[]", b"[1,2]", b"42", b"\"x\"", b"null"):
        status, payload = _post(server, path="/jobs", body=raw,
                                content_type="application/json")
        assert status == 400, (raw, status, payload)
        assert json.loads(payload)["ok"] is False


def test_delete_without_a_job_id_answers_404(server, service):
    # F39: /jobs/ names no job; DELETE must check the part count and answer
    # 404 before indexing, exactly like _get_job does.
    service.file_jobs = FakeQueue()

    status, _ = _delete(server, path="/jobs/")

    assert status == 404


def test_jobs_answers_json_when_the_copy_cannot_be_created(server, service,
                                                           monkeypatch):
    # F40: mkstemp for the job copy sits in the same error boundary as /v1:
    # an OSError answers a JSON error instead of killing the request thread.
    import tempfile

    service.file_jobs = FakeQueue()
    real_mkstemp = tempfile.mkstemp

    def failing_mkstemp(**kwargs):
        if str(kwargs.get("prefix", "")).startswith("_file_job_"):
            raise OSError(28, "No space left on device")
        return real_mkstemp(**kwargs)

    monkeypatch.setattr(tempfile, "mkstemp", failing_mkstemp)
    body, ctype = _multipart({"file": ("clip.wav", b"RIFF")})

    status, payload = _post(server, path="/jobs", body=body,
                            content_type=ctype)

    assert status == 500, (status, payload)
    assert json.loads(payload)["ok"] is False


def test_jobs_removes_a_half_written_copy_and_answers_json(server, service,
                                                           tmp_path,
                                                           monkeypatch):
    # F40: a failing write of the copy answers a JSON error and removes the
    # half-written file; the descriptor of an already-opened stream must not
    # be closed twice.
    queue = FakeQueue()
    service.file_jobs = queue
    real_fdopen = os.fdopen

    class _Writer:
        def __init__(self, fp):
            self._fp = fp

        def write(self, payload):
            if payload.startswith(b"AUDIOBLOB"):
                raise OSError(28, "No space left on device")
            return self._fp.write(payload)

        def __enter__(self):
            self._fp.__enter__()
            return self

        def __exit__(self, *exc):
            return self._fp.__exit__(*exc)

    def fdopen_stub(fd, *args, **kwargs):
        return _Writer(real_fdopen(fd, *args, **kwargs))

    monkeypatch.setattr(os, "fdopen", fdopen_stub)
    body, ctype = _multipart({"file": ("clip.wav", b"AUDIOBLOB")})

    status, payload = _post(server, path="/jobs", body=body,
                            content_type=ctype)

    assert status == 500, (status, payload)
    assert json.loads(payload)["ok"] is False
    assert queue.submitted is None
    assert list(tmp_path.glob("_file_job_*")) == []
    assert list(tmp_path.glob("_http_body_*")) == []


def test_transcribe_claims_the_state_before_reading_the_body(server, service,
                                                             monkeypatch):
    # F41: the rate slot and the idle->processing transition are one guarded
    # step taken before the body is read, so a second request that arrives
    # while the first still reads must see the service busy, not join it.
    # The fake clock advances ten seconds per call: only the state gate can
    # answer 409 here, the rate window is always open.
    import itertools

    ticks = itertools.count(10)
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks))
    _sizes, in_read, release = _spy_rfile(monkeypatch, block_first_read=True)
    results = {}

    def call(key):
        results[key] = _post(server)

    first = threading.Thread(target=call, args=("first",))
    first.start()
    try:
        assert in_read.wait(5), "the handler never reached the body read"
        second = threading.Thread(target=call, args=("second",))
        second.start()
        second.join(8)
        assert not second.is_alive(), "the second request hung in the handler"
        release.set()
        first.join(8)
        assert not first.is_alive(), "the first request never resumed"
    finally:
        release.set()

    assert results["second"][0] == 409, results
    assert results["first"][0] == 200, results
    # the handler goes idle in finally, after the reply
    expected = [main.STATE_PROCESSING, main.STATE_IDLE]
    deadline = time.time() + 2
    while service.states != expected and time.time() < deadline:
        time.sleep(0.02)
    assert service.states == expected


def test_location_file_coerces_non_numeric_limits(tmp_path, monkeypatch):
    # F43: config.json is edited by hand, so a typo in a limit must not
    # raise out of publish_location and stop the service from starting.
    import vibeforma.http_api as http_api

    target = tmp_path / "VibeForma" / "location.json"
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))

    http_api.publish_location(None, port=8787, api="on", cfg={
        "file_max_mb": "lots", "file_max_s": "6h", "file_max_sync_s": "900s",
    })

    location = json.loads(target.read_text(encoding="utf-8"))
    assert location["max_file_mb"] == 4096
    assert location["max_file_s"] == 6 * 3600
    assert location["max_sync_s"] == 900


def test_non_ascii_token_answers_401(server):
    # F45: a header arrives decoded with surrogate escapes; compare_digest
    # refuses non-ASCII str, so both sides are compared as bytes and any
    # wrong token, ASCII or not, gets a real 401.
    status, _ = _get(server, token="wrong\u00ff")  # noqa: S106 - a test value
    assert status == 401

    port = server.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/health",
                     headers={"Authorization": "Bearer \u0080"})
        response = conn.getresponse()
        assert response.status == 401
        response.read()
    finally:
        conn.close()

    status, _ = _get(server)
    assert status == 200


# -- card-354 audit regressions: F42, F47 ---------------------------------


def _raw(httpd, method="GET", path="/health", host=None, origin=None,
         token=TOKEN, body=None, content_type="audio/wav"):
    """A request with a chosen Host: http.client sets the loopback Host by
    itself, while a rebinding browser names its own domain there instead."""
    port = httpd.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest(method, path, skip_host=host is not None,
                        skip_accept_encoding=True)
        if host is not None:
            conn.putheader("Host", host)
        if origin is not None:
            conn.putheader("Origin", origin)
        if token is not None:
            conn.putheader(main.HTTP_TOKEN_HEADER, token)
        if body is not None:
            conn.putheader("Content-Type", content_type)
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders()
        if body is not None:
            conn.send(body)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def test_foreign_host_is_rejected_before_auth(server, service):
    # F42: a DNS-rebinding page must not reach a handler even with the token.
    port = server.server_address[1]
    status, _ = _raw(server, "POST", "/transcribe",
                     host=f"rebound.example:{port}", body=b"RIFF")
    assert status == 403
    assert service.state == main.STATE_IDLE
    assert service.states == []

    status, _ = _raw(server, "GET", "/health", host="rebound.example")
    assert status == 403
    # the refusal comes before the auth branch: no token, still 403
    status, _ = _raw(server, "GET", "/health", host="rebound.example",
                     token=None)
    assert status == 403
    status, _ = _raw(server, "DELETE", "/jobs/job-1",
                     host="rebound.example")
    assert status == 403
    # a loopback name with a port other than the bound one is not this API
    status, _ = _raw(server, "GET", "/health", host="localhost:1")
    assert status == 403


def test_local_host_and_origin_pass(server):
    # F42: the same requests with a loopback Host keep the token as the only
    # barrier: right token answers, wrong token still answers 401.
    port = server.server_address[1]
    status, _ = _raw(server, "GET", "/health", host=f"127.0.0.1:{port}")
    assert status == 200
    status, _ = _raw(server, "GET", "/health", host=f"localhost:{port}",
                     origin=f"http://localhost:{port}")
    assert status == 200
    status, _ = _raw(server, "GET", "/health", host=f"127.0.0.1:{port}",
                     origin="http://localhost:3000")
    assert status == 200
    status, _ = _raw(server, "GET", "/health", host=f"127.0.0.1:{port}",
                     token="wrong")  # noqa: S106 - a test value
    assert status == 401


def test_foreign_origin_is_rejected(server):
    # F42: a browser always sends Origin; a non-loopback one marks the page.
    port = server.server_address[1]
    status, _ = _raw(server, "GET", "/health", host=f"127.0.0.1:{port}",
                     origin="http://rebound.example")
    assert status == 403
    status, _ = _raw(server, "GET", "/health", host=f"127.0.0.1:{port}",
                     origin="null")
    assert status == 403


def test_v1_verbose_json_ignores_case(server, service, monkeypatch):
    # F47: Verbose_JSON/VERBOSE_JSON are accepted and must answer the full
    # verbose schema, exactly like the lowercase value; plain json keeps the
    # short {"text": ...} shape.
    import asr
    monkeypatch.setattr(asr, "decode_audio_file",
                        lambda *_args, **_kwargs: (object(), 1.0))
    service.asr = VerboseASR()
    service.file_jobs = object()
    for value in (b"Verbose_JSON", b"VERBOSE_JSON", b" verbose_json "):
        body, ctype = _multipart({
            "file": ("clip.wav", b"RIFF"),
            "response_format": ("", value),
        })
        status, payload = _post(server, path="/v1/audio/transcriptions",
                                body=body, content_type=ctype)
        assert status == 200, payload
        answer = json.loads(payload)
        assert "segments" in answer and "words" in answer, value
        assert answer["words"][0]["probability"] == 0.75

    body, ctype = _multipart({
        "file": ("clip.wav", b"RIFF"),
        "response_format": ("", b"json"),
    })
    status, payload = _post(server, path="/v1/audio/transcriptions",
                            body=body, content_type=ctype)
    assert status == 200, payload
    assert set(json.loads(payload)) == {"text"}


# -- card-354 audit regressions: F85 --------------------------------------


def _crafted_wav(frames=4000, rate=100):
    """A tiny WAV whose header claims an insane rate (wave.open accepts it)."""
    import io

    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * frames)
    return out.getvalue()


@pytest.mark.parametrize("exc", [
    ValueError("unsupported WAV sample rate 100 Hz, expected 8000..384000 Hz"),
    RuntimeError("mono WAV required, channels=2"),
    wave.Error("file could not be opened for reading"),
])
def test_transcribe_unusable_wav_answers_400(server, service, tmp_path,
                                             monkeypatch, exc):
    # F85: a crafted WAV used to die as a generic 500 (a MemoryError after a
    # giant resample on a bigger file). The loader's refusal -- an insane
    # header rate caught before any allocation, the wrong channels or width,
    # an unreadable body -- is now a 400 naming the reason, the temp file is
    # removed, and the service returns to idle.
    import audio as stub

    def reject(_path):
        raise exc

    monkeypatch.setattr(stub, "load_wav_16k", reject)

    status, payload = _post(server, body=_crafted_wav())

    assert status == 400, payload
    answer = json.loads(payload)
    assert answer["ok"] is False
    assert "unusable WAV" in answer["error"]
    assert str(exc) in answer["error"]
    expected = [main.STATE_PROCESSING, main.STATE_IDLE]
    deadline = time.time() + 2
    while service.states != expected and time.time() < deadline:
        time.sleep(0.02)
    assert service.states == expected
    assert list(tmp_path.glob("_http_in_*")) == []


# -- card-354 audit regressions: F84 -----------------------------------------


def _ops_stub(cfg, pipe=None, http_server=None):
    """A SettingsOps with only the parts _apply_http_api reads."""
    import vibeforma.settings_ops as settings_ops

    ops = settings_ops.SettingsOps()
    ops.cfg = cfg
    ops.log = FakeLog()
    ops.tray = None
    ops.http_server = http_server
    ops.pipe = pipe
    return ops


def test_settings_api_off_publishes_pipe_and_cfg(tmp_path, monkeypatch):
    # F84: the off path rewrote location.json without the pipe and with the
    # default limits; a harness reading the file after a settings save must
    # see the live channel state, exactly as the startup publish does.
    import types

    import vibeforma.http_api as http_api

    target = tmp_path / "VibeForma" / "location.json"
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))
    ops = _ops_stub({"http_api": False, "http_port": 8787,
                     "file_max_mb": 128, "file_max_s": 7200,
                     "file_max_sync_s": 60},
                    pipe=types.SimpleNamespace(name="pipe-test"))

    ops._apply_http_api(False, 8787)

    location = json.loads(target.read_text(encoding="utf-8"))
    assert location["api"] == "off"
    assert location["file_mode"] is True
    assert location["pipe"]
    assert location["max_file_mb"] == 128
    assert location["max_file_s"] == 7200
    assert location["max_sync_s"] == 60


def test_settings_api_kept_publishes_the_bound_port(tmp_path, monkeypatch):
    # F84: the "already running, same port" branch published api="on" alone;
    # cfg and the live pipe must ride along, and an absent pipe still keeps
    # file_mode false with no pipe named.
    import types

    import vibeforma.http_api as http_api
    import vibeforma.settings_ops as settings_ops

    target = tmp_path / "VibeForma" / "location.json"
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))
    monkeypatch.setattr(settings_ops, "save", lambda cfg: None)
    server = types.SimpleNamespace(server_address=("127.0.0.1", 4321))
    ops = _ops_stub({"http_api": True, "http_port": 4321,
                     "file_max_mb": 512}, http_server=server)

    ops._apply_http_api(True, 4321)

    location = json.loads(target.read_text(encoding="utf-8"))
    assert location["api"] == "on"
    assert location["port"] == 4321
    assert location["file_mode"] is False
    assert "pipe" not in location
    assert location["max_file_mb"] == 512
    assert location["max_file_s"] == 6 * 3600


def test_settings_api_start_publishes_actual_port_and_mints_token(
        tmp_path, monkeypatch):
    # F84: the restart branch published without cfg. The real bound port is
    # the one reported, the limits come from the live config, the token is
    # minted for the listener - and never written into location.json.
    import types

    import vibeforma.http_api as http_api
    import vibeforma.settings_ops as settings_ops

    target = tmp_path / "VibeForma" / "location.json"
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))
    monkeypatch.setattr(settings_ops, "save", lambda cfg: None)
    seen = {}

    def fake_start(cfg, svc, log):
        seen["token"] = str(cfg.get("http_token") or "")
        return types.SimpleNamespace(server_address=("127.0.0.1", 51234))

    monkeypatch.setattr(settings_ops, "start_http_api", fake_start)
    ops = _ops_stub({"http_api": True, "http_port": 8787,
                     "file_max_mb": 256})

    ops._apply_http_api(False, 8787)

    location = json.loads(target.read_text(encoding="utf-8"))
    assert location["api"] == "on"
    assert location["port"] == 51234
    assert location["max_file_mb"] == 256
    assert location["file_mode"] is False
    assert seen["token"]
    assert ops.cfg["http_token"] == seen["token"]
    assert "http_token" not in location
    assert "token" not in location


# -- card-354 audit regressions: F65 -----------------------------------------


@pytest.fixture(scope="module")
def tk_root():
    if sys.platform != "win32":
        pytest.skip("settings_window uses Windows APIs")
    import tkinter

    try:
        root = tkinter.Tk()
    except tkinter.TclError:
        pytest.skip("no display for a live Tk widget test")
    root.withdraw()
    yield root
    root.destroy()


def _clear_root(root):
    for child in root.winfo_children():
        child.destroy()


def _system_tab_host(root, cfg):
    import tkinter
    import types

    import i18n
    import settings_window

    class Host(settings_window.SettingsWindow):
        def __init__(self):
            self.win = root
            self.cfg = cfg
            self.tr = lambda key, **kw: i18n.t(cfg, key, **kw)
            self._px = lambda value: int(round(value))
            self.rows = {}
            self._search_index = []
            self._frame_key = {}
            self.svc = types.SimpleNamespace(
                input_device_names=lambda: [],
                open_onboarding=lambda: None)
            frame = tkinter.Frame(root)
            self._frame_key[frame] = "system"
            frame.pack()
            self._build_system_tab(frame)

    return Host()


def test_ai_notes_hide_once_the_api_is_saved_on(tk_root):
    # F65: the off/no-key notes were built once and never followed Save;
    # turning the API on and minting the key must drop both, and turning
    # it off again must show the off note back.
    cfg = {"locale": "en", "http_api": False, "http_port": 8787}
    host = _system_tab_host(tk_root, cfg)
    try:
        assert host._ai_off_note.winfo_manager() == "grid"
        assert host._ai_no_key_note.winfo_manager() == "grid"
        cfg["http_api"] = True
        cfg["http_token"] = "minted-key-42"  # noqa: S105
        host._refresh_ai_block()
        assert host._ai_off_note.winfo_manager() == ""
        assert host._ai_no_key_note.winfo_manager() == ""
        cfg["http_api"] = False
        host._refresh_ai_block()
        assert host._ai_off_note.winfo_manager() == "grid"
    finally:
        _clear_root(tk_root)


def test_copy_ai_instruction_carries_the_minted_key(tk_root):
    # F65: the copyable instruction and the copied token were captured when
    # the tab was built, so after enabling the API the copy still said
    # "Key: -"; the text is now read live at copy time.
    cfg = {"locale": "en", "http_api": False, "http_port": 8787}
    host = _system_tab_host(tk_root, cfg)
    try:
        assert "Key: -" in host._ai_instruction()
        cfg["http_api"] = True
        cfg["http_token"] = "minted-key-42"  # noqa: S105
        assert "Key: minted-key-42" in host._ai_instruction()
        host._ai_copy_button.invoke()
        clipboard = tk_root.clipboard_get()
        assert "Key: minted-key-42" in clipboard
        assert "Key: -" not in clipboard
    finally:
        _clear_root(tk_root)


def test_ai_notes_follow_the_actual_bound_port(tk_root):
    # F65: a busy preferred port falls back to a free one; after Save the
    # port and endpoint notes must name the port the listener actually bound.
    import types

    cfg = {"locale": "en", "http_api": True, "http_port": 8787,
           "http_token": "already-here"}
    host = _system_tab_host(tk_root, cfg)
    try:
        assert "8787" in str(host._ai_http_note.cget("text"))
        host.svc.http_server = types.SimpleNamespace(
            server_address=("127.0.0.1", 51234))
        host._refresh_ai_block()
        assert "51234" in str(host._ai_http_note.cget("text"))
        assert "51234" in str(host._ai_endpoint_note.cget("text"))
    finally:
        _clear_root(tk_root)
