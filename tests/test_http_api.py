"""HTTP API guards: loopback, token, content type, size, rate, temp file."""
import http.client
import json
import os
import socket
import sys
import threading
import time
import types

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
