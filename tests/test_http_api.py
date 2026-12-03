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


class ChannelASR(FakeASR):
    """A Whisper stand-in that also answers the file route."""

    def __init__(self):
        self.calls = []

    def transcribe(self, _audio):
        self.calls.append("dictation")
        return "whisper"

    def transcribe_array(self, _audio, _duration, **_kwargs):
        from transcript import Segment
        self.calls.append("file")
        return [Segment(0.0, 1.0, "whisper")]


class FakeGigaAM:
    """The GigaAM surface the API builds and calls."""

    model_name = "gigaam/v4_rnnt"

    def __init__(self):
        self.calls = []
        self.loads = 0

    def load(self):
        self.loads += 1

    def transcribe(self, _audio, verbose=True, *, partial=False,
                   language=None):
        self.calls.append(language)
        return "gigaam"


class FakeService:
    def __init__(self):
        self.state = main.STATE_IDLE
        self.asr = FakeASR()
        self.states = []
        self.file_jobs = None
        self.dictation_asr = None
        # The named file-mode refusal: "" when the queue is
        # live, otherwise the reason a GigaAM-only install gives.
        self._file_mode_refusal = ""
        # The engine slots: the API acquires here the way the
        # real service does, so tests see the model each request named.
        self.engine_slot = {}
        self._engine_slot_model = {}
        self.built = []
        self.acquired = []

    def dictation_engine(self):
        return self.dictation_asr or self.asr

    def file_mode_refusal(self):
        if self.file_jobs is not None:
            return ""
        return self._file_mode_refusal

    def _set_state(self, state):
        self.state = state
        self.states.append(state)

    def slot_model(self, engine_id):
        return str(self._engine_slot_model.get(engine_id, ""))

    def acquire(self, engine_id, model_id):
        self.acquired.append((engine_id, model_id))
        held = self.engine_slot.get(engine_id)
        if (held is not None
                and self._engine_slot_model.get(engine_id) == model_id):
            return held
        if engine_id == "gigaam":
            active = self.dictation_asr
            if (active is not None and active is not self.asr
                    and str(getattr(active, "model_name", ""))
                    == "gigaam/" + model_id):
                engine = active
            else:
                engine = FakeGigaAM()
                engine.model_name = "gigaam/" + model_id
                engine.load()
                self.built.append(engine)
        else:
            engine = self.asr
        self.engine_slot[engine_id] = engine
        self._engine_slot_model[engine_id] = model_id
        return engine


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
        {"http_port": 0, "http_token": TOKEN, "model": "large-v3-turbo"},
        service, FakeLog())
    assert httpd is not None
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def gigaam_tools(monkeypatch, service):
    """Make GigaAM look present on disk; built engines are counted by the
    fake service's slots, one entry per loaded model."""
    import vibeforma.api_engines as api_engines
    monkeypatch.setattr(api_engines, "probe", lambda _engine: (True, ""))
    monkeypatch.setattr(api_engines, "weights_ready", lambda _model: True)
    return service.built


@pytest.fixture
def channel_server(tmp_path, monkeypatch, service, gigaam_tools):
    """A Russian server with GigaAM active and a file route ready."""
    httpd = _start_channel_server(tmp_path, monkeypatch, service, "v4_rnnt")
    assert httpd is not None
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def whisper_server(tmp_path, monkeypatch, service, gigaam_tools):
    """A Russian server with Whisper active: the language has no say."""
    httpd = _start_channel_server(tmp_path, monkeypatch, service, "v4_rnnt",
                                  engine="whisper")
    assert httpd is not None
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def multilingual_server(tmp_path, monkeypatch, service, gigaam_tools):
    """The same server with Multilingual-v2 as the configured checkpoint."""
    httpd = _start_channel_server(
        tmp_path, monkeypatch, service, "multilingual_v2_rnnt")
    assert httpd is not None
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def _start_channel_server(tmp_path, monkeypatch, service, gigaam_model,
                          whisper_model="large-v3-turbo", engine="gigaam"):
    import asr
    import vibeforma.http_api as http_api
    fake_audio = types.ModuleType("audio")
    fake_audio.load_wav_16k = lambda _path: object()
    monkeypatch.setitem(sys.modules, "audio", fake_audio)
    monkeypatch.setattr(main, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(http_api, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(http_api, "location_path",
                        lambda: str(tmp_path / "location.json"))
    monkeypatch.setattr(asr, "decode_audio_file",
                        lambda *_args, **_kwargs: (object(), 1.0))
    service.asr = ChannelASR()
    service.file_jobs = FakeQueue()
    cfg = {
        "http_port": 0,
        "http_token": TOKEN,
        "engine": engine,
        "language": "ru",
        "model": whisper_model,
        "gigaam_model": gigaam_model,
    }
    # Tests read the config back after requests to prove a connection never
    # moves the settings.
    service.cfg = cfg
    return main.start_http_api(cfg, service, FakeLog())


@pytest.fixture
def gigaam_only_server(tmp_path, monkeypatch):
    """A Russian GigaAM-only install: config engine=gigaam with an
    empty model, the checkpoint loaded into the dictation slot, no Whisper
    holder and a live file queue on the active engine.

    Returns (httpd, service); ``service.acquired`` records every engine the
    API reached for, so a test can prove the Whisper loader was never named.
    """
    import asr
    import vibeforma.api_engines as api_engines
    import vibeforma.http_api as http_api

    fake_audio = types.ModuleType("audio")
    fake_audio.load_wav_16k = lambda _path: object()
    monkeypatch.setitem(sys.modules, "audio", fake_audio)
    monkeypatch.setattr(main, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(http_api, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(http_api, "location_path",
                        lambda: str(tmp_path / "location.json"))
    monkeypatch.setattr(asr, "decode_audio_file",
                        lambda *_args, **_kwargs: (object(), 1.0))
    monkeypatch.setattr(api_engines, "probe", lambda _engine: (True, ""))
    monkeypatch.setattr(api_engines, "weights_ready", lambda _model: True)

    svc = FakeService()
    svc.asr = None                       # no Whisper holder exists
    engine = FakeGigaAM()
    engine.model_name = "gigaam/v4_rnnt"
    engine.load()
    svc.dictation_asr = engine           # GigaAM is what answers dictation
    svc.file_jobs = FakeQueue()          # the queue runs on the active engine
    svc._file_mode_refusal = ""
    cfg = {"http_port": 0, "http_token": TOKEN, "engine": "gigaam",
           "language": "ru", "model": "", "gigaam_model": "v4_rnnt"}
    svc.cfg = cfg
    httpd = main.start_http_api(cfg, svc, FakeLog())
    assert httpd is not None
    yield httpd, svc
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def whisper_less_server(tmp_path, monkeypatch):
    """An install whose config names Whisper with no model.

    Whisper is not installed, so the API must not promise it: the engine list
    carries the available GigaAM reference alone, while the active pair still
    names the config's own engine and its empty model.
    """
    import asr
    import vibeforma.api_engines as api_engines
    import vibeforma.http_api as http_api

    fake_audio = types.ModuleType("audio")
    fake_audio.load_wav_16k = lambda _path: object()
    monkeypatch.setitem(sys.modules, "audio", fake_audio)
    monkeypatch.setattr(main, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(http_api, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(http_api, "location_path",
                        lambda: str(tmp_path / "location.json"))
    monkeypatch.setattr(asr, "decode_audio_file",
                        lambda *_args, **_kwargs: (object(), 1.0))
    monkeypatch.setattr(api_engines, "probe", lambda _engine: (True, ""))
    monkeypatch.setattr(api_engines, "weights_ready", lambda _model: True)

    svc = FakeService()
    svc.asr = None
    engine = FakeGigaAM()
    engine.model_name = "gigaam/v4_rnnt"
    engine.load()
    svc.dictation_asr = engine
    svc.file_jobs = FakeQueue()
    svc._file_mode_refusal = ""
    cfg = {"http_port": 0, "http_token": TOKEN, "engine": "whisper",
           "language": "ru", "model": "", "gigaam_model": "v4_rnnt"}
    svc.cfg = cfg
    httpd = main.start_http_api(cfg, svc, FakeLog())
    assert httpd is not None
    yield httpd, svc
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


def test_api_engines_lists_available_engines(gigaam_tools):
    import vibeforma.api_engines as api_engines

    cfg = {"engine": "gigaam", "language": "ru", "model": "large-v3-turbo",
           "gigaam_model": "v4_rnnt"}

    assert api_engines.available(cfg) == ["whisper", "gigaam"]
    assert api_engines.active_pair(cfg) == ("gigaam", "v4_rnnt")
    entry = api_engines.engine_entry(cfg, "gigaam")
    assert entry["formats"] == ["json", "text"]
    assert entry["word_timestamps"] is False
    assert entry["default_model"] == "v4_rnnt"
    assert "base_path" not in entry and "base_url" not in entry
    assert api_engines.api_base_url(8787) == "http://127.0.0.1:8787/v1"


def test_api_engines_refuse_an_absent_gigaam(monkeypatch):
    import vibeforma.api_engines as api_engines

    monkeypatch.setattr(api_engines, "probe",
                        lambda _engine: (False, "engine.reason.gigaam_missing"))
    cfg = {"engine": "gigaam", "language": "ru", "model": "large-v3-turbo",
           "gigaam_model": "v4_rnnt"}

    assert api_engines.available(cfg) == ["whisper"]
    assert api_engines.active_pair(cfg) == ("gigaam", "v4_rnnt")
    with pytest.raises(api_engines.EngineRefusal) as caught:
        api_engines.ApiEngines(cfg, object(), FakeLog()).check()
    assert caught.value.status == 409
    assert caught.value.code == "engine_unavailable"
    assert caught.value.reason == "gigaam_not_installed"


def test_empty_gigaam_checkpoint_is_unavailable(monkeypatch):
    import vibeforma.api_engines as api_engines

    monkeypatch.setattr(api_engines, "probe", lambda _engine: (True, ""))
    monkeypatch.setattr(api_engines, "weights_ready", lambda _model: True)
    cfg = {"engine": "gigaam", "model": "large-v3-turbo", "gigaam_model": ""}

    assert api_engines.available(cfg) == ["whisper"]
    with pytest.raises(api_engines.EngineRefusal) as caught:
        api_engines.ApiEngines(cfg, object(), FakeLog()).check()
    assert caught.value.code == "engine_unavailable"
    assert caught.value.reason == "checkpoint_missing"


def test_location_publishes_one_entry_point(tmp_path, monkeypatch, gigaam_tools):
    import vibeforma.http_api as http_api

    target = tmp_path / "VibeForma" / "location.json"
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))
    http_api.publish_location(None, port=49321, api="on",
                              cfg={"language": "ru",
                                   "model": "large-v3-turbo",
                                   "gigaam_model": "v4_rnnt"})

    location = json.loads(target.read_text(encoding="utf-8"))
    assert [e["id"] for e in location["engines"]] == ["whisper", "gigaam"]
    assert location["base_url"] == "http://127.0.0.1:49321/v1"
    # The language is Russian, but the config names no engine: Whisper stays
    # active and GigaAM is a reference, not a request default.
    assert location["active_engine"] == "whisper"
    assert location["active_model"] == "large-v3-turbo"
    assert "default_engine" not in location
    gigaam = {e["id"]: e for e in location["engines"]}["gigaam"]
    assert gigaam["default_model"] == "v4_rnnt"
    assert "base_path" not in gigaam and "transcriptions_path" not in gigaam


def test_capabilities_names_the_active_pair(channel_server):
    status, body = _get(channel_server, "/capabilities")

    assert status == 200, body
    payload = json.loads(body)
    port = channel_server.server_address[1]
    assert payload["base_url"] == f"http://127.0.0.1:{port}/v1"
    assert payload["active_engine"] == "gigaam"
    assert payload["active_model"] == "v4_rnnt"
    entries = {e["id"]: e for e in payload["engines"]}
    assert set(entries) == {"whisper", "gigaam"}
    assert entries["gigaam"]["default_model"] == "v4_rnnt"
    assert "base_path" not in entries["gigaam"]
    assert "default_engine" not in payload


def test_location_gains_the_reference_after_a_lazy_build(channel_server,
                                                        tmp_path):
    body, ctype = _multipart({"file": ("a.wav", b"RIFF")})

    status, payload = _post(
        channel_server, path="/v1/audio/transcriptions",
        body=body, content_type=ctype)
    assert status == 200, payload

    location = json.loads((tmp_path / "location.json").read_text(
        encoding="utf-8"))
    assert location["api"] == "on"
    assert location["port"] == channel_server.server_address[1]
    assert location["active_engine"] == "gigaam"
    assert location["active_model"] == "v4_rnnt"
    assert location["base_url"] == (
        f"http://127.0.0.1:{channel_server.server_address[1]}/v1")
    assert [e["id"] for e in location["engines"]] == ["whisper", "gigaam"]


def test_v1_answers_with_the_active_gigaam(channel_server):
    body, ctype = _multipart({"file": ("a.wav", b"RIFF")})

    status, payload = _post(
        channel_server, path="/v1/audio/transcriptions",
        body=body, content_type=ctype)

    assert status == 200, payload
    assert json.loads(payload)["text"] == "gigaam"


def test_v1_answers_with_the_active_whisper(whisper_server):
    # The pinned language is Russian; the active engine is Whisper, and the
    # language no longer moves a request to GigaAM.
    body, ctype = _multipart({"file": ("a.wav", b"RIFF")})

    status, payload = _post(
        whisper_server, path="/v1/audio/transcriptions",
        body=body, content_type=ctype)

    assert status == 200, payload
    assert json.loads(payload)["text"] == "whisper"


def test_v1_model_field_is_refused_with_the_active_pair(channel_server,
                                                       service):
    body, ctype = _multipart({
        "file": ("a.wav", b"RIFF"),
        "model": ("", b"multilingual_v2_rnnt"),
    })

    status, payload = _post(channel_server, path="/v1/audio/transcriptions",
                            body=body, content_type=ctype)

    assert status == 400, payload
    error = json.loads(payload)
    assert error["code"] == "model_not_selectable"
    assert error["active_engine"] == "gigaam"
    assert error["active_model"] == "v4_rnnt"
    assert service.acquired == [] and service.built == []


def test_v1_engine_field_is_refused_with_the_active_pair(channel_server,
                                                        service):
    body, ctype = _multipart({
        "file": ("a.wav", b"RIFF"),
        "engine": ("", b"whisper"),
    })

    status, payload = _post(channel_server, path="/v1/audio/transcriptions",
                            body=body, content_type=ctype)

    assert status == 400, payload
    error = json.loads(payload)
    assert error["code"] == "engine_not_selectable"
    assert error["active_engine"] == "gigaam"
    assert error["active_model"] == "v4_rnnt"
    assert service.acquired == []


def test_retired_channel_paths_name_the_one_address(channel_server, service):
    body, ctype = _multipart({"file": ("a.wav", b"RIFF")})

    for path in ("/whisper/v1/audio/transcriptions",
                 "/gigaam/v1/audio/transcriptions",
                 "/whisper/transcribe", "/gigaam/transcribe"):
        status, payload = _post(channel_server, path=path, body=body,
                                content_type=ctype)
        assert status == 410, (path, payload)
        error = json.loads(payload)
        assert error["code"] == "api_retired"
        assert error["address"] == "/v1"
    assert service.acquired == []


def test_per_model_paths_are_refused(channel_server, service):
    body, ctype = _multipart({"file": ("a.wav", b"RIFF")})

    for path in ("/whisper/large-v3/v1/audio/transcriptions",
                 "/gigaam/v4_ctc/v1/audio/transcriptions"):
        status, payload = _post(channel_server, path=path, body=body,
                                content_type=ctype)
        assert status == 400, (path, payload)
        error = json.loads(payload)
        assert error["code"] == "model_not_selectable"
        assert error["active_engine"] == "gigaam"
        assert error["active_model"] == "v4_rnnt"
    assert service.acquired == []


def test_transcribe_query_fields_are_refused(channel_server, service):
    status, payload = _post(channel_server, path="/transcribe?engine=whisper")
    assert status == 400, payload
    assert json.loads(payload)["code"] == "engine_not_selectable"

    status, payload = _post(channel_server, path="/transcribe?model=v4_ctc")
    assert status == 400, payload
    assert json.loads(payload)["code"] == "model_not_selectable"
    # The refusal comes before the engine slot and before any recognition.
    assert service.acquired == []
    assert service.asr.calls == []


def test_the_answer_follows_the_active_engine_switch(channel_server, service):
    body, ctype = _multipart({"file": ("a.wav", b"RIFF")})

    status, payload = _post(channel_server, path="/v1/audio/transcriptions",
                            body=body, content_type=ctype)
    assert status == 200, payload
    assert json.loads(payload)["text"] == "gigaam"

    service.cfg["engine"] = "whisper"

    status, payload = _post(channel_server, path="/v1/audio/transcriptions",
                            body=body, content_type=ctype)
    assert status == 200, payload
    assert json.loads(payload)["text"] == "whisper"


def test_unavailable_gigaam_refuses_without_falling_back(
        channel_server, monkeypatch):
    import vibeforma.api_engines as api_engines
    monkeypatch.setattr(api_engines, "probe",
                        lambda _engine: (False, "engine.reason.gigaam_missing"))
    body, ctype = _multipart({"file": ("a.wav", b"RIFF")})

    status, payload = _post(
        channel_server, path="/v1/audio/transcriptions",
        body=body, content_type=ctype)

    assert status == 409, payload
    error = json.loads(payload)
    assert error["code"] == "engine_unavailable"
    assert error["engine"] == "gigaam"
    assert error["reason"] == "gigaam_not_installed"


# -- the checkpoint's own language set -------------------------------------

def test_multilingual_capabilities_list_21_languages(multilingual_server):
    from config import LANGS

    status, body = _get(multilingual_server, "/capabilities")

    assert status == 200, body
    payload = json.loads(body)
    entries = {entry["id"]: entry for entry in payload["engines"]}
    gigaam = entries["gigaam"]
    assert len(gigaam["languages"]) == 21
    assert "kk" in gigaam["languages"]
    assert "de" in gigaam["languages"]
    assert gigaam["model"] == "gigaam/multilingual_v2_rnnt"
    assert gigaam["default_model"] == "multilingual_v2_rnnt"
    # Whisper keeps its own menu, not the wider endonym table.
    assert entries["whisper"]["languages"] == list(LANGS)
    assert payload["active_engine"] == "gigaam"
    assert payload["active_model"] == "multilingual_v2_rnnt"


def test_multilingual_channel_accepts_kazakh(multilingual_server,
                                             gigaam_tools):
    body, ctype = _multipart({
        "file": ("a.wav", b"RIFF"),
        "language": ("", b"kk"),
    })

    status, payload = _post(
        multilingual_server, path="/v1/audio/transcriptions",
        body=body, content_type=ctype)

    assert status == 200, payload
    assert gigaam_tools[0].calls == ["kk"]


def test_multilingual_channel_accepts_german(multilingual_server,
                                             gigaam_tools):
    body, ctype = _multipart({
        "file": ("a.wav", b"RIFF"),
        "language": ("", b"de"),
    })

    status, payload = _post(
        multilingual_server, path="/v1/audio/transcriptions",
        body=body, content_type=ctype)

    assert status == 200, payload
    assert gigaam_tools[0].calls == ["de"]


def test_multilingual_language_on_a_v4_checkpoint_is_refused(channel_server):
    body, ctype = _multipart({
        "file": ("a.wav", b"RIFF"),
        "language": ("", b"kk"),
    })

    status, payload = _post(
        channel_server, path="/v1/audio/transcriptions",
        body=body, content_type=ctype)

    assert status == 400, payload
    error = json.loads(payload)
    assert error["code"] == "engine_language_unsupported"
    assert "v4_rnnt" in error["error"]
    assert "kk" in error["error"]


def test_multilingual_missing_tokenizer_refuses_without_building(
        monkeypatch, service):
    """A half-downloaded checkpoint is refused; the loader is never called."""
    import vibeforma.api_engines as api_engines
    monkeypatch.setattr(api_engines, "probe", lambda _engine: (True, ""))
    monkeypatch.setattr(api_engines, "weights_ready", lambda _model: False)
    built = []
    monkeypatch.setattr(api_engines, "build_gigaam",
                        lambda cfg, log: built.append(cfg))
    registry = api_engines.ApiEngines(
        {"engine": "gigaam", "gigaam_model": "multilingual_v2_rnnt"},
        service, FakeLog())

    with pytest.raises(api_engines.EngineRefusal) as caught:
        registry.check()

    assert caught.value.status == 409
    assert caught.value.code == "engine_unavailable"
    assert caught.value.reason == "weights_missing"
    assert built == []


def test_gigaam_refuses_timestamps_and_clip_but_ignores_prompt(
        channel_server):
    for extra, code in (
        ({"response_format": ("", b"srt")}, "engine_option_unsupported"),
        ({"word_timestamps": ("", b"true")}, "engine_option_unsupported"),
        ({"clip_timestamps": ("", b"0,1")}, "engine_option_unsupported"),
    ):
        body, ctype = _multipart({"file": ("a.wav", b"RIFF"), **extra})
        status, payload = _post(
            channel_server, path="/v1/audio/transcriptions",
            body=body, content_type=ctype)
        assert status == 400, (extra, payload)
        assert json.loads(payload)["code"] == code

    body, ctype = _multipart({
        "file": ("a.wav", b"RIFF"),
        "prompt": ("", b"names"),
        "temperature": ("", b"0.2"),
    })
    status, payload = _post(
        channel_server, path="/v1/audio/transcriptions",
        body=body, content_type=ctype)
    assert status == 200, payload


def test_gigaam_builds_once_and_serves_both_requests(channel_server,
                                                     gigaam_tools):
    body, ctype = _multipart({"file": ("a.wav", b"RIFF")})
    for _ in range(2):
        status, payload = _post(
            channel_server, path="/v1/audio/transcriptions",
            body=body, content_type=ctype)
        assert status == 200, payload

    assert len(gigaam_tools) == 1


def test_gigaam_reuses_the_dictation_engine(channel_server, gigaam_tools,
                                           service):
    engine = FakeGigaAM()
    service.dictation_asr = engine
    body, ctype = _multipart({"file": ("a.wav", b"RIFF")})

    status, payload = _post(
        channel_server, path="/v1/audio/transcriptions",
        body=body, content_type=ctype)

    assert status == 200, payload
    assert gigaam_tools == []
    assert engine.calls


def test_a_channel_prefix_never_opens_the_queue(channel_server, service):
    queue = FakeQueue()
    service.file_jobs = queue
    body, ctype = _multipart({"file": ("a.wav", b"RIFF")})

    status, payload = _post(channel_server, path="/jobs", body=body,
                            content_type=ctype)
    assert status == 202, payload

    # The channel prefix never opens the queue: /gigaam/jobs is not a route.
    status, payload = _post(channel_server, path="/gigaam/jobs", body=body,
                            content_type=ctype)
    assert status == 404, payload


def test_transcribe_refuses_an_absent_gigaam_without_whisper(
        channel_server, service, monkeypatch):
    import vibeforma.api_engines as api_engines
    monkeypatch.setattr(api_engines, "probe",
                        lambda _engine: (False, "engine.reason.gigaam_missing"))

    status, payload = _post(channel_server, path="/transcribe")

    assert status == 409, payload
    assert json.loads(payload)["code"] == "engine_unavailable"
    assert service.asr.calls == []


# -- one API: settings choose, a request never does ------------------------

def test_capabilities_lists_models_as_states(channel_server, monkeypatch):
    import vibeforma.api_engines as api_engines
    from config import LANGS

    monkeypatch.setattr(api_engines, "weights_ready",
                        lambda model: model == "v4_rnnt")
    monkeypatch.setattr(api_engines, "whisper_folder_ready",
                        lambda root, model: model == "large-v3-turbo")

    status, payload = _get(channel_server, "/capabilities")

    assert status == 200, payload
    body = json.loads(payload)
    entries = {e["id"]: e for e in body["engines"]}
    gigaam, whisper = entries["gigaam"], entries["whisper"]
    assert [m["id"] for m in gigaam["models"]] == [
        "v4_rnnt", "v4_ctc", "multilingual_v2_rnnt"]
    assert [m["id"] for m in whisper["models"]] == [
        "large-v3", "large-v3-turbo", "medium", "small"]
    assert gigaam["default_model"] == "v4_rnnt"
    assert whisper["default_model"] == "large-v3-turbo"
    for record in gigaam["models"] + whisper["models"]:
        assert {"id", "label", "state", "size_bytes", "size_gb",
                "languages", "formats"} <= set(record)
        assert record["state"] in ("installed", "absent")
    assert [m["state"] for m in gigaam["models"]] == [
        "installed", "absent", "absent"]
    assert [m["state"] for m in whisper["models"]] == [
        "absent", "installed", "absent", "absent"]
    gby = {m["id"]: m for m in gigaam["models"]}
    assert gby["v4_rnnt"]["languages"] == ["ru", "en"]
    assert len(gby["multilingual_v2_rnnt"]["languages"]) == 21
    assert gby["multilingual_v2_rnnt"]["size_bytes"] == 1574887968
    assert gby["v4_ctc"]["size_gb"] == 0.46
    assert gby["multilingual_v2_rnnt"]["size_gb"] == 1.57
    assert gby["v4_ctc"]["formats"] == ["json", "text"]
    wby = {m["id"]: m for m in whisper["models"]}
    assert wby["large-v3"]["size_gb"] == 3.1
    assert wby["large-v3-turbo"]["languages"] == list(LANGS)
    assert wby["small"]["formats"] == [
        "json", "text", "srt", "vtt", "verbose_json"]
    # The states are a reference; the request fields do not exist.
    assert body["active_engine"] == "gigaam"
    assert body["active_model"] == "v4_rnnt"


def test_capabilities_name_an_active_model_outside_the_catalog(tmp_path,
                                                               monkeypatch,
                                                               service):
    """An active local folder stays listed as the active model."""
    folder = tmp_path / "ct2-model"
    folder.mkdir()
    httpd = _start_channel_server(tmp_path, monkeypatch, service, "v4_rnnt",
                                  whisper_model=str(folder),
                                  engine="whisper")
    assert httpd is not None
    try:
        status, payload = _get(httpd, "/capabilities")
        assert status == 200, payload
        body = json.loads(payload)
        assert body["active_engine"] == "whisper"
        assert body["active_model"] == str(folder)
        entries = {e["id"]: e for e in body["engines"]}
        whisper = entries["whisper"]
        records = {m["id"]: m for m in whisper["models"]}
        assert str(folder) in records
        assert whisper["default_model"] == str(folder)
        assert records[str(folder)]["state"] == "installed"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_jobs_submit_the_active_engine_and_model(channel_server, service):
    queue = FakeQueue()
    service.file_jobs = queue
    body, ctype = _multipart({"file": ("clip.wav", b"RIFF")})

    status, payload = _post(channel_server, path="/jobs", body=body,
                            content_type=ctype)

    assert status == 202, payload
    assert queue.submitted["engine"] == "gigaam"
    assert queue.submitted["model"] == "v4_rnnt"
    created = json.loads(payload)
    assert created["engine"] == "gigaam"
    assert created["model"] == "v4_rnnt"

    status, payload = _get(channel_server, path="/jobs/job-1")
    assert status == 200, payload
    job = json.loads(payload)
    assert job["engine"] == "gigaam"
    assert job["model"] == "gigaam/v4_rnnt"


def test_jobs_model_field_is_refused(channel_server, service):
    queue = FakeQueue()
    service.file_jobs = queue
    body, ctype = _multipart({
        "file": ("clip.wav", b"RIFF"),
        "model": ("", b"v4_ctc"),
    })

    status, payload = _post(channel_server, path="/jobs", body=body,
                            content_type=ctype)

    assert status == 400, payload
    error = json.loads(payload)
    assert error["code"] == "model_not_selectable"
    assert error["active_engine"] == "gigaam"
    assert error["active_model"] == "v4_rnnt"
    assert queue.submitted is None


def test_jobs_engine_field_is_refused(channel_server, service):
    queue = FakeQueue()
    service.file_jobs = queue
    body, ctype = _multipart({
        "file": ("clip.wav", b"RIFF"),
        "engine": ("", b"whisper"),
    })

    status, payload = _post(channel_server, path="/jobs", body=body,
                            content_type=ctype)

    assert status == 400, payload
    error = json.loads(payload)
    assert error["code"] == "engine_not_selectable"
    assert error["active_engine"] == "gigaam"
    assert error["active_model"] == "v4_rnnt"
    assert queue.submitted is None


def test_jobs_json_fields_are_refused(server, service):
    queue = FakeQueue()
    service.file_jobs = queue

    status, payload = _post(server, path="/jobs",
                            body=json.dumps({"path": r"D:\audio\a.wav",
                                             "model": "medium"}).encode(),
                            content_type="application/json")

    assert status == 400, payload
    error = json.loads(payload)
    assert error["code"] == "model_not_selectable"
    assert error["active_engine"] == "whisper"
    assert error["active_model"] == "large-v3-turbo"
    assert queue.submitted is None


def test_jobs_on_the_active_whisper(channel_server, service):
    queue = FakeQueue()
    service.file_jobs = queue
    body, ctype = _multipart({"file": ("clip.wav", b"RIFF")})

    service.cfg["engine"] = "whisper"

    status, payload = _post(channel_server, path="/jobs", body=body,
                            content_type=ctype)

    assert status == 202, payload
    assert queue.submitted["engine"] == "whisper"
    assert queue.submitted["model"] == "large-v3-turbo"
    assert json.loads(payload)["engine"] == "whisper"


def test_location_json_names_the_active_pair(tmp_path, monkeypatch,
                                             gigaam_tools):
    import vibeforma.http_api as http_api

    target = tmp_path / "VibeForma" / "location.json"
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))
    http_api.publish_location(None, port=49321, api="on",
                              cfg={"engine": "gigaam", "language": "ru",
                                   "model": "large-v3-turbo",
                                   "gigaam_model": "v4_rnnt"})

    location = json.loads(target.read_text(encoding="utf-8"))
    assert location["base_url"] == "http://127.0.0.1:49321/v1"
    assert location["active_engine"] == "gigaam"
    assert location["active_model"] == "v4_rnnt"
    entries = {e["id"]: e for e in location["engines"]}
    assert [m["id"] for m in entries["gigaam"]["models"]] == [
        "v4_rnnt", "v4_ctc", "multilingual_v2_rnnt"]
    assert all("state" in m and "size_gb" in m and "languages" in m
               and "formats" in m for m in entries["gigaam"]["models"])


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
            language="", engine="", model="", engine_model="fake",
            duration=0.0, segments=[], outputs=[], prompt="",
            word_timestamps=None, clip_timestamps="", temporary=False,
            warnings=[], reason="", error=None)

    def stats(self):
        return {"jobs_running": 0, "jobs_queued": 0}

    def submit(self, source, **kwargs):
        self.submitted = {"source": source, **kwargs}
        self.job.source = source
        self.job.temporary = bool(kwargs.get("temporary", False))
        self.job.prompt = kwargs.get("prompt", "")
        self.job.word_timestamps = kwargs.get("word_timestamps")
        self.job.clip_timestamps = kwargs.get("clip_timestamps", "")
        # The real queue names the engine and model on the job.
        self.job.engine = str(kwargs.get("engine") or "")
        self.job.model = str(kwargs.get("model") or "")
        if self.job.engine == "gigaam":
            self.job.engine_model = "gigaam/" + self.job.model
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


# -- audit regressions: F36, F37, F38, F39, F40, F41, F43, F45 -------------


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


# -- audit regressions: F42, F47 ------------------------------------------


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


# -- audit regressions: F85 -----------------------------------------------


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


# -- audit regressions: F84 --------------------------------------------------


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


# -- audit regressions: F65 --------------------------------------------------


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


# -- a GigaAM-only install: the API speaks the truth without Whisper --------
# Config engine=gigaam with an empty Whisper model.
# /capabilities and location.json name the active pair and the GigaAM
# reference alone; /v1 answers with GigaAM; Whisper is never promised.

def test_gigaam_only_capabilities_lists_one_engine(gigaam_only_server):
    httpd, _svc = gigaam_only_server

    status, body = _get(httpd, "/capabilities")

    assert status == 200, body
    payload = json.loads(body)
    assert [e["id"] for e in payload["engines"]] == ["gigaam"]
    assert payload["active_engine"] == "gigaam"
    assert payload["active_model"] == "v4_rnnt"
    assert payload["model"] == "v4_rnnt"
    assert payload["file_mode"] is True
    # No Whisper model menu or Whisper-only options are promised.
    assert "models" not in payload
    assert "word_timestamps" not in payload


def test_gigaam_only_location_json_lists_gigaam_only(tmp_path, monkeypatch):
    import vibeforma.api_engines as api_engines
    import vibeforma.http_api as http_api

    monkeypatch.setattr(api_engines, "probe", lambda _engine: (True, ""))
    monkeypatch.setattr(api_engines, "weights_ready", lambda _model: True)
    target = tmp_path / "VibeForma" / "location.json"
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))

    http_api.publish_location(None, port=49321, api="on",
                              cfg={"language": "ru", "engine": "gigaam",
                                   "model": "", "gigaam_model": "v4_rnnt"})

    location = json.loads(target.read_text(encoding="utf-8"))
    assert [e["id"] for e in location["engines"]] == ["gigaam"]
    assert location["base_url"] == "http://127.0.0.1:49321/v1"
    assert location["active_engine"] == "gigaam"
    assert location["active_model"] == "v4_rnnt"


def test_gigaam_only_v1_answers_text(gigaam_only_server):
    httpd, svc = gigaam_only_server
    body, ctype = _multipart({"file": ("a.wav", b"RIFF"),
                              "response_format": ("", b"text")})

    status, payload = _post(httpd, path="/v1/audio/transcriptions",
                            body=body, content_type=ctype)

    assert status == 200, payload
    assert payload.decode("utf-8") == "gigaam"
    # the answer came from GigaAM, with Whisper never reached
    assert svc.acquired and svc.acquired[-1][0] == "gigaam"


def test_install_without_whisper_is_never_promised_whisper(
        whisper_less_server):
    httpd, svc = whisper_less_server

    status, body = _get(httpd, "/capabilities")
    assert status == 200, body
    payload = json.loads(body)
    assert payload["active_engine"] == "whisper"
    assert payload["active_model"] == ""
    assert [e["id"] for e in payload["engines"]] == ["gigaam"]
    assert "models" not in payload
    assert "word_timestamps" not in payload

    body, ctype = _multipart({"file": ("a.wav", b"RIFF")})
    status, payload = _post(httpd, path="/v1/audio/transcriptions",
                            body=body, content_type=ctype)

    assert status == 503, payload
    error = json.loads(payload)
    assert error["code"] == "engine_not_installed"
    assert error["reason"] == "whisper_not_installed"
    assert svc.acquired == []


def test_gigaam_only_health_names_the_active_model(gigaam_only_server):
    httpd, _svc = gigaam_only_server

    status, body = _get(httpd, "/health")

    assert status == 200, body
    health = json.loads(body)
    assert health["model"] == "v4_rnnt"
    assert health["model_loading"] is False
    assert health["file_mode"] is True


def test_gigaam_only_jobs_run_on_the_active_engine(gigaam_only_server):
    httpd, svc = gigaam_only_server
    queue = svc.file_jobs
    body, ctype = _multipart({"file": ("a.wav", b"RIFF")})

    status, payload = _post(httpd, path="/jobs", body=body,
                            content_type=ctype)

    assert status == 202, payload
    created = json.loads(payload)
    assert created["engine"] == "gigaam"
    assert created["model"] == "v4_rnnt"
    assert queue.submitted["engine"] == "gigaam"
    assert queue.submitted["model"] == "v4_rnnt"


# -- /jobs on the active engine --------------------------------------------

def test_jobs_active_gigaam_without_weights_is_409_without_loading(
        channel_server, service, monkeypatch):
    import vibeforma.api_engines as api_engines
    monkeypatch.setattr(api_engines, "weights_ready", lambda _model: False)
    queue = FakeQueue()
    service.file_jobs = queue
    body, ctype = _multipart({"file": ("clip.wav", b"RIFF")})

    status, payload = _post(channel_server, path="/jobs", body=body,
                            content_type=ctype)

    assert status == 409, payload
    error = json.loads(payload)
    assert error["code"] == "engine_unavailable"
    assert error["engine"] == "gigaam"
    assert error["reason"] == "weights_missing"
    # No job was made and no loader was reached: the transfer never starts.
    assert queue.submitted is None
    assert service.acquired == []


def test_jobs_whisper_file_still_names_its_engine(server, service):
    queue = FakeQueue()
    service.file_jobs = queue
    body, ctype = _multipart({"file": ("clip.wav", b"RIFF")})

    status, payload = _post(server, path="/jobs", body=body,
                            content_type=ctype)

    assert status == 202, payload
    assert json.loads(payload)["engine"] == "whisper"
    assert queue.submitted["engine"] == "whisper"
    assert queue.submitted["model"] == "large-v3-turbo"


# -- location arbitration: canonical vs sidecar -----------------------------

def _location_payload(install_dir, pid, port=49321):
    return {"schema": 2, "app": "vibeforma", "install_dir": install_dir,
            "pid": pid, "port": port, "updated": 0}


def test_live_owner_of_another_install_gets_a_sidecar(tmp_path, monkeypatch):
    # A dev copy starting beside a live installed copy must not steal the
    # pointer: the canonical file stays, and the dev copy writes its own
    # location.<pid>.json with the same schema.
    import vibeforma.http_api as http_api

    target = tmp_path / "VibeForma" / "location.json"
    target.parent.mkdir(parents=True)
    canonical = _location_payload(r"C:\VibeForma", 4242)
    target.write_text(json.dumps(canonical), encoding="utf-8")
    dev_dir = str(tmp_path / "dev")
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))
    monkeypatch.setattr(http_api, "INSTALL_DIR", dev_dir)
    monkeypatch.setattr(http_api, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(http_api, "_health_responds", lambda *_a, **_k: False)

    http_api.publish_location(None, port=49322, api="off")

    assert json.loads(target.read_text(encoding="utf-8")) == canonical
    sidecar = target.with_name(f"location.{os.getpid()}.json")
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["schema"] == 2
    assert payload["install_dir"] == dev_dir
    assert payload["pid"] == os.getpid()


def test_dead_owner_lets_a_new_instance_take_the_canonical_file(
        tmp_path, monkeypatch):
    # A stale canonical file (dead pid, unreachable /health) is taken over.
    import vibeforma.http_api as http_api

    target = tmp_path / "VibeForma" / "location.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(_location_payload(r"C:\VibeForma", 4242)),
                      encoding="utf-8")
    dev_dir = str(tmp_path / "dev")
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))
    monkeypatch.setattr(http_api, "INSTALL_DIR", dev_dir)
    monkeypatch.setattr(http_api, "_pid_alive", lambda _pid: False)
    monkeypatch.setattr(http_api, "_health_responds", lambda *_a, **_k: False)

    http_api.publish_location(None, port=49322, api="off")

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["install_dir"] == dev_dir
    assert payload["pid"] == os.getpid()
    assert not target.with_name(f"location.{os.getpid()}.json").exists()


def test_clean_exit_removes_own_sidecar_and_own_canonical(tmp_path,
                                                          monkeypatch):
    import vibeforma.http_api as http_api

    target = tmp_path / "VibeForma" / "location.json"
    target.parent.mkdir(parents=True)
    dev_dir = str(tmp_path / "dev")
    own = _location_payload(dev_dir, os.getpid())
    target.write_text(json.dumps(own), encoding="utf-8")
    sidecar = target.with_name(f"location.{os.getpid()}.json")
    sidecar.write_text(json.dumps(own), encoding="utf-8")
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))
    monkeypatch.setattr(http_api, "INSTALL_DIR", dev_dir)

    http_api.remove_location(None)

    assert not sidecar.exists()
    assert not target.exists()


def test_clean_exit_keeps_another_instances_canonical(tmp_path, monkeypatch):
    import vibeforma.http_api as http_api

    target = tmp_path / "VibeForma" / "location.json"
    target.parent.mkdir(parents=True)
    canonical = _location_payload(r"C:\VibeForma", 4242)
    target.write_text(json.dumps(canonical), encoding="utf-8")
    dev_dir = str(tmp_path / "dev")
    sidecar = target.with_name(f"location.{os.getpid()}.json")
    sidecar.write_text(json.dumps(_location_payload(dev_dir, os.getpid())),
                       encoding="utf-8")
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))
    monkeypatch.setattr(http_api, "INSTALL_DIR", dev_dir)

    http_api.remove_location(None)

    assert not sidecar.exists()
    assert json.loads(target.read_text(encoding="utf-8")) == canonical


def test_location_files_never_carry_a_token(tmp_path, monkeypatch):
    # The sidecar is additive, never a second place for a secret.
    import vibeforma.http_api as http_api

    target = tmp_path / "VibeForma" / "location.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(_location_payload(r"C:\VibeForma", 4242)),
                      encoding="utf-8")
    dev_dir = str(tmp_path / "dev")
    monkeypatch.setattr(http_api, "location_path", lambda: str(target))
    monkeypatch.setattr(http_api, "INSTALL_DIR", dev_dir)
    monkeypatch.setattr(http_api, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(http_api, "_health_responds", lambda *_a, **_k: False)
    secret = "super-secret-token"  # noqa: S105 - a test value

    http_api.publish_location(None, port=49322, api="off",
                              cfg={"http_token": secret, "language": "ru"})

    sidecar = target.with_name(f"location.{os.getpid()}.json")
    for path in (target, sidecar):
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        assert "http_token" not in data
        assert "token" not in data
        assert secret not in text
