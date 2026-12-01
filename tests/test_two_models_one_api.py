"""One pair, one API: the installer, the settings and HTTP read the same disk.

The assembly test of card-454. A pair of models (one Whisper, one GigaAM)
written by the wizard is what the settings mark, what /capabilities promises
and what the one API answers on the active model; deleting the checkpoint
that is not dictating frees its slot and leaves the other engine answering.
No network beyond loopback and no real weights: the files are written to a
temp models root, every engine is a stand-in, and the shared Hugging Face
cache points at the temp folder for the whole test.
"""
from __future__ import annotations

import http.client
import json
import types
from pathlib import Path

import main
import model_catalog
import model_files
import model_store
import pytest

import install_env
import install_steps

TOKEN = "test-token-123"  # noqa: S105 - a test value, not a secret
BOUNDARY = "----vibeforma-two-models"


class InstallerLog:
    """Collects the installer's log.write() lines."""

    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(text)


class FakeLog:
    """The service logger stub: accepts every level, writes nothing."""

    def debug(self, *_args):
        pass

    def info(self, *_args):
        pass

    def warning(self, *_args):
        pass

    def exception(self, *_args):
        pass


class ChannelASR:
    """A Whisper stand-in that answers the dictation and the file route."""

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

    def load(self):
        pass

    def transcribe(self, _audio, verbose=True, *, partial=False,
                   language=None):
        self.calls.append(language)
        return "gigaam"


class FakeQueue:
    """A job queue that records the contract; the refusals never reach it."""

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
        return self.job


class FakeService:
    """The service surface the HTTP API reads: slots, state and queue."""

    def __init__(self):
        self.state = main.STATE_IDLE
        self.asr = None
        self.dictation_asr = None
        self.file_jobs = None
        self._file_mode_refusal = ""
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


def _put_whisper(root, model_id):
    """One CT2 folder under the models root, as a completed download."""
    folder = Path(model_files.whisper_dir(str(root), model_id))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.bin").write_bytes(b"ct2")


def _put_gigaam(root, model_id):
    """The checkpoint and its tokenizers under the models root."""
    folder = Path(model_files.gigaam_root(str(root)))
    folder.mkdir(parents=True, exist_ok=True)
    for name in model_files.weight_files(model_id):
        (folder / name).write_bytes(b"weights")


def _ops_host(cfg):
    """The settings part of the service over the frozen config, no window."""
    import vibeforma.settings_ops as ops_module
    from vibeforma import STATE_IDLE

    host = object.__new__(ops_module.SettingsOps)
    host.cfg = cfg
    host.live = {}
    host.log = FakeLog()
    host.state = STATE_IDLE
    host.tray = None
    return host, ops_module


def _multipart(fields):
    body = b""
    for name, (filename, payload) in fields.items():
        body += f"--{BOUNDARY}\r\n".encode()
        if filename:
            body += (
                f'Content-Disposition: form-data; name="{name}"; '
                f'filename="{filename}"\r\n\r\n'
            ).encode()
        else:
            body += (
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            ).encode()
        body += payload + b"\r\n"
    body += f"--{BOUNDARY}--\r\n".encode()
    return body, f"multipart/form-data; boundary={BOUNDARY}"


def _get(httpd, path):
    port = httpd.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", path, headers={main.HTTP_TOKEN_HEADER: TOKEN})
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def _post(httpd, path, body=b"RIFF", content_type="audio/wav"):
    port = httpd.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {
        "Content-Type": content_type,
        "Content-Length": str(len(body)),
        main.HTTP_TOKEN_HEADER: TOKEN,
    }
    try:
        conn.request("POST", path, body=body, headers=headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def _json(payload):
    return json.loads(payload)


@pytest.mark.windows
def test_two_models_one_api(tmp_path, monkeypatch):
    target = tmp_path / "vf"
    root = target / "models"
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf-cache"))

    # 1. the pair lies on disk, in catalog order
    _put_whisper(root, "large-v3-turbo")
    _put_gigaam(root, "v4_rnnt")
    on_disk = [entry.id for entry in model_store.models_on_disk(str(root))]
    assert on_disk == ["large-v3-turbo", "v4_rnnt"]

    # 2. the wizard's pair becomes config.json; the same dict serves both
    #    surfaces from here on
    args = types.SimpleNamespace(models="large-v3-turbo,v4_rnnt", model="",
                                 input_device="Mic One")
    choice = install_env.models_from_args(args)
    assert choice is not None
    assert choice["models"] == ["large-v3-turbo", "v4_rnnt"]
    assert choice["model"] == "large-v3-turbo"
    assert choice["gigaam_model"] == "v4_rnnt"
    assert choice["input_device"] == "Mic One"
    install_steps.write_config(
        str(target), "large-v3-turbo", "cpu", "int8", "ru",
        InstallerLog(), gigaam_model="v4_rnnt", input_device="Mic One")
    written = json.loads((target / "config.json").read_text(encoding="utf-8"))
    assert written["model"] == "large-v3-turbo"
    assert written["gigaam_model"] == "v4_rnnt"
    assert written["input_device"] == "Mic One"
    assert written["language"] == "ru"
    assert "engine" not in written  # a Whisper model is the active engine
    cfg = written
    cfg.update({"engine": "gigaam", "http_port": 0, "http_token": TOKEN})

    # 3. the settings read exactly that pair, from the same disk
    import config
    import settings_window
    monkeypatch.setattr(config, "MODELS_DIR", str(root))
    monkeypatch.setattr(settings_window, "MODELS_DIR", str(root))
    view = types.SimpleNamespace(cfg=cfg)
    active_id = settings_window.SettingsWindow._engine_active_id
    assert active_id(view, "whisper") == "large-v3-turbo"
    assert active_id(view, "gigaam") == "v4_rnnt"
    host, ops_module = _ops_host(cfg)
    assert host.current_engine() == "gigaam"

    # 4. one loopback server over the same config and disk roots
    import asr
    import vibeforma.api_engines as api_engines
    import vibeforma.http_api as http_api
    monkeypatch.setattr(main, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(http_api, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(http_api, "location_path",
                        lambda: str(tmp_path / "location.json"))
    monkeypatch.setattr(asr, "decode_audio_file",
                        lambda *_args, **_kwargs: (object(), 1.0))
    monkeypatch.setattr(api_engines, "probe", lambda _engine: (True, ""))
    monkeypatch.setattr(
        api_engines, "weights_ready",
        lambda model: model_files.weights_ready(model, str(root)))
    service = FakeService()
    service.asr = ChannelASR()
    service.dictation_asr = FakeGigaAM()
    service.file_jobs = FakeQueue()
    httpd = main.start_http_api(cfg, service, FakeLog())
    assert httpd is not None
    try:
        file_body, file_type = _multipart({"file": ("a.wav", b"RIFF")})

        # 5. the GigaAM pair is what /capabilities names and /v1 answers
        status, payload = _get(httpd, "/capabilities")
        assert status == 200, payload
        body = _json(payload)
        assert body["active_engine"] == "gigaam"
        assert body["active_model"] == "v4_rnnt"
        assert body["base_url"] == (
            f"http://127.0.0.1:{httpd.server_address[1]}/v1")
        engines = {entry["id"]: entry for entry in body["engines"]}
        assert list(engines) == ["whisper", "gigaam"]
        assert engines["whisper"]["default_model"] == "large-v3-turbo"
        assert engines["gigaam"]["default_model"] == "v4_rnnt"
        whisper_models = {m["id"]: m for m in engines["whisper"]["models"]}
        assert whisper_models["large-v3-turbo"]["state"] == "installed"
        for model_id in ("large-v3", "medium", "small"):
            assert whisper_models[model_id]["state"] == "absent"
        gigaam_models = {m["id"]: m for m in engines["gigaam"]["models"]}
        assert gigaam_models["v4_rnnt"]["state"] == "installed"
        assert gigaam_models["v4_ctc"]["state"] == "absent"
        assert "word_timestamps" not in body  # Whisper is not dictating

        status, payload = _post(httpd, "/v1/audio/transcriptions",
                                body=file_body, content_type=file_type)
        assert status == 200, payload
        assert _json(payload)["text"] == "gigaam"

        # 6. the same server follows the engine switch: one API, the active
        #    model answers and only that engine is acquired
        cfg["engine"] = "whisper"
        status, payload = _get(httpd, "/capabilities")
        assert status == 200, payload
        body = _json(payload)
        assert body["active_engine"] == "whisper"
        assert body["active_model"] == "large-v3-turbo"
        assert {"word_timestamps", "prompt", "clip_timestamps", "formats",
                "models", "max_file_mb", "max_file_s",
                "max_sync_s"} <= set(body)
        status, payload = _post(httpd, "/v1/audio/transcriptions",
                                body=file_body, content_type=file_type)
        assert status == 200, payload
        assert _json(payload)["text"] == "whisper"
        assert service.acquired[-1] == ("whisper", "large-v3-turbo")

        # 7. deleting the checkpoint that is not dictating frees its slot and
        #    clears its config value; the settings, the API and the disk agree
        saved = []
        monkeypatch.setattr(ops_module, "save",
                            lambda value: saved.append(dict(value)))
        result = host.delete_model("v4_rnnt")
        assert result["ok"] is True, result
        assert result["code"] == ""
        assert result["freed"] > 0
        assert cfg["gigaam_model"] == ""
        assert saved and saved[-1]["gigaam_model"] == ""
        assert [entry.id for entry in model_store.models_on_disk(str(root))] == [
            "large-v3-turbo"]
        assert active_id(view, "gigaam") == ""
        assert active_id(view, "whisper") == "large-v3-turbo"

        status, payload = _get(httpd, "/capabilities")
        assert status == 200, payload
        body = _json(payload)
        assert body["active_engine"] == "whisper"
        assert body["active_model"] == "large-v3-turbo"
        assert [entry["id"] for entry in body["engines"]] == ["whisper"]
        status, payload = _post(httpd, "/v1/audio/transcriptions",
                                body=file_body, content_type=file_type)
        assert status == 200, payload
        assert _json(payload)["text"] == "whisper"

        # 8. the installer reads the same fact: the GigaAM slot is free, the
        #    Whisper slot still holds its one model
        v4_ctc = model_catalog.by_id("v4_ctc")
        medium = model_catalog.by_id("medium")
        assert v4_ctc is not None and medium is not None
        model_store.check_slot(v4_ctc, str(root))
        with pytest.raises(model_store.SlotTaken) as caught:
            model_store.check_slot(medium, str(root))
        assert caught.value.code == "slot_taken"
        assert caught.value.reason == "engine_has_model"
        assert caught.value.engine == "whisper"
        assert caught.value.occupant == "large-v3-turbo"

        # 9. a request never selects an engine or a model: every naming gets
        #    the active pair, and the slot and the queue are never reached
        service.acquired.clear()
        service.asr.calls.clear()
        for field, value, code in (
                ("model", "v4_ctc", "model_not_selectable"),
                ("engine", "gigaam", "engine_not_selectable")):
            body_bytes, content_type = _multipart({
                "file": ("a.wav", b"RIFF"),
                field: ("", value.encode()),
            })
            status, payload = _post(httpd, "/v1/audio/transcriptions",
                                    body=body_bytes,
                                    content_type=content_type)
            assert status == 400, (field, payload)
            error = _json(payload)
            assert error["code"] == code
            assert error["active_engine"] == "whisper"
            assert error["active_model"] == "large-v3-turbo"

        queue = service.file_jobs
        body_bytes, content_type = _multipart({
            "file": ("clip.wav", b"RIFF"),
            "model": ("", b"medium"),
        })
        status, payload = _post(httpd, "/jobs", body=body_bytes,
                                content_type=content_type)
        assert status == 400, payload
        assert _json(payload)["code"] == "model_not_selectable"
        status, payload = _post(
            httpd, "/jobs",
            body=json.dumps({"path": "a.wav", "engine": "gigaam"}).encode(),
            content_type="application/json")
        assert status == 400, payload
        assert _json(payload)["code"] == "engine_not_selectable"
        assert queue.submitted is None

        for query, code in (("engine=whisper", "engine_not_selectable"),
                            ("model=v4_ctc", "model_not_selectable")):
            status, payload = _post(httpd, "/transcribe?" + query)
            assert status == 400, (query, payload)
            assert _json(payload)["code"] == code

        status, payload = _post(httpd, "/whisper/v1/audio/transcriptions",
                                body=file_body, content_type=file_type)
        assert status == 410, payload
        retired = _json(payload)
        assert retired["code"] == "api_retired"
        assert retired["address"] == "/v1"
        status, payload = _post(
            httpd, "/whisper/large-v3/v1/audio/transcriptions",
            body=file_body, content_type=file_type)
        assert status == 400, payload
        assert _json(payload)["code"] == "model_not_selectable"

        assert service.acquired == []
        assert service.asr.calls == []
        assert queue.submitted is None
    finally:
        httpd.shutdown()
        httpd.server_close()
