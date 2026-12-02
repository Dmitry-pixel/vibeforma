"""MCP server: handshake, tools, loopback-only requests and job polling."""
from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from vibeforma import mcp_server

TOKEN = "test-token"  # noqa: S105 - a test value, not a secret


class StubService(BaseHTTPRequestHandler):
    """A loopback stand-in for the product's HTTP API."""

    posted: dict = {}

    def _send(self, code: int, body: str,
              content_type: str = "application/json") -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        return self.headers.get("X-VibeForma-Token") == TOKEN

    def do_GET(self) -> None:
        if not self._authorized():
            self._send(401, '{"ok": false}')
            return
        if self.path == "/capabilities":
            self._send(200, json.dumps(
                {"formats": ["txt"], "model": "test-model"}))
            return
        if self.path == "/jobs/j1":
            self._send(200, json.dumps({
                "id": "j1", "state": "done", "prompt": "names: Forma",
                "word_timestamps": True, "clip_timestamps": "2,5"}))
            return
        if self.path.startswith("/jobs/j1/result"):
            self._send(200, "hello world", "text/plain; charset=utf-8")
            return
        self._send(404, '{"ok": false}')

    def do_POST(self) -> None:
        if not self._authorized():
            self._send(401, '{"ok": false}')
            return
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        assert str(payload.get("path") or "").endswith("a.wav")
        StubService.posted = payload
        self._send(202, json.dumps({"job_id": "j1", "state": "queued"}))

    def log_message(self, fmt: str, *args: object) -> None:
        pass


@pytest.fixture
def stub():
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubService)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def service(stub):
    port = int(stub.server_address[1])
    return mcp_server.Service(f"http://127.0.0.1:{port}", TOKEN)


def _server(service):
    return mcp_server.McpServer(loader=lambda: service)


def test_initialize_reports_protocol_and_tools(service):
    response = _server(service).handle(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert response is not None
    result = response["result"]
    assert result["protocolVersion"] == mcp_server.PROTOCOL_VERSION
    assert result["serverInfo"]["name"] == "vibeforma"
    assert "tools" in result["capabilities"]


def test_tools_list_names_the_three_tools(service):
    response = _server(service).handle(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert response is not None
    names = {tool["name"] for tool in response["result"]["tools"]}
    assert names == {
        "vibeforma_capabilities",
        "vibeforma_transcribe_file",
        "vibeforma_job_status",
    }


def test_transcribe_tool_offers_the_engine_contract(service):
    response = _server(service).handle(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert response is not None
    tools = {tool["name"]: tool for tool in response["result"]["tools"]}
    properties = tools["vibeforma_transcribe_file"]["inputSchema"]["properties"]
    assert {"prompt", "word_timestamps", "clip_timestamps"} <= set(properties)


def test_transcribe_tool_sends_prompt_words_and_clip(service):
    StubService.posted = {}
    response = _server(service).handle({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {
            "name": "vibeforma_transcribe_file",
            "arguments": {"path": r"D:\audio\a.wav", "timeout_s": 5,
                          "prompt": "names: Forma", "word_timestamps": True,
                          "clip_timestamps": "2,5"},
        },
    })
    assert response is not None
    assert response["result"]["isError"] is False
    assert StubService.posted["prompt"] == "names: Forma"
    assert StubService.posted["word_timestamps"] is True
    assert StubService.posted["clip_timestamps"] == "2,5"


def test_job_status_reports_the_applied_contract(service):
    response = _server(service).handle({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "vibeforma_job_status",
                   "arguments": {"job_id": "j1"}},
    })
    assert response is not None
    payload = json.loads(response["result"]["content"][0]["text"])
    assert payload["prompt"] == "names: Forma"
    assert payload["word_timestamps"] is True
    assert payload["clip_timestamps"] == "2,5"


def test_capabilities_tool_returns_service_data(service):
    response = _server(service).handle({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "vibeforma_capabilities", "arguments": {}},
    })
    assert response is not None
    assert response["result"]["isError"] is False
    text = response["result"]["content"][0]["text"]
    assert "test-model" in text


def test_transcribe_tool_polls_and_returns_text(service):
    response = _server(service).handle({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {
            "name": "vibeforma_transcribe_file",
            "arguments": {"path": r"D:\audio\a.wav", "timeout_s": 5},
        },
    })
    assert response is not None
    assert response["result"]["isError"] is False
    payload = json.loads(response["result"]["content"][0]["text"])
    assert payload["text"] == "hello world"
    assert payload["job_id"] == "j1"


def test_unknown_tool_is_an_error_result(service):
    response = _server(service).handle({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "no_such_tool", "arguments": {}},
    })
    assert response is not None
    assert response["result"]["isError"] is True


def test_loopback_request_ignores_a_proxy_from_the_environment(
        service, monkeypatch):
    """The token must never travel to a proxy named by the environment."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)

    status, body = mcp_server.api_request(service, "GET", "/capabilities",
                                          timeout=5.0)

    assert status == 200
    assert json.loads(body)["model"] == "test-model"


def test_missing_path_is_an_error_result(service):
    response = _server(service).handle({
        "jsonrpc": "2.0", "id": 6, "method": "tools/call",
        "params": {"name": "vibeforma_transcribe_file", "arguments": {}},
    })
    assert response is not None
    assert response["result"]["isError"] is True


def test_wrong_token_is_an_error_result(service):
    wrong = mcp_server.Service(service.base_url, "wrong")
    response = _server(wrong).handle({
        "jsonrpc": "2.0", "id": 7, "method": "tools/call",
        "params": {"name": "vibeforma_capabilities", "arguments": {}},
    })
    assert response is not None
    assert response["result"]["isError"] is True


def test_notification_gets_no_response(service):
    assert _server(service).handle(
        {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_unknown_method_is_a_jsonrpc_error(service):
    response = _server(service).handle(
        {"jsonrpc": "2.0", "id": 8, "method": "resources/list"})
    assert response is not None
    assert response["error"]["code"] == -32601


@pytest.mark.parametrize("base_url", [
    "http://192.168.1.5:8787",
    "http://localhost:8787",
    "https://127.0.0.1:8787",
    "http://127.0.0.1:0",
])
def test_validated_url_refuses_anything_but_loopback(base_url):
    with pytest.raises(mcp_server.ServiceError):
        mcp_server.validated_url(
            mcp_server.Service(base_url, TOKEN), "/capabilities")


def test_validated_url_keeps_loopback():
    url = mcp_server.validated_url(
        mcp_server.Service("http://127.0.0.1:8787", TOKEN), "/capabilities")
    assert url == "http://127.0.0.1:8787/capabilities"


def test_serve_reads_lines_and_writes_responses(service):
    stdin = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        + "\n")
    stdout = io.StringIO()
    mcp_server.serve(stdin, stdout, _server(service))
    lines = [line for line in stdout.getvalue().splitlines() if line]
    assert len(lines) == 1
    assert json.loads(lines[0])["result"] == {}


def test_load_service_reads_location_and_token(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"http_token": TOKEN}), encoding="utf-8")
    location = tmp_path / "location.json"
    location.write_text(json.dumps({
        "api": "on", "port": 9999, "config": str(config),
    }), encoding="utf-8")
    service = mcp_server.load_service(str(location))
    assert service == mcp_server.Service("http://127.0.0.1:9999", TOKEN)


def test_load_service_refuses_api_off(tmp_path):
    location = tmp_path / "location.json"
    location.write_text(json.dumps({"api": "off", "port": 9999}),
                        encoding="utf-8")
    with pytest.raises(mcp_server.ServiceError):
        mcp_server.load_service(str(location))


SOURCE_WAV = r"D:\audio\a.wav"
SIDECAR_TXT = r"D:\audio\a.txt"


class SidecarService(StubService):
    """A service that keeps the file_jobs rule about output files.

    Requesting a format means a sidecar next to the source: an existing
    target fails the job unless the request carries force, which this API
    never reads. A real job hits that guard only after the whole file is
    transcribed; deciding it at submission is the same answer for the caller.
    """

    disk: dict[str, str] = {}
    jobs: dict[str, dict] = {}
    posted: dict = {}
    counter = 0

    def do_POST(self) -> None:
        if not self._authorized():
            self._send(401, '{"ok": false}')
            return
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        SidecarService.posted = payload
        SidecarService.counter += 1
        job_id = f"sidecar{SidecarService.counter}"
        job = {"state": "done", "error": ""}
        for fmt in payload.get("formats") or []:
            target = str(payload["path"]).rsplit(".", 1)[0] + "." + fmt
            if target in SidecarService.disk and not payload.get("force"):
                job = {"state": "error",
                       "error": f"{target} already exists; pass --force"}
                break
            SidecarService.disk[target] = "written"
        SidecarService.jobs[job_id] = job
        self._send(202, json.dumps({"job_id": job_id, "state": "queued"}))

    def do_GET(self) -> None:
        if not self._authorized():
            self._send(401, '{"ok": false}')
            return
        parts = [part for part in self.path.split("?")[0].split("/") if part]
        job = SidecarService.jobs.get(parts[1]) if parts[:1] == ["jobs"] else None
        if job is None:
            self._send(404, '{"ok": false}')
            return
        if parts[2:3] == ["result"]:
            if job["state"] != "done":
                self._send(409, '{"ok": false, "error": "job is not done"}')
                return
            self._send(200, "fresh text", "text/plain; charset=utf-8")
            return
        self._send(200, json.dumps(dict(job, id=parts[1])))


@pytest.fixture
def sidecar():
    """A running service whose source already has a .txt beside it."""
    SidecarService.disk = {SIDECAR_TXT: "an older transcript"}
    SidecarService.jobs = {}
    SidecarService.posted = {}
    SidecarService.counter = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), SidecarService)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(server.server_address[1])
        yield mcp_server.Service(f"http://127.0.0.1:{port}", TOKEN)
    finally:
        server.shutdown()
        server.server_close()


def _transcribe(service, **arguments):
    arguments.setdefault("path", SOURCE_WAV)
    arguments.setdefault("timeout_s", 5)
    response = _server(service).handle({
        "jsonrpc": "2.0", "id": 40, "method": "tools/call",
        "params": {"name": "vibeforma_transcribe_file",
                   "arguments": arguments},
    })
    assert response is not None
    return response["result"]


def test_transcribe_requests_no_output_file(sidecar):
    """The text comes from the job result, so no sidecar is asked for."""
    result = _transcribe(sidecar)
    assert result["isError"] is False
    payload = json.loads(result["content"][0]["text"])
    assert payload["text"] == "fresh text"
    assert SidecarService.posted["formats"] == []
    assert SidecarService.disk == {SIDECAR_TXT: "an older transcript"}


def test_retranscribing_a_file_with_an_existing_sidecar_survives(sidecar):
    for _ in range(2):
        result = _transcribe(sidecar)
        assert result["isError"] is False
        assert json.loads(result["content"][0]["text"])["text"] == "fresh text"
    assert SidecarService.disk == {SIDECAR_TXT: "an older transcript"}


def test_a_requested_sidecar_over_an_existing_one_ends_the_job(sidecar):
    """The guard the tool used to hit; it is why formats stays empty."""
    created = mcp_server.api_json(sidecar, "POST", "/jobs", {
        "path": SOURCE_WAV, "language": "", "formats": ["txt"]})
    status = mcp_server.tool_job_status(sidecar, created["job_id"])
    assert status["state"] == "error"
    assert "already exists" in status["error"]


def test_transcribe_documents_that_it_writes_no_file(service):
    response = _server(service).handle(
        {"jsonrpc": "2.0", "id": 41, "method": "tools/list"})
    assert response is not None
    tools = {tool["name"]: tool for tool in response["result"]["tools"]}
    tool = tools["vibeforma_transcribe_file"]
    assert "writes no file" in tool["description"]
    assert "writes no file" in (
        tool["inputSchema"]["properties"]["format"]["description"])


def test_transcribe_offers_no_arguments_the_service_ignores(service):
    """force and out exist in the queue, not in the HTTP API, so the tool
    must not promise them."""
    response = _server(service).handle(
        {"jsonrpc": "2.0", "id": 42, "method": "tools/list"})
    assert response is not None
    tools = {tool["name"]: tool for tool in response["result"]["tools"]}
    properties = tools["vibeforma_transcribe_file"]["inputSchema"]["properties"]
    assert not {"force", "out"} & set(properties)


# -- regression: /jobs on missing file -------------------------------------


def test_word_timestamps_coerces_like_the_http_api(service, monkeypatch):
    # F48: bool("false") used to switch word timestamps on against the
    # argument; the flag is now read like _json_bool in the HTTP API.
    seen: list[object] = []

    def fake_transcribe(svc, path, **kwargs):
        seen.append(kwargs.get("word_timestamps", "missing"))
        return {"ok": True}

    monkeypatch.setattr(mcp_server, "tool_transcribe", fake_transcribe)
    for value, expected in ((True, True), (False, False),
                            ("true", True), ("1", True), ("yes", True),
                            ("on", True), ("TRUE", True), (" false ", False),
                            ("false", False), ("0", False), ("no", False),
                            ("off", False)):
        response = _server(service).handle({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "vibeforma_transcribe_file",
                       "arguments": {"path": r"D:\audio\a.wav",
                                     "word_timestamps": value}},
        })
        assert response is not None
        assert response["result"]["isError"] is False
        assert seen[-1] is expected, value

    # an absent flag stays None: the engine default, not bool(None).
    response = _server(service).handle({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "vibeforma_transcribe_file",
                   "arguments": {"path": r"D:\audio\a.wav"}},
    })
    assert response is not None
    assert response["result"]["isError"] is False
    assert seen[-1] is None
