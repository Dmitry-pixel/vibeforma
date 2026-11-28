"""Connection facts: loopback endpoint, MCP launcher, masked token."""
import os
import time

import pytest
from vibeforma import connect


def test_endpoint_is_loopback():
    assert connect.endpoint(8787) == "http://127.0.0.1:8787"


def test_mcp_command_points_into_the_install_root():
    command = connect.mcp_command(r"D:\VibeForma")
    assert command.replace("\\", "/").endswith("VibeForma/mcp.cmd")


def test_mask_token_keeps_only_the_tail():
    assert connect.mask_token("abcdefgh") == "****efgh"
    assert connect.mask_token("abcd") == "****"
    assert connect.mask_token("") == ""


@pytest.mark.skipif(os.name != "nt", reason="named pipes are Windows-only")
def test_a_slow_client_still_gets_one_event_line_at_a_time():
    """F30: the pipe reader hands over one line, never the whole block.

    A byte-mode pipe keeps no record boundaries, so one ReadFile can return
    several event lines when the client lags behind. The reader used to give
    the block as it was: json.loads then failed on the second line and a
    working task came back to the caller as "Extra data" with exit code 1.
    """
    from vibeforma import pipe

    name = pipe.pipe_name() + "-lines-" + str(os.getpid())
    steps = [1, 2, 3, 4]
    events = []

    def handler(_request, send):
        for step in steps:
            send({"event": "progress", "step": step})
        return {"event": "done", "ok": True, "segments": len(steps)}

    def slow_client(message):
        # the server stays ahead of a receiver that is not draining fast
        time.sleep(0.2)
        events.append(message)

    server = pipe.PipeServer(handler, name=name)
    assert server.start() is True
    answer = None
    try:
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                answer = pipe.request({"command": "transcribe"}, name=name,
                                      on_event=slow_client)
                break
            except pipe.PipeUnavailable:
                time.sleep(0.02)
    finally:
        server.stop()

    assert answer is not None
    assert answer["event"] == "done" and answer["ok"] is True
    assert [event["step"] for event in events] == steps
