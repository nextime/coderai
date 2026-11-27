"""A stream cut off at max_tokens must say "length", with the remote's own usage.

opencode on strata (2026-11-27): the model wrote a file through a `write` tool
call, hit the client's max_tokens (8192) inside the call's arguments, and the
cut-off JSON was dropped as invalid. Strata had said finish_reason "length" with
completion_tokens 8192, but coderai answered "stop" with an ESTIMATED 1332: the
reader thread stored the usage where the caller could not see it, and the
manager never passed the remote's finish reason on. To the client the turn just
ended -- it looked like the request had been killed.
"""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from codai.backends.base import new_call_sink
from codai.backends.vllm import VllmBackend
from codai.models.manager import ModelManager

_CHUNKS = [
    {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]},
    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                                        "function": {"name": "write", "arguments": ""}}]},
                  "finish_reason": None}]},
    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {
        "arguments": '{"filePath": "/x/world.html", "content": "<html>'}}]}, "finish_reason": None}]},
    # strata's last chunk: its own reason and its own counts, on the same chunk
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
     "usage": {"prompt_tokens": 81933, "completion_tokens": 8192, "total_tokens": 90125}},
]


class _H(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for c in _CHUNKS:
            self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *a):
        pass


def _serve():
    srv = HTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _backend(port):
    b = VllmBackend.__new__(VllmBackend)
    VllmBackend.__init__(b, None)
    b._base = lambda: f"http://127.0.0.1:{port}"
    b._enter_request = b._exit_request = lambda: None
    b._chat_payload = lambda *a, **k: {"stream": True}
    return b


def _run(backend):
    async def go():
        new_call_sink()                       # what stream_chat_response does
        async for _ in backend.generate_chat_stream([{"role": "user", "content": "hi"}], max_tokens=8192):
            pass
        mgr = ModelManager.__new__(ModelManager)
        mgr.backend = backend
        return mgr.get_last_finish_reason(), mgr.get_last_usage(), mgr.get_last_tool_calls()
    return asyncio.run(go())


def test_the_streamed_usage_is_the_remotes():
    srv = _serve()
    try:
        _, usage, _ = _run(_backend(srv.server_port))
    finally:
        srv.shutdown()
    assert usage.get("completion_tokens") == 8192 and usage.get("prompt_tokens") == 81933


def test_the_manager_passes_the_remotes_finish_reason_on():
    srv = _serve()
    try:
        reason, _, calls = _run(_backend(srv.server_port))
    finally:
        srv.shutdown()
    assert reason == "length"
    assert calls and calls[0]["function"]["name"] == "write"


def test_the_reason_the_client_gets_is_length():
    from codai.api import text as T
    srv = _serve()
    try:
        b = _backend(srv.server_port)
        _run(b)
        mgr = ModelManager.__new__(ModelManager)
        mgr.backend = b
        # Outside the call's context too: the attribute fallback still holds it.
        assert T._finish_reason(mgr, 1332, 8192) == "length"
    finally:
        srv.shutdown()


def test_the_runpod_reader_hands_usage_to_the_calls_store_too():
    src = open(__import__("codai.backends.runpod", fromlist=["x"]).__file__).read()
    assert 'self._store_usage(obj["usage"], _sink)' in src
