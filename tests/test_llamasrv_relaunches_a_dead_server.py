"""A llama-server that dies after its load is started again on the next request.

zeiss, 2026-12-12: llamAmpere aborted on a request (GGML_ASSERT in its sparse-
attention indexer) and every later request to that model failed in 0.1 s with
"Connection refused": the backend kept the dead server's URL and nothing looked
at the process again.
"""
import codai.api.llamasrv_worker as worker
from codai.backends.llamasrv import LlamaSrvBackend
from codai.config import LlamAmpereConfig


class _Proc:
    def __init__(self, code):
        self.code = code

    def poll(self):
        return self.code


def _backend(key):
    b = LlamaSrvBackend.__new__(LlamaSrvBackend)
    b._cfg = LlamAmpereConfig()
    b._svc_key = key
    b._url, b._bearer = "http://127.0.0.1:39823", "old"
    b._launch = dict(model_file="/AI/q.gguf", ctx=524288, model_name="qwen4", mmproj=None)
    return b


def test_a_dead_server_is_started_again_the_way_it_was_loaded(monkeypatch):
    key = "llamampere::/AI/q.gguf"
    monkeypatch.setitem(worker._services, key, {"proc": _Proc(134)})
    calls = []

    def fake_ensure(cfg, **kw):
        calls.append(kw)
        worker._services[key] = {"proc": _Proc(None)}
        return "http://127.0.0.1:40000", "new"
    monkeypatch.setattr(worker, "ensure_service", fake_ensure)
    b = _backend(key)
    assert b._base() == "http://127.0.0.1:40000" and b._bearer == "new"
    assert calls == [b._launch]
    assert b._base() == "http://127.0.0.1:40000" and len(calls) == 1     # alive now: no second start


def test_a_running_server_is_left_alone(monkeypatch):
    key = "llamampere::/AI/r.gguf"
    monkeypatch.setitem(worker._services, key, {"proc": _Proc(None)})
    monkeypatch.setattr(worker, "ensure_service", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    assert _backend(key)._base() == "http://127.0.0.1:39823"


def test_the_exit_code_is_read_from_the_process_only():
    assert worker.service_exit_code("no-such-key") is None
