"""A cancelled or disconnected request stops the model server that is answering it.

It did not: the thread reading the server's answer was never told, so the server
generated to the end for nobody and the next request waited behind it -- minutes
on a big model, over an hour on the largest. A server stops when its connection
closes, so what is asserted here is that it SEES the connection close, in every
phase a request can be left in: before the response headers, in the silence of a
long prompt, and while tokens arrive.

Real sockets throughout. The model server is a thread with ONE slot, like a
llama-server started with `-np 1`; no model and no GPU.
"""
import asyncio
import contextlib
import json
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

#: "At once", with room for a loaded machine. The fake server would otherwise go
#: on for LONG seconds, so the two cannot be confused.
PROMPT = 3.0
LONG = 20.0


class ModelServer:
    """One slot. What it does is the text of the last message:

    ``headers``  silent before the response headers (a non-streamed answer)
    ``silent``   headers, then silence (a stream while the prompt is read)
    ``tokens``   a token every 10 ms
    ``halfbody`` headers and half of a JSON body, then silence
    anything else: a short, complete answer
    """

    def __init__(self, tls=None, protocol="HTTP/1.1"):
        self.started, self.cut, self.finished, self.connections = [], [], [], 0
        self.slot = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = protocol

            def log_message(self, *a):
                pass

            def setup(self):
                outer.connections += 1
                super().setup()

            def _gone(self):
                sock = self.connection
                if not select.select([sock], [], [], 0)[0]:
                    return False
                try:
                    if tls:
                        return socket.socket.recv(sock.dup_plain, 1, socket.MSG_PEEK) == b""
                    return sock.recv(1, socket.MSG_PEEK) == b""
                except OSError:
                    return True

            def _wait(self, seconds):
                """False as soon as the client is gone."""
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    if self._gone():
                        return False
                    time.sleep(0.01)
                return True

            def _chunk(self, data):
                if protocol == "HTTP/1.1":
                    data = b"%x\r\n%s\r\n" % (len(data), data)
                self.wfile.write(data)
                self.wfile.flush()

            def _token(self, text, finish=None):
                self._chunk(b"data: " + json.dumps({"choices": [
                    {"delta": {"content": text}, "finish_reason": finish}]}).encode() + b"\n\n")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                what = body["messages"][-1]["content"].split()[-1]
                with outer.slot:
                    outer.started.append(what)
                    try:
                        done = self._answer(what, body.get("stream"))
                    except OSError:
                        done = False
                    (outer.finished if done else outer.cut).append(what)
                if not done:
                    self.close_connection = True

            def _answer(self, what, stream):
                if what == "headers" and not self._wait(LONG):
                    return False
                if stream:
                    self.send_response(200)
                    self.send_header("content-type", "text/event-stream")
                    if protocol == "HTTP/1.1":
                        self.send_header("transfer-encoding", "chunked")
                    self.end_headers()
                    self.wfile.flush()
                    if what == "silent" and not self._wait(LONG):
                        return False
                    if what == "tokens":
                        for _ in range(int(LONG * 100)):
                            self._token("x ")
                            if not self._wait(0.01):
                                return False
                    for i in range(5):
                        self._token(f"t{i} ")
                    self._token("end", finish="stop")
                    # The relay closes at the finish reason; the rest may go nowhere.
                    with contextlib.suppress(OSError):
                        self._chunk(b"data: [DONE]\n\n")
                        if protocol == "HTTP/1.1":
                            self.wfile.write(b"0\r\n\r\n")
                    return True
                data = json.dumps({"choices": [{"message": {"content": "t0 end"},
                                                "finish_reason": "stop"}],
                                   "usage": {"prompt_tokens": 3, "completion_tokens": 2,
                                             "total_tokens": 5}}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                half = len(data) // 2
                self.wfile.write(data[:half])
                self.wfile.flush()
                if what == "halfbody" and not self._wait(LONG):
                    return False
                self.wfile.write(data[half:])
                self.wfile.flush()
                return True

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def finish_request(self, request, client_address):
                if tls:
                    # Kept to look at the raw TCP stream: TLS hides the FIN.
                    plain = request.dup()
                    request = tls.wrap_socket(request, server_side=True)
                    request.dup_plain = plain
                super().finish_request(request, client_address)

            def handle_error(self, *a):
                pass

        self.http = Server(("127.0.0.1", 0), Handler)
        self.port = self.http.server_port
        self.url = f"{'https' if tls else 'http'}://127.0.0.1:{self.port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def server():
    s = ModelServer()
    yield s
    s.close()


async def until(cond, seconds=PROMPT):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        await asyncio.sleep(0.01)
    return bool(cond())


def ask(what):
    return [{"role": "user", "content": what}]


def make_backend(kind, server, monkeypatch=None):
    """A real proxy backend pointed at the fake server; ``b.log`` counts what the
    pod path gives back."""
    if kind == "ds4":
        from codai.backends.ds4 import Ds4Backend as cls
    elif kind == "kt":
        from codai.backends.ktransformers import KtransformersBackend as cls
    elif kind == "runpod":
        from codai.backends.runpod import RunpodBackend as cls
    else:
        from codai.backends.vllm import VllmBackend as cls

    class B(cls):                       # its own in-flight counter
        _inflight = 0
        _inflight_lock = threading.Lock()
    b = B()
    b._url = server.url
    b.log = {"acquired": 0, "released": 0, "unreachable": 0}
    if kind == "runpod":
        def acquire():
            b.log["acquired"] += 1
            return server.url + "/v1", lambda: b.log.__setitem__(
                "released", b.log["released"] + 1), "tok"
        b._acquire_endpoint = acquire
        b._unreachable = lambda: b.log.__setitem__("unreachable", b.log["unreachable"] + 1)
    return b


def settled(b):
    return (b._inflight == 0 and b.log["acquired"] == b.log["released"]
            and b.log["unreachable"] == 0)


KINDS = ["vllm", "runpod", "ds4", "kt"]
STREAM_PHASES = ["headers", "silent", "tokens"]


# --------------------------------------------------------------- the backends #
@pytest.mark.parametrize("phase", STREAM_PHASES)
@pytest.mark.parametrize("kind", KINDS)
def test_a_cancelled_stream_closes_the_connection(kind, phase, server):
    b = make_backend(kind, server)
    threads = threading.active_count()

    async def main():
        async def consume():
            async for _ in b.generate_chat_stream(ask(phase)):
                pass
        task = asyncio.create_task(consume())
        assert await until(lambda: server.started == [phase])
        await asyncio.sleep(0.15)
        t0 = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await until(lambda: server.cut == [phase]), "the server was never told"
        assert time.monotonic() - t0 < PROMPT
        # the acquire ran on the loop's pool; everything else must be gone
        assert await until(lambda: not [t for t in threading.enumerate()
                                        if t.name == "model-stream"])
    asyncio.run(main())
    assert settled(b), (b._inflight, b.log)
    assert threading.active_count() <= threads + 1


@pytest.mark.parametrize("protocol", ["HTTP/1.0", "HTTP/1.1"])
def test_a_stream_left_between_two_chunks_is_cut_too(protocol):
    """A client that leaves while the generator is suspended at its yield: nothing
    raises inside it, it is only closed. HTTP/1.0 ends its answer by closing, so a
    cut there looks like a clean end and must still not be one."""
    server = ModelServer(protocol=protocol)
    b = make_backend("vllm", server)

    async def main():
        stream = b.generate_chat_stream(ask("tokens"))
        assert await stream.__anext__() == "x "
        await stream.aclose()
        assert b._inflight == 0
        assert await until(lambda: server.cut == ["tokens"])
    try:
        asyncio.run(main())
    finally:
        server.close()


def test_the_next_request_on_a_one_slot_server_starts_promptly(server):
    b = make_backend("vllm", server)

    async def main():
        async def consume(what):
            return "".join([c async for c in b.generate_chat_stream(ask(what))])
        first = asyncio.create_task(consume("silent"))
        assert await until(lambda: server.started == ["silent"])
        second = asyncio.create_task(consume("quick"))
        await asyncio.sleep(0.2)
        assert server.started == ["silent"], "one slot: the second one waits"
        t0 = time.monotonic()
        first.cancel()
        assert await asyncio.wait_for(second, PROMPT) == "t0 t1 t2 t3 t4 end"
        assert time.monotonic() - t0 < PROMPT
    asyncio.run(main())
    assert b._inflight == 0


@pytest.mark.parametrize("kind", KINDS)
def test_a_finished_answer_is_untouched(kind, server, capsys):
    b = make_backend(kind, server)

    async def main():
        text = ""
        async for c in b.generate_chat_stream(ask("quick")):
            text += c
            await asyncio.sleep(0.05)           # a slow reader is not a gone one
        assert text == "t0 t1 t2 t3 t4 end"
    asyncio.run(main())
    assert b.generate_chat(ask("quick")) == "t0 end"
    assert server.finished == ["quick", "quick"] and not server.cut
    assert settled(b)
    assert "cancelled" not in capsys.readouterr().out


def test_a_cut_call_is_one_log_line_without_its_text(server, capsys):
    b = make_backend("vllm", server)

    async def main():
        task = asyncio.create_task(anext(b.generate_chat_stream(ask("SECRET silent"))))
        assert await until(lambda: server.started)
        task.cancel()
        await asyncio.wait({task})
        await until(lambda: server.cut)
    asyncio.run(main())
    lines = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    assert len(lines) == 1 and "cancelled" in lines[0] and len(lines[0]) < 120
    assert "SECRET" not in lines[0]


@pytest.mark.parametrize("phase", ["headers", "halfbody"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_cancelled_blocking_call_is_cut_and_not_retried(kind, phase, server):
    from codai.api.http_call import run_abortable
    b = make_backend(kind, server)

    async def main():
        task = asyncio.create_task(run_abortable(b.generate_chat, ask(phase)))
        assert await until(lambda: server.started == [phase])
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), PROMPT)
        # It returns only once the thread is done, so the books are closed NOW.
        assert settled(b), (b._inflight, b.log)
        assert await until(lambda: server.cut == [phase])
        await asyncio.sleep(0.3)
        assert server.started == [phase], "a call we cut must not be sent again"
    asyncio.run(main())
    assert b.log["acquired"] == (1 if kind == "runpod" else 0)


def test_a_generation_that_cannot_be_cut_is_waited_for():
    """A model inside this process: its instance must stay held until it stops."""
    from codai.api.http_call import run_abortable
    ended = []

    def generate():
        time.sleep(0.5)
        ended.append(True)

    async def main():
        task = asyncio.create_task(run_abortable(generate))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ended
    asyncio.run(main())


def test_a_pod_acquired_for_a_client_that_left_is_given_back(server):
    b = make_backend("runpod", server)
    inner, gate = b._acquire_endpoint, threading.Event()
    b._acquire_endpoint = lambda: (gate.wait(5), inner())[1]

    async def main():
        task = asyncio.create_task(anext(b.generate_chat_stream(ask("quick"))))
        await asyncio.sleep(0.1)
        task.cancel()
        await asyncio.wait({task})
        gate.set()
        assert await until(lambda: b.log["acquired"] == 1 and b.log["released"] == 1)
    asyncio.run(main())
    assert settled(b) and not server.started


# ------------------------------------------------------------ kept-alive pools #
def test_a_cut_connection_never_goes_back_to_the_pool(tmp_path, monkeypatch):
    """Pods are reached over TLS on kept-alive connections. The one we cut must not
    serve another request, and cutting one call must not touch the connection its
    neighbour is using."""
    import ssl
    from codai.api import pod_http, pod_tls
    from codai.api.http_call import run_abortable
    monkeypatch.setattr(pod_tls, "tls_dir", lambda: str(tmp_path))
    monkeypatch.setattr(pod_http, "_session", None)
    leaf = pod_tls.issue_pod_cert("p")
    pem = tmp_path / "pod.pem"
    pem.write_text(leaf["cert"] + leaf["key"])
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(pem))
    server = ModelServer(tls=ctx)
    b = make_backend("runpod", server)

    async def main():
        ok = lambda: run_abortable(b.generate_chat, ask("quick"))
        assert await ok() == "t0 end" and await ok() == "t0 end"
        assert server.connections == 1, "the connection is kept alive"
        for blocked, streamed in (("headers", False), ("silent", True)):
            server.started.clear(), server.cut.clear()
            before = server.connections
            if streamed:
                async def consume():
                    async for _ in b.generate_chat_stream(ask(blocked)):
                        pass
                task = asyncio.create_task(consume())
            else:
                task = asyncio.create_task(run_abortable(b.generate_chat, ask(blocked)))
            assert await until(lambda: server.started == [blocked])
            assert server.connections == before, "it runs on the kept-alive one"
            other = asyncio.create_task(ok())           # queued on the one slot
            await asyncio.sleep(0.2)
            task.cancel()
            await asyncio.wait({task})
            assert await asyncio.wait_for(other, PROMPT) == "t0 end"
            assert await until(lambda: server.cut == [blocked])
            assert await ok() == "t0 end"
    try:
        asyncio.run(main())
    finally:
        server.close()
    assert settled(b)


def test_aborting_a_finished_call_leaves_its_connection_to_the_next_one(server):
    import requests
    from codai.api.http_call import HttpCall
    with requests.Session() as s:
        body = {"messages": ask("quick")}
        first = HttpCall("m")
        with first:
            assert s.post(server.url, json=body).ok
        assert first.abort() is False
        # The narrow case: released to the pool but not yet marked finished.
        late = HttpCall("m")
        with contextlib.suppress(Exception):
            with late:
                s.post(server.url, json=body)
                conns = server.connections
                assert late.abort() is True
        assert s.post(server.url, json=body).ok, "a shut-down connection was reused"
        assert server.connections == conns + 1


# --------------------------------------------- client -> front -> engine -> model #
class Books:
    """Stands in for the model manager: what was taken and what was given back."""

    def __init__(self, manager):
        self.manager, self.taken, self.given = manager, 0, 0
        self._model_ready_event = threading.Event()
        self._model_ready_event.set()
        self.cuda_context_poisoned = False

    def request_model(self, *a, **k):
        return {"model_key": "m"}

    def acquire_model_instance(self, key, session_key=None):
        self.taken += 1
        return 0, self.manager

    def release_model_instance(self, key, idx):
        self.given += 1

    def __getattr__(self, name):
        raise AttributeError(name)


@contextlib.contextmanager
def serve(app):
    import uvicorn
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="critical", lifespan="off"))
    t = threading.Thread(target=lambda: srv.run(sockets=[sock]), daemon=True)
    t.start()
    while not srv.started:
        time.sleep(0.01)
    try:
        yield sock.getsockname()[1]
    finally:
        srv.should_exit = srv.force_exit = True
        t.join(10)


class Stack:
    pass


@pytest.fixture
def stack(server, monkeypatch, tmp_path, request):
    """The real front and the real text routes, each behind the kind of middleware
    it has in production, over real connections."""
    from fastapi import FastAPI, Request
    from codai.api import admission, text
    from codai.api.log import log_requests
    from codai.config import Config
    from codai.frontproxy.app import FrontProxy
    from codai.frontproxy.registry import Engine
    from codai.models.manager import ModelManager

    st = Stack()
    st.server = server
    st.backend = make_backend("vllm", server)
    mm = ModelManager()
    mm.backend = st.backend
    st.books = Books(mm)
    monkeypatch.setattr(text, "multi_model_manager", st.books)
    st.slots = admission.Slots()
    st.slots.set_limit(1)
    monkeypatch.setattr(admission, "request_slots", st.slots)

    engine_app = FastAPI()
    engine_app.include_router(text.router)
    engine_app.middleware("http")(log_requests)

    @engine_app.middleware("http")
    async def _second(req, call_next):
        return await call_next(req)

    st.answers = []

    @engine_app.middleware("http")
    async def _status(req, call_next):
        r = await call_next(req)
        st.answers.append(r.status_code)
        return r

    (tmp_path / "models.json").write_text(json.dumps({"text_models": [
        {"id": "m", "path": "m", "backend": "llamampere", "max_instances": 1},
        {"id": "local", "path": "local", "max_instances": 1}]}))
    st.front = FrontProxy(Config(), config_dir=str(tmp_path))
    front_app = FastAPI()

    @front_app.middleware("http")
    async def _gate(req, call_next):
        return await call_next(req)

    @front_app.api_route("/{path:path}", methods=["GET", "POST"])
    async def _all(request: Request):
        return await st.front.proxy(request)

    with serve(engine_app) as eport, serve(front_app) as fport:
        st.engine = Engine(id=0, gpu=None, port=eport, name="e0", primary=True,
                           url=f"http://127.0.0.1:{eport}",
                           capabilities={"llamampere", "transformers"})
        st.engine.healthy = True
        st.front.registry.add(st.engine)
        st.eport, st.fport = eport, fport
        yield st


def send(port, what, stream=False, model="m", path="/v1/chat/completions"):
    """A client socket with its request sent; closing it is the client leaving."""
    msg = ({"prompt": what} if path == "/v1/completions" else {"messages": ask(what)})
    body = json.dumps({"model": model, "stream": stream, **msg}).encode()
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(f"POST {path} HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\n"
              f"content-length: {len(body)}\r\n\r\n".encode() + body)
    return s


def read_all(s, seconds=10):
    s.settimeout(seconds)
    data = b""
    while b"0\r\n\r\n" not in data and b'"usage"' not in data:
        got = s.recv(65536)
        if not got:
            break
        data += got
    s.close()
    return data


def balanced(st):
    return (st.books.taken == st.books.given and st.backend._inflight == 0
            and st.slots.active == 0 and st.slots.waiting == 0
            and st.engine.inflight == 0 and not st.front.reqqueue._active
            and not st.front.reqqueue._waiting)


@pytest.mark.parametrize("via", ["front", "engine"])
@pytest.mark.parametrize("stream,phase", [
    (True, "headers"), (True, "silent"), (True, "tokens"),
    (False, "headers"), (False, "halfbody")])
def test_a_client_that_leaves_stops_the_model(stack, via, stream, phase):
    st = stack
    port = st.fport if via == "front" else st.eport

    async def main():
        client = send(port, phase, stream)
        assert await until(lambda: st.server.started == [phase])
        waiting = send(port, "quick")                       # behind it, everywhere
        await asyncio.sleep(0.3)
        assert st.server.started == [phase]
        client.close()
        assert await until(lambda: st.server.cut == [phase]), "the model went on"
        answer = await asyncio.to_thread(read_all, waiting, PROMPT)
        assert b"200 OK" in answer and b"t0 end" in answer
        assert await until(lambda: balanced(st)), vars(st.books)
    asyncio.run(main())
    assert st.server.started == [phase, "quick"], "nothing was sent twice"
    assert st.books.taken == st.books.given == 2
    assert not [c for c in st.answers if c >= 500]


def test_a_client_that_leaves_while_queued_never_reaches_the_model(stack):
    st = stack

    async def main():
        first = send(st.fport, "silent", True)
        assert await until(lambda: st.server.started == ["silent"])
        queued = send(st.fport, "quick")
        assert await until(lambda: st.front.reqqueue.snapshot())
        queued.close()
        assert await until(lambda: not st.front.reqqueue.snapshot())
        first.close()
        assert await until(lambda: st.server.cut == ["silent"])
        assert await until(lambda: balanced(st))
        await asyncio.sleep(0.2)
    asyncio.run(main())
    assert st.server.started == ["silent"]


@pytest.mark.parametrize("stream", [True, False])
def test_a_client_that_only_waits_or_reads_slowly_is_served(stack, stream, monkeypatch):
    """Nothing sent or read for a while, on a connection that stays open."""
    st = stack
    monkeypatch.setitem(globals(), "LONG", 1.5)
    client = send(st.fport, "silent" if stream else "headers", stream)
    time.sleep(2.5)
    data = read_all(client)
    assert (b"end" in data) and not st.server.cut
    assert asyncio.run(until(lambda: balanced(st)))


def test_a_model_inside_the_engine_is_held_to_its_end(stack):
    """It cannot be interrupted: freeing its slot early would start the next model
    on top of it. The front keeps the request, as it always did."""
    st = stack
    client = send(st.fport, "headers", model="local")
    assert asyncio.run(until(lambda: st.server.started == ["headers"]))
    client.close()
    time.sleep(0.7)
    assert st.engine.inflight == 1 and st.front.reqqueue._active == {
        st.front._queue_key("local"): 1}
    assert not st.server.cut


@pytest.mark.parametrize("stream", [True, False])
def test_legacy_completions_stop_too(stack, stream):
    st = stack
    phase = "silent" if stream else "headers"

    async def main():
        client = send(st.fport, phase, stream, path="/v1/completions")
        assert await until(lambda: st.server.started == [phase])
        client.close()
        assert await until(lambda: st.server.cut == [phase])
        assert await until(lambda: balanced(st))
    asyncio.run(main())


def test_cancelling_from_the_tasks_page_does_not_wait_for_a_token(stack):
    from codai.tasks import task_registry
    st = stack

    async def main():
        client = send(st.eport, "silent", True)
        assert await until(lambda: st.server.started == ["silent"])
        tid = [t["id"] for t in task_registry.list()
               if t["status"] == "running" and t["model"] == "m"][-1]
        task_registry.cancel(tid)
        assert await until(lambda: st.server.cut == ["silent"])
        assert b"[DONE]" in await asyncio.to_thread(read_all, client, PROMPT)
        assert await until(lambda: balanced(st))
    asyncio.run(main())


def test_the_in_process_broker_bridge_is_not_taken_for_a_client_that_left(server, monkeypatch):
    from fastapi import FastAPI
    from codai.api import text
    from codai.broker.asgi_bridge import execute_internal_request
    from codai.models.manager import ModelManager
    mm = ModelManager()
    mm.backend = make_backend("vllm", server)
    books = Books(mm)
    monkeypatch.setattr(text, "multi_model_manager", books)
    app = FastAPI()
    app.include_router(text.router)
    for stream in (False, True):
        r = asyncio.run(execute_internal_request(
            app, method="POST", path="/v1/chat/completions",
            headers={"content-type": "application/json"},
            body=json.dumps({"model": "m", "messages": ask("quick"),
                             "stream": stream}).encode()))
        assert r["status_code"] == 200 and b"end" in r["body"]
    assert books.taken == books.given == 2 and not server.cut


# ------------------------------------------------------------------- the front #
def test_the_front_knows_the_same_http_backends_as_the_manager():
    from codai.frontproxy.app import _HTTP_BACKENDS
    from codai.models import manager as M
    in_process = {"colibri", "k3"}          # their own pipe, not HTTP
    assert _HTTP_BACKENDS == set(M._ENGINE_BACKENDS) - in_process
