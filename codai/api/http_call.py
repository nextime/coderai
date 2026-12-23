# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""HTTP calls to a model server that another thread can cut.

A proxy backend talks to its server with ``requests``, which blocks. When the
client left, the thread doing the reading knew nothing about it: the server went
on generating to the end for nobody, and on a one-slot server the next request
waited behind that answer -- minutes on a big MoE model, over an hour on the
largest. A model server stops when its connection closes, so what was missing is
a way to close it from outside the blocked thread.

A flag looked at between two chunks is not enough: a server reading a long
prompt sends nothing for minutes, and before the response headers there is not
even a response object to close. What does interrupt a blocked read, in every
one of those phases, is ``shutdown()`` on the socket from another thread -- so
:class:`HttpCall` finds out which socket its call is using, and :meth:`abort`
shuts that down.

``requests.post`` and ``pod_http.post`` stay the call points. The socket is
learnt from the connection class urllib3 instantiates (its documented extension
point), which looks up the call running on the current thread and otherwise does
nothing: every request made outside an ``HttpCall`` behaves as before.
"""

import asyncio
import contextvars
import socket
import threading
import time
from typing import AsyncGenerator, Callable, Optional

import anyio
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool


class CallAborted(Exception):
    """WE cut this call. Not a failure of the server: never retried, never held
    against the pod or engine that was answering it."""


#: The HttpCall running on this thread, for the connection class below.
_running = threading.local()

#: Guards which call owns which connection. One lock for all of them: it is held
#: for a few assignments and one non-blocking syscall.
_lock = threading.Lock()


class _AbortableConnection:
    """Mixin for urllib3's connections: tells the running HttpCall its socket."""

    _call = None        # the HttpCall using this connection now
    _cut = False        # aborted: the socket is shut down and must not be reused

    def connect(self, *args, **kwargs):
        out = super().connect(*args, **kwargs)
        self._claim()
        return out

    def request(self, *args, **kwargs):
        # Here as well as in connect(): a kept-alive connection is not connected
        # again, and it still names the call that used it last.
        self._claim()
        return super().request(*args, **kwargs)

    def _claim(self):
        call = getattr(_running, "call", None)
        with _lock:
            if self._cut:
                # Cut in the moment between its answer ending and its call being
                # marked finished, so it reached the pool looking healthy.
                # Closing it makes http.client open a new one.
                self._cut = False
                self.close()
            self._call = call
            if call is None:
                return
            if not call.aborted:
                call._conn, call._sock = self, self.sock
                return
        raise CallAborted("the request was cancelled before it was sent")


def _install() -> None:
    for pool in (HTTPConnectionPool, HTTPSConnectionPool):
        cls = pool.ConnectionCls
        if not issubclass(cls, _AbortableConnection):
            pool.ConnectionCls = type("Abortable" + cls.__name__,
                                      (_AbortableConnection, cls), {})


_install()


class HttpCall:
    """One call to a model server: ``with HttpCall("name"): r = requests.post(...)``.

    Enter it on the thread that does the I/O; call :meth:`abort` from any other.
    An aborted call leaves the ``with`` block as :class:`CallAborted`, whatever
    the cut connection looked like from inside: a reset, a truncated body, or --
    from a server that ends its answer by closing -- a clean end of stream.
    """

    def __init__(self, label: str = ""):
        self.label = label or "model server"
        self.aborted = False
        self._finished = False
        self._conn = None
        self._sock = None
        self._started = time.monotonic()
        self._outer = None
        # Created in the caller's context, so this finds the scope of the request
        # even when the call itself then runs on a plain thread.
        self._scope = _SCOPE.get()
        if self._scope is not None:
            self._scope._add(self)

    def __enter__(self):
        if self.aborted:
            self.finish()
            raise CallAborted("the request was cancelled before it was sent")
        self._outer = getattr(_running, "call", None)
        _running.call = self
        return self

    def __exit__(self, exc_type, exc, tb):
        _running.call = self._outer
        self.finish()
        if self.aborted and not isinstance(exc, CallAborted):
            raise CallAborted("the request was cancelled") from None
        return False

    def finish(self) -> None:
        """The answer is complete: from here on there is nothing to cut."""
        with _lock:
            self._finished = True
            self._conn = self._sock = None
        if self._scope is not None:
            self._scope._discard(self)

    def abort(self) -> bool:
        """Cut the connection now. False when there was nothing left to cut."""
        with _lock:
            if self.aborted or self._finished:
                return False
            self.aborted = True
            conn, sock = self._conn, self._sock
            # Only while the connection is still OURS: a finished answer hands it
            # back to the pool, and the next request on it is somebody else's.
            if conn is not None and sock is not None and conn._call is self:
                conn._cut = True
                try:
                    # The plain socket's shutdown, also under TLS: SSLSocket's own
                    # drops the TLS state the blocked thread is reading with.
                    socket.socket.shutdown(sock, socket.SHUT_RDWR)
                except OSError:
                    pass                    # already closed by the other side
        print(f"[{self.label}] request cancelled after "
              f"{time.monotonic() - self._started:.1f}s; connection closed", flush=True)
        return True


class CallScope:
    """Every HttpCall made on behalf of one request, so they can be cut together.

    A non-streaming request makes its calls several layers below the coroutine
    that learns the client left. Carried in a context variable for the same
    reason as the per-call store in base.py: ``asyncio.to_thread`` copies it.
    """

    def __init__(self):
        self.aborted = False
        self._calls: set = set()

    def _add(self, call: HttpCall) -> None:
        with _lock:
            if self.aborted:
                call.aborted = True         # a retry, or a second pass: do not start
            else:
                self._calls.add(call)

    def _discard(self, call: HttpCall) -> None:
        with _lock:
            self._calls.discard(call)

    def abort(self) -> None:
        with _lock:
            self.aborted = True
            calls = list(self._calls)
        for call in calls:
            call.abort()


_SCOPE: contextvars.ContextVar = contextvars.ContextVar(
    "coderai_call_scope", default=None)


def new_call_scope() -> CallScope:
    """Open a scope for the calls this context makes from now on."""
    scope = CallScope()
    _SCOPE.set(scope)
    return scope


async def cancel_and_wait(task) -> None:
    """Cancel ``task`` and return once it has really ended.

    Shielded: this runs while the surrounding request is itself being cancelled,
    and what the task holds must be given back before the caller gives back the
    rest. A cancellation that arrives meanwhile is raised at the end.
    """
    if not task.done():
        task.cancel()
    interrupted = False
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                interrupted = True
    if not task.cancelled():
        task.exception()                    # nobody else will look at it
    if interrupted:
        raise asyncio.CancelledError()


async def run_abortable(func, /, *args, **kwargs):
    """``asyncio.to_thread`` for a generation: cancelling it cuts the HTTP calls
    ``func`` is making, and returns only when the thread is done.

    Waiting for the thread is what keeps the accounting right. The caller's
    ``finally`` frees the admission slot and the model instance; doing that while
    the thread still runs would let the model be unloaded under it. A proxied call
    ends at once; a model generating inside this process cannot be interrupted
    here and is waited for, exactly as it was before.
    """
    scope = CallScope()
    token = _SCOPE.set(scope)
    try:
        work = asyncio.ensure_future(asyncio.to_thread(func, *args, **kwargs))
    finally:
        _SCOPE.reset(token)
    # Not awaited directly: cancelling it would detach us from a thread that goes on.
    interrupted = None
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError as exc:
        interrupted = exc
    scope.abort()
    with anyio.CancelScope(shield=True):
        while not work.done():
            try:
                await asyncio.wait({work})
            except asyncio.CancelledError:
                pass
    if not work.cancelled():
        work.exception()                    # ours: retrieved, not reported
    raise interrupted


async def or_undo(acquire, undo: Callable):
    """Await ``acquire``, a blocking acquire running on a thread; if we are
    cancelled, still give back what it gets. The thread cannot be stopped, and a
    pod acquired for a client that left would otherwise count as busy -- and bill
    -- for ever."""
    work = asyncio.ensure_future(acquire)
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        def _give_back(done):
            if not done.cancelled() and done.exception() is None:
                undo(done.result())
        work.add_done_callback(_give_back)
        raise


async def stream_sse(post: Callable, check: Callable, on_line: Callable,
                     label: str = "") -> AsyncGenerator[str, None]:
    """Relay a server-sent-event answer from a blocking ``requests`` call.

    ``post()`` opens the streamed response and ``check(response)`` raises on a
    refusal. ``on_line(line, emit)`` parses one line on the reader thread, passes
    text on with ``emit(text)`` and returns True when the answer is complete.

    However this generator ends -- exhausted, closed, or cancelled while it waits
    -- the connection is closed and the reader thread with it.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    _SENTINEL = object()
    call = HttpCall(label)

    def _emit(item) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            pass                            # the loop is closed: nobody listens

    def _read() -> None:
        with post() as r:
            check(r)
            # Parse the SSE byte stream ourselves and split on the b"\n" byte.
            # requests' iter_lines(decode_unicode=True) decodes each network chunk
            # independently, so a multibyte UTF-8 char split across chunks gets
            # corrupted -- which breaks that event's JSON and silently drops the
            # token (mangled '—', truncated tails). b"\n" (0x0A) can never fall
            # inside a UTF-8 multibyte sequence, so splitting bytes first and
            # decoding whole lines is safe.
            buf = b""
            done = False
            for bchunk in r.iter_content(chunk_size=8192):
                if call.aborted:
                    return
                if not bchunk:
                    continue
                buf += bchunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    if on_line(raw.decode("utf-8", "replace").strip(), _emit):
                        done = True
                        break
                if done:
                    break
            # Flush any final line the stream left without a trailing newline.
            if not done and not call.aborted and buf.strip():
                on_line(buf.decode("utf-8", "replace").strip(), _emit)
            # Before the response closes: the socket is about to stop being ours.
            if not call.aborted:
                call.finish()

    def _worker() -> None:
        try:
            with call:
                _read()
        except CallAborted:
            pass
        except Exception as exc:  # surface to the consumer
            _emit(exc)
        finally:
            _emit(_SENTINEL)

    threading.Thread(target=_worker, daemon=True, name="model-stream").start()
    try:
        while True:
            item = await queue.get()
            if item is _SENTINEL:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        call.abort()                        # no-op once the answer is complete
