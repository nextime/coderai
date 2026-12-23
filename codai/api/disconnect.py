# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Noticing that the client of a request has left, and stopping its work.

A streamed answer finds out by itself: Starlette listens for the disconnect while
it sends. A handler that computes one answer and returns it does not -- nothing
reads the connection until the answer is ready, so the model finished it for
nobody. :func:`unless_client_left` does the listening for such a handler.

Not ``request.is_disconnected()``: behind a ``BaseHTTPMiddleware`` (the front and
the engine both have them) that poll never sees the disconnect, because the
middleware's ``receive`` cannot complete inside its already-cancelled scope.
"""

import asyncio
import inspect

import anyio
from fastapi import HTTPException
from starlette.responses import StreamingResponse

from codai.api.http_call import cancel_and_wait


class ClientGone(HTTPException):
    """The client disconnected; its work was stopped. 499 (nginx's "client closed
    request") for the logs: there is nobody left to read the answer."""

    def __init__(self):
        super().__init__(status_code=499, detail="client disconnected")


async def _left(receive) -> None:
    """Return when the client disconnects. Only for a request whose body has been
    read: before that, this would eat the body."""
    while True:
        if (await receive()).get("type") == "http.disconnect":
            return


async def unless_client_left(request, work):
    """Await the coroutine ``work``, unless the client of ``request`` leaves first:
    then ``work`` is cancelled, waited for, and :class:`ClientGone` raised.

    ``request`` None (an in-process caller) means there is nobody to watch. A
    client that is merely slow or silent is still connected and changes nothing.
    """
    receive = getattr(request, "receive", None)
    if receive is None:
        return await work
    task = asyncio.ensure_future(work)
    watch = asyncio.ensure_future(_left(receive))
    try:
        await asyncio.wait({task, watch}, return_when=asyncio.FIRST_COMPLETED)
        if not task.done() and (watch.cancelled() or watch.exception() is not None):
            await asyncio.wait({task})      # cannot tell: carry on as if connected
        if not task.done():
            await cancel_and_wait(task)
            # It may have finished in the same instant. A result can be something
            # that has to be given back (a queue slot, an open response), so it
            # goes to the caller, who meets the disconnect at the next step.
            if task.cancelled() or task.exception() is not None:
                raise ClientGone()
        return await task                   # done: its result, or its error
    except asyncio.CancelledError:
        await cancel_and_wait(task)
        raise
    finally:
        await cancel_and_wait(watch)


class ManagedStream(StreamingResponse):
    """A StreamingResponse that always closes its generator and calls ``on_close``.

    Starlette leaves a generator it stopped iterating to the garbage collector,
    and one that never got to run (the client left while the model was loading)
    has no ``finally`` to run at all -- what the handler acquired for it stayed
    acquired. ``on_close`` may be plain or async and runs exactly once.
    """

    def __init__(self, content, *args, on_close=None, **kwargs):
        super().__init__(content, *args, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    close = getattr(self.body_iterator, "aclose", None)
                    if close is not None:
                        await close()
                finally:
                    if self._on_close is not None:
                        out = self._on_close()
                        if inspect.isawaitable(out):
                            await out
