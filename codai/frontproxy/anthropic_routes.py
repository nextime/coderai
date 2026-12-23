# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""The Anthropic Messages endpoints on the front: ``POST /v1/messages`` and
``POST /v1/messages/count_tokens``.

A Messages request is translated (codai/anthropic_messages.py) into a
chat/completions body and handed IN-PROCESS to the front's own proxy as a
``POST /v1/chat/completions`` -- the same model resolution, per-model queue,
GPU swap gate, rate gate, keepalive, RunPod spillover and engines as any OpenAI
client gets, with no HTTP round trip to ourselves. The answer, streamed or not,
is translated back. The client's disconnect still reaches the proxy, so a
cancelled request stops the model exactly as it does on chat/completions.

Credentials are the gateway's own: ``x-api-key`` is accepted as the bearer
(the gate in app.py turns it into one before it checks), so every key that
works on chat/completions works here.
"""

from __future__ import annotations

import json
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from codai import anthropic_messages as A

#: Seconds without an event after which a ``ping`` is sent (a model that is
#: thinking streams reasoning, which this layer drops, so the client would
#: otherwise see nothing for minutes).
PING_IDLE_S = 10.0

#: How long count_tokens waits for the engine's tokenizer before estimating.
COUNT_TIMEOUT_S = 8.0


def _err(status: int, etype: str, message: str, rid: str,
         retry_after: Optional[str] = None) -> JSONResponse:
    headers = {"request-id": rid}
    if retry_after:
        headers["retry-after"] = str(retry_after)
    if status in (429, 529) or status >= 500:
        headers["x-should-retry"] = "true"
    return JSONResponse(A.error_body(etype, message, rid), status_code=status,
                        headers=headers)


def bearer_from_x_api_key(scope: dict) -> None:
    """Give a request that authenticates with ``x-api-key`` the same key as a
    bearer, so the one gate (and the engine behind it) checks one credential.

    Only when no Authorization header is present: a client sending both is
    judged on its bearer, as everywhere else.
    """
    hdrs = scope.get("headers") or []
    if any(k.lower() == b"authorization" for k, _ in hdrs):
        return
    for k, v in hdrs:
        if k.lower() == b"x-api-key" and v.strip():
            scope["headers"] = list(hdrs) + [(b"authorization", b"Bearer " + v.strip())]
            return


def _inner_request(request: Request, path: str, payload: bytes) -> Request:
    """A copy of ``request`` that is a POST of ``payload`` to ``path``.

    The body is served once from memory; after that, receive() is the client's
    own, so a disconnect is seen by whatever asks the inner request.
    """
    scope = dict(request.scope)
    scope["path"] = path
    scope["raw_path"] = path.encode("latin-1")
    scope["query_string"] = b""
    scope["method"] = "POST"
    bearer_from_x_api_key(scope)
    drop = {b"content-length", b"content-type", b"x-api-key", b"accept-encoding",
            b"transfer-encoding"}
    hdrs = [(k, v) for k, v in (scope.get("headers") or []) if k.lower() not in drop]
    hdrs += [(b"content-type", b"application/json"),
             (b"content-length", str(len(payload)).encode()),
             (b"accept-encoding", b"identity")]
    scope["headers"] = hdrs
    outer_receive = request.receive
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": payload, "more_body": False}
        return await outer_receive()

    return Request(scope, receive)


async def _known_model(front, request: Request, model: str) -> Optional[bool]:
    """True / False when the catalogue settles whether ``model`` exists here,
    None when it cannot be asked (then the request goes ahead and the engine
    decides, as on chat/completions)."""
    try:
        if front._model_info(model):
            return True
    except Exception:
        pass
    try:
        from codai.frontproxy.app import _DROP_REQ
        headers = dict(front._filter_headers(request.headers, _DROP_REQ))
        kind, val = await front.collect_models(headers)
    except Exception:
        return None
    if kind != "ok" or not isinstance(val, dict):
        return None
    data = val.get("data") or []
    if not data:
        return None
    want = model.strip().lower()
    short = want.split("/")[-1]
    for m in data:
        if not isinstance(m, dict):
            continue
        for k in ("id", "alias", "canonical_id"):
            v = m.get(k)
            if not isinstance(v, str) or not v:
                continue
            v = v.lower()
            if v == want or v.split("/")[-1] == short:
                return True
    return False


async def _drain(resp) -> bytes:
    """The whole body of a response the proxy returned, releasing what it holds."""
    try:
        if hasattr(resp, "body_iterator"):
            parts = []
            async for chunk in resp.body_iterator:
                parts.append(chunk.encode("utf-8") if isinstance(chunk, str) else chunk)
            return b"".join(parts)
        return bytes(getattr(resp, "body", b"") or b"")
    finally:
        await _release(resp)


async def _release(resp) -> None:
    """Do what sending ``resp`` would have done at its end: close its body
    generator, run its background task and a ManagedStream's ``on_close``.

    The proxy gives back queue slots, GPU gates and pods from those hooks, and
    here nobody sends its response but us, so we run them -- each once, and
    shielded, because this runs when the client has just left too.
    """
    import inspect
    import anyio
    with anyio.CancelScope(shield=True):
        it = getattr(resp, "body_iterator", None)
        close = getattr(it, "aclose", None)
        if close is not None:
            try:
                await close()
            except Exception:
                pass
        for attr in ("background", "_on_close"):
            hook = getattr(resp, attr, None)
            if hook is None:
                continue
            try:
                setattr(resp, attr, None)
                out = hook()
                if inspect.isawaitable(out):
                    await out
            except Exception:
                pass


def _is_sse(resp) -> bool:
    ct = (getattr(resp, "media_type", None) or "")
    try:
        ct = ct or resp.headers.get("content-type", "")
    except Exception:
        pass
    return "text/event-stream" in (ct or "").lower()


def _upstream_error(status: int, raw: bytes, rid: str, headers=None) -> JSONResponse:
    st, etype = A.map_status(status)
    msg = A.upstream_message(raw, default=f"upstream answered HTTP {status}")
    ra = None
    try:
        ra = (headers or {}).get("retry-after")
    except Exception:
        ra = None
    return _err(st, etype, msg, rid, retry_after=ra)


def _error_type_in(obj: dict) -> str:
    """The Anthropic error type for an error object an upstream streamed."""
    err = obj.get("error")
    code = None
    if isinstance(err, dict):
        code = err.get("code") or err.get("status")
    code = code or obj.get("status_code")
    try:
        return A.map_status(int(code))[1]
    except (TypeError, ValueError):
        return "api_error"


async def _translate_stream(resp, tr: A.StreamTranslator):
    """Anthropic events for the proxy's OpenAI SSE response.

    The upstream is read by a task of its own so that silence can be timed: a
    long prompt being processed, or a model thinking (reasoning is dropped
    here), sends the client nothing, and a ``ping`` every PING_IDLE_S keeps
    the connection from being taken for dead.
    """
    import asyncio
    import anyio
    dec = A.SSEDecoder()
    saw_done = False
    iterator = resp.body_iterator
    queue: asyncio.Queue = asyncio.Queue()
    end = object()

    async def _pump():
        try:
            async for chunk in iterator:
                await queue.put(chunk)
        except Exception as exc:          # a cancel is not reported, it is ours
            await queue.put(exc)
            return
        await queue.put(end)

    pump = asyncio.ensure_future(_pump())
    try:
        for e in tr.start():
            yield e
        while True:
            try:
                chunk = await asyncio.wait_for(queue.get(), timeout=PING_IDLE_S)
            except asyncio.TimeoutError:
                yield tr.ping()
                continue
            if chunk is end:
                break
            if isinstance(chunk, Exception):
                for e in tr.fail("api_error", f"the model server's stream failed: "
                                              f"{chunk!r}"):
                    yield e
                return
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8")
            out = []
            for kind, text in dec.feed(chunk):
                if kind == "comment":
                    out.append(tr.ping())          # the front's wait keepalive
                    continue
                if text.strip() == "[DONE]":
                    saw_done = True
                    continue
                try:
                    obj = json.loads(text)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                if ("x_queue_info" in obj or "x_compaction" in obj
                        or obj.get("id") == "chatcmpl-wait"):
                    # queued / loading / compacting status: never answer text
                    out.append(tr.ping())
                    continue
                if obj.get("error") is not None and not obj.get("choices"):
                    out += tr.fail(_error_type_in(obj),
                                   A.upstream_message(obj, "upstream error"))
                    break
                out += tr.feed(obj)
            for e in out:
                yield e
            if tr.done:
                return
        left = dec.leftover()
        if left and not tr.finished_upstream and not saw_done:
            # Not SSE at all: the engine answered an error body after the front
            # had already committed the 200 (keepalive path).
            for e in tr.fail("api_error", A.upstream_message(left, "upstream error")):
                yield e
            return
        if tr.finished_upstream or saw_done:
            for e in tr.finish():
                yield e
        else:
            for e in tr.fail("api_error", "the model server ended the stream before "
                                          "the answer was complete"):
                yield e
    finally:
        with anyio.CancelScope(shield=True):
            if not pump.done():
                pump.cancel()
                await asyncio.wait({pump})
        await _release(resp)


def _events_for_message(msg: dict) -> list:
    """The stream of events for a finished Message (an upstream that answered
    a streamed request with one JSON document)."""
    u = msg.get("usage") or {}
    tr = A.StreamTranslator(msg.get("model") or "", message_id=msg.get("id"),
                            input_tokens=int(u.get("input_tokens") or 0))
    ev = tr.start()
    for i, b in enumerate(msg.get("content") or []):
        if b.get("type") == "text":
            ev.append(A.sse("content_block_start", {"type": "content_block_start",
                            "index": i, "content_block": {"type": "text", "text": ""}}))
            ev.append(A.sse("content_block_delta", {"type": "content_block_delta",
                            "index": i, "delta": {"type": "text_delta",
                                                  "text": b.get("text") or ""}}))
        else:
            ev.append(A.sse("content_block_start", {"type": "content_block_start",
                            "index": i, "content_block": {
                                "type": "tool_use", "id": b.get("id"),
                                "name": b.get("name"), "input": {}}}))
            ev.append(A.sse("content_block_delta", {"type": "content_block_delta",
                            "index": i, "delta": {"type": "input_json_delta",
                                                  "partial_json": json.dumps(
                                                      b.get("input") or {})}}))
        ev.append(A.sse("content_block_stop", {"type": "content_block_stop", "index": i}))
    ev.append(A.sse("message_delta", {"type": "message_delta", "delta": {
        "stop_reason": msg.get("stop_reason"), "stop_sequence": msg.get("stop_sequence")},
        "usage": u}))
    ev.append(A.sse("message_stop", {"type": "message_stop"}))
    return ev


async def messages(front, request: Request) -> Response:
    rid = A.new_request_id()
    try:
        req = json.loads((await request.body()) or b"null")
    except Exception:
        return _err(400, "invalid_request_error", "the request body is not valid JSON", rid)
    try:
        body = A.anthropic_to_openai(req)
    except A.AnthropicRequestError as exc:
        return _err(exc.status, exc.etype, exc.message, rid)
    model = req["model"]                 # echoed back as the client named it
    stops = body.get("stop") or []
    if await _known_model(front, request, body["model"]) is False:
        return _err(404, "not_found_error", f"model: {model} is not served here "
                    f"(GET /v1/models lists the models and aliases)", rid)

    inner = _inner_request(request, "/v1/chat/completions",
                           json.dumps(body, ensure_ascii=False).encode("utf-8"))
    resp = await front.proxy(inner)
    status = getattr(resp, "status_code", 500)
    rhdrs = getattr(resp, "headers", {}) or {}

    if not body["stream"]:
        raw = await _drain(resp)
        if status != 200:
            return _upstream_error(status, raw, rid, rhdrs)
        try:
            data = json.loads(raw or b"null")
        except Exception:
            data = None
        if not isinstance(data, dict) or not data.get("choices"):
            if isinstance(data, dict) and data.get("error") is not None:
                return _upstream_error(500, raw, rid, rhdrs)
            return _err(502, "api_error", "the model server's answer was not a chat "
                        "completion", rid)
        msg = A.openai_to_anthropic(data, model, stops)
        return JSONResponse(msg, headers={"request-id": rid})

    if status != 200 or not _is_sse(resp):
        raw = await _drain(resp)
        if status != 200:
            return _upstream_error(status, raw, rid, rhdrs)
        try:
            data = json.loads(raw or b"null")
        except Exception:
            data = None
        if not isinstance(data, dict) or not data.get("choices"):
            return _upstream_error(502, raw, rid, rhdrs)
        events = _events_for_message(A.openai_to_anthropic(data, model, stops))

        async def _replay():
            for e in events:
                yield e
        return StreamingResponse(_replay(), media_type="text/event-stream",
                                 headers={"request-id": rid, "cache-control": "no-cache"})

    tr = A.StreamTranslator(model, stops)
    return StreamingResponse(_translate_stream(resp, tr), media_type="text/event-stream",
                             headers={"request-id": rid, "cache-control": "no-cache",
                                      "x-accel-buffering": "no"})


async def count_tokens(front, request: Request) -> Response:
    """``{"input_tokens": n}``: the model's own tokenizer and chat template where
    the engine holding the model can run them without loading anything, an
    estimate otherwise. The ``x-coderai-token-count`` header says which
    (``tokenizer`` | ``estimate``)."""
    rid = A.new_request_id()
    try:
        req = json.loads((await request.body()) or b"null")
        if isinstance(req, dict):
            req = dict(req)
            req.pop("stream", None)
        body = A.anthropic_to_openai(req)
    except A.AnthropicRequestError as exc:
        return _err(exc.status, exc.etype, exc.message, rid)
    except Exception:
        return _err(400, "invalid_request_error", "the request body is not valid JSON", rid)
    model = req["model"]
    if await _known_model(front, request, body["model"]) is False:
        return _err(404, "not_found_error", f"model: {model} is not served here", rid)
    n, how = await _engine_count(front, request, body)
    if n is None:
        n, how = A.estimate_tokens(body), "estimate"
    return JSONResponse({"input_tokens": int(n)},
                        headers={"request-id": rid, "x-coderai-token-count": how})


async def _engine_count(front, request: Request, body: dict):
    """(count, "tokenizer") from the engine that would serve the model, or
    (None, None). Never wakes a parked engine nor loads a model: a count is not
    worth a model swap."""
    try:
        from codai.frontproxy import router as _router
        from codai.frontproxy.app import _DROP_REQ
        model = body.get("model")
        path = "/v1/chat/completions"
        engine = _router.pick_engine(
            front.registry, path, "POST", model,
            required_cap=front._required_cap(path, model),
            default_engine=front.default_engine, pinned=front._pin_for(model),
            pin_fallback=bool(front._model_info(model).get("engine_fallback")))
        if engine is None or getattr(engine, "parked", False) or \
                not getattr(engine, "healthy", False):
            return None, None
        scope = dict(request.scope)
        bearer_from_x_api_key(scope)
        hdrs = {k.decode("latin-1"): v.decode("latin-1")
                for k, v in scope.get("headers") or []}
        hdrs = dict(front._filter_headers(hdrs, _DROP_REQ | {"x-api-key"}))
        r = await front._sc(engine).post(
            engine.url + "/v1/chat/count_tokens", json=body,
            headers=front._eh(engine, hdrs), timeout=COUNT_TIMEOUT_S)
        if r.status_code != 200:
            return None, None
        d = r.json() or {}
        if d.get("method") == "tokenizer" and isinstance(d.get("input_tokens"), int):
            return d["input_tokens"], "tokenizer"
    except Exception:
        pass
    return None, None


def wants_anthropic_models(request: Request) -> bool:
    """Is this GET /v1/models from an Anthropic client?

    The rule is the ``anthropic-version`` header: Anthropic's API requires it on
    every call and its SDKs always send it -- Claude Code 2.1.357 sends
    ``anthropic-version: 2023-06-01`` on its model discovery call (measured) --
    while no OpenAI client does. Without it the OpenAI list is served exactly
    as before.
    """
    return bool(request.headers.get("anthropic-version"))


async def models_list(front, request: Request) -> Response:
    """GET /v1/models for an Anthropic client: the chat models, in its shape,
    under their claude-coderai-* names (see anthropic_messages.ALIAS_PREFIX)."""
    from codai.frontproxy.app import _DROP_REQ, _DROP_RESP
    rid = A.new_request_id()
    headers = front._filter_headers(request.headers, _DROP_REQ)
    kind, val = await front.collect_models(headers)
    if kind != "ok":
        st = getattr(val, "status_code", 502)
        return _upstream_error(st if st >= 400 else 502,
                               getattr(val, "content", b""), rid,
                               dict(front._filter_headers(getattr(val, "headers", {}),
                                                          _DROP_RESP)))
    q = request.query_params
    try:
        out = A.anthropic_model_list((val or {}).get("data") or [], q.get("limit"),
                                     q.get("after_id"), q.get("before_id"))
    except A.AnthropicRequestError as exc:
        return _err(exc.status, exc.etype, exc.message, rid)
    return JSONResponse(out, headers={"request-id": rid})


def register_anthropic(app: FastAPI, front) -> None:
    """Register the Messages endpoints (before the catch-all proxy)."""

    @app.post("/v1/messages", include_in_schema=False,
              summary="Anthropic Messages API (Claude-compatible clients); runs as chat/completions")
    async def _anthropic_messages(request: Request):
        return await messages(front, request)

    @app.post("/v1/messages/count_tokens", include_in_schema=False,
              summary="Anthropic token count for a Messages request (tokenizer, else estimate)")
    async def _anthropic_count_tokens(request: Request):
        return await count_tokens(front, request)
