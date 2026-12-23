# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Anthropic Messages protocol <-> OpenAI chat/completions, as pure functions.

coderai speaks OpenAI. A client written for Anthropic's Messages API -- the
Claude Code CLI pointed at ANTHROPIC_BASE_URL is the one this exists for --
sends ``POST /v1/messages`` instead. Rather than a second inference path, the
front translates the request into a chat/completions body, runs it through the
very same routing, queue, gates and engines, and translates the answer back.
Everything here is torch-free and does no I/O, so it is tested on its own.

What is translated:

* request: ``system`` (string or text blocks), ``messages`` with text, image
  (base64 or url), document (text / content / url sources), ``tool_use`` and
  ``tool_result`` blocks (``is_error``, content as a string or blocks),
  ``tools`` + ``tool_choice`` (auto / any / tool / none,
  ``disable_parallel_tool_use``), ``max_tokens``, ``temperature``, ``top_p``,
  ``top_k``, ``stop_sequences``, ``metadata.user_id``, ``stream``,
  ``thinking`` (enabled / disabled -> enable_thinking) and
  ``output_config.format`` (json_schema -> response_format). Anything else --
  ``cache_control`` on blocks, ``service_tier``, ``container``, betas -- is
  accepted and ignored.
* answer: text and ``tool_use`` blocks, ``stop_reason`` (end_turn /
  max_tokens / stop_sequence / tool_use / refusal) and ``usage``.
* stream: the OpenAI SSE chunks become Anthropic's event sequence
  (message_start, content_block_start / _delta / _stop, message_delta,
  message_stop, ping, error).

The model's reasoning (``reasoning_content``) is DROPPED, not turned into a
``thinking`` block: an Anthropic thinking block carries a signature the client
sends back and expects to be verified, and coderai has none to give. Thinking
blocks a client sends back in an assistant turn are dropped for the same reason.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

# --------------------------------------------------------------------- errors

#: HTTP status -> Anthropic error type (from the API's error documentation).
_STATUS_TYPE = {
    400: "invalid_request_error",
    401: "authentication_error",
    402: "billing_error",
    403: "permission_error",
    404: "not_found_error",
    409: "conflict_error",
    413: "request_too_large",
    422: "invalid_request_error",
    429: "rate_limit_error",
    500: "api_error",
    502: "api_error",
    504: "timeout_error",
    529: "overloaded_error",
}


class AnthropicRequestError(ValueError):
    """A request this layer refuses, with the status and error type to answer."""

    def __init__(self, message: str, status: int = 400,
                 etype: str = "invalid_request_error"):
        super().__init__(message)
        self.status = status
        self.etype = etype
        self.message = message


def new_request_id() -> str:
    return "req_" + uuid.uuid4().hex[:24]


def error_body(etype: str, message: str, request_id: Optional[str] = None) -> dict:
    body = {"type": "error", "error": {"type": etype, "message": message}}
    if request_id:
        body["request_id"] = request_id
    return body


def map_status(status: int) -> Tuple[int, str]:
    """The (HTTP status, error type) an Anthropic client gets for a coderai status.

    A 503 from coderai means "busy, retry" (the generation queue is full, no
    engine is ready yet, a model is still loading), which is what Anthropic
    calls overloaded and answers with 529 -- the status its clients retry and
    report as overload. Any other 5xx is an api_error; an unlisted 4xx is an
    invalid_request_error, as the API documents.
    """
    if status == 503:
        return 529, "overloaded_error"
    if status in _STATUS_TYPE:
        return status, _STATUS_TYPE[status]
    if 400 <= status < 500:
        return status, "invalid_request_error"
    return status, "api_error"


def upstream_message(body: Any, default: str = "") -> str:
    """The human message in a coderai/OpenAI error body, whatever its shape."""
    if isinstance(body, (bytes, bytearray)):
        try:
            body = json.loads(body.decode("utf-8", "replace") or "null")
        except Exception:
            text = bytes(body).decode("utf-8", "replace").strip()
            return text[:2000] or default
    if isinstance(body, str):
        return body[:2000] or default
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("detail")
            if msg:
                return str(msg)
        elif err:
            return str(err)
        det = body.get("detail")
        if isinstance(det, str) and det:
            return det
        if isinstance(det, (dict, list)) and det:
            return json.dumps(det)[:2000]
        if body.get("message"):
            return str(body["message"])
    return default


# ----------------------------------------------------- context-window refusals
#
# Claude Code holds ONE context window per process, whatever model it is
# talking to, and shrinks its conversation itself ("reactive compaction") only
# when a refusal reads exactly ``prompt is too long: <N> tokens > <M> maximum``
# (it also accepts a ``request_too_large:`` prefix). Any other wording of the
# same refusal -- coderai's ``context_length_exceeded: ...``, an engine's own
# text -- is reported to the user as an error and the session stops. So on the
# Messages routes every length refusal, whoever made it, is answered in that
# one shape, and the gap N - M is meaningful: the client uses it to decide how
# much to drop.

def prompt_too_long_message(prompt_tokens: int, limit: int) -> str:
    """The refusal Anthropic clients compact on, integers and nothing more."""
    return f"prompt is too long: {int(prompt_tokens)} tokens > {int(limit)} maximum"


def length_refusal(message: Any, status: Optional[int] = None,
                   code: Optional[str] = None) -> Optional[dict]:
    """The figures of a "does not fit the context window" refusal, or None
    when ``message`` is some other error.

    Returns the parse of codai.api.context_overflow (``limit`` / ``prompt`` /
    ``requested`` / ``completion``, only what the text stated -- possibly
    empty). ``status`` is the HTTP status the refusal came with, None for an
    error that arrived inside a stream. The overflow markers are broad, so
    the text alone is trusted only where it cannot mean something else: on a
    400 / 413 / 422, or when it states a window, or carries the
    ``context_length_exceeded`` code. A 5xx without figures (a model that
    failed to load "with n_ctx ...") and a 503 (busy) are not length refusals.
    """
    from codai.api import context_overflow as co
    text = str(message or "")
    if code == co.CODE:
        return _with_split(co.parse(text) or {}, text)
    if not co.is_overflow(text):
        return None
    info = _with_split(co.parse(text), text)
    if status is None:
        if info or co.CODE in text:
            return info or {}
        return None
    if status in (400, 413, 422):
        return info or {}
    if status >= 500 and status != 503 and info and info.get("limit"):
        return info
    return None


#: The split coderai's own refusal states after its total:
#: "35000 tokens requested, limit 32768 (34000 prompt + 1000 completion)".
_SPLIT = re.compile(r"\((\d+) prompt(?: \+ (\d+) completion)?\)")


def _with_split(info: Optional[dict], text: str) -> Optional[dict]:
    if info is None or info.get("prompt"):
        return info
    m = _SPLIT.search(text)
    if m:
        info = dict(info)
        info["prompt"] = int(m.group(1))
        if m.group(2) and not info.get("completion"):
            info["completion"] = int(m.group(2))
    return info


def too_long_figures(info: Optional[dict], prompt_hint: Optional[int] = None,
                     limit_hint: Optional[int] = None) -> Tuple[int, int]:
    """``(N, M)`` for :func:`prompt_too_long_message`.

    The engine's own figures win (it tokenized the prompt; coderai's are a
    count or an estimate made before). M is the window the engine named, else
    the one coderai serves the model with. N is the prompt; when the prompt
    alone fitted and the refusal was for prompt + max_tokens, N is that total,
    so that N > M always holds and the gap says how far over the request was.
    """
    info = info or {}
    limit = info.get("limit") or limit_hint
    prompt = info.get("prompt")
    requested = info.get("requested")
    completion = info.get("completion")
    if not prompt:
        if requested and completion and requested > completion:
            prompt = requested - completion
        elif requested:
            prompt = requested
        else:
            prompt = prompt_hint
    prompt = int(prompt or 0)
    limit = int(limit or 0) or prompt
    if prompt > limit:
        n = prompt
    elif requested and int(requested) > limit:
        n = int(requested)
    else:
        n = limit + 1
    return n, limit


# ------------------------------------------------------------ request side

_TOOL_ID_OK = re.compile(r"^[A-Za-z0-9_-]+$")


def tool_id(raw: Optional[str]) -> str:
    """A tool call id Anthropic clients accept (``^[a-zA-Z0-9_-]+$``).

    An OpenAI id is kept as it is when it already fits, so the id the client
    sends back in ``tool_result`` is the one the model produced. One that does
    not fit is made to fit the same way every time, so both directions agree.
    """
    if raw and _TOOL_ID_OK.match(raw):
        return raw
    if raw:
        return re.sub(r"[^A-Za-z0-9_-]", "_", raw)
    return "toolu_" + uuid.uuid4().hex[:24]


def _text_of_blocks(blocks: Any) -> str:
    """The text of a string or a list of text blocks (other blocks skipped)."""
    if blocks is None:
        return ""
    if isinstance(blocks, str):
        return blocks
    out = []
    for b in blocks if isinstance(blocks, list) else [blocks]:
        if isinstance(b, str):
            out.append(b)
        elif isinstance(b, dict) and b.get("type") in ("text", None) and \
                isinstance(b.get("text"), str):
            out.append(b["text"])
    return "\n\n".join(t for t in out if t != "")


def _image_part(block: dict) -> dict:
    src = block.get("source") or {}
    st = src.get("type")
    if st == "base64":
        mt = src.get("media_type") or "image/png"
        data = src.get("data") or ""
        return {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{data}"}}
    if st == "url" and src.get("url"):
        return {"type": "image_url", "image_url": {"url": src["url"]}}
    raise AnthropicRequestError(
        f"image source type {st!r} is not supported here (use base64 or url)")


def _document_parts(block: dict) -> List[dict]:
    """A document block as OpenAI parts. Text-bearing sources become text; a
    PDF or file reference cannot be read here and is refused rather than
    silently dropped, so the client knows the model never saw it."""
    src = block.get("source") or {}
    st = src.get("type")
    title = block.get("title")
    head = f"[document: {title}]\n" if title else ""
    if st == "text":
        return [{"type": "text", "text": head + str(src.get("data") or "")}]
    if st == "content":
        c = src.get("content")
        if isinstance(c, str):
            return [{"type": "text", "text": head + c}]
        parts: List[dict] = []
        if head:
            parts.append({"type": "text", "text": head.rstrip("\n")})
        for b in c or []:
            if isinstance(b, dict) and b.get("type") == "text":
                parts.append({"type": "text", "text": b.get("text") or ""})
            elif isinstance(b, dict) and b.get("type") == "image":
                parts.append(_image_part(b))
        return parts
    if st == "url" and src.get("url"):
        return [{"type": "text", "text": head + f"[document at {src['url']}]"}]
    raise AnthropicRequestError(
        f"document source type {st!r} is not supported here "
        f"(send it as text or content)")


def _user_parts(content: Any) -> Tuple[List[dict], List[dict]]:
    """Split a user turn into (tool messages, other parts).

    OpenAI wants each tool result as its own ``role: tool`` message straight
    after the assistant turn that called it, so tool results are taken out of
    the user turn and put first, in their order; what is left (text, images)
    follows as a user message. An image inside a tool result cannot ride in a
    tool message, so it goes into that following user message.
    """
    if isinstance(content, str):
        return [], [{"type": "text", "text": content}]
    tools: List[dict] = []
    parts: List[dict] = []
    for b in content or []:
        if isinstance(b, str):
            parts.append({"type": "text", "text": b})
            continue
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            parts.append({"type": "text", "text": b.get("text") or ""})
        elif t == "image":
            parts.append(_image_part(b))
        elif t == "document":
            parts.extend(_document_parts(b))
        elif t == "tool_result":
            c = b.get("content")
            text = _text_of_blocks(c)
            if isinstance(c, list):
                for sub in c:
                    if isinstance(sub, dict) and sub.get("type") == "image":
                        parts.append(_image_part(sub))
                    elif isinstance(sub, dict) and sub.get("type") == "document":
                        parts.extend(_document_parts(sub))
            failed = b.get("is_error") is True or b.get("status") == "failed"
            if failed:
                text = "Error: " + text if text else "Error"
            tools.append({"role": "tool", "tool_call_id": tool_id(b.get("tool_use_id")),
                          "content": text})
        # thinking / redacted_thinking / server-tool blocks: nothing to carry.
    return tools, parts


def _collapse(parts: List[dict]) -> Any:
    """Plain string when every part is text (what every backend accepts)."""
    if all(p.get("type") == "text" for p in parts):
        return "\n\n".join(p.get("text") or "" for p in parts)
    return parts


def _assistant_message(content: Any) -> dict:
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    texts: List[str] = []
    calls: List[dict] = []
    for b in content or []:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            texts.append(b.get("text") or "")
        elif t == "tool_use":
            calls.append({
                "id": tool_id(b.get("id")),
                "type": "function",
                "function": {"name": b.get("name") or "",
                             "arguments": json.dumps(b.get("input") or {},
                                                     ensure_ascii=False)},
            })
        # thinking / redacted_thinking: dropped (see the module docstring).
    msg: Dict[str, Any] = {"role": "assistant", "content": "".join(texts)}
    if calls:
        msg["tool_calls"] = calls
    return msg


def _tools(tools: Any) -> List[dict]:
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        # Anthropic's own server tools (web_search_*, bash_*, text_editor_*...)
        # carry a `type` and no input_schema; nothing here can run them.
        if "input_schema" not in t and t.get("type") not in (None, "custom"):
            continue
        fn: Dict[str, Any] = {"name": t.get("name") or "",
                              "parameters": t.get("input_schema") or
                              {"type": "object", "properties": {}}}
        if t.get("description"):
            fn["description"] = t["description"]
        out.append({"type": "function", "function": fn})
    return out


def _tool_choice(tc: Any) -> Tuple[Any, Optional[bool]]:
    """(OpenAI tool_choice, parallel_tool_calls) for an Anthropic tool_choice."""
    if not isinstance(tc, dict):
        return None, None
    kind = tc.get("type")
    parallel = False if tc.get("disable_parallel_tool_use") else None
    if kind == "auto":
        return "auto", parallel
    if kind == "any":
        return "required", parallel
    if kind == "none":
        return "none", None
    if kind == "tool":
        if not tc.get("name"):
            raise AnthropicRequestError("tool_choice.name is required for type 'tool'")
        return {"type": "function", "function": {"name": tc["name"]}}, parallel
    raise AnthropicRequestError(f"tool_choice.type {kind!r} is not valid")


def _system_turn(out_msgs: List[dict], text: str) -> None:
    """A ``role: system`` entry inside ``messages`` (Claude Code sends them, e.g.
    its environment block, with the mid-conversation betas).

    Before any turn it joins the system prompt. Later, it stays WHERE it is,
    as a system reminder inside the user turn it sits beside: most chat
    templates refuse a system message after the first turn, and moving it to
    the system prompt would change the head of the prompt on every such
    message and throw away the prefix cache of the whole conversation.
    """
    if not text:
        return
    if all(m.get("role") == "system" for m in out_msgs):
        if out_msgs:
            out_msgs[-1]["content"] = (out_msgs[-1]["content"] + "\n\n" + text).strip()
        else:
            out_msgs.append({"role": "system", "content": text})
        return
    note = "<system-reminder>\n" + text + "\n</system-reminder>"
    last = out_msgs[-1]
    if last.get("role") == "user":
        c = last.get("content")
        if isinstance(c, list):
            last["content"] = c + [{"type": "text", "text": note}]
        else:
            last["content"] = (c or "") + ("\n\n" if c else "") + note
    else:
        out_msgs.append({"role": "user", "content": note})


def anthropic_to_openai(req: dict) -> dict:
    """A chat/completions body for an Anthropic Messages request.

    Raises :class:`AnthropicRequestError` (400 invalid_request_error) for a
    request that cannot be served as asked.
    """
    if not isinstance(req, dict):
        raise AnthropicRequestError("the request body must be a JSON object")
    model = req.get("model")
    if not isinstance(model, str) or not model.strip():
        raise AnthropicRequestError("model: field required")
    msgs = req.get("messages")
    if not isinstance(msgs, list):
        raise AnthropicRequestError("messages: field required (a list)")
    mt = req.get("max_tokens")
    if mt is not None and (not isinstance(mt, int) or isinstance(mt, bool) or mt < 0):
        raise AnthropicRequestError("max_tokens: must be a non-negative integer")

    out_msgs: List[dict] = []
    system = req.get("system")
    if system:
        stext = _text_of_blocks(system)
        if stext:
            out_msgs.append({"role": "system", "content": stext})
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            raise AnthropicRequestError(f"messages.{i}: must be an object")
        role = m.get("role")
        content = m.get("content")
        if role == "user":
            tool_msgs, parts = _user_parts(content)
            out_msgs.extend(tool_msgs)
            if parts:
                out_msgs.append({"role": "user", "content": _collapse(parts)})
        elif role == "assistant":
            out_msgs.append(_assistant_message(content))
        elif role == "system":
            _system_turn(out_msgs, _text_of_blocks(content))
        else:
            raise AnthropicRequestError(
                f"messages.{i}.role: must be 'user', 'assistant' or 'system', got {role!r}")

    body: Dict[str, Any] = {"model": real_model(model), "messages": out_msgs,
                            "stream": bool(req.get("stream"))}
    if mt is not None:
        body["max_tokens"] = mt
    for k in ("temperature", "top_p", "top_k"):
        if req.get(k) is not None:
            body[k] = req[k]
    stops = req.get("stop_sequences")
    if stops:
        body["stop"] = [s for s in stops if isinstance(s, str)]
    tools = _tools(req.get("tools"))
    if tools:
        body["tools"] = tools
        choice, parallel = _tool_choice(req.get("tool_choice"))
        if choice is not None:
            body["tool_choice"] = choice
        if parallel is not None:
            body["parallel_tool_calls"] = parallel
    elif isinstance(req.get("tool_choice"), dict) and \
            req["tool_choice"].get("type") == "none":
        body["tool_choice"] = "none"
    meta = req.get("metadata")
    if isinstance(meta, dict) and meta.get("user_id"):
        body["user"] = str(meta["user_id"])
    th = req.get("thinking")
    if isinstance(th, dict):
        if th.get("type") == "disabled":
            body["enable_thinking"] = False
        elif th.get("type") == "enabled":
            body["enable_thinking"] = True
        # adaptive / anything newer: the model's own default.
    fmt = (req.get("output_config") or {}).get("format") \
        if isinstance(req.get("output_config"), dict) else None
    if isinstance(fmt, dict) and fmt.get("type") == "json_schema" and fmt.get("schema"):
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": fmt.get("name") or "output", "schema": fmt["schema"]}}
    if body["stream"]:
        body["stream_options"] = {"include_usage": True}
    return body


# ------------------------------------------------------------- answer side

def stop_reason(finish: Optional[str], had_tool_use: bool,
                stop_sequence: Optional[str] = None) -> str:
    """Anthropic stop_reason for an OpenAI finish_reason."""
    if had_tool_use:
        return "tool_use"
    if finish == "length":
        return "max_tokens"
    if finish in ("tool_calls", "function_call"):
        return "tool_use"
    if finish == "content_filter":
        return "refusal"
    if stop_sequence:
        return "stop_sequence"
    return "end_turn"


def matched_stop(obj: dict, stops: Optional[Iterable[str]]) -> Optional[str]:
    """The stop sequence that ended generation, when the server says which.

    OpenAI does not report it; llama-server adds ``stopping_word`` and some
    servers ``stop_sequence``. Only a value that is one of the caller's own
    stop sequences is believed (an end-of-turn token is not one of them).
    """
    stops = [s for s in (stops or []) if s]
    if not stops or not isinstance(obj, dict):
        return None
    for holder in (obj, *(obj.get("choices") or [])):
        if not isinstance(holder, dict):
            continue
        for k in ("stop_sequence", "stopping_word", "stop_word"):
            v = holder.get(k)
            if isinstance(v, str) and v in stops:
                return v
    return None


def usage_of(u: Any) -> dict:
    """Anthropic usage for OpenAI usage. Cached prompt tokens are reported as
    cache reads, so input + cache_read is the whole prompt, as documented."""
    u = u if isinstance(u, dict) else {}
    prompt = int(u.get("prompt_tokens") or 0)
    cached = 0
    det = u.get("prompt_tokens_details")
    if isinstance(det, dict):
        cached = int(det.get("cached_tokens") or 0)
    cached = min(cached, prompt)
    return {"input_tokens": prompt - cached,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": cached,
            "output_tokens": int(u.get("completion_tokens") or 0)}


def new_message_id() -> str:
    return "msg_" + uuid.uuid4().hex[:24]


def _parse_args(args: Any) -> dict:
    if isinstance(args, dict):
        return args
    if not args:
        return {}
    try:
        v = json.loads(args)
    except Exception:
        return {"_raw_arguments": str(args)}
    return v if isinstance(v, dict) else {"value": v}


def openai_to_anthropic(resp: dict, model: str,
                        stops: Optional[Iterable[str]] = None,
                        message_id: Optional[str] = None) -> dict:
    """An Anthropic Message for a (non-streamed) chat.completion."""
    choice = ((resp or {}).get("choices") or [{}])[0] or {}
    msg = choice.get("message") or {}
    content: List[dict] = []
    text = msg.get("content")
    if isinstance(text, list):
        text = _text_of_blocks(text)
    if text:
        content.append({"type": "text", "text": text})
    for tc in msg.get("tool_calls") or []:
        fn = (tc or {}).get("function") or {}
        content.append({"type": "tool_use", "id": tool_id(tc.get("id")),
                        "name": fn.get("name") or "",
                        "input": _parse_args(fn.get("arguments"))})
    had_tools = any(b["type"] == "tool_use" for b in content)
    seq = matched_stop(resp, stops)
    return {
        "id": message_id or new_message_id(),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason(choice.get("finish_reason"), had_tools, seq),
        "stop_sequence": seq,
        "usage": usage_of((resp or {}).get("usage")),
    }


# ------------------------------------------------------------------ stream

def sse(event: str, data: dict) -> bytes:
    """One Anthropic SSE event: an ``event:`` line naming the type, then data."""
    return (f"event: {event}\n" f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            ).encode("utf-8")


class SSEDecoder:
    """Splits a byte stream into SSE items: ("data", text) or ("comment", text).

    Tolerates ``\\r\\n`` line ends and items split across reads. Bytes that
    never formed an SSE item (an upstream that answered plain JSON, say an
    error body) are kept and handed back by :meth:`leftover`.
    """

    def __init__(self):
        self._buf = b""
        self._raw = b""
        self.saw_sse = False

    def feed(self, chunk: bytes) -> List[Tuple[str, str]]:
        self._buf += chunk.replace(b"\r\n", b"\n")
        out: List[Tuple[str, str]] = []
        while b"\n\n" in self._buf:
            item, self._buf = self._buf.split(b"\n\n", 1)
            data_lines = []
            for line in item.split(b"\n"):
                if line.startswith(b"data:"):
                    data_lines.append(line[5:].lstrip(b" "))
                elif line.startswith(b":"):
                    self.saw_sse = True
                    out.append(("comment", line[1:].strip().decode("utf-8", "replace")))
                elif line.strip() and not line.startswith((b"event:", b"id:", b"retry:")):
                    self._raw += line + b"\n"
            if data_lines:
                self.saw_sse = True
                out.append(("data", b"\n".join(data_lines).decode("utf-8", "replace")))
        return out

    def leftover(self) -> bytes:
        return (self._raw + self._buf).strip()


class StreamTranslator:
    """OpenAI chat.completion.chunk dicts in, Anthropic SSE events out.

    Call :meth:`start` once, :meth:`feed` per upstream chunk, then
    :meth:`finish` (or :meth:`fail`). Each returns a list of encoded events.
    Blocks are opened lazily and only one is open at a time, as the protocol
    requires: a text block for content, one tool_use block per tool call,
    whose argument fragments go out as ``input_json_delta``.
    """

    def __init__(self, model: str, stops: Optional[Iterable[str]] = None,
                 message_id: Optional[str] = None, input_tokens: int = 0):
        self.model = model
        self.stops = list(stops or [])
        self.message_id = message_id or new_message_id()
        self.input_tokens = input_tokens
        self._index = -1
        self._open: Optional[str] = None       # "text" | "tool"
        self._tool_key: Any = None             # upstream tool index of the open block
        self._tools_seen: Dict[Any, dict] = {}  # upstream index -> {"id","name","args","block"}
        self._finish: Optional[str] = None
        self._stop_seq: Optional[str] = None
        self._usage: Optional[dict] = None
        self.done = False
        self.had_tool_use = False

    # -- helpers
    def _close(self) -> List[bytes]:
        if self._open is None:
            return []
        ev = [sse("content_block_stop", {"type": "content_block_stop",
                                         "index": self._index})]
        self._open = None
        self._tool_key = None
        return ev

    def _open_text(self) -> List[bytes]:
        ev = self._close()
        self._index += 1
        self._open = "text"
        ev.append(sse("content_block_start", {
            "type": "content_block_start", "index": self._index,
            "content_block": {"type": "text", "text": ""}}))
        return ev

    def _open_tool(self, key, st: dict) -> List[bytes]:
        ev = self._close()
        self._index += 1
        self._open = "tool"
        self._tool_key = key
        st["block"] = self._index
        self.had_tool_use = True
        ev.append(sse("content_block_start", {
            "type": "content_block_start", "index": self._index,
            "content_block": {"type": "tool_use", "id": st["id"],
                              "name": st["name"], "input": {}}}))
        return ev

    def _args_delta(self, frag: str) -> bytes:
        return sse("content_block_delta", {
            "type": "content_block_delta", "index": self._index,
            "delta": {"type": "input_json_delta", "partial_json": frag}})

    # -- API
    def start(self) -> List[bytes]:
        return [sse("message_start", {"type": "message_start", "message": {
            "id": self.message_id, "type": "message", "role": "assistant",
            "model": self.model, "content": [], "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": self.input_tokens,
                      "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 0, "output_tokens": 1}}})]

    @staticmethod
    def ping() -> bytes:
        return sse("ping", {"type": "ping"})

    def feed(self, chunk: dict) -> List[bytes]:
        if self.done or not isinstance(chunk, dict):
            return []
        ev: List[bytes] = []
        if isinstance(chunk.get("usage"), dict):
            self._usage = chunk["usage"]
        seq = matched_stop(chunk, self.stops)
        if seq:
            self._stop_seq = seq
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            text = delta.get("content")
            if isinstance(text, str) and text:
                if self._open != "text":
                    ev += self._open_text()
                ev.append(sse("content_block_delta", {
                    "type": "content_block_delta", "index": self._index,
                    "delta": {"type": "text_delta", "text": text}}))
            for pos, tc in enumerate(delta.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                key = tc.get("index", pos)
                fn = tc.get("function") or {}
                st = self._tools_seen.get(key)
                if st is None:
                    st = {"id": None, "name": "", "args": "", "block": None}
                    self._tools_seen[key] = st
                if tc.get("id") and not st["id"]:
                    st["id"] = tool_id(tc["id"])
                if fn.get("name") and not st["name"]:
                    st["name"] = fn["name"]
                frag = fn.get("arguments")
                if isinstance(frag, dict):
                    frag = json.dumps(frag, ensure_ascii=False)
                if st["block"] is None:
                    # Hold fragments until the call has a name to open with.
                    if frag:
                        st["args"] += frag
                    if st["name"]:
                        st["id"] = st["id"] or tool_id(None)
                        ev += self._open_tool(key, st)
                        if st["args"]:
                            ev.append(self._args_delta(st["args"]))
                    continue
                if frag:
                    if self._open == "tool" and self._tool_key == key:
                        ev.append(self._args_delta(frag))
                    else:
                        # A fragment for a call whose block is already closed
                        # (interleaved parallel calls): it cannot be appended
                        # any more, so it is kept for the record only.
                        st["args"] += frag
            if choice.get("finish_reason"):
                self._finish = choice["finish_reason"]
        return ev

    def finish(self) -> List[bytes]:
        """Close the open block and end the message."""
        if self.done:
            return []
        ev: List[bytes] = []
        # A call announced with arguments but never a name still has to be told.
        for key, st in self._tools_seen.items():
            if st["block"] is None and (st["args"] or st["id"]):
                st["id"] = st["id"] or tool_id(None)
                ev += self._open_tool(key, st)
                if st["args"]:
                    ev.append(self._args_delta(st["args"]))
        ev += self._close()
        usage = usage_of(self._usage)
        if not self._usage:
            usage["input_tokens"] = self.input_tokens
        ev.append(sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason(self._finish, self.had_tool_use,
                                                 self._stop_seq),
                      "stop_sequence": self._stop_seq},
            "usage": usage}))
        ev.append(sse("message_stop", {"type": "message_stop"}))
        self.done = True
        return ev

    @property
    def finished_upstream(self) -> bool:
        """True once the upstream said why it stopped."""
        return self._finish is not None

    def fail(self, etype: str, message: str) -> List[bytes]:
        """End the stream with an ``error`` event (the HTTP status is already 200)."""
        if self.done:
            return []
        self.done = True
        return [sse("error", error_body(etype, message))]


# ------------------------------------------------------------ token counts

def estimate_tokens(body: dict) -> int:
    """Approximate prompt tokens for a chat/completions body (no tokenizer).

    About four characters a token for text, the JSON of tool definitions and
    calls counted as text, a fixed few tokens a message for the template's
    framing and a flat allowance per image. It is an ESTIMATE, used only where
    no tokenizer for the model is reachable.
    """
    chars = 0
    images = 0
    msgs = body.get("messages") or []
    for m in msgs:
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict):
                    if p.get("type") == "text":
                        chars += len(p.get("text") or "")
                    elif p.get("type") == "image_url":
                        images += 1
        if m.get("tool_calls"):
            chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    if body.get("tools"):
        chars += len(json.dumps(body["tools"], ensure_ascii=False))
    return (chars + 3) // 4 + 4 * len(msgs) + 3 + IMAGE_TOKEN_ESTIMATE * images


#: Flat per-image allowance in estimates (a mid-size image on common VLMs).
IMAGE_TOKEN_ESTIMATE = 768


# ------------------------------------------------------------- model names

#: Prefix of the names coderai's chat models are listed under for Anthropic
#: clients. Claude Code keeps only ids that start with "claude" from a
#: gateway's model list (its /model picker and its check of a typed name), so
#: a model is offered as ``claude-coderai-<alias>`` -- the models.json alias,
#: or the id when there is none -- and the prefix is taken off again when a
#: request names it. The scheme is fixed: clients and wrappers write it down.
ALIAS_PREFIX = "claude-coderai-"


def anthropic_alias(name: str) -> str:
    """The name an Anthropic client sees for the coderai model ``name``."""
    return name if name.startswith(ALIAS_PREFIX) else ALIAS_PREFIX + name


def real_model(name: str) -> str:
    """The coderai model a requested name means: the prefix comes off, and a
    real name is left as it is."""
    if isinstance(name, str) and name.startswith(ALIAS_PREFIX) and \
            len(name) > len(ALIAS_PREFIX):
        return name[len(ALIAS_PREFIX):]
    return name


def is_chat_model(entry: dict) -> bool:
    """A text-generation entry of the catalogue (what /v1/messages can serve)."""
    if not isinstance(entry, dict):
        return False
    caps = entry.get("capabilities")
    if entry.get("type") not in (None, "text"):
        return False
    if isinstance(caps, list) and caps and "text_generation" not in caps:
        return False
    return bool(entry.get("id"))


def output_budget(ctx: Optional[int]) -> Optional[int]:
    """The ``max_tokens`` advertised for a window: a quarter of it, at most
    32768 (what a long tool loop leaves room for), None when unknown."""
    if not isinstance(ctx, int) or ctx <= 0:
        return None
    return max(1, min(32768, ctx // 4))


def anthropic_model_list(data: List[dict], limit: Any = None,
                         after_id: Optional[str] = None,
                         before_id: Optional[str] = None) -> dict:
    """GET /v1/models in the Anthropic shape, for coderai's chat models.

    Each entry: ``type: model``, ``id`` = the claude-coderai-* name,
    ``display_name`` = the real name, ``created_at`` (the epoch: coderai has
    no release date for a model, which the API allows), ``max_input_tokens``
    = the window the model is served with, ``max_tokens`` = see
    :func:`output_budget`, and ``context_window`` (coderai's own extra, the
    same window). Entries that only differ by a file path are listed once.
    """
    seen = set()
    models: List[dict] = []
    for e in data or []:
        if not is_chat_model(e):
            continue
        name = e.get("alias") or e.get("id")
        if not isinstance(name, str) or not name or name.startswith("/"):
            continue
        mid = anthropic_alias(name)
        if mid in seen:
            continue
        seen.add(mid)
        ctx = e.get("max_model_len")
        ctx = ctx if isinstance(ctx, int) and ctx > 0 else None
        models.append({
            "type": "model", "id": mid, "display_name": name,
            "created_at": "1970-01-01T00:00:00Z",
            "max_input_tokens": ctx, "max_tokens": output_budget(ctx),
            "context_window": ctx,
        })
    try:
        lim = int(limit) if limit not in (None, "") else 20
    except (TypeError, ValueError):
        raise AnthropicRequestError("limit: must be an integer from 1 to 1000")
    if not 1 <= lim <= 1000:
        raise AnthropicRequestError("limit: must be an integer from 1 to 1000")
    ids = [m["id"] for m in models]
    if after_id:
        start = ids.index(after_id) + 1 if after_id in ids else len(ids)
        page = models[start:start + lim]
        more = start + lim < len(models)
    elif before_id:
        end = ids.index(before_id) if before_id in ids else 0
        page = models[max(0, end - lim):end]
        more = end - lim > 0
    else:
        page = models[:lim]
        more = lim < len(models)
    return {"data": page, "has_more": more,
            "first_id": page[0]["id"] if page else None,
            "last_id": page[-1]["id"] if page else None}
