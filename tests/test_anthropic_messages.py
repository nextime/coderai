"""Anthropic Messages protocol on the front (/v1/messages, count_tokens).

The translation is pure (codai/anthropic_messages.py) and is tested both ways,
including tool_use / tool_result round trips and the exact streaming event
order. The endpoints are tested on the real front app with the proxy replaced
by a fake engine answer, so auth (x-api-key and bearer), model lookup, error
mapping and the stream relay run as they do in production.
"""
import json
import types

import pytest

from codai import anthropic_messages as A


# --------------------------------------------------------------- helpers

def parse_sse(raw: bytes):
    """[(event, data dict)] from an Anthropic SSE body, checking each event's
    name matches the type inside its data."""
    out = []
    for item in raw.decode().split("\n\n"):
        if not item.strip():
            continue
        lines = item.split("\n")
        assert lines[0].startswith("event: "), item
        ev = lines[0][7:]
        assert lines[1].startswith("data: "), item
        data = json.loads(lines[1][6:])
        assert data["type"] == ev, (ev, data)
        out.append((ev, data))
    return out


def chunk(delta=None, finish=None, usage=None, **extra):
    c = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "m",
         "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    if usage is not None:
        c["usage"] = usage
        if delta is None and finish is None:
            c["choices"] = []
    c.update(extra)
    return c


def run_stream(chunks, **kw):
    tr = A.StreamTranslator("my-model", message_id="msg_test", **kw)
    raw = b"".join(tr.start())
    for c in chunks:
        raw += b"".join(tr.feed(c))
    raw += b"".join(tr.finish())
    return parse_sse(raw)


# ------------------------------------------------------- request -> OpenAI

def test_system_string_and_blocks_become_one_system_message():
    b = A.anthropic_to_openai({"model": "m", "max_tokens": 10, "system": "be brief",
                               "messages": [{"role": "user", "content": "hi"}]})
    assert b["messages"][0] == {"role": "system", "content": "be brief"}
    b = A.anthropic_to_openai({
        "model": "m", "max_tokens": 10,
        "system": [{"type": "text", "text": "one", "cache_control": {"type": "ephemeral"}},
                   {"type": "text", "text": "two"}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi",
                                                   "cache_control": {"type": "ephemeral"}}]}]})
    assert b["messages"][0] == {"role": "system", "content": "one\n\ntwo"}
    assert b["messages"][1] == {"role": "user", "content": "hi"}
    assert b["max_tokens"] == 10 and b["stream"] is False


def test_params_are_mapped_and_unknown_ones_ignored():
    b = A.anthropic_to_openai({
        "model": "m", "max_tokens": 64, "temperature": 0.2, "top_p": 0.9, "top_k": 40,
        "stop_sequences": ["END"], "metadata": {"user_id": "u1"}, "stream": True,
        "thinking": {"type": "enabled", "budget_tokens": 2048},
        "service_tier": "auto", "container": None, "context_management": {"x": 1},
        "messages": [{"role": "user", "content": "q"}]})
    assert b["temperature"] == 0.2 and b["top_p"] == 0.9 and b["top_k"] == 40
    assert b["stop"] == ["END"] and b["user"] == "u1"
    assert b["stream"] is True and b["stream_options"] == {"include_usage": True}
    assert b["enable_thinking"] is True
    for k in ("service_tier", "container", "context_management", "thinking", "metadata"):
        assert k not in b
    off = A.anthropic_to_openai({"model": "m", "max_tokens": 1, "thinking": {"type": "disabled"},
                                 "messages": [{"role": "user", "content": "q"}]})
    assert off["enable_thinking"] is False
    ad = A.anthropic_to_openai({"model": "m", "max_tokens": 1, "thinking": {"type": "adaptive"},
                                "messages": [{"role": "user", "content": "q"}]})
    assert "enable_thinking" not in ad


def test_images_base64_and_url():
    b = A.anthropic_to_openai({"model": "m", "max_tokens": 5, "messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": "QUJD"}},
            {"type": "image", "source": {"type": "url", "url": "https://x/y.png"}},
            {"type": "text", "text": "what is this?"}]}]})
    parts = b["messages"][0]["content"]
    assert parts[0] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}
    assert parts[1] == {"type": "image_url", "image_url": {"url": "https://x/y.png"}}
    assert parts[2] == {"type": "text", "text": "what is this?"}
    with pytest.raises(A.AnthropicRequestError):
        A.anthropic_to_openai({"model": "m", "max_tokens": 5, "messages": [
            {"role": "user", "content": [{"type": "image", "source": {"type": "file",
                                                                      "file_id": "f"}}]}]})


def test_tools_and_tool_choice():
    tools = [{"name": "get_weather", "description": "Weather", "input_schema": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        "cache_control": {"type": "ephemeral"}},
        {"type": "web_search_20250305", "name": "web_search"}]
    base = {"model": "m", "max_tokens": 5, "tools": tools,
            "messages": [{"role": "user", "content": "q"}]}
    b = A.anthropic_to_openai(base)
    assert b["tools"] == [{"type": "function", "function": {
        "name": "get_weather", "description": "Weather",
        "parameters": tools[0]["input_schema"]}}]          # server tool skipped
    assert "tool_choice" not in b
    cases = {"auto": "auto", "any": "required", "none": "none"}
    for k, v in cases.items():
        assert A.anthropic_to_openai(dict(base, tool_choice={"type": k}))["tool_choice"] == v
    t = A.anthropic_to_openai(dict(base, tool_choice={"type": "tool", "name": "get_weather",
                                                      "disable_parallel_tool_use": True}))
    assert t["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}
    assert t["parallel_tool_calls"] is False
    with pytest.raises(A.AnthropicRequestError):
        A.anthropic_to_openai(dict(base, tool_choice={"type": "bogus"}))


def test_tool_use_and_tool_result_turns():
    b = A.anthropic_to_openai({"model": "m", "max_tokens": 50, "messages": [
        {"role": "user", "content": "weather in Rome and Paris?"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hmm", "signature": "sig"},
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Rome"}},
            {"type": "tool_use", "id": "toolu_2", "name": "get_weather", "input": {"city": "Paris"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "20C"},
            {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": True,
             "content": [{"type": "text", "text": "timeout"}]},
            {"type": "text", "text": "and?"}]}]})
    m = b["messages"]
    assert m[0] == {"role": "user", "content": "weather in Rome and Paris?"}
    assert m[1]["role"] == "assistant" and m[1]["content"] == "Checking."
    assert [c["id"] for c in m[1]["tool_calls"]] == ["toolu_1", "toolu_2"]
    assert json.loads(m[1]["tool_calls"][0]["function"]["arguments"]) == {"city": "Rome"}
    assert m[1]["tool_calls"][1]["function"]["name"] == "get_weather"
    assert m[2] == {"role": "tool", "tool_call_id": "toolu_1", "content": "20C"}
    assert m[3] == {"role": "tool", "tool_call_id": "toolu_2", "content": "Error: timeout"}
    assert m[4] == {"role": "user", "content": "and?"}
    assert len(m) == 5


def test_image_in_a_tool_result_follows_as_a_user_message():
    b = A.anthropic_to_openai({"model": "m", "max_tokens": 5, "messages": [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "shot",
                                           "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [
            {"type": "text", "text": "screenshot"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": "AA"}}]}]}]})
    assert b["messages"][1] == {"role": "tool", "tool_call_id": "t", "content": "screenshot"}
    assert b["messages"][2]["role"] == "user"
    assert b["messages"][2]["content"][0]["type"] == "image_url"


def test_bad_requests_are_refused():
    for bad in ({}, {"model": "m"}, {"model": "", "messages": []},
                {"model": "m", "messages": [{"role": "tool", "content": "x"}]},
                {"model": "m", "messages": [], "max_tokens": -1}):
        with pytest.raises(A.AnthropicRequestError) as ei:
            A.anthropic_to_openai(bad)
        assert ei.value.status == 400 and ei.value.etype == "invalid_request_error"


# ------------------------------------------------------- answer -> Anthropic

def test_text_answer():
    msg = A.openai_to_anthropic({
        "choices": [{"message": {"role": "assistant", "content": "Hello!",
                                 "reasoning_content": "secret"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 3,
                  "prompt_tokens_details": {"cached_tokens": 10}}}, "my-model")
    assert msg["type"] == "message" and msg["role"] == "assistant"
    assert msg["id"].startswith("msg_") and msg["model"] == "my-model"
    assert msg["content"] == [{"type": "text", "text": "Hello!"}]   # reasoning dropped
    assert msg["stop_reason"] == "end_turn" and msg["stop_sequence"] is None
    assert msg["usage"] == {"input_tokens": 20, "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 10, "output_tokens": 3}


def test_stop_reasons():
    def sr(finish, **kw):
        return A.openai_to_anthropic({"choices": [{"message": {"content": "x"},
                                                   "finish_reason": finish, **kw}]},
                                     "m", stops=["END"])["stop_reason"]
    assert sr("length") == "max_tokens"
    assert sr("stop") == "end_turn"
    assert sr("content_filter") == "refusal"
    assert sr("stop", stopping_word="END") == "stop_sequence"
    assert sr("stop", stopping_word="<|im_end|>") == "end_turn"
    m = A.openai_to_anthropic({"choices": [{"message": {"content": "x"}, "finish_reason": "stop",
                                            "stopping_word": "END"}]}, "m", stops=["END"])
    assert m["stop_sequence"] == "END"


def test_tool_calls_answer_and_round_trip():
    resp = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_abc", "type": "function",
         "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}},
        {"id": "call.with:bad/chars", "type": "function",
         "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}}]},
        "finish_reason": "tool_calls"}]}
    msg = A.openai_to_anthropic(resp, "m")
    assert msg["stop_reason"] == "tool_use"
    assert msg["content"] == [
        {"type": "tool_use", "id": "call_abc", "name": "read_file", "input": {"path": "a.txt"}},
        {"type": "tool_use", "id": "call_with_bad_chars", "name": "bash",
         "input": {"command": "ls"}}]
    # The client sends the turn back with results: ids line up both ways.
    back = A.anthropic_to_openai({"model": "m", "max_tokens": 9, "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": msg["content"]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": b["id"], "content": "ok"}
            for b in msg["content"]]}]})
    calls = back["messages"][1]["tool_calls"]
    results = [m for m in back["messages"] if m["role"] == "tool"]
    assert [c["id"] for c in calls] == [r["tool_call_id"] for r in results]
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "a.txt"}


def test_a_finish_of_stop_with_tool_calls_is_tool_use():
    msg = A.openai_to_anthropic({"choices": [{"message": {"content": "", "tool_calls": [
        {"id": "c1", "function": {"name": "f", "arguments": "{}"}}]},
        "finish_reason": "stop"}]}, "m")
    assert msg["stop_reason"] == "tool_use"


# ---------------------------------------------------------------- stream

def test_stream_text_event_order_and_shapes():
    evs = run_stream([
        chunk({"role": "assistant", "content": ""}),
        chunk({"reasoning_content": "thinking..."}),
        chunk({"content": "Hel"}),
        chunk({"content": "lo"}),
        chunk({}, finish="stop"),
        chunk(usage={"prompt_tokens": 12, "completion_tokens": 2})])
    names = [e for e, _ in evs]
    assert names == ["message_start", "content_block_start", "content_block_delta",
                     "content_block_delta", "content_block_stop", "message_delta",
                     "message_stop"]
    ms = evs[0][1]["message"]
    assert ms["id"] == "msg_test" and ms["model"] == "my-model" and ms["content"] == []
    assert ms["stop_reason"] is None and ms["role"] == "assistant"
    assert evs[1][1] == {"type": "content_block_start", "index": 0,
                         "content_block": {"type": "text", "text": ""}}
    assert evs[2][1]["delta"] == {"type": "text_delta", "text": "Hel"}
    assert evs[4][1] == {"type": "content_block_stop", "index": 0}
    md = evs[5][1]
    assert md["delta"] == {"stop_reason": "end_turn", "stop_sequence": None}
    assert md["usage"]["output_tokens"] == 2 and md["usage"]["input_tokens"] == 12


def test_stream_text_then_two_tool_calls_with_fragments():
    evs = run_stream([
        chunk({"content": "Let me look."}),
        chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                               "function": {"name": "read_file", "arguments": ""}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{\"path\":"}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": " \"a.txt\"}"}}]}),
        chunk({"tool_calls": [{"index": 1, "id": "call_2", "type": "function",
                               "function": {"name": "bash",
                                            "arguments": "{\"command\": \"ls\"}"}}]}),
        chunk({}, finish="tool_calls")])
    names = [e for e, _ in evs]
    assert names == ["message_start",
                     "content_block_start", "content_block_delta", "content_block_stop",
                     "content_block_start", "content_block_delta", "content_block_delta",
                     "content_block_stop",
                     "content_block_start", "content_block_delta", "content_block_stop",
                     "message_delta", "message_stop"]
    assert evs[4][1] == {"type": "content_block_start", "index": 1, "content_block": {
        "type": "tool_use", "id": "call_1", "name": "read_file", "input": {}}}
    frags = [d["delta"] for e, d in evs if e == "content_block_delta" and d["index"] == 1]
    assert all(f["type"] == "input_json_delta" for f in frags)
    assert json.loads("".join(f["partial_json"] for f in frags)) == {"path": "a.txt"}
    assert evs[8][1]["content_block"]["id"] == "call_2" and evs[8][1]["index"] == 2
    assert json.loads(evs[9][1]["delta"]["partial_json"]) == {"command": "ls"}
    assert evs[-2][1]["delta"]["stop_reason"] == "tool_use"
    # Every start has its stop, with matching indexes, in order.
    starts = [d["index"] for e, d in evs if e == "content_block_start"]
    stops = [d["index"] for e, d in evs if e == "content_block_stop"]
    assert starts == stops == [0, 1, 2]


def test_stream_tool_call_name_arriving_after_the_id_is_held():
    evs = run_stream([
        chunk({"tool_calls": [{"index": 0, "id": "c", "function": {"arguments": "{\"a\""}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": ":1}"}}]}),
        chunk({}, finish="tool_calls")])
    start = [d for e, d in evs if e == "content_block_start"][0]
    assert start["content_block"]["name"] == "f"
    frags = "".join(d["delta"]["partial_json"] for e, d in evs if e == "content_block_delta")
    assert json.loads(frags) == {"a": 1}


def test_stream_length_is_max_tokens_and_empty_answer_still_well_formed():
    evs = run_stream([chunk({"content": "x"}), chunk({}, finish="length")])
    assert evs[-2][1]["delta"]["stop_reason"] == "max_tokens"
    evs = run_stream([chunk({}, finish="stop")])
    assert [e for e, _ in evs] == ["message_start", "message_delta", "message_stop"]


def test_stream_fail_is_an_error_event():
    tr = A.StreamTranslator("m")
    tr.start()
    ev = parse_sse(b"".join(tr.fail("overloaded_error", "busy")))
    assert ev == [("error", {"type": "error", "error": {"type": "overloaded_error",
                                                        "message": "busy"}})]
    assert tr.finish() == [] and tr.done


def test_sse_decoder_handles_crlf_splits_comments_and_plain_json():
    d = A.SSEDecoder()
    items = d.feed(b": keepalive\r\n\r\ndata: {\"a\"")
    assert items == [("comment", "keepalive")]
    items = d.feed(b": 1}\r\n\r\ndata: [DONE]\n\n")
    assert items == [("data", "{\"a\": 1}"), ("data", "[DONE]")]
    d2 = A.SSEDecoder()
    assert d2.feed(b'{"error": "model not found"}') == []
    assert json.loads(d2.leftover()) == {"error": "model not found"}
    assert not d2.saw_sse


def test_errors_and_status_mapping():
    assert A.map_status(400) == (400, "invalid_request_error")
    assert A.map_status(401) == (401, "authentication_error")
    assert A.map_status(403) == (403, "permission_error")
    assert A.map_status(404) == (404, "not_found_error")
    assert A.map_status(413) == (413, "request_too_large")
    assert A.map_status(429) == (429, "rate_limit_error")
    assert A.map_status(500) == (500, "api_error")
    assert A.map_status(503) == (529, "overloaded_error")
    assert A.map_status(418) == (418, "invalid_request_error")
    assert A.error_body("api_error", "boom", "req_1") == {
        "type": "error", "error": {"type": "api_error", "message": "boom"},
        "request_id": "req_1"}
    assert A.upstream_message(b'{"error": {"message": "nope"}}') == "nope"
    assert A.upstream_message(b'{"error": "plain"}') == "plain"
    assert A.upstream_message(b'{"detail": "d"}') == "d"
    assert A.upstream_message(b"not json") == "not json"


def test_estimate_counts_text_tools_and_images():
    small = A.estimate_tokens({"messages": [{"role": "user", "content": "hi"}]})
    big = A.estimate_tokens({"messages": [{"role": "user", "content": "x" * 4000}],
                             "tools": [{"type": "function", "function": {"name": "f"}}]})
    img = A.estimate_tokens({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "u"}}]}]})
    assert 0 < small < 20 and big > 1000 and img >= A.IMAGE_TOKEN_ESTIMATE


# ------------------------------------------------------ the front endpoints

KEY = "anth-test-key"


@pytest.fixture
def front_app(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from codai.config import ConfigManager
    cm = ConfigManager(str(tmp_path))
    cm.load()
    cm.config.server.port = 18777
    cm.auth_data.setdefault("tokens", []).append({"id": 1, "name": "t", "token": KEY})
    cm.save_auth()
    from codai.frontproxy.app import build_app
    app = build_app(cm.config, config_dir=str(tmp_path))
    front = app.state.front
    state = types.SimpleNamespace(calls=[], reply=None, models=["coder-model"],
                                  released=0)

    async def _collect(headers):
        return ("ok", {"object": "list", "data": [
            {"id": "Org/Coder-Model-GGUF", "alias": m} for m in state.models]})
    monkeypatch.setattr(front, "collect_models", _collect)

    async def _proxy(request):
        body = json.loads(await request.body())
        state.calls.append({"path": request.url.path, "body": body,
                            "auth": request.headers.get("authorization"),
                            "x-api-key": request.headers.get("x-api-key")})
        status, ctype, parts, headers = state.reply

        async def _it():
            if hasattr(parts, "__aiter__"):
                async for p in parts:
                    yield p
            else:
                for p in parts:
                    yield p

        async def _rel():
            state.released += 1
        # What the proxy returns: a ManagedStream whose on_close gives back
        # what the request held. Nobody sends it but the Messages handler, so
        # the handler must run it -- once.
        from codai.api.disconnect import ManagedStream
        return ManagedStream(_it(), status_code=status, media_type=ctype,
                             headers=headers or {}, on_close=_rel)
    monkeypatch.setattr(front, "proxy", _proxy)
    return TestClient(app), state, front


def _sse_chunks(*chunks):
    return [b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks] + [b"data: [DONE]\n\n"]


REQ = {"model": "coder-model", "max_tokens": 100,
       "messages": [{"role": "user", "content": "hello"}]}


def test_endpoint_non_stream_with_x_api_key(front_app):
    c, st, _ = front_app
    st.reply = (200, "application/json", [json.dumps({
        "choices": [{"message": {"content": "hi there"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2}}).encode()], None)
    r = c.post("/v1/messages?beta=true", json=REQ,
               headers={"x-api-key": KEY, "anthropic-version": "2023-06-01",
                        "anthropic-beta": "some-future-beta-2099-01-01"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["content"] == [{"type": "text", "text": "hi there"}]
    assert d["model"] == "coder-model" and d["stop_reason"] == "end_turn"
    assert r.headers["request-id"].startswith("req_")
    call = st.calls[0]
    assert call["path"] == "/v1/chat/completions"
    assert call["auth"] == f"Bearer {KEY}" and call["x-api-key"] is None
    assert call["body"]["messages"] == [{"role": "user", "content": "hello"}]
    assert st.released == 1


def test_endpoint_accepts_bearer_and_refuses_bad_keys(front_app):
    c, st, _ = front_app
    st.reply = (200, "application/json", [json.dumps({
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()], None)
    assert c.post("/v1/messages", json=REQ,
                  headers={"Authorization": f"Bearer {KEY}"}).status_code == 200
    for h in ({}, {"x-api-key": "wrong"}, {"Authorization": "Bearer wrong"}):
        r = c.post("/v1/messages", json=REQ, headers=h)
        assert r.status_code == 401
        d = r.json()
        assert d["type"] == "error" and d["error"]["type"] == "authentication_error"
    r = c.post("/v1/messages/count_tokens", json=REQ, headers={"x-api-key": "wrong"})
    assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
    # The OpenAI endpoints keep their own 401 shape.
    r = c.post("/v1/chat/completions", json={"model": "m", "messages": []})
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"


def test_endpoint_unknown_model_is_not_found(front_app):
    c, st, _ = front_app
    r = c.post("/v1/messages", json=dict(REQ, model="claude-sonnet-4-5"),
               headers={"x-api-key": KEY})
    assert r.status_code == 404
    assert r.json()["error"]["type"] == "not_found_error"
    assert "claude-sonnet-4-5" in r.json()["error"]["message"]
    assert st.calls == []
    # The id and its short name resolve as well as the alias.
    st.reply = (200, "application/json", [json.dumps({
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()], None)
    for name in ("Org/Coder-Model-GGUF", "coder-model-gguf"):
        assert c.post("/v1/messages", json=dict(REQ, model=name),
                      headers={"x-api-key": KEY}).status_code == 200


def test_endpoint_invalid_body(front_app):
    c, _, _ = front_app
    r = c.post("/v1/messages", content=b"{nope", headers={"x-api-key": KEY,
                                                          "content-type": "application/json"})
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    r = c.post("/v1/messages", json={"model": "coder-model"}, headers={"x-api-key": KEY})
    assert r.status_code == 400


def test_endpoint_maps_busy_and_rate_limits(front_app):
    c, st, _ = front_app
    st.reply = (503, "application/json",
                [b'{"error": "Server busy: the generation queue is full"}'],
                {"retry-after": "7"})
    r = c.post("/v1/messages", json=REQ, headers={"x-api-key": KEY})
    assert r.status_code == 529
    assert r.json()["error"] == {"type": "overloaded_error",
                                 "message": "Server busy: the generation queue is full"}
    assert r.headers["retry-after"] == "7" and r.headers["x-should-retry"] == "true"
    st.reply = (429, "application/json", [b'{"error": {"message": "slow down"}}'],
                {"retry-after": "3"})
    r = c.post("/v1/messages", json=dict(REQ, stream=True), headers={"x-api-key": KEY})
    assert r.status_code == 429 and r.json()["error"]["type"] == "rate_limit_error"
    assert r.headers["retry-after"] == "3"


def test_endpoint_stream_relays_events_and_pings(front_app):
    c, st, _ = front_app
    wait = {"id": "chatcmpl-wait", "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": "loading"}, "finish_reason": None}],
            "x_queue_info": {"status": "loading", "message": "loading"}}
    compacting = {"id": "chatcmpl-1", "object": "chat.completion.chunk",
                  "choices": [{"index": 0, "delta": {"content": "compacting history"},
                               "finish_reason": None}],
                  "x_compaction": {"status": "compacting", "message": "compacting history"}}
    parts = [b": waiting for GPU\n\n", b"data: " + json.dumps(wait).encode() + b"\n\n",
             b"data: " + json.dumps(compacting).encode() + b"\n\n"]
    parts += _sse_chunks(
        chunk({"content": "Hi"}),
        chunk({"tool_calls": [{"index": 0, "id": "call_9", "function": {
            "name": "bash", "arguments": "{\"command\":\"pwd\"}"}}]}),
        chunk({}, finish="tool_calls"),
        chunk(usage={"prompt_tokens": 9, "completion_tokens": 4}))
    st.reply = (200, "text/event-stream", parts, None)
    r = c.post("/v1/messages", json=dict(REQ, stream=True, tools=[
        {"name": "bash", "input_schema": {"type": "object", "properties": {}}}]),
        headers={"Authorization": f"Bearer {KEY}"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    evs = parse_sse(r.content)
    names = [e for e, _ in evs]
    assert names[0] == "message_start"
    assert names[1:4] == ["ping", "ping", "ping"]         # keepalives, not content
    assert names[4:] == ["content_block_start", "content_block_delta", "content_block_stop",
                         "content_block_start", "content_block_delta", "content_block_stop",
                         "message_delta", "message_stop"]
    assert "loading" not in r.text and "compacting" not in r.text
    assert evs[-2][1]["delta"]["stop_reason"] == "tool_use"
    assert evs[-2][1]["usage"]["input_tokens"] == 9
    body = st.calls[0]["body"]
    assert body["stream"] is True and body["tools"][0]["function"]["name"] == "bash"
    assert st.released == 1


def test_endpoint_stream_upstream_error_becomes_error_event(front_app):
    c, st, _ = front_app
    st.reply = (200, "text/event-stream",
                [b": queued\n\n", b'data: {"error":"engine#0 unreachable: boom"}\n\n'], None)
    evs = parse_sse(c.post("/v1/messages", json=dict(REQ, stream=True),
                           headers={"x-api-key": KEY}).content)
    assert [e for e, _ in evs] == ["message_start", "ping", "error"]
    assert evs[-1][1]["error"]["message"] == "engine#0 unreachable: boom"
    # A body that is not SSE at all after the 200 was committed.
    st.reply = (200, "text/event-stream", [b'{"detail": "Model not found"}'], None)
    evs = parse_sse(c.post("/v1/messages", json=dict(REQ, stream=True),
                           headers={"x-api-key": KEY}).content)
    assert evs[-1] == ("error", {"type": "error", "error": {
        "type": "api_error", "message": "Model not found"}})
    # A stream cut before the model said why it stopped is not a clean end.
    st.reply = (200, "text/event-stream",
                [b"data: " + json.dumps(chunk({"content": "half"})).encode() + b"\n\n"], None)
    evs = parse_sse(c.post("/v1/messages", json=dict(REQ, stream=True),
                           headers={"x-api-key": KEY}).content)
    assert evs[-1][0] == "error" and "message_stop" not in [e for e, _ in evs]


def test_endpoint_stream_answered_as_json_is_replayed_as_events(front_app):
    c, st, _ = front_app
    st.reply = (200, "application/json", [json.dumps({
        "choices": [{"message": {"content": "whole"}, "finish_reason": "stop"}]}).encode()], None)
    evs = parse_sse(c.post("/v1/messages", json=dict(REQ, stream=True),
                           headers={"x-api-key": KEY}).content)
    assert [e for e, _ in evs] == ["message_start", "content_block_start",
                                   "content_block_delta", "content_block_stop",
                                   "message_delta", "message_stop"]


def test_count_tokens_estimates_without_an_engine(front_app):
    c, st, _ = front_app
    r = c.post("/v1/messages/count_tokens?beta=true", json={
        "model": "coder-model", "system": "sys",
        "messages": [{"role": "user", "content": "x" * 400}]},
        headers={"x-api-key": KEY})
    assert r.status_code == 200, r.text
    assert set(r.json()) == {"input_tokens"} and r.json()["input_tokens"] > 100
    assert r.headers["x-coderai-token-count"] == "estimate"
    assert st.calls == []                 # a count never goes through the queue
    r = c.post("/v1/messages/count_tokens", json={"model": "nope", "messages": []},
               headers={"x-api-key": KEY})
    assert r.status_code == 404


def test_count_tokens_uses_the_engine_tokenizer(front_app, monkeypatch):
    c, st, front = front_app
    from codai.frontproxy.registry import Engine
    e = Engine(id=0, gpu=None, port=1, name="nvidia", backend="nvidia")
    front.registry.add(e)
    front.registry.update_state(0, healthy=True, loaded_models=["coder-model"])
    seen = {}

    class _R:
        status_code = 200

        def json(self):
            return {"input_tokens": 4242, "method": "tokenizer"}

    async def _post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, body=json, headers=headers)
        return _R()
    monkeypatch.setattr(front._short, "post", _post)
    r = c.post("/v1/messages/count_tokens", json={
        "model": "coder-model", "messages": [{"role": "user", "content": "hi"}]},
        headers={"x-api-key": KEY})
    assert r.json() == {"input_tokens": 4242}
    assert r.headers["x-coderai-token-count"] == "tokenizer"
    assert seen["url"].endswith("/v1/chat/count_tokens")
    assert seen["body"]["messages"] == [{"role": "user", "content": "hi"}]
    assert seen["headers"].get("authorization") == f"Bearer {KEY}"
    assert "x-api-key" not in {k.lower() for k in seen["headers"]}


# ------------------------------------------------------- the engine count route

def test_engine_count_uses_a_loaded_backend(monkeypatch):
    from codai.api import count_tokens as ct

    class _Backend:
        def count_chat_tokens(self, messages, tools=None):
            self.got = (messages, tools)
            return 77
    be = _Backend()
    mm = types.SimpleNamespace(backend=be)
    msgs, images = ct._text_only([{"role": "user", "content": [
        {"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "u"}}]}])
    assert msgs == [{"role": "user", "content": "a"}] and images == 1
    assert ct.count_with_backend(mm, msgs, None) == 77

    class _Tok:
        def apply_chat_template(self, messages, **kw):
            assert kw["tokenize"] and kw["add_generation_prompt"]
            return [1, 2, 3]
    mm2 = types.SimpleNamespace(backend=types.SimpleNamespace(tokenizer=_Tok()))
    assert ct.count_with_backend(mm2, msgs, None) == 3
    assert ct.count_with_backend(types.SimpleNamespace(backend=object()), msgs, None) is None


def test_engine_count_route_estimates_when_not_loaded(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from codai.api import count_tokens as ct
    monkeypatch.setattr(ct, "_loaded_manager", lambda model: None)
    app = FastAPI()
    app.include_router(ct.router)
    r = TestClient(app).post("/v1/chat/count_tokens", json={
        "model": "m", "messages": [{"role": "user", "content": "hello"}]})
    assert r.status_code == 200 and r.json()["method"] == "estimate"
    mm = types.SimpleNamespace(backend=types.SimpleNamespace(
        count_chat_tokens=lambda m, t=None: 11))
    monkeypatch.setattr(ct, "_loaded_manager", lambda model: mm)
    r = TestClient(app).post("/v1/chat/count_tokens", json={
        "model": "m", "messages": [{"role": "user", "content": "hello"}]})
    assert r.json()["input_tokens"] == 11 and r.json()["method"] == "tokenizer"


def test_llamasrv_count_reads_url_and_never_restarts(monkeypatch):
    from codai.backends.llamasrv import LlamaSrvBackend
    be = LlamaSrvBackend.__new__(LlamaSrvBackend)
    be._url = None
    be._bearer = ""
    assert be.count_chat_tokens([{"role": "user", "content": "x"}]) is None
    calls = []

    class _R:
        def __init__(self, d):
            self.status_code, self._d = 200, d

        def json(self):
            return self._d

    def _post(url, json=None, headers=None, timeout=None):
        calls.append((url, json))
        if url.endswith("/apply-template"):
            return _R({"prompt": "<s>user: x\nassistant:"})
        return _R({"tokens": [1, 2, 3, 4, 5]})
    import requests
    monkeypatch.setattr(requests, "post", _post)
    be._url = "http://127.0.0.1:9"
    assert be.count_chat_tokens([{"role": "user", "content": "x"}],
                                tools=[{"type": "function"}]) == 5
    assert calls[0][0].endswith("/apply-template") and calls[0][1]["tools"]
    assert calls[1][1]["parse_special"] is True


# ------------------------------------------- through the real proxy, fake engine

def test_through_the_real_proxy_to_a_fake_engine(tmp_path, monkeypatch):
    """No proxy stub: the translated request runs the front's own
    chat/completions path (routing, queue, keepalive relay) to an engine
    answered by an httpx mock, streamed and not."""
    import httpx
    from fastapi.testclient import TestClient
    from codai.config import ConfigManager
    from codai.frontproxy.registry import Engine
    cm = ConfigManager(str(tmp_path))
    cm.load()
    cm.config.server.port = 18778
    cm.auth_data.setdefault("tokens", []).append({"id": 1, "name": "t", "token": KEY})
    cm.save_auth()
    from codai.frontproxy.app import build_app
    app = build_app(cm.config, config_dir=str(tmp_path))
    front = app.state.front
    e = Engine(id=0, gpu=None, port=1, name="nvidia", backend="nvidia")
    front.registry.add(e)
    front.registry.update_state(0, healthy=True, loaded_models=["coder-model"])

    async def _collect(headers):
        return ("ok", {"data": [{"id": "coder-model"}]})
    monkeypatch.setattr(front, "collect_models", _collect)
    seen = []

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        seen.append((req.url.path, body, req.headers.get("authorization")))
        if body.get("stream"):
            sse = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in [
                chunk({"content": "streamed"}), chunk({}, finish="stop"),
                chunk(usage={"prompt_tokens": 3, "completion_tokens": 1})]) + b"data: [DONE]\n\n"
            return httpx.Response(200, stream=httpx.ByteStream(sse),
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, stream=httpx.ByteStream(json.dumps({
            "choices": [{"message": {"content": "plain"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1}}).encode()),
            headers={"content-type": "application/json"})
    mock = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(front, "_lc", lambda engine, path="": mock)

    c = TestClient(app)
    r = c.post("/v1/messages", json=REQ, headers={"x-api-key": KEY})
    assert r.status_code == 200, r.text
    assert r.json()["content"] == [{"type": "text", "text": "plain"}]
    assert seen[-1][0] == "/v1/chat/completions" and seen[-1][2] == f"Bearer {KEY}"
    r = c.post("/v1/messages", json=dict(REQ, stream=True), headers={"x-api-key": KEY})
    evs = parse_sse(r.content)
    names = [n for n, _ in evs if n != "ping"]
    assert names == ["message_start", "content_block_start", "content_block_delta",
                     "content_block_stop", "message_delta", "message_stop"], names
    assert [d for n, d in evs if n == "content_block_delta"][0]["delta"]["text"] == "streamed"
    assert seen[-1][1]["stream_options"] == {"include_usage": True}
    # Nothing is left held once the answers are done.
    assert not e.active


def test_a_silent_upstream_gets_pings(front_app, monkeypatch):
    """Prompt processing or hidden thinking sends nothing for a long time; the
    client still hears a ping every PING_IDLE_S."""
    import asyncio
    from codai.frontproxy import anthropic_routes as R
    monkeypatch.setattr(R, "PING_IDLE_S", 0.05)
    c, st, _ = front_app

    class _Slow:
        def __init__(self, parts):
            self.parts = parts

        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            await asyncio.sleep(0.2)
            for p in self.parts:
                yield p
    st.reply = (200, "text/event-stream",
                _Slow(_sse_chunks(chunk({"content": "late"}), chunk({}, finish="stop"))), None)
    evs = parse_sse(c.post("/v1/messages", json=dict(REQ, stream=True),
                           headers={"x-api-key": KEY}).content)
    names = [e for e, _ in evs]
    assert names[0] == "message_start" and names[1] == "ping"
    assert names[-1] == "message_stop" and "content_block_delta" in names
    assert st.released == 1


# ----------------------------------------- model names for Anthropic clients

CATALOGUE = [
    {"id": "qwen4-35b-a3b-atx-24gb", "alias": "qwen4-35b-a3b", "type": "text",
     "capabilities": ["text_generation", "tool_calling"], "max_model_len": 131072},
    {"id": "/AI/guffcache/qwen4-atx/Qwen4.gguf", "alias": "qwen4-35b-a3b", "type": "text",
     "capabilities": ["text_generation"], "max_model_len": 131072},   # same model by path
    {"id": "mistral-5-nano", "type": "text", "capabilities": ["text_generation"],
     "max_model_len": None},
    {"id": "/AI/guffcache/only-a-path.gguf", "type": "text",
     "capabilities": ["text_generation"]},
    {"id": "BAAI/bge-m3", "type": "embedding", "capabilities": ["embedding"]},
    {"id": "Z-Image-Turbo", "type": "image", "capabilities": ["image_generation"]},
    {"id": "whisper0", "type": "audio", "capabilities": ["speech_to_text"]},
]


def test_alias_scheme_round_trip():
    assert A.ALIAS_PREFIX == "claude-coderai-"
    assert A.anthropic_alias("qwen4-35b-a3b") == "claude-coderai-qwen4-35b-a3b"
    assert A.anthropic_alias("claude-coderai-x") == "claude-coderai-x"
    assert A.real_model("claude-coderai-qwen4-35b-a3b") == "qwen4-35b-a3b"
    assert A.real_model("qwen4-35b-a3b") == "qwen4-35b-a3b"          # real names work
    assert A.real_model("claude-coderai-") == "claude-coderai-"
    assert A.real_model("claude-sonnet-4-5") == "claude-sonnet-4-5"
    b = A.anthropic_to_openai({"model": "claude-coderai-mistral-5-nano", "max_tokens": 1,
                               "messages": [{"role": "user", "content": "q"}]})
    assert b["model"] == "mistral-5-nano"


def test_anthropic_model_list_shape_and_filter():
    out = A.anthropic_model_list(CATALOGUE)
    assert [m["id"] for m in out["data"]] == ["claude-coderai-qwen4-35b-a3b",
                                             "claude-coderai-mistral-5-nano"]
    q = out["data"][0]
    assert q == {"type": "model", "id": "claude-coderai-qwen4-35b-a3b",
                 "display_name": "qwen4-35b-a3b", "created_at": "1970-01-01T00:00:00Z",
                 "max_input_tokens": 131072, "max_tokens": 32768, "context_window": 131072}
    m = out["data"][1]
    assert m["max_input_tokens"] is None and m["max_tokens"] is None
    assert out["has_more"] is False
    assert out["first_id"] == "claude-coderai-qwen4-35b-a3b"
    assert out["last_id"] == "claude-coderai-mistral-5-nano"
    assert all(x["id"].startswith("claude") for x in out["data"])


def test_anthropic_model_list_pages():
    data = [{"id": f"m{i}", "type": "text", "capabilities": ["text_generation"]}
            for i in range(5)]
    p1 = A.anthropic_model_list(data, limit=2)
    assert [m["id"] for m in p1["data"]] == ["claude-coderai-m0", "claude-coderai-m1"]
    assert p1["has_more"] is True
    p2 = A.anthropic_model_list(data, limit="2", after_id=p1["last_id"])
    assert [m["id"] for m in p2["data"]] == ["claude-coderai-m2", "claude-coderai-m3"]
    p3 = A.anthropic_model_list(data, limit=2, after_id=p2["last_id"])
    assert [m["id"] for m in p3["data"]] == ["claude-coderai-m4"] and not p3["has_more"]
    back = A.anthropic_model_list(data, limit=2, before_id="claude-coderai-m4")
    assert [m["id"] for m in back["data"]] == ["claude-coderai-m2", "claude-coderai-m3"]
    assert back["has_more"] is True
    assert A.anthropic_model_list(data, limit=1000)["has_more"] is False
    for bad in (0, 1001, "x"):
        with pytest.raises(A.AnthropicRequestError):
            A.anthropic_model_list(data, limit=bad)


@pytest.fixture
def models_app(front_app, monkeypatch):
    c, st, front = front_app

    async def _collect(headers):
        return ("ok", {"object": "list", "data": CATALOGUE})
    monkeypatch.setattr(front, "collect_models", _collect)
    return c, st, front


def test_v1_models_for_claude_code_and_unchanged_for_openai(models_app):
    c, st, _ = models_app
    # What Claude Code 2.1.357 sends on discovery (measured).
    r = c.get("/v1/models?limit=1000", headers={
        "Authorization": f"Bearer {KEY}", "anthropic-version": "2023-06-01",
        "User-Agent": "claude-code/2.1.357"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert set(d) == {"data", "has_more", "first_id", "last_id"}
    assert [m["id"] for m in d["data"]] == ["claude-coderai-qwen4-35b-a3b",
                                           "claude-coderai-mistral-5-nano"]
    assert d["data"][0]["display_name"] == "qwen4-35b-a3b"
    # x-api-key works here too, and a bad key is refused in Anthropic's shape.
    assert c.get("/v1/models", headers={"x-api-key": KEY,
                                        "anthropic-version": "2023-06-01"}).status_code == 200
    r = c.get("/v1/models", headers={"x-api-key": "wrong", "anthropic-version": "2023-06-01"})
    assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
    r = c.get("/v1/models", headers={"Authorization": f"Bearer {KEY}",
                                     "anthropic-version": "2023-06-01"},
              params={"limit": 5000})
    assert r.status_code == 400 and r.json()["type"] == "error"
    # An OpenAI client (no anthropic-version): the list exactly as before.
    r = c.get("/v1/models", headers={"Authorization": f"Bearer {KEY}"})
    assert r.status_code == 200
    assert r.json() == {"object": "list", "data": CATALOGUE}
    # x-api-key alone is not an OpenAI credential: unchanged refusal.
    r = c.get("/v1/models", headers={"x-api-key": KEY})
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"


def test_messages_and_count_tokens_accept_the_alias(models_app):
    c, st, _ = models_app
    st.reply = (200, "application/json", [json.dumps({
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()], None)
    r = c.post("/v1/messages", json=dict(REQ, model="claude-coderai-mistral-5-nano"),
               headers={"x-api-key": KEY})
    assert r.status_code == 200, r.text
    assert r.json()["model"] == "claude-coderai-mistral-5-nano"   # echoed as asked
    assert st.calls[-1]["body"]["model"] == "mistral-5-nano"      # the real model ran
    r = c.post("/v1/messages", json=dict(REQ, model="qwen4-35b-a3b"),
               headers={"x-api-key": KEY})
    assert r.status_code == 200 and st.calls[-1]["body"]["model"] == "qwen4-35b-a3b"
    r = c.post("/v1/messages", json=dict(REQ, model="claude-coderai-nope"),
               headers={"x-api-key": KEY})
    assert r.status_code == 404
    r = c.post("/v1/messages/count_tokens", headers={"x-api-key": KEY}, json={
        "model": "claude-coderai-qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.json()["input_tokens"] > 0


def test_system_entries_inside_messages():
    """Claude Code (2.1.357, with its mid-conversation betas) sends its
    environment block as a role:system entry after the first user turn; it
    was refused with a 400, and the CLI then turned its optional features off
    for the rest of the session."""
    b = A.anthropic_to_openai({"model": "m", "max_tokens": 9, "system": "main", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "context"}]},
        {"role": "system", "content": [{"type": "text", "text": "# Environment"}]},
        {"role": "assistant", "content": "ok"},
        {"role": "system", "content": "tools changed"},
        {"role": "user", "content": "go"}]})
    m = b["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "user"]
    assert m[0]["content"] == "main"                              # head unchanged
    assert m[1]["content"] == "context\n\n<system-reminder>\n# Environment\n</system-reminder>"
    assert m[3]["content"] == "<system-reminder>\ntools changed\n</system-reminder>"
    lead = A.anthropic_to_openai({"model": "m", "messages": [
        {"role": "system", "content": "extra"}, {"role": "user", "content": "q"}]})
    assert lead["messages"][0] == {"role": "system", "content": "extra"}
    both = A.anthropic_to_openai({"model": "m", "system": "main", "messages": [
        {"role": "system", "content": "extra"}, {"role": "user", "content": "q"}]})
    assert both["messages"][0] == {"role": "system", "content": "main\n\nextra"}
