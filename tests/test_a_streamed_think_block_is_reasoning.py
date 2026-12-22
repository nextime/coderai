"""A stream that opens with <think> is thinking, whatever the model is called.

The proxy backend puts a pod's separated thought back as <think>...</think> so
the streaming gate can split it out live -- but the gate's switch read the
model's name, and `qwen-38-next-chat` does not match `qwen3`, so the whole thought
went to the client as answer text (Aruba, 2026-11-27).
"""
import asyncio
import json
import types

from codai.api import text as T


class _Mgr:
    model_name = "qwen-38-next-chat"
    backend = object()

    def __init__(self, chunks):
        self.chunks = chunks

    async def generate_chat_stream(self, **kw):
        for c in self.chunks:
            yield c

    def get_context_size(self):
        return 524288

    def get_last_usage(self):
        return {}


def _run(chunks, active=False, backend=None, **kw):
    mgr = _Mgr(chunks)
    if backend is not None:
        mgr.backend = backend

    async def go():
        out = []
        async for ev in T.stream_chat_response(
                messages=[{"role": "user", "content": "ciao"}], model_name="qwen-38-next-chat",
                max_tokens=64, temperature=0.0, top_p=1.0, stop=[], tools=None,
                current_manager=mgr, tool_parser=None, reasoning_active=active, **kw):
            out.append(ev)
        return out
    events = asyncio.run(go())
    reasoning, content = "", ""
    for ev in events:
        if not ev.startswith("data: ") or ev.strip() == "data: [DONE]":
            continue
        try:
            obj = json.loads(ev[6:])
        except Exception:
            continue
        for ch in obj.get("choices") or []:
            d = ch.get("delta") or {}
            reasoning += d.get("reasoning_content") or ""
            content += d.get("content") or ""
    return reasoning, content


def test_a_think_block_opening_the_stream_goes_to_reasoning():
    r, c = _run(["<think>", "Devo rispondere ", "in italiano.", "</think>", "Ciao!"])
    assert "Devo rispondere in italiano." in r
    assert c.strip() == "Ciao!" and "<think>" not in c


def test_a_plain_answer_is_untouched():
    r, c = _run(["Ciao", ", come stai?"])
    assert r == "" and c == "Ciao, come stai?"


def test_a_think_tag_quoted_mid_answer_stays_text():
    r, c = _run(["Il tag ", "<think> apre il ragionamento."])
    assert r == "" and "<think>" in c


OFF = {"chat_template_kwargs": {"enable_thinking": False}}
ON = {"chat_template_kwargs": {"enable_thinking": True}}


def _llama_server():
    from codai.backends.llamasrv import LlamaSrvBackend
    return types.SimpleNamespace(separates_reasoning=LlamaSrvBackend.separates_reasoning)


def test_an_answer_with_thinking_off_is_not_reasoning():
    """`qwen3` in the name made the gate start inside a thought, so the whole
    answer went to the reasoning field and the content stayed empty."""
    r, c = _run(["Rosso", " e blu."], active=True, backend=_llama_server(), passthrough=OFF)
    assert r == "" and c == "Rosso e blu."


def test_a_model_that_thinks_anyway_is_still_split():
    r, c = _run(["<think>", "Vediamo.", "</think>", "Rosso."], active=True,
                backend=_llama_server(), passthrough=OFF)
    assert "Vediamo." in r and c.strip() == "Rosso."


def test_a_backend_that_does_not_separate_keeps_the_gate():
    """A template that pre-fills <think> sends the thought bare."""
    r, c = _run(["Vediamo.", "</think>", "Rosso."], active=True, passthrough=OFF)
    assert "Vediamo." in r and c.strip() == "Rosso."
    r, c = _run(["Vediamo.", "</think>", "Rosso."], active=True,
                backend=_llama_server(), passthrough=ON)
    assert "Vediamo." in r and c.strip() == "Rosso."
