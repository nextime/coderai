# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""``POST /v1/chat/count_tokens``: how many prompt tokens a chat request is.

Asked by the front for Anthropic's ``/v1/messages/count_tokens``, and usable
directly with any chat/completions body. The count is exact -- the model's own
chat template and tokenizer -- when the model is ALREADY LOADED here on a
backend that can tokenize (llama-server / llamAmpere, vLLM, an in-process
transformers tokenizer). Otherwise it is an estimate, and the answer says so
(``"method": "estimate"``). Nothing is loaded, evicted or queued for a count.
"""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter()


def _text_only(messages) -> tuple:
    """(messages with image parts removed, number of images removed).

    A tokenizer endpoint cannot see images; they are counted with the flat
    estimate instead, so the total stays close."""
    out, images = [], 0
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            texts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") == "text":
                    texts.append(p.get("text") or "")
                elif isinstance(p, dict) and p.get("type") == "image_url":
                    images += 1
            m = dict(m)
            m["content"] = "\n\n".join(texts)
        if m.get("tool_calls"):
            from codai.api.text import _normalize_tool_call_arguments
            m = dict(m)
            m["tool_calls"] = _normalize_tool_call_arguments(m["tool_calls"])
        out.append(m)
    return out, images


def _loaded_manager(model: str):
    """The loaded model manager for ``model``, or None. Never loads."""
    from codai.models.manager import multi_model_manager as mmm
    if mmm is None or not model:
        return None
    models = getattr(mmm, "models", None) or {}
    if model in models:
        return models[model]
    try:
        key = mmm.resolve_model_name(model)
    except Exception:
        key = None
    if key and key in models:
        return models[key]
    try:
        ck = mmm._resolve_config_key(model)
    except Exception:
        ck = None
    if ck and ck in models:
        return models[ck]
    return None


def count_with_backend(mm, messages, tools) -> Optional[int]:
    """Exact count from a loaded model's backend or tokenizer, or None."""
    backend = getattr(mm, "backend", None)
    fn = getattr(backend, "count_chat_tokens", None)
    if callable(fn):
        n = fn(messages, tools)
        if isinstance(n, int):
            return n
    tok = getattr(backend, "tokenizer", None)
    if tok is not None and hasattr(tok, "apply_chat_template"):
        try:
            kw = {"tokenize": True, "add_generation_prompt": True}
            if tools:
                kw["tools"] = tools
            ids = tok.apply_chat_template(messages, **kw)
            if hasattr(ids, "get") and not isinstance(ids, list):
                ids = ids.get("input_ids", ids)
            return len(ids)
        except Exception:
            return None
    return None


@router.post("/v1/chat/count_tokens",
             summary="Count the prompt tokens of a chat request (tokenizer if loaded, else estimate)")
async def chat_count_tokens(request: Request):
    from codai.anthropic_messages import IMAGE_TOKEN_ESTIMATE, estimate_tokens
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": {"message": "the body is not valid JSON",
                                       "type": "invalid_request_error"}}, status_code=400)
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        return JSONResponse({"error": {"message": "messages: field required",
                                       "type": "invalid_request_error"}}, status_code=400)
    model = str(body.get("model") or "")
    mm = _loaded_manager(model)
    if mm is not None:
        msgs, images = _text_only(body["messages"])
        try:
            n = await asyncio.wait_for(
                asyncio.to_thread(count_with_backend, mm, msgs, body.get("tools")),
                timeout=10.0)
        except Exception:
            n = None
        if isinstance(n, int):
            return {"input_tokens": n + IMAGE_TOKEN_ESTIMATE * images,
                    "method": "tokenizer", "model": model}
    return {"input_tokens": estimate_tokens(body), "method": "estimate", "model": model}
