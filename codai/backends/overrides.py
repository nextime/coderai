# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Per-model blocks laid over a global engine config.

The global ``vllm``/``ktransformers`` sections are templates; a model's own
``vllm``/``kt`` block in models.json sets what differs for THAT model —
parallelism, the machines it spans, memory fraction, extra flags. Only the
listed fields may be overridden: a model must never redirect the engine to a
different install, venv or service.
"""

import dataclasses

VLLM_FIELDS = ("ctx", "gpu", "gpu_memory_utilization",
               # How much cache the share learner must leave this model, and how
               # many full-length requests of its window that cache has to hold.
               "kv_target_gb", "kv_min_concurrency",
               "tensor_parallel_size",
               "pipeline_parallel_size", "distributed_executor_backend", "ray_address",
               "ray_port", "nodes", "nodes_ready_timeout_s", "max_num_seqs", "dtype",
               "quantization", "extra_args", "extra_env",
               # Speed levers, per model because they trade against each other
               # differently for each one: a bigger prefill batch buys
               # time-to-first-token out of the KV cache, prefix caching pays
               # only where prompts repeat, and ngram drafting pays only where
               # the answer quotes the prompt.
               "max_num_batched_tokens", "prefix_caching",
               "speculative", "speculative_tokens",
               # Which parser reads this model's tool-call syntax. Per model,
               # because the syntax belongs to the model family and one install
               # serves several.
               "tool_call_parser", "reasoning_parser",
               # Per model, so the one checkpoint with a byte-level vocabulary can
               # ask for token ids without changing what every other vLLM model
               # reports (see VllmConfig.return_token_ids).
               "return_token_ids")

KT_FIELDS = ("ctx", "kt_weight_path", "nnodes", "dist_init_addr", "tp_size", "nodes",
             "extra_args", "extra_env")


def apply(cfg, block: dict, fields: tuple, label: str = ""):
    """``cfg`` with the allowed keys of ``block`` replaced; logs what changed."""
    if not isinstance(block, dict) or not block:
        return cfg
    overrides = {}
    for k in fields:
        if k not in block:
            continue
        v = block[k]
        if v in (None, ""):
            continue
        cur = getattr(cfg, k, None)
        if isinstance(cur, bool):
            v = str(v).strip().lower() in ("1", "true", "yes", "on") if isinstance(v, str) else bool(v)
        elif isinstance(cur, int):
            try:
                v = int(v)
            except (TypeError, ValueError):
                continue
        elif isinstance(cur, float):
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
        overrides[k] = v
    if not overrides:
        return cfg
    try:
        out = dataclasses.replace(cfg, **overrides)
    except Exception as exc:
        print(f"[{label or 'engine'}] per-model overrides not applied: {exc}", flush=True)
        return cfg
    print(f"[{label or 'engine'}] per-model overrides: "
          + ", ".join(f"{k}={v!r}" for k, v in overrides.items()), flush=True)
    return out


def model_block(model_name: str, key: str) -> dict:
    """The named block of this model's models.json entry, or {}."""
    try:
        from codai.models.manager import _model_entry_for
        # The block's key is the engine's: when one file has an entry per
        # engine, read the entry pinned to this one.
        entry = _model_entry_for(model_name, engine=key) or {}
    except Exception:
        return {}
    b = entry.get(key)
    return b if isinstance(b, dict) else {}
