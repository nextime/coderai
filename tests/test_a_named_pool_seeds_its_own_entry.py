# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""A model in a NAMED pool reaches its pod with its whole entry.

A model whose runpod block says `pool: <name>` is served from the pool keyed
`pool:<name>`. No models.json entry answers to that key, and the text-model
backend created the pool without the model's entry, so the pool looked itself
up by its key, found nothing, and seeded its pods with an entry built from the
download URL alone: `{path, backend, alias}`. That entry has no engine block,
so the pod launched llama-server without the model's extra_args, and a model
that needs a companion table refused to load:

    check_tensor_dims: tensor 'per_layer_token_embd.weight' not found
    (missing Qwen4 N-gram table: pass --ple <path-to-qwen4_ple_*.gguf>)

on every card, one rented pod after another. The model's real entry did reach
the pod, as a "sibling" of the pool -- the exclude-self check compares ids, and
the empty entry had none -- but the seeder cut its URL to a bare file name no
pod has, and the empty entry was registered first under the same alias.

The image, the binary and the arguments were all fine: the same image with
the same command line loads the model on a local card.
"""
import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codai.api import runpod_worker as rw

URL = "https://files.example/models/Qwen4-ATX.gguf"
PLE = "https://files.example/models/qwen4_ple.gguf"
MMPROJ = "https://files.example/models/mmproj.gguf"
IMAGE = "ghcr.io/example/coderai-llamampere:1"


def _entry() -> dict:
    """A url-sourced llamampere model in a named pool, with a per-card rule."""
    return {
        "id": "beta", "alias": "beta", "backend": "runpod", "enabled": True,
        "model_type": "text_models", "n_ctx": 1048576,
        "path": URL, "mmproj": MMPROJ, "files": {"ple": PLE},
        "llamampere": {"ctx": 1048576,
                       "extra_args": "--jinja --ple {file:ple}",
                       "extra_env": "LLAMA_PLE_RESIDENT=1"},
        "runpod": {"engine": "coderai-llamampere", "image": IMAGE,
                   "served_model": "beta", "source": "url", "model_url": URL,
                   "pool": "beta", "mode": "pods", "gpu_count": 1,
                   "engine_by_gpu": [{"gpus": ["NVIDIA L40S"],
                                      "engine": "coderai-llamampere",
                                      "image": IMAGE}]},
    }


@pytest.fixture
def catalogue(monkeypatch):
    entry = _entry()
    import codai.models.manager as manager
    monkeypatch.setattr(manager, "_model_entry_for",
                        lambda name, engine=None: entry if name in ("beta",) else None)
    import codai.admin.routes as routes
    monkeypatch.setattr(routes, "config_manager",
                        types.SimpleNamespace(models_data={"text_models": [entry]}),
                        raising=False)
    monkeypatch.setattr(rw, "_account_hint", lambda: None)
    monkeypatch.setattr(rw, "engine_config_for_pod", lambda eng: {})
    return entry


def _seeds(pool) -> list:
    rule = pool.mcfg.engine_by_gpu[0]
    rule = dict(rule, index=0)
    mcfg, entry, path = pool._rule_view(rule)
    plan = rw.pod_plan(mcfg, pool.served, str(pool.model_key), path,
                       api_key="k", entry=entry, seed_entries=pool.seed_entries)
    return json.loads(plan["env"]["CODERAI_SEED_MODELS"])


def _pool(entry):
    acct = types.SimpleNamespace(
        network_volume_id="", network_volumes={}, global_volume_id="",
        volume_mount_path="", registry_auth_id="", deployment_id="t",
        data_center="", data_centers=[], default_gpu_type="")
    mcfg = rw.parse_model_runpod(entry["runpod"])
    pool = rw.RunpodPodPool("pool:beta", acct, mcfg, "beta", entry=entry)
    pool.seed_entries = rw.shared_pool_seed_entries("beta", entry.get("id") or "")
    return pool


def test_the_pod_is_told_the_whole_entry_once(catalogue):
    seeds = [s for s in _seeds(_pool(catalogue)) if s.get("alias") == "beta"]
    assert len(seeds) == 1, seeds
    s = seeds[0]
    assert s["path"] == URL
    assert "--ple {file:ple}" in s["llamampere"]["extra_args"]
    assert s["files"] == {"ple": PLE}
    assert s["mmproj"] == MMPROJ


def test_a_pooled_sibling_named_by_url_keeps_its_url():
    """The seeder takes a local file's basename; a URL is what the pod fetches."""
    out = json.loads(rw.seed_model_env(_entry(), "beta", "",
                                       engine="coderai-llamampere"))
    assert out[0]["path"] == URL


def test_a_local_file_still_travels_as_its_basename():
    e = _entry()
    e["path"] = "/AI/models/Qwen4-ATX.gguf"
    out = json.loads(rw.seed_model_env(e, "beta", "", engine="coderai-llamampere"))
    assert out[0]["path"] == "Qwen4-ATX.gguf"


def test_the_text_backend_hands_its_entry_to_a_named_pool(catalogue, monkeypatch):
    got = {}

    class Stop(Exception):
        pass

    def fake_get_pod_pool(key, acct, mcfg, served, shared=False, entry=None):
        got.update(key=key, entry=entry)
        raise Stop

    monkeypatch.setattr(rw, "get_pod_pool", fake_get_pod_pool)
    monkeypatch.setattr(rw, "model_runpod_block", lambda name: catalogue["runpod"])
    from codai.backends.runpod import RunpodBackend
    acct = types.SimpleNamespace(enabled=True)
    with pytest.raises(Stop):
        RunpodBackend(acct).load_model("beta")
    assert got["key"] == "pool:beta"
    assert got["entry"] is not None and got["entry"].get("llamampere")
