"""A model whose path is a URL keeps its settings once it is loaded by its cache file.

A rented pod is seeded with the entry (path = the URL), fetches the weights into
the cache as ``<sha256(url)>_<file name>`` and loads the model by that local file.
No entry answered to that name, so the engine block was never read: llamAmpere
started without the entry's ``--ple {file:ple}`` and refused the model
("missing Qwen4 N-gram table"), on four pods in a row (Aruba, 2026-12-15).
This runs the real backend and the real override path; only the downloads and
the server launch are faked.
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codai.models import manager as M

URL = "https://files.example.test/pm/T0K/qwen4-atx/Qwen4-ATX.gguf"
PLE = "https://files.example.test/pm/T0K/qwen4-atx/ple.gguf"
MMPROJ = "https://files.example.test/pm/T0K/qwen4-atx/mmproj.gguf"


def _cache_name(url):
    return f"{hashlib.sha256(url.encode()).hexdigest()}_{url.rsplit('/', 1)[-1]}"


@pytest.fixture
def pod(tmp_path, monkeypatch):
    entry = {"path": URL, "alias": "beta-q4", "backend": "llamampere", "n_ctx": 1048576,
             "model_type": "text_models", "model_types": ["text_models", "vision_models"],
             "files": {"ple": PLE}, "mmproj": MMPROJ,
             "llamampere": {"ctx": 1048576, "parallel": 1,
                            "extra_args": "--jinja --ple {file:ple} --no-mmproj-offload",
                            "extra_env": "LLAMA_PLE_RESIDENT=1"}}
    # the pool's entry, then the same entry seeded again as its own sibling (path = file name)
    sibling = dict(entry, path=URL.rsplit("/", 1)[-1])
    monkeypatch.setenv("CODERAI_SEED_MODELS", json.dumps([entry, sibling]))
    monkeypatch.setattr(M, "_SEED_CACHE", None)
    from codai.admin import routes as admin_routes
    monkeypatch.setattr(admin_routes, "config_manager", None, raising=False)

    files = {}
    for u in (URL, PLE, MMPROJ):
        f = tmp_path / "cache" / _cache_name(u)
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(b"GGUF")
        files[u] = str(f)
    import codai.models.cache as cache
    monkeypatch.setattr(cache, "load_model", lambda p, *a, **k: files.get(p))
    return files


def test_cache_file_answers_to_its_entry(pod):
    for name in (pod[URL], Path(pod[URL]).name):
        e = M._model_entry_for(name, engine="llamampere")
        assert e and e.get("alias") == "beta-q4", name
        assert "{file:ple}" in e["llamampere"]["extra_args"]


def test_a_plain_local_file_is_not_matched_by_a_stranger(pod):
    assert M._model_entry_for("/models/Qwen4-ATX-other.gguf", engine="llamampere") is None


def test_launch_from_the_cache_file_gets_the_entry_arguments(pod, monkeypatch):
    from codai.api import llamasrv_worker
    from codai.backends.llamasrv import LlamaSrvBackend
    from codai.config import LlamAmpereConfig
    seen = {}

    def ensure_service(cfg, **kw):
        seen["cfg"], seen["kw"] = cfg, kw
        return "http://127.0.0.1:1", ""

    monkeypatch.setattr(llamasrv_worker, "ensure_service", ensure_service)
    b = LlamaSrvBackend(LlamAmpereConfig())
    b.load_model(pod[URL], n_ctx=1048576)
    cfg = seen["cfg"]
    assert cfg.extra_args == f"--jinja --ple {pod[PLE]} --no-mmproj-offload"
    assert cfg.extra_env == "LLAMA_PLE_RESIDENT=1"
    assert seen["kw"]["mmproj"] == pod[MMPROJ]
    assert seen["kw"]["model_file"] == pod[URL]
