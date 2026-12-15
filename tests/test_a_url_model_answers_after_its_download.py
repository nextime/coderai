# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""A model named by URL keeps answering to its alias after it is downloaded.

A text model whose path is a URL is fetched into the cache at registration,
and from then on it is registered under the cached FILE
(`<sha256(url)>_<name>`), not the URL. Its alias still points at the URL. So
the first request loaded the model, and every request after it was refused:

    Model 'https://<host>/<private path>/Qwen4-ATX.gguf' is not available.
    Use one of: /workspace/cache/<sha>_Qwen4-ATX.gguf, ..., extractio-beta

-- on a rented pod, after its 20-minute boot, with the private download URL
echoed back to the caller. Measured on Aruba 2026-12-15 (L40S, Qwen4 on
llamAmpere): the warm-up and one image request answered, then nothing did.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import codai.models.manager as M
from codai.models.cache import url_cache_filename

URL = "https://files.example/private-token-123/qwen4/Qwen4-ATX.gguf"


def _manager(monkeypatch, url=URL):
    mm = M.MultiModelManager()
    cached = "/workspace/cache/" + url_cache_filename(url)
    # The download itself: what set_default_model gets back once the URL is fetched.
    monkeypatch.setattr(mm, "load_model", lambda name, *a, **k: cached)
    monkeypatch.setattr(M, "_model_is_remote", lambda *a, **k: False)
    mm.set_default_model(url, config={"load_mode": "on-request"})
    mm.set_model_alias("beta", url)
    return mm, cached


def test_the_model_is_registered_under_its_cache_file(monkeypatch):
    mm, cached = _manager(monkeypatch)
    assert mm.default_model == cached


def test_the_url_its_alias_points_at_is_still_allowed(monkeypatch):
    mm, _ = _manager(monkeypatch)
    assert mm.is_allowed_model(URL, "text") is True


def test_another_url_is_not_allowed_by_accident(monkeypatch):
    mm, _ = _manager(monkeypatch)
    assert mm.is_allowed_model("https://files.example/other/Qwen4-ATX.gguf", "text") is False


def test_a_refusal_never_shows_a_url(monkeypatch):
    mm, _ = _manager(monkeypatch)
    out = mm.request_model("https://files.example/private-token-123/x/other.gguf", "text")
    err = out.get("error") or ""
    assert "is not available" in err
    assert "private-token-123" not in err and "https://" not in err
    assert "other.gguf" in err


def test_the_cache_writes_and_finds_the_same_name():
    """The download and every lookup agree on the file a URL lands in."""
    assert url_cache_filename(URL).endswith("_Qwen4-ATX.gguf")
    assert url_cache_filename("https://h/x/model?sig=abc").endswith("_model.bin")


def test_a_loaded_url_model_is_found_by_its_cache_file(monkeypatch):
    """The second request must reuse the running model, not reload it.

    Loaded under the URL, asked for by the cache file (what the alias
    resolves to once downloaded): before, that missed, evicted the running
    model as "another" one, and relaunched the server for every request."""
    mm, cached = _manager(monkeypatch)
    mm.config[cached] = {"load_mode": "on-request"}
    mm.config[URL] = {"load_mode": "on-request"}
    running = object()
    mm.models[URL] = running
    out = mm.request_model(cached, "text")
    assert out.get("model_object") is running, out
    out = mm.request_model("beta", "text")
    assert out.get("model_object") is running, out
