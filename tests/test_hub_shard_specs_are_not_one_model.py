"""Two models named by Hub shard patterns are one model only when the specs are equal.

The fuzzy "already loaded" match compares the last path segment with ``.gguf``
dropped, and every shard set named ``org/repo:IQ3_S/*`` (or ``.../*.gguf``)
ends in ``*``. So a second entry -- another repo, or the same repo pinned to
other cards -- was answered by the first one's pod and never rented its own
(Aruba, 2026-12-15: a test entry for an RTX PRO 6000 answered in 1 s from the
A40 that was serving another entry).
"""

import codai.models.manager as M

A = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S/*"
B = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S/*.gguf"
C = "other-org/Another-Model-GGUF:Q4_K_M/*"


def _manager(monkeypatch):
    mm = M.MultiModelManager()
    monkeypatch.setattr(mm, "load_model", lambda name, *a, **k: name)
    monkeypatch.setattr(M, "_model_is_remote", lambda *a, **k: False)
    mm.set_default_model(A, config={"load_mode": "on-request"})
    for spec in (A, B, C):
        mm.config[spec] = {"load_mode": "on-request"}
    monkeypatch.setattr(mm, "is_allowed_model", lambda *a, **k: True)
    monkeypatch.setattr(mm, "ensure_vram_for", lambda *a, **k: None)
    monkeypatch.setattr(mm, "ensure_host_ram_for", lambda *a, **k: None)
    running = object()
    mm.models[A] = running
    return mm, running


def test_the_same_spec_finds_the_running_model(monkeypatch):
    mm, running = _manager(monkeypatch)
    assert mm.request_model(A, "text").get("model_object") is running


def test_another_pattern_is_another_model(monkeypatch):
    mm, running = _manager(monkeypatch)
    for spec in (B, C):
        out = mm.request_model(spec, "text")
        assert out.get("model_object") is not running, (spec, out)


def test_what_counts_as_a_hub_spec():
    assert M._is_hub_spec(A) and M._is_hub_spec(C)
    assert M._is_hub_spec("org/repo:mmproj-F16.gguf")
    for name in ("org/repo", "/AI/m.gguf", "~/m.gguf", "https://h:8080/x.gguf",
                 "image:org/Model", "gemma-3-Q4_0", ""):
        assert not M._is_hub_spec(name), name
