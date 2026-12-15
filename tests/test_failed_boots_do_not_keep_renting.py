"""A failed pod boot is retried only when another card can change the outcome,
and an orphaned pod its pool will never take is ended at once.

Aruba, 2026-12-15. A Qwen4 model whose engine refused to load (a missing
argument -- the same on every card) was retried on a second and third card per
request, with the model disabled and the client gone: seven pods, each paying an
image pull and a 33 GB download to fail in 3 s. And a pod rented on the old
image just before an upgrade was refused by its own pool ("it runs ...0.6.131,
this pool runs ...0.6.133") every 15 s for ~30 minutes, billing with no owner,
until the stale-pod reaper took it.
"""
import time
import types

import pytest

from codai.api import runpod_worker as rw

LLAMAMPERE_MISSING_PLE = (
    "Model 'x' failed to load: llama-server exited (code 1) before becoming ready. "
    "E common_fit_params: encountered an error while trying to fit params to free "
    "device memory: check_tensor_dims: tensor 'per_layer_token_embd.weight' not "
    "found (missing Qwen4 N-gram table: pass --ple <path-to-qwen4_ple_*.gguf>)")


# ---------------------------------------------------------------- bug 2: retries

@pytest.mark.parametrize("text,dep", [
    (LLAMAMPERE_MISSING_PLE, False),                       # "free device memory" is not OOM
    ("Unknown backend: cpu", False),
    ("ValueError: unsupported architecture qwen9", False),
    ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", True),
    ("ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed", True),
    ("No available memory for the cache blocks", True),
    ("llama_model_load: failed to allocate CUDA0 buffer", True),
])
def test_only_memory_failures_depend_on_the_card(text, dep):
    assert rw.load_failure_is_card_dependent(text) is dep


def _pool(entries):
    p = rw.RunpodPodPool.__new__(rw.RunpodPodPool)
    p.model_key = "pool:beta"
    p.served = "beta"
    return p


def test_a_model_that_cannot_load_anywhere_is_not_retried(monkeypatch):
    monkeypatch.setattr(rw, "_model_entry", lambda n: {"enabled": True})
    exc = rw._model_cannot_load_error()("refused", card_dependent=False)
    assert "another card" in _pool({})._no_retry_reason(exc)


def test_an_out_of_memory_load_still_tries_a_bigger_card(monkeypatch):
    monkeypatch.setattr(rw, "_model_entry", lambda n: {"enabled": True})
    exc = rw._model_cannot_load_error()("oom", card_dependent=True)
    assert _pool({})._no_retry_reason(exc) == ""


def test_a_boot_that_never_came_up_is_retried(monkeypatch):
    """Capacity and dead machines are the retry's real job: leave them alone."""
    monkeypatch.setattr(rw, "_model_entry", lambda n: {"enabled": True})
    from codai.api.runpod_client import RunpodError
    assert _pool({})._no_retry_reason(RunpodError("no port after 900s")) == ""


def test_a_model_disabled_during_the_boot_is_not_retried(monkeypatch):
    monkeypatch.setattr(rw, "_model_entry", lambda n: {"enabled": False})
    from codai.api.runpod_client import RunpodError
    assert "disabled" in _pool({})._no_retry_reason(RunpodError("no port"))


def test_an_unknown_model_does_not_count_as_disabled(monkeypatch):
    monkeypatch.setattr(rw, "_model_entry", lambda n: {})
    assert _pool({})._model_disabled() is False


def test_the_warm_up_raises_the_classified_error():
    src = open(rw.__file__).read()
    assert "raise _model_cannot_load_error()(" in src
    assert "stop = self._no_retry_reason(exc)" in src


# ------------------------------------------------- bug 3: orphans refused by pool

def _registry(monkeypatch, entries):
    monkeypatch.setattr(rw, "_registry_update", lambda _fn: dict(entries))
    monkeypatch.setattr(rw, "_is_this_process", lambda _info: False)


def _entry(proc, image="img:old"):
    t = time.time() - 600
    return {"pool": "pool:beta", "proc": proc, "created": t, "at": t,
            "url": "https://1.2.3.4:5", "image": image, "port": 8000,
            "hourly_usd": 1.09}


@pytest.fixture
def killed(monkeypatch):
    seen = []
    monkeypatch.setattr(rw, "_terminate_unreachable_survivor",
                        lambda pid, reason="": seen.append((str(pid), reason)) or True)
    monkeypatch.setattr(rw, "_pod_health_ok", lambda *a, **k: False)
    return seen


def test_an_orphan_on_an_image_its_pool_no_longer_runs_is_ended(killed, monkeypatch, capsys):
    _registry(monkeypatch, {"orphan": _entry("offered-for-adoption")})
    got = rw.find_shared_pod("pool:beta", image="img:new", boot_window_s=3000.0)
    assert got == (None, "", "", 0.0)
    assert killed == [("orphan", "orphan refused by its pool")]
    assert "will never take it" in capsys.readouterr().out


def test_a_live_owners_pod_is_only_not_adopted(killed, monkeypatch, capsys):
    """A sibling engine that has not reloaded yet still owns its pod."""
    _registry(monkeypatch, {"livepod": _entry("2041-abcdef")})
    rw.find_shared_pod("pool:beta", image="img:new", boot_window_s=3000.0)
    assert killed == []
    assert "not adopting pod livepod" in capsys.readouterr().out


def test_an_orphan_on_the_right_image_is_not_killed(killed, monkeypatch):
    _registry(monkeypatch, {"orphan": _entry("offered-for-adoption", image="img:new")})
    rw.find_shared_pod("pool:beta", image="img:new", boot_window_s=3000.0)
    assert killed == []


def test_an_orphan_on_a_card_no_rule_takes_is_ended(killed, monkeypatch):
    e = _entry("offered-for-adoption"); e["gpu"] = "RTX 3070"
    _registry(monkeypatch, {"orphan": e})
    rw.find_shared_pod("pool:beta", boot_window_s=3000.0,
                       kit_for_gpu=lambda card: None)
    assert [k[0] for k in killed] == ["orphan"]
