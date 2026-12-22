"""Swapping big models between engines that share one card.

Two engines on one GPU -- say Magnitude serving DeepSeek and a llama-server
serving Mistral -- each want the whole card. A Mistral request while DeepSeek is
answering has to wait for DeepSeek's answers in flight, take the card, and give
it back afterwards. What used to go wrong, rule by rule:

1. the race -- a request for a model already resident skipped the front's swap
   gate, so the gate swapped to Mistral while DeepSeek was mid-answer, the
   sibling waited 180 s for it and gave up, and new DeepSeek requests kept
   arriving through the same bypass and kept it busy;
2. the RAM check judged an MoE engine by "file minus free VRAM" (130 GB for a
   154 GB DeepSeek on a 24 GB card) instead of what it holds;
3. a model with no VRAM estimate skipped eviction altogether;
4. one card spelled two ways ("0" and "GPU-...") was two cards, a server that
   would not die was dropped from tracking, and a sibling asked for 2 GB
   evicted everything idle.

Everything here runs against fakes: no GPU, no engine, no subprocess.
"""

import asyncio
import os
import struct
import sys
import threading
import time
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codai.frontproxy.app import FrontProxy
from codai.frontproxy.engine_supervisor import (EngineSupervisor, canonical_cards,
                                                card_groups)
from codai.frontproxy.reqqueue import GpuSwapGate
from codai.models import host_ram as H
from codai.models import manager as M
from codai.models.manager import EvictionFailed, MultiModelManager, VramSwapTimeout


# --------------------------------------------------------------------------- #
#  1. the race, at the front
# --------------------------------------------------------------------------- #

def _pending(task):
    return not task.done()


def test_a_request_for_the_leaving_model_queues_and_never_bypasses():
    """DeepSeek is resident and answering; Mistral asks for the card. Mistral
    waits for DeepSeek's answer, and a DeepSeek request arriving meanwhile
    queues behind Mistral instead of refilling DeepSeek."""
    async def go():
        gate = GpuSwapGate(cap=10)
        # The gate's owner is stale (an embedder used it last); DeepSeek is
        # resident and runs beside it.
        await gate.acquire("embedder")
        gate.release("embedder")
        await gate.acquire("deepseek", resident=True)        # in flight
        assert gate.snapshot()["running_by"] == {"deepseek": 1}

        mistral = asyncio.ensure_future(gate.acquire("mistral"))
        await asyncio.sleep(0)
        assert _pending(mistral), "swapped while DeepSeek was mid-answer"

        ds2 = asyncio.ensure_future(gate.acquire("deepseek", resident=True))
        await asyncio.sleep(0)
        assert _pending(ds2), "a resident request refilled the model being drained"

        gate.release("deepseek")                               # answer done
        await asyncio.sleep(0)
        assert mistral.done() and gate.snapshot()["owner"] == "mistral"
        assert _pending(ds2)
        assert gate.is_leaving("deepseek")

        # A DeepSeek request whose health poll still lists it as loaded:
        # still not let through while Mistral holds the card.
        ds3 = asyncio.ensure_future(gate.acquire("deepseek", resident=True))
        await asyncio.sleep(0)
        assert _pending(ds3)

        gate.release("mistral")                                # swap back
        await asyncio.sleep(0)
        assert ds2.done() and ds3.done()
        assert gate.snapshot()["owner"] == "deepseek"
        assert not gate.is_leaving("deepseek")
        assert gate.is_leaving("mistral")
    asyncio.run(go())


def test_the_owner_drains_within_its_batch_cap_then_yields():
    async def go():
        gate = GpuSwapGate(cap=2)
        await gate.acquire("deepseek")                         # owner, served 1
        mistral = asyncio.ensure_future(gate.acquire("mistral"))
        await asyncio.sleep(0)
        await gate.acquire("deepseek", resident=True)          # served 2 = cap
        late = asyncio.ensure_future(gate.acquire("deepseek", resident=True))
        await asyncio.sleep(0)
        assert _pending(late) and _pending(mistral)
        gate.release("deepseek")
        await asyncio.sleep(0)
        assert _pending(mistral), "swapped with an answer still in flight"
        gate.release("deepseek")
        await asyncio.sleep(0)
        assert mistral.done() and _pending(late)
        gate.release("mistral")
        await asyncio.sleep(0)
        assert late.done()
    asyncio.run(go())


def test_co_resident_models_still_run_side_by_side_when_nobody_waits():
    """The reason the bypass existed: three embedders serving at once."""
    async def go():
        gate = GpuSwapGate(cap=10)
        for k in ("e1", "e2", "e3"):
            await asyncio.wait_for(gate.acquire(k, resident=True), 0.5)
        assert gate.snapshot()["running"] == 3
    asyncio.run(go())


def test_a_model_the_swap_left_alone_stops_leaving_after_a_later_poll():
    now = [100.0]
    gate = GpuSwapGate(cap=10, clock=lambda: now[0])

    async def go():
        await gate.acquire("embedder")
        gate.release("embedder")
        await gate.acquire("mistral")              # swap -> embedder leaving
        assert gate.is_leaving("embedder", poll_at=99.0)
        now[0] = 110.0
        gate.release("mistral")                    # Mistral answered: settled
        assert gate.is_leaving("embedder", poll_at=105.0), "poll predates settling"
        assert not gate.is_leaving("embedder", poll_at=111.0)
    asyncio.run(go())


def _front_stub():
    s = types.SimpleNamespace()
    s._model_info = lambda m: {}
    s._resident_on = lambda e, k: FrontProxy._resident_on(s, e, k)
    return s


def test_the_front_does_not_call_a_model_the_engine_is_evicting_resident():
    s = _front_stub()
    eng = types.SimpleNamespace(loaded_models={"deepseek"}, leaving_models=set(),
                                last_ok=1.0)
    gate = GpuSwapGate()
    assert FrontProxy._swap_resident(s, eng, "deepseek", gate)
    eng.leaving_models = {"deepseek"}
    assert not FrontProxy._resident_on(s, eng, "deepseek")
    assert not FrontProxy._swap_resident(s, eng, "deepseek", gate)


def test_a_resident_request_goes_through_the_gate_now():
    """_swap_acquire used to return None for a resident model -- uncounted,
    so a swap could not wait for it."""
    s = _front_stub()
    gate = GpuSwapGate()
    eng = types.SimpleNamespace(loaded_models={"deepseek"}, leaving_models=set(),
                                last_ok=1.0, remote=False, name="magnitude")
    s._computed_off_this_gpu = lambda e, m, p: False
    s._swap_gate_for = lambda e: gate
    s._swap_owner_key = lambda e, m, p: "deepseek"
    s._swap_resident = lambda e, k, g: FrontProxy._swap_resident(s, e, k, g)
    tok = asyncio.run(FrontProxy._swap_acquire(s, eng, "deepseek",
                                               "/v1/chat/completions", "POST"))
    assert tok == (gate, "deepseek")
    assert gate.snapshot()["running"] == 1


# --------------------------------------------------------------------------- #
#  1. the race, in the engine
# --------------------------------------------------------------------------- #

def _bare_manager():
    m = MultiModelManager.__new__(MultiModelManager)
    m.models = {}
    m.model_pools = {}
    m.models_in_vram = set()
    m._last_used = {}
    m._keep_resident = set()
    m._measured_vram_gb = {}
    m._external_vram_releasers = []
    m._external_busy = {}
    m._external_busy_lock = threading.RLock()
    m._active_in_vram = None
    m.current_model_key = None
    m.config = {}
    return m


def test_a_leaving_model_is_not_handed_out_and_a_request_waits_for_it():
    m = _bare_manager()
    m.models["deepseek"] = object()
    released = threading.Event()

    def evict():
        with m._leaving_mark("deepseek"):
            assert m.acquire_model_instance("deepseek") is None
            released.wait(2)
            m.models.pop("deepseek", None)

    t = threading.Thread(target=evict)
    t.start()
    time.sleep(0.05)
    assert m.leaving_models() == ["deepseek"]
    waited = []
    w = threading.Thread(target=lambda: waited.append(m._wait_while_leaving("deepseek")))
    w.start()
    time.sleep(0.05)
    assert w.is_alive(), "the request did not wait for the eviction"
    released.set()
    t.join(2)
    w.join(2)
    assert waited == [True] and "deepseek" not in m.models
    assert m.leaving_models() == []


def _evicting_manager(free, sizes, busy=()):
    """A manager whose card frees `sizes[key]` GB when `key` is evicted."""
    m = _bare_manager()
    state = {"free": free, "evicted": [], "busy": set(busy)}
    for i, k in enumerate(sizes):
        m.models[k] = object()
        m._last_used[k] = float(i)
    m._get_free_vram_gb = lambda *a, **k: state["free"]
    m._get_model_used_vram_gb = lambda k, *a, **kw: sizes.get(k, 0.0)
    m._evict_headroom_gb = lambda *a, **k: 0.0
    m._is_key_busy = lambda k: k in state["busy"]

    def _evict_one(k, reason=""):
        state["evicted"].append(k)
        state["free"] += sizes.get(k, 0.0)
        m.models.pop(k, None)
    m._evict_one = _evict_one
    return m, state


def test_the_busy_sweep_marks_the_model_leaving_while_it_waits():
    m, state = _evicting_manager(2.0, {"deepseek": 20.0}, busy={"deepseek"})
    seen = []

    def _wait(k, timeout=None):
        seen.append(m.is_leaving(k))
        state["busy"].discard(k)
        return True
    m._wait_until_idle = _wait
    m._evict_models_for_vram(18.0)
    assert seen == [True] and state["evicted"] == ["deepseek"]
    assert m.leaving_models() == []


# --------------------------------------------------------------------------- #
#  4c. a sibling frees what it is asked for, cheapest first
# --------------------------------------------------------------------------- #

def test_a_sibling_frees_only_what_was_asked():
    m, state = _evicting_manager(0.0, {"old": 10.0, "mid": 4.0, "new": 6.0})
    res = m.release_vram_for_sibling(8.0, wait_for_busy=True, wait_timeout=5)
    assert state["evicted"] == ["old"]
    assert set(m.models) == {"mid", "new"}
    assert res["freed_gb"] == 10.0 and res["timed_out"] == []


def test_equal_recency_goes_smallest_first_and_idle_before_busy():
    m, state = _evicting_manager(0.0, {"big": 9.0, "small": 3.0, "busy": 1.0},
                                 busy={"busy"})
    m._measured_vram_gb.update({"big": 9.0, "small": 3.0, "busy": 1.0})
    for k in m._last_used:
        m._last_used[k] = 5.0
    m._last_used["busy"] = 0.0          # oldest, but busy: still after the idle ones
    assert m._release_order(list(m.models)) == ["small", "big", "busy"]


def test_no_figure_keeps_the_old_meaning_every_idle_model():
    m, state = _evicting_manager(0.0, {"a": 1.0, "b": 1.0})
    m.release_vram_for_sibling(0.0)
    assert sorted(state["evicted"]) == ["a", "b"]


def test_a_busy_model_drains_instead_of_being_given_up_on():
    m, state = _evicting_manager(0.0, {"deepseek": 20.0}, busy={"deepseek"})
    seen = []

    def _wait(k, timeout=None):
        seen.append((m.is_leaving(k), timeout))
        state["busy"].discard(k)
        return True
    m._wait_until_idle = _wait
    res = m.release_vram_for_sibling(18.0, wait_for_busy=True, wait_timeout=3600)
    assert seen and seen[0][0] is True and seen[0][1] > 3000
    assert res["evicted"] == ["deepseek"] and res["timed_out"] == []


def test_a_model_still_serving_at_the_safety_limit_is_reported_not_evicted(capsys):
    m, state = _evicting_manager(0.0, {"deepseek": 20.0}, busy={"deepseek"})
    m._wait_until_idle = lambda k, timeout=None: False
    res = m.release_vram_for_sibling(18.0, wait_for_busy=True, wait_timeout=1)
    assert res["timed_out"] == ["deepseek"] and state["evicted"] == []
    assert "deepseek" in m.models
    assert "gpu_swap_wait_timeout_s" in capsys.readouterr().out


def test_the_default_safety_limit_is_generous_and_configurable(monkeypatch):
    assert M.DEFAULT_SWAP_WAIT_TIMEOUT_S >= 3600
    from codai.config import ServerConfig
    assert ServerConfig().gpu_swap_wait_timeout_s == M.DEFAULT_SWAP_WAIT_TIMEOUT_S


class _Resp:
    def __init__(self, data, code=200):
        self._d, self.status_code = data, code

    def json(self):
        return self._d


def test_the_requesting_engine_refuses_rather_than_loading_on_top():
    from codai.main import _cosite_release
    post = lambda *a, **k: _Resp({"freed_gb": 0.0, "timed_out": ["deepseek"]})
    with pytest.raises(VramSwapTimeout):
        _cosite_release(18.0, ["http://sib"], "", 7200.0, post=post)


def test_the_requesting_engine_asks_for_its_shortfall_and_whole_card_as_a_number():
    from codai.main import _WHOLE_CARD_GB, _cosite_release
    sent = []

    def post(url, json=None, **k):
        sent.append((json["needed_gb"], json["wait_timeout"], k["timeout"]))
        return _Resp({"freed_gb": 3.0})
    assert _cosite_release(2.5, ["http://sib"], "", 7200.0, post=post) == 3.0
    assert _cosite_release(float("inf"), ["http://sib"], "", 60.0, post=post) == 3.0
    assert sent[0][0] == 2.5 and sent[0][2] > 7200.0
    assert sent[1][0] == _WHOLE_CARD_GB


def test_the_shortfall_not_the_whole_load_reaches_the_sibling():
    m, state = _evicting_manager(4.0, {})
    asked = []

    def rel(gb):
        asked.append(gb)
        state["free"] += gb
        return gb
    m._external_vram_releasers = [rel]
    m._evict_models_for_vram(10.0)
    assert asked == [6.0]


def test_a_sibling_timeout_is_not_swallowed_into_a_warning():
    m, state = _evicting_manager(4.0, {})

    def rel(gb):
        raise VramSwapTimeout("still serving")
    m._external_vram_releasers = [rel]
    with pytest.raises(VramSwapTimeout):
        m._evict_models_for_vram(10.0)


# --------------------------------------------------------------------------- #
#  3. an unknown size takes the whole card
# --------------------------------------------------------------------------- #

def _sizing_manager(monkeypatch, entry, engine=None):
    m = _bare_manager()
    calls = []
    m._get_model_used_vram_gb = lambda *a, **k: 0
    m._total_vram_gb = lambda: 24.0
    m._get_free_vram_gb = lambda *a, **k: 1.0
    m._evict_models_for_vram = lambda gb, **kw: calls.append((gb, kw))
    monkeypatch.setattr(M, "_gguf_unreadable_reason", lambda *a: None)
    monkeypatch.setattr(M, "_model_entry_for", lambda k, engine="": dict(entry))
    monkeypatch.setattr(M, "_model_is_remote", lambda *a, **k: False)
    monkeypatch.setattr(M, "resolve_engine_backend", lambda n: engine)
    return m, calls


def test_an_unsized_model_on_a_card_sized_engine_evicts_the_whole_card(monkeypatch):
    m, calls = _sizing_manager(monkeypatch, {"backend": "llamasrv",
                                             "path": "unsloth/X-GGUF:*Q4*"})
    m.ensure_vram_for("unsloth/X-GGUF:*Q4*")
    assert len(calls) == 1
    gb, kw = calls[0]
    assert gb == 24.0 and kw["whole_card"] is True


def test_an_exl3_dir_on_a_managed_engine_counts_too(monkeypatch):
    m, calls = _sizing_manager(monkeypatch, {"backend": "strata", "path": "/AI/m-exl3"})
    m.ensure_vram_for("/AI/m-exl3")
    assert calls and calls[0][1]["whole_card"]


def test_an_unsized_in_process_model_is_still_left_alone(monkeypatch):
    m, calls = _sizing_manager(monkeypatch, {"path": "vosk-model-small"})
    m.ensure_vram_for("vosk-model-small")
    assert calls == []


def test_a_model_configured_off_the_gpu_is_left_alone(monkeypatch):
    for extra in ({"n_gpu_layers": 0}, {"device": "cpu"}, {"used_vram_gb": 0}):
        m, calls = _sizing_manager(monkeypatch, {"backend": "llamasrv", **extra})
        m.ensure_vram_for("x.gguf")
        assert calls == [], extra


def test_whole_card_eviction_runs_every_pass_and_asks_siblings_for_all():
    m, state = _evicting_manager(1.0, {"a": 5.0, "b": 5.0})
    asked = []
    m._external_vram_releasers = [lambda gb: asked.append(gb) or 0.0]
    m._evict_models_for_vram(24.0, whole_card=True)
    assert sorted(state["evicted"]) == ["a", "b"]
    assert asked == [float("inf")]


# --------------------------------------------------------------------------- #
#  4a. one physical card is one card, however it is spelled
# --------------------------------------------------------------------------- #

UUID = "GPU-1a2b3c4d-0000-1111-2222-333344445555"


def test_index_vendor_and_uuid_name_one_card():
    uu = [UUID]
    assert canonical_cards("0", uu) == canonical_cards(UUID, uu) \
        == canonical_cards("nvidia", uu) == frozenset({UUID.lower()})
    assert canonical_cards("radeon") == frozenset({"amd"})
    # Without a UUID list both fall back to the vendor, as _gpu_selectors does.
    assert canonical_cards("0") == canonical_cards("nvidia") == frozenset({"nvidia"})


def test_overlapping_engines_share_one_group_and_others_do_not():
    uu = [UUID, "GPU-ffff"]
    g = card_groups({"vllm": "0", "llamasrv": UUID, "magnitude": "nvidia",
                     "radeon": "amd"}, uu)
    assert g["vllm"] == g["llamasrv"] == g["magnitude"]
    assert g["radeon"] != g["vllm"]


def test_the_supervisor_gives_one_card_one_gate_and_all_siblings(monkeypatch):
    from codai.frontproxy import gpu_detect
    monkeypatch.setattr(gpu_detect, "nvidia_gpus", lambda: [{"uuid": UUID}])
    E = lambda name, port, sel: types.SimpleNamespace(
        name=name, port=port, role="engine", env={"CODERAI_ENGINE_GPUS": sel})
    engines = [E("vllm", 1, "0"), E("llamasrv", 2, UUID), E("magnitude", 3, "nvidia"),
               E("radeon", 4, "amd")]
    EngineSupervisor._set_cosited_urls(None, engines)
    groups = {e.name: e.env.get("CODERAI_GPU_GROUP") for e in engines}
    assert groups["vllm"] == groups["llamasrv"] == groups["magnitude"]
    assert sorted(engines[1].env["CODERAI_COSITED_URLS"].split(",")) == \
        ["http://127.0.0.1:1", "http://127.0.0.1:3"]
    assert "CODERAI_COSITED_URLS" not in engines[3].env


def test_the_front_keys_the_gate_by_the_card_group():
    s = types.SimpleNamespace(_swap_gates={}, _swap_cap=lambda: 10)
    mk = lambda sel: types.SimpleNamespace(role="engine", url="u", env={
        "CODERAI_COSITED_URLS": "x", "CODERAI_ENGINE_GPUS": sel,
        "CODERAI_GPU_GROUP": "gpu:" + UUID.lower()})
    assert FrontProxy._swap_gate_for(s, mk("0")) is FrontProxy._swap_gate_for(s, mk(UUID))


# --------------------------------------------------------------------------- #
#  4b. a server that will not die stays counted
# --------------------------------------------------------------------------- #

class _Stuck:
    def cleanup(self):
        raise EvictionFailed("llama-server for m did not exit")


def test_a_failed_stop_keeps_the_model_registered_and_raises(monkeypatch):
    monkeypatch.setattr(M, "_trim_cpu_ram", lambda: None)
    m = _bare_manager()
    obj = _Stuck()
    m.models["m"] = obj
    m.models_in_vram.add("m")
    m._last_used["m"] = 3.0
    m._measured_vram_gb["m"] = 20.0
    m._get_free_vram_gb = lambda *a, **k: 1.0
    m.record_history = lambda *a, **k: None
    with pytest.raises(EvictionFailed):
        m._evict_one("m")
    assert m.models["m"] is obj and "m" in m.models_in_vram
    assert m._measured_vram_gb["m"] == 20.0 and m._last_used["m"] == 3.0
    assert not m.is_leaving("m")


def test_eviction_goes_on_past_a_stuck_server_then_refuses_if_still_short():
    m, state = _evicting_manager(0.0, {"stuck": 20.0, "ok": 2.0})

    def _evict_one(k, reason=""):
        if k == "stuck":
            raise EvictionFailed("would not exit")
        state["free"] += 2.0
        m.models.pop(k, None)
    m._evict_one = _evict_one
    with pytest.raises(EvictionFailed):
        m._evict_models_for_vram(18.0)
    assert "ok" not in m.models and "stuck" in m.models


def test_a_pool_keeps_the_instance_whose_server_survived():
    pool = M.ModelInstancePool.__new__(M.ModelInstancePool)
    pool._lock = threading.Lock()
    ok = types.SimpleNamespace(cleanup=lambda: None)
    pool.instances = [ok, _Stuck()]
    pool.ref_counts = [0, 1]
    with pytest.raises(EvictionFailed):
        pool.cleanup_all()
    assert len(pool.instances) == 1 and isinstance(pool.instances[0], _Stuck)
    assert pool.ref_counts == [0]


def test_llamasrv_escalates_keeps_tracking_and_tells_the_backend(monkeypatch):
    import codai.api.llamasrv_worker as worker
    from codai.backends.llamasrv import LlamaSrvBackend
    from codai.config import LlamaSrvConfig
    from codai.models import spawned

    class Immortal:
        pid = 424242
        def poll(self): return None
        def terminate(self): pass
        def kill(self): pass
        def wait(self, timeout=None): raise RuntimeError("still running")

    killed = []
    monkeypatch.setattr(spawned, "hard_kill",
                        lambda pid=None, group=None, wait_s=10.0: killed.append(pid) or False)
    worker._services.clear()
    try:
        worker._services["llamasrv::m"] = {"proc": Immortal(), "port": 1,
                                           "url": "http://x", "key": ""}
        assert worker.stop_service("llamasrv::m") is False
        assert killed == [424242], "no hard kill of the process tree"
        assert "llamasrv::m" in worker._services and worker.is_running("llamasrv::m")
        be = LlamaSrvBackend(LlamaSrvConfig())
        be._svc_key = "llamasrv::m"
        be._url = "http://x"
        with pytest.raises(EvictionFailed):
            be.cleanup()
        assert be._url == "http://x"
    finally:
        worker._services.clear()


def test_managed_engines_escalate_and_keep_tracking_too(monkeypatch):
    import codai.api.managed_engine_worker as w
    from codai.models import spawned

    class Immortal:
        pid = 777
        def poll(self): return None
        def terminate(self): pass
        def kill(self): pass
        def wait(self, timeout=None): raise RuntimeError("still running")

    killed = []
    monkeypatch.setattr(spawned, "hard_kill",
                        lambda pid=None, group=None, wait_s=10.0: killed.append(pid) or False)
    monkeypatch.setattr(w, "engine_key", lambda cfg: "magnitude")
    svc = {"proc": Immortal(), "cfg": object(), "detached": False,
           "launch": types.SimpleNamespace(cgroup=None), "host": "127.0.0.1", "port": 1}
    w._services.clear()
    try:
        w._services["magnitude::m"] = svc
        assert w.stop_service("magnitude::m") is False
        assert killed == [777]
        assert w.is_running("magnitude::m")
    finally:
        w._services.clear()


# --------------------------------------------------------------------------- #
#  2. the RAM need these engines declare
# --------------------------------------------------------------------------- #

GB = 10 ** 9
GIB = 2 ** 30 / 10 ** 9      # decimal GB in a GiB


@pytest.fixture
def moe_file(tmp_path):
    """3 GB of experts and 1 GB of everything else (as a sparse file)."""
    p = tmp_path / "ds.gguf"

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    tensors = [("blk.0.ffn_up_exps.weight", 3 * GB), ("blk.0.attn_q.weight", 1 * GB)]
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 2) + struct.pack("<Q", 0)
    off = 0
    idx = b""
    for name, n in tensors:
        idx += s(name) + struct.pack("<I", 1) + struct.pack("<Q", n) \
            + struct.pack("<I", 0) + struct.pack("<Q", off)
        off += n
    body = head + idx
    body += b"\0" * ((-len(body)) % 32)
    with open(p, "wb") as f:
        f.write(body)
        f.truncate(len(body) + off)
    return str(p)


@pytest.fixture
def lookup_file(tmp_path):
    """3 GB of experts, 5 GB of per-layer token tables (DeepSeek V4.x Engram /
    Gemma 3n PLE) and 1 GB of everything else (as a sparse file)."""
    p = tmp_path / "engram.gguf"

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    tensors = [("blk.0.ffn_up_exps.weight", 3 * GB), ("per_layer_token_embd.weight", 5 * GB),
               ("blk.0.attn_q.weight", 1 * GB)]
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 3) + struct.pack("<Q", 0)
    off = 0
    idx = b""
    for name, n in tensors:
        idx += s(name) + struct.pack("<I", 1) + struct.pack("<Q", n) \
            + struct.pack("<I", 0) + struct.pack("<Q", off)
        off += n
    body = head + idx
    body += b"\0" * ((-len(body)) % 32)
    with open(p, "wb") as f:
        f.write(body)
        f.truncate(len(body) + off)
    return str(p)


def test_the_gguf_header_tells_experts_from_the_rest(moe_file):
    from codai.backends import gguf_mtp
    gguf_mtp._LAYOUT_CACHE.clear()
    total, experts = gguf_mtp.expert_split(moe_file)
    assert total == 4 * GB and experts == 3 * GB


def _ram_manager(monkeypatch, free_vram=0.5):
    m = _bare_manager()
    m._get_free_vram_gb = lambda *a, **k: free_vram
    for name in ("get_active_llamasrv_config", "get_active_llamampere_config",
                 "get_active_magnitude_config"):
        monkeypatch.setattr(M, name, lambda: types.SimpleNamespace(
            ram_tier="off", ram_cgroup="off", ram_cgroup_gb=0.0, ram_max_gb=0.0,
            LEGACY_ENGINE_KEYS=()))
    return m


@pytest.mark.parametrize("backend", ["llamasrv", "llamampere"])
def test_llama_server_declares_its_tier_plus_the_non_expert_spill(monkeypatch, moe_file,
                                                                 backend):
    from codai.backends import gguf_mtp
    gguf_mtp._LAYOUT_CACHE.clear()
    m = _ram_manager(monkeypatch, free_vram=0.5)
    ent = {"backend": backend, "path": moe_file, backend: {"ram_tier": "2048"}}
    need = m._declared_ram_need(ent, moe_file)
    tier_gb = 2048 / 1024
    # 1 GB non-expert, 0.5 GB fits the free VRAM -> 0.5 GB spills; experts stream.
    assert need.gb == pytest.approx(tier_gb + 0.5 / GIB + H.STAGING_GB, abs=0.01)
    assert need.basis == "declared"
    # Never "the file minus the free VRAM" (3.5 GB + staging here).
    assert need.gb < 4.0 - 0.5 + H.STAGING_GB


def test_per_layer_token_tables_are_not_counted_as_resident(lookup_file):
    from codai.backends import gguf_mtp
    gguf_mtp._LAYOUT_CACHE.clear()
    assert gguf_mtp.layout_split(lookup_file) == (9 * GB, 3 * GB, 5 * GB)
    assert gguf_mtp.expert_split(lookup_file) == (9 * GB, 3 * GB)


def test_a_lookup_table_is_not_host_ram_need(monkeypatch, lookup_file):
    """DeepSeek V4.1 Flash Engram: 84 of 223 GB is per_layer_token_embd, read
    row by row from the mapped file. Counted as non-expert weights it made a
    model that runs in ~50 GB declare 116 GB and be refused."""
    from codai.backends import gguf_mtp
    gguf_mtp._LAYOUT_CACHE.clear()
    m = _ram_manager(monkeypatch, free_vram=0.5)
    ent = {"backend": "llamampere", "path": lookup_file,
           "llamampere": {"ram_tier": "2048"}}
    need = m._declared_ram_need(ent, lookup_file)
    tier_gb = 2048 / 1024
    # only the 1 GB of other weights, minus 0.5 GB of free VRAM, spills
    assert need.gb == pytest.approx(tier_gb + 0.5 / GIB + H.STAGING_GB, abs=0.01)
    assert "per-layer token tables" in need.detail


def test_llama_server_prefers_a_measurement_and_a_fixed_cgroup(monkeypatch, moe_file):
    m = _ram_manager(monkeypatch)
    need = m._declared_ram_need({"backend": "llamasrv", "path": moe_file,
                                 "measured_ram_gb": 7.5}, moe_file)
    assert need.gb == 7.5 and need.basis == "measured"
    need = m._declared_ram_need({"backend": "llamasrv", "path": moe_file,
                                 "llamasrv": {"ram_cgroup": "on", "ram_cgroup_gb": 20}},
                                moe_file)
    assert need.basis == "cgroup" and need.gb == pytest.approx(20)


def test_a_group_that_fits_is_not_refused_over_units(monkeypatch, moe_file):
    """The budget is MemAvailable in GiB. A 50 GiB group declared as 53.7 was
    refused with 50.9 GiB to give (Flash-Next on llamAmpere, 62 GiB host)."""
    m = _ram_manager(monkeypatch)
    ent = {"backend": "llamampere", "path": moe_file,
           "llamampere": {"ram_cgroup": "on", "ram_cgroup_gb": 50}}
    m._host_ram_budget = lambda: H.budget(kernel_available_gb=54.9, floor_gb=4.0)
    assert m._self_sized_verdict(ent, moe_file) is True
    m._host_ram_budget = lambda: H.budget(kernel_available_gb=53.9, floor_gb=4.0)
    assert m._self_sized_verdict(ent, moe_file).gb == 50


def test_magnitude_declares_its_ram_max(monkeypatch):
    m = _ram_manager(monkeypatch)
    need = m._declared_ram_need({"backend": "magnitude",
                                 "magnitude": {"ram_max_gb": 40}}, "ds")
    assert need.gb == pytest.approx(40) and need.basis == "declared"
    need = m._declared_ram_need({"backend": "magnitude", "measured_ram_gb": 30,
                                 "magnitude": {"ram_max_gb": 40}}, "ds")
    assert need.gb == 30
    assert m._declared_ram_need({"backend": "magnitude"}, "ds") is True


def test_other_engines_are_untouched(monkeypatch):
    m = _ram_manager(monkeypatch)
    assert m._declared_ram_need({"backend": "nvidia"}, "x") is None


def test_the_ram_check_admits_a_big_moe_it_used_to_refuse(monkeypatch, moe_file):
    """The whole point of rule 2: 150 GB of file is not 150 GB of host RAM."""
    from codai.backends import gguf_mtp
    gguf_mtp._LAYOUT_CACHE.clear()
    monkeypatch.setattr(M, "_trim_cpu_ram", lambda: None)
    m = _ram_manager(monkeypatch, free_vram=0.5)
    entry = {"backend": "llamampere", "path": moe_file}
    m.config = {moe_file: entry}
    m._ram_admission_enabled = lambda: True
    m._get_model_used_vram_gb = lambda *a, **k: 150.0       # the file
    m._ram_cap_gb = lambda: None
    m._ram_admission_floor_gb = lambda: 4.0
    m._evict_idle_on_ram_enabled = lambda: False
    m._get_process_ram_gb = lambda: 0.0
    m._host_ram_budget = lambda: H.budget(kernel_available_gb=20.0, cap_gb=None,
                                          fleet_held_gb=0.0, floor_gb=4.0)
    m.unload_idle_models = lambda *a: None
    m.ensure_host_ram_for(moe_file)                          # no HostRamExhausted


# --------------------------------------------------------------------------- #
#  review follow-ups
# --------------------------------------------------------------------------- #

class _Boom(Exception):
    pass


@pytest.mark.parametrize("reply", [
    _Resp({"ok": True, "freed_gb": 0.0, "failed": ["deepseek"]}),
    _Resp({"ok": False, "error": "boom", "freed_gb": 0.0}),
    _Resp({}, code=500),
    "raise",
])
def test_a_sibling_that_could_not_release_refuses_the_load(reply):
    from codai.main import _cosite_release

    def post(*a, **k):
        if reply == "raise":
            raise _Boom("read timeout")
        return reply
    with pytest.raises(EvictionFailed):
        _cosite_release(float("inf"), ["http://sib"], "", 60.0, post=post)


def test_a_sibling_that_is_not_running_holds_nothing():
    import httpx
    from codai.main import _cosite_release

    def post(*a, **k):
        raise httpx.ConnectError("refused")
    assert _cosite_release(float("inf"), ["http://sib"], "", 60.0, post=post) == 0.0


def test_a_sibling_failure_is_not_swallowed_by_the_eviction_pass():
    m, state = _evicting_manager(4.0, {})

    def rel(gb):
        raise EvictionFailed("sibling server would not die")
    m._external_vram_releasers = [rel]
    with pytest.raises(EvictionFailed):
        m._evict_models_for_vram(10.0, whole_card=True)


def test_a_request_holding_the_model_can_ask_for_it_again_while_it_leaves():
    """A per-frame loop re-requesting its own model while an eviction waits for
    that loop: waiting would deadlock until the safety limit."""
    m = _bare_manager()
    obj = object()
    m.models["a"] = obj
    out = []

    def request():
        got = m.acquire_model_instance("a")          # the request holds A
        with m._leaving_mark("a"):                    # eviction picks A
            t0 = time.monotonic()
            out.append(m._wait_while_leaving("a"))
            out.append(time.monotonic() - t0)
            out.append(m.acquire_model_instance("a"))
        m.release_model_instance("a", got[0])
    t = threading.Thread(target=request)
    t.start()
    t.join(3)
    assert not t.is_alive()
    assert out[0] is False and out[1] < 0.5
    assert out[2] == (0, obj) and out[2][0].hold_token is not None
    # Somebody else still waits / is refused.
    with m._leaving_mark("a"):
        assert m.acquire_model_instance("a") is None


def test_the_leaving_wait_never_blocks_the_event_loop_and_never_hands_it_out():
    """On the loop it cannot wait, and returning would hand out a model being
    evicted with no reference on it: it refuses, retryably."""
    m = _bare_manager()
    m.models["a"] = object()
    m.model_aliases = {}

    async def on_loop():
        with m._leaving_mark("a"):
            for call in (lambda: m._wait_while_leaving("a"),
                         lambda: m.get_model_for_request("a")):
                try:
                    call()
                    return "handed out"
                except M.ModelLeaving:
                    pass
            return "refused"
    out = []
    t = threading.Thread(target=lambda: out.append(asyncio.run(on_loop())), daemon=True)
    t.start()
    t.join(2)
    assert not t.is_alive(), "blocked the event loop"
    assert out == ["refused"]


def test_a_request_for_a_leaving_model_queues_while_the_swap_runs(monkeypatch):
    """No front gate (one engine): the engine's wait IS the queue. It lasts as
    long as the leaving model's answers take, not a fixed 30 s."""
    monkeypatch.setattr(M, "LEAVING_WAIT_S", 0.3, raising=False)   # the old cap
    m = _bare_manager()
    m.models["a"] = object()
    m._is_key_busy = lambda k: True            # its answers are still running
    m._swap_wait_timeout_s = lambda: 60.0
    done = threading.Event()

    def evict():
        with m._leaving_mark("a"):
            done.wait(1.5)
    t = threading.Thread(target=evict)
    t.start()
    time.sleep(0.05)
    timer = threading.Timer(1.2, done.set)
    timer.start()
    assert m._wait_while_leaving("a") is True
    t.join(2)


def test_the_leaving_wait_still_ends_at_the_safety_limit():
    m = _bare_manager()
    m.models["a"] = object()
    m._swap_wait_timeout_s = lambda: 0.3
    out = []

    def call():
        with m._leaving_mark("a"):
            try:
                m._wait_while_leaving("a")
                out.append("returned")
            except M.ModelLeaving:
                out.append("refused")
    t = threading.Thread(target=call, daemon=True)
    t.start()
    t.join(3)
    assert out == ["refused"]


def test_a_cross_thread_release_removes_exactly_its_own_holder():
    """T2's reference released by T3 must not strip T1's hold."""
    m = _bare_manager()
    m.models["a"] = object()
    t1_ref, t2_ref, out = [], [], []
    t1_go = threading.Event()

    def t1():
        t1_ref.append(m.acquire_model_instance("a"))
        t1_go.wait(2)
        out.append(m._holds_key("a"))
    a = threading.Thread(target=t1)
    a.start()
    time.sleep(0.05)
    t2_go = threading.Event()

    def t2():                       # stays alive, so T3 cannot reuse its ident
        t2_ref.append(m.acquire_model_instance("a"))
        t2_go.wait(2)
    b = threading.Thread(target=t2)
    b.start()
    while not t2_ref:
        time.sleep(0.01)
    c = threading.Thread(target=lambda: m.release_model_instance("a", t2_ref[0][0]))
    c.start(); c.join()
    t1_go.set()
    a.join(2)
    t2_go.set()
    b.join(2)
    assert out == [True]


def test_holding_is_explicit_and_released_with_the_reference():
    """No stale holder: a reference taken in one thread and released in another
    leaves nobody holding it, and a reference taken on the event loop thread
    (shared by every request) makes nobody a holder."""
    m = _bare_manager()
    m.models["a"] = object()
    got = []
    t = threading.Thread(target=lambda: got.append(m.acquire_model_instance("a")))
    t.start(); t.join()
    r = threading.Thread(target=lambda: m.release_model_instance("a", got[0][0]))
    r.start(); r.join()
    assert m._holders_state()[0] == {}

    async def on_loop():
        got.append(m.acquire_model_instance("a"))
        return m._holds_key("a")
    assert asyncio.run(on_loop()) is False
    # ...and that anonymous reference is released cleanly from a thread.
    r = threading.Thread(target=lambda: m.release_model_instance("a", got[-1][0]))
    r.start(); r.join()
    assert m._holders_state()[0] == {}

    # A pooled thread that held and released does not hold afterwards.
    def pooled():
        with m.external_busy("a"):
            assert m._holds_key("a")
        got.append(m._holds_key("a"))
    t = threading.Thread(target=pooled)
    t.start(); t.join()
    assert got[-1] is False


def test_models_the_swap_left_alone_stop_leaving_once_the_owner_is_loaded():
    """Before: an embedder stayed leaving for the whole of the new owner's first
    answer (an hour on a long prompt)."""
    now = [100.0]
    gate = GpuSwapGate(cap=10, clock=lambda: now[0])

    async def go():
        await gate.acquire("embedder")
        gate.release("embedder")
        await gate.acquire("mistral")                 # still answering
        gate.note_owner_loaded(105.0)                 # a poll shows it loaded
        assert not gate.is_leaving("embedder", poll_at=106.0)
        # A poll from before the load proves nothing.
        gate2 = GpuSwapGate(cap=10, clock=lambda: now[0])
        await gate2.acquire("e")
        gate2.release("e")
        await gate2.acquire("m")
        gate2.note_owner_loaded(99.0)                 # predates the swap
        assert gate2.is_leaving("e", poll_at=106.0)
    asyncio.run(go())


def test_the_front_reports_the_owner_loaded_from_any_engine():
    s = _front_stub()
    gate = GpuSwapGate()
    calls = []
    gate.note_owner_loaded = lambda at: calls.append(at)
    gate._owner = "mistral"
    s.registry = types.SimpleNamespace(all=lambda: [
        types.SimpleNamespace(loaded_models={"mistral"}, leaving_models=set(),
                              last_ok=42.0, remote=False)])
    FrontProxy._note_owner_loaded(s, gate)
    assert calls == [42.0]


def test_unload_model_keeps_a_server_that_would_not_die(monkeypatch):
    monkeypatch.setattr(M, "_trim_cpu_ram", lambda: None)
    m = _bare_manager()
    obj = _Stuck()
    m.models["m"] = obj
    m._is_key_busy = lambda k: False
    assert m.unload_model("m") is False
    assert m.models["m"] is obj and "m" in m.models_in_vram


def test_whole_card_spares_models_that_hold_no_vram():
    m, state = _evicting_manager(1.0, {"cpu-stt": 0.0, "gpu": 5.0})
    m.config = {"cpu-stt": {"device": "cpu"}}
    m._keep_resident = set()
    m._evict_models_for_vram(24.0, whole_card=True)
    assert state["evicted"] == ["gpu"] and "cpu-stt" in m.models


@pytest.mark.parametrize("args", ["-ngl 0", "--n-gpu-layers=0", "-c 4096 --gpu-layers 0"])
def test_an_unsized_model_forced_to_cpu_by_extra_args_is_left_alone(monkeypatch, args):
    m, calls = _sizing_manager(monkeypatch, {"backend": "llamasrv",
                                             "llamasrv": {"extra_args": args}})
    m.ensure_vram_for("x.gguf")
    assert calls == []
    m, calls = _sizing_manager(monkeypatch, {"backend": "llamasrv",
                                             "llamasrv": {"extra_args": "-ngl 99"}})
    m.ensure_vram_for("x.gguf")
    assert calls


def test_a_mutual_wait_between_two_engines_fails_fast():
    m, state = _evicting_manager(0.0, {"a": 20.0}, busy={"a"})
    waited = []
    m._wait_until_idle = lambda k, timeout=None: waited.append(k) or True
    with m.waiting_on_sibling("http://127.0.0.1:2"):
        t0 = time.monotonic()
        res = m.release_vram_for_sibling(18.0, wait_for_busy=True, wait_timeout=7200,
                                         asker="http://127.0.0.1:2")
    assert time.monotonic() - t0 < 1.0 and waited == []
    assert res["timed_out"] == ["a"] and res["mutual"] is True
    assert not m.is_waiting_on_sibling()


def test_a_wait_on_a_third_engine_is_no_cycle():
    """engine 2 waits on engine 3; engine 1 asking engine 2 is waited for."""
    m, state = _evicting_manager(0.0, {"a": 20.0}, busy={"a"})

    def _wait(k, timeout=None):
        state["busy"].discard(k)
        return True
    m._wait_until_idle = _wait
    with m.waiting_on_sibling("http://127.0.0.1:3"):
        res = m.release_vram_for_sibling(18.0, wait_for_busy=True, wait_timeout=7200,
                                         asker="http://127.0.0.1:1")
    assert res["mutual"] is False and res["evicted"] == ["a"]


def test_the_asker_marks_itself_waiting_while_the_sibling_works():
    from codai.main import _cosite_release
    seen = []

    def post(url, json=None, **k):
        seen.append((M.multi_model_manager.is_waiting_on_sibling("http://sib"),
                     json["from_url"]))
        return _Resp({"freed_gb": 1.0})
    _cosite_release(1.0, ["http://sib"], "", 60.0, post=post,
                    self_url="http://127.0.0.1:9")
    assert seen == [(True, "http://127.0.0.1:9")]
    assert not M.multi_model_manager.is_waiting_on_sibling()


def test_a_cancelled_resident_acquire_granted_in_the_swap_frees_its_slot():
    async def go():
        gate = GpuSwapGate(cap=10)
        await gate.acquire("deepseek")
        mistral = asyncio.ensure_future(gate.acquire("mistral"))
        await asyncio.sleep(0)
        await gate.acquire("deepseek", resident=True)  # owner, within cap
        e = asyncio.ensure_future(gate.acquire("embedder", resident=True))
        await asyncio.sleep(0)
        assert _pending(e)                               # queued behind the swap
        gate.release("deepseek")
        gate.release("deepseek")                         # -> mistral granted
        await asyncio.sleep(0)
        assert mistral.done()
        gate.release("mistral")                          # -> embedder granted...
        e.cancel()                                       # ...and cancelled at once
        await asyncio.sleep(0)
        assert gate.snapshot()["running"] == 0
        await asyncio.wait_for(gate.acquire("mistral"), 0.5)   # not stranded
    asyncio.run(go())


def test_an_incoming_load_that_fails_still_hands_the_card_back():
    """Mistral's load fails: its request releases from a finally, and the
    queued DeepSeek request gets the card."""
    async def go():
        gate = GpuSwapGate(cap=10)
        await gate.acquire("deepseek")
        mistral = asyncio.ensure_future(gate.acquire("mistral"))
        await asyncio.sleep(0)
        gate.release("deepseek")
        await asyncio.sleep(0)
        assert mistral.done()
        back = asyncio.ensure_future(gate.acquire("deepseek", resident=True))
        await asyncio.sleep(0)
        assert _pending(back)
        try:
            raise RuntimeError("load failed: out of memory")
        except RuntimeError:
            pass
        finally:
            gate.release("mistral")
        await asyncio.sleep(0)
        assert back.done() and gate.snapshot()["owner"] == "deepseek"
    asyncio.run(go())


def test_exclusive_gpu_jobs_refuse_when_a_sibling_keeps_the_card(monkeypatch):
    m = _bare_manager()

    def rel(gb):
        raise VramSwapTimeout("still serving")
    m._external_vram_releasers = [rel]
    with pytest.raises(VramSwapTimeout):
        m.evict_cosited_siblings()
    from codai.api import heretic
    monkeypatch.setattr(M.multi_model_manager, "unload_all_models", lambda: None)
    monkeypatch.setattr(M.multi_model_manager, "evict_cosited_siblings",
                        lambda *a: (_ for _ in ()).throw(EvictionFailed("stuck")))
    with pytest.raises(EvictionFailed):
        heretic._take_gpu("j1", types.SimpleNamespace(evict=True))


def test_the_lora_trainers_do_not_swallow_a_card_that_was_not_freed():
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "codai/api/loras.py")).read()
    assert src.count('in ("VramSwapTimeout", "EvictionFailed")') == 2


def test_ocr_and_stt_refuse_when_the_card_was_not_freed(monkeypatch):
    from codai.ocr import manager as ocrm
    monkeypatch.setattr(M.multi_model_manager, "_evict_models_for_vram",
                        lambda gb: (_ for _ in ()).throw(VramSwapTimeout("busy")))
    with pytest.raises(VramSwapTimeout):
        ocrm._evict_for_ocr(4.0)
    m = _bare_manager()
    m._get_free_vram_gb = lambda *a, **k: 0.0

    def ev(gb):
        raise EvictionFailed("stuck")
    m._evict_models_for_vram = ev
    loaded = []
    with pytest.raises(EvictionFailed):
        m.acquire_stt_backend("stt:x", 2.0, True, lambda: loaded.append(1) or object())
    assert loaded == []


def test_a_poll_begun_before_the_owner_was_seen_loaded_does_not_lift_the_mark():
    s = _front_stub()
    now = [100.0]
    gate = GpuSwapGate(cap=10, clock=lambda: now[0])

    async def go():
        await gate.acquire("embedder")
        gate.release("embedder")
        await gate.acquire("mistral")
    asyncio.run(go())
    owner_eng = types.SimpleNamespace(loaded_models={"mistral"}, leaving_models=set(),
                                      last_ok=110.0, state_polled_at=109.0, remote=False)
    emb = types.SimpleNamespace(loaded_models={"embedder"}, leaving_models=set(),
                                last_ok=111.0, state_polled_at=105.0, remote=False)
    s.registry = types.SimpleNamespace(all=lambda: [owner_eng, emb])
    s._note_owner_loaded = lambda g: FrontProxy._note_owner_loaded(s, g)
    # embedder's poll answered after (111) but STARTED before (105) the owner was
    # seen loaded (110): it proves nothing.
    assert not FrontProxy._swap_resident(s, emb, "embedder", gate)
    emb.state_polled_at = 112.0
    assert FrontProxy._swap_resident(s, emb, "embedder", gate)


def test_another_engines_block_does_not_make_a_model_cpu_only():
    assert not M._configured_off_gpu({"backend": "llamasrv",
                                      "strata": {"n_gpu_layers": 0,
                                                 "extra_args": "-ngl 0"}})
    assert M._configured_off_gpu({"backend": "llamasrv",
                                  "llamasrv": {"n_gpu_layers": 0}})
    assert M._configured_off_gpu({"llamasrv": {"extra_args": "-ngl 0"}}, "llamasrv")
