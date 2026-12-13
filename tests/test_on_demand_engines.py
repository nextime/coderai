"""On-demand engine processes (server.engine_on_demand).

An engine other than the primary is not started at boot: the first request or
load routed to it starts it, and it is stopped again once it has held nothing
for server.engine_idle_stop_s. A deliberate stop is not a crash.

CPU only. Engine processes are stood in for by ``sleep`` children in their own
session, so the supervisor's real signalling code runs against a real process
it is allowed to kill, and nothing else.
"""

import asyncio
import json
import subprocess
import threading
import time
import types

import pytest

from codai.config import ServerConfig
from codai.frontproxy.registry import Engine, EngineRegistry


def _cfg(**server):
    srv = ServerConfig()
    for k, v in server.items():
        setattr(srv, k, v)
    return types.SimpleNamespace(
        server=srv, thermal=types.SimpleNamespace(supervisor_enabled=False),
        cluster=None, vllm=None, ds4=None, colibri=None, k3=None,
        ktransformers=None, llamasrv=None, llamampere=None)


def _engines():
    return [
        Engine(id=0, gpu=None, port=47001, primary=True, name="nvidia",
               backend="nvidia", capabilities={"transformers", "runpod"}),
        Engine(id=1, gpu=None, port=47002, name="nvidia-gguf", backend="nvidia",
               capabilities={"gguf"}),
        Engine(id=2, gpu=None, port=47003, name="strata", backend="nvidia",
               capabilities={"strata"}),
    ]


def _sleeper():
    return subprocess.Popen(["sleep", "60"], start_new_session=True)


class _Sup:
    """An EngineSupervisor whose spawn records instead of exec'ing coderai."""

    def __new__(cls, cfg, models_path=None):
        from codai.frontproxy.engine_supervisor import EngineSupervisor
        sup = EngineSupervisor(cfg, None, EngineRegistry(), models_path=models_path,
                               internal_token="t")
        sup.spawned = []
        procs = []

        def _spawn(engine):
            sup.spawned.append(engine.name)
            engine.proc = _sleeper()
            procs.append(engine.proc)
            engine.parked = False
            engine.booting = True
            engine.last_used = time.monotonic()

        sup._spawn = _spawn
        sup._procs = procs
        return sup


@pytest.fixture
def cleanup():
    sups = []
    yield sups
    for sup in sups:
        sup._stopped.set()
        for p in sup._procs:
            if p.poll() is None:
                p.kill()
                p.wait()


def _boot(sup, engines, monkeypatch):
    sup._build_engines = lambda: engines
    sup._port_cursor = 47100
    sup._sync_discovery = lambda: None
    sup.discovery = None
    sup._poll_loop = lambda: None
    monkeypatch.setattr("atexit.register", lambda *a, **k: None)
    sup.start()


def _models_json(tmp_path, entries):
    p = tmp_path / "models.json"
    p.write_text(json.dumps({"text_models": entries}))
    return str(p)


# --------------------------------------------------------------------- boot
def test_non_primary_engines_are_not_started_at_boot(monkeypatch, cleanup):
    sup = _Sup(_cfg())
    cleanup.append(sup)
    engines = _engines()
    _boot(sup, engines, monkeypatch)
    assert sup.spawned == ["nvidia", "system"]
    by = {e.name: e for e in engines}
    assert by["nvidia"].on_demand is False and not by["nvidia"].parked
    for name in ("nvidia-gguf", "strata"):
        assert by[name].on_demand and by[name].parked
        assert by[name].state() == "stopped"
        assert by[name].proc is None


def test_an_engine_owning_a_startup_model_still_starts_at_boot(tmp_path, monkeypatch,
                                                                cleanup):
    mp = _models_json(tmp_path, [
        {"id": "big-moe", "backend": "strata", "load_mode": "load"},
        {"id": "small.gguf", "path": "/m/small.gguf"}])
    sup = _Sup(_cfg(), models_path=mp)
    cleanup.append(sup)
    engines = _engines()
    _boot(sup, engines, monkeypatch)
    by = {e.name: e for e in engines}
    assert "big-moe" in by["strata"].assigned_models
    assert "strata" in sup.spawned                  # owns a load_mode "load" model
    assert by["strata"].on_demand and not by["strata"].parked
    assert "nvidia-gguf" not in sup.spawned         # only an on-request model
    assert by["nvidia-gguf"].parked


def test_engine_on_demand_false_restores_always_on(monkeypatch, cleanup):
    sup = _Sup(_cfg(engine_on_demand=False))
    cleanup.append(sup)
    engines = _engines()
    _boot(sup, engines, monkeypatch)
    assert sup.spawned == ["nvidia", "nvidia-gguf", "strata", "system"]
    assert not any(e.on_demand or e.parked for e in engines)
    # ...and nothing is ever stopped for being idle.
    e = engines[2]
    e.healthy, e.last_ok, e.last_used = True, time.monotonic(), time.monotonic() - 10_000
    assert sup._maybe_idle_stop(e) is False


def test_engine_always_on_names_keep_the_old_behaviour(monkeypatch, cleanup):
    sup = _Sup(_cfg(engine_always_on=["strata"]))
    cleanup.append(sup)
    engines = _engines()
    _boot(sup, engines, monkeypatch)
    by = {e.name: e for e in engines}
    assert "strata" in sup.spawned and not by["strata"].on_demand
    assert by["nvidia-gguf"].parked


def test_a_single_engine_install_is_never_on_demand(monkeypatch, cleanup):
    sup = _Sup(_cfg())
    cleanup.append(sup)
    engines = [Engine(id=0, gpu=None, port=47001, primary=True, name="cpu",
                      backend="auto")]
    _boot(sup, engines, monkeypatch)
    assert sup.spawned == ["cpu", "system"]


# ------------------------------------------------------------ routing + start
def test_router_picks_a_parked_engine_that_owns_the_model():
    from codai.frontproxy import router
    reg = EngineRegistry()
    for e in _engines():
        reg.add(e)
    prim, gguf, strata = reg.get(0), reg.get(1), reg.get(2)
    prim.healthy = True
    gguf.parked = strata.parked = True
    gguf.on_demand = strata.on_demand = True
    strata.assigned_models = {"big-moe"}
    gguf.assigned_models = {"/m/small.gguf"}
    # Hard pin to a stopped engine is not a pin to a dead one.
    assert router.pick_engine(reg, "/v1/chat/completions", "POST", "big-moe",
                              required_cap="strata", pinned="strata") is strata
    # Assigned (unpinned) model on a stopped engine.
    assert router.pick_engine(reg, "/v1/chat/completions", "POST", "/m/small.gguf",
                              required_cap="gguf") is gguf
    # A capability only a stopped engine has, model assigned nowhere.
    assert router.pick_engine(reg, "/v1/chat/completions", "POST", "other",
                              required_cap="strata") is strata
    # Parked is not "alive": nothing fans out to it or polls it.
    assert not strata.is_alive() and strata.available()


def test_wake_starts_a_parked_engine_once_and_is_not_a_crash(cleanup):
    sup = _Sup(_cfg())
    cleanup.append(sup)
    e = _engines()[2]
    e.on_demand = e.parked = True
    sup.registry.add(e)
    sup._restart_times[e.id] = [time.time()] * 3
    assert sup.wake(e, "test") is True
    assert sup.wake(e, "test") is False            # already started: no double spawn
    assert sup.spawned == ["strata"]
    assert not e.parked and e.booting
    assert e.id not in sup._restart_times          # never counts towards the breaker


def _front(sup):
    from codai.frontproxy.app import FrontProxy
    fp = FrontProxy.__new__(FrontProxy)
    fp.config = sup.config
    fp.supervisor = sup
    fp.registry = sup.registry
    return fp


def test_first_request_starts_the_engine_and_waits_for_it(cleanup):
    sup = _Sup(_cfg(engine_start_timeout_s=10))
    cleanup.append(sup)
    e = _engines()[2]
    e.on_demand = e.parked = True
    sup.registry.add(e)

    def _answers_after_a_while():
        # Stand-in for the poll loop seeing the new engine's first answer.
        while not sup.spawned:
            time.sleep(0.05)
        time.sleep(0.6)
        sup.registry.update_state(e.id, healthy=True)
        e.booting = False

    t = threading.Thread(target=_answers_after_a_while, daemon=True)
    t.start()
    front = _front(sup)
    t0 = time.monotonic()
    assert asyncio.run(front._engine_up(e, "request for big-moe")) is True
    assert sup.spawned == ["strata"]
    assert e.healthy and time.monotonic() - t0 >= 0.5


def test_a_running_busy_engine_is_not_waited_on(cleanup):
    """A running engine that misses polls (GIL-busy generating) must not stall
    requests in the front: they queue on the engine as before."""
    sup = _Sup(_cfg(engine_start_timeout_s=30))
    cleanup.append(sup)
    e = _engines()[2]
    e.on_demand = True
    e.proc = _sleeper()
    sup._procs.append(e.proc)
    e.healthy = False
    e.booting = False
    front = _front(sup)
    t0 = time.monotonic()
    assert asyncio.run(front._engine_up(e)) is True
    assert time.monotonic() - t0 < 1.0
    assert sup.spawned == []


# ------------------------------------------------------------------ idle stop
def _running(sup, **kw):
    e = _engines()[2]
    e.on_demand = True
    e.proc = _sleeper()
    sup._procs.append(e.proc)
    sup.registry.add(e)
    sup.registry.update_state(e.id, healthy=True)     # sets last_ok
    e.booting = False
    e.last_used = time.monotonic() - 1000
    for k, v in kw.items():
        setattr(e, k, v)
    return e


def test_idle_engine_exits_after_the_timeout_without_crash_handling(cleanup):
    sup = _Sup(_cfg(engine_idle_stop_s=300))
    cleanup.append(sup)
    e = _running(sup)
    proc = e.proc
    assert sup._maybe_idle_stop(e) is True
    assert e.parked and not e.healthy and e.state() == "stopped"
    assert proc.poll() is not None                  # the process is gone
    # The poll loop's crash path does nothing for it: no respawn, no breaker.
    sup._maybe_restart(e)
    assert sup.spawned == [] and e.id not in sup._restart_times
    assert e.id not in sup._quarantined


def test_idle_clock_must_run_out_first(cleanup):
    sup = _Sup(_cfg(engine_idle_stop_s=300))
    cleanup.append(sup)
    e = _running(sup, last_used=time.monotonic() - 200)
    assert sup._maybe_idle_stop(e) is False
    assert not e.parked and e.proc.poll() is None


def test_idle_stop_zero_means_never(cleanup):
    sup = _Sup(_cfg(engine_idle_stop_s=0))
    cleanup.append(sup)
    e = _running(sup, last_used=time.monotonic() - 100_000)
    assert sup._maybe_idle_stop(e) is False
    assert not e.parked


@pytest.mark.parametrize("busy", [
    "inflight", "loaded", "loading", "task", "unhealthy", "stale_poll",
    "pending_reload", "thermal"])
def test_an_engine_is_not_stopped_while_busy(busy, cleanup):
    sup = _Sup(_cfg(engine_idle_stop_s=300))
    cleanup.append(sup)
    e = _running(sup)
    if busy == "inflight":
        e.enter_request({"model": "m"})
        e.last_used = time.monotonic() - 1000
    elif busy == "loaded":
        e.loaded_models = {"big-moe"}
    elif busy == "loading":
        e.loading = {"model": "big-moe"}
    elif busy == "task":
        e.tasks = [{"id": "t", "status": "running"}]
    elif busy == "unhealthy":
        e.healthy = False                          # mid-load, GIL-blocked
    elif busy == "stale_poll":
        e.last_ok = time.monotonic() - 600
    elif busy == "pending_reload":
        sup._pending_reload[e.name] = []
    elif busy == "thermal":
        e.therm_paused = True
    assert sup._maybe_idle_stop(e) is False
    assert not e.parked and e.proc.poll() is None
    # Busy refreshes the clock: the idle period starts again when it ends.
    assert time.monotonic() - e.last_used < 5


def test_finished_tasks_do_not_count_as_busy(cleanup):
    sup = _Sup(_cfg(engine_idle_stop_s=300))
    cleanup.append(sup)
    e = _running(sup, tasks=[{"id": "t", "status": "done"}])
    assert sup._maybe_idle_stop(e) is True


def test_park_refuses_when_a_request_got_in_first(cleanup):
    sup = _Sup(_cfg())
    cleanup.append(sup)
    e = _running(sup)
    e.enter_request(None)
    assert sup._park(e, "test") is False
    assert not e.parked and e.proc.poll() is None


def test_primary_is_never_idle_stopped(cleanup):
    sup = _Sup(_cfg(engine_idle_stop_s=1))
    cleanup.append(sup)
    e = _running(sup, on_demand=False, primary=True)
    assert sup._maybe_idle_stop(e) is False


# -------------------------------------------------------------- status views
def test_status_views_report_a_parked_engine_as_stopped():
    from codai.cluster.nodes import aggregate_state
    reg = EngineRegistry()
    for e in _engines():
        reg.add(e)
    reg.update_state(0, healthy=True)
    strata = reg.get(2)
    strata.on_demand = strata.parked = True
    st = aggregate_state(reg)
    by = {x["name"]: x for x in st["engines"]}
    assert by["strata"]["state"] == "stopped"
    # What a stopped engine serves is still offered, or nothing would start it.
    assert "strata" in st.get("capabilities", [])
    assert st["healthy"] is True


def test_reassignment_reaches_a_parked_engine_through_its_env(tmp_path, cleanup):
    mp = _models_json(tmp_path, [{"id": "big-moe", "backend": "strata"}])
    sup = _Sup(_cfg(), models_path=mp)
    cleanup.append(sup)
    engines = _engines()
    for e in engines:
        sup.registry.add(e)
    strata = engines[2]
    strata.on_demand = strata.parked = True
    calls = []
    client = types.SimpleNamespace(post=lambda *a, **k: calls.append(a))
    sup._assign_mtime = 0.0
    sup._push_assignment_if_changed(client)
    assert json.loads(strata.env["CODERAI_ENGINE_MODELS"]) == ["big-moe"]
    assert strata.name not in sup._pending_reload          # nothing to push to
    assert not any(strata.url in str(a[0]) for a in calls)  # and nothing woke it


# ------------------------------------------------------- GPU reservation gap
def test_an_engine_started_late_adopts_a_siblings_gpu_reservation(monkeypatch):
    """The reserve notice is a one-shot POST: an engine that was stopped when a
    sibling began training must learn of it as it starts."""
    import httpx
    from codai.models import gpu_lock
    monkeypatch.setenv("CODERAI_COSITED_URLS", "http://127.0.0.1:1,http://127.0.0.1:2")

    def _get(url, **kw):
        if ":1/" in url:
            raise httpx.ConnectError("refused")      # a sibling that is stopped
        return types.SimpleNamespace(status_code=200, json=lambda: {
            "engine": "nvidia", "gpu_reserved": "lora-training:x"})

    monkeypatch.setattr(httpx, "get", _get)
    try:
        assert gpu_lock.sync_from_siblings() == 1
        assert gpu_lock.reserved() and gpu_lock.current_reason() == "lora-training:x"
        gpu_lock.set_sibling("nvidia", None)         # what the sibling's release does
        assert not gpu_lock.reserved()
    finally:
        gpu_lock.set_sibling("nvidia", None)
