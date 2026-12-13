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


# ================================================== review follow-ups (0.6.128)
def _gl_reset(gl):
    with gl._cv:
        gl._sibling_reasons.clear()
    gl._url_names.clear()


def test_a_lost_release_does_not_hold_loads_for_the_whole_timeout(monkeypatch):
    """A sibling reserved, then its release POST found nobody listening (this
    engine was booting): the stale entry is re-checked, not waited out."""
    import httpx
    from codai.models import gpu_lock as gl
    _gl_reset(gl)
    monkeypatch.setenv("CODERAI_COSITED_URLS", "http://127.0.0.1:9")
    gl.set_sibling("nvidia", "lora-training:x")          # adopted earlier
    monkeypatch.setattr(httpx, "get", lambda url, **kw: types.SimpleNamespace(
        status_code=200, json=lambda: {"engine": "nvidia", "gpu_reserved": None}))
    try:
        t0 = time.monotonic()
        assert gl.wait_until_free(timeout=60, context="test") is True
        assert time.monotonic() - t0 < 5
        assert not gl.reserved()
    finally:
        _gl_reset(gl)


def test_a_sibling_that_stopped_holds_nothing(monkeypatch):
    import httpx
    from codai.models import gpu_lock as gl
    _gl_reset(gl)
    monkeypatch.setenv("CODERAI_COSITED_URLS", "http://127.0.0.1:9")
    state = {"up": True}

    def _get(url, **kw):
        if not state["up"]:
            raise httpx.ConnectError("refused")
        return types.SimpleNamespace(status_code=200, json=lambda: {
            "engine": "nvidia-gguf", "gpu_reserved": "lora-training:y"})

    monkeypatch.setattr(httpx, "get", _get)
    try:
        assert gl.sync_from_siblings() == 1 and gl.reserved()
        state["up"] = False                       # idle-stopped mid-reservation
        assert gl.refresh_from_siblings()["cleared"] == 1
        assert not gl.reserved()
    finally:
        _gl_reset(gl)


def test_a_reserve_sent_during_the_boot_window_is_adopted_after_bind(monkeypatch):
    """The first sync found nothing; the sibling reserved before this engine
    listened (its POST was refused); the post-bind resync adopts it, and asks a
    busy sibling again instead of giving up after one timeout."""
    import socket
    import httpx
    from codai.models import gpu_lock as gl
    _gl_reset(gl)
    monkeypatch.setenv("CODERAI_COSITED_URLS", "http://127.0.0.1:9")
    calls = {"n": 0}

    def _get(url, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("busy")         # GIL-busy sibling
        return types.SimpleNamespace(status_code=200, json=lambda: {
            "engine": "nvidia", "gpu_reserved": "lora-training:z"})

    monkeypatch.setattr(httpx, "get", _get)
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    try:
        res = gl.resync_after_bind(srv.getsockname()[1], wait_s=5,
                                   _sleep=lambda s: None)
        assert res["adopted"] == 1 and calls["n"] == 2
        assert gl.current_reason() == "lora-training:z"
    finally:
        srv.close()
        _gl_reset(gl)


def test_runtime_registrations_are_replayed_to_an_engine_that_starts(monkeypatch):
    from codai.frontproxy import app as app_mod
    from codai.frontproxy.app import FrontProxy
    fp = FrontProxy.__new__(FrontProxy)
    fp._runtime_regs = []
    fp.internal_token = "itok"
    posts = []

    class _Client:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, content=None, headers=None):
            posts.append((url, content, dict(headers)))
            return types.SimpleNamespace(status_code=200, text="")

    monkeypatch.setattr(app_mod.httpx, "Client", _Client)
    body = json.dumps({"path": "org/model", "model_type": "text_models"}).encode()
    fp.remember_registration(body, {"Authorization": "Bearer k", "x-other": "no"})
    fp.remember_registration(body, {"Authorization": "Bearer k"})   # deduped
    e = _engines()[2]
    assert fp.replay_registrations(e) == 1
    url, content, hdrs = posts[0]
    assert url == e.url + "/v1/models/register" and content == body
    assert hdrs["Authorization"] == "Bearer k" and "x-other" not in hdrs
    assert hdrs["x-coderai-internal"] == "itok"
    # Remote nodes and the system worker are never replayed to.
    sysw = Engine(id=900, gpu=None, port=47999, role="system", name="system")
    assert fp.replay_registrations(sysw) == 0


def test_the_start_hook_runs_before_waiting_requests_are_released(monkeypatch,
                                                                  cleanup):
    """One real poll-loop iteration: the replay hook sees the engine still
    `booting` (requests are held), and `booting` clears only after it."""
    from codai.frontproxy import engine_supervisor as es
    sup = _Sup(_cfg(proxy_status_timeout=0.1))
    cleanup.append(sup)
    sup.discovery = None
    sup._discovery_sig = None
    e = _running(sup)
    e.booting = True
    seen = []

    def _hook(engine):
        seen.append(engine.booting)
        sup._stopped.set()

    sup.on_engine_ready = _hook

    class _Client:
        def __init__(self, *a, **k):
            pass

        def get(self, url):
            return types.SimpleNamespace(status_code=200, json=lambda: {
                "loaded_models": [], "services": 2})

        def post(self, *a, **k):
            return types.SimpleNamespace(status_code=200)

        def close(self):
            pass

    monkeypatch.setattr(es.httpx, "Client", _Client)
    sup._poll_loop()
    assert seen == [True]
    assert e.booting is False and e.healthy and e.services == 2


def test_an_engine_owning_a_server_subprocess_is_never_idle_stopped(cleanup):
    sup = _Sup(_cfg(engine_idle_stop_s=1))
    cleanup.append(sup)
    e = _running(sup, services=1)
    assert sup._maybe_idle_stop(e) is False and not e.parked


def test_a_quarantined_engine_fails_fast_instead_of_waiting(cleanup):
    sup = _Sup(_cfg(engine_start_timeout_s=300))
    cleanup.append(sup)
    e = _engines()[2]
    e.on_demand = True
    e.booting = True
    e.healthy = False
    sup.registry.add(e)
    sup._quarantined.add(e.id)
    front = _front(sup)
    assert front._engine_waiting(e) is False
    t0 = time.monotonic()
    asyncio.run(front._engine_up(e))
    assert time.monotonic() - t0 < 1.0
    # ...and a parked engine that was quarantined is not woken behind its back.
    e.parked = True
    assert sup.wake(e) is False and sup.spawned == []


def test_a_deliberate_stop_is_logged_as_such_even_after_a_quick_wake(cleanup):
    sup = _Sup(_cfg())
    cleanup.append(sup)
    e = _running(sup)
    old = subprocess.Popen(["sh", "-c", "echo hello; sleep 60"], stdout=subprocess.PIPE,
                           text=True, start_new_session=True)
    sup._procs.append(old)
    e.proc = old
    lines = []
    sup._emit_log = lambda tag, line: lines.append(line)
    t = threading.Thread(target=sup._pump_logs, args=("strata", old, [], e))
    t.start()
    assert sup._park(e, "test") is True
    sup.wake(e, "next request")                  # new process before the pump ends
    t.join(10)
    assert e.proc is not old and not e.parked
    assert any("stopped (on demand, idle)" in l for l in lines), lines
    assert not any("log stream ended" in l for l in lines), lines


def test_on_a_runpod_pod_engines_are_not_on_demand_by_default(monkeypatch, cleanup):
    monkeypatch.setenv("RUNPOD_POD_ID", "pod123")
    monkeypatch.delenv("CODERAI_ENGINE_ON_DEMAND", raising=False)
    sup = _Sup(_cfg())
    cleanup.append(sup)
    engines = _engines()
    _boot(sup, engines, monkeypatch)
    assert sup.spawned == ["nvidia", "nvidia-gguf", "strata", "system"]
    # The explicit environment override still wins, either way.
    monkeypatch.setenv("CODERAI_ENGINE_ON_DEMAND", "1")
    assert sup._on_demand_enabled() is True
    monkeypatch.delenv("RUNPOD_POD_ID")
    monkeypatch.setenv("CODERAI_ENGINE_ON_DEMAND", "0")
    assert sup._on_demand_enabled() is False


def test_background_job_endpoints_run_on_the_always_on_primary():
    """compose / heretic / lora / quant / runpod-scale jobs are kept in
    per-module dicts the idle check cannot see: they are safe only because a
    non-inference path is routed to the primary, which is never stopped."""
    from codai.frontproxy import router
    reg = EngineRegistry()
    for e in _engines():
        reg.add(e)
    reg.update_state(0, healthy=True)
    for e in reg.all()[1:]:
        e.on_demand = e.parked = True
    for path in ("/v1/video/compose", "/v1/heretic/jobs", "/v1/loras/train",
                 "/v1/runpod/scale", "/v1/models/register"):
        assert router.pick_engine(reg, path, "POST", None) is reg.get(0), path
