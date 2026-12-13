"""No engine server outlives the model it was started for.

zeiss, 2026-12-13: the llamampere engine launched a (detached) Strata for a
model; the entry was then disabled. The reload kept the model loaded but
unlisted, nothing idle-unloaded it, and the Strata server held 23.2 GB of VRAM
with no owner -- the quantizer on the same card died of CUDA OOM.
"""
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from codai.models import spawned
from codai.models.launch_sig import launch_signature, stale_launch_models

E = {"alias": "fn-lamp", "path": "/m/fn.gguf", "backend": "llamampere"}


def _loaded(entry=E, engine="llamampere"):
    be = SimpleNamespace(_launch_sig=launch_signature(entry, engine), _sig_name="fn-lamp",
                         _sig_engine=engine)
    return {"fn-lamp": SimpleNamespace(backend=be)}


def test_a_disabled_removed_or_unassigned_model_is_unloaded_on_reload():
    live = _loaded()
    assert stale_launch_models(live, entry_for=lambda n, engine="": dict(E, enabled=False),
                               forget_unlisted=True) == ["fn-lamp"]
    assert stale_launch_models(live, entry_for=lambda n, engine="": None,
                               forget_unlisted=True) == ["fn-lamp"]
    assert stale_launch_models(live, entry_for=lambda n, engine="": dict(E),
                               forget_unlisted=True, assigned={"other"}) == ["fn-lamp"]
    # still listed and assigned: kept
    assert stale_launch_models(live, entry_for=lambda n, engine="": dict(E),
                               forget_unlisted=True, assigned={"fn-lamp"}) == []


def test_the_reload_unloads_them_and_an_empty_assignment_restricts_nothing():
    import inspect
    from codai.api import app as A
    src = inspect.getsource(A.internal_reload_config)
    assert "forget_unlisted=True" in src
    assert "isinstance(_assigned, list) and _assigned else None" in src


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("CODERAI_SPAWNED_DIR", str(tmp_path / "ledger"))
    monkeypatch.setenv("CODERAI_ENGINE_NAME", "llamampere")
    return tmp_path


def _orphan(tmp_path):
    """A detached server stand-in: its own session, not our child after reparent."""
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"],
                         start_new_session=True)
    return p


def test_a_recorded_server_nobody_tracks_is_stopped(ledger, monkeypatch):
    p = _orphan(ledger)
    # A cgroup stand-in: cgroup.procs naming the orphan, no cgroup.kill.
    grp = ledger / "grp"
    grp.mkdir()
    (grp / "cgroup.procs").write_text(f"{p.pid}\n")
    killed = []

    def fake_kill_cgroup(group, wait_s=15.0):
        killed.append(group)
        p.kill()
        p.wait(5)
        return True
    monkeypatch.setattr(spawned, "kill_cgroup", fake_kill_cgroup)
    spawned.record("strata::fn", {"host": "127.0.0.1", "port": 1, "cgroup": str(grp)})
    assert "strata::fn" in spawned.entries("llamampere")
    assert spawned.reap("llamampere") == ["strata::fn"]
    assert killed == [str(grp)] and p.poll() is not None
    assert spawned.entries("llamampere") == {}


def test_a_tracked_server_is_kept_and_a_stop_forgets_it(ledger):
    spawned.record("a", {"host": "127.0.0.1", "port": 1, "cgroup": None})
    assert spawned.reap("llamampere", keep={"a"}) == []
    spawned.forget("a")
    assert spawned.entries("llamampere") == {}


def test_kill_cgroup_uses_the_kernels_group_kill(tmp_path):
    grp = tmp_path / "g"
    grp.mkdir()
    (grp / "cgroup.procs").write_text("123\n")
    (grp / "cgroup.kill").write_text("0")
    real = spawned.cgroup_procs
    calls = []

    def procs(g):
        calls.append(1)
        return [] if (grp / "cgroup.kill").read_text() == "1" else real(g)
    spawned_cgroup_procs = spawned.cgroup_procs
    try:
        spawned.cgroup_procs = procs
        assert spawned.kill_cgroup(grp, wait_s=1)
    finally:
        spawned.cgroup_procs = spawned_cgroup_procs
    assert (grp / "cgroup.kill").read_text() == "1"


def test_the_engine_records_its_servers_and_the_front_reaps_after_a_stop():
    import inspect
    from codai.api import managed_engine_worker as W
    from codai.frontproxy.engine_supervisor import EngineSupervisor
    src = inspect.getsource(W)
    assert "_record_spawned(svc_key, svc)" in src and "spawned.forget(svc_key)" in src
    sup = inspect.getsource(EngineSupervisor)
    assert sup.count("self._reap_spawned(engine)") >= 2
