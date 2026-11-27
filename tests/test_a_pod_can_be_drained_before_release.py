"""pod-release with `drain`: no new work, let it finish, then release.

Releasing six full pods at once sent ~45 in-flight requests back to retry in
the same second; several of the remaining pods refused connections and were set
aside (2026-11-27). A drained release marks the pod so nothing new is routed to
it, lets the warm floor replace it at once, and releases it when it is empty.
"""
import threading
import time
import types

from codai.api import runpod_worker as rw


def _pool_with(pod):
    pool = rw.RunpodPodPool.__new__(rw.RunpodPodPool)
    pool.pods = [pod]
    pool._cv = threading.Condition()
    return pool


def _pod(pid, inflight):
    return rw.PodHandle(pod_id=pid, url="https://10.0.0.1:1/v1", hourly_usd=0.59,
                        started_at=0.0, inflight=inflight)


def test_a_busy_pod_drains_and_is_released_when_empty(monkeypatch):
    pod = _pod("p1", inflight=3)
    pool = _pool_with(pod)
    monkeypatch.setattr(rw, "_pools", {"pool:x": pool})
    released = []
    monkeypatch.setattr(rw, "release_pod", lambda pid, reason="": released.append((pid, reason)) or {})
    out = rw.drain_and_release_pod("p1", "rotation", timeout_s=30)
    assert out["draining"] is True and out["inflight"] == 3 and not out["terminated"]
    assert pod.draining is True and released == []      # still serving what it holds
    pod.inflight = 0                                      # its requests finish
    deadline = time.time() + 10
    while not released and time.time() < deadline:
        time.sleep(0.2)
    assert released and released[0][0] == "p1" and "drained" in released[0][1]


def test_a_drain_that_never_empties_is_released_at_the_timeout(monkeypatch):
    pod = _pod("p2", inflight=5)
    monkeypatch.setattr(rw, "_pools", {"pool:x": _pool_with(pod)})
    released = []
    monkeypatch.setattr(rw, "release_pod", lambda pid, reason="": released.append((pid, reason)) or {})
    rw.drain_and_release_pod("p2", "rotation", timeout_s=0.5)
    deadline = time.time() + 10
    while not released and time.time() < deadline:
        time.sleep(0.2)
    assert released and "timed out with 5 in flight" in released[0][1]


def test_an_empty_pod_is_released_at_once(monkeypatch):
    pod = _pod("p3", inflight=0)
    monkeypatch.setattr(rw, "_pools", {"pool:x": _pool_with(pod)})
    monkeypatch.setattr(rw, "release_pod", lambda pid, reason="": {"pod_id": pid, "terminated": True})
    out = rw.drain_and_release_pod("p3", "rotation")
    assert out["terminated"] is True and out["drained"] is True


def test_a_draining_pod_gets_no_new_work():
    pool = rw.RunpodPodPool.__new__(rw.RunpodPodPool)
    pool.mcfg = types.SimpleNamespace(gpu_types=[], gpu_weights={}, max_inflight_per_pod=0,
                                      scale_up_inflight_per_pod=4, max_pods=4,
                                      sticky_sessions=False, pack_light_load=False)
    pool._cv = threading.Condition(); pool._affinity = {}; pool._waiting = 0
    a, b = _pod("a", 0), _pod("b", 6)
    a.draining = True
    pool.pods = [a, b]
    assert pool._pick([a, b], "") is b


def test_the_warm_floor_does_not_count_a_draining_pod():
    src = open(rw.__file__).read()
    assert "healthy_n = len([p for p in self.pods if p.healthy and not p.draining])" in src


# ------------------------------------- /v1/runpod/release drains by default #

def _client_release(monkeypatch, **body):
    import asyncio
    from codai.api import app as A
    calls = []
    monkeypatch.setattr(A, "_admin_scoped_token", lambda request: True)
    monkeypatch.setattr(rw, "drain_and_release_pod",
                        lambda pid, reason="", timeout_s=0: calls.append(("drain", pid, timeout_s))
                        or {"pod_id": pid, "draining": True})
    monkeypatch.setattr(rw, "release_pod",
                        lambda pid, reason="": calls.append(("force", pid)) or {"pod_id": pid})
    req = A.RunpodReleaseRequest(pod_id="p9", **body)
    asyncio.run(A.runpod_release(req, request=None))
    return calls


def test_the_client_release_drains_unless_told_otherwise(monkeypatch):
    """THE GAP: scale-down and fleet release drained, but releasing one pod by
    id through /v1/runpod/release terminated it with its requests on it."""
    assert _client_release(monkeypatch) == [("drain", "p9", rw.DRAIN_TIMEOUT_S)]


def test_force_still_terminates_at_once(monkeypatch):
    assert _client_release(monkeypatch, force=True) == [("force", "p9")]
    assert _client_release(monkeypatch, drain=False) == [("force", "p9")]


def test_the_drain_timeout_is_the_callers(monkeypatch):
    assert _client_release(monkeypatch, drain_timeout_s=120) == [("drain", "p9", 120.0)]
