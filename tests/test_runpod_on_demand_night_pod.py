"""A pod started on demand outside the warm-pod window keeps its idle timeout.

Outside a schedule window the warm floor is 0 and maintain() cuts the idle
timeout to one second, so the pod that only existed to be warm goes the moment
the window closes. It also caught every pod started at night for a real
request: on 2026-12-08 two of them were terminated 7 s and 4 s after their last
answer, each after a nine-minute cold start, and the next question paid the
cold start again.

What is pinned: a pod that served a request after the window closed is reaped
idle_timeout_s after its last request, like any other; a pod last used before
the window closed still goes at once; a client's release still sheds both.
"""

import pathlib
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codai.api import runpod_worker as rw                          # noqa: E402


def _pod(pid, last_used, inflight=0):
    return rw.PodHandle(pod_id=pid, url=f"https://{pid}:22000", hourly_usd=0.59,
                        started_at=0.0, gpu="A40", inflight=inflight,
                        last_used=last_used)


def _pool(pods, closed_at, release_pending=False, idle_timeout_s=900):
    pool = rw.RunpodPodPool.__new__(rw.RunpodPodPool)
    pool._cv = threading.Condition()
    pool.model_key = "pool:night-chat"
    pool._closed = False
    pool._provisioning = False
    pool._surplus_since = 0.0
    pool._release_pending = release_pending
    # The window closed earlier: already logged, its moment remembered.
    pool._sched_closed_logged = True
    pool._window_closed_at = closed_at
    pool.pods = list(pods)
    cfg = rw.RunpodModelConfig()
    cfg.min_pods = 1
    cfg.keep_warm = True
    cfg.idle_timeout_s = idle_timeout_s
    pool.mcfg = cfg
    pool.effective_min_pods = lambda: 0          # outside the window
    pool.account = None
    for name in ("_drain_pod_log", "_reclaim_stranded_inflight",
                 "_merge_worker_reports", "_recheck_quarantined",
                 "_recheck_restarted_pods", "_restart_engineless_pods",
                 "_adopt_survivors", "_scale_down"):
        setattr(pool, name, lambda *a, **k: None)
    pool._grow_for_workers = lambda: None
    pool._bump_cards = lambda: None
    pool.killed = []
    pool._terminate = lambda p, why: pool.killed.append((p.pod_id, why))
    return pool


def _run(pool):
    try:
        pool.maintain()
    except Exception:
        # Whatever follows the idle teardown (warm floor, logging) is not under
        # test here; the teardown has already run by then.
        pass
    for _ in range(50):          # termination runs on a daemon thread
        time.sleep(0.01)
    return sorted(pool.killed)


def test_a_pod_used_after_the_window_closed_keeps_its_idle_timeout():
    now = time.time()
    pool = _pool([_pod("night", last_used=now - 7)], closed_at=now - 3600)
    assert _run(pool) == []
    assert [p.pod_id for p in pool.pods] == ["night"]


def test_it_still_goes_once_the_idle_timeout_has_passed():
    now = time.time()
    pool = _pool([_pod("night", last_used=now - 901)], closed_at=now - 3600)
    assert _run(pool) == [("night", "idle")]


def test_a_pod_kept_only_to_be_warm_still_goes_at_once():
    now = time.time()
    pool = _pool([_pod("warm", last_used=now - 60)], closed_at=now - 30)
    assert _run(pool) == [("warm", "idle")]


def test_a_client_release_sheds_an_on_demand_pod_too():
    now = time.time()
    pool = _pool([_pod("night", last_used=now - 7)], closed_at=now - 3600,
                 release_pending=True)
    assert _run(pool) == [("night", "idle")]


def test_a_pod_with_work_in_flight_is_never_reaped():
    now = time.time()
    pool = _pool([_pod("busy", last_used=now - 60, inflight=1)], closed_at=now - 30)
    assert _run(pool) == []


def test_a_zero_idle_timeout_does_not_keep_a_night_pod_forever():
    """idle_timeout_s 0 never exempted anything from the closed window's cut."""
    now = time.time()
    pool = _pool([_pod("night", last_used=now - 7)], closed_at=now - 3600,
                 idle_timeout_s=0)
    assert _run(pool) == [("night", "idle")]


def test_the_window_closing_records_its_moment():
    now = time.time()
    pool = _pool([], closed_at=0.0)
    pool._sched_closed_logged = False
    rw_print = []
    import builtins
    real = builtins.print
    builtins.print = lambda *a, **k: rw_print.append(" ".join(map(str, a)))
    try:
        _run(pool)
    finally:
        builtins.print = real
    assert pool._window_closed_at >= now
    assert any("outside its warm-pod window" in line for line in rw_print)
