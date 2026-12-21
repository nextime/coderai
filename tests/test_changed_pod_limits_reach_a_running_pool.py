"""Edited pod limits reach a pool that is already running.

A pool re-read its entry when its model loaded and just before renting. A pool
that has all its pods does neither: on 2026-12-21 `min_pods` went from 8 back to
1 and eight idle pods kept billing until one of them was removed by hand.
"""

import copy
import threading
import time

import codai.api.runpod_worker as rw

BLOCK = {"min_pods": 8, "max_pods": 8, "keep_warm": True, "idle_timeout_s": 900,
         "pool": "beta"}


def _entry(**block):
    return {"id": "beta", "alias": "beta", "runpod": {**BLOCK, **block}}


def _pool(entry, idle, busy=()):
    p = rw.RunpodPodPool.__new__(rw.RunpodPodPool)
    p._cv = threading.Condition()
    p.model_key, p.entry, p.account = "pool:beta", copy.deepcopy(entry), None
    p.mcfg = rw.parse_model_runpod(entry["runpod"])
    p._closed = p._provisioning = p._release_pending = p._sched_closed_logged = False
    p._surplus_since = p._window_closed_at = 0.0
    p.client_floor = lambda: 0
    p.effective_max_pods = lambda: p.mcfg.max_pods
    now = time.time()
    p.pods = [rw.PodHandle(pod_id=f"p{i}", url=f"https://p{i}:1", hourly_usd=0.5,
                           started_at=0.0, gpu="A40", inflight=int(i in busy),
                           last_used=now - s) for i, s in enumerate(idle)]
    for n in ("_drain_pod_log", "_reclaim_stranded_inflight", "_merge_worker_reports",
              "_recheck_quarantined", "_recheck_restarted_pods",
              "_restart_engineless_pods", "_adopt_survivors", "_scale_down",
              "_grow_for_workers", "_bump_cards"):
        setattr(p, n, lambda *a, **k: None)
    p.killed = []
    p._terminate = lambda h, why: p.killed.append(h.pod_id)
    return p


def _pass(p):
    p.maintain()
    for _ in range(20):                 # terminations run on daemon threads
        time.sleep(0.01)
    return sorted(p.killed)


def test_a_lowered_floor_sheds_the_idle_pods_on_the_next_pass(monkeypatch):
    p = _pool(_entry(), idle=[1000 + i for i in range(8)])
    monkeypatch.setattr(rw, "_model_entry", lambda n: _entry())
    assert _pass(p) == []                                  # the floor is 8
    monkeypatch.setattr(rw, "_model_entry", lambda n: _entry(min_pods=1, max_pods=3))
    assert _pass(p) == [f"p{i}" for i in range(1, 8)]
    assert (p.mcfg.min_pods, p.mcfg.max_pods) == (1, 3)
    assert [h.pod_id for h in p.pods] == ["p0"]            # the last one used stays


def test_a_busy_pod_and_a_recent_one_are_not_cut_off(monkeypatch):
    p = _pool(_entry(), idle=[2000, 1900, 1800, 5, 1700, 1600, 1500, 1400], busy=(0,))
    monkeypatch.setattr(rw, "_model_entry", lambda n: _entry(min_pods=1, max_pods=3))
    killed = _pass(p)
    assert "p0" not in killed and "p3" not in killed
    assert sorted(h.pod_id for h in p.pods) == ["p0", "p3"]


def test_an_unchanged_entry_changes_nothing(monkeypatch):
    p = _pool(_entry(), idle=[1000] * 8)
    m = p.mcfg
    monkeypatch.setattr(rw, "_model_entry", lambda n: _entry())
    assert _pass(p) == [] and p.mcfg is m


def test_an_entry_edited_in_place_is_noticed(monkeypatch):
    live = _entry()
    p = rw.RunpodPodPool("pool:beta", None, rw.parse_model_runpod(live["runpod"]), "beta", live)
    monkeypatch.setattr(rw, "_model_entry", lambda n: live)
    live["runpod"]["min_pods"] = 1
    assert p.follow_own_entry() is True and p.mcfg.min_pods == 1


def test_two_entries_with_one_id_are_told_apart_by_alias(monkeypatch):
    mine = {**_entry(), "id": "same-file"}
    other = {"id": "same-file", "alias": "other", "runpod": {**BLOCK, "min_pods": 0}}
    p = _pool(mine, idle=[1000] * 8)
    monkeypatch.setattr(rw, "_model_entry",
                        lambda n: {"same-file": other, "beta": mine}.get(n, {}))
    assert _pass(p) == [] and p.mcfg.min_pods == 8


def test_an_unreadable_catalogue_keeps_the_pods(monkeypatch):
    def boom(n):
        raise RuntimeError("mid-reload")
    p = _pool(_entry(), idle=[1000] * 8)
    monkeypatch.setattr(rw, "_model_entry", boom)
    assert _pass(p) == [] and len(p.pods) == 8
    monkeypatch.setattr(rw, "_model_entry", lambda n: {})
    assert _pass(p) == [] and len(p.pods) == 8
