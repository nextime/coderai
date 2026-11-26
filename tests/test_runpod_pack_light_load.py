"""A light load is packed onto as few pods as it justifies.

The idle reaper is per pod. Least-connections over an over-provisioned fleet
touches every pod just often enough that none ever looks idle: on 2026-11-26
two embedding pods billed 13 hours with nothing in flight, kept alive by a
trickle of ~100 documents every two minutes spread over both.
"""
import threading
import types

from codai.api import runpod_worker as rw


def _pod(pid, inflight=0, last_used=0.0):
    return rw.PodHandle(pod_id=pid, url="https://10.0.0.1:1/v1", hourly_usd=0.59,
                        started_at=0.0, gpu="NVIDIA A40", vram_gb=48.0,
                        inflight=inflight, last_used=last_used)


def _pool(threshold=4, pack=True):
    p = rw.RunpodPodPool.__new__(rw.RunpodPodPool)
    p.mcfg = types.SimpleNamespace(
        gpu_types=["NVIDIA A40"], gpu_weights={}, max_inflight_per_pod=0,
        scale_up_inflight_per_pod=threshold, max_pods=64, sticky_sessions=False,
        pack_light_load=pack)
    p.pods = []
    p._affinity = {}
    p._waiting = 0
    p._cv = threading.Condition()
    return p


def test_a_trickle_always_lands_on_the_same_pod():
    p = _pool()
    a, b = _pod("a", last_used=100.0), _pod("b", last_used=50.0)
    p.pods = [a, b]
    for _ in range(20):
        chosen = p._pick([a, b], "")
        assert chosen is a          # the most recently used one keeps the work
        chosen.last_used += 1       # what acquire() does; released before the next
    assert b.inflight == 0


def test_an_idle_pod_is_not_woken_while_the_busy_one_has_room():
    p = _pool(threshold=4)
    a, b = _pod("a", inflight=2), _pod("b", inflight=0, last_used=999.0)
    p.pods = [a, b]
    assert p._pick([a, b], "") is a


def test_the_set_grows_as_soon_as_the_load_needs_it():
    p = _pool(threshold=4)
    a, b = _pod("a", inflight=4), _pod("b", inflight=0)
    p.pods = [a, b]
    # 4 in flight + this one = 5 -> two pods' worth: balanced over both.
    assert p._pick([a, b], "") is b


def test_a_fleet_the_load_needs_is_balanced_as_before():
    p = _pool(threshold=2)
    a, b, c = _pod("a", inflight=2), _pod("b", inflight=1), _pod("c", inflight=2)
    p.pods = [a, b, c]
    assert p._pick([a, b, c], "") is b


def test_off_by_default_so_other_pools_keep_balancing():
    p = _pool(pack=False)
    del p.mcfg.pack_light_load
    a, b = _pod("a", inflight=1, last_used=100.0), _pod("b", inflight=0)
    p.pods = [a, b]
    assert p._pick([a, b], "") is b


def test_off_restores_plain_balancing():
    p = _pool(pack=False)
    a, b = _pod("a", inflight=1, last_used=100.0), _pod("b", inflight=0)
    p.pods = [a, b]
    assert p._pick([a, b], "") is b


def test_the_setting_is_read_from_the_model_config():
    assert rw.parse_model_runpod({}).pack_light_load is False
    assert rw.parse_model_runpod({"pack_light_load": True}).pack_light_load is True
    assert rw.parse_model_runpod({"pack_light_load": False}).pack_light_load is False
