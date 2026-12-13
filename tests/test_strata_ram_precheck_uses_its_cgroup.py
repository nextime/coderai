"""A model on Strata is judged by its memory cgroup, not by its file.

zeiss, 2026-12-12: Strata serves an 83.6 GB Flash-Next on a 54.8 GiB host by
pinning what the host leaves free and streaming the rest from NVMe. The load
recorded shard 1's file size (54.8 GB) as measured_ram_gb, and the RAM pre-check
then refused every later load: "needs ~56.8 GB host RAM, budget is 34.9 GB".
The workaround was no_ram on the entry.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codai.models import host_ram as H
from codai.models import manager as M
from codai.models.manager import MultiModelManager

KEY = "/AI/guffcache/fn/fn-00001-of-00002.gguf"


@pytest.fixture(autouse=True)
def _no_real_trim(monkeypatch):
    monkeypatch.setattr(M, "_trim_cpu_ram", lambda: None)


def _manager(entry, kernel=39.0):
    m = MultiModelManager.__new__(MultiModelManager)
    m.models = {}
    m.config = {KEY: entry}
    m._ram_admission_enabled = lambda: True
    m._get_model_used_vram_gb = lambda *a, **k: 60.3
    m._get_free_vram_gb = lambda **k: 0.0
    m._ram_cap_gb = lambda: None
    m._ram_admission_floor_gb = lambda: 4.0
    m._evict_idle_on_ram_enabled = lambda: False
    m._get_process_ram_gb = lambda: 0.0
    m._host_ram_budget = lambda: H.budget(kernel_available_gb=kernel, cap_gb=None,
                                          fleet_held_gb=0.0, floor_gb=4.0)
    m.unload_idle_models = lambda *a: None
    return m


def test_a_stale_file_size_measurement_no_longer_refuses_it():
    entry = {"backend": "strata", "measured_ram_gb": 54.818,
             "strata": {"ram_cgroup_gb": 31}}
    _manager(entry).ensure_host_ram_for(KEY)          # 31 GiB fits 39 - 4


def test_a_group_bigger_than_the_budget_is_still_refused():
    entry = {"backend": "strata", "strata": {"ram_cgroup_gb": 46}}
    with pytest.raises(H.HostRamExhausted):
        _manager(entry, kernel=30.0).ensure_host_ram_for(KEY)


def test_a_self_sized_launch_is_not_prechecked(capsys):
    entry = {"backend": "strata", "measured_ram_gb": 54.818}
    _manager(entry, kernel=10.0).ensure_host_ram_for(KEY)
    assert "sizes its own host RAM" in capsys.readouterr().out


def test_other_backends_keep_the_measured_figure():
    entry = {"backend": "llamampere", "measured_ram_gb": 54.818}
    with pytest.raises(H.HostRamExhausted):
        _manager(entry).ensure_host_ram_for(KEY)


def test_a_file_size_is_not_persisted_as_host_ram():
    import inspect
    src = inspect.getsource(MultiModelManager.record_vram_delta)
    assert "None if ram_kind == 'unsplit' else measured_ram" in src


def test_the_load_delta_leaves_self_sized_engines_out(monkeypatch):
    from codai.models import proc_mem
    monkeypatch.setattr(proc_mem, "tree_pids", lambda root_pid=None: [os.getpid()])
    assert 0 < MultiModelManager._load_rss_gb() < 64
