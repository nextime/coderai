"""Strata must not starve the other engines on its host of RAM.

Measured on a 54 GB host (2026-11-29): Strata sized its RAM expert tier to
everything available minus its own 4 GiB, coderai holds back a 4 GB floor
from every load, so the radeon engine's 2 GB embedding loads were refused on
every request (35 a minute, all 503) for hours. Before that, while Strata was
still loading as a child of coderai, its arena counted against the host-RAM
cap and the RAM watcher unloaded every idle embedder for 0.3 GB recovered.
"""

import os
import subprocess
import sys
import time

import pytest

from codai.api.engines.strata import StrataAdapter, ram_keep_gib
from codai.backends.managed_engine import _FIELDS
from codai.config import StrataConfig
from codai.models import host_ram, proc_mem


def test_auto_leaves_the_floor_a_staging_and_a_margin(monkeypatch):
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    keep = ram_keep_gib(StrataConfig())
    assert keep == host_ram.DEFAULT_FLOOR_GB + host_ram.STAGING_GB + host_ram.SIBLING_MARGIN_GB


def test_what_auto_leaves_admits_a_sibling_load_and_strata_alone_does_not(monkeypatch):
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    need = host_ram.estimate_need(total_need_gb=3.2, free_vram_gb=8.6)   # the embedder
    alone = host_ram.budget(kernel_available_gb=3.8)                     # Strata's own 4 GiB
    assert not host_ram.verdict(need, alone).ok
    left = host_ram.budget(kernel_available_gb=ram_keep_gib(StrataConfig()))
    assert host_ram.verdict(need, left).ok


@pytest.mark.parametrize("raw,want", [("engine", None), ("", None), ("10", 10.0),
                                      ("5.5", 5.5), ("0", 0.0)])
def test_explicit_values(raw, want):
    assert ram_keep_gib(StrataConfig(ram_keep_gb=raw)) == want


@pytest.mark.parametrize("raw", ["lots", "-1"])
def test_bad_values_are_refused(raw):
    with pytest.raises(RuntimeError, match="ram_keep_gb"):
        ram_keep_gib(StrataConfig(ram_keep_gb=raw))


def test_a_pod_keeps_strata_sizing(monkeypatch):
    monkeypatch.setenv("RUNPOD_POD_ID", "abc")
    assert ram_keep_gib(StrataConfig()) is None
    assert ram_keep_gib(StrataConfig(ram_keep_gb="6")) == 6.0


def test_the_launch_carries_the_keep_and_the_marker(tmp_path, monkeypatch):
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    env = StrataAdapter()._env(StrataConfig(), tmp_path, tmp_path, "k")
    # the reserve (auto = 7) plus Strata's own working set beside the experts (5)
    assert env["STRATA_RAM_KEEP_GIB"] == "12"
    assert env[proc_mem.RAM_SELF_SIZED_ENV] == "1"
    env = StrataAdapter()._env(StrataConfig(ram_keep_gb="engine"), tmp_path, tmp_path, "k")
    assert "STRATA_RAM_KEEP_GIB" not in env


def test_a_model_can_set_it_in_its_strata_block():
    assert "ram_keep_gb" in _FIELDS


def test_a_self_sized_subtree_is_not_in_the_fleet_total():
    code = "import time; time.sleep(30)"
    plain = subprocess.Popen([sys.executable, "-c", code])
    marked = subprocess.Popen([sys.executable, "-c",
                               "import subprocess,sys,time;"
                               f"subprocess.Popen([sys.executable,'-c',{code!r}]);time.sleep(30)"],
                              env={**os.environ, proc_mem.RAM_SELF_SIZED_ENV: "1"})
    try:
        time.sleep(1.0)
        pids = proc_mem.tree_pids()
        assert plain.pid in pids
        assert marked.pid not in pids
        import psutil
        grandchildren = [c.pid for c in psutil.Process(marked.pid).children()]
        assert grandchildren and not set(grandchildren) & set(pids)
    finally:
        for p in (plain, marked):
            for c in __import__("psutil").Process(p.pid).children(recursive=True):
                c.kill()
            p.kill()
