"""ram_keep_gb is what stays free while Strata RUNS, not only when it sizes.

zeiss, 2026-12-07: ram_keep_gb 8. Strata took the 8 GiB off the free RAM for its
page-locked expert copy, then allocated ~5 GiB of its own (prompt buffers,
staging, shared segments) and parked conversations down to its own 2.5 GiB
floor -- all out of the 8. The kernel's OOM killer took strata-host three times
in five minutes, and each relaunch, sized from the RAM the kill had just freed,
pinned more than the last.
"""

import pytest

from codai.api.engines.strata import (StrataAdapter, _park_floor_args,
                                      engine_keep_gib, ram_keep_gib)
from codai.backends.managed_engine import _FIELDS
from codai.config import StrataConfig


def test_the_engine_is_told_the_reserve_plus_its_own_working_set():
    cfg = StrataConfig(ram_keep_gb="8")
    assert ram_keep_gib(cfg) == 8.0
    assert engine_keep_gib(cfg) == 13.0


def test_the_working_set_is_a_setting():
    assert engine_keep_gib(StrataConfig(ram_keep_gb="8", ram_self_gb=3.5)) == 11.5
    assert engine_keep_gib(StrataConfig(ram_keep_gb="8", ram_self_gb=0)) == 8.0
    assert "ram_self_gb" in _FIELDS


def test_engine_sizing_stays_engine_sizing():
    assert engine_keep_gib(StrataConfig(ram_keep_gb="engine")) is None


def test_the_launch_env_carries_the_engine_figure(tmp_path, monkeypatch):
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    env = StrataAdapter()._env(StrataConfig(ram_keep_gb="8"), tmp_path, tmp_path, "k")
    assert env["STRATA_RAM_KEEP_GIB"] == "13"


def test_parking_stops_at_the_reserve():
    args = _park_floor_args(StrataConfig(ram_keep_gb="8"))
    assert args == ["--set", "conversation-cache-min-free-mib=8192",
                    "--set", "session-min-free-mib=8192"]


def test_a_small_reserve_does_not_lower_strata_own_floors():
    assert _park_floor_args(StrataConfig(ram_keep_gb="2")) == []
    assert _park_floor_args(StrataConfig(ram_keep_gb="engine")) == []


def test_the_launch_passes_the_park_floor(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    cfg = StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "d"))
    launch = StrataAdapter().launch(cfg, tmp_path, model=str(model), host="127.0.0.1",
                                    port=1, key="k", ctx=4096, model_name="m", entry={})
    joined = " ".join(launch.argv)
    assert "--set conversation-cache-min-free-mib=8192" in joined


def test_a_bad_working_set_is_refused():
    with pytest.raises(RuntimeError, match="ram_self_gb"):
        engine_keep_gib(StrataConfig(ram_keep_gb="8", ram_self_gb="lots"))
