"""Strata in a memory cgroup of its own: the kernel holds the reserve.

zeiss, 2026-12-08: with the prompt reads unbuffered, Strata still died mid-prompt.
The kernel's own record: 18.4 GB of file cache on the books, swap full, and a
global OOM that took Strata and nexmesh-node. Free RAM read ~17 GB thirty seconds
before. Any reserve Strata computes from that figure is a guess; a cgroup limit
charges its file cache to it and is enforced by the kernel.
"""

import pytest

import codai.api.engines.strata as strata
from codai.api.engines.strata import StrataAdapter, cgroup_limit_gib, use_cgroup
from codai.api.managed_engine_worker import _preexec
from codai.backends.managed_engine import _FIELDS
from codai.config import StrataConfig
from codai.models import engine_cgroup


@pytest.fixture
def delegated(tmp_path, monkeypatch):
    """A stand-in for a delegated cgroup v2 directory."""
    root = tmp_path / "cg"
    root.mkdir()
    (root / "cgroup.procs").write_text("")
    (root / "cgroup.subtree_control").write_text("")
    monkeypatch.setenv(engine_cgroup.ENV, str(root))
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    monkeypatch.setattr(strata, "_mem_available_gib", lambda: 38.0)
    return root


def _launch(cfg, tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    return StrataAdapter().launch(cfg, tmp_path, model=str(model), host="127.0.0.1",
                                  port=1, key="k", ctx=4096, model_name="m", entry={})


def test_no_delegated_cgroup_no_change(tmp_path, monkeypatch):
    monkeypatch.delenv(engine_cgroup.ENV, raising=False)
    assert engine_cgroup.root() is None
    assert not use_cgroup(StrataConfig(ram_keep_gb="8"))
    launch = _launch(StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "d")), tmp_path)
    assert launch.cgroup is None


def test_on_without_one_refuses(monkeypatch):
    monkeypatch.delenv(engine_cgroup.ENV, raising=False)
    with pytest.raises(RuntimeError):
        use_cgroup(StrataConfig(ram_cgroup="on"))
    assert "ram_cgroup" in _FIELDS


def test_the_limit_is_available_minus_the_reserve(delegated):
    assert cgroup_limit_gib(StrataConfig(ram_keep_gb="8")) == 30.0


def test_the_launch_runs_inside_the_limited_group(delegated, tmp_path):
    launch = _launch(StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "d")), tmp_path)
    grp = launch.cgroup
    assert grp is not None and grp.parent == delegated
    assert int((grp / "memory.max").read_text()) == 30 * engine_cgroup.GiB
    assert int((grp / "memory.high").read_text()) < 30 * engine_cgroup.GiB
    assert "memory" in (delegated / "cgroup.subtree_control").read_text()
    # inside the group Strata keeps only its own working set; the kernel holds the 8
    assert launch.env["STRATA_RAM_KEEP_GIB"] == "5"
    assert "conversation-cache-min-free-mib=8192" not in " ".join(launch.argv)


def test_off_keeps_the_estimated_reserve(delegated, tmp_path):
    launch = _launch(StrataConfig(ram_keep_gb="8", ram_cgroup="off",
                                  data_dir=str(tmp_path / "d")), tmp_path)
    assert launch.cgroup is None
    assert launch.env["STRATA_RAM_KEEP_GIB"] == "13"


def test_too_little_left_refuses_to_start(delegated, tmp_path, monkeypatch):
    monkeypatch.setattr(strata, "_mem_available_gib", lambda: 9.0)
    with pytest.raises(RuntimeError):
        _launch(StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "d")), tmp_path)


def test_the_child_joins_before_it_execs(delegated, tmp_path):
    launch = _launch(StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "d")), tmp_path)
    pre = _preexec(launch)
    assert pre is not None
    pre()
    assert (launch.cgroup / "cgroup.procs").read_text() == "0"


def test_the_relaunch_guard_works_inside_the_group(delegated, tmp_path):
    import json
    state = tmp_path / "state" / "m"
    d = state / "state" / "strata" / "launch"
    d.mkdir(parents=True)
    (d / "x.engine.log").write_text("engine started:\ncomplement ready: resident 20.00 GiB, x\n")
    (state / strata.RUN_MARK).write_text(json.dumps({"stopped": False}))
    launch = _launch(StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "d")), tmp_path)
    # limit 30, the dead run held 20: keep 10 so the copy is no bigger
    assert launch.env["STRATA_RAM_KEEP_GIB"] == "10"
