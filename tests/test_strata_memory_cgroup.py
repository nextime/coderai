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


# zeiss, 2026-12-10: "available now minus 8" gave Strata 25 GiB (1.4 tok/s on a
# 378K-token conversation); a fixed 46 GiB measured 4.6-6.1 tok/s.

def test_a_fixed_size_overrides_the_available_figure(delegated, monkeypatch):
    monkeypatch.setattr(strata, "_mem_total_gib", lambda: 54.8)
    assert cgroup_limit_gib(StrataConfig(ram_keep_gb="8", ram_cgroup_gb=46)) == 46.0
    assert "ram_cgroup_gb" in _FIELDS


def test_the_fixed_group_is_that_size(delegated, tmp_path, monkeypatch):
    monkeypatch.setattr(strata, "_mem_total_gib", lambda: 54.8)
    launch = _launch(StrataConfig(ram_keep_gb="8", ram_cgroup_gb=46,
                                  data_dir=str(tmp_path / "d")), tmp_path)
    assert int((launch.cgroup / "memory.max").read_text()) == 46 * engine_cgroup.GiB
    assert launch.env["STRATA_RAM_KEEP_GIB"] == "5"


def test_a_fixed_size_must_leave_the_reserve(delegated, monkeypatch):
    monkeypatch.setattr(strata, "_mem_total_gib", lambda: 54.8)
    with pytest.raises(RuntimeError, match="ram_cgroup_gb"):
        cgroup_limit_gib(StrataConfig(ram_keep_gb="8", ram_cgroup_gb=50))


def test_zero_keeps_available_minus_the_reserve(delegated):
    assert cgroup_limit_gib(StrataConfig(ram_keep_gb="8", ram_cgroup_gb=0)) == 30.0


def test_a_bad_fixed_size_refuses(delegated):
    with pytest.raises(RuntimeError, match="ram_cgroup_gb"):
        cgroup_limit_gib(StrataConfig(ram_keep_gb="8", ram_cgroup_gb=-1))


def test_a_fixed_size_without_a_reserve_still_gets_its_group(delegated, tmp_path, monkeypatch):
    # The live workaround for the reserve being counted inside the group was
    # ram_keep_gb off + ram_cgroup_gb: under "auto" that ran Strata with no group
    # at all and no reserve. A fixed size now asks for the group by itself, and
    # inside it Strata keeps only its working set.
    monkeypatch.setattr(strata, "_mem_total_gib", lambda: 54.8)
    cfg = StrataConfig(ram_keep_gb="off", ram_cgroup_gb=31, data_dir=str(tmp_path / "d"))
    assert use_cgroup(cfg)
    launch = _launch(cfg, tmp_path)
    assert int((launch.cgroup / "memory.max").read_text()) == 31 * engine_cgroup.GiB
    assert launch.env["STRATA_RAM_KEEP_GIB"] == "5"


def test_no_reserve_and_no_size_stays_outside(delegated):
    assert not use_cgroup(StrataConfig(ram_keep_gb="off"))


def test_the_generic_group_follows_a_fixed_size_too(delegated):
    from codai.config import LlamAmpereConfig
    assert engine_cgroup.wanted(LlamAmpereConfig(ram_cgroup="auto", ram_keep_gb="engine",
                                                 ram_cgroup_gb=20), "llamampere")
    assert not engine_cgroup.wanted(LlamAmpereConfig(ram_cgroup="auto", ram_keep_gb="engine"),
                                    "llamampere")
