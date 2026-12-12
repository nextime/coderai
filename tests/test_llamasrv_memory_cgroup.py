"""llama-server in a memory cgroup of its own, and memory.high as a setting.

Strata has run in a kernel-enforced memory cgroup since 2026-12-08; llamampere
had none, so a model whose experts or KV spill to host RAM (Qwen4-35B-A3B at 1M)
was bounded by nothing. And memory.high was a fixed 0.5 GiB below memory.max:
on zeiss a Strata group sat in that band for a whole run (memory.events high in
the millions, max and oom 0) and decoded at 6-8 tok/s against 20-36 before.
"""
import pytest

import codai.api.llamasrv_worker as worker
from codai.backends.llamasrv import _LLAMASRV_FIELDS
from codai.backends.managed_engine import _FIELDS as _STRATA_FIELDS
from codai.config import LlamAmpereConfig, StrataConfig
from codai.models import engine_cgroup

GiB = engine_cgroup.GiB


@pytest.fixture
def delegated(tmp_path, monkeypatch):
    root = tmp_path / "cg"
    root.mkdir()
    (root / "cgroup.procs").write_text("")
    (root / "cgroup.subtree_control").write_text("")
    monkeypatch.setenv(engine_cgroup.ENV, str(root))
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    sizes = {"MemAvailable": 40.0, "MemTotal": 54.8}
    monkeypatch.setattr(engine_cgroup, "meminfo_gib", lambda f: sizes.get(f))
    return root


def test_off_by_default_nothing_changes(delegated):
    grp, why = worker._memory_group(LlamAmpereConfig(), "/AI/m.gguf")
    assert grp is None and why == ""


def test_on_puts_the_server_in_a_limited_group_per_model(delegated):
    cfg = LlamAmpereConfig(ram_cgroup="on", ram_keep_gb="8")
    grp, why = worker._memory_group(cfg, "/AI/qwen4/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
    assert grp.parent == delegated
    assert grp.name.startswith("llamampere-Qwen4-35B-A3B-UD-Q4_K_M")
    assert int((grp / "memory.max").read_text()) == 32 * GiB          # 40 available - 8
    assert int((grp / "memory.high").read_text()) == 32 * GiB - GiB // 2
    assert (grp / "memory.swap.max").read_text() if (grp / "memory.swap.max").exists() else True
    assert "32 GiB" in why and "0.5 GiB below" in why


def test_high_equal_to_max_when_the_margin_is_zero(delegated):
    cfg = LlamAmpereConfig(ram_cgroup="on", ram_keep_gb="8", ram_cgroup_high_margin_gb=0)
    grp, why = worker._memory_group(cfg, "/AI/m.gguf")
    assert (grp / "memory.high").read_text() == (grp / "memory.max").read_text()
    assert "memory.high = memory.max" in why


def test_a_fixed_size_must_leave_the_reserve_of_the_total(delegated):
    ok = LlamAmpereConfig(ram_cgroup="on", ram_keep_gb="8", ram_cgroup_gb=46)
    grp, _ = worker._memory_group(ok, "/AI/m.gguf")
    assert int((grp / "memory.max").read_text()) == 46 * GiB
    with pytest.raises(RuntimeError, match="reserve"):
        worker._memory_group(LlamAmpereConfig(ram_cgroup="on", ram_keep_gb="8",
                                              ram_cgroup_gb=50), "/AI/m.gguf")


def test_on_without_a_delegated_cgroup_refuses(monkeypatch):
    monkeypatch.delenv(engine_cgroup.ENV, raising=False)
    with pytest.raises(RuntimeError, match="ram_cgroup is on"):
        worker._memory_group(LlamAmpereConfig(ram_cgroup="on"), "/AI/m.gguf")


def test_a_negative_margin_is_refused():
    with pytest.raises(RuntimeError, match="ram_cgroup_high_margin_gb"):
        engine_cgroup.high_margin_bytes(StrataConfig(ram_cgroup_high_margin_gb=-1), "strata")


def test_every_setting_can_be_set_per_model():
    for f in ("ram_cgroup", "ram_keep_gb", "ram_cgroup_gb", "ram_cgroup_high_margin_gb"):
        assert f in _LLAMASRV_FIELDS
    assert "ram_cgroup_high_margin_gb" in _STRATA_FIELDS


def test_strata_keeps_its_old_band_unless_asked(delegated, tmp_path, monkeypatch):
    import codai.api.engines.strata as strata
    monkeypatch.setattr(strata, "_mem_available_gib", lambda: 38.0)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")

    def launch(cfg):
        return strata.StrataAdapter().launch(cfg, tmp_path, model=str(model), host="127.0.0.1",
                                             port=1, key="k", ctx=4096, model_name="m", entry={})
    g = launch(StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "d"))).cgroup
    assert int((g / "memory.max").read_text()) - int((g / "memory.high").read_text()) == GiB // 2
    g = launch(StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "d"),
                            ram_cgroup_high_margin_gb=0)).cgroup
    assert (g / "memory.max").read_text() == (g / "memory.high").read_text()
