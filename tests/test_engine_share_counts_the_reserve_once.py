"""An engine's RAM share counts the reserve once.

coderai may use the host's total less ram_keep_gb. The share used to be "RAM
available now minus the reserve", and "available" already excludes everything
else, so the reserve came off twice: on zeiss (54.8 GiB, 33 free, coderai 6 GiB
of its own) a llamampere model got 25 GiB where the rule allows 32.
"""
from codai.config import StrataConfig
from codai.api.engines import strata
from codai.models import engine_cgroup
from codai.models.engine_cgroup import share_gib


def test_the_reserve_is_not_taken_twice_when_the_host_is_quiet():
    # 54.8 total, coderai holds 6, 40 free: the rule allows 54.8 - 8 - 6 = 40.8,
    # the free RAM less its slack is 38 -- not 40 - 8 = 32.
    assert share_gib(8, 40.0, 54.8, 6.0) == 38.0


def test_coderai_s_own_use_bounds_it_when_ram_is_plentiful():
    assert share_gib(8, 50.0, 54.8, 10.0) == 36.8


def test_what_is_really_free_still_bounds_it():
    # The rest of the host holds 16 GiB: only 32.8 is free, less the slack.
    assert share_gib(8, 32.8, 54.8, 6.0) == 30.8


def test_never_negative():
    assert share_gib(8, 1.0, 54.8, 50.0) == 0.0


def test_without_a_reading_of_coderai_s_use_it_is_available_minus_the_reserve():
    assert share_gib(8, 40.0, 54.8, None) == 32.0
    assert share_gib(8, 40.0, None, 6.0) == 32.0


def test_coderai_s_use_is_the_anon_of_the_group_above_the_engines(tmp_path, monkeypatch):
    top = tmp_path / "coderai"
    root = top / "engines"
    root.mkdir(parents=True)
    (root / "cgroup.procs").write_text("")
    (top / "memory.stat").write_text("anon 6442450944\nfile 4294967296\n")
    monkeypatch.setenv(engine_cgroup.ENV, str(root))
    assert engine_cgroup.coderai_anon_gib() == 6.0


def test_no_delegated_group_no_reading(monkeypatch):
    monkeypatch.delenv(engine_cgroup.ENV, raising=False)
    assert engine_cgroup.coderai_anon_gib() is None


def test_llamampere_and_strata_size_the_same_way(monkeypatch):
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    sizes = {"MemAvailable": 40.0, "MemTotal": 54.8}
    monkeypatch.setattr(engine_cgroup, "meminfo_gib", lambda f: sizes.get(f))
    monkeypatch.setattr(engine_cgroup, "coderai_anon_gib", lambda: 6.0)
    monkeypatch.setattr(strata, "_mem_available_gib", lambda: 40.0)
    monkeypatch.setattr(strata, "_mem_total_gib", lambda: 54.8)
    from codai.config import LlamAmpereConfig
    a = engine_cgroup.limit_gib(LlamAmpereConfig(ram_keep_gb="8"), "llamampere")
    b = strata.cgroup_limit_gib(StrataConfig(ram_keep_gb="8"))
    assert a == b == 38.0
