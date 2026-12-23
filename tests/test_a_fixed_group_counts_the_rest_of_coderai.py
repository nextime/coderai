"""A memory group of a fixed size (``ram_cgroup_gb``) is held to the reserve
together with what the rest of coderai already holds.

coderai may use the host's total less ``ram_keep_gb``. An unfixed share already
subtracted coderai's own memory (other engines and models); a fixed size was
only checked alone against total - keep, so a 50 GiB group started on a 62.7 GiB
host with an 8 GiB reserve whatever the other engines held. It is now refused
(503, retryable) while group + others would cross the line, and the front makes
room first, as for any load over its budget. "auto" follows a machine-wide
``offload.ram_keep_gb``.
"""
import types

import pytest

from codai.api import llamasrv_worker as W
from codai.api.engines import strata as S
from codai.config import LlamAmpereConfig, OffloadConfig, StrataConfig
from codai.models import engine_cgroup as G, host_ram as H
from codai.models import manager as M
from codai.models.manager import MultiModelManager

TOTAL = 62.71
KEY = "llamampere::/m.gguf"


@pytest.fixture
def host(monkeypatch, tmp_path):
    monkeypatch.setattr(G, "root", lambda: tmp_path)
    monkeypatch.setattr(G, "meminfo_gib",
                        lambda f: {"MemTotal": TOTAL, "MemAvailable": 58.0}[f])
    made = []
    monkeypatch.setattr(G, "prepare",
                        lambda name, limit, **k: made.append((name, limit)) or tmp_path / name)
    return types.SimpleNamespace(tmp=tmp_path, made=made)


def _anon(monkeypatch, gib):
    monkeypatch.setattr(G, "coderai_anon_gib", lambda: gib)


def _cfg(**k):
    return LlamAmpereConfig(**{"ram_cgroup": "on", "ram_keep_gb": "8",
                               "ram_cgroup_gb": 50, "extra_args": "-cmoe", **k})


def test_the_group_starts_while_the_rest_of_coderai_leaves_room(monkeypatch, host):
    _anon(monkeypatch, 4.0)                      # 50 + 4 <= 62.71 - 8
    grp, why = W._memory_group(_cfg(), KEY)
    assert grp is not None and "fixed by ram_cgroup_gb" in why
    assert host.made[0][1] == 50 * G.GiB


def test_it_is_refused_when_other_engines_hold_too_much(monkeypatch, host):
    _anon(monkeypatch, 5.5)                      # 50 + 5.5 > 54.71
    with pytest.raises(H.HostRamExhausted) as e:
        W._memory_group(_cfg(), KEY)
    assert e.value.budget.binding == "reserve" and "8 GiB reserve" in str(e.value)
    assert host.made == []


def test_a_size_that_never_fits_stays_a_setting_error(monkeypatch, host):
    _anon(monkeypatch, 0.0)
    with pytest.raises(RuntimeError, match="ram_cgroup_gb 56") as e:
        W._memory_group(_cfg(ram_cgroup_gb=56), KEY)
    assert not isinstance(e.value, H.HostRamExhausted)


def test_the_groups_own_leftover_is_not_counted_as_other(monkeypatch, host):
    # A relaunch reuses its group: what its old server still holds there is not
    # another engine's memory.
    _anon(monkeypatch, 9.0)
    name = f"{W.engine_key(_cfg())}-m.gguf"
    (host.tmp / name).mkdir()
    (host.tmp / name / "memory.stat").write_text(f"anon {int(5 * G.GiB)}\nfile 0\n")
    assert G.held_by_others_gib(name) == 4.0
    assert W._memory_group(_cfg(), KEY)[0] is not None


def test_unreadable_own_use_does_not_refuse(monkeypatch, host):
    _anon(monkeypatch, None)
    assert W._memory_group(_cfg(), KEY)[0] is not None


def test_strata_follows_the_same_rule(monkeypatch, host):
    monkeypatch.setattr(S, "_mem_total_gib", lambda: TOTAL)
    _anon(monkeypatch, 3.0)
    assert S.cgroup_limit_gib(StrataConfig(ram_keep_gb="8", ram_cgroup_gb=46)) == 46.0
    _anon(monkeypatch, 9.0)
    with pytest.raises(H.HostRamExhausted):
        S.cgroup_limit_gib(StrataConfig(ram_keep_gb="8", ram_cgroup_gb=46), "strata-x")


# -- the machine-wide reserve ------------------------------------------------

def _ga(monkeypatch, keep):
    from codai.api import state
    monkeypatch.setattr(state, "get_global_args",
                        lambda: types.SimpleNamespace(ram_keep_gb=keep))
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)


def test_auto_follows_the_machine_wide_reserve(monkeypatch):
    _ga(monkeypatch, 8.0)
    assert H.default_keep_gb() == 8.0
    assert G.keep_gib(LlamAmpereConfig(ram_keep_gb="auto"), "llamampere") == 8.0
    assert S.ram_keep_gib(StrataConfig(ram_keep_gb="auto")) == 8.0
    # a per-model / per-engine number still wins
    assert G.keep_gib(LlamAmpereConfig(ram_keep_gb="6"), "llamampere") == 6.0


def test_unset_keeps_the_built_in_reserve(monkeypatch):
    _ga(monkeypatch, 0)
    assert H.default_keep_gb() == H.sibling_keep_gb() == 7.0
    assert OffloadConfig().ram_keep_gb == 0.0


def test_a_pod_still_has_no_reserve(monkeypatch):
    _ga(monkeypatch, 8.0)
    monkeypatch.setenv("RUNPOD_POD_ID", "p")
    assert G.keep_gib(LlamAmpereConfig(ram_keep_gb="auto"), "llamampere") is None


def test_ram_keep_gb_is_on_the_models_page():
    from codai.admin import engine_fields as E
    for engine in ("llamampere", "llamasrv", "strata"):
        f = {x["name"]: x for x in E.fields_for(engine)}
        assert "ram_keep_gb" in f and f["ram_keep_gb"]["help"], engine


# -- the front makes room first ------------------------------------------------

MKEY = "/AI/guffcache/fn/fn.gguf"


@pytest.fixture
def front(monkeypatch):
    monkeypatch.setattr(M, "_trim_cpu_ram", lambda: None)
    monkeypatch.setattr(G, "meminfo_gib", lambda f: {"MemTotal": TOTAL}[f])
    monkeypatch.setattr(G, "coderai_anon_gib", lambda: None)
    _ga(monkeypatch, 8.0)
    held = {"gb": 6.0 * 1.073741824}            # coderai holds 6 GiB
    evicted = []

    def evict(target, for_key=""):
        evicted.append(round(target, 2))
        held["gb"] = min(held["gb"], target)

    m = MultiModelManager.__new__(MultiModelManager)
    m.models, m.config = {}, {MKEY: {"backend": "llamampere",
                                     "llamampere": {"ram_cgroup": "on",
                                                    "ram_cgroup_gb": 50}}}
    m._ram_admission_enabled = lambda: True
    m._get_model_used_vram_gb = lambda *a, **k: 0.0
    m._get_free_vram_gb = lambda **k: 0.0
    m._ram_cap_gb = lambda: None
    m._ram_admission_floor_gb = lambda: 4.0
    m._evict_idle_on_ram_enabled = lambda: True
    m._get_process_ram_gb = lambda: held["gb"]
    m._host_ram_budget = lambda: H.budget(kernel_available_gb=57.0, cap_gb=None,
                                          fleet_held_gb=0.0, floor_gb=4.0)
    m._evict_models_for_ram = evict
    m.unload_idle_models = lambda *a: None
    m._engine_setting = lambda backend, ent, field: (ent.get(backend) or {}).get(field)
    return types.SimpleNamespace(m=m, held=held, evicted=evicted)


def test_the_front_evicts_toward_the_reserve_then_admits(front):
    front.m.ensure_host_ram_for(MKEY)            # 50 > 62.71 - 8 - 6 = 48.71
    assert len(front.evicted) == 1               # evicted down by the shortfall
    assert front.m._reserve_budget(front.m.config[MKEY]).gb >= 50


def test_the_front_refuses_when_nothing_idle_frees_enough(front):
    front.m._evict_models_for_ram = lambda target, for_key="": front.evicted.append(target)
    with pytest.raises(H.HostRamExhausted) as e:
        front.m.ensure_host_ram_for(MKEY)
    assert e.value.budget.binding == "reserve"


def test_the_front_leaves_other_loads_alone(front):
    # a model without a fixed group is not held to the reserve here
    front.m.config[MKEY]["llamampere"]["ram_cgroup_gb"] = 0
    front.m.config[MKEY]["measured_ram_gb"] = 40
    front.m.ensure_host_ram_for(MKEY)            # 40 fits 57 - 4
    assert front.evicted == []
