"""One GGUF with an entry per engine: each engine serves its own entry.

zeiss, 2026-12-13: Qwen3.8-Flash-Next IQ3_S has a Strata entry
(qwen-3.8-flash-next) and a llamAmpere entry (qwen-3.8-flash-next-lamp) on the
SAME path. The llamAmpere engine registered the lamp entry under the path, the
name lookup matched the Strata entry first, and llamAmpere launched Strata.
And the RAM pre-check, handed only runtime kwargs, could not see the Strata
entry's cgroup and refused it on a spill estimate.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codai.models import host_ram as H
from codai.models import manager as M
from codai.models.manager import MultiModelManager, _model_entry_for

P = "/AI/guffcache/FN/FN-00001-of-00002.gguf"
STRATA = {"alias": "qwen-3.8-flash-next", "path": P, "backend": "strata",
          "strata": {"ram_cgroup_gb": 31}}
LAMP = {"alias": "qwen-3.8-flash-next-lamp", "path": P, "backend": "llamampere",
        "engine": "llamampere", "llamampere": {"ram_tier": "auto"}}


@pytest.fixture
def catalogue(monkeypatch):
    import codai.admin.routes as R

    class CM:
        models_data = {"text_models": [dict(STRATA), dict(LAMP)]}
    monkeypatch.setattr(R, "config_manager", CM())
    monkeypatch.setattr(M, "_trim_cpu_ram", lambda: None)
    return CM


def test_an_alias_names_its_own_entry(catalogue):
    assert _model_entry_for("qwen-3.8-flash-next-lamp")["backend"] == "llamampere"
    assert _model_entry_for("qwen-3.8-flash-next")["backend"] == "strata"


def test_the_path_reads_the_entry_of_the_engine_asking(catalogue):
    assert _model_entry_for(P)["backend"] == "strata"            # unchanged default
    assert _model_entry_for(P, engine="llamampere")["backend"] == "llamampere"
    assert _model_entry_for(P, engine="strata")["backend"] == "strata"


def test_the_engine_block_comes_from_that_entry(catalogue):
    from codai.backends.overrides import model_block
    assert model_block(P, "llamampere") == {"ram_tier": "auto"}
    assert model_block(P, "strata") == {"ram_cgroup_gb": 31}


def test_the_loader_routes_by_the_callers_engine(catalogue, monkeypatch):
    seen = {}

    class FakeBackend:
        def __init__(self, cfg=None):
            seen["cls"] = type(self).__name__

        def load_model(self, name, **kw):
            seen["name"] = name

    import codai.backends.llamasrv as L
    import codai.backends.managed_engine as ME
    monkeypatch.setattr(L, "LlamaSrvBackend", type("LlamaSrvBackend", (FakeBackend,), {}))
    monkeypatch.setattr(ME, "ManagedEngineBackend", type("ManagedEngineBackend", (FakeBackend,), {}))
    monkeypatch.setattr(M, "_engine_enabled", lambda e: e in ("strata", "llamampere"))
    monkeypatch.setattr(M, "ModelParserAdapter", lambda **k: None)
    monkeypatch.setattr("codai.models.looping.check_supported", lambda *a, **k: None)
    mm = M.ModelManager.__new__(M.ModelManager)
    mm.load_model(P, backend_type="llamampere")
    assert seen["cls"] == "LlamaSrvBackend" and mm.backend_type == "llamampere"
    mm.load_model(P, backend_type="strata")
    assert seen["cls"] == "ManagedEngineBackend" and mm.backend_type == "strata"


def _mgr(kernel):
    m = MultiModelManager.__new__(MultiModelManager)
    m.models = {}
    # What main.py registers: runtime kwargs, no backend, no engine blocks.
    m.config = {P: {"n_ctx": 524288, "path": P, "alias": "qwen-3.8-flash-next"}}
    m.model_backend_types = {P: "strata"}
    m._ram_admission_enabled = lambda: True
    m._get_model_used_vram_gb = lambda *a, **k: 73.5
    m._get_free_vram_gb = lambda **k: 25.0
    m._ram_cap_gb = lambda: None
    m._ram_admission_floor_gb = lambda: 4.0
    m._evict_idle_on_ram_enabled = lambda: False
    m._get_process_ram_gb = lambda: 0.0
    m._host_ram_budget = lambda: H.budget(kernel_available_gb=kernel, cap_gb=None,
                                          fleet_held_gb=0.0, floor_gb=4.0)
    m.unload_idle_models = lambda *a: None
    return m


def test_the_ram_precheck_finds_the_strata_cgroup(catalogue):
    # 73.5 GB against 25 GB free VRAM "spills" 48.4 GB: refused before. The
    # entry runs in a 31 GiB cgroup, which 39 GB available holds.
    _mgr(39.0).ensure_host_ram_for(P, requested_id="qwen-3.8-flash-next")
    with pytest.raises(H.HostRamExhausted):
        _mgr(23.4).ensure_host_ram_for(P, requested_id="qwen-3.8-flash-next")
