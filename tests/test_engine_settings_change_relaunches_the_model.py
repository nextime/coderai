"""A changed per-model engine setting reaches a model that is already loaded.

An engine server keeps the command line it started with, so a models.json
reload changed nothing for a loaded model: on zeiss a new Strata cgroup size
(``strata.ram_cgroup_gb``) took effect only when the engine happened to restart.
The backend records a launch signature at load; a reload unloads the models
whose signature no longer matches, and the next request relaunches them.
"""
import inspect
from types import SimpleNamespace

from codai.models.launch_sig import launch_signature, stale_launch_models

E = {"path": "/m/fn.gguf", "alias": "fn", "backend": "strata", "n_ctx": 524288,
     "strata": {"ram_cgroup_gb": 36}, "measured_vram_gb": 60.3}


def _loaded(entry, engine="strata"):
    be = SimpleNamespace(_launch_sig=launch_signature(entry, engine), _sig_name="fn",
                         _sig_engine=engine)
    return {"fn": SimpleNamespace(backend=be)}


def test_an_unchanged_entry_is_not_stale():
    assert stale_launch_models(_loaded(E), entry_for=lambda n: dict(E)) == []


def test_measurements_do_not_count():
    e = dict(E, measured_vram_gb=61.0, measured_ram_gb=None)
    assert stale_launch_models(_loaded(E), entry_for=lambda n: e) == []


def test_a_changed_engine_block_ctx_or_projector_is_stale():
    for change in ({"strata": {"ram_cgroup_gb": 31}}, {"n_ctx": 262144},
                   {"mmproj": "/m/mmproj.gguf"}):
        e = dict(E, **change)
        assert stale_launch_models(_loaded(E), entry_for=lambda n, e=e: e) == ["fn"]


def test_another_engines_block_does_not_count():
    e = dict(E, llamampere={"ram_tier": "auto"})
    assert stale_launch_models(_loaded(E), entry_for=lambda n: e) == []


def test_a_removed_entry_or_unsigned_backend_is_left_alone():
    assert stale_launch_models(_loaded(E), entry_for=lambda n: None) == []
    plain = {"x": SimpleNamespace(backend=SimpleNamespace())}
    assert stale_launch_models(plain, entry_for=lambda n: dict(E)) == []


def test_both_engine_backends_sign_their_launch_and_the_reload_checks_it():
    from codai.backends.llamasrv import LlamaSrvBackend
    from codai.backends.managed_engine import ManagedEngineBackend
    from codai.api import app as A
    for cls in (LlamaSrvBackend, ManagedEngineBackend):
        assert "launch_signature(" in inspect.getsource(cls)
    src = inspect.getsource(A.internal_reload_config)
    assert "stale_launch_models" in src and '"strata"' in src and '"llamampere"' in src
