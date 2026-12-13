"""Images reach an engine model only when it is launched able to read them.

llamAmpere loads a projector from the entry's ``mmproj``; Strata launches its
picture reader (``--vision on``) for Qwen3.8-Flash-Next when the entry names an
mmproj. A model launched without one reports supports_vision False, so text.py
refuses an image instead of letting the model answer about nothing.
"""
import inspect

from codai.api.engines.strata import StrataAdapter
from codai.backends.managed_engine import _FIELDS
from codai.config import StrataConfig


def _launch(cfg, tmp_path, entry):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    return StrataAdapter().launch(cfg, tmp_path, model=str(model), host="127.0.0.1",
                                  port=1, key="k", ctx=4096, model_name="m", entry=entry)


def _vision(argv):
    return argv[argv.index("--vision") + 1]


def test_strata_auto_follows_the_entrys_projector(tmp_path, monkeypatch):
    monkeypatch.delenv("CODERAI_ENGINE_CGROUP", raising=False)
    mm = tmp_path / "mmproj.gguf"
    mm.write_bytes(b"x")
    cfg = StrataConfig(data_dir=str(tmp_path / "d"))
    assert _vision(_launch(cfg, tmp_path, {"mmproj": str(mm)}).argv) == "on"
    assert _vision(_launch(cfg, tmp_path, {}).argv) == "off"
    assert _vision(_launch(cfg, tmp_path, {"mmproj": str(tmp_path / "gone.gguf")}).argv) == "off"


def test_strata_on_and_off_force_it(tmp_path):
    assert StrataAdapter.vision_on(StrataConfig(vision="on"), {})
    assert not StrataAdapter.vision_on(StrataConfig(vision="off"), {"mmproj": __file__})
    assert "vision" in _FIELDS


def test_the_backends_set_supports_vision_from_the_launch():
    from codai.backends.llamasrv import LlamaSrvBackend
    from codai.backends.managed_engine import ManagedEngineBackend
    assert "self.supports_vision = bool(_mm)" in inspect.getsource(LlamaSrvBackend)
    assert "vision_on" in inspect.getsource(ManagedEngineBackend)
