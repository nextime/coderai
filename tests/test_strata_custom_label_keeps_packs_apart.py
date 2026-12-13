"""A second Flash-Next build of the same size gets its own Strata packs.

`strata launch --model-path` names packs after the build size (packs/iq3_s), so
an abliterated IQ3_S beside the official IQ3_S would reuse and rebuild the other
model's packs. ``strata.custom_label`` passes --custom-label, and Strata keeps
that build under packs/<family tag>custom-<slug> (Flash-Next: qwen-custom-...).
"""
from codai.api.engines.strata import StrataAdapter
from codai.backends.managed_engine import _FIELDS
from codai.backends.overrides import apply
from codai.config import StrataConfig


def _argv(tmp_path, monkeypatch, **kw):
    monkeypatch.delenv("CODERAI_ENGINE_CGROUP", raising=False)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    cfg = StrataConfig(data_dir=str(tmp_path / "d"), **kw)
    return StrataAdapter().launch(cfg, tmp_path, model=str(model), host="127.0.0.1", port=1,
                                  key="k", ctx=4096, model_name="m", entry={}).argv


def test_without_a_label_the_launch_is_unchanged(tmp_path, monkeypatch):
    assert "--custom-label" not in _argv(tmp_path, monkeypatch)


def test_a_label_is_passed(tmp_path, monkeypatch):
    argv = _argv(tmp_path, monkeypatch, custom_label="  flash-next-abliterated ")
    assert argv[argv.index("--custom-label") + 1] == "flash-next-abliterated"


def test_it_is_a_per_model_setting():
    assert "custom_label" in _FIELDS
    cfg = apply(StrataConfig(), {"custom_label": "flash-next-abliterated"}, _FIELDS, "strata")
    assert cfg.custom_label == "flash-next-abliterated"
