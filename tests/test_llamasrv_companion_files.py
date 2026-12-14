"""Companion files ({file:NAME} in extra_args) and remote mmproj for llamasrv/llamampere,
and what of them travels to a pod."""
import types

import pytest

from codai.backends import llamasrv as ls
from codai.api import runpod_worker as rw


class _Cfg(types.SimpleNamespace):
    pass


def _backend(entry, extra="", env=""):
    b = ls.LlamaSrvBackend.__new__(ls.LlamaSrvBackend)
    b._cfg = _Cfg(extra_args=extra, extra_env=env)
    b._entry_for = lambda name: entry
    return b


@pytest.fixture
def fake_apply(monkeypatch):
    def apply(cfg, blk, fields, key):
        new = _Cfg(**vars(cfg)); [setattr(new, k, v) for k, v in blk.items()]; return new
    import codai.backends.overrides as ov
    monkeypatch.setattr(ov, "apply", apply)


def test_file_token_replaced_by_local_path(tmp_path, fake_apply):
    f = tmp_path / "table.gguf"; f.write_bytes(b"x")
    b = _backend({"files": {"ple": str(f)}}, extra="--jinja --ple {file:ple}", env="A={file:ple}")
    cfg = b._with_companion_files("m", "llamampere")
    assert cfg.extra_args == f"--jinja --ple {f}" and cfg.extra_env == f"A={f}"


def test_remote_file_is_fetched(tmp_path, fake_apply, monkeypatch):
    got = tmp_path / "dl.gguf"; got.write_bytes(b"x")
    seen = []
    import codai.models.cache as cache
    monkeypatch.setattr(cache, "load_model", lambda p: (seen.append(p), str(got))[1])
    b = _backend({"files": {"ple": "https://example.org/t.gguf"}}, extra="--ple {file:ple}")
    assert b._with_companion_files("m", "llamampere").extra_args == f"--ple {got}"
    assert seen == ["https://example.org/t.gguf"]


def test_missing_file_stops_the_launch(fake_apply, monkeypatch):
    import codai.models.cache as cache
    monkeypatch.setattr(cache, "load_model", lambda p: None)
    b = _backend({"files": {"ple": "https://example.org/t.gguf"}}, extra="--ple {file:ple}")
    with pytest.raises(RuntimeError, match="companion file 'ple'"):
        b._with_companion_files("m", "llamampere")


def test_undefined_token_stops_the_launch(fake_apply):
    b = _backend({"files": {}}, extra="--ple {file:ple}")
    with pytest.raises(RuntimeError, match="does not define"):
        b._with_companion_files("m", "llamampere")


def test_no_tokens_leaves_config_alone():
    b = _backend({"files": {"ple": "/x"}}, extra="--jinja")
    assert b._with_companion_files("m", "llamampere") is b._cfg


def test_remote_mmproj_is_fetched(tmp_path, monkeypatch):
    got = tmp_path / "mm.gguf"; got.write_bytes(b"x")
    import codai.models.cache as cache
    monkeypatch.setattr(cache, "load_model", lambda p: str(got))
    b = _backend({"mmproj": "https://example.org/mm.gguf"})
    assert b._resolve_mmproj("m") == str(got)


def test_seed_carries_remote_files_and_mmproj_but_not_local_ones():
    import json
    entry = {"path": "/local/m.gguf", "backend": "llamampere",
             "mmproj": "https://example.org/mm.gguf",
             "files": {"ple": "https://example.org/t.gguf", "local": "/AI/x.gguf"},
             "llamampere": {"extra_args": "--ple {file:ple}"}}
    out = json.loads(rw.seed_model_env(entry, "m", "https://example.org/m.gguf"))
    out = out[0] if isinstance(out, list) else out
    assert out["mmproj"] == "https://example.org/mm.gguf"
    assert out["files"] == {"ple": "https://example.org/t.gguf"}
    local = dict(entry, mmproj="/AI/mm.gguf")
    out2 = json.loads(rw.seed_model_env(local, "m", "https://example.org/m.gguf"))
    out2 = out2[0] if isinstance(out2, list) else out2
    assert "mmproj" not in out2
