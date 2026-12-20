"""A model can loop: run its core layers several times per token.

Looping is a per-model ``loop`` block in models.json, read by the engine from
its environment at launch (``LLAMA_LOOP_*``), and only some engines have it. So
the guarantees these tests hold are:

* the block -- absent means nothing changes; a block that cannot be served is
  refused naming the field, never silently half-applied;
* the engine -- a looped model on an engine that cannot loop is REFUSED, at
  save and at load, not served unlooped;
* the model -- passes and knobs are checked against what the GGUF (and the
  adapter) say they support, read from the header without loading anything;
* the launch -- the right environment reaches the server, and a server started
  with another one is relaunched rather than reused;
* the adapter -- converted once, cached next to the model, keyed on everything
  that changes the output, reused after;
* a config reload -- a loaded model whose setting changed is found, so it can be
  unloaded and the next request launches it with the new one.
"""

import json
import os
import pathlib
import struct
import sys
import textwrap
from types import SimpleNamespace

import pytest

from codai.models import looping
from codai.models.looping import (LoopConfigError, LoopInfo, LoopSpec,
                                  LoopUnsupportedError)

ROOT = pathlib.Path(__file__).resolve().parent.parent


# ------------------------------------------------------------- GGUF fixture --

def _gguf(path, arch, kv=None, with_array=True):
    """A header-only GGUF: architecture, the given keys, and a string array
    (tokenizer-like) that the reader has to skip past correctly."""
    def s(b):
        b = b.encode()
        return struct.pack("<Q", len(b)) + b
    items = [(b"general.architecture", 8, s(arch))]
    if with_array:
        toks = ["<s>", "hello", "world"]
        items.append((b"tokenizer.ggml.tokens", 9,
                      struct.pack("<IQ", 8, len(toks)) + b"".join(s(t) for t in toks)))
        items.append((b"tokenizer.ggml.scores", 9,
                      struct.pack("<IQ", 6, 3) + struct.pack("<3f", 0, 1, 2)))
    for k, v in (kv or {}).items():
        if isinstance(v, float):
            items.append((k.encode(), 6, struct.pack("<f", v)))
        elif isinstance(v, str):
            items.append((k.encode(), 8, s(v)))
        else:
            items.append((k.encode(), 4, struct.pack("<I", v)))
    blob = b"GGUF" + struct.pack("<IQQ", 3, 0, len(items))
    for k, t, v in items:
        blob += struct.pack("<Q", len(k)) + k + struct.pack("<I", t) + v
    pathlib.Path(path).write_bytes(blob)
    return str(path)


def _looped_27b(tmp_path, count=3, max_passes=4):
    return _gguf(tmp_path / "looped-27b.gguf", "qwen35",
                 {"qwen35.loop.start": 16, "qwen35.loop.end": 40,
                  "qwen35.loop.count": count, "qwen35.loop.max_passes": max_passes})


# ---------------------------------------------------------------- the block --

def test_no_block_means_nothing_changes():
    assert looping.normalise_loop_block(None) == {}
    assert looping.normalise_loop_block({}) == {}
    assert looping.normalise_loop_block({"enabled": False}) == {}
    assert looping.spec_from_block(None) is None
    assert looping.loop_signature({"path": "/m/x.gguf"}) == ""


def test_the_stored_block_drops_defaults():
    blk = looping.normalise_loop_block(
        {"enabled": "on", "passes": "2", "adapter_type": "f16", "lsa": "auto",
         "split_phys": "off", "cd_omega": "0.15", "anchor_layer": ""})
    assert blk == {"enabled": True, "passes": 2, "split_phys": False,
                   "cd_omega": 0.15}


def test_a_disabled_block_keeps_its_settings_but_serves_nothing():
    blk = looping.normalise_loop_block({"enabled": False, "passes": 3})
    assert blk == {"enabled": False, "passes": 3}
    assert looping.spec_from_block(blk) is None


@pytest.mark.parametrize("raw, field", [
    ({"enabled": True, "passes": 0.5}, "passes"),
    ({"enabled": True, "passes": 99}, "passes"),
    ({"enabled": True, "passes": "x"}, "passes"),
    ({"enabled": "maybe"}, "enabled"),
    ({"enabled": True, "lsa": "sometimes"}, "lsa"),
    ({"enabled": True, "cd_omega": 2}, "cd_omega"),
    ({"enabled": True, "anchor_layer": -1}, "anchor_layer"),
    ({"enabled": True, "adapter_type": "q4"}, "adapter_type"),
    ({"enabled": True, "adapter": "https://example.invalid/a.safetensors"}, "adapter"),
    ({"enabled": True, "pases": 2}, "unknown"),
])
def test_a_bad_block_is_refused_naming_the_field(raw, field):
    with pytest.raises(LoopConfigError, match=field):
        looping.normalise_loop_block(raw)


def test_adapter_references():
    r = looping.parse_adapter_ref("owner/repo")
    assert (r.kind, r.repo, r.filename, r.revision) == ("hf", "owner/repo", "", "")
    r = looping.parse_adapter_ref("hf://owner/repo/sub/ckpt_final.safetensors@v2")
    assert (r.repo, r.filename, r.revision) == ("owner/repo",
                                                 "sub/ckpt_final.safetensors", "v2")
    r = looping.parse_adapter_ref("/abs/adapter.gguf")
    assert r.kind == "local" and r.path == "/abs/adapter.gguf"
    with pytest.raises(LoopConfigError):
        looping.parse_adapter_ref("justaname")


# ------------------------------------------------------------- the launch --

def test_the_environment_for_each_knob():
    spec = LoopSpec(enabled=True, passes=3, lsa=False, split_phys=True,
                    cd_omega=0.15, anchor_layer=7)
    assert looping.loop_env(spec, adapter_gguf="/m/a.gguf") == {
        "LLAMA_LOOP_PASSES": "3", "LLAMA_LOOP_ADAPTER": "/m/a.gguf",
        "LLAMA_LOOP_LSA": "0", "LLAMA_LOOP_SPLIT_PHYS": "1",
        "LLAMA_LOOP_CD_OMEGA": "0.15", "LLAMA_LOOP_ANCHOR_LAYER": "7"}


def test_unset_knobs_leave_the_engine_default():
    """Nothing set = nothing passed: the engine's own default (the file's pass
    count, LSA on with a map, the physical split) is what applies."""
    assert looping.loop_env(LoopSpec(enabled=True)) == {}


# ------------------------------------------------------------ the GGUF header --

def test_the_header_reader_finds_the_loop_keys_past_arrays(tmp_path):
    p = _looped_27b(tmp_path)
    info = looping.loop_info(p)
    assert info == LoopInfo(arch="qwen35", looped=True, count=3, max_passes=4)
    plain = looping.loop_info(_gguf(tmp_path / "flash.gguf", "qwen4exp"))
    assert plain.arch == "qwen4exp" and not plain.looped


def test_a_non_gguf_is_not_read_as_one(tmp_path):
    p = tmp_path / "x.gguf"
    p.write_bytes(b"NOPE" + b"\0" * 32)
    with pytest.raises(ValueError):
        looping.read_gguf_kv(str(p))


# --------------------------------------------------- validation vs the model --

def test_passes_within_the_files_limit(tmp_path):
    base = looping.loop_info(_looped_27b(tmp_path, max_passes=4))
    assert looping.validate_against(LoopSpec(enabled=True, passes=1), base) == "native"
    assert looping.validate_against(LoopSpec(enabled=True, passes=4), base) == "native"
    with pytest.raises(LoopConfigError, match="max 4"):
        looping.validate_against(LoopSpec(enabled=True, passes=5), base)


def test_the_adapters_limit_wins_over_the_bases(tmp_path):
    base = LoopInfo(arch="qwen4exp")
    assert looping.validate_against(LoopSpec(enabled=True, passes=2), base,
                                    adapter_max=2, adapter_given=True) == "overlay"
    with pytest.raises(LoopConfigError, match="adapter"):
        looping.validate_against(LoopSpec(enabled=True, passes=3), base,
                                 adapter_max=2, adapter_given=True)


def test_a_base_that_is_not_looped_needs_an_adapter():
    with pytest.raises(LoopConfigError, match="loop.adapter"):
        looping.validate_against(LoopSpec(enabled=True), LoopInfo(arch="qwen4exp"))
    with pytest.raises(LoopConfigError, match="not a looped model"):
        looping.validate_against(LoopSpec(enabled=True), LoopInfo(arch="llama"))


def test_an_already_looped_file_takes_no_adapter(tmp_path):
    base = looping.loop_info(_looped_27b(tmp_path))
    with pytest.raises(LoopConfigError, match="already looped"):
        looping.validate_against(LoopSpec(enabled=True, adapter="o/r"), base,
                                 adapter_given=True)


def test_each_architecture_gets_its_adapter_format():
    spec = LoopSpec(enabled=True, adapter="o/r")
    assert looping.validate_against(spec, LoopInfo(arch="qwen4exp"),
                                    adapter_given=True) == "overlay"
    assert looping.validate_against(spec, LoopInfo(arch="qwen35"),
                                    adapter_given=True) == "merged"
    with pytest.raises(LoopConfigError, match="no loop adapter format"):
        looping.validate_against(spec, LoopInfo(arch="gemma4"), adapter_given=True)


def test_a_fixed_loop_refuses_a_pass_count():
    """Inkling's passes are in the file; the engine never reads LLAMA_LOOP_PASSES
    for it, so a pass setting would be ignored. Refused instead."""
    base = LoopInfo(arch="inkling2_loop", looped=True, count=3)
    assert looping.validate_against(LoopSpec(enabled=True), base) == "native"
    with pytest.raises(LoopConfigError, match="fixed"):
        looping.validate_against(LoopSpec(enabled=True, passes=2), base)


def test_a_knob_the_architecture_ignores_is_refused():
    base = LoopInfo(arch="qwen4exp")
    with pytest.raises(LoopConfigError, match="lsa"):
        looping.validate_against(LoopSpec(enabled=True, lsa=True), base,
                                 adapter_given=True)
    with pytest.raises(LoopConfigError, match="cd_omega"):
        looping.validate_against(LoopSpec(enabled=True, cd_omega=0.1), base,
                                 adapter_given=True)
    # split_phys applies to every looped model
    looping.validate_against(LoopSpec(enabled=True, split_phys=False), base,
                             adapter_given=True)


# --------------------------------------------------------------- the engine --

def test_only_a_loop_engine_can_loop():
    assert looping.engine_supports_loop("llamampere") == (True, "")
    for eng in ("", "llamasrv", "vllm", "strata", "remote"):
        ok, why = looping.engine_supports_loop(eng)
        assert not ok and "llamampere" in why and "turn looping off" in why


def _catalogue(monkeypatch, entries, enabled=("llamampere",)):
    from codai.models import manager as real
    monkeypatch.setattr(real, "_model_entry_for",
                        lambda name: next((e for e in entries
                                           if e.get("id") == name), None))
    monkeypatch.setattr(real, "_engine_enabled", lambda e: e in enabled)
    import codai.backends.remote_openai as ro
    monkeypatch.setattr(ro, "remote_should_handle", lambda name: False)


def test_a_load_on_an_engine_that_cannot_loop_is_refused(monkeypatch):
    entries = [
        {"id": "a", "path": "/m/a.gguf", "backend": "vllm", "loop": {"enabled": True}},
        {"id": "b", "path": "/m/b.gguf", "loop": {"enabled": True, "passes": 2}},
        {"id": "c", "path": "/m/c.gguf", "backend": "llamampere",
         "loop": {"enabled": True}},
        {"id": "d", "path": "/m/d.gguf", "backend": "vllm",
         "loop": {"enabled": False, "passes": 2}},
        {"id": "e", "path": "/m/e.gguf", "backend": "vllm"},
    ]
    _catalogue(monkeypatch, entries, enabled=("llamampere", "vllm"))
    with pytest.raises(LoopUnsupportedError, match="vllm"):
        looping.check_supported("a")
    with pytest.raises(LoopUnsupportedError, match="in-process"):
        looping.check_supported("b")
    looping.check_supported("c")          # the loop engine: allowed
    looping.check_supported("d")          # looping off: anything goes
    looping.check_supported("e")          # no block: nothing changes


def test_a_disabled_loop_engine_is_named(monkeypatch):
    entries = [{"id": "c", "path": "/m/c.gguf", "backend": "llamampere",
                "loop": {"enabled": True}}]
    _catalogue(monkeypatch, entries, enabled=())
    with pytest.raises(LoopUnsupportedError, match="disabled"):
        looping.check_supported("c")


def test_the_manager_checks_before_choosing_a_backend():
    src = (ROOT / "codai" / "models" / "manager.py").read_text()
    body = src[src.index("    def load_model(self, model_name: str, backend_type"):]
    assert body.index("_loop_check(model_name") < body.index("ds4_should_handle")


def test_the_stock_server_refuses_a_looped_model(monkeypatch):
    """The stock and fork engines share one backend class: the refusal has to
    be by ENGINE, not by class."""
    from codai.backends.llamasrv import LlamaSrvBackend
    from codai.config import LlamaSrvConfig
    be = LlamaSrvBackend(LlamaSrvConfig(enabled=True))
    monkeypatch.setattr(be, "_entry_for",
                        lambda n: {"path": "/m/x.gguf", "loop": {"enabled": True}})
    with pytest.raises(LoopUnsupportedError):
        be._loop_plan("x", "llamasrv", "/m/x.gguf")


def test_the_fork_plans_a_native_loop(monkeypatch, tmp_path):
    from codai.backends.llamasrv import LlamaSrvBackend
    from codai.config import LlamAmpereConfig
    p = _looped_27b(tmp_path)
    be = LlamaSrvBackend(LlamAmpereConfig(enabled=True))
    monkeypatch.setattr(be, "_entry_for",
                        lambda n: {"path": p, "loop": {"enabled": True, "passes": 1}})
    path, env = be._loop_plan("x", "llamampere", p)
    assert path == p and env == {"LLAMA_LOOP_PASSES": "1"}
    assert be._loop_sig == looping.loop_signature({"loop": {"enabled": True, "passes": 1}})


def test_no_loop_block_is_an_unchanged_launch(monkeypatch):
    from codai.backends.llamasrv import LlamaSrvBackend
    from codai.config import LlamAmpereConfig
    be = LlamaSrvBackend(LlamAmpereConfig(enabled=True))
    monkeypatch.setattr(be, "_entry_for", lambda n: {"path": "/m/x.gguf"})
    assert be._loop_plan("x", "llamampere", "/m/x.gguf") == ("/m/x.gguf", {})
    assert be._loop_sig == ""


# ---------------------------------------------------- the running server --

class _Proc:
    launched = []

    def __init__(self, cmd, env=None, **_kw):
        self.env = env
        self.returncode = None
        self.stdout = iter(())
        _Proc.launched.append(self)

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    kill = terminate

    def wait(self, timeout=None):
        return self.returncode


def test_a_server_started_with_other_loop_settings_is_relaunched(monkeypatch, tmp_path):
    from codai.api import llamasrv_worker as w
    from codai.config import LlamAmpereConfig
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    monkeypatch.setattr(w, "ensure_built", lambda cfg: tmp_path / "llama-server")
    monkeypatch.setattr(w, "_health_ok", lambda url, key="": True)
    monkeypatch.setattr(w.subprocess, "Popen", _Proc)
    monkeypatch.setattr(w, "_services", {})
    _Proc.launched = []
    cfg = LlamAmpereConfig(enabled=True, extra_env="LLAMA_LOOP_PASSES=9 OTHER=1")

    w.ensure_service(cfg, model_file=str(gguf), launch_env={"LLAMA_LOOP_PASSES": "2"})
    assert len(_Proc.launched) == 1
    env = _Proc.launched[0].env
    assert env["LLAMA_LOOP_PASSES"] == "2", "the model's setting beats extra_env"
    assert env["OTHER"] == "1"

    w.ensure_service(cfg, model_file=str(gguf), launch_env={"LLAMA_LOOP_PASSES": "2"})
    assert len(_Proc.launched) == 1, "same settings: the running server is reused"

    w.ensure_service(cfg, model_file=str(gguf), launch_env={"LLAMA_LOOP_PASSES": "3"})
    assert len(_Proc.launched) == 2, "changed settings: relaunched, not reused"
    assert _Proc.launched[0].returncode is not None, "the old server was stopped"
    assert _Proc.launched[1].env["LLAMA_LOOP_PASSES"] == "3"

    w.ensure_service(cfg, model_file=str(gguf))
    assert len(_Proc.launched) == 3, "looping turned off: relaunched without it"
    w.stop_all()


def test_a_remote_server_cannot_be_given_loop_settings():
    from codai.api import llamasrv_worker as w
    from codai.config import LlamAmpereConfig
    cfg = LlamAmpereConfig(enabled=True, service_url="http://127.0.0.1:9")
    with pytest.raises(RuntimeError, match="LLAMA_LOOP_PASSES"):
        w.ensure_service(cfg, launch_env={"LLAMA_LOOP_PASSES": "2"})


# --------------------------------------------------------- a config reload --

def test_a_reload_finds_the_models_whose_loop_changed():
    entries = {"a": {"loop": {"enabled": True, "passes": 3}},
               "b": {"loop": {"enabled": True, "passes": 2}},
               "c": {}}

    def loaded(name, sig):
        return SimpleNamespace(backend=SimpleNamespace(_model_id=name, _loop_sig=sig))

    models = {
        "a": loaded("a", looping.loop_signature({"loop": {"enabled": True, "passes": 2}})),
        "b": loaded("b", looping.loop_signature(entries["b"])),
        "c": loaded("c", looping.loop_signature({"loop": {"enabled": True}})),
        "x": SimpleNamespace(backend=SimpleNamespace()),   # not a llama-server model
    }
    stale = looping.stale_loop_models(models, entry_for=lambda n: entries.get(n))
    assert sorted(stale) == ["a", "c"]


def test_the_engine_reload_unloads_stale_loops():
    src = (ROOT / "codai" / "api" / "app.py").read_text()
    body = src[src.index("async def internal_reload_config"):]
    body = body[:body.index("\n@app.")]
    assert "stale_loop_models" in body and "unload_model" in body


def test_a_save_in_the_same_process_reloads_the_model():
    src = (ROOT / "codai" / "main.py").read_text()
    block = src[src.index("_LOAD_AFFECTING = ("):]
    assert '"loop"' in block[:block.index(")")]


# ------------------------------------------------------ the adapter cache --

def test_the_cache_key_covers_every_input_but_passes():
    base = dict(base_id="b|1|2", adapter_sha="a", meta_sha="m",
                converter_sha="c", kind="overlay", adapter_type="f16")
    k = looping.adapter_cache_key(**base)
    assert k == looping.adapter_cache_key(**base) and len(k) == 16
    for field, other in (("base_id", "b|1|3"), ("adapter_sha", "a2"),
                         ("meta_sha", "m2"), ("converter_sha", "c2"),
                         ("kind", "merged"), ("adapter_type", "f32")):
        assert looping.adapter_cache_key(**{**base, field: other}) != k, field


def test_converted_adapters_live_next_to_the_model(monkeypatch, tmp_path):
    models = tmp_path / "models"
    hub = tmp_path / "hf" / "hub"
    (models / "x").mkdir(parents=True)
    (hub / "models--o--r" / "snapshots" / "abc").mkdir(parents=True)
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub))
    monkeypatch.setenv("CODERAI_CACHE_DIR", str(models))
    local = models / "x" / "base.gguf"
    assert looping.cache_dir_for(str(local)) == models / "x" / "loop-adapters"
    in_hub = hub / "models--o--r" / "snapshots" / "abc" / "base.gguf"
    assert looping.cache_dir_for(str(in_hub)) == models / "loop-adapters", (
        "never written into the hub client's snapshot folders")
    out = looping.cached_output_path(str(local), "/a/ckpt_final.safetensors",
                                     "0123456789abcdef", "overlay")
    assert out.name == "base.ckpt_final.loop-adapter.0123456789abcdef.gguf"


def _fake_converter(src_dir, counter):
    """Stands in for the engine's converter: writes its output, counts runs."""
    script = textwrap.dedent(f"""
        import sys, pathlib
        c = pathlib.Path({str(counter)!r})
        c.write_text(str(int(c.read_text() or 0) + 1) if c.exists() else "1")
        pathlib.Path(sys.argv[3]).write_bytes(b"GGUF-adapter")
        print("converted", sys.argv[1:])
    """)
    for name in ("convert_loop_adapter_qwen4exp.py", "convert_loop_adapter.py"):
        (src_dir / name).write_text(script)


def test_an_adapter_is_converted_once_and_reused(monkeypatch, tmp_path):
    src = tmp_path / "engine-src"
    src.mkdir()
    counter = tmp_path / "runs"
    _fake_converter(src, counter)
    monkeypatch.setenv("CODERAI_LLAMAMPERE_SRC", str(src))
    mdir = tmp_path / "models"
    mdir.mkdir()
    base = _gguf(mdir / "flash.gguf", "qwen4exp")
    ckpt = tmp_path / "ckpt_final.safetensors"
    ckpt.write_bytes(b"weights-1")
    (tmp_path / "ckpt_final.json").write_text(json.dumps({"loop_config": {"max_passes": 4}}))

    spec = LoopSpec(enabled=True, passes=2, adapter=str(ckpt))
    plan = looping.prepare(spec, base, model_name="flash")
    assert plan.kind == "overlay" and plan.model_file == base
    adapter = plan.env["LLAMA_LOOP_ADAPTER"]
    assert pathlib.Path(adapter).parent == mdir / "loop-adapters"
    assert plan.env["LLAMA_LOOP_PASSES"] == "2"
    assert counter.read_text() == "1"

    looping.prepare(spec, base, model_name="flash")
    assert counter.read_text() == "1", "the cached conversion is reused"

    ckpt.write_bytes(b"weights-2")
    plan2 = looping.prepare(spec, base, model_name="flash")
    assert counter.read_text() == "2", "a changed checkpoint is converted again"
    assert plan2.env["LLAMA_LOOP_ADAPTER"] != adapter

    with pytest.raises(LoopConfigError, match="max 4"):
        looping.prepare(LoopSpec(enabled=True, passes=5, adapter=str(ckpt)), base)


def test_a_merged_conversion_replaces_the_served_file(monkeypatch, tmp_path):
    src = tmp_path / "engine-src"
    src.mkdir()
    _fake_converter(src, tmp_path / "runs")
    monkeypatch.setenv("CODERAI_LLAMAMPERE_SRC", str(src))
    base = _gguf(tmp_path / "27b.gguf", "qwen35")
    ckpt = tmp_path / "adapter.safetensors"
    ckpt.write_bytes(b"w")
    (tmp_path / "adapter.json").write_text("{}")
    plan = looping.prepare(LoopSpec(enabled=True, adapter=str(ckpt)), base)
    assert plan.kind == "merged" and plan.model_file != base
    assert plan.model_file.endswith(".gguf") and "LLAMA_LOOP_ADAPTER" not in plan.env


def test_a_preconverted_adapter_is_used_as_is(tmp_path):
    base = _gguf(tmp_path / "flash.gguf", "qwen4exp")
    ad = _gguf(tmp_path / "adapter.gguf", "qwen4exp",
               {"qwen4exp.loop.start": 10, "qwen4exp.loop.max_passes": 3})
    plan = looping.prepare(LoopSpec(enabled=True, passes=3, adapter=ad), base)
    assert plan.env == {"LLAMA_LOOP_PASSES": "3", "LLAMA_LOOP_ADAPTER": ad}
    with pytest.raises(LoopConfigError, match="max 3"):
        looping.prepare(LoopSpec(enabled=True, passes=4, adapter=ad), base)
    not_adapter = _gguf(tmp_path / "other.gguf", "qwen4exp")
    with pytest.raises(LoopConfigError, match="not a loop adapter"):
        looping.prepare(LoopSpec(enabled=True, adapter=not_adapter), base)


def test_a_checkpoint_without_its_sidecar_is_refused(monkeypatch, tmp_path):
    src = tmp_path / "engine-src"
    src.mkdir()
    _fake_converter(src, tmp_path / "runs")
    monkeypatch.setenv("CODERAI_LLAMAMPERE_SRC", str(src))
    base = _gguf(tmp_path / "flash.gguf", "qwen4exp")
    ckpt = tmp_path / "lonely.safetensors"
    ckpt.write_bytes(b"w")
    with pytest.raises(LoopConfigError, match="sidecar"):
        looping.prepare(LoopSpec(enabled=True, adapter=str(ckpt)), base)


def test_a_missing_converter_says_which_release_is_needed(monkeypatch, tmp_path):
    from codai.config import LlamAmpereConfig
    monkeypatch.delenv("CODERAI_LLAMAMPERE_SRC", raising=False)
    cfg = LlamAmpereConfig(install_dir=str(tmp_path), auto_build=False)
    with pytest.raises(LoopConfigError, match="git_ref"):
        looping.find_converter("convert_loop_adapter_qwen4exp.py", cfg)


# ------------------------------------------------------------- admin + API --

def _admin(monkeypatch, tmp_path, entries, llamampere_enabled=True):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from codai.admin import routes
    from codai.config import Config, ConfigManager
    cm = ConfigManager(str(tmp_path))
    cm.models_data = {"text_models": list(entries)}
    cm.config = Config()
    cm.config.llamampere.enabled = llamampere_enabled
    monkeypatch.setattr(routes, "config_manager", cm, raising=False)
    import codai.main as cmain
    monkeypatch.setattr(cmain, "apply_model_entry_live", lambda e, t: 0)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.require_admin] = lambda: "admin"
    return cm, TestClient(app)


def test_the_loop_api_sets_and_refuses(monkeypatch, tmp_path):
    p = _looped_27b(tmp_path, max_passes=4)
    cm, client = _admin(monkeypatch, tmp_path, [
        {"path": p, "id": "looped", "backend": "llamampere", "config_id": "c1"},
        {"path": "/m/other.gguf", "id": "other", "backend": "vulkan"}])

    r = client.post("/admin/api/models/loop",
                    json={"model": "looped", "loop": {"enabled": True, "passes": 2}})
    assert r.status_code == 200, r.text
    assert cm.models_data["text_models"][0]["loop"] == {"enabled": True, "passes": 2}
    assert json.loads(pathlib.Path(cm.models_path).read_text())[
        "text_models"][0]["loop"]["passes"] == 2

    r = client.post("/admin/api/models/loop",
                    json={"model": "looped", "loop": {"enabled": True, "passes": 6}})
    assert r.status_code == 400 and "max 4" in r.json()["detail"]

    r = client.post("/admin/api/models/loop",
                    json={"model": "other", "loop": {"enabled": True}})
    assert r.status_code == 400 and "llamampere" in r.json()["detail"]

    got = client.get("/admin/api/models/loop", params={"model": "looped"}).json()
    assert got["supported"] and got["model"]["looped"] and got["model"]["max_passes"] == 4
    got = client.get("/admin/api/models/loop", params={"model": "other"}).json()
    assert not got["supported"] and "llamampere" in got["reason"]

    r = client.post("/admin/api/models/loop", json={"model": "looped", "loop": {}})
    assert r.status_code == 200 and "loop" not in cm.models_data["text_models"][0]


def test_the_models_page_save_validates_and_keeps_engine_blocks(monkeypatch, tmp_path):
    p = _looped_27b(tmp_path)
    cm, client = _admin(monkeypatch, tmp_path, [
        {"path": p, "model_type": "text_models", "backend": "llamampere",
         "llamampere": {"parallel": 2}, "loop": {"enabled": True, "passes": 3}}])
    base = {"path": p, "model_type": "text_models", "backend": "llamampere"}

    r = client.post("/admin/api/model-configure", json=base)
    assert r.status_code == 200, r.text
    e = cm.models_data["text_models"][0]
    assert e["llamampere"] == {"parallel": 2}, "a hand-written engine block survives"
    assert e["loop"] == {"enabled": True, "passes": 3}, "an unsent loop block survives"
    base["config_id"] = e["config_id"]      # edit THIS config from now on

    r = client.post("/admin/api/model-configure",
                    json={**base, "backend": "vulkan", "loop": {"enabled": True}})
    assert r.status_code == 400 and "Looping" in r.json()["detail"]

    r = client.post("/admin/api/model-configure",
                    json={**base, "loop": {"enabled": True, "passes": 2, "lsa": False}})
    assert r.status_code == 200
    assert len(cm.models_data["text_models"]) == 1
    assert cm.models_data["text_models"][0]["loop"] == {"enabled": True, "passes": 2,
                                                         "lsa": False}


def test_the_models_page_has_the_looping_section():
    html = (ROOT / "codai" / "admin" / "templates" / "models.html").read_text()
    for el in ("cfg-loop-enabled", "cfg-loop-passes", "cfg-loop-adapter",
               "cfg-loop-lsa", "cfg-loop-split-phys", "cfg-loop-cd-omega",
               "cfg-loop-anchor", "cfg-loop-adapter-type"):
        assert html.count(f'id="{el}"') == 1, el
    assert "loop:              _collectLoop()" in html, "not saved"
    assert "_populateLoop(m, s);" in html, "not filled from the saved entry"
    assert '<option value="llamampere">' in html, (
        "a model pinned to the fork must keep its pin through a save")


def test_the_feature_is_documented():
    doc = (ROOT / "docs" / "llama-server.md").read_text()
    assert "## Looping" in doc
    for var in ("LLAMA_LOOP_PASSES", "LLAMA_LOOP_ADAPTER", "LLAMA_LOOP_LSA",
                "LLAMA_LOOP_CD_OMEGA", "LLAMA_LOOP_SPLIT_PHYS",
                "LLAMA_LOOP_ANCHOR_LAYER"):
        assert var in doc, var


# ------------------------------------------------- the converters in images --

def test_baked_converters_are_found_beside_the_binary(monkeypatch, tmp_path):
    """An image has no source tree: the converters are baked at
    <engine>/convert next to <engine>/bin/llama-server, and found from the
    binary's variable alone."""
    from codai.config import LlamAmpereConfig
    eng = tmp_path / "llamampere"
    (eng / "bin").mkdir(parents=True)
    (eng / "convert" / "gguf-py").mkdir(parents=True)
    (eng / "bin" / "llama-server").write_text("")
    for s in looping.CONVERTERS.values():
        (eng / "convert" / s[0]).write_text("")
    monkeypatch.delenv("CODERAI_LLAMAMPERE_SRC", raising=False)
    monkeypatch.delenv("CODERAI_LLAMAMPERE_DIR", raising=False)
    monkeypatch.setenv("CODERAI_LLAMAMPERE_BIN", str(eng / "bin" / "llama-server"))
    cfg = LlamAmpereConfig(install_dir=str(tmp_path / "none"), auto_build=False)
    for script, _kind in looping.CONVERTERS.values():
        assert looping.find_converter(script, cfg) == (eng / "convert" / script).resolve()


@pytest.mark.parametrize("dockerfile", [
    "packaging/runpod/Dockerfile.capability-llamampere",
    "packaging/linux/Dockerfile.oci",
    "packaging/linux/Dockerfile.update-llama",
])
def test_every_image_bakes_the_converters_and_gguf_py(dockerfile):
    text = (ROOT / dockerfile).read_text()
    assert "convert_loop_adapter" in text and "gguf-py" in text
    assert "/opt/coderai/llamampere/convert" in text or "/llamampere/convert" in text


def test_the_converters_python_deps_are_declared():
    prof = (ROOT / "packaging" / "runpod" / "profiles" / "llamampere.txt").read_text()
    req = (ROOT / "requirements.txt").read_text()
    for dep in ("numpy", "safetensors", "pyyaml"):
        assert dep in prof, f"{dep} missing from the llamampere pod profile"
        assert dep in req, f"{dep} missing from requirements.txt"


def test_the_pod_image_applies_the_carried_patches():
    sh = (ROOT / "packaging" / "runpod" / "build_capability_image.sh").read_text()
    block = sh[sh.index('if [[ "$PROFILE" == "llamampere" ]]'):]
    assert block.index('"$SRC_ROOT/" "$DST/"') < block.index('apply_llamampere_patches.sh "$DST"') \
        < block.index("SOURCE_STAMP"), "patch after staging, before the stamp"
    series = ROOT / "packaging" / "runpod" / "llamampere-patches" / "series"
    names = [l.strip() for l in series.read_text().splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    assert names and all((series.parent / n).is_file() for n in names)


def test_the_series_carries_the_glimmer_15_projector():
    """Muse Glimmer 1.5's projector is not in v0.8.2.3 nor v0.9.1.2: a rebuild without the port
    refuses its mmproj ("unknown projector type")."""
    series = ROOT / "packaging" / "runpod" / "llamampere-patches" / "series"
    names = [l.strip() for l in series.read_text().splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    glimmer = [n for n in names if "Glimmer-1.5" in n]
    assert glimmer, names
    text = (series.parent / glimmer[0]).read_text()
    assert "MUSE_GLIMMER_1_5" in text


def test_the_series_carries_the_nano_port_and_the_deepseek_prefill():
    """v0.9.1.2 has neither Mistral 5 Nano (NemoChonk: "unknown model architecture") nor
    DeepSeek V4.1's layer-major prompt prefill (the LLAMA_B1_* settings do nothing)."""
    series = ROOT / "packaging" / "runpod" / "llamampere-patches" / "series"
    names = [l.strip() for l in series.read_text().splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    text = "".join((series.parent / n).read_text() for n in names)
    assert "LLM_ARCH_NEMOCHONK" in text
    assert "LLAMA_B1_TIER_ADMIT" in text
    # the former carried 0001-0005 are in the release (or obsolete): never re-applied over it
    assert not any("host-reader" in n or "AMP_WORKER" in n or "moe-ram-mib" in n for n in names)


def test_the_local_build_applies_the_carried_patches(monkeypatch, tmp_path):
    """The local auto-build applies the same series as the images, for the fork at
    the release the series is written for, and for nothing else."""
    from codai.api import llamasrv_worker as w
    from codai.config import LlamaSrvConfig, LlamAmpereConfig
    ran = []
    monkeypatch.setattr(w, "_run_logged", lambda cmd, **kw: ran.append(cmd))
    assert w.apply_carried_patches(LlamAmpereConfig(), tmp_path) is True
    assert ran and ran[0][0] == "bash" and ran[0][1].endswith("apply_llamampere_patches.sh") \
        and ran[0][2] == str(tmp_path)
    ran.clear()
    assert w.apply_carried_patches(LlamaSrvConfig(tree="repo"), tmp_path) is False
    assert w.apply_carried_patches(LlamAmpereConfig(git_ref="v9.9.9"), tmp_path) is False
    assert not ran
    src = pathlib.Path(w.__file__).read_text()
    body = src[src.index("def ensure_built"):]
    assert body.index("ensure_source(cfg, tail)") < body.index("apply_carried_patches(cfg, src, tail)") \
        < body.index('"cmake", "-S"'), "patch after the fetch, before the configure"


def _fake_series(tmp_path):
    """A copy of the patch script beside a two-patch series, and a tree it fits."""
    import shutil
    import subprocess
    pk = tmp_path / "pk"
    (pk / "llamampere-patches").mkdir(parents=True)
    shutil.copy(ROOT / "packaging" / "runpod" / "apply_llamampere_patches.sh", pk)
    tree = tmp_path / "tree"
    (tree / "src").mkdir(parents=True)
    (tree / "CMakeLists.txt").write_text("project(x)\n")
    (tree / "src" / "a.c").write_text("int a;\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tree)]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-qm", "base"], check=True)
    for i, line in ((1, "int b;\n"), (2, "int c;\n")):
        with open(tree / "src" / "a.c", "a") as f:
            f.write(line)
        diff = subprocess.run(git + ["diff"], check=True, capture_output=True, text=True).stdout
        (pk / "llamampere-patches" / f"000{i}.patch").write_text(diff)
        subprocess.run(git + ["commit", "-qam", f"p{i}"], check=True)
    subprocess.run(git + ["reset", "-q", "--hard", "HEAD~2"], check=True)
    (pk / "llamampere-patches" / "series").write_text("# test\n0001.patch\n0002.patch\n")
    return pk / "apply_llamampere_patches.sh", tree


def test_a_tree_with_the_first_patches_gets_only_the_rest(tmp_path):
    """A source tree patched by an older coderai (before a patch was added to the
    series) is brought up to the series, not refused -- and a second run is a no-op."""
    import subprocess
    script, tree = _fake_series(tmp_path)
    subprocess.run(["git", "-C", str(tree), "apply",
                    str(script.parent / "llamampere-patches" / "0001.patch")], check=True)
    out = subprocess.run(["bash", str(script), str(tree)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "1-1 already" in out.stdout and "applied 0002.patch" in out.stdout
    assert (tree / "src" / "a.c").read_text() == "int a;\nint b;\nint c;\n"
    again = subprocess.run(["bash", str(script), str(tree)], capture_output=True, text=True)
    assert again.returncode == 0 and "already applied" in again.stdout
    assert (tree / "src" / "a.c").read_text() == "int a;\nint b;\nint c;\n"


def test_a_pristine_tree_gets_the_whole_series(tmp_path):
    import subprocess
    script, tree = _fake_series(tmp_path)
    out = subprocess.run(["bash", str(script), str(tree)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "already" not in out.stdout
    assert (tree / "src" / "a.c").read_text() == "int a;\nint b;\nint c;\n"


def test_one_llamampere_release_everywhere():
    """The config, every image build arg and the docs name the same release,
    and the retired one is gone."""
    import subprocess
    from codai.config import LlamAmpereConfig
    ref = LlamAmpereConfig().git_ref
    assert ref == "v0.9.1.2"
    hits = subprocess.run(["git", "grep", "-n", "0\\.6\\.4", "--", ".", ":!third_party"],
                          cwd=ROOT, capture_output=True, text=True).stdout
    assert not hits.strip(), hits
    for f in ("packaging/linux/Dockerfile.oci", "packaging/linux/Dockerfile.update-llama"):
        assert f"ARG LLAMAMPERE_REF={ref}" in (ROOT / f).read_text(), f
    assert f'LLAMAMPERE_REF:-{ref}' in (ROOT / "packaging/linux/build_oci_image.sh").read_text()
    assert f"llamAmpere-{ref}" in (ROOT / "packaging/runpod/build_capability_image.sh").read_text()
