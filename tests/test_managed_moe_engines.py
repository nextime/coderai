"""Strata, lean-qwenflash and Magnitude as managed engines: local and on a pod.

Three external MoE engines that serve their own OpenAI API, behind one worker
(codai/api/managed_engine_worker.py) and one proxy backend. These tests pin what
each layer promises without a GPU or the model: the pinned source matches what
the pod image bakes, a model reaches an engine only by pin, a pod is given the
engine and its run settings (never its build settings), each adapter composes
the launch its engine actually reads, and the worker's lifecycle -- start, wait
for ready, warm up, stop and wait until gone -- holds.
"""

import json
import re
import sys
import textwrap
import time
import types
from pathlib import Path

import pytest

from codai import config as C
from codai.api import managed_engine_worker as w
from codai.api import runpod_worker as rw
from codai.api.engines import adapter_for
from codai.api.engines.base import EngineAdapter, Launch

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------ pinned source #

def _arg(dockerfile: str, name: str) -> str:
    text = (ROOT / "packaging" / "runpod" / dockerfile).read_text()
    m = re.search(rf"^ARG {name}=(\S+)$", text, re.M)
    assert m, f"{dockerfile} has no ARG {name}"
    return m.group(1)


def test_the_strata_image_bakes_the_commit_the_config_names():
    assert _arg("Dockerfile.capability-strata", "STRATA_REF") == C.StrataConfig().git_ref


def test_the_qwenflash_image_bakes_the_commit_the_config_names():
    assert _arg("Dockerfile.capability-qwenflash", "QWENFLASH_REF") == C.QwenFlashConfig().git_ref


def test_the_magnitude_image_installs_the_release_the_config_names():
    cfg = C.MagnitudeConfig()
    assert _arg("Dockerfile.capability-magnitude", "MAGNITUDE_SHA256") == cfg.release_sha256
    assert _arg("Dockerfile.capability-magnitude", "MAGNITUDE_URL") == cfg.release_url
    assert _arg("Dockerfile.capability-magnitude", "MAGNITUDE_VERSION") == cfg.git_ref
    assert _arg("Dockerfile.capability-magnitude", "MAGNITUDE_NATIVE_BUILD") == cfg.release_native_build


def test_refs_are_commits_not_branches():
    for cls in (C.StrataConfig, C.QwenFlashConfig):
        assert re.fullmatch(r"[0-9a-f]{40}", cls().git_ref), cls


def test_each_profile_names_its_own_dockerfile():
    for n in ("strata", "qwenflash", "magnitude"):
        p = ROOT / "packaging" / "runpod" / "profiles" / f"{n}.dockerfile"
        assert p.read_text().strip() == f"Dockerfile.capability-{n}"
        assert (ROOT / "packaging" / "runpod" / f"Dockerfile.capability-{n}").is_file()
        assert (ROOT / "packaging" / "engines" / f"{n}.sh").is_file()


def test_lean_qwenflash_is_one_request_at_a_time():
    """max_batch_size=1 is the engine's design; a higher number would tell a
    pool that a pod takes work it only queues."""
    assert C.QwenFlashConfig().parallel == 1


# ------------------------------------------------------------- config file #

def test_the_engines_load_and_save_under_their_own_keys(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"strata": {"enabled": True, "parallel": 8},
                                    "lean-qwenflash": {"ram_gb": 12},
                                    "magnitude": {"ctx": 65536}}))
    mgr = C.ConfigManager(str(tmp_path))
    mgr.load()
    assert mgr.config.strata.enabled and mgr.config.strata.parallel == 8
    # The repo is called lean-qwenflash; that spelling is accepted as the key.
    assert mgr.config.qwenflash.ram_gb == 12
    assert mgr.config.magnitude.ctx == 65536
    mgr.save_config()
    saved = json.loads(cfg_file.read_text())
    assert saved["strata"]["parallel"] == 8 and saved["qwenflash"]["ram_gb"] == 12
    assert saved["magnitude"]["ctx"] == 65536


# ----------------------------------------------------------------- routing #

def _models(monkeypatch, entries, enabled=("strata", "qwenflash", "magnitude")):
    from codai.admin import routes
    cfg = C.Config()
    for k in enabled:
        getattr(cfg, k).enabled = True
    fake = types.SimpleNamespace(config=cfg, models_data={"text_models": entries})
    monkeypatch.setattr(routes, "config_manager", fake, raising=False)
    return cfg


@pytest.mark.parametrize("pin,engine", [("strata", "strata"), ("qwenflash", "qwenflash"),
                                        ("lean-qwenflash", "qwenflash"),
                                        ("magnitude", "magnitude")])
def test_a_pinned_model_routes_to_its_engine(monkeypatch, pin, engine):
    from codai.models import manager as M
    _models(monkeypatch, [{"alias": "q38", "path": "/m/Qwen3.8-Flash-Next.gguf",
                           "backend": pin}])
    assert M.resolve_engine_backend("q38") == engine


def test_no_engine_claims_an_unpinned_model(monkeypatch):
    """The same GGUF serves on Strata, Magnitude, llama.cpp: which engine is the
    whole question, so none of them may take a model by its name."""
    from codai.models import manager as M
    _models(monkeypatch, [{"alias": "qwen3.8-flash-next",
                           "path": "/m/Qwen3.8-Flash-Next-IQ3_S.gguf"}])
    assert M.resolve_engine_backend("qwen3.8-flash-next") is None


def test_a_pin_to_a_disabled_engine_serves_nowhere(monkeypatch):
    from codai.models import manager as M
    _models(monkeypatch, [{"alias": "q38", "path": "/m/x.gguf", "backend": "strata"}],
            enabled=())
    assert M.resolve_engine_backend("q38") is None


def test_the_front_routes_a_pin_to_the_engine_capability():
    from codai.frontproxy.router import required_capability
    for pin, cap in (("strata", "strata"), ("lean-qwenflash", "qwenflash"),
                     ("magnitude", "magnitude")):
        assert required_capability("q38", "/v1/chat/completions", backend=pin) == cap


# ------------------------------------------------------------------ runpod #

@pytest.mark.parametrize("engine,backend", [("coderai-strata", "strata"),
                                            ("coderai-qwenflash", "qwenflash"),
                                            ("coderai-magnitude", "magnitude")])
def test_a_runpod_model_naming_the_engine_gets_its_image(engine, backend):
    entry = {"alias": "q38", "path": "/m/x.gguf", "backend": "runpod",
             "runpod": {"engine": engine}}
    mcfg = rw.parse_model_runpod(entry["runpod"])
    assert rw.engine_pod_backend(entry, mcfg) == backend
    img = rw.pod_image_for_entry(entry, mcfg)
    assert img.endswith(f"-{backend}:{rw.CAPABILITY_IMAGE_TAG}"), img


def test_a_local_pin_that_bursts_carries_its_engine():
    entry = {"alias": "q38", "path": "/m/x.gguf", "backend": "magnitude",
             "runpod": {"engine": "coderai"}}
    assert rw.engine_pod_backend(entry, rw.parse_model_runpod(entry["runpod"])) == "magnitude"


def test_a_pod_gets_run_settings_never_build_settings():
    for eng in ("strata", "qwenflash", "magnitude"):
        fields = set(rw._ENGINE_FORWARDED_FIELDS[eng])
        assert not fields & {"repo_url", "git_ref", "cuda_architectures", "install_dir",
                             "release_url", "release_sha256", "auto_build",
                             "service_url", "api_key"}, eng
        assert "ctx" in fields


def test_the_pod_seed_keeps_the_engine_block():
    entry = {"alias": "q38", "path": "/m/x", "backend": "qwenflash",
             "qwenflash": {"ram_gb": 16, "store_path": "/vol/store/qwen.bin"}}
    seeded = rw.seed_model_env(entry, served="q38", source="/m/x")
    blob = json.dumps(seeded)
    assert "qwenflash" in blob and "/vol/store/qwen.bin" in blob


def test_the_pod_turns_its_engine_on_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CODERAI_STRATA_ENABLED", "1")
    monkeypatch.setenv("CODERAI_STRATA_CONFIG", json.dumps({
        "parallel": 12, "ctx": 65536,
        # The renter's BUILD settings: the image's own must win.
        "git_ref": "0" * 40, "cuda_architectures": "120", "repo_url": "https://x.invalid"}))
    monkeypatch.setenv("CODERAI_MAGNITUDE_ENABLED", "1")
    monkeypatch.setenv("CODERAI_MAGNITUDE_CONFIG", json.dumps({
        "release_sha256": "0" * 64, "release_url": "https://x.invalid/a.tgz"}))
    mgr = C.ConfigManager(str(tmp_path))
    mgr.load()
    s = mgr.config.strata
    assert s.enabled and s.parallel == 12 and s.ctx == 65536
    assert s.git_ref == C.StrataConfig().git_ref
    assert s.cuda_architectures == C.StrataConfig().cuda_architectures
    assert s.repo_url == C.StrataConfig().repo_url
    m = mgr.config.magnitude
    assert m.enabled and m.release_sha256 == C.MagnitudeConfig().release_sha256


# ---------------------------------------------------------------- adapters #

def _fake_strata(root: Path):
    (root / "terminal" / "bin").mkdir(parents=True)
    (root / "terminal" / "bin" / "strata").write_text("#!/bin/sh\n")
    (root / "components" / "engine" / "x").mkdir(parents=True)


def test_strata_launches_offline_on_the_shard_folder(tmp_path):
    root = tmp_path / "strata"
    _fake_strata(root)
    a = adapter_for("strata")
    assert a.built(C.StrataConfig(), root)
    m = tmp_path / "IQ3_S"
    m.mkdir()
    first = m / "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    first.write_bytes(b"GGUF")
    cfg = C.StrataConfig(parallel=6)
    L = a.launch(cfg, root, model=str(first), host="127.0.0.1", port=4321, key="k",
                 ctx=65536, model_name="q38", entry={})
    argv = L.argv
    assert L.detached
    assert argv[argv.index("--model-path") + 1] == str(m)   # the folder, not the shard
    assert argv[argv.index("--port") + 1] == "4321"
    assert argv[argv.index("--parallel") + 1] == "6"
    assert argv[argv.index("--context") + 1] == "65536"
    assert argv[argv.index("--drafting") + 1] == "off"
    assert "k" not in argv                                    # the key travels in env
    assert L.env["STRATA_LAUNCH_KEY"] == "k" and L.env["STRATA_OFFLINE"] == "1"
    assert L.env["STRATA_COMPONENTS_DIR"] == str(root / "components")
    assert a.stop_argv(cfg, root, L)[-2:] == ["launch", "--stop"]


def test_strata_with_a_drafter_is_not_forced_offline(tmp_path):
    root = tmp_path / "strata"
    _fake_strata(root)
    m = tmp_path / "m.gguf"
    m.write_bytes(b"GGUF")
    L = adapter_for("strata").launch(C.StrataConfig(drafting="mtp"), root, model=str(m),
                                     host="127.0.0.1", port=1, key="k", ctx=None,
                                     model_name="q38", entry={})
    assert "STRATA_OFFLINE" not in L.env


def _fake_qwenflash(root: Path):
    (root / "venv" / "bin").mkdir(parents=True)
    (root / "venv" / "bin" / "python").write_text("")
    (root / "src").mkdir(parents=True)
    (root / "src" / "qwen_server.py").write_text("")
    for d, n in (("nv", "qwen38_nv"), ("ec", "qwen38_ec"), ("nv2", "qwen38_nv2")):
        p = root / "src" / "qwen38-flash-offload" / "build" / d
        p.mkdir(parents=True)
        (p / f"{n}.so").write_bytes(b"")
    (root / "CODERAI_BUILD.json").write_text("{}")


def test_qwenflash_loads_its_prebuilt_extensions_and_lifts_the_16gb_guards(tmp_path):
    root = tmp_path / "qf"
    _fake_qwenflash(root)
    a = adapter_for("qwenflash")
    assert a.built(C.QwenFlashConfig(), root)
    mdir = tmp_path / "model"
    mdir.mkdir()
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / "qwen.bin").write_bytes(b"")
    cfg = C.QwenFlashConfig(vram_limit_gb=44, ram_limit_gb=200, ram_gb=16)
    L = a.launch(cfg, root, model=str(mdir), host="127.0.0.1", port=5555, key="k",
                 ctx=131072, model_name="q38", entry={})
    assert not L.detached
    assert L.env["QWEN_PREBUILT_EXT"] == "1"
    assert L.env["QWEN_VRAM_LIMIT_BYTES"] == str(44 * 10**9)
    assert L.env["QWEN_RAM_LIMIT_BYTES"] == str(200 * 10**9)
    assert L.env["TORCH_CUDA_ARCH_LIST"] == "8.0;8.6;8.9;9.0"
    argv = L.argv
    assert argv[argv.index("--store") + 1] == str(tmp_path / "store" / "qwen.bin")
    assert argv[argv.index("--cache") + 1] == "131072"
    assert argv[argv.index("--ram-gb") + 1] == "16"
    assert argv[argv.index("--served-name") + 1] == "q38"


def test_qwenflash_without_its_store_says_how_to_make_it(tmp_path):
    root = tmp_path / "qf"
    _fake_qwenflash(root)
    mdir = tmp_path / "model"
    mdir.mkdir()
    with pytest.raises(RuntimeError, match="pack_qwen38_store.py pack"):
        adapter_for("qwenflash").launch(C.QwenFlashConfig(), root, model=str(mdir),
                                        host="127.0.0.1", port=1, key="", ctx=None,
                                        model_name="q38", entry={})


def test_qwenflash_fits_its_reader_threads_to_the_cpus_it_is_given(monkeypatch):
    from codai.api.engines import qwenflash as Q
    monkeypatch.setattr(Q.os, "sched_getaffinity", lambda _p: {4, 5, 6, 7}, raising=False)
    env = Q._cpu_env()
    assert env["QWEN38_NV_CTL_CPU"] == "4"
    assert env["QWEN38_NV_READER_CPUS"] == "5,6,7" and env["QWEN38_NV_THREADS"] == "3"


def test_magnitude_is_given_the_model_folder_and_its_token_in_env(tmp_path):
    root = tmp_path / "mag"
    root.mkdir()
    binf = root / "magnitude-inference"
    binf.write_text("")
    inst = root / "installation.json"
    inst.write_text("{}")
    cfg = C.MagnitudeConfig()
    (root / "CODERAI_BUILD.json").write_text(json.dumps(
        {"sha256": cfg.release_sha256, "bin": str(binf), "installation": str(inst)}))
    a = adapter_for("magnitude")
    assert a.built(cfg, root)
    m = tmp_path / "gguf" / "Qwen3.8-Flash-Next-UD-Q6_K_XL-00001-of-00003.gguf"
    m.parent.mkdir()
    m.write_bytes(b"GGUF")
    L = a.launch(cfg, root, model=str(m), host="127.0.0.1", port=7777, key="tok",
                 ctx=32768, model_name="q38", entry={})
    argv = L.argv
    assert argv[:2] == [str(binf), "serve"]
    assert argv[argv.index("--bind") + 1] == "127.0.0.1:7777"
    assert "tok" not in argv and L.env["MAGNITUDE_ICN_AUTH_TOKEN"] == "tok"
    local = json.loads(Path(argv[argv.index("--local-models-config") + 1]).read_text())
    assert local["roots"] == [{"kind": "Folder", "path": str(m.parent), "enabled": True}]


def test_a_magnitude_release_with_another_checksum_is_not_the_one_configured(tmp_path):
    root = tmp_path / "mag"
    root.mkdir()
    (root / "CODERAI_BUILD.json").write_text(json.dumps(
        {"sha256": "0" * 64, "bin": __file__, "installation": __file__}))
    assert not adapter_for("magnitude").built(C.MagnitudeConfig(), root)


def test_magnitude_warmup_loads_the_model_it_was_given(monkeypatch):
    calls = []

    class R:
        def __init__(self, code=200, body=None):
            self.status_code, self._b, self.text = code, body or {}, ""

        def json(self):
            return self._b

        def raise_for_status(self):
            pass

    import requests
    monkeypatch.setattr(requests, "get", lambda url, **k: R(body={"data": [
        {"id": "other-model"}, {"id": "local:qwen3.8-flash-next-ud-q6_k_xl"}]}))
    monkeypatch.setattr(requests, "post",
                        lambda url, **k: calls.append((url, k["json"])) or R())
    got = adapter_for("magnitude").warmup(
        C.MagnitudeConfig(), "http://h:1", "tok",
        model="/m/Qwen3.8-Flash-Next-UD-Q6_K_XL-00001-of-00003.gguf", model_name="q38")
    assert got == "local:qwen3.8-flash-next-ud-q6_k_xl"
    assert calls == [("http://h:1/api/v1/instances",
                      {"modelId": "local:qwen3.8-flash-next-ud-q6_k_xl"})]


# --- the draft model a Magnitude model is served with ---------------------

def test_a_magnitude_drafter_left_on_auto_is_magnitudes_own_choice():
    from codai.api.engines.magnitude import drafter_choice
    assert C.MagnitudeConfig().drafter == "auto"
    assert drafter_choice("auto", "/m/x.gguf") is None
    assert drafter_choice("", "/m/x.gguf") is None
    assert drafter_choice("none", "/m/x.gguf") == {"_tag": "None"}


def test_a_magnitude_drafter_file_is_found_next_to_the_model_or_refused(tmp_path):
    from codai.api.engines.magnitude import drafter_choice
    model = tmp_path / "DeepSeek-V4.1-Flash-1214-IQ2_XXS-00001-of-00007.gguf"
    model.write_bytes(b"GGUF")
    draft = tmp_path / "DeepSeek-V4.1-Flash-1214-DSpark.gguf"
    draft.write_bytes(b"GGUF")
    want = {"_tag": "Reference", "reference": {"_tag": "Local", "path": str(draft)}}
    assert drafter_choice(draft.name, str(model)) == want          # relative to the model's folder
    assert drafter_choice(str(draft), str(model)) == want          # absolute
    with pytest.raises(RuntimeError, match="not found"):
        drafter_choice("DSpark-typo.gguf", str(model))


def test_a_magnitude_drafter_on_the_hub_is_pinned_to_a_commit():
    from codai.api.engines.magnitude import drafter_choice
    sha = "a" * 40
    assert drafter_choice(f"hf:owner/repo/sub/DSpark.gguf@{sha}", "/m/x.gguf") == {
        "_tag": "Reference", "reference": {"_tag": "HuggingFace", "repository": "owner/repo",
                                           "commit": sha, "path": "sub/DSpark.gguf"}}
    with pytest.raises(RuntimeError, match="40-hex"):
        drafter_choice("hf:owner/repo/DSpark.gguf@main", "/m/x.gguf")


def test_attaching_a_drafter_keeps_every_other_models_choice():
    from codai.api.engines.magnitude import attach_drafter
    conf = {"roots": [{"kind": "Folder", "path": "/m", "enabled": True}], "added": [], "hidden": [],
            "drafters": [{"modelId": "local:a:111111111111", "drafter": {"_tag": "None"}},
                         {"modelId": "local:b:222222222222", "drafter": {"_tag": "Auto"}}]}
    out = attach_drafter(conf, "local:b:222222222222", {"_tag": "None"})
    assert out["roots"] == conf["roots"]
    assert out["drafters"] == [{"modelId": "local:a:111111111111", "drafter": {"_tag": "None"}},
                               {"modelId": "local:b:222222222222", "drafter": {"_tag": "None"}}]


def test_magnitude_warmup_attaches_the_drafter_before_it_loads_the_model(monkeypatch, tmp_path):
    """Magnitude names a local model by a digest of its files, so the drafter can
    only be attached after the scan has named it -- and must be, before the load
    that would otherwise start without it."""
    model = tmp_path / "DeepSeek-V4.1-Flash-1214-IQ2_XXS-00001-of-00007.gguf"
    model.write_bytes(b"GGUF")
    (tmp_path / "DSpark.gguf").write_bytes(b"GGUF")
    mid = "local:deepseek-v4.1-flash-1214-iq2_xxs:0123456789ab"
    calls = []

    class R:
        def __init__(self, body=None):
            self.status_code, self._b, self.text = 200, body or {}, ""

        def json(self):
            return self._b

        def raise_for_status(self):
            pass

    def get(url, **k):
        calls.append(("GET", url))
        if url.endswith("/v1/models"):
            return R({"data": [{"id": "local:dspark:ffffffffffff"}, {"id": mid}]})
        return R({"roots": [{"kind": "Folder", "path": str(tmp_path), "enabled": True}],
                  "added": [], "hidden": [], "drafters": []})

    import requests
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "put", lambda url, **k: calls.append(("PUT", url, k["json"])) or R())
    monkeypatch.setattr(requests, "post", lambda url, **k: calls.append(("POST", url, k["json"])) or R())
    cfg = C.MagnitudeConfig()
    cfg.drafter = "DSpark.gguf"
    got = adapter_for("magnitude").warmup(cfg, "http://h:1", "tok", model=str(model), model_name="ds41")
    assert got == mid
    put = [c for c in calls if c[0] == "PUT"]
    assert put and put[0][1] == "http://h:1/api/v1/local-models/configuration"
    assert put[0][2]["drafters"] == [{"modelId": mid, "drafter": {
        "_tag": "Reference", "reference": {"_tag": "Local", "path": str(tmp_path / "DSpark.gguf")}}}]
    assert calls.index(put[0]) < calls.index(("POST", "http://h:1/api/v1/instances", {"modelId": mid}))


def test_magnitude_warmup_attaches_the_window_to_the_model_not_a_flag(monkeypatch, tmp_path):
    """Magnitude 0.3.40 has no window flag (a launch with --context-tokens is
    refused); the window is set per model in its local-models configuration,
    before the load, and other models' windows are kept."""
    model = tmp_path / "DeepSeek-V4.1-Flash-1214-IQ2_XXS-00001-of-00007.gguf"
    model.write_bytes(b"GGUF")
    mid = "local:src-iq2_xxs:0123456789ab"
    other = {"modelId": "local:o:111111111111", "context": {"_tag": "Auto"}}
    calls = []

    class R:
        def __init__(self, body=None):
            self.status_code, self._b, self.text = 200, body or {}, ""

        def json(self):
            return self._b

        def raise_for_status(self):
            pass

    def get(url, **k):
        if url.endswith("/v1/models"):
            return R({"data": [{"id": mid}]})
        return R({"roots": [], "added": [], "hidden": [], "drafters": [], "contexts": [other]})

    import requests
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "put", lambda url, **k: calls.append(("PUT", k["json"])) or R())
    monkeypatch.setattr(requests, "post", lambda url, **k: calls.append(("POST", k["json"])) or R())
    cfg = C.MagnitudeConfig()
    adapter_for("magnitude").warmup(cfg, "http://h:1", "", model=str(model), model_name="ds",
                                    ctx=1048576)
    assert calls[0][0] == "PUT" and calls[-1] == ("POST", {"modelId": mid})
    assert calls[0][1]["contexts"] == [other, {"modelId": mid,
                                               "context": {"_tag": "Fixed", "tokens": 1048576}}]
    assert calls[0][1]["drafters"] == []          # drafter on auto: untouched


def test_magnitude_launch_takes_its_ram_limits_and_no_window_flag(tmp_path):
    root = tmp_path / "mag"
    root.mkdir()
    (root / "CODERAI_BUILD.json").write_text(json.dumps({"bin": "/b", "installation": "/i"}))
    m = tmp_path / "m" / "x.gguf"
    m.parent.mkdir()
    m.write_bytes(b"GGUF")
    cfg = C.MagnitudeConfig()
    cfg.ram_max_gb, cfg.ram_reserve_gb = 54, 8
    L = adapter_for("magnitude").launch(cfg, root, model=str(m), host="127.0.0.1", port=1,
                                        key="k", ctx=1048576, model_name="ds", entry={})
    assert "--context-tokens" not in L.argv
    mem = Path(L.argv[L.argv.index("--memory-limits-config") + 1])
    assert json.loads(mem.read_text()) == {"host": {"maxBytes": 54 * 1024 ** 3,
                                                    "reserveBytes": 8 * 1024 ** 3}}
    L = adapter_for("magnitude").launch(C.MagnitudeConfig(), root, model=str(m), host="127.0.0.1",
                                        port=1, key="k", ctx=None, model_name="ds2", entry={})
    assert "--memory-limits-config" not in L.argv          # unset: Magnitude decides


def test_magnitude_lets_pictures_through_only_with_a_projector_next_to_the_model(tmp_path):
    m = tmp_path / "x-00001-of-00002.gguf"
    m.write_bytes(b"GGUF")
    a = adapter_for("magnitude")
    assert not a.vision_on(C.MagnitudeConfig(), {}, str(m))
    (tmp_path / "mmproj-X-BF16.gguf").write_bytes(b"GGUF")
    assert a.vision_on(C.MagnitudeConfig(), {}, str(m))


def test_a_models_own_magnitude_block_sets_its_drafter():
    """The setting is per model (one install serves models with different drafters)."""
    from codai.backends import managed_engine as me
    from codai.backends.overrides import apply
    cfg = apply(C.MagnitudeConfig(), {"drafter": "DSpark.gguf", "release_sha256": "0" * 64},
                me._FIELDS, "magnitude")
    assert cfg.drafter == "DSpark.gguf"
    assert cfg.release_sha256 == C.MagnitudeConfig().release_sha256   # install-level stays put


# ----------------------------------------------------------------- worker #

SERVER = textwrap.dedent("""
    import http.server, json, sys
    port = int(sys.argv[1])
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers()
            self.wfile.write(json.dumps({"ok": True}).encode())
        def log_message(self, *a):
            pass
    http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
""")


class _FakeAdapter(EngineAdapter):
    def __init__(self, script):
        self.script = script
        self.warmed = []

    def built(self, cfg, root):
        return True

    def launch(self, cfg, root, *, model, host, port, key, ctx, model_name, entry):
        return Launch(argv=[sys.executable, str(self.script), str(port)], cwd=root)

    def warmup(self, cfg, url, key, *, model, model_name, ctx=None):
        self.warmed.append(url)
        return "engine-own-id"


def test_the_worker_starts_waits_warms_and_stops_an_engine(tmp_path, monkeypatch):
    script = tmp_path / "srv.py"
    script.write_text(SERVER)
    fake = _FakeAdapter(script)
    monkeypatch.setattr(w, "adapter_for", lambda cfg: fake)
    cfg = C.MagnitudeConfig(install_dir=str(tmp_path), ready_timeout_s=30)
    url, key = w.ensure_service(cfg, str(tmp_path / "m.gguf"), model_name="q38")
    key_ = w.service_key(cfg, str(tmp_path / "m.gguf"))
    try:
        assert fake.warmed == [url] and key
        assert w.served_name(key_) == "engine-own-id"
        # Asked again, it reuses the running server instead of a second one.
        assert w.ensure_service(cfg, str(tmp_path / "m.gguf"), model_name="q38")[0] == url
    finally:
        proc = w._services[key_]["proc"]
        assert w.stop_service(key_)
    assert proc.poll() is not None           # GONE, not just signalled


def _two_models(tmp_path, monkeypatch, exclusive):
    script = tmp_path / "srv.py"
    script.write_text(SERVER)
    fake = _FakeAdapter(script)
    fake.exclusive = exclusive
    monkeypatch.setattr(w, "adapter_for", lambda cfg: fake)
    cfg = C.StrataConfig(install_dir=str(tmp_path), ready_timeout_s=30)
    a, b = str(tmp_path / "a.gguf"), str(tmp_path / "b.gguf")
    w.ensure_service(cfg, a, model_name="a")
    first = w._services[w.service_key(cfg, a)]["proc"]
    w.ensure_service(cfg, b, model_name="b")
    return cfg, a, b, first


def test_an_exclusive_engine_stops_the_last_model_before_starting_the_next(tmp_path, monkeypatch):
    # zeiss 2026-12-09: Qwen4 (foreground server) still held the card when
    # Flash-Next (strata launch) started, and Flash-Next died out of VRAM.
    cfg, a, b, first = _two_models(tmp_path, monkeypatch, exclusive=True)
    try:
        assert first.poll() is not None
        assert w.service_key(cfg, a) not in w._services
    finally:
        w.stop_all()


def test_an_engine_that_shares_the_card_keeps_both_models(tmp_path, monkeypatch):
    cfg, a, b, first = _two_models(tmp_path, monkeypatch, exclusive=False)
    try:
        assert first.poll() is None
        assert w.service_key(cfg, a) in w._services
    finally:
        w.stop_all()


def test_strata_is_exclusive():
    assert adapter_for("strata").exclusive


def test_an_engine_that_dies_before_ready_reports_its_last_output(tmp_path, monkeypatch):
    script = tmp_path / "die.py"
    script.write_text("print('cannot open the model store'); raise SystemExit(3)\n")
    monkeypatch.setattr(w, "adapter_for", lambda cfg: _FakeAdapter(script))
    cfg = C.StrataConfig(install_dir=str(tmp_path), ready_timeout_s=30)
    with pytest.raises(RuntimeError, match="cannot open the model store"):
        w.ensure_service(cfg, str(tmp_path / "m.gguf"), model_name="q38")


def test_the_install_dir_comes_from_the_image_when_it_bakes_one(monkeypatch):
    monkeypatch.setenv("CODERAI_QWENFLASH_DIR", "/opt/coderai/qwenflash")
    assert str(w.install_dir(C.QwenFlashConfig())) == "/opt/coderai/qwenflash"


# ------------------------------------------------------ allowedCudaVersions #

def test_allowed_cuda_versions_parse_from_the_runpod_block():
    m = rw.parse_model_runpod({"allowed_cuda_versions": "13.0, 13.1,bogus"})
    assert m.allowed_cuda_versions == ["13.0", "13.1"]
    assert rw.parse_model_runpod({"allowed_cuda_versions": ["12.8"]}).allowed_cuda_versions == ["12.8"]
    assert rw.parse_model_runpod({}).allowed_cuda_versions == []


def _client():
    from codai.api.runpod_client import RunpodClient
    c = RunpodClient.__new__(RunpodClient)
    sent = {}
    c._gql = lambda q, v, timeout=0: sent.setdefault("gql", v["input"]) and {
        "podFindAndDeployOnDemand": {"id": "p1"}}
    c._rest = lambda method, path, body=None, timeout=0: sent.setdefault("rest", body) and {"id": "p2"}
    return c, sent


def test_graphql_create_sends_allowed_cuda_versions():
    c, sent = _client()
    c.create_pod(name="n", image="i", gpu_type_id="NVIDIA A40", port=8000,
                 allowed_cuda_versions=["13.0", "13.1"])
    assert sent["gql"]["allowedCudaVersions"] == ["13.0", "13.1"]


def test_rest_create_sends_allowed_cuda_versions():
    c, sent = _client()
    c.create_pod(name="n", image="i", gpu_type_id="NVIDIA A40", port=8000,
                 start_cmd=["x"], allowed_cuda_versions=["13.0"])
    assert sent["rest"]["allowedCudaVersions"] == ["13.0"]


def test_no_cuda_filter_means_none_is_sent():
    c, sent = _client()
    c.create_pod(name="n", image="i", gpu_type_id="NVIDIA A40", port=8000)
    assert "allowedCudaVersions" not in sent["gql"]


def test_a_split_gguf_on_the_hub_is_fetched_whole(tmp_path, monkeypatch):
    from codai.backends import managed_engine as me
    d = tmp_path / "snap" / "IQ3_S"
    d.mkdir(parents=True)
    for n in ("Q-IQ3_S-00002-of-00002.gguf", "Q-IQ3_S-00001-of-00002.gguf"):
        (d / n).write_bytes(b"GGUF")
    seen = {}
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda repo_id, allow_patterns: seen.update(r=repo_id, p=allow_patterns)
                        or str(tmp_path / "snap"))
    got = me._hub_shards("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S/*")
    assert seen == {"r": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "p": ["IQ3_S/*"]}
    assert got == str(d / "Q-IQ3_S-00001-of-00002.gguf")       # the FIRST shard
    assert me._hub_shards("/local/x.gguf") is None
    assert me._hub_shards("org/repo") is None


def test_a_hub_shard_spec_survives_seeding_whole():
    """It was cut to its basename -- "*" -- because it is not a bare repo id."""
    spec = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S/*"
    entry = {"alias": "q38", "path": spec, "backend": "runpod",
             "runpod": {"engine": "coderai-strata"}}
    seeded = json.loads(rw.seed_model_env(entry, served="q38", source="", engine="strata"))
    assert seeded[0]["path"] == spec


def test_the_engine_block_can_name_the_hub_files(monkeypatch, tmp_path):
    from codai.backends import managed_engine as me
    seen = []
    monkeypatch.setattr(me, "_hub_shards", lambda s: seen.append(s) or (str(tmp_path / "a.gguf") if s else None))
    b = me.ManagedEngineBackend(C.StrataConfig())
    b._blk = {"hf_files": "ISTA-DASLab/X-GGUF:IQ3_S/*"}
    monkeypatch.setattr(b, "_entry_for", lambda n: {"path": "*"})
    assert b._resolve_model("q38") == str(tmp_path / "a.gguf")
    assert seen[0] == "ISTA-DASLab/X-GGUF:IQ3_S/*"


def test_strata_passes_the_kv_cache_format(tmp_path):
    root = tmp_path / "strata"
    _fake_strata(root)
    m = tmp_path / "m.gguf"
    m.write_bytes(b"GGUF")
    L = adapter_for("strata").launch(C.StrataConfig(kv="q4_0"), root, model=str(m),
                                     host="127.0.0.1", port=1, key="k", ctx=524288,
                                     model_name="q38", entry={})
    assert L.argv[L.argv.index("--kv") + 1] == "q4_0"
    assert L.argv[L.argv.index("--context") + 1] == "524288"
    L2 = adapter_for("strata").launch(C.StrataConfig(), root, model=str(m), host="127.0.0.1",
                                      port=1, key="k", ctx=None, model_name="q38", entry={})
    assert "--kv" not in L2.argv


def test_a_managed_engine_named_by_the_caller_routes_even_when_the_name_is_stale(monkeypatch, tmp_path):
    """An engine node loading its assigned model by an OLD path (the config was
    reloaded and the entry's path changed) must still reach its engine, not the
    generic loader's "Unknown backend: strata"."""
    from codai.models import manager as M
    _models(monkeypatch, [{"alias": "qwen-3.8-flash-next", "path": "/AI/guffcache/new/x-00001-of-00002.gguf",
                           "backend": "strata"}])
    seen = {}

    class FakeBackend:
        def __init__(self, cfg):
            seen["cfg"] = cfg

        def load_model(self, name, **kw):
            seen["name"] = name

    import codai.backends.managed_engine as me
    monkeypatch.setattr(me, "ManagedEngineBackend", FakeBackend)
    mm = M.ModelManager()
    mm.load_model("/AI/offloads/old/x-00001-of-00002.gguf", backend_type="strata")
    assert mm.backend_type == "strata" and seen["name"].endswith("old/x-00001-of-00002.gguf")
