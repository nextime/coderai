"""Project Maya and glm-flash-lite as managed engines for GLM-5.3-Flash.

The same promises the other managed MoE engines keep (see
test_managed_moe_engines.py), held for these two without a GPU or the model:
the pinned source equals what the pod image bakes, a model reaches the engine
only by pin, a pod gets run settings and never build settings, and each
adapter composes the launch its engine actually reads -- Maya's run config
the way its own setup writes it, glm-flash-lite's entrypoint with the
corrections a non-container launch needs.
"""

import json
import re
import types
from pathlib import Path

import pytest

from codai import config as C
from codai.api import runpod_worker as rw
from codai.api.engines import adapter_for

ROOT = Path(__file__).resolve().parents[1]


def _arg(dockerfile: str, name: str) -> str:
    text = (ROOT / "packaging" / "runpod" / dockerfile).read_text()
    m = re.search(rf"^ARG {name}=(\S+)$", text, re.M)
    assert m, f"{dockerfile} has no ARG {name}"
    return m.group(1)


# ------------------------------------------------------------ pinned source #

def test_the_maya_image_bakes_the_commits_the_config_names():
    c = C.MayaConfig()
    assert _arg("Dockerfile.capability-maya", "MAYA_REF") == c.git_ref
    assert _arg("Dockerfile.capability-maya", "LLAMA_CPP_COMMIT") == c.llama_cpp_commit


def test_the_glmflashlite_image_bakes_the_commits_the_config_names():
    c = C.GlmFlashLiteConfig()
    assert _arg("Dockerfile.capability-glmflashlite", "GLMFLASHLITE_REF") == c.git_ref
    assert _arg("Dockerfile.capability-glmflashlite", "EXLLAMAV3_REF") == c.exllamav3_ref


def test_the_build_scripts_default_to_the_pinned_dependencies():
    """A host build passes the config's pins; a script run by hand must land on the same."""
    maya = (ROOT / "packaging" / "engines" / "maya.sh").read_text()
    assert f"LLAMA=${{6:-{C.MayaConfig().llama_cpp_commit}}}" in maya
    glm = (ROOT / "packaging" / "engines" / "glmflashlite.sh").read_text()
    assert f"EXL3_REF=${{6:-{C.GlmFlashLiteConfig().exllamav3_ref}}}" in glm


def test_refs_are_commits_not_branches():
    for v in (C.MayaConfig().git_ref, C.MayaConfig().llama_cpp_commit,
              C.GlmFlashLiteConfig().git_ref, C.GlmFlashLiteConfig().exllamav3_ref):
        assert re.fullmatch(r"[0-9a-f]{40}", v), v


@pytest.mark.parametrize("n", ["maya", "glmflashlite"])
def test_each_profile_names_its_own_dockerfile(n):
    prof = ROOT / "packaging" / "runpod" / "profiles"
    assert (prof / f"{n}.dockerfile").read_text().strip() == f"Dockerfile.capability-{n}"
    assert (prof / f"{n}.light").is_file() and (prof / f"{n}.txt").is_file()
    assert (ROOT / "packaging" / "runpod" / f"Dockerfile.capability-{n}").is_file()
    assert (ROOT / "packaging" / "engines" / f"{n}.sh").is_file()
    assert n in rw._ENGINE_POD_BACKENDS


# ------------------------------------------------------------- config file #

def test_the_engines_load_and_save_under_their_own_keys(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"project-maya": {"enabled": True, "parallel": 6, "kv": "q4_0"},
                                    "glm-flash-lite": {"mode": "nvme-exact", "ram_gb": 40}}))
    mgr = C.ConfigManager(str(tmp_path))
    mgr.load()
    assert mgr.config.maya.enabled and mgr.config.maya.parallel == 6 and mgr.config.maya.kv == "q4_0"
    assert mgr.config.glmflashlite.mode == "nvme-exact" and mgr.config.glmflashlite.ram_gb == 40
    mgr.save_config()
    saved = json.loads(cfg_file.read_text())
    assert saved["maya"]["parallel"] == 6 and saved["glmflashlite"]["ram_gb"] == 40


# ----------------------------------------------------------------- routing #

def _models(monkeypatch, entries, enabled=("maya", "glmflashlite")):
    from codai.admin import routes
    cfg = C.Config()
    for k in enabled:
        getattr(cfg, k).enabled = True
    fake = types.SimpleNamespace(config=cfg, models_data={"text_models": entries})
    monkeypatch.setattr(routes, "config_manager", fake, raising=False)
    return cfg


@pytest.mark.parametrize("pin,engine", [("maya", "maya"), ("project-maya", "maya"),
                                        ("glmflashlite", "glmflashlite"),
                                        ("glm-flash-lite", "glmflashlite")])
def test_a_pinned_model_routes_to_its_engine(monkeypatch, pin, engine):
    from codai.models import manager as M
    _models(monkeypatch, [{"alias": "glm53f", "path": "/m/GLM-5.3-Flash", "backend": pin}])
    assert M.resolve_engine_backend("glm53f") == engine


def test_no_engine_claims_an_unpinned_glm(monkeypatch):
    from codai.models import manager as M
    _models(monkeypatch, [{"alias": "glm-5.3-flash", "path": "/m/GLM-5.3-Flash-Maya-XS-IQ1_S-00001-of-00002.gguf"}])
    assert M.resolve_engine_backend("glm-5.3-flash") is None


def test_the_front_routes_a_pin_to_the_engine_capability():
    from codai.frontproxy.router import required_capability
    for pin, cap in (("maya", "maya"), ("glmflashlite", "glmflashlite")):
        assert required_capability("glm53f", "/v1/chat/completions", backend=pin) == cap


@pytest.mark.parametrize("engine,backend", [("coderai-maya", "maya"),
                                            ("coderai-glmflashlite", "glmflashlite")])
def test_a_runpod_model_naming_the_engine_gets_its_image(engine, backend):
    entry = {"alias": "glm53f", "path": "/m/x", "backend": "runpod", "runpod": {"engine": engine}}
    mcfg = rw.parse_model_runpod(entry["runpod"])
    assert rw.engine_pod_backend(entry, mcfg) == backend
    img = rw.pod_image_for_entry(entry, mcfg)
    assert img.endswith(f"-{backend}:{rw.CAPABILITY_IMAGE_TAG}"), img


def test_a_pod_gets_run_settings_never_build_settings():
    for eng in ("maya", "glmflashlite"):
        fields = set(rw._ENGINE_FORWARDED_FIELDS[eng])
        assert not fields & {"repo_url", "git_ref", "cuda_architectures", "install_dir",
                             "llama_cpp_commit", "exllamav3_ref", "portable", "auto_build",
                             "service_url", "api_key"}, eng
        assert "ctx" in fields and "parallel" in fields


def test_a_model_block_may_set_its_run_fields():
    from codai.backends import managed_engine as ME
    for f in ("kv", "expert_cache", "dflash", "mode", "store_path", "ram_gb", "ec_max_slots"):
        assert f in ME._FIELDS, f


# ------------------------------------------------------------------- Maya #

def _fake_maya(root: Path):
    (root / "venv" / "bin").mkdir(parents=True)
    (root / "venv" / "bin" / "python").write_text("")
    (root / "src" / "build").mkdir(parents=True)
    (root / "src" / "build" / "maya").write_text("")
    (root / "src" / "serve").mkdir(parents=True)
    (root / "src" / "serve" / "server.py").write_text("")
    (root / "src" / "data").mkdir(parents=True)
    (root / "src" / "data" / "expert-profile-glm.bin").write_bytes(b"")
    (root / "CODERAI_BUILD.json").write_text("{}")


def _maya_model(tmp_path: Path, packed=True) -> Path:
    m = tmp_path / "Maya-XS"
    m.mkdir()
    for i in (1, 2):
        (m / f"GLM-5.3-Flash-Maya-XS-IQ1_S-0000{i}-of-00002.gguf").write_bytes(b"GGUF")
    (m / "GLM-5.3-Flash-vocab.gguf").write_bytes(b"GGUF")      # vision side file: not a shard
    if packed:
        p = m / "pack"
        (p / "tokenizer").mkdir(parents=True)
        for f in ("index.txt", "native_experts.txt", "dense.bin", "tokenizer/vocab.json"):
            (p / f).write_text("x")
    return m


def test_maya_writes_the_run_config_its_setup_would(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    root = tmp_path / "maya"
    _fake_maya(root)
    a = adapter_for("maya")
    assert a.built(C.MayaConfig(), root)
    m = _maya_model(tmp_path)
    L = a.launch(C.MayaConfig(parallel=6, kv="q4_0"), root, model=str(m), host="127.0.0.1",
                 port=4100, key="secret", ctx=65536, model_name="glm53f", entry={})
    argv = L.argv
    assert argv[1].endswith("serve/server.py") and argv[argv.index("--engine") + 1] == "maya"
    assert argv[argv.index("--host") + 1] == "127.0.0.1" and argv[argv.index("--port") + 1] == "4100"
    assert "secret" not in argv and L.env["MAYA_API_KEY"] == "secret"
    run = json.loads(Path(argv[argv.index("--config") + 1]).read_text())
    args = run["args"]
    assert args[args.index("--glm-pack") + 1] == str(m / "pack")
    assert args[args.index("--max-context") + 1] == "65536"
    assert args[args.index("--parallel") + 1] == "6"
    assert args[args.index("--kv") + 1] == "q4_0"
    assert args[args.index("--expert-cache") + 1] == "auto"
    assert args[args.index("--kv-streaming") + 1] == "on"
    assert "--expert-profile" in args and "--dflash" not in args
    assert run["exe"] == str(root / "src" / "build" / "maya")
    assert run["tokenizer"] == str(m / "pack" / "tokenizer")
    assert run["model_name"] == "glm53f" and run["web_ui"] is False
    assert run["gpu"] == [1]          # the server sets CUDA_VISIBLE_DEVICES from this itself


def test_maya_is_given_a_shard_or_the_folder_alike(tmp_path):
    root = tmp_path / "maya"
    _fake_maya(root)
    m = _maya_model(tmp_path)
    shard = m / "GLM-5.3-Flash-Maya-XS-IQ1_S-00002-of-00002.gguf"
    L = adapter_for("maya").launch(C.MayaConfig(), root, model=str(shard), host="127.0.0.1",
                                   port=1, key="k", ctx=None, model_name="g", entry={})
    run = json.loads(Path(L.argv[L.argv.index("--config") + 1]).read_text())
    assert run["args"][run["args"].index("--glm-pack") + 1] == str(m / "pack")
    assert run["args"][run["args"].index("--max-context") + 1] == str(C.MayaConfig().ctx)


def test_maya_builds_the_pack_from_the_first_shard_when_it_is_missing(tmp_path, monkeypatch):
    from codai.api.engines import maya as MA
    root = tmp_path / "maya"
    _fake_maya(root)
    m = _maya_model(tmp_path, packed=False)
    calls = []

    def fake_run(argv, cwd=None, env=None, label=""):
        calls.append((list(map(str, argv)), env))
        out = Path(str(argv[argv.index("--out") + 1]))
        (out / "tokenizer").mkdir(parents=True)
        for f in MA.PACK_FILES:
            (out / f).write_text("x")
    monkeypatch.setattr(MA, "run", fake_run)
    adapter_for("maya").launch(C.MayaConfig(), root, model=str(m), host="127.0.0.1", port=1,
                               key="k", ctx=None, model_name="g", entry={})
    (argv, env), = calls
    assert argv[1].endswith("tools/iq_pack.py") and "--compat-bf16" in argv
    assert argv[argv.index("--gguf") + 1].endswith("-00001-of-00002.gguf")
    assert env["MAYA_GGUF_PY"].endswith("third_party/llama.cpp/gguf-py")


def test_maya_is_ready_only_when_loaded():
    a = adapter_for("maya")
    resp = lambda body: types.SimpleNamespace(json=lambda: body)
    assert a.ready_body(resp({"status": "ok", "unloaded": False}))
    assert not a.ready_body(resp({"status": "reloading"}))
    assert not a.ready_body(resp({"status": "ok", "unloaded": True}))


# --------------------------------------------------------- glm-flash-lite #

def _fake_glm(root: Path):
    (root / "venv" / "bin").mkdir(parents=True)
    (root / "venv" / "bin" / "python").write_text("")
    for d in ("glm53", "docker", "build", "scripts"):
        (root / "src" / d).mkdir(parents=True)
    (root / "src" / "glm53" / "serve.py").write_text("")
    (root / "src" / "docker" / "entrypoint.sh").write_text("")
    (root / "CODERAI_BUILD.json").write_text("{}")


def _glm_model(tmp_path: Path, store=True) -> Path:
    m = tmp_path / "GLM-5.3-Flash-exl3"
    m.mkdir()
    (m / "config.json").write_text("{}")
    if store:
        s = tmp_path / "store"
        s.mkdir()
        (s / "glm53_flash_exl3_3.05bpw_experts.bin").write_bytes(b"")
        (s / "glm53_flash_exl3_3.05bpw_experts.json").write_text("{}")
    return m


def test_glmflashlite_runs_its_entrypoint_on_loopback_and_never_downloads(tmp_path, monkeypatch):
    from codai.api.engines import glmflashlite as G
    monkeypatch.setattr(G, "_cgroup_cap_bytes", lambda: 0)
    monkeypatch.setattr(G, "_available_gb", lambda: 50)
    root = tmp_path / "glm"
    _fake_glm(root)
    a = adapter_for("glm-flash-lite")
    assert a.built(C.GlmFlashLiteConfig(), root)
    m = _glm_model(tmp_path)
    L = a.launch(C.GlmFlashLiteConfig(parallel=4, ec_max_slots=1376), root, model=str(m),
                 host="127.0.0.1", port=30111, key="k", ctx=65536, model_name="glm53f", entry={})
    argv = L.argv
    assert argv[:2] == ["bash", str(root / "src" / "docker" / "entrypoint.sh")]
    # after the entrypoint's own --host 0.0.0.0 / -cs 131072 / --max-batch-size 8: these win
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv[argv.index("-cs") + 1] == "65536"
    assert argv[argv.index("--max-batch-size") + 1] == "4"
    e = L.env
    assert e["GLM53_MODEL_DOWNLOAD"] == "0" and e["GLM53_MODEL_DIR"] == str(m)
    assert e["GLM53_ROOT"] == str(root / "src") and e["GLM53_MODE"] == "nvme"
    assert e["PORT"] == "30111" and e["SERVED_NAME"] == "glm53f"
    assert e["GLM53_NV_STORE"] == str(tmp_path / "store" / "glm53_flash_exl3_3.05bpw_experts.bin")
    assert e["GLM53_NV_RAM_GB"] == "42"       # no cgroup cap to size from: MemAvailable less 8
    assert e["GLM53_EC_MAX_SLOTS"] == "1376"
    assert e["PATH"].startswith(str(root / "venv" / "bin"))


def test_glmflashlite_under_a_cgroup_cap_lets_the_engine_size_its_tier(tmp_path, monkeypatch):
    from codai.api.engines import glmflashlite as G
    monkeypatch.setattr(G, "_cgroup_cap_bytes", lambda: 55 * 2**30)
    root = tmp_path / "glm"
    _fake_glm(root)
    L = adapter_for("glmflashlite").launch(C.GlmFlashLiteConfig(), root, model=str(_glm_model(tmp_path)),
                                           host="127.0.0.1", port=1, key="", ctx=None,
                                           model_name="g", entry={})
    assert "GLM53_NV_RAM_GB" not in L.env


def test_glmflashlite_without_its_store_says_how_to_make_it(tmp_path):
    root = tmp_path / "glm"
    _fake_glm(root)
    with pytest.raises(RuntimeError, match="pack_glm53_store.py pack"):
        adapter_for("glmflashlite").launch(C.GlmFlashLiteConfig(), root,
                                           model=str(_glm_model(tmp_path, store=False)),
                                           host="127.0.0.1", port=1, key="", ctx=None,
                                           model_name="g", entry={})


def test_glmflashlite_refuses_an_unknown_mode(tmp_path):
    root = tmp_path / "glm"
    _fake_glm(root)
    with pytest.raises(RuntimeError, match="mode must be one of"):
        adapter_for("glmflashlite").launch(C.GlmFlashLiteConfig(mode="turbo"), root,
                                           model=str(_glm_model(tmp_path)), host="127.0.0.1",
                                           port=1, key="", ctx=None, model_name="g", entry={})


def test_glmflashlite_all_ram_mode_needs_no_store(tmp_path):
    root = tmp_path / "glm"
    _fake_glm(root)
    L = adapter_for("glmflashlite").launch(C.GlmFlashLiteConfig(mode="fast"), root,
                                           model=str(_glm_model(tmp_path, store=False)),
                                           host="127.0.0.1", port=1, key="", ctx=None,
                                           model_name="g", entry={})
    assert "GLM53_NV_STORE" not in L.env and L.env["GLM53_MODE"] == "fast"


def test_maya_finds_the_cuda_libraries_a_host_build_copied_beside_it(tmp_path):
    root = tmp_path / "maya"
    _fake_maya(root)
    (root / "lib").mkdir()
    L = adapter_for("maya").launch(C.MayaConfig(), root, model=str(_maya_model(tmp_path)),
                                   host="127.0.0.1", port=1, key="k", ctx=None, model_name="g", entry={})
    assert L.env["LD_LIBRARY_PATH"].split(":")[0] == str(root / "lib")


def test_glmflashlite_imports_its_prebuilt_extensions(tmp_path):
    root = tmp_path / "glm"
    _fake_glm(root)
    L = adapter_for("glmflashlite").launch(C.GlmFlashLiteConfig(), root, model=str(_glm_model(tmp_path)),
                                           host="127.0.0.1", port=1, key="", ctx=None,
                                           model_name="g", entry={})
    assert L.env["CODERAI_PREBUILT_EXT"] == "1"


def test_the_prebuilt_hook_imports_an_existing_build_and_builds_a_missing_one(tmp_path, monkeypatch):
    """A runtime without the CUDA toolkit: ninja's depfiles name its headers, so asking
    ninja again rebuilds; the hook imports the .so the build left instead."""
    import importlib.util
    monkeypatch.setenv("CODERAI_PREBUILT_EXT", "1")
    spec = importlib.util.spec_from_file_location(
        "coderai_prebuilt_ext_t", ROOT / "packaging" / "engines" / "coderai_prebuilt_ext.py")
    hook = importlib.util.module_from_spec(spec)
    fake = types.ModuleType("torch.utils.cpp_extension")
    built, imported = [], []
    fake.load = lambda name, sources, *a, **k: built.append(name) or "BUILT"
    fake._import_module_from_library = lambda name, d, py: imported.append((name, d)) or "IMPORTED"
    monkeypatch.setitem(__import__("sys").modules, "torch.utils.cpp_extension", fake)
    spec.loader.exec_module(hook)
    (tmp_path / "ec").mkdir()
    (tmp_path / "ec" / "glm53_ec.so").write_bytes(b"")
    assert fake.load(name="glm53_ec", sources=["x.cu"], build_directory=str(tmp_path / "ec")) == "IMPORTED"
    assert fake.load(name="other", sources=["y.cu"], build_directory=str(tmp_path / "none")) == "BUILT"
    assert imported == [("glm53_ec", str(tmp_path / "ec"))] and built == ["other"]


def test_the_glmflashlite_image_ships_the_hook():
    text = (ROOT / "packaging" / "runpod" / "Dockerfile.capability-glmflashlite").read_text()
    assert "packaging/engines/coderai_prebuilt_ext.py" in text
