"""Qwen4-35B-A3B (qwen4exp) GGUFs on Strata's q4_lite engine.

zeiss, 2026-12-09: three Qwen4-35B-A3B Q4_K_M GGUFs (Unsloth's, an abliterated one in
two shards, an uncensored single file). Strata 0.2.29 runs the family on its q4_lite
shape engine, but `strata launch --model-path` refuses any Qwen4 quant it has not
fingerprinted ("this is not a model size Strata knows"). Strata's own "use my files"
path takes them: `strata install` with the files named by role, run as the family's
GGUF build. Measured there: start ~7 min, 23.5 GB VRAM, decode 63 tok/s once warm.
"""

import json
import shlex
import struct

import pytest

import codai.api.engines.strata as strata
from codai.api.engines.strata import (QWEN4_AS_BUILD, QWEN4_FAMILY, StrataAdapter, is_qwen4,
                                      qwen4_files, qwen4_label, qwen4_needs_install,
                                      qwen4_run_config)
from codai.config import StrataConfig
from codai.models import engine_cgroup


def _gguf(path, arch, blocks=41, nextn=1):
    """A GGUF header with the architecture and its block counts (no tensors)."""
    def s(text):
        b = text.encode()
        return struct.pack("<Q", len(b)) + b
    kv = [s("general.architecture") + struct.pack("<I", 8) + s(arch),
          s(f"{arch}.block_count") + struct.pack("<I", 4) + struct.pack("<I", blocks)]
    if nextn:
        kv.append(s(f"{arch}.nextn_predict_layers") + struct.pack("<I", 4) + struct.pack("<I", nextn))
    body = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kv))
    path.write_bytes(body + b"".join(kv))
    return path


@pytest.fixture(autouse=True)
def _no_cgroup(monkeypatch):
    monkeypatch.delenv(engine_cgroup.ENV, raising=False)
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)


def _launch(tmp_path, model, name="Qwen4-35B-A3B-UD-Q4_K_M", ctx=131072):
    cfg = StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "data"), parallel=2)
    return StrataAdapter().launch(cfg, tmp_path / "root", model=str(model), host="127.0.0.1",
                                  port=18090, key="sekret", ctx=ctx, model_name=name, entry={})


def test_architecture_and_trunk_decide_the_route(tmp_path):
    assert is_qwen4(_gguf(tmp_path / "a.gguf", "qwen4exp"))                     # 40 + the MTP block
    assert is_qwen4(_gguf(tmp_path / "c.gguf", "qwen4exp", blocks=40, nextn=0))  # MTP block stripped
    assert not is_qwen4(_gguf(tmp_path / "b.gguf", "qwen35moe"))
    # zeiss 2026-12-09: Qwen3.8-Flash-Next's GGUF says qwen4exp too, with 48 blocks; it was
    # sent down this path and failed to load until the trunk was checked as well.
    assert not is_qwen4(_gguf(tmp_path / "flash.gguf", "qwen4exp", blocks=48, nextn=0))
    assert not is_qwen4(tmp_path / "missing.gguf")


def test_split_files_by_role(tmp_path):
    one = _gguf(tmp_path / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "qwen4exp")
    two = _gguf(tmp_path / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", "qwen4exp")
    assert qwen4_files(one) == {"shard1": one, "shard2": two}


def test_a_single_file_is_both_roles(tmp_path):
    f = _gguf(tmp_path / "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", "qwen4exp")
    assert qwen4_files(f) == {"shard1": f, "shard2": f}


def test_a_ple_file_beside_a_single_file_holds_the_ple_table(tmp_path):
    # The PLE table is read with direct I/O per prompt token: on its own it can
    # live on fast storage while the whole model file does not.
    f = _gguf(tmp_path / "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", "qwen4exp")
    ple = tmp_path / "ple.gguf"
    ple.write_bytes(b"GGUF")
    assert qwen4_files(f) == {"shard1": f, "shard2": ple}


def test_missing_second_shard_or_other_split_refused(tmp_path):
    one = _gguf(tmp_path / "x-00001-of-00002.gguf", "qwen4exp")
    with pytest.raises(RuntimeError, match="missing"):
        qwen4_files(one)
    three = _gguf(tmp_path / "y-00001-of-00003.gguf", "qwen4exp")
    with pytest.raises(RuntimeError, match="3 shards"):
        qwen4_files(three)


def test_first_launch_sets_up_then_serves_in_the_foreground(tmp_path):
    model = tmp_path / "models"
    model.mkdir()
    one = _gguf(model / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "qwen4exp")
    two = _gguf(model / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", "qwen4exp")
    launch = _launch(tmp_path, one)
    assert not launch.detached                  # the server holds its engine: stopping it stops both
    assert launch.argv[:2] == ["sh", "-c"]
    steps, serve = _steps(launch)
    install = steps[0]
    assert install[1:3] == ["install", "--family"] and install[3] == QWEN4_FAMILY
    assert install[install.index("--model") + 1] == QWEN4_AS_BUILD
    assert f"shard1={one}" in install and f"shard2={two}" in install
    assert install[install.index("--gguf-dir") + 1] == str(model)
    for flag in ("--prepared-beside-files", "--no-start", "--yes"):
        assert flag in install
    assert install[install.index("--context") + 1] == "131072"
    assert install[install.index("--mtp") + 1] == "off"         # no download on a load
    label = qwen4_label("Qwen4-35B-A3B-UD-Q4_K_M")
    run_config = qwen4_run_config(tmp_path / "root", label)
    assert serve[serve.index("--config") + 1] == str(run_config)
    assert serve[:5] == ["env", "-u", "PYTHONHOME", "-u", "PYTHONPATH"]   # coderai's own would break it
    assert serve[6].endswith("serve/server.py")
    assert serve[serve.index("--port") + 1] == "18090"
    assert serve[serve.index("--parallel") + 1] == "2"
    assert "sekret" not in launch.argv[2]                         # the key goes by environment
    assert launch.env["STRATA_API_KEY"] == "sekret"
    # `strata install` takes STRATA_INSTALL_DIR as the folder holding its installer and
    # refuses one without it ("this folder has no installer"): never set on this path.
    assert "STRATA_INSTALL_DIR" not in launch.env
    assert launch.env["STRATA_COMPONENTS_DIR"] == str(tmp_path / "root" / "components")


def test_a_set_up_model_serves_directly(tmp_path):
    f = _gguf(tmp_path / "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", "qwen4exp")
    name = "qwen4-uncensored"
    rc = qwen4_run_config(tmp_path / "root", qwen4_label(name))
    rc.parent.mkdir(parents=True)
    rc.write_text(json.dumps({"args": ["--max-context", "131072"]}))
    steps, serve = _steps(_launch(tmp_path, f, name=name))
    assert [st[1] for st in steps] == ["-c"]                  # only the settings step
    assert serve[6].endswith("serve/server.py")
    # another context: set up again (the run config carries it)
    steps, _ = _steps(_launch(tmp_path, f, name=name, ctx=65536))
    assert steps[0][1] == "install"


def _steps(launch):
    """The set-up steps and the server command of a Qwen4 launch."""
    assert launch.argv[:2] == ["sh", "-c"]
    head, _, serve = launch.argv[2].rpartition(" && exec ")
    return [shlex.split(x) for x in head.split(" && ")], shlex.split(serve)


def _split_model(tmp_path, nextn=1):
    d = tmp_path / "m"
    d.mkdir()
    one = _gguf(d / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "qwen4exp", 40 + nextn, nextn)
    _gguf(d / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", "qwen4exp")
    return one


def _launch_cfg(tmp_path, model, **cfg):
    c = StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "data"), **cfg)
    return StrataAdapter().launch(c, tmp_path / "root", model=str(model), host="127.0.0.1",
                                  port=1, key="k", ctx=4096, model_name="q4", entry={})


def test_mtp_is_built_from_the_models_own_block(tmp_path):
    one = _split_model(tmp_path)
    steps, _ = _steps(_launch_cfg(tmp_path, one, drafting="mtp", draft_tokens=4))
    build = next(st for st in steps if any(a.endswith("qwen4_mtp_rt.py") for a in st))
    assert build[build.index("--gguf") + 1] == str(one)
    assert build[build.index("--out") + 1] == str(one.parent / "mtp-rt-blk40")
    conf = steps[-1]
    assert conf[-3:] == ["", str(one.parent / "mtp-rt-blk40"), "4"]


def test_mtp_from_a_sidecar_when_the_file_has_no_block(tmp_path):
    one = _split_model(tmp_path, nextn=0)
    with pytest.raises(RuntimeError, match="sidecar"):
        _launch_cfg(tmp_path, one, drafting="mtp")
    side = _gguf(one.parent / "mtp-Qwen4-35B-A3B-Q8_0.gguf", "qwen4exp")
    steps, _ = _steps(_launch_cfg(tmp_path, one, drafting="mtp"))
    build = next(st for st in steps if any(a.endswith("qwen4_mtp_rt.py") for a in st))
    assert build[build.index("--gguf") + 1] == str(side)


def test_a_built_drafter_is_reused_and_off_means_lookup(tmp_path):
    one = _split_model(tmp_path)
    (one.parent / "mtp-rt-blk40").mkdir()
    (one.parent / "mtp-rt-blk40" / "dense.bin").write_bytes(b"x")
    steps, _ = _steps(_launch_cfg(tmp_path, one, drafting="mtp"))
    assert not any(a.endswith("qwen4_mtp_rt.py") for st in steps for a in st)
    steps, _ = _steps(_launch_cfg(tmp_path, one, drafting="off", kv="int8"))
    assert steps[-1][-3:] == ["int8", "", "0"]


def test_configure_writes_kv_and_mtp(tmp_path):
    from codai.api.engines.strata import qwen4_configure
    rc = tmp_path / "rc.json"
    rc.write_text(json.dumps({"args": ["--kv", "int8", "--spec", "2"], "port": 8080}))
    qwen4_configure(rc, "q4_0", "/m/mtp-rt-blk40", 4)
    cfg = json.loads(rc.read_text())
    assert cfg["args"][:2] == ["--kv", "q4_0"] and cfg["port"] == 8080
    assert (cfg["qwen4_mtp"], cfg["qwen4_mtp_mode"], cfg["qwen4_mtp_spec"]) == ("/m/mtp-rt-blk40", "on", 4)
    qwen4_configure(rc, "", "", 0)
    cfg = json.loads(rc.read_text())
    assert "qwen4_mtp" not in cfg and cfg["args"][:2] == ["--kv", "q4_0"]


def test_needs_install(tmp_path):
    rc = tmp_path / "rc.json"
    assert qwen4_needs_install(rc, 4096)
    rc.write_text(json.dumps({"args": ["--pack", "p", "--max-context", "4096"]}))
    assert not qwen4_needs_install(rc, 4096)
    assert qwen4_needs_install(rc, 8192)
    rc.write_text("{not json")
    assert qwen4_needs_install(rc, 4096)


def test_label_is_a_safe_name():
    assert qwen4_label("Qwen4 35B A3B: abliterated") == "qwen4-35b-a3b-abliterated"
    assert qwen4_label("/AI/guffcache/m/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf") == "qwen4-35b-a3b-ud-q4-k-m"


def test_flash_next_keeps_the_quick_launch(tmp_path):
    f = _gguf(tmp_path / "Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf", "qwen4exp", blocks=48, nextn=0)
    launch = _launch(tmp_path, f, name="flash")
    assert launch.detached and launch.argv[1] == "launch"


def test_the_build_makes_the_q4_lite_engine():
    from codai.api.engines.base import packaging_script
    text = open(packaging_script("strata.sh")).read()
    assert "SHAPE=q4_lite" in text and "components/shapes/q4_lite/engine" in text
    assert "CMAKE_INSTALL_RPATH=$ORIGIN" in text
