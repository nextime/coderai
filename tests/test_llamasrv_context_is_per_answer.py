"""llama-server's context is per answer, as Strata's is.

An entry says ctx 512K and parallel 2 meaning two concurrent answers of 512K
each -- what Strata does with the same two numbers. llama-server's -c is the
total its slots share (-c / -np each), so it ran two 256K answers. It is now
launched with -c ctx x parallel; YaRN still stretches by the per-answer window.
"""
import struct

import codai.api.llamasrv_worker as worker
from codai.config import LlamAmpereConfig


def _gguf(path, native):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = s("general.architecture") + struct.pack("<I", 8) + s("qwen4exp")
    kv += s("qwen4exp.context_length") + struct.pack("<I", 4) + struct.pack("<I", native)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + kv)
    return str(path)


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def _argv(cfg, model, ctx=None):
    return worker.build_argv(cfg, "/bin/llama-server", model, 8080, "127.0.0.1", "", ctx=ctx)


def test_two_answers_of_512k_ask_for_1m(tmp_path):
    m = _gguf(tmp_path / "a.gguf", 262144)
    cmd = _argv(LlamAmpereConfig(ctx=524288, parallel=2), m)
    assert _flag(cmd, "-c") == "1048576"
    assert _flag(cmd, "-np") == "2"


def test_the_ctx_argument_is_per_answer_too(tmp_path):
    m = _gguf(tmp_path / "a.gguf", 262144)
    cmd = _argv(LlamAmpereConfig(parallel=4), m, ctx=262144)
    assert _flag(cmd, "-c") == str(4 * 262144)


def test_one_slot_or_auto_is_unchanged(tmp_path):
    m = _gguf(tmp_path / "a.gguf", 262144)
    assert _flag(_argv(LlamAmpereConfig(ctx=524288, parallel=1), m), "-c") == "524288"
    cmd = _argv(LlamAmpereConfig(ctx=524288, parallel=0), m)
    assert _flag(cmd, "-c") == "524288" and "-np" not in cmd


def test_yarn_follows_the_per_answer_window(tmp_path):
    m = _gguf(tmp_path / "a.gguf", 262144)
    cmd = _argv(LlamAmpereConfig(ctx=524288, parallel=2, rope_scaling="yarn"), m)
    assert _flag(cmd, "--rope-scale") == "2"
