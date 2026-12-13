"""YaRN stretches the window only past the GGUF's own context_length.

A model trained for 262K can be served at 512K or 1M with YaRN, at a quality
cost on short inputs. One entry should cover both: at or below the native
window nothing is added, above it the factor follows the served ctx, so setting
n_ctx to 1M on the model page is all it takes. This is the default;
rope_scaling="none" turns it off, and a --rope-scaling written in extra_args by
hand wins.
"""
import struct

import codai.api.llamasrv_worker as worker
from codai.backends.overrides import apply
from codai.backends.llamasrv import _LLAMASRV_FIELDS
from codai.config import LlamAmpereConfig


def _gguf(path, native):
    """A header-only GGUF carrying just <arch>.context_length."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = s("general.architecture") + struct.pack("<I", 8) + s("qwen4exp")
    kv += s("qwen4exp.context_length") + struct.pack("<I", 4) + struct.pack("<I", native)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + kv)
    return str(path)


def _argv(cfg, model, ctx):
    return worker.build_argv(cfg, "/bin/llama-server", model, 8080, "127.0.0.1", "", ctx=ctx)


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def test_past_native_the_factor_follows_ctx(tmp_path):
    m = _gguf(tmp_path / "a.gguf", 262144)
    cfg = LlamAmpereConfig(rope_scaling="yarn")
    cmd = _argv(cfg, m, 524288)
    assert _flag(cmd, "--rope-scaling") == "yarn"
    assert _flag(cmd, "--rope-scale") == "2"
    assert _flag(cmd, "--yarn-orig-ctx") == "262144"
    assert _flag(_argv(cfg, m, 1048576), "--rope-scale") == "4"


def test_at_or_below_native_nothing_is_added(tmp_path):
    m = _gguf(tmp_path / "b.gguf", 262144)
    cfg = LlamAmpereConfig(rope_scaling="yarn")
    for ctx in (32768, 262144):
        assert "--rope-scaling" not in _argv(cfg, m, ctx)


def test_by_default_it_stretches_only_past_native(tmp_path):
    m = _gguf(tmp_path / "c.gguf", 262144)
    for rope in ("", "auto"):
        cfg = LlamAmpereConfig(rope_scaling=rope)
        assert _flag(_argv(cfg, m, 1048576), "--rope-scale") == "4"
        assert "--rope-scaling" not in _argv(cfg, m, 262144)


def test_none_never_stretches(tmp_path):
    m = _gguf(tmp_path / "e.gguf", 262144)
    for rope in ("none", "off"):
        assert "--rope-scaling" not in _argv(LlamAmpereConfig(rope_scaling=rope), m, 1048576)


def test_a_hand_written_rope_flag_wins(tmp_path):
    m = _gguf(tmp_path / "d.gguf", 262144)
    cfg = LlamAmpereConfig(rope_scaling="yarn",
                           extra_args="--rope-scaling yarn --rope-scale 3 --yarn-orig-ctx 262144")
    cmd = _argv(cfg, m, 1048576)
    assert cmd.count("--rope-scaling") == 1 and _flag(cmd, "--rope-scale") == "3"


def test_an_unreadable_file_is_left_alone():
    cfg = LlamAmpereConfig(rope_scaling="yarn")
    assert "--rope-scaling" not in _argv(cfg, "/nonexistent/x.gguf", 1048576)


def test_a_model_block_can_turn_it_on():
    cfg = apply(LlamAmpereConfig(), {"rope_scaling": "yarn"}, _LLAMASRV_FIELDS, "m")
    assert cfg.rope_scaling == "yarn"
