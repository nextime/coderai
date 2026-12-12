"""A cache or speculative type of "auto" passes no flag to llama-server.

A fork can choose these per architecture (llamAmpere gives Qwen4-35B-A3B a 4-bit
KV cache and its built-in drafter when it is launched without them). A global
cache type in coderai's config was passed to every model and a per-model block
could only replace it with another value; "auto" now leaves the choice to the
engine for that model.
"""
import codai.api.llamasrv_worker as worker
from codai.backends.overrides import apply
from codai.backends.llamasrv import _LLAMASRV_FIELDS
from codai.config import LlamAmpereConfig


def _argv(cfg):
    return worker.build_argv(cfg, "/bin/llama-server", "/AI/m.gguf", 8080, "127.0.0.1", "")


def test_a_set_type_is_passed():
    cmd = _argv(LlamAmpereConfig(cache_type_k="q8_0", cache_type_v="q8_0", spec_type="ngram"))
    assert cmd[cmd.index("-ctk") + 1] == "q8_0" and cmd[cmd.index("-ctv") + 1] == "q8_0"
    assert cmd[cmd.index("--spec-type") + 1] == "ngram"


def test_auto_passes_no_flag():
    cmd = _argv(LlamAmpereConfig(cache_type_k="auto", cache_type_v="AUTO", spec_type="auto"))
    assert "-ctk" not in cmd and "-ctv" not in cmd and "--spec-type" not in cmd


def test_a_model_block_can_undo_a_global_cache_type():
    glob = LlamAmpereConfig(cache_type_k="q8_0", cache_type_v="q8_0")
    per_model = apply(glob, {"cache_type_k": "auto", "cache_type_v": "auto"}, _LLAMASRV_FIELDS, "llamampere")
    cmd = _argv(per_model)
    assert "-ctk" not in cmd and "-ctv" not in cmd
    assert "-ctk" in _argv(glob)                     # the global setting itself is untouched
