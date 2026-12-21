# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
# Licensed under the GNU GPL v3 or later; see codai/__init__.py.
"""How much host RAM a llama-server launch pins: memory the kernel cannot take
back, read from the model file and the launch's own flags.

Routed experts kept on the host are either file-backed (mmap: reclaimable page
cache, the default) or allocated (``-lm none|mlock|dio``, ``--no-mmap``,
``--mlock``). Allocated experts must fit whole: a server started in a memory
group they nearly fill has only its own program code left to reclaim, so it
re-reads that from disk on every step and is OOM-killed in the end.
"""

from __future__ import annotations

import shlex
from typing import Tuple

GiB = 1024 ** 3

#: What a server holds beyond its pinned weights (host compute and staging
#: buffers, CUDA's host side, its code) plus room to run. Measured on two MoE
#: models pinning 44-45 GiB: 4-4.5 GiB held; 5.2 GiB of room thrashed and was
#: OOM-killed, 7.9 GiB ran at full speed.
OVERHEAD_GIB = 6.0

#: --load-mode values that allocate the weights instead of mapping the file.
_ALLOCATED = frozenset({"none", "mlock", "mmap+mlock", "dio"})


def _argv(extra_args) -> list:
    try:
        return shlex.split(str(extra_args or ""))
    except ValueError:
        return str(extra_args or "").split()


def pinned_host_bytes(model_path, extra_args="", ram_tier="off") -> Tuple[int, str]:
    """``(bytes, what)`` the launch pins in host RAM; ``(0, "")`` when it pins
    nothing that can be told from the settings (mapped weights, an auto-sized
    tier, experts on the GPU)."""
    mode, cpu_moe, tier = "auto", False, str(ram_tier or "off").strip().lower()
    argv = _argv(extra_args)
    for i, tok in enumerate(argv):
        flag, eq, val = tok.partition("=")
        if not eq:
            val = argv[i + 1] if i + 1 < len(argv) else ""
        if flag in ("-lm", "--load-mode"):
            mode = val.strip().lower()
        elif flag == "--no-mmap":
            mode = "none"
        elif flag == "--mlock":
            mode = "mlock"
        elif flag in ("-cmoe", "--cpu-moe"):
            cpu_moe = True
        elif flag == "--moe-ram-mib":       # by hand, it wins over ram_tier
            tier = val.strip().lower()
    if tier == "auto":
        return 0, ""
    try:
        mib = float(tier)
    except ValueError:
        mib = 0.0
    if mib > 0:
        return int(mib * 1048576), f"a {mib:g} MiB RAM tier"
    if not (cpu_moe and mode in _ALLOCATED):
        return 0, ""
    try:
        from codai.backends.gguf_mtp import layout_split
        experts = layout_split(model_path)[1]
    except Exception:
        experts = 0
    if experts <= 0:
        return 0, ""
    return experts, f"{experts / GiB:.1f} GiB of experts loaded into RAM ({mode})"
