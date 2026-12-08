# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
# Licensed under the GNU GPL v3 or later; see codai/__init__.py.
"""A memory cgroup of its own for an external engine.

An engine that sizes its own RAM (Strata) can only estimate what the host has
free, and the estimate leaves out the OS file cache its reads fill. On a 54 GB
host that cache grew past every reserve: the kernel's OOM killer took the engine
mid-prompt, and with it whatever else was running. A cgroup v2 memory limit
charges the engine's page cache to the engine, so the kernel reclaims the
engine's own pages, or kills the engine alone, before the host runs dry.

This needs a cgroup v2 directory delegated to the user coderai runs as, named by
``CODERAI_ENGINE_CGROUP`` (``run_oci.sh --engine-cgroup`` sets one up). Without
one, nothing here does anything and the engine runs as before.
"""

import os
from pathlib import Path
from typing import Optional

ENV = "CODERAI_ENGINE_CGROUP"
GiB = 1 << 30


def root() -> Optional[Path]:
    """The delegated directory engine groups are created under, or None."""
    raw = (os.environ.get(ENV) or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if not (p / "cgroup.procs").is_file() or not os.access(p, os.W_OK):
        return None
    return p


def _enable_memory(p: Path) -> None:
    ctl = p / "cgroup.subtree_control"
    try:
        if "memory" not in ctl.read_text().split():
            ctl.write_text("+memory")
    except OSError as exc:
        raise RuntimeError(f"cannot enable the memory controller under {p}: {exc}") from exc


def prepare(name: str, limit_bytes: int, *, high_margin: int = GiB // 2,
            swap: bool = False) -> Path:
    """Create (or reuse) ``<root>/<name>`` with ``memory.max = limit_bytes``.

    ``memory.high`` sits ``high_margin`` below it, so the kernel starts
    reclaiming the group's own pages before the hard limit; ``memory.swap.max``
    is 0 unless ``swap``, so the engine cannot fill the host's swap either.
    """
    base = root()
    if base is None:
        raise RuntimeError(f"{ENV} names no writable cgroup v2 directory")
    _enable_memory(base)
    grp = base / name
    grp.mkdir(exist_ok=True)
    limit = max(int(limit_bytes), GiB)
    (grp / "memory.max").write_text(str(limit))
    (grp / "memory.high").write_text(str(max(limit - int(high_margin), GiB // 2)))
    if not swap and (grp / "memory.swap.max").exists():
        (grp / "memory.swap.max").write_text("0")
    return grp


def joiner(grp: Path):
    """A ``preexec_fn`` that moves the child into ``grp`` before it execs.

    Done in the child, before anything runs, so every process it starts (a
    detached launcher's server) is born inside the group.
    """
    procs = str(grp / "cgroup.procs")

    def _join():
        with open(procs, "w") as f:
            f.write("0")   # 0 = the writing process itself
    return _join
