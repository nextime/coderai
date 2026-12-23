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
from typing import Optional, Tuple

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


#: memory.high's default distance below memory.max. The band between them is
#: where the kernel throttles the group's allocations to reclaim its own pages
#: before the hard limit. It is a setting (``ram_cgroup_high_margin_gb``), not a
#: constant: on zeiss (2026-12-08) a Strata group sat in that band for a whole
#: run -- memory.events high in the millions -- and decoded 3-5x slower than
#: unthrottled, while 0 (high = max) still reclaims inside the limit and risks
#: only a contained OOM of the engine's own group.
DEFAULT_HIGH_MARGIN_GIB = 0.5


def _gib_setting(cfg, name: str, default: float, engine: str) -> float:
    raw = getattr(cfg, name, default) if cfg is not None else default
    try:
        v = float(default if raw is None or raw == "" else raw)
    except (TypeError, ValueError):
        raise RuntimeError(f"{engine}: {name} must be a number of GiB (got {raw!r})") from None
    if v < 0:
        raise RuntimeError(f"{engine}: {name} must be >= 0 (got {v:g})")
    return v


def high_margin_bytes(cfg, engine: str) -> int:
    """``ram_cgroup_high_margin_gb`` in bytes: how far memory.high sits below
    memory.max (0 = equal, no throttling band)."""
    return int(_gib_setting(cfg, "ram_cgroup_high_margin_gb", DEFAULT_HIGH_MARGIN_GIB,
                            engine) * GiB)


def meminfo_gib(field: str) -> Optional[float]:
    """A /proc/meminfo field in GiB (MemTotal, MemAvailable), None if unreadable."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return round(int(line.split()[1]) / 2**20, 2)
    except (OSError, ValueError, IndexError):
        pass
    return None


def keep_gib(cfg, engine: str) -> Optional[float]:
    """``ram_keep_gb``: the GiB of host RAM the engine must leave to everything
    else. "auto" = the machine-wide reserve (:func:`host_ram.default_keep_gb`;
    none on a RunPod pod, which is the engine's alone); "engine"/"off"/"" = no
    reserve; else a number."""
    raw = str(getattr(cfg, "ram_keep_gb", "auto") if cfg is not None else "auto").strip().lower()
    if raw in ("", "engine", "off", "none"):
        return None
    if raw == "auto":
        if os.environ.get("RUNPOD_POD_ID"):
            return None
        from codai.models.host_ram import default_keep_gb
        return default_keep_gb()
    try:
        v = float(raw)
    except ValueError:
        raise RuntimeError(f"{engine}: ram_keep_gb must be auto, engine or a number of "
                           f"GiB (got {raw!r})") from None
    if v < 0:
        raise RuntimeError(f"{engine}: ram_keep_gb must be >= 0 (got {v:g})")
    return v


def wanted(cfg, engine: str, default: str = "off") -> bool:
    """``ram_cgroup``: "auto" = where a reserve applies and a delegated cgroup
    exists; "on" = refuse to launch without one; "off" = never."""
    raw = str(getattr(cfg, "ram_cgroup", default) if cfg is not None else default).strip().lower()
    if raw in ("0", "off", "false", "no", ""):
        return False
    have = root() is not None
    if raw in ("1", "on", "true", "yes"):
        if not have:
            raise RuntimeError(f"{engine}: ram_cgroup is on but {ENV} names no writable "
                               f"cgroup v2 directory")
        return True
    if raw != "auto":
        raise RuntimeError(f"{engine}: ram_cgroup must be auto, on or off (got {raw!r})")
    # A fixed ram_cgroup_gb asks for the group by its size, whatever the reserve.
    return have and (keep_gib(cfg, engine) is not None
                     or _gib_setting(cfg, "ram_cgroup_gb", 0.0, engine) > 0)


def limit_gib(cfg, engine: str, name: str = "") -> Optional[float]:
    """The group's size: ``ram_cgroup_gb`` when set (see :func:`check_fixed`),
    else :func:`share_gib`. None when neither can be worked out. ``name``: the
    group the launch will start in, whose own memory is not "other"."""
    fixed = _gib_setting(cfg, "ram_cgroup_gb", 0.0, engine)
    keep = keep_gib(cfg, engine)
    if fixed:
        check_fixed(fixed, keep, meminfo_gib("MemTotal"), held_by_others_gib(name),
                    engine, name)
        return fixed
    avail = meminfo_gib("MemAvailable")
    if keep is None or avail is None:
        return None
    return share_gib(keep, avail, meminfo_gib("MemTotal"), coderai_anon_gib())


#: What a launch leaves the host beyond the reserve when the RAM free right now is
#: the tighter bound: a little room for what the rest of the host does next.
FREE_SLACK_GIB = 2.0


def share_gib(keep: float, avail: float, total: Optional[float],
              own: Optional[float]) -> float:
    """An engine's share when no size is fixed.

    The reserve is what coderai as a whole must leave the host: coderai may use
    ``total - keep``, less what it already holds (``own``, its anonymous memory,
    other engines included). Subtracting the reserve from the RAM available now
    counted it twice, since "available" already excludes everything else: on a
    54.8 GiB host with 33 GiB free, a model got 25 GiB where the rule allows 32.
    The RAM actually free (less a little slack) still bounds it. Without a
    reading of coderai's own use, it stays available minus the reserve."""
    if own is None or total is None:
        return round(avail - keep, 2)
    return round(max(0.0, min(avail - FREE_SLACK_GIB, total - keep - own)), 2)


def check_fixed(fixed: float, keep: Optional[float], total: Optional[float],
                others: Optional[float], engine: str, name: str = "") -> None:
    """Whether a group of a fixed size (``ram_cgroup_gb``) may start now.

    coderai as a whole may use the host's total less the reserve. A size that
    alone leaves less than the reserve is a setting that can never work
    (RuntimeError). Otherwise the size is judged like an unfixed share: what
    coderai already holds elsewhere (``others``: its other engines and models)
    counts against the same line, and a group that would cross it is refused
    with :class:`HostRamExhausted` (a 503 the client can retry) -- the admin
    fixed the group's size, not the room the rest of coderai leaves it. Not
    judged when the reserve, the total or coderai's own use cannot be read."""
    if keep is None or total is None:
        return
    if fixed > total - keep:
        raise RuntimeError(f"{engine}: ram_cgroup_gb {fixed:g} would leave less than the "
                           f"{keep:g} GiB reserve of the host's {total:g} GiB")
    if others is None or fixed + others <= total - keep:
        return
    from codai.models.host_ram import Budget, HostRamExhausted, Need
    gb = GiB / 1e9
    room = max(0.0, total - keep - others)
    raise HostRamExhausted(
        name or engine,
        Need(round(fixed * gb, 2), "cgroup", f"ram_cgroup_gb is {fixed:g} GiB"),
        Budget(round(room * gb, 2), "reserve",
               f"the host's {total:g} GiB less the {keep:g} GiB reserve and the "
               f"{others:g} GiB coderai already holds"),
        "Retry when other models have been unloaded, or lower ram_cgroup_gb.")


def held_by_others_gib(name: str = "") -> Optional[float]:
    """:func:`coderai_anon_gib` less the group ``name`` (the one a launch is
    about to reuse: a relaunch's old server may still be leaving it). None when
    coderai's own use cannot be read."""
    own = coderai_anon_gib()
    if own is None or not name:
        return own
    base = root()
    mine = _anon_gib(base / name) if base is not None else None
    return round(max(0.0, own - (mine or 0.0)), 2)


def _anon_gib(grp: Path) -> Optional[float]:
    try:
        for line in (grp / "memory.stat").read_text().splitlines():
            if line.startswith("anon "):
                return round(int(line.split()[1]) / GiB, 2)
    except (OSError, ValueError, IndexError):
        pass
    return None


def coderai_anon_gib() -> Optional[float]:
    """coderai's own anonymous memory in GiB: the cgroup the delegated engine
    directory sits in (coderai's container, its engines included). File cache is
    left out: the kernel reclaims it, and "available" already counts it as free."""
    base = root()
    if base is None:
        return None
    return _anon_gib(base.parent)


def for_launch(cfg, engine: str, name: str, default: str = "off",
               min_gib: float = 0.0, min_why: str = "") -> Tuple[Optional[Path], str]:
    """The group a launch of ``name`` should start in, and a line saying why;
    ``(None, "")`` when the engine runs outside one.

    ``min_gib``: the least the engine can run in. A share of the RAM free right
    now that is smaller is refused (:class:`HostRamExhausted`, a 503 the client
    can retry) rather than launched into: it would thrash and be OOM-killed. A
    size fixed by ``ram_cgroup_gb`` is the admin's choice and is not held to
    ``min_gib``; it is still refused while the rest of coderai leaves it less
    than its size under the reserve (:func:`check_fixed`)."""
    if not wanted(cfg, engine, default):
        return None, ""
    limit = limit_gib(cfg, engine, name)
    if limit is None or limit < 2:
        raise RuntimeError(f"{engine}: only {limit} GiB would be left for it after the "
                           f"{keep_gib(cfg, engine)} GiB reserve")
    if min_gib and limit < min_gib and not _gib_setting(cfg, "ram_cgroup_gb", 0.0, engine):
        from codai.models.host_ram import Budget, HostRamExhausted, Need
        gb = GiB / 1e9
        raise HostRamExhausted(
            name, Need(round(min_gib * gb, 2), "declared", min_why or f"{min_gib:.1f} GiB"),
            Budget(round(limit * gb, 2), "kernel",
                   f"the {limit:g} GiB memory group it would get now, after the "
                   f"{keep_gib(cfg, engine):g} GiB reserve"),
            "Retry when other programs on the host have released RAM.")
    margin = high_margin_bytes(cfg, engine)
    grp = prepare(name, int(limit * GiB), high_margin=margin)
    how = ("fixed by ram_cgroup_gb" if _gib_setting(cfg, "ram_cgroup_gb", 0.0, engine)
           else f"coderai's share of the host less the {keep_gib(cfg, engine):g} GiB reserve")
    high = "memory.high = memory.max" if not margin else f"memory.high {margin / GiB:g} GiB below it"
    return grp, f"memory cgroup {grp}: limit {limit:g} GiB ({how}), {high}, no swap"
