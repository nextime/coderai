# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
# Licensed under the GNU GPL v3 or later; see codai/__init__.py.
"""Strata (github.com/Niko1221/Strata) under coderai.

Strata's supported headless path is its launcher: ``strata launch --no-tui``
prepares the model (packs, tokenizer, run config), starts its server in the
background, prints the address and returns. Its own container entrypoint runs
exactly that, so this does too -- a detached launch, stopped with
``strata launch --stop`` under the same state directory.

Every launch is offline unless a drafter is asked for: Strata otherwise fetches
a signed engine build, the model and a drafter by itself, and a model coderai
serves must be the files coderai was given.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import List, Optional

from codai.api.engines.base import EngineAdapter, Launch, packaging_script, run
from codai.models.proc_mem import RAM_SELF_SIZED_ENV


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text or "model").strip("-")[:64] or "model"


def ram_keep_gib(cfg) -> Optional[float]:
    """GiB Strata must leave free (``STRATA_RAM_KEEP_GIB``), None = its own sizing."""
    raw = str(getattr(cfg, "ram_keep_gb", "auto") if cfg is not None else "auto")
    raw = raw.strip().lower()
    if raw in ("", "engine", "off", "none"):
        return None
    if raw == "auto":
        # A RunPod pod is Strata's alone: there is no sibling to leave room for,
        # and every GiB kept free there is a GiB of experts read from the volume.
        if os.environ.get("RUNPOD_POD_ID"):
            return None
        from codai.models.host_ram import sibling_keep_gb
        return sibling_keep_gb()
    try:
        v = float(raw)
    except ValueError:
        raise RuntimeError(f"strata: ram_keep_gb must be auto, engine or a number "
                           f"of GiB (got {raw!r})") from None
    if v < 0:
        raise RuntimeError(f"strata: ram_keep_gb must be >= 0 (got {v:g})")
    return v


def ram_self_gib(cfg) -> float:
    """Strata's own RAM beside its expert copy (``ram_self_gb``), never below 0."""
    try:
        return max(0.0, float(getattr(cfg, "ram_self_gb", 5.0) or 0.0))
    except (TypeError, ValueError):
        raise RuntimeError("strata: ram_self_gb must be a number of GiB") from None


def engine_keep_gib(cfg) -> Optional[float]:
    """What the engine is told to keep free when it sizes its experts.

    Strata takes its headroom off the free RAM ONCE, for the page-locked expert
    copy, and allocates everything else -- prompt buffers, staging, shared
    segments -- afterwards, out of that same headroom. Told only ``ram_keep_gb``,
    it left that much free for a moment and ~5 GiB less once it served: on zeiss
    (2026-12-07) the 8 GiB reserve was down to ~3 when the kernel's OOM killer
    took it, three times in five minutes. So it is told the reserve PLUS its own
    working set, and the reserve is what stays free while it runs.
    """
    keep = ram_keep_gib(cfg)
    if keep is None:
        return None
    return round(keep + ram_self_gib(cfg), 2)


def _park_floor_args(cfg) -> List[str]:
    """Parked conversations stop at the reserve, not at Strata's own 2.5 GiB floor.

    The conversation cache is sized from the free RAM after the model loaded
    and refuses a park only below ``--conversation-cache-min-free-mib`` (2560 by
    default), so parking could take the reserve down to 2.5 GiB.
    """
    keep = ram_keep_gib(cfg)
    if not keep:
        return []
    mib = int(keep * 1024)
    out = []
    if mib > 2560:
        out += ["--set", f"conversation-cache-min-free-mib={mib}"]
    if mib > 4096:
        out += ["--set", f"session-min-free-mib={mib}"]
    return out


def prompt_direct(cfg) -> bool:
    """Whether Strata's prompt path reads its file-tier experts unbuffered.

    Strata's reserve (``STRATA_RAM_KEEP_GIB``) sizes only its page-locked expert
    copy. The experts outside it are read through the OS file cache, which no
    reserve bounds: on a long prompt those mapped pages filled the host faster
    than the kernel could reclaim them, and the OOM killer took the engine at
    the start of every prompt (zeiss, ~370K tokens). ``STRATA_PROMPT_DIRECT=1``
    makes the prompt path's reads O_DIRECT; decode keeps the cache.
    """
    raw = str(getattr(cfg, "prompt_direct", "auto") if cfg is not None else "auto").strip().lower()
    if raw in ("1", "on", "true", "yes"):
        return True
    if raw in ("0", "off", "false", "no"):
        return False
    if raw != "auto":
        raise RuntimeError(f"strata: prompt_direct must be auto, on or off (got {raw!r})")
    return ram_keep_gib(cfg) is not None


#: coderai's own record of the last launch under a state directory: whether
#: coderai stopped it. A run that ended without coderai stopping it died.
RUN_MARK = "coderai-run.json"
_RESIDENT = re.compile(r"complement ready: resident ([0-9.]+) GiB")


def _engine_log(state: Path) -> Optional[Path]:
    logs = sorted((state / "state" / "strata" / "launch").glob("*.engine.log"),
                  key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def last_resident_gib(state: Path) -> Optional[float]:
    """The RAM expert copy the newest run pinned, from its engine log."""
    log = _engine_log(state)
    if log is None:
        return None
    try:
        with open(log, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - (4 << 20)))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    start = text.rfind("engine started:")
    found = _RESIDENT.findall(text[start:] if start >= 0 else text)
    return float(found[-1]) if found else None


def previous_run_died(state: Path) -> bool:
    try:
        mark = json.loads((state / RUN_MARK).read_text())
    except (OSError, ValueError):
        return False
    return not mark.get("stopped", False)


def _mem_available_gib() -> Optional[float]:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return None


def relaunch_keep_gib(cfg, state: Path, keep: Optional[float],
                      avail: Optional[float] = None) -> Optional[float]:
    """The headroom for a relaunch after the previous run died.

    Strata sizes its copy from the RAM free at launch. Right after the kernel
    killed it, that RAM is the very RAM the dead run held, so every relaunch
    pinned more than the run that was just killed (zeiss: 21.0 -> 25.2 GiB)
    and died sooner. After a death the headroom is raised until the copy is
    no bigger than the dead run's. Never lowered below ``keep``; no effect
    after a run coderai stopped itself, nor where no reserve applies.
    """
    if keep is None or not previous_run_died(state):
        return keep
    prev = last_resident_gib(state)
    if avail is None:
        avail = _mem_available_gib()
    if prev is None or avail is None:
        return keep
    return round(max(keep, avail - prev), 2)


def use_cgroup(cfg) -> bool:
    """Whether Strata runs in a memory cgroup of its own (``ram_cgroup``).

    "auto": wherever a reserve applies and coderai was given a delegated
    cgroup (``CODERAI_ENGINE_CGROUP``); "on" refuses to launch without one;
    "off" never.
    """
    raw = str(getattr(cfg, "ram_cgroup", "auto") if cfg is not None else "auto").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return False
    from codai.models import engine_cgroup
    have = engine_cgroup.root() is not None
    if raw in ("1", "on", "true", "yes"):
        if not have:
            raise RuntimeError("strata: ram_cgroup is on but CODERAI_ENGINE_CGROUP names no "
                               "writable cgroup v2 directory")
        return True
    if raw != "auto":
        raise RuntimeError(f"strata: ram_cgroup must be auto, on or off (got {raw!r})")
    return have and ram_keep_gib(cfg) is not None


def cgroup_limit_gib(cfg) -> Optional[float]:
    """Strata's whole share: the RAM available now minus the reserve.

    Taken while Strata is not running (a launch), so it is everything the rest of
    the host leaves over, less ``ram_keep_gb``. Strata sizes its expert copy
    inside it (it reads its group's memory.max), and its file cache is charged
    to it, so the reserve is enforced by the kernel rather than estimated.
    """
    keep, avail = ram_keep_gib(cfg), _mem_available_gib()
    if keep is None or avail is None:
        return None
    return round(avail - keep, 2)


class StrataAdapter(EngineAdapter):

    def _cli(self, root: Path) -> Path:
        return root / "terminal" / "bin" / "strata"

    def built(self, cfg, root: Path) -> bool:
        comp = root / "components" / "engine"
        return self._cli(root).is_file() and comp.is_dir() and any(comp.iterdir())

    def build(self, cfg, root: Path) -> None:
        run(["sh", packaging_script("strata.sh"), root, cfg.git_ref,
             cfg.cuda_architectures, cfg.repo_url], label="strata")

    def _state(self, cfg, root: Path, model_name: str) -> Path:
        return root / "state" / _slug(model_name)

    def _env(self, cfg, root: Path, state: Path, key: str, keep: Optional[float] = None,
             planned: bool = False) -> dict:
        env = {
            "STRATA_COMPONENTS_DIR": str(root / "components"),
            "STRATA_INSTALL_DIR": str(state / "install"),
            "XDG_STATE_HOME": str(state / "state"),
            "XDG_CONFIG_HOME": str(state / "config"),
            "STRATA_LAUNCH_KEY": key,
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
        }
        if (getattr(cfg, "drafting", "off") or "off").lower() == "off":
            env.update({"STRATA_OFFLINE": "1", "HF_HUB_OFFLINE": "1"})
        if not planned:
            keep = relaunch_keep_gib(cfg, state, engine_keep_gib(cfg))
        if keep is not None:
            env["STRATA_RAM_KEEP_GIB"] = f"{keep:g}"
        if prompt_direct(cfg):
            env["STRATA_PROMPT_DIRECT"] = "1"
        # Strata sizes its own RAM (it leaves `keep` free for the rest), so the
        # fleet total the host-RAM cap chases must not include it: while it
        # loads it is still a child of coderai, and counting its expert arena
        # made every other engine evict its models to make room for memory
        # those evictions could never free (codai/models/proc_mem.py).
        env[RAM_SELF_SIZED_ENV] = "1"
        return env

    def launch(self, cfg, root: Path, *, model: str, host: str, port: int, key: str,
               ctx: Optional[int], model_name: str, entry: dict) -> Launch:
        if not model:
            raise RuntimeError("strata serves local model files and none resolved")
        path = Path(os.path.expanduser(model))
        # A split GGUF is named by its first shard; Strata takes the folder.
        model_path = path.parent if path.is_file() and re.search(r"-0000\d-of-\d{5}\.gguf$", path.name) else path
        if not model_path.exists():
            raise RuntimeError(f"strata: model files not found at {model_path}")
        state = self._state(cfg, root, model_name or path.name)
        for sub in ("install", "state", "config"):
            (state / sub).mkdir(parents=True, exist_ok=True)
        data = Path(getattr(cfg, "data_dir", "") or (root / "Strata-data")).expanduser()
        data.mkdir(parents=True, exist_ok=True)
        argv = [str(self._cli(root)), "launch", "--no-tui", "--yes", "--access", "local",
                "--port", str(port), "--data-dir", str(data), "--model-path", str(model_path),
                "--context", str(int(ctx or cfg.ctx)),
                "--parallel", str(max(1, int(cfg.parallel or 1))),
                "--vision", "off", "--drafting", (cfg.drafting or "off"),
                "--api-key-env", "STRATA_LAUNCH_KEY"]
        kv = (getattr(cfg, "kv", "") or "").strip().lower()
        if kv:
            argv += ["--kv", kv]
        group = None
        if use_cgroup(cfg):
            # The kernel holds the reserve: Strata gets the RAM available now
            # minus ram_keep_gb as a cgroup limit, its file cache included. Inside
            # it, its own headroom only has to cover its working set, and parking
            # stops at Strata's own floors (they are measured in the group).
            from codai.models import engine_cgroup
            limit = cgroup_limit_gib(cfg)
            if limit is None or limit < 2:
                raise RuntimeError(f"strata: only {limit} GiB would be left for it after the "
                                   f"{ram_keep_gib(cfg)} GiB reserve")
            group = engine_cgroup.prepare(f"strata-{_slug(model_name or path.name)}",
                                          int(limit * engine_cgroup.GiB))
            keep = relaunch_keep_gib(cfg, state, ram_self_gib(cfg), avail=limit)
            env = self._env(cfg, root, state, key, keep=keep, planned=True)
            print(f"[strata] memory cgroup {group}: limit {limit:g} GiB (available now minus "
                  f"the {ram_keep_gib(cfg):g} GiB reserve), no swap; Strata keeps {keep:g} GiB "
                  f"of it for its own working set", flush=True)
        else:
            argv += _park_floor_args(cfg)
            env = self._env(cfg, root, state, key)
        guarded = env.get("STRATA_RAM_KEEP_GIB")
        if guarded is not None and previous_run_died(state):
            print(f"[strata] the previous run ended without a stop (killed): this "
                  f"launch keeps {guarded} GiB free so its expert copy is no bigger "
                  f"than that run's", flush=True)
        try:
            (state / RUN_MARK).write_text(json.dumps({"started": time.time(), "stopped": False}))
        except OSError:
            pass
        return Launch(argv=argv, env=env, cwd=state, detached=True,
                      extra={"state": str(state)}, cgroup=group)

    def stop_argv(self, cfg, root: Path, launch: Launch) -> Optional[List[str]]:
        # coderai stopping it is the one clean end: anything else was a death.
        state = (launch.extra or {}).get("state")
        if state:
            try:
                (Path(state) / RUN_MARK).write_text(json.dumps({"stopped": True, "at": time.time()}))
            except OSError:
                pass
        return [str(self._cli(root)), "launch", "--stop"]

    def ready_body(self, response) -> bool:
        try:
            body = response.json() or {}
        except Exception:
            return False
        return bool(body.get("loaded", True))
