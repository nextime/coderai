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
import shlex
import sys
import time
from pathlib import Path
from typing import List, Optional

from codai.api.engines.base import EngineAdapter, Launch, packaging_script, run
from codai.models.proc_mem import RAM_SELF_SIZED_ENV


def _sh(arg) -> str:
    return shlex.quote(str(arg))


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
        from codai.models.host_ram import default_keep_gb
        return default_keep_gb()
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
    # A fixed size is a cgroup asked for by its size: it applies whatever the
    # reserve setting. Without this, the way to stop the reserve being counted
    # inside the group (ram_keep_gb off + ram_cgroup_gb) ran Strata with no group
    # at all and no reserve, sizing itself from the whole host's free RAM.
    return have and (ram_keep_gib(cfg) is not None or fixed_cgroup_gib(cfg) > 0)


def cgroup_limit_gib(cfg, group: str = "") -> Optional[float]:
    """Strata's whole share: coderai's share of the host less the reserve
    (:func:`codai.models.engine_cgroup.share_gib`).

    Taken while Strata is not running (a launch), so it is everything the rest of
    the host leaves over, less ``ram_keep_gb``. Strata sizes its expert copy
    inside it (it reads its group's memory.max), and its file cache is charged
    to it, so the reserve is enforced by the kernel rather than estimated.
    """
    from codai.models import engine_cgroup
    fixed = fixed_cgroup_gib(cfg)
    if fixed:
        # What the rest of coderai holds counts against the reserve, as it does
        # for an unfixed share (engine_cgroup.check_fixed).
        engine_cgroup.check_fixed(fixed, ram_keep_gib(cfg), _mem_total_gib(),
                                  engine_cgroup.held_by_others_gib(group), "strata", group)
        return fixed
    keep, avail = ram_keep_gib(cfg), _mem_available_gib()
    if keep is None or avail is None:
        return None
    return engine_cgroup.share_gib(keep, avail, _mem_total_gib(), engine_cgroup.coderai_anon_gib())


def fixed_cgroup_gib(cfg) -> float:
    """``ram_cgroup_gb``: a fixed size for Strata's cgroup, 0 = coderai's share less the reserve."""
    try:
        v = float(getattr(cfg, "ram_cgroup_gb", 0) or 0)
    except (TypeError, ValueError):
        raise RuntimeError("strata: ram_cgroup_gb must be a number of GiB") from None
    if v < 0:
        raise RuntimeError(f"strata: ram_cgroup_gb must be >= 0 (got {v:g})")
    return v


def _mem_total_gib() -> Optional[float]:
    """The host's RAM (MemTotal), in GiB; None when it cannot be read."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 2**20, 2)
    except (OSError, ValueError, IndexError):
        pass
    return None


#: Qwen4-35B-A3B (``qwen4exp``) runs on Strata's q4_lite shape engine, a
#: component of its own (components/shapes/q4_lite). Strata's quick launch only
#: takes the Qwen4 builds it has fingerprinted, so a GGUF of another quant mix or
#: a fine-tune (Q4_K_M, abliterated, ...) is set up the way Strata's own "use my
#: files" path does it: ``strata install`` with the files named by role, run as
#: the GGUF build of the family, which writes the 40-block trunk view and the
#: pack once (``--prepared-beside-files``: next to the model's files) and a run
#: config; the server then runs that config in the foreground.
QWEN4_ARCH = "qwen4exp"
QWEN4_FAMILY = "qwen4-35b-a3b"
QWEN4_AS_BUILD = "UD-Q4_K_XL"
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


#: Qwen4-35B-A3B's trunk. Qwen3.8-Flash-Next is ``qwen4exp`` too (48 blocks), so
#: the architecture alone does not tell them apart; the q4_lite shape is 40 blocks
#: (+ the in-file MTP block, which `nextn` counts).
QWEN4_TRUNK_BLOCKS = 40
#: Qwen4-35B-A3B's native context is 1,048,576 tokens: its GGUFs carry
#: qwen4exp.context_length = 1048576 and rope.freq_base 1e7, with no rope-scaling
#: keys. Strata 0.2.29's launch log still says "--max-context 524288 is past the
#: model's trained context of 262144 and no rope scaling is active" -- that figure
#: is Qwen3.8-Flash-Next's (same qwen4exp architecture), not this model's. Do not
#: add YaRN for Qwen4 up to 1M: it would compress positions the model was trained on.
QWEN4_NATIVE_CTX = 1048576


def is_qwen4(path: Path) -> bool:
    if not path.is_file():
        return False
    from codai.backends.gguf_mtp import read_layout
    layout = read_layout(str(path)) or {}
    if layout.get("arch") != QWEN4_ARCH:
        return False
    try:
        return int(layout.get("block_count") or 0) - int(layout.get("nextn") or 0) == QWEN4_TRUNK_BLOCKS
    except (TypeError, ValueError):
        return False


def qwen4_files(path: Path) -> dict:
    """The files of a Qwen4 GGUF by Strata's roles: shard1 (the model) and shard2
    (the one holding the PLE n-gram table). A single file is both, unless a
    ``ple.gguf`` sits beside it: the PLE table on its own, which Strata reads with
    direct I/O on every prompt token. Kept on fast storage while the whole file
    stays on a slow disk, it lets a long prompt run at GPU speed (zeiss, 2026-12-09:
    60-100 tok/s with the table on a hard disk, ~3,700 tok/s with it on NVMe)."""
    m = _SHARD.search(path.name)
    if not m:
        ple = path.with_name("ple.gguf")
        return {"shard1": path, "shard2": ple if ple.is_file() else path}
    if m.group(2) != "00002":
        raise RuntimeError(f"strata: a Qwen4 GGUF in {int(m.group(2))} shards is not a "
                           f"layout Strata reads (it takes one file, or two shards)")
    stem = path.name[:m.start()]
    files = {"shard1": path.with_name(f"{stem}-00001-of-00002.gguf"),
             "shard2": path.with_name(f"{stem}-00002-of-00002.gguf")}
    for f in files.values():
        if not f.is_file():
            raise RuntimeError(f"strata: {f} is missing")
    return files


def qwen4_label(name: str) -> str:
    """The name Strata lists the model under: the model's file or alias, without
    folders, shard suffix or extension."""
    base = Path(name or "model").name
    base = _SHARD.sub("", base)
    base = re.sub(r"\.gguf$", "", base, flags=re.I)
    return re.sub(r"[^a-z0-9.-]+", "-", base.lower()).strip("-")[:64] or "model"


def qwen4_run_config(root: Path, label: str) -> Path:
    """Where `strata install` writes the run config: its own install folder (the
    Terminal's parent). It refuses a STRATA_INSTALL_DIR that holds no installer."""
    return root / "install" / f"strata-{QWEN4_FAMILY}-custom-{label}.json"


def qwen4_needs_install(run_config: Path, ctx: int) -> bool:
    """Set up again when there is no run config yet or it was written for another context."""
    try:
        args = json.loads(run_config.read_text()).get("args") or []
    except (OSError, ValueError):
        return True
    try:
        return int(args[args.index("--max-context") + 1]) != int(ctx)
    except (ValueError, IndexError):
        return True


def qwen4_mtp_source(files: dict) -> Optional[Path]:
    """What the MTP draft layer is built from: the model's own block (shard 1 carries
    `blk.40` when its GGUF counts a nextn layer), else a sidecar `mtp-*.gguf` in the
    model's folder (Unsloth's `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`). None: neither."""
    from codai.backends.gguf_mtp import read_layout
    try:
        if int((read_layout(str(files["shard1"])) or {}).get("nextn") or 0) > 0:
            return files["shard1"]
    except (TypeError, ValueError):
        pass
    side = sorted(p for p in files["shard1"].parent.glob("mtp-*.gguf") if p.is_file())
    return side[0] if side else None


def qwen4_mtp_dir(files: dict, source: Path) -> Path:
    """Where the drafter's runtime goes: beside the model, one per source."""
    folder = files["shard1"].parent
    return folder / ("mtp-rt-blk40" if source == files["shard1"] else "mtp-rt-q8")


def qwen4_configure(run_config, kv: str = "", mtp: str = "", spec_k: int = 0) -> None:
    """Apply the model's coderai settings to the run config Strata wrote: the KV
    cache format and the MTP draft layer (run-config keys the server turns into
    `--mtp <rt> --spec K --spec-min-p 0.5` at the start). Without MTP the engine
    drafts by lookup (`--spec 2`, which its native pack needs anyway)."""
    path = Path(run_config)
    cfg = json.loads(path.read_text())
    args = list(cfg.get("args") or [])
    kv = (kv or "").strip().lower()
    if kv:
        if "--kv" in args:
            args[args.index("--kv") + 1] = kv
        else:
            args += ["--kv", kv]
    cfg["args"] = args
    if mtp:
        cfg["qwen4_mtp"] = str(mtp)
        cfg["qwen4_mtp_mode"] = "on"
        cfg["qwen4_mtp_spec"] = int(spec_k) if int(spec_k or 0) > 0 else 3
    else:
        for k in ("qwen4_mtp", "qwen4_mtp_mode", "qwen4_mtp_spec"):
            cfg.pop(k, None)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1))
    os.replace(tmp, path)


class StrataAdapter(EngineAdapter):

    # `strata launch` replaces its own previous launch, but a Qwen4 server
    # (foreground, q4_lite) and a launch know nothing of each other: switching
    # between them loaded the new model on top of the old one and ran out of
    # VRAM (zeiss, 2026-12-09, Qwen4 -> Flash-Next: cudaMalloc for the weight
    # arena failed with 244 MiB free). Each wants the whole card.
    exclusive = True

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

    def _memory(self, cfg, root: Path, state: Path, key: str, name: str):
        """The launch environment and, where one applies, the memory cgroup to start in."""
        if not use_cgroup(cfg):
            return self._env(cfg, root, state, key), None
        # The kernel holds the reserve: Strata gets the RAM available now
        # minus ram_keep_gb as a cgroup limit, its file cache included. Inside
        # it, its own headroom only has to cover its working set, and parking
        # stops at Strata's own floors (they are measured in the group).
        from codai.models import engine_cgroup
        gname = f"strata-{_slug(name)}"
        limit = cgroup_limit_gib(cfg, gname)
        if limit is None or limit < 2:
            raise RuntimeError(f"strata: only {limit} GiB would be left for it after the "
                               f"{ram_keep_gib(cfg)} GiB reserve")
        group = engine_cgroup.prepare(gname, int(limit * engine_cgroup.GiB),
                                      high_margin=engine_cgroup.high_margin_bytes(cfg, "strata"))
        keep = relaunch_keep_gib(cfg, state, ram_self_gib(cfg), avail=limit)
        env = self._env(cfg, root, state, key, keep=keep, planned=True)
        how = ("fixed by ram_cgroup_gb" if fixed_cgroup_gib(cfg)
               else f"coderai's share of the host less the {ram_keep_gib(cfg):g} GiB reserve")
        margin = engine_cgroup.high_margin_bytes(cfg, "strata") / engine_cgroup.GiB
        high = "memory.high = memory.max" if not margin else f"memory.high {margin:g} GiB below it"
        print(f"[strata] memory cgroup {group}: limit {limit:g} GiB ({how}), {high}, no swap; "
              f"Strata keeps {keep:g} GiB of it for its own working set", flush=True)
        return env, group

    @staticmethod
    def vision_on(cfg, entry: dict, model: str = "") -> bool:
        """Whether this model is launched with Strata's picture reader.

        ``vision`` "on"/"off" decide; "auto" is on when the entry names an mmproj
        that is on disk. Qwen4 (the q4_lite engine) is set up text-only."""
        raw = str(getattr(cfg, "vision", "auto") or "auto").strip().lower()
        if model and is_qwen4(Path(os.path.expanduser(model))):
            return False
        if raw in ("on", "yes", "1", "true"):
            return True
        if raw in ("off", "no", "0", "false", "none"):
            return False
        mm = str((entry or {}).get("mmproj") or "").strip()
        return bool(mm) and os.path.isfile(os.path.expanduser(mm))

    def launch(self, cfg, root: Path, *, model: str, host: str, port: int, key: str,
               ctx: Optional[int], model_name: str, entry: dict) -> Launch:
        if not model:
            raise RuntimeError("strata serves local model files and none resolved")
        path = Path(os.path.expanduser(model))
        if is_qwen4(path):
            return self._launch_qwen4(cfg, root, path=path, host=host, port=port, key=key,
                                      ctx=ctx, model_name=model_name)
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
                "--vision", "on" if self.vision_on(cfg, entry, str(path)) else "off",
                "--drafting", (cfg.drafting or "off"),
                "--api-key-env", "STRATA_LAUNCH_KEY"]
        kv = (getattr(cfg, "kv", "") or "").strip().lower()
        if kv:
            argv += ["--kv", kv]
        # A second build of a size Strata ships (an abliterated IQ3_S beside the
        # official one) needs its own name, or it reuses and rebuilds the
        # official build's packs/<size> and breaks the other model.
        label = " ".join(str(getattr(cfg, "custom_label", "") or "").split())
        if label:
            argv += ["--custom-label", label]
        env, group = self._memory(cfg, root, state, key, model_name or path.name)
        if group is None:
            argv += _park_floor_args(cfg)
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

    def _launch_qwen4(self, cfg, root: Path, *, path: Path, host: str, port: int, key: str,
                      ctx: Optional[int], model_name: str) -> Launch:
        files = qwen4_files(path)
        name = model_name or path.name
        label = qwen4_label(name)
        state = self._state(cfg, root, name)
        for sub in ("install", "state", "config"):
            (state / sub).mkdir(parents=True, exist_ok=True)
        data = Path(getattr(cfg, "data_dir", "") or (root / "Strata-data")).expanduser()
        data.mkdir(parents=True, exist_ok=True)
        ctx = int(ctx or cfg.ctx)
        run_config = qwen4_run_config(root, label)
        env, group = self._memory(cfg, root, state, key, name)
        env.pop("STRATA_INSTALL_DIR", None)
        env["STRATA_API_KEY"] = key
        term = root / "terminal"
        # The server runs on the Terminal's own CPython: coderai's PYTHONHOME would
        # point it at coderai's stdlib, and it dies before reading its config.
        serve = ["env", "-u", "PYTHONHOME", "-u", "PYTHONPATH",
                 str(term / "python" / "bin" / "python3"), str(term / "serve" / "server.py"),
                 "--engine", "strata", "--config", str(run_config), "--host", host,
                 "--port", str(port), "--parallel", str(max(1, int(cfg.parallel or 1)))]
        steps = []
        if qwen4_needs_install(run_config, ctx):
            install = [str(self._cli(root)), "install", "--family", QWEN4_FAMILY,
                       "--model", QWEN4_AS_BUILD, "--gguf-dir", str(path.parent),
                       "--gguf-file", f"shard1={files['shard1']}",
                       "--gguf-file", f"shard2={files['shard2']}",
                       "--prepared-beside-files", "--custom-label", label,
                       "--data-dir", str(data), "--mtp", "off", "--vision", "no",
                       "--context", str(ctx), "--yes", "--no-start", "--output", "human"]
            steps.append(install)
            print(f"[strata] {name}: setting up {path.name} for the q4_lite engine first "
                  f"(once; the trunk view is written beside the model's files)", flush=True)
        drafting = (getattr(cfg, "drafting", "") or "off").strip().lower()
        mtp = ""
        if drafting == "mtp":
            source = qwen4_mtp_source(files)
            if source is None:
                raise RuntimeError(
                    f"strata: drafting is mtp but {path.name} carries no MTP block and its "
                    f"folder has no mtp-*.gguf sidecar; put Unsloth's "
                    f"MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf there, or set drafting off (lookup)")
            rt = qwen4_mtp_dir(files, source)
            mtp = str(rt)
            if not (rt / "dense.bin").is_file():
                steps.append(["env", "-u", "PYTHONHOME", "-u", "PYTHONPATH",
                              str(term / "python" / "bin" / "python3"),
                              str(term / "tools" / "qwen4_mtp_rt.py"), "--gguf", str(source),
                              "--out", str(rt), "--experts", "native"])
                print(f"[strata] {name}: building the MTP draft layer from {source.name} "
                      f"(once, beside the model)", flush=True)
        elif drafting not in ("off", "lookup", "ngram", ""):
            raise RuntimeError(f"strata: drafting for Qwen4 is off (lookup) or mtp (got {drafting!r})")
        app = Path(__file__).resolve().parents[3]
        steps.append([sys.executable, "-c",
                      "import sys; sys.path.insert(0, sys.argv[1]); "
                      "from codai.api.engines.strata import qwen4_configure; "
                      "qwen4_configure(*sys.argv[2:5], int(sys.argv[5]))",
                      str(app), str(run_config), str(getattr(cfg, "kv", "") or ""), mtp,
                      str(int(getattr(cfg, "draft_tokens", 0) or 0))])
        # One process for the worker to watch: the set-up (minutes, once: the trunk
        # view is ~23 GB written beside the files), the settings, then the server.
        argv = ["sh", "-c", " && ".join(" ".join(_sh(a) for a in st) for st in steps)
                + " && exec " + " ".join(_sh(a) for a in serve)]
        try:
            (state / RUN_MARK).write_text(json.dumps({"started": time.time(), "stopped": False}))
        except OSError:
            pass
        # Foreground: the server ties its engine to itself (PR_SET_PDEATHSIG), so
        # stopping the server stops the engine.
        return Launch(argv=argv, env=env, cwd=term, detached=False, extra={"state": str(state), "qwen4": True},
                      cgroup=group)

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
