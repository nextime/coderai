# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
# Licensed under the GNU GPL v3 or later; see codai/__init__.py.
"""glm-flash-lite (github.com/sybil-solutions/glm-flash-lite) under coderai.

GLM-5.3-Flash on ExLlamaV3 (EXL3 3.05 bpw) with the routed experts in a packed
O_DIRECT store on NVMe, a RAM tier, a GPU expert cache and, in ``nvme`` mode,
an AVX2 CPU lane. Its ``docker/entrypoint.sh`` is the launcher the measurements
were taken with: it maps ``GLM53_MODE`` to two dozen tuning variables, checks
the GPU, the CPU flags, the store and O_DIRECT, derives the thread layout and
then ``exec``s ``glm53/serve.py``. coderai runs that same script, outside
Docker, and corrects what assumes a container:

* ``GLM53_NV_RAM_GB=auto`` sizes the RAM tier from the cgroup's
  ``memory.max`` and dies without one -- a host process or a pod with no cap
  is given a number instead;
* it binds 0.0.0.0 and has no API key -- a later ``--host`` wins in argparse,
  so it listens on loopback only, behind coderai's bearer;
* it would download 125 GB when the checkpoint is missing -- never here
  (``GLM53_MODEL_DOWNLOAD=0``): the model's path is the checkpoint.
"""

import os
from pathlib import Path
from typing import Optional

from codai.api.engines.base import EngineAdapter, Launch, packaging_script, run

#: The store name ``pack_glm53_store.py`` writes by default.
STORE_NAME = "glm53_flash_exl3_3.05bpw_experts"
MODES = ("nvme", "nvme-exact", "fast", "exact")


def _cgroup_cap_bytes() -> int:
    """The cgroup v2 memory cap of this process, 0 when there is none."""
    try:
        raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        return 0 if raw == "max" else int(raw)
    except (OSError, ValueError):
        return 0


def _available_gb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // (1024 * 1024)
    except (OSError, ValueError, IndexError):
        pass
    return 0


class GlmFlashLiteAdapter(EngineAdapter):

    def _py(self, root: Path) -> Path:
        return root / "venv" / "bin" / "python"

    def built(self, cfg, root: Path) -> bool:
        src = root / "src"
        return self._py(root).is_file() and (root / "CODERAI_BUILD.json").is_file() \
            and (src / "glm53" / "serve.py").is_file() \
            and (src / "docker" / "entrypoint.sh").is_file() \
            and (src / "build").is_dir()

    def build(self, cfg, root: Path) -> None:
        run(["sh", packaging_script("glmflashlite.sh"), root, cfg.git_ref, cfg.cuda_architectures,
             (getattr(cfg, "python", "") or "python3"), cfg.repo_url,
             getattr(cfg, "exllamav3_ref", "")], label="glmflashlite")

    def store_for(self, cfg, mdir: Path) -> Path:
        return Path(os.path.expanduser(getattr(cfg, "store_path", "") or
                                       str(mdir.parent / "store" / f"{STORE_NAME}.bin")))

    def launch(self, cfg, root: Path, *, model: str, host: str, port: int, key: str,
               ctx: Optional[int], model_name: str, entry: dict) -> Launch:
        mdir = Path(os.path.expanduser(model or ""))
        if not (mdir / "config.json").is_file():
            raise RuntimeError(f"glm-flash-lite serves an EXL3 checkpoint directory; {mdir} has no config.json")
        mode = (getattr(cfg, "mode", "") or "nvme").strip().lower()
        if mode not in MODES:
            raise RuntimeError(f"glm-flash-lite: mode must be one of {', '.join(MODES)} (got {mode!r})")
        src = root / "src"
        env = {
            "GLM53_ROOT": str(src),
            "GLM53_MODE": mode,
            "GLM53_MODEL_DIR": str(mdir),
            "GLM53_MODEL_DOWNLOAD": "0",
            "PORT": str(port),
            "SERVED_NAME": model_name or "glm-5.3-flash",
            # The engine's own entrypoint runs `python3`; the venv's comes first.
            "PATH": f"{root / 'venv' / 'bin'}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "TRITON_CACHE_DIR": str(root / "triton_cache"),
            # import the extensions the build compiled; never rebuild them here
            # (packaging/engines/coderai_prebuilt_ext.py)
            "CODERAI_PREBUILT_EXT": "1",
            "PYTHONUNBUFFERED": "1",
        }
        if mode.startswith("nvme"):
            store = self.store_for(cfg, mdir)
            if not store.is_file() or not store.with_suffix(".json").is_file():
                raise RuntimeError(
                    f"glm-flash-lite: the packed expert store {store} (+ its .json manifest) does not "
                    f"exist. Build it once (CPU only, ~117 GB, on an O_DIRECT filesystem) with "
                    f"{self._py(root)} {src}/scripts/pack_glm53_store.py pack --model {mdir} "
                    f"--out-dir {store.parent} --name {store.stem}")
            env["GLM53_NV_STORE"] = str(store)
            ram = int(getattr(cfg, "ram_gb", 0) or 0)
            if not ram and not _cgroup_cap_bytes():
                # No cap to size from: leave the margin the cap would have.
                ram = max(8, _available_gb() - 8)
            if ram:
                env["GLM53_NV_RAM_GB"] = str(ram)
        slots = int(getattr(cfg, "ec_max_slots", 0) or 0)
        if slots:
            env["GLM53_EC_MAX_SLOTS"] = str(slots)
        argv = ["bash", str(src / "docker" / "entrypoint.sh"),
                # after the entrypoint's own arguments: argparse keeps the last
                "--host", host, "-cs", str(int(ctx or cfg.ctx)),
                "--max-batch-size", str(max(1, int(cfg.parallel or 1)))]
        kv = (getattr(cfg, "kv", "") or "").strip()
        if kv:
            argv += ["-cq", kv]
        return Launch(argv=argv, env=env, cwd=src)

    def ready_body(self, response) -> bool:
        try:
            return bool((response.json() or {}).get("ok"))
        except Exception:
            return False
