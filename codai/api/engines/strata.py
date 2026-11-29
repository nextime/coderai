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

    def _env(self, cfg, root: Path, state: Path, key: str) -> dict:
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
        keep = ram_keep_gib(cfg)
        if keep is not None:
            env["STRATA_RAM_KEEP_GIB"] = f"{keep:g}"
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
        return Launch(argv=argv, env=self._env(cfg, root, state, key), cwd=state,
                      detached=True, extra={"state": str(state)})

    def stop_argv(self, cfg, root: Path, launch: Launch) -> Optional[List[str]]:
        return [str(self._cli(root)), "launch", "--stop"]

    def ready_body(self, response) -> bool:
        try:
            body = response.json() or {}
        except Exception:
            return False
        return bool(body.get("loaded", True))
