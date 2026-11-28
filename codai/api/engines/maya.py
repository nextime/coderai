# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
# Licensed under the GNU GPL v3 or later; see codai/__init__.py.
"""Project Maya (github.com/mw00/project-maya) under coderai.

``serve/server.py --engine maya --config CFG`` is Maya's server: it starts the
``build/maya`` engine as its own child from the run config ``maya.py`` would
write, and listens only once the model is loaded. coderai writes that config
itself instead of running ``maya.py`` -- the interactive setup that would also
download a model -- with the same engine arguments the setup writes for
GLM-5.3-Flash (``--glm-pack``, ``--max-context``, ``--expert-cache auto``,
``--prefill auto``, ``--kv-streaming on``, the quant's KV format, the shipped
expert profile).

The model is Maya's GGUF shards (e.g. ``GLM-5.3-Flash-Maya-XS-IQ1_S-0000N-of-
00002.gguf``) plus a ~1 GB *pack* -- tensor index, dense weights, tokenizer --
that Maya's ``tools/iq_pack.py`` writes NEXT TO the shards (the engine finds
the GGUFs at ``<pack>/..``; the experts stay in the GGUF files, which are the
NVMe tier). It is built here once, on first launch, CPU only, and reused.
"""

import json
import os
import re
from pathlib import Path
from typing import List, Optional

from codai.api.engines.base import EngineAdapter, Launch, packaging_script, run

#: What iq_pack.py writes (maya.py PACK_FILES); a pack missing one is rebuilt.
PACK_FILES = ("index.txt", "native_experts.txt", "dense.bin", "tokenizer/vocab.json")
_SHARD = re.compile(r"-0000(\d)-of-(\d{5})\.gguf$")


def _shards(path: Path) -> List[Path]:
    """The model's GGUF shards, first first: a folder, or any one shard / single file."""
    folder = path if path.is_dir() else path.parent
    if path.is_file() and not _SHARD.search(path.name):
        return [path]
    files = sorted(p for p in folder.glob("*.gguf")
                   if not p.name.startswith(("mmproj", "GLM-5.3-Flash-vocab")) and "DFlash" not in p.name)
    firsts = [p for p in files if re.search(r"-00001-of-\d{5}\.gguf$", p.name)]
    if firsts:
        stem = firsts[0].name[: -len("-00001-of-00002.gguf")]
        return [p for p in files if p.name.startswith(stem)]
    return files


def _gpus() -> List[int]:
    """The cards to run on, as nvidia-smi numbers them: the server sets
    CUDA_VISIBLE_DEVICES from this itself, so a restriction already in the
    environment is carried over rather than renumbered."""
    raw = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
    ids = [int(x) for x in raw.split(",") if x.strip().isdigit()]
    return ids or [0]


class MayaAdapter(EngineAdapter):

    def _py(self, root: Path) -> Path:
        return root / "venv" / "bin" / "python"

    def built(self, cfg, root: Path) -> bool:
        src = root / "src"
        return self._py(root).is_file() and (root / "CODERAI_BUILD.json").is_file() \
            and (src / "build" / "maya").is_file() and (src / "serve" / "server.py").is_file()

    def build(self, cfg, root: Path) -> None:
        run(["sh", packaging_script("maya.sh"), root, cfg.git_ref, cfg.cuda_architectures,
             (getattr(cfg, "python", "") or "python3"), cfg.repo_url,
             getattr(cfg, "llama_cpp_commit", "")], label="maya",
            env={"MAYA_PORTABLE": "ON" if getattr(cfg, "portable", True) else "OFF"})

    def ensure_pack(self, root: Path, shards: List[Path]) -> Path:
        pack = shards[0].parent / "pack"
        if all((pack / f).exists() for f in PACK_FILES):
            return pack
        if not os.access(shards[0].parent, os.W_OK):
            raise RuntimeError(
                f"maya: the pack is written next to the GGUF files and {shards[0].parent} is not writable; "
                f"link the .gguf files into a writable folder and point the model there")
        src = root / "src"
        print(f"[maya] writing the pack for {shards[0].name} (about 1 GB, a few minutes, CPU only)", flush=True)
        run([self._py(root), src / "tools" / "iq_pack.py", "--gguf", shards[0], "--out", pack, "--compat-bf16"],
            cwd=src, env={"MAYA_GGUF_PY": str(src / "third_party" / "llama.cpp" / "gguf-py")}, label="maya")
        missing = [f for f in PACK_FILES if not (pack / f).exists()]
        if missing:
            raise RuntimeError(f"maya: the pack builder did not write {pack / missing[0]}")
        return pack

    def launch(self, cfg, root: Path, *, model: str, host: str, port: int, key: str,
               ctx: Optional[int], model_name: str, entry: dict) -> Launch:
        path = Path(os.path.expanduser(model or ""))
        if not path.exists():
            raise RuntimeError(f"maya: model files not found at {path}")
        shards = _shards(path)
        if not shards:
            raise RuntimeError(f"maya: no GGUF shards at {path}")
        src = root / "src"
        pack = self.ensure_pack(root, shards)
        args = ["--glm-pack", str(pack), "--max-context", str(int(ctx or cfg.ctx)),
                "--expert-cache", str(getattr(cfg, "expert_cache", "") or "auto"),
                "--prefill", "auto", "--kv-streaming", "on",
                "--parallel", str(max(1, min(8, int(cfg.parallel or 1))))]
        kv = (getattr(cfg, "kv", "") or "").strip().lower()
        if kv:
            args += ["--kv", kv]
        profile = src / "data" / "expert-profile-glm.bin"
        if getattr(cfg, "expert_profile", True) and profile.is_file():
            args += ["--expert-profile", str(profile)]
        drafter = os.path.expanduser(getattr(cfg, "dflash", "") or "")
        if drafter:
            if not Path(drafter).is_file():
                raise RuntimeError(f"maya: the DFlash2 drafter {drafter} does not exist")
            args += ["--dflash", drafter]
        state = root / "state" / re.sub(r"[^A-Za-z0-9._-]+", "-", model_name or pack.parent.name).strip("-")
        state.mkdir(parents=True, exist_ok=True)
        run_cfg = {"exe": str(src / "build" / "maya"), "args": args, "cwd": str(src),
                   "tokenizer": str(pack / "tokenizer"), "model_name": model_name or "glm-5.3-flash",
                   "gpu": _gpus(), "web_ui": False, "log": str(state / "engine.log")}
        conf = state / "maya-run.json"
        conf.write_text(json.dumps(run_cfg, indent=1))
        env = {"MAYA_API_KEY": key, "PYTHONUNBUFFERED": "1",
               "PATH": f"{root / 'venv' / 'bin'}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
        # The CUDA runtime libraries a build links against, when the image that
        # runs it does not carry that toolkit (a host build copies them here).
        lib = root / "lib"
        if lib.is_dir():
            env["LD_LIBRARY_PATH"] = ":".join(
                p for p in (str(lib), os.environ.get("LD_LIBRARY_PATH", "")) if p)
        headroom = int(getattr(cfg, "ram_headroom_gb", 0) or 0)
        if headroom:
            env["MAYA_GLM_RAM_HEADROOM_GB"] = str(headroom)
        argv = [str(self._py(root)), str(src / "serve" / "server.py"), "--engine", "maya",
                "--config", str(conf), "--host", host, "--port", str(port)]
        return Launch(argv=argv, env=env, cwd=src, extra={"state": str(state)})

    def ready_body(self, response) -> bool:
        try:
            body = response.json() or {}
        except Exception:
            return False
        return body.get("status") == "ok" and not body.get("unloaded")
