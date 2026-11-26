# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
# Licensed under the GNU GPL v3 or later; see codai/__init__.py.
"""lean-qwenflash (github.com/MaxDevv/lean-qwenflash) under coderai.

``qwen_server.py`` is the server: one request at a time, EXL3 weights plus a
packed expert store read with O_DIRECT. Three of its defaults assume the
author's desktop and are corrected here, through the environment variables it
already reads with ``setdefault``:

* memory guards that ``os._exit`` past 16 GB of VRAM (whole card) and 16 GB of
  cgroup memory (page cache included) -- on a pod, the cgroup is the whole
  container and the page cache alone passes that;
* reader threads pinned to CPUs 2-11 -- a pod may be given fewer;
* the extension arch list, which must match what was compiled.
"""

import os
import subprocess
from pathlib import Path
from typing import Optional

from codai.api.engines.base import EngineAdapter, Launch, packaging_script, run


def _torch_archs(archs: str) -> str:
    out = []
    for a in (archs or "").replace(",", ";").split(";"):
        a = a.strip()
        if len(a) >= 2 and a.isdigit():
            out.append(f"{a[:-1]}.{a[-1]}")
    return ";".join(out)


def _card_bytes() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits",
                              "-i", (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return int(float(out.splitlines()[0])) * 1024 * 1024
    except Exception:
        return 0


def _cpu_env() -> dict:
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except Exception:
        cpus = list(range(os.cpu_count() or 1))
    if len(cpus) >= 12 and all(c in cpus for c in range(12)):
        return {}            # the engine's own layout fits
    ctl = cpus[0]
    rest = cpus[1:] or cpus
    span = ",".join(str(c) for c in rest)
    return {"QWEN38_NV_CTL_CPU": str(ctl), "QWEN38_NV_READER_CPUS": span,
            "QWEN38_NV_CPU_CPUS": span, "QWEN38_NV_THREADS": str(max(1, len(rest)))}


class QwenFlashAdapter(EngineAdapter):

    def _py(self, root: Path) -> Path:
        return root / "venv" / "bin" / "python"

    def built(self, cfg, root: Path) -> bool:
        ext = root / "src" / "qwen38-flash-offload" / "build"
        return self._py(root).is_file() and (root / "CODERAI_BUILD.json").is_file() \
            and (root / "src" / "qwen_server.py").is_file() \
            and all((ext / d / f"{n}.so").is_file()
                    for d, n in (("nv", "qwen38_nv"), ("ec", "qwen38_ec"), ("nv2", "qwen38_nv2")))

    def build(self, cfg, root: Path) -> None:
        run(["sh", packaging_script("qwenflash.sh"), root, cfg.git_ref, cfg.cuda_architectures,
             (getattr(cfg, "python", "") or "python3"), cfg.repo_url], label="qwenflash")

    def launch(self, cfg, root: Path, *, model: str, host: str, port: int, key: str,
               ctx: Optional[int], model_name: str, entry: dict) -> Launch:
        mdir = Path(os.path.expanduser(model or ""))
        if not mdir.is_dir():
            raise RuntimeError(f"qwenflash serves an EXL3 checkpoint directory; {mdir} is not one")
        store = Path(os.path.expanduser(getattr(cfg, "store_path", "") or
                                        str(mdir.parent / "store" / "qwen.bin")))
        if not store.is_file():
            raise RuntimeError(
                f"qwenflash: the packed expert store {store} does not exist. Build it once with "
                f"{root}/src/qwen38-flash-offload/scripts/pack_qwen38_store.py pack "
                f"--model {mdir} --out-dir {store.parent} --name {store.stem}")
        ext = root / "src" / "qwen38-flash-offload" / "build"
        env = {
            # The extensions were compiled at build time into the place the
            # server's own prebuilt switch loads them from (see qwenflash.sh).
            "QWEN_PREBUILT_EXT": "1",
            "QWEN38_NV_BUILD": str(ext / "nv"),
            "QWEN38_EC_BUILD": str(ext / "ec"),
            "QWEN38_NV2_BUILD": str(ext / "nv2"),
            "TORCH_CUDA_ARCH_LIST": _torch_archs(cfg.cuda_architectures),
            "PYTHONUNBUFFERED": "1",
        }
        vram = int(getattr(cfg, "vram_limit_gb", 0) or 0) * 10**9 or _card_bytes()
        if vram:
            env["QWEN_VRAM_LIMIT_BYTES"] = str(vram)
        ram = int(getattr(cfg, "ram_limit_gb", 0) or 0) * 10**9
        if not ram:
            try:
                ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            except (ValueError, OSError):
                ram = 0
        if ram:
            env["QWEN_RAM_LIMIT_BYTES"] = str(ram)
        env.update(_cpu_env())
        argv = [str(self._py(root)), str(root / "src" / "qwen_server.py"),
                "--model", str(mdir), "--store", str(store),
                "--ram-gb", str(int(cfg.ram_gb or 8)),
                "--cache", str(int(ctx or cfg.ctx)), "--chunk", str(int(cfg.chunk or 24576)),
                "--host", host, "--port", str(port),
                "--served-name", model_name or "qwen3.8-flash-next"]
        return Launch(argv=argv, env=env, cwd=root / "src")

    def ready_body(self, response) -> bool:
        try:
            return bool((response.json() or {}).get("ok"))
        except Exception:
            return False
