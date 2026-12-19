# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
# Licensed under the GNU GPL v3 or later; see codai/__init__.py.
"""What an external engine has to tell the managed-engine worker."""

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class Launch:
    argv: List[str]
    env: dict = field(default_factory=dict)
    cwd: Optional[Path] = None
    #: True when ``argv`` starts the server and RETURNS (Strata's launcher);
    #: the adapter then owns stopping it (:meth:`EngineAdapter.stop_argv`).
    detached: bool = False
    extra: dict = field(default_factory=dict)
    #: A memory cgroup the engine is started inside (codai/models/engine_cgroup.py).
    cgroup: Optional[Path] = None


class EngineAdapter:
    """One engine's build, launch, readiness and warm-up. Stateless."""

    health_path = "/health"

    #: One model on the card at a time: starting a model stops every other
    #: service of this engine first. Set by engines whose models each want the
    #: whole GPU and whose launches do not replace one another by themselves.
    exclusive = False

    def built(self, cfg, root: Path) -> bool:
        raise NotImplementedError

    def build(self, cfg, root: Path) -> None:
        raise NotImplementedError

    def launch(self, cfg, root: Path, *, model: str, host: str, port: int, key: str,
               ctx: Optional[int], model_name: str, entry: dict) -> Launch:
        raise NotImplementedError

    def stop_argv(self, cfg, root: Path, launch: Launch) -> Optional[List[str]]:
        return None

    def healthy(self, url: str, key: str) -> bool:
        try:
            import requests
            r = requests.get(url + self.health_path, timeout=5,
                             headers={"Authorization": f"Bearer {key}"} if key else {})
            return r.status_code == 200 and self.ready_body(r)
        except Exception:
            return False

    def ready_body(self, response) -> bool:
        return True

    def warmup(self, cfg, url: str, key: str, *, model: str, model_name: str,
               ctx: Optional[int] = None) -> Optional[str]:
        """Load the model before traffic, if the engine loads lazily. Returns the
        model id the engine expects in requests, when it is not ours. ``ctx`` is
        the window the model was launched for, for an engine that sets it at load."""
        return None


def run(argv, cwd=None, env=None, label="engine") -> None:
    """Run a build step, streaming its output, failing loudly."""
    print(f"[{label}] $ {' '.join(str(a) for a in argv)}", flush=True)
    full = os.environ.copy()
    full.update(env or {})
    proc = subprocess.run([str(a) for a in argv], cwd=str(cwd) if cwd else None, env=full)
    if proc.returncode != 0:
        raise RuntimeError(f"{label}: build step failed ({proc.returncode}): "
                           f"{' '.join(str(a) for a in argv)}")


def checkout(repo_url: str, ref: str, dest: Path, label: str) -> None:
    """``dest`` at exactly ``ref`` (a commit or tag) -- never a moving branch."""
    if not (dest / ".git").is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "init", "-q", str(dest)], label=label)
        run(["git", "-C", str(dest), "remote", "add", "origin", repo_url], label=label)
    run(["git", "-C", str(dest), "fetch", "-q", "--depth", "1", "origin", ref], label=label)
    run(["git", "-C", str(dest), "checkout", "-q", "--force", "FETCH_HEAD"], label=label)
    run(["git", "-C", str(dest), "submodule", "update", "--init", "--recursive", "--depth", "1"],
        label=label)


def packaging_script(name: str) -> Path:
    """A build script shipped with coderai -- the SAME one the pod image runs."""
    here = Path(__file__).resolve()
    for root in (here.parents[3], Path("/opt/coderai/app")):
        p = root / "packaging" / "engines" / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"packaging/engines/{name} not found")
