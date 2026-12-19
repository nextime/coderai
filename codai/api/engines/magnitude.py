# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
# Licensed under the GNU GPL v3 or later; see codai/__init__.py.
"""Magnitude (github.com/magnitudedev/magnitude) under coderai.

``magnitude-inference serve`` from a pinned release. Its ``/health`` answers
before any model is loaded -- models are lazy, and a model's FIRST load also
tunes kernels for the card -- so the warm-up asks it to load the model
(``POST /api/v1/instances``) and only then is the engine ready. The model is
offered to it as a local folder root; Magnitude names it by its own id, which
is what requests must carry.
"""

import json
import os
import re
from pathlib import Path
from typing import Optional

from codai.api.engines.base import EngineAdapter, Launch, packaging_script, run


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text or "model").strip("-")[:64] or "model"


_HF_DRAFTER = re.compile(r"^hf:([^/\s]+/[^/\s]+)/(.+)@([0-9a-f]{40})$")


def drafter_choice(value: str, model: str) -> Optional[dict]:
    """The ``DrafterChoice`` Magnitude takes for a model's ``drafter`` setting, or
    None for ``auto``, where Magnitude chooses itself (a drafter file in the
    model's folder, a curated one, or the model's own MTP heads).

    ``none`` turns drafting off. ``hf:<owner>/<repo>/<file>@<commit>`` names a
    drafter on the Hub, pinned to a full commit (Magnitude refuses a branch).
    Anything else is a file: absolute, or relative to the model's folder, and it
    must exist -- a misspelt path would otherwise load the model with no drafter
    and only show up as a slower answer.
    """
    raw = str(value or "auto").strip()
    if raw.lower() == "auto":
        return None
    if raw.lower() == "none":
        return {"_tag": "None"}
    if raw.startswith("hf:"):
        m = _HF_DRAFTER.match(raw)
        if not m:
            raise RuntimeError(f"magnitude: drafter {raw!r} must be "
                               f"hf:<owner>/<repo>/<file>@<40-hex commit>")
        return {"_tag": "Reference", "reference": {"_tag": "HuggingFace", "repository": m.group(1),
                                                   "commit": m.group(3), "path": m.group(2)}}
    p = Path(os.path.expanduser(raw))
    if not p.is_absolute():
        base = Path(os.path.expanduser(model or ""))
        p = (base if base.is_dir() else base.parent) / p
    if not p.is_file():
        raise RuntimeError(f"magnitude: drafter file not found: {p}")
    return {"_tag": "Reference", "reference": {"_tag": "Local", "path": str(p)}}


def attach_drafter(configuration: dict, model_id: str, choice: dict) -> dict:
    """``configuration`` (Magnitude's local-models configuration) with ``model_id``
    served with ``choice``; every other model's drafter is left as it was."""
    out = dict(configuration or {})
    kept = [d for d in out.get("drafters") or [] if d.get("modelId") != model_id]
    out["drafters"] = kept + [{"modelId": model_id, "drafter": choice}]
    for key in ("roots", "added", "hidden"):
        out.setdefault(key, [])
    return out


def attach_context(configuration: dict, model_id: str, tokens: int) -> dict:
    """``configuration`` with ``model_id`` loaded at a fixed window of ``tokens``.

    Magnitude (0.3.31 on) takes the window per model in its local-models
    configuration, not as a server flag; every other model's choice is kept."""
    out = dict(configuration or {})
    kept = [c for c in out.get("contexts") or [] if c.get("modelId") != model_id]
    out["contexts"] = kept + [{"modelId": model_id,
                               "context": {"_tag": "Fixed", "tokens": int(tokens)}}]
    for key in ("roots", "added", "hidden", "drafters"):
        out.setdefault(key, [])
    return out


def memory_limits(cfg) -> Optional[dict]:
    """Magnitude's host memory limits from ``ram_max_gb`` / ``ram_reserve_gb``
    (GiB), or None when neither is set and Magnitude decides alone."""
    host = {}
    for field, key in (("ram_max_gb", "maxBytes"), ("ram_reserve_gb", "reserveBytes")):
        try:
            gb = float(getattr(cfg, field, 0) or 0)
        except (TypeError, ValueError):
            raise RuntimeError(f"magnitude: {field} must be a number of GiB")
        if gb > 0:
            host[key] = int(gb * 1024 ** 3)
    return {"host": host} if host else None


def _projector_next_to(model: str) -> bool:
    p = Path(os.path.expanduser(model or ""))
    folder = p if p.is_dir() else p.parent
    try:
        return any(f.name.lower().startswith("mmproj") and f.suffix == ".gguf"
                   for f in folder.iterdir())
    except OSError:
        return False


class MagnitudeAdapter(EngineAdapter):

    @staticmethod
    def vision_on(cfg, entry: dict, model: str = "") -> bool:
        """Magnitude binds a projector it finds in the model's folder by itself,
        so pictures are let through when one is there."""
        return _projector_next_to(model)

    def _build(self, root: Path) -> dict:
        try:
            return json.loads((root / "CODERAI_BUILD.json").read_text())
        except Exception:
            return {}

    def built(self, cfg, root: Path) -> bool:
        b = self._build(root)
        return bool(b) and b.get("sha256") == cfg.release_sha256 \
            and Path(b.get("bin", "")).is_file() and Path(b.get("installation", "")).is_file()

    def build(self, cfg, root: Path) -> None:
        run(["sh", packaging_script("magnitude.sh"), root, cfg.release_url,
             cfg.release_sha256, cfg.git_ref, cfg.release_native_build], label="magnitude")

    def launch(self, cfg, root: Path, *, model: str, host: str, port: int, key: str,
               ctx: Optional[int], model_name: str, entry: dict) -> Launch:
        path = Path(os.path.expanduser(model or ""))
        if not path.exists():
            raise RuntimeError(f"magnitude: model files not found at {path}")
        folder = path if path.is_dir() else path.parent
        b = self._build(root)
        state = root / "state" / _slug(model_name or path.name)
        state.mkdir(parents=True, exist_ok=True)
        local = state / "local-models.json"
        local.write_text(json.dumps({"roots": [{"kind": "Folder", "path": str(folder),
                                                "enabled": True}],
                                     "added": [], "hidden": [], "drafters": []}))
        store = Path(getattr(cfg, "model_store", "") or (root / "models")).expanduser()
        cache = Path(getattr(cfg, "cache_root", "") or (root / "cache")).expanduser()
        store.mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        argv = [b["bin"], "serve", "--installation", b["installation"],
                "--bind", f"{host}:{port}", "--model-store", str(store),
                "--cache-root", str(cache), "--local-models-config", str(local)]
        limits = memory_limits(cfg)
        if limits:
            mem = state / "memory-limits.json"
            mem.write_text(json.dumps(limits))
            argv += ["--memory-limits-config", str(mem)]
        # The window is not a flag: it is attached to the model in warmup().
        # LD_LIBRARY_PATH emptied, as Magnitude's own launcher does on Linux: the
        # binary finds its bundled NVRTC by rpath, and an inherited path (a pod's
        # pip CUDA stack) must not shadow it.
        return Launch(argv=argv, env={"MAGNITUDE_ICN_AUTH_TOKEN": key, "LD_LIBRARY_PATH": "",
                                      "XDG_CACHE_HOME": str(cache / "xdg")},
                      cwd=state, extra={"file": path.name})

    def ready_body(self, response) -> bool:
        try:
            body = response.json() or {}
        except Exception:
            return False
        return body.get("status") == "ok"

    def warmup(self, cfg, url: str, key: str, *, model: str, model_name: str,
               ctx: Optional[int] = None) -> Optional[str]:
        import requests
        h = {"Authorization": f"Bearer {key}"} if key else {}
        ids = []
        for _ in range(60):          # the first folder scan reads GGUF headers
            r = requests.get(url + "/v1/models", headers=h, timeout=30)
            r.raise_for_status()
            ids = [m.get("id") for m in (r.json() or {}).get("data") or [] if m.get("id")]
            if ids:
                break
            import time
            time.sleep(5)
        if not ids:
            raise RuntimeError("Magnitude found no model in the folder it was given")
        stem = re.sub(r"(-0000\d-of-\d{5})?\.gguf$", "", os.path.basename(model or "")).lower()
        pick = next((i for i in ids if stem and stem in i.lower()), None) or ids[0]
        # The drafter is attached to Magnitude's own id for the model, which it
        # derives from the files' content, so it can only be set once the scan
        # has named the model -- and must be, before the load that uses it.
        choice = drafter_choice(getattr(cfg, "drafter", "auto"), model)
        if choice is not None or ctx:
            conf = url + "/api/v1/local-models/configuration"
            r = requests.get(conf, headers=h, timeout=30)
            r.raise_for_status()
            body = r.json()
            if choice is not None:
                body = attach_drafter(body, pick, choice)
            if ctx:
                body = attach_context(body, pick, int(ctx))
            r = requests.put(conf, headers=h, json=body, timeout=60)
            if r.status_code >= 400:
                raise RuntimeError(f"configuring {pick} (drafter {getattr(cfg, 'drafter', '')!r}, "
                                   f"context {ctx}) failed: HTTP {r.status_code} {r.text[:400]}")
        r = requests.post(url + "/api/v1/instances", headers=h, json={"modelId": pick},
                          timeout=float(getattr(cfg, "ready_timeout_s", 3600) or 3600))
        if r.status_code >= 400:
            raise RuntimeError(f"loading {pick} failed: HTTP {r.status_code} {r.text[:400]}")
        return pick
