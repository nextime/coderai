"""Whether a loaded model still runs with the settings its entry now has.

An engine server (llama-server, Strata, ...) keeps the command line and
environment it was started with. A models.json reload changes nothing for a
model that is already loaded: a changed per-engine block (``strata``,
``llamampere``, ...), context, projector or loop setting was silently ignored
until the engine happened to restart. Each engine backend records
:func:`launch_signature` at load; :func:`stale_launch_models` returns the loaded
models whose entry no longer matches, so the reload can unload them and the
next request launches them with the new settings.
"""
import hashlib
import json
from typing import Optional

#: Top-level entry keys that change how an engine is launched.
LAUNCH_KEYS = ("path", "n_ctx", "mmproj", "loop", "backend", "rope_scaling")


def launch_signature(entry: Optional[dict], engine: str) -> str:
    """A stable digest of what in ``entry`` decides ``engine``'s launch."""
    entry = entry or {}
    eng = (engine or "").strip().lower()
    view = {k: entry.get(k) for k in LAUNCH_KEYS if k in entry}
    if eng and isinstance(entry.get(eng), dict):
        view["_engine_block"] = entry.get(eng)
    raw = json.dumps(view, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _route_key(entry: dict) -> str:
    return str(entry.get("alias") or entry.get("path") or entry.get("id") or "")


def stale_launch_models(models: dict, entry_for=None, *, forget_unlisted: bool = False,
                        assigned=None) -> list:
    """Keys of loaded engine models whose launch settings changed since load.

    ``forget_unlisted``: also those this engine no longer serves at all -- the
    entry was removed or disabled, or ``assigned`` (the front's assignment for
    this engine, route keys) no longer names it. Left loaded, such a model was
    forgotten by every listing, never idle-unloaded, and its engine server kept
    its VRAM (zeiss, 2026-12-13)."""
    if entry_for is None:
        from codai.models.manager import _model_entry_for as entry_for
    out = []
    for key, obj in list((models or {}).items()):
        be = getattr(obj, "backend", None)
        launched = getattr(be, "_launch_sig", None)
        if not launched:
            continue
        name = getattr(be, "_sig_name", "") or key
        engine = getattr(be, "_sig_engine", "") or ""
        try:
            entry = entry_for(name, engine=engine)
        except TypeError:
            entry = entry_for(name)
        if entry is None:
            if forget_unlisted:
                out.append(key)
            continue
        if forget_unlisted and (entry.get("enabled") is False
                                or (assigned is not None and _route_key(entry) not in assigned)):
            out.append(key)
            continue
        if launch_signature(entry, engine) != launched:
            out.append(key)
    return out
