# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Looped inference: a model that runs its middle layers more than once per token.

A looped model re-runs a block of "core" layers T times (passes) for every
token, with small trained adapter weights -- a workspace, a cross-pass mixer,
per-pass LoRA -- so each pass refines the one before. More passes are slower
and (when the adapter was trained for them) smarter. ``passes = 1`` is the
stock model exactly: the engine builds the unlooped graph and loads none of the
adapter.

Only an engine that implements it can loop, so this is capability-gated: today
the llamAmpere fork (engine key ``llamampere``). It reads the setting from its
environment at model load:

``LLAMA_LOOP_PASSES``
    Passes. Read by looped Qwen3.8 27B files (arch ``qwen35`` with
    ``qwen35.loop.*`` keys) and by a Flash-Next base with a loop adapter
    (``qwen4exp``). Bounded by the file's ``<arch>.loop.max_passes``; unset =
    the file's ``<arch>.loop.count``. NOT read by Inkling 2 Mini
    (``inkling2_loop``), whose pass count is fixed in the file.
``LLAMA_LOOP_ADAPTER``
    A looped-core adapter GGUF loaded beside an UNCHANGED ``qwen4exp`` base.
    Its ``<arch>.loop.*`` keys are merged into the base's metadata, which is
    what turns the loop on.
``LLAMA_LOOP_LSA``
    ``qwen35`` only: whether the pass slots reuse the LSA (sparse attention)
    map of the physical layer they repeat. On by default when LSA runs with a
    map, off otherwise; 1 forces it on, 0 off.
``LLAMA_LOOP_CD_OMEGA``
    ``qwen35`` only: LoopCD strength (contrastive correction between passes).
    Default: the file's value from 3 passes on, 0 below.
``LLAMA_LOOP_SPLIT_PHYS``
    Multi-GPU layer split of a looped model. Default on: split over the
    physical layers and give each repeat slot its physical layer's card (a
    pass never crosses cards). 0 = the old per-slot split.
``LLAMA_LOOP_ANCHOR_LAYER``
    ``qwen4exp`` diagnostic for the loop trainer's anchor tool: keeps layer N's
    input as a graph output. Not for serving.

Two adapter shapes ship as safetensors checkpoints (with a ``.json`` sidecar
holding ``loop_config``) and are turned into GGUF by the engine's own
converters, once, cached next to the model:

* ``qwen4exp`` (Qwen3.8 Flash-Next, Qwen4-35B-A3B): ``convert_loop_adapter_qwen4exp.py
  BASE.gguf ckpt.safetensors OUT.gguf`` writes a SMALL adapter GGUF, served
  through ``LLAMA_LOOP_ADAPTER`` next to the unchanged base;
* ``qwen35`` (Qwen3.8 27B): ``convert_loop_adapter.py BASE.gguf ckpt.safetensors
  OUT.gguf`` writes a WHOLE NEW GGUF (the base, byte for byte, plus the loop
  tensors), served INSTEAD of the base.

A model's ``loop`` block in models.json::

    "loop": {"enabled": true, "passes": 2,
             "adapter": "owner/repo/ckpt_final.safetensors",
             "lsa": "auto", "split_phys": "auto", "cd_omega": 0.15}

Absent (or ``enabled: false``) = coderai passes nothing, which leaves the
engine's own default -- for a NATIVELY looped file that is the file's own pass
count, not 1. Set ``passes: 1`` to get the stock model out of a looped file.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple


class LoopConfigError(ValueError):
    """A ``loop`` block that cannot be served as written."""


class LoopUnsupportedError(RuntimeError):
    """Looping is enabled for a model whose engine cannot loop."""


#: Engines that implement looped inference, key -> the name a human reads.
LOOP_ENGINES: Dict[str, str] = {"llamampere": "llamAmpere"}

#: Upper bound on passes accepted before the model's own limit is known. The
#: engine's slot table caps it lower for any real model (layers x passes must
#: fit LLAMA_MAX_LAYERS); this only stops a typo from reaching a load.
MAX_PASSES = 16

#: The advanced knobs, and which architectures READ each. A knob set for an
#: architecture that does not read it would be silently ignored by the engine,
#: so it is refused instead. None = every looped architecture.
KNOB_ARCHES: Dict[str, Optional[frozenset]] = {
    "lsa": frozenset({"qwen35"}),
    "cd_omega": frozenset({"qwen35"}),
    "split_phys": None,
    "anchor_layer": frozenset({"qwen4exp"}),
}

#: Architectures that read LLAMA_LOOP_PASSES. Inkling's loop is fixed in the file.
PASSES_ARCHES = frozenset({"qwen35", "qwen4exp"})

#: Base architecture -> (converter script, what it writes).
#: "overlay" = a small adapter GGUF next to the unchanged base (LLAMA_LOOP_ADAPTER);
#: "merged"  = a whole new GGUF served instead of the base.
CONVERTERS: Dict[str, Tuple[str, str]] = {
    "qwen4exp": ("convert_loop_adapter_qwen4exp.py", "overlay"),
    "qwen35": ("convert_loop_adapter.py", "merged"),
}

_ADAPTER_TYPES = ("f16", "f32")
_TRI = {"auto": None, "": None, "default": None,
        "1": True, "on": True, "true": True, "yes": True,
        "0": False, "off": False, "false": False, "no": False}
_FIELDS = ("enabled", "passes", "adapter", "adapter_type",
           "lsa", "split_phys", "cd_omega", "anchor_layer")


# ---------------------------------------------------------------------------
# the config block
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LoopSpec:
    enabled: bool = False
    passes: int = 0                 # 0 = the file's default
    adapter: str = ""
    adapter_type: str = "f16"       # converter --type
    lsa: Optional[bool] = None      # None = engine default
    split_phys: Optional[bool] = None
    cd_omega: Optional[float] = None
    anchor_layer: Optional[int] = None

    def knobs_set(self) -> Tuple[str, ...]:
        return tuple(k for k in KNOB_ARCHES if getattr(self, k) is not None)


def _as_bool(v, name) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    s = str(v).strip().lower()
    if s in _TRI and _TRI[s] is not None:
        return _TRI[s]
    raise LoopConfigError(f"loop.{name} must be true or false, not {v!r}")


def _as_tri(v, name) -> Optional[bool]:
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    s = str(v).strip().lower()
    if s in _TRI:
        return _TRI[s]
    raise LoopConfigError(f"loop.{name} must be auto, on or off, not {v!r}")


def normalise_loop_block(raw) -> dict:
    """The ``loop`` block as it is STORED: validated, defaults dropped.

    Returns ``{}`` for "no looping configured" (None, {}, or a block that says
    nothing but ``enabled: false``). Raises :class:`LoopConfigError` naming the
    field for anything that cannot be served -- an unknown key included, since a
    misspelt knob would otherwise be silently ignored.
    """
    if raw in (None, "", {}):
        return {}
    if not isinstance(raw, dict):
        raise LoopConfigError("loop must be an object")
    unknown = sorted(set(raw) - set(_FIELDS))
    if unknown:
        raise LoopConfigError(f"loop: unknown key(s) {', '.join(unknown)}; "
                              f"known: {', '.join(_FIELDS)}")
    out: dict = {}
    enabled = _as_bool(raw.get("enabled", False), "enabled")
    p = raw.get("passes")
    if p not in (None, "", 0, "0"):
        try:
            p = int(p)
        except (TypeError, ValueError):
            raise LoopConfigError(f"loop.passes must be a whole number, not {p!r}")
        if not 1 <= p <= MAX_PASSES:
            raise LoopConfigError(f"loop.passes must be 1..{MAX_PASSES}, not {p}")
        out["passes"] = p
    a = str(raw.get("adapter") or "").strip()
    if a:
        parse_adapter_ref(a)        # raises on a malformed reference
        out["adapter"] = a
    t = str(raw.get("adapter_type") or "").strip().lower()
    if t:
        if t not in _ADAPTER_TYPES:
            raise LoopConfigError(f"loop.adapter_type must be one of {_ADAPTER_TYPES}")
        if t != "f16":
            out["adapter_type"] = t
    for k in ("lsa", "split_phys"):
        v = _as_tri(raw.get(k), k)
        if v is not None:
            out[k] = v
    w = raw.get("cd_omega")
    if w not in (None, ""):
        try:
            w = float(w)
        except (TypeError, ValueError):
            raise LoopConfigError(f"loop.cd_omega must be a number, not {w!r}")
        if not 0.0 <= w <= 1.0:
            raise LoopConfigError("loop.cd_omega must be between 0 and 1")
        out["cd_omega"] = w
    al = raw.get("anchor_layer")
    if al not in (None, ""):
        try:
            al = int(al)
        except (TypeError, ValueError):
            raise LoopConfigError(f"loop.anchor_layer must be a layer index, not {al!r}")
        if al < 0:
            raise LoopConfigError("loop.anchor_layer must be >= 0")
        out["anchor_layer"] = al
    if not enabled and not out:
        return {}
    out = {"enabled": enabled, **out}
    return out


def spec_from_block(raw) -> Optional[LoopSpec]:
    """The spec to SERVE, or None when looping is not enabled."""
    blk = normalise_loop_block(raw)
    if not blk.get("enabled"):
        return None
    return LoopSpec(enabled=True, passes=int(blk.get("passes") or 0),
                    adapter=blk.get("adapter", ""),
                    adapter_type=blk.get("adapter_type", "f16"),
                    lsa=blk.get("lsa"), split_phys=blk.get("split_phys"),
                    cd_omega=blk.get("cd_omega"),
                    anchor_layer=blk.get("anchor_layer"))


def loop_signature(entry) -> str:
    """What a launch depends on, as a string: '' when looping is off.

    A running server keeps the environment it was started with, so the backend
    records this at load and a config reload compares it (see
    :func:`stale_loop_models`). An invalid block has its own signature, so
    fixing it also reloads.
    """
    raw = (entry or {}).get("loop") if isinstance(entry, dict) else None
    try:
        blk = normalise_loop_block(raw)
    except LoopConfigError as exc:
        return "invalid:" + str(exc)
    if not blk.get("enabled"):
        return ""
    return json.dumps(blk, sort_keys=True)


# ---------------------------------------------------------------------------
# where the adapter comes from
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AdapterRef:
    kind: str               # local | hf
    path: str = ""          # local
    repo: str = ""          # hf
    filename: str = ""      # hf: a file in the repo ('' = find the one checkpoint)
    revision: str = ""      # hf: branch / tag / commit ('' = main)


def parse_adapter_ref(ref: str) -> AdapterRef:
    """A local path, or a Hugging Face reference.

    HF: ``owner/repo``, ``owner/repo/path/in/repo.safetensors``, either with an
    optional ``hf://`` prefix and ``@revision`` suffix. A string is local when
    it is absolute, starts with ``~`` or ``.``, or exists on disk.
    """
    s = (ref or "").strip()
    if not s:
        raise LoopConfigError("loop.adapter is empty")
    if s.startswith(("http://", "https://")):
        raise LoopConfigError("loop.adapter: give a Hugging Face repo id "
                              "(owner/repo[/file]) or a local path, not a URL")
    is_hf = s.startswith("hf://")
    if not is_hf and (os.path.isabs(s) or s.startswith(("~", ".")) or os.path.exists(s)):
        return AdapterRef(kind="local", path=os.path.expanduser(s))
    body = s[5:] if is_hf else s
    rev = ""
    if "@" in body:
        body, rev = body.rsplit("@", 1)
        rev = rev.strip()
    parts = [p for p in body.strip("/").split("/") if p]
    if len(parts) < 2 or any(" " in p for p in parts):
        raise LoopConfigError(f"loop.adapter {ref!r} is neither an existing local "
                              "path nor a Hugging Face reference (owner/repo[/file])")
    return AdapterRef(kind="hf", repo="/".join(parts[:2]),
                      filename="/".join(parts[2:]), revision=rev)


# ---------------------------------------------------------------------------
# reading a GGUF's loop metadata
# ---------------------------------------------------------------------------

_KV_CACHE: Dict[tuple, dict] = {}
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf_kv(path: str) -> dict:
    """``general.architecture`` and every ``*.loop.*`` key of a GGUF header.

    Header only (arrays are skipped, never materialised), cached by
    (path, mtime, size). Raises ValueError for a file that is not a GGUF.
    """
    st = os.stat(path)
    ck = (os.path.realpath(path), st.st_mtime_ns, st.st_size)
    if ck in _KV_CACHE:
        return dict(_KV_CACHE[ck])
    out: dict = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = struct.unpack("<I", f.read(4))[0]
        if version < 2:
            raise ValueError(f"{path}: GGUF v{version} is not supported")
        f.read(8)
        n_kv = struct.unpack("<Q", f.read(8))[0]

        def rstr() -> bytes:
            return f.read(struct.unpack("<Q", f.read(8))[0])

        def skip(t: int) -> None:
            if t == 8:
                f.seek(struct.unpack("<Q", f.read(8))[0], 1)
            elif t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                if et in _SCALAR:
                    f.seek(n * struct.calcsize(_SCALAR[et]), 1)
                else:
                    for _ in range(n):
                        skip(et)
            elif t in _SCALAR:
                f.seek(struct.calcsize(_SCALAR[t]), 1)
            else:
                raise ValueError(f"{path}: unknown GGUF value type {t}")

        for _ in range(n_kv):
            k = rstr().decode("utf-8", "replace")
            t = struct.unpack("<I", f.read(4))[0]
            want = k == "general.architecture" or ".loop." in k
            if want and t == 8:
                out[k] = rstr().decode("utf-8", "replace")
            elif want and t in _SCALAR:
                fmt = _SCALAR[t]
                out[k] = struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            else:
                skip(t)
    _KV_CACHE[ck] = dict(out)
    return out


@dataclass
class LoopInfo:
    """What a GGUF says about looping."""
    arch: str = ""
    looped: bool = False            # carries <arch>.loop.start
    count: int = 0                  # <arch>.loop.count: default passes
    max_passes: int = 0             # <arch>.loop.max_passes (0 = not stated)

    @classmethod
    def from_kv(cls, kv: dict) -> "LoopInfo":
        arch = str(kv.get("general.architecture") or "")
        g = lambda k: kv.get(f"{arch}.loop.{k}")
        return cls(arch=arch, looped=g("start") is not None,
                   count=int(g("count") or 0), max_passes=int(g("max_passes") or 0))


def loop_info(path: str) -> LoopInfo:
    return LoopInfo.from_kv(read_gguf_kv(path))


# ---------------------------------------------------------------------------
# engine capability
# ---------------------------------------------------------------------------

def engine_supports_loop(engine: Optional[str]) -> Tuple[bool, str]:
    """``(ok, reason)`` -- whether ``engine`` can serve a looped model."""
    e = (engine or "").strip().lower()
    if e in LOOP_ENGINES:
        return True, ""
    need = " or ".join(f"'{k}' ({v})" for k, v in LOOP_ENGINES.items())
    where = {"": "the in-process llama.cpp path (llama-cpp-python)",
             "remote": "a remote endpoint (service_url)",
             "llamasrv": "stock llama.cpp's llama-server (llamasrv)"}.get(e, f"the '{e}' engine")
    return False, (f"looping runs only on the {need} engine; this model is served by "
                   f"{where}, which has no looped-inference support. Pin "
                   f"backend: \"llamampere\" (and enable that engine) or turn looping off.")


def serving_engine(model_name: str, backend_type: str = "auto") -> str:
    """Which engine a local load of ``model_name`` would use, as a key ('' = in-process)."""
    from codai.models import manager as mm
    try:
        from codai.backends.remote_openai import remote_should_handle
        if remote_should_handle(model_name):
            return "remote"
    except Exception:
        pass
    eng = mm.resolve_engine_backend(model_name)
    if eng:
        return eng
    pin = mm._pinned_backend(model_name) or mm.normalise_engine_key(backend_type)
    if pin in mm._ENGINE_BACKENDS:
        return pin
    return ""


def check_supported(model_name: str, backend_type: str = "auto") -> None:
    """Refuse a load whose model asks for looping on an engine that cannot loop.

    Called before any backend is chosen, so the refusal names the setting
    instead of surfacing later as a model that answers unlooped. Raises
    :class:`LoopConfigError` for an invalid block and
    :class:`LoopUnsupportedError` for the wrong engine.
    """
    from codai.models import manager as mm
    entry = mm._model_entry_for(model_name) or {}
    if not isinstance(entry.get("loop"), dict):
        return
    spec = spec_from_block(entry.get("loop"))
    if spec is None:
        return
    pin = mm._pinned_backend(model_name)
    if pin in LOOP_ENGINES and not mm._engine_enabled(pin):
        raise LoopUnsupportedError(
            f"{model_name}: looping is enabled and the model is pinned to "
            f"{LOOP_ENGINES[pin]}, but that engine is disabled. Enable it in "
            f"Settings ({pin}.enabled) or turn looping off.")
    ok, why = engine_supports_loop(serving_engine(model_name, backend_type))
    if not ok:
        raise LoopUnsupportedError(f"{model_name}: {why}")


# ---------------------------------------------------------------------------
# validation against the model
# ---------------------------------------------------------------------------

def validate_against(spec: LoopSpec, base: Optional[LoopInfo],
                     adapter_max: int = 0, adapter_given: bool = False) -> str:
    """Check ``spec`` against what the model (and adapter) can do.

    Returns the plan kind: "native" (the file loops by itself), "overlay" or
    "merged" (an adapter is needed, see CONVERTERS). Raises LoopConfigError
    with the reason otherwise. ``base`` None = unknown (not readable): the
    checks that need it are skipped and the engine has the last word.
    """
    if base is None:
        return "overlay" if adapter_given else "native"
    arch = base.arch
    if base.looped:
        if adapter_given:
            raise LoopConfigError(
                f"this {arch} file is already looped; it takes no loop adapter. "
                "Clear loop.adapter.")
        kind = "native"
    elif adapter_given:
        if arch not in CONVERTERS:
            raise LoopConfigError(
                f"no loop adapter format is known for a {arch or 'unknown'} model "
                f"(supported: {', '.join(sorted(CONVERTERS))})")
        kind = CONVERTERS[arch][1]
    else:
        hint = (" It needs a loop adapter: set loop.adapter."
                if arch in CONVERTERS else "")
        raise LoopConfigError(f"this {arch or 'model'} file is not a looped model.{hint}")

    if spec.passes and arch not in PASSES_ARCHES:
        fixed = f" ({base.count})" if base.count else ""
        if spec.passes != base.count:
            raise LoopConfigError(
                f"a {arch} model's pass count is fixed by the file{fixed}; the engine "
                "does not read a pass setting for it. Clear loop.passes.")
    limit = adapter_max or base.max_passes
    if spec.passes and limit and spec.passes > limit:
        raise LoopConfigError(
            f"loop.passes {spec.passes} exceeds what this "
            f"{'adapter' if adapter_max else 'model'} was trained for (max {limit})")
    for knob in spec.knobs_set():
        arches = KNOB_ARCHES[knob]
        if arches is not None and arch and arch not in arches:
            raise LoopConfigError(
                f"loop.{knob} is read only for {', '.join(sorted(arches))} models, "
                f"not {arch}; the engine would ignore it. Clear it.")
    return kind


def loop_env(spec: LoopSpec, adapter_gguf: Optional[str] = None) -> Dict[str, str]:
    """The environment the engine is launched with for ``spec``."""
    env: Dict[str, str] = {}
    if spec.passes:
        env["LLAMA_LOOP_PASSES"] = str(int(spec.passes))
    if adapter_gguf:
        env["LLAMA_LOOP_ADAPTER"] = str(adapter_gguf)
    if spec.lsa is not None:
        env["LLAMA_LOOP_LSA"] = "1" if spec.lsa else "0"
    if spec.split_phys is not None:
        env["LLAMA_LOOP_SPLIT_PHYS"] = "1" if spec.split_phys else "0"
    if spec.cd_omega is not None:
        env["LLAMA_LOOP_CD_OMEGA"] = repr(float(spec.cd_omega))
    if spec.anchor_layer is not None:
        env["LLAMA_LOOP_ANCHOR_LAYER"] = str(int(spec.anchor_layer))
    return env


# ---------------------------------------------------------------------------
# the converted-adapter cache
# ---------------------------------------------------------------------------

_SHA_CACHE: Dict[tuple, str] = {}


def file_sha256(path: str) -> str:
    """sha256 of a file's content, cached by (path, mtime, size)."""
    st = os.stat(path)
    ck = (os.path.realpath(path), st.st_mtime_ns, st.st_size)
    if ck not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        _SHA_CACHE[ck] = h.hexdigest()
    return _SHA_CACHE[ck]


def base_identity(path: str) -> str:
    """A base GGUF's identity without reading tens of GB: where, how big, when."""
    st = os.stat(path)
    return f"{os.path.realpath(path)}|{st.st_size}|{st.st_mtime_ns}"


def adapter_cache_key(base_id: str, adapter_sha: str, meta_sha: str,
                      converter_sha: str, kind: str, adapter_type: str) -> str:
    """Key of one conversion. Any input changing -- the base file, the
    checkpoint, its sidecar, the converter itself, or the output type --
    is a different file. Passes are NOT in it: the converter's pass count is
    only the file's default, and the launch always says how many it wants."""
    blob = json.dumps({"base": base_id, "adapter": adapter_sha, "meta": meta_sha,
                       "converter": converter_sha, "kind": kind,
                       "type": adapter_type, "v": 1}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def cache_dir_for(base_gguf: str) -> Path:
    """Where converted adapters for ``base_gguf`` are kept.

    Next to the model: a ``loop-adapters`` folder in the base's own directory.
    A base inside the Hugging Face hub cache is not written beside (its
    snapshot folders belong to the hub client); those go under the configured
    GGUF model directory instead. Never in the coderai config directory.
    """
    from codai.models.cache import get_hf_hub_cache_dir, get_model_cache_dir
    base_dir = Path(os.path.dirname(os.path.abspath(base_gguf)))
    hub = os.path.realpath(get_hf_hub_cache_dir())
    in_hub = os.path.realpath(str(base_dir)).startswith(hub + os.sep)
    if not in_hub and os.access(str(base_dir), os.W_OK):
        return base_dir / "loop-adapters"
    return Path(get_model_cache_dir()) / "loop-adapters"


def cached_output_path(base_gguf: str, adapter_file: str, key: str, kind: str) -> Path:
    stem = Path(base_gguf).name
    stem = stem[:-5] if stem.lower().endswith(".gguf") else stem
    astem = Path(adapter_file).stem
    tag = "looped" if kind == "merged" else "loop-adapter"
    return cache_dir_for(base_gguf) / f"{stem}.{astem}.{tag}.{key}.gguf"


# ---------------------------------------------------------------------------
# acquisition: download + convert
# ---------------------------------------------------------------------------

def _pick_checkpoint(files) -> str:
    cands = sorted(f for f in files if f.lower().endswith(".safetensors"))
    if len(cands) == 1:
        return cands[0]
    finals = [f for f in cands if "final" in os.path.basename(f).lower()]
    if len(finals) == 1:
        return finals[0]
    if not cands:
        ggufs = sorted(f for f in files if f.lower().endswith(".gguf"))
        if len(ggufs) == 1:
            return ggufs[0]
        raise LoopConfigError("no .safetensors loop checkpoint in the repository; "
                              "name the file: owner/repo/path/to/ckpt.safetensors")
    raise LoopConfigError("several checkpoints in the repository, name one: "
                          + ", ".join(cands[:8]))


def fetch_adapter(ref: AdapterRef) -> Tuple[str, Optional[str]]:
    """``(checkpoint_or_gguf, sidecar_json_or_None)`` on local disk.

    HF files go through the shared hub cache (the same one every model
    download uses), so a second load or a second model reuses them.
    """
    if ref.kind == "local":
        p = ref.path
        if os.path.isdir(p):
            p = os.path.join(p, _pick_checkpoint(os.listdir(p)))
        if not os.path.isfile(p):
            raise LoopConfigError(f"loop.adapter {ref.path} does not exist")
        side = os.path.splitext(p)[0] + ".json"
        return p, (side if os.path.isfile(side) else None)
    from huggingface_hub import hf_hub_download, list_repo_files
    from codai.models.cache import get_hf_hub_cache_dir
    cache = get_hf_hub_cache_dir()
    rev = ref.revision or None
    fname = ref.filename or _pick_checkpoint(
        list_repo_files(ref.repo, revision=rev))
    local = hf_hub_download(ref.repo, fname, revision=rev, cache_dir=cache)
    side = None
    if fname.lower().endswith(".safetensors"):
        try:
            side = hf_hub_download(ref.repo, os.path.splitext(fname)[0] + ".json",
                                   revision=rev, cache_dir=cache)
        except Exception as exc:
            raise LoopConfigError(
                f"{ref.repo}: {fname} has no {os.path.splitext(fname)[0]}.json beside "
                f"it; the converter needs the checkpoint's loop_config ({exc})")
    return local, side


def adapter_max_passes(adapter_file: str, sidecar: Optional[str]) -> int:
    """The passes an adapter was trained for, when it says so (0 = unknown)."""
    try:
        if adapter_file.lower().endswith(".gguf"):
            return loop_info(adapter_file).max_passes
        if sidecar:
            meta = json.loads(Path(sidecar).read_text())
            lc = meta.get("loop_config", meta)
            return int(lc.get("max_passes", 8))     # the converter's own default
    except Exception:
        pass
    return 0


def find_converter(script: str, engine_cfg=None) -> Path:
    """The engine's converter script, from the engine's own source tree.

    Looked for in ``CODERAI_LLAMAMPERE_SRC``, then where an image bakes them
    (``convert/`` under ``CODERAI_LLAMAMPERE_DIR``, or two levels above a
    prebuilt binary: ``/opt/coderai/llamampere/{bin/llama-server,convert/}``),
    then the engine's build tree (``<install>/src``). When none has it and
    the engine is built from a repo with auto_build on, the pinned tree is
    fetched (as a build would). The script must come from the SAME tree the
    server was built from: it encodes the tensor layout that server reads.
    """
    from codai.api import llamasrv_worker as w
    roots = []
    env_src = os.environ.get("CODERAI_LLAMAMPERE_SRC", "").strip()
    if env_src:
        roots.append(Path(env_src).expanduser())
    eng_dir = os.environ.get("CODERAI_LLAMAMPERE_DIR", "").strip()
    if eng_dir:
        roots.append(Path(eng_dir).expanduser() / "convert")
    if engine_cfg is not None:
        b = w._env_bin_for(engine_cfg)
        if b:
            bp = Path(b).expanduser().resolve()
            roots += [bp.parent.parent / "convert", bp.parent, bp.parent.parent,
                      bp.parent.parent / "src"]
        roots.append(w._install_dir(engine_cfg) / "src")
    for r in roots:
        if (r / script).is_file():
            return r / script
    if (engine_cfg is not None and getattr(engine_cfg, "auto_build", False)
            and (getattr(engine_cfg, "tree", "") or "").lower() == "repo"):
        src = w.ensure_source(engine_cfg)
        if (src / script).is_file():
            return src / script
    ref = getattr(engine_cfg, "git_ref", "") if engine_cfg is not None else ""
    raise LoopConfigError(
        f"the loop adapter converter {script} is not in the engine's source tree"
        f"{f' (git_ref {ref})' if ref else ''}. Looping needs a llamAmpere release "
        "with loop support; set llamampere.git_ref to one, or point "
        "CODERAI_LLAMAMPERE_SRC at its source tree.")


_CONVERT_LOCKS: Dict[str, threading.Lock] = {}
_CONVERT_LOCKS_GUARD = threading.Lock()


def _run_converter(cmd, out: Path, label: str, task_id: Optional[str]) -> None:
    from codai.tasks import task_registry
    tail = []
    print(f"[loop] converting: {' '.join(map(str, cmd))}", flush=True)
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            print(f"[loop] {line}", flush=True)
            tail = (tail + [line])[-6:]
            if task_id:
                task_registry.update(task_id, message=line[:200])
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed (exit {rc}): " + " | ".join(tail))


def ensure_converted(base_gguf: str, adapter_file: str, sidecar: Optional[str],
                     kind: str, adapter_type: str = "f16", engine_cfg=None,
                     model_name: str = "") -> Path:
    """The converted GGUF for (base, adapter), converting once if needed.

    Atomic and shared: the converter writes a temp file that is renamed into
    place, and a lock file serialises two processes (an engine loading, the
    admin preparing) converting the same thing. Shown on the Tasks page while
    it runs.
    """
    arch = loop_info(base_gguf).arch
    script = find_converter(CONVERTERS[arch][0], engine_cfg)
    if not sidecar:
        raise LoopConfigError(
            f"{adapter_file} has no .json sidecar beside it; the converter needs "
            "the checkpoint's loop_config")
    key = adapter_cache_key(base_identity(base_gguf), file_sha256(adapter_file),
                            file_sha256(sidecar), file_sha256(str(script)),
                            kind, adapter_type)
    out = cached_output_path(base_gguf, adapter_file, key, kind)
    if out.is_file():
        return out
    with _CONVERT_LOCKS_GUARD:
        lk = _CONVERT_LOCKS.setdefault(str(out), threading.Lock())
    with lk:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(str(out) + ".lock", "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            if out.is_file():
                return out
            from codai.tasks import task_registry
            title = f"Loop adapter for {model_name or Path(base_gguf).name}"
            tid = task_registry.register("conversion", title=title,
                                         model=model_name or base_gguf,
                                         status="running", cancellable=False,
                                         pausable=False)
            tmp = out.with_name(out.name + f".part-{os.getpid()}")
            try:
                cmd = [sys.executable, str(script), base_gguf, adapter_file, str(tmp),
                       "--meta", sidecar, "--type", adapter_type]
                t0 = time.time()
                _run_converter(cmd, tmp, script.name, tid)
                if not tmp.is_file():
                    raise RuntimeError(f"{script.name} wrote no output")
                os.replace(tmp, out)
                task_registry.finish(tid, "done",
                                     f"{out.name} in {time.time() - t0:.0f}s")
                print(f"[loop] cached {out}", flush=True)
            except BaseException as exc:
                task_registry.finish(tid, "error", str(exc)[:200])
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise
    return out


# ---------------------------------------------------------------------------
# the launch plan
# ---------------------------------------------------------------------------

@dataclass
class LoopPlan:
    model_file: str                         # what the server loads (-m)
    env: Dict[str, str] = field(default_factory=dict)
    kind: str = "native"                    # native | overlay | merged


def prepare(spec: LoopSpec, base_gguf: Optional[str], engine_cfg=None,
            model_name: str = "") -> LoopPlan:
    """Everything a looped launch needs: the file to load and the environment.

    Validates passes and knobs against the model, fetches and converts the
    adapter when one is named. Blocking (a conversion can take minutes); the
    caller is a model load, which waits for it anyway.
    """
    base_info = None
    if base_gguf and os.path.isfile(base_gguf):
        try:
            base_info = loop_info(base_gguf)
        except Exception as exc:
            print(f"[loop] {model_name}: cannot read {base_gguf}'s header ({exc}); "
                  "the engine will validate the loop settings", flush=True)
    adapter_file = sidecar = None
    adapter_max = 0
    if spec.adapter:
        adapter_file, sidecar = fetch_adapter(parse_adapter_ref(spec.adapter))
        adapter_max = adapter_max_passes(adapter_file, sidecar)
    kind = validate_against(spec, base_info, adapter_max, bool(spec.adapter))
    if not adapter_file:
        return LoopPlan(model_file=base_gguf or "", env=loop_env(spec), kind=kind)

    if adapter_file.lower().endswith(".gguf"):
        if kind == "merged":
            raise LoopConfigError(
                f"a looped {base_info.arch} model is a whole GGUF, not an adapter: "
                "point the model's path at it and clear loop.adapter")
        try:
            ainfo = loop_info(adapter_file)
        except Exception as exc:
            raise LoopConfigError(f"loop.adapter {adapter_file}: {exc}")
        if not ainfo.looped:
            raise LoopConfigError(f"{adapter_file} carries no loop metadata; "
                                  "it is not a loop adapter")
        if base_info and ainfo.arch != base_info.arch:
            raise LoopConfigError(f"the loop adapter is for {ainfo.arch}, the model "
                                  f"is {base_info.arch}")
        return LoopPlan(model_file=base_gguf or "", kind="overlay",
                        env=loop_env(spec, adapter_gguf=adapter_file))

    if not base_info:
        raise LoopConfigError("converting a loop checkpoint needs the model's "
                              "base GGUF on local disk, and none resolved")
    out = ensure_converted(base_gguf, adapter_file, sidecar, kind,
                           spec.adapter_type, engine_cfg, model_name)
    if kind == "merged":
        return LoopPlan(model_file=str(out), env=loop_env(spec), kind=kind)
    return LoopPlan(model_file=base_gguf, env=loop_env(spec, adapter_gguf=str(out)),
                    kind=kind)


# ---------------------------------------------------------------------------
# a config change reaching a running engine
# ---------------------------------------------------------------------------

def stale_loop_models(models: dict, entry_for=None) -> list:
    """Keys of loaded models whose loop setting changed since they launched.

    A running ``llama-server`` keeps the environment it started with, so a
    reload of models.json alone changes nothing for a loaded model. The backend
    records :func:`loop_signature` at load; anything recorded that no longer
    matches the entry is returned so the caller can unload it, and the next
    request loads it with the new setting.
    """
    if entry_for is None:
        from codai.models.manager import _model_entry_for as entry_for
    out = []
    for key, obj in list((models or {}).items()):
        be = getattr(obj, "backend", None)
        launched = getattr(be, "_loop_sig", None)
        if launched is None:
            continue
        name = getattr(be, "_model_id", "") or key
        if loop_signature(entry_for(name)) != launched:
            out.append(key)
    return out


def describe(entry: Optional[dict], model_name: str = "") -> dict:
    """The looping view of one model, for the admin API and the model page."""
    entry = entry or {}
    from codai.models import manager as mm
    backend = mm.normalise_engine_key(entry.get("backend") or "")
    ok, why = engine_supports_loop(backend if backend in mm._ENGINE_BACKENDS else "")
    out = {"loop": entry.get("loop") or {}, "backend": backend,
           "supported": ok, "reason": why, "engines": dict(LOOP_ENGINES)}
    if ok and not mm._engine_enabled(backend):
        out["warning"] = f"the {LOOP_ENGINES[backend]} engine is disabled in Settings"
    path = str(entry.get("path") or "")
    if path.lower().endswith(".gguf") and os.path.isfile(path):
        try:
            info = loop_info(path)
            out["model"] = {"arch": info.arch, "looped": info.looped,
                            "default_passes": info.count,
                            "max_passes": info.max_passes,
                            "adapter_format": CONVERTERS.get(info.arch, ("", ""))[1]}
        except Exception as exc:
            out["model"] = {"error": str(exc)}
    return out


def validate_for_save(raw, path: str = "", backend: str = "") -> Tuple[dict, list]:
    """``(block_to_store, warnings)`` for a ``loop`` block saved from the admin.

    Everything checkable WITHOUT a download is checked: the block itself, the
    engine (refused, not warned: a looped model on an engine that cannot loop
    would be served unlooped), and passes and knobs against the model file and
    a local adapter. What needs the network -- an HF adapter's limits -- is
    checked at load. Raises LoopConfigError / LoopUnsupportedError.
    """
    blk = normalise_loop_block(raw)
    warnings: list = []
    if not blk.get("enabled"):
        return blk, warnings
    from codai.models import manager as mm
    be = mm.normalise_engine_key(backend)
    ok, why = engine_supports_loop(be if be in mm._ENGINE_BACKENDS else "")
    if not ok:
        raise LoopUnsupportedError(why)
    if not mm._engine_enabled(be):
        warnings.append(f"looping needs the {LOOP_ENGINES[be]} engine, which is "
                        f"disabled in Settings ({be}.enabled)")
    spec = spec_from_block(blk)
    base = None
    p = os.path.expanduser(str(path or ""))
    if p.lower().endswith(".gguf") and os.path.isfile(p):
        try:
            base = loop_info(p)
        except Exception as exc:
            warnings.append(f"could not read the model's header ({exc}); "
                            "loop settings are checked at load")
    else:
        warnings.append("the model file is not on local disk yet; the pass count "
                        "is checked against it at load")
    adapter_max = 0
    if spec.adapter:
        ref = parse_adapter_ref(spec.adapter)
        if ref.kind == "local":
            afile, side = fetch_adapter(ref)
            adapter_max = adapter_max_passes(afile, side)
            if afile.lower().endswith(".safetensors") and not side:
                raise LoopConfigError(f"{afile} has no .json sidecar beside it; the "
                                      "converter needs the checkpoint's loop_config")
        else:
            warnings.append(f"the adapter is fetched from Hugging Face ({ref.repo}) "
                            "and converted on the first load; watch the Tasks page")
    if base is not None:
        validate_against(spec, base, adapter_max, bool(spec.adapter))
    return blk, warnings
