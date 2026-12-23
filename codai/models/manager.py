# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""Model manager module - contains ModelManager, WhisperServerManager, and MultiModelManager classes."""

from typing import Optional, Dict, Any, List, Set
import os
import re
import random
import subprocess
import signal
import requests
import time
import contextlib
import threading
import gc
from collections import deque

# Import needed classes from other codai modules
from codai.models.parser import ModelParserAdapter
from codai.backends import detect_available_backends
from codai.backends.base import closing_stream
from codai.backends.cuda import NvidiaBackend
from codai.backends.vulkan import VulkanBackend
from codai.models.cache import get_cached_model_path, download_model, get_model_cache_dir, load_model
from codai.models.utils import FuzzyToolBreaker
from codai.pydantic.textrequest import ModelInfo


def get_active_ds4_config():
    """Return the active Ds4Config from the server config, or None if unavailable."""
    try:
        from codai.admin.routes import config_manager
        if config_manager is not None and config_manager.config is not None:
            return config_manager.config.ds4
    except Exception:
        pass
    return None


def get_active_colibri_config():
    """Return the active ColibriConfig from the server config, or None if unavailable."""
    try:
        from codai.admin.routes import config_manager
        if config_manager is not None and config_manager.config is not None:
            return config_manager.config.colibri
    except Exception:
        pass
    return None


def get_active_k3_config():
    """Return the active K3Config (kimi-k3-in-c) from the server config, or None."""
    try:
        from codai.admin.routes import config_manager
        if config_manager is not None and config_manager.config is not None:
            return config_manager.config.k3
    except Exception:
        pass
    return None


def get_active_ktransformers_config():
    """Return the active KtransformersConfig from the server config, or None."""
    try:
        from codai.admin.routes import config_manager
        if config_manager is not None and config_manager.config is not None:
            return config_manager.config.ktransformers
    except Exception:
        pass
    return None


def get_active_vllm_config():
    """Return the active VllmConfig from the server config, or None."""
    try:
        from codai.admin.routes import config_manager
        if config_manager is not None and config_manager.config is not None:
            return config_manager.config.vllm
    except Exception:
        pass
    return None


def get_active_llamasrv_config():
    """Return the active LlamaSrvConfig from the server config, or None."""
    try:
        from codai.admin.routes import config_manager
        if config_manager is not None and config_manager.config is not None:
            return config_manager.config.llamasrv
    except Exception:
        pass


def _get_active_engine(attr: str):
    """The active config block ``attr`` from the server config, or None."""
    try:
        from codai.admin.routes import config_manager
        if config_manager is not None and config_manager.config is not None:
            return getattr(config_manager.config, attr, None)
    except Exception:
        pass
    return None


def get_active_strata_config():
    """Return the active StrataConfig, or None."""
    return _get_active_engine("strata")


def get_active_qwenflash_config():
    """Return the active QwenFlashConfig (lean-qwenflash), or None."""
    return _get_active_engine("qwenflash")


def get_active_magnitude_config():
    """Return the active MagnitudeConfig, or None."""
    return _get_active_engine("magnitude")


def get_active_maya_config():
    """Return the active MayaConfig (Project Maya), or None."""
    return _get_active_engine("maya")


def get_active_glmflashlite_config():
    """Return the active GlmFlashLiteConfig (glm-flash-lite), or None."""
    return _get_active_engine("glmflashlite")


#: The engines driven by :mod:`codai.api.managed_engine_worker`.
MANAGED_ENGINES = ("strata", "qwenflash", "magnitude", "maya", "glmflashlite")

#: A request on a pool-less model (MultiModelManager._serving_change) stops
#: counting as busy after this long without a change: longer than any real turn
#: (a 1M-token cold read on Strata is about an hour), short enough that a request
#: that never released cannot hold a model switch for ever.
SERVING_STALE_S = 6 * 3600


def get_active_llamampere_config():
    """Return the active LlamAmpereConfig (the FORK engine), or None.

    A separate engine from ``llamasrv`` on purpose: both can serve at once, so a
    fork can be measured against stock llama.cpp on the same card instead of
    being swapped in globally and compared from memory."""
    try:
        from codai.admin.routes import config_manager
        if config_manager is not None and config_manager.config is not None:
            return config_manager.config.llamampere
    except Exception:
        pass
    return None


def get_active_runpod_config():
    """Return the active RunpodConfig from the server config, or None."""
    try:
        from codai.admin.routes import config_manager
        if config_manager is not None and config_manager.config is not None:
            return config_manager.config.runpod
    except Exception:
        pass
    return None


_GGUF_ARCH_CACHE: Dict[tuple, str] = {}


def _resolve_local_gguf(model_name: str):
    """Map a model name/alias/path/basename to a local .gguf file path, or None.

    Handles the bare ids clients use (e.g. "Foo-ds4-Q2_K" with no path/extension)
    by matching configured model entries and scanning the GGUF cache by basename.
    """
    if not model_name:
        return None
    cand = os.path.expanduser(model_name)
    if cand.lower().endswith(".gguf") and os.path.isfile(cand):
        return cand
    # The cache resolver (handles aliases / repo ids), with/without the extension.
    for nm in (model_name, model_name + ".gguf"):
        try:
            p = get_cached_model_path(nm)
            if p and str(p).lower().endswith(".gguf") and os.path.isfile(str(p)):
                return str(p)
        except Exception:
            pass
    base = os.path.basename(model_name)
    base_noext = base[:-5] if base.lower().endswith(".gguf") else base
    # Match a configured models.json entry by path / basename (with or without .gguf).
    try:
        from codai.admin.routes import config_manager as cfg_mgr
        md = getattr(cfg_mgr, "models_data", None) if cfg_mgr else None
        if isinstance(md, dict):
            for cat, lst in md.items():
                if not isinstance(lst, list):
                    continue
                for m in lst:
                    if isinstance(m, dict):
                        key = m.get("path") or m.get("id") or ""
                        _alias = m.get("alias") or ""
                    else:
                        key = m if isinstance(m, str) else ""
                        _alias = ""
                    if not key or not str(key).lower().endswith(".gguf"):
                        continue
                    kb = os.path.basename(key)
                    # Match by path / basename, OR by the entry's ALIAS — a same-file
                    # sibling config (multi-config) is addressed by its alias, which
                    # won't match the shared path/basename.
                    if (key == model_name or kb == base or kb[:-5] == base_noext
                            or (_alias and _alias == model_name)) \
                            and os.path.isfile(os.path.expanduser(key)):
                        return os.path.expanduser(key)
    except Exception:
        pass
    # Scan the GGUF cache dir for a basename match.
    try:
        cache_dir = get_model_cache_dir()
        if cache_dir and os.path.isdir(cache_dir):
            for f in os.listdir(cache_dir):
                if f.lower().endswith(".gguf") and (f == base or f[:-5] == base_noext):
                    fp = os.path.join(cache_dir, f)
                    if os.path.isfile(fp):
                        return fp
    except Exception:
        pass
    return None


def _gguf_architecture(path: str):
    """Read ``general.architecture`` from a GGUF header. Cached by (path,mtime,size)."""
    import struct
    try:
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    if key in _GGUF_ARCH_CACHE:
        return _GGUF_ARCH_CACHE[key] or None
    arch = ""
    _sz = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                _GGUF_ARCH_CACHE[key] = ""
                return None
            f.read(4); f.read(8)  # version, tensor_count
            kv_count = struct.unpack("<Q", f.read(8))[0]

            def _rs(fh):
                n = struct.unpack("<Q", fh.read(8))[0]
                return fh.read(n)

            for _ in range(kv_count):
                k = _rs(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                if vtype == 8:  # string
                    v = _rs(f)
                    if k == b"general.architecture":
                        arch = v.decode("utf-8", "ignore")
                        break
                elif vtype in _sz:
                    f.read(_sz[vtype])
                elif vtype == 9:  # array — skip its elements
                    atype = struct.unpack("<I", f.read(4))[0]
                    alen = struct.unpack("<Q", f.read(8))[0]
                    if atype == 8:
                        for _ in range(alen):
                            _rs(f)
                    elif atype in _sz:
                        f.read(_sz[atype] * alen)
                    else:
                        break  # unknown element type — stop
                else:
                    break  # unknown value type — stop
    except Exception:
        arch = ""
    _GGUF_ARCH_CACHE[key] = arch
    return arch or None


# --------------------------------------------------------------------------- #
# External managed-engine routing (ds4 / colibri / k3 / kt)
#
# Several external engines can serve overlapping model families (DeepSeek-V4 by
# ds4/colibri/kt; Kimi-K3 by colibri/k3/kt; GLM-5.2 by colibri/kt). To keep two
# engines from both "claiming" the same model, a SINGLE resolver arbitrates by a
# fixed precedence and every caller routes through it (via the thin
# ``*_should_handle`` wrappers below). Precedence:
#   1. an explicit ``backend:`` pin on the model's models.json entry — authoritative;
#   2. else an *enabled* engine whose configured ``model_id`` alias equals the name;
#   3. else name/architecture auto-detect, but ONLY when exactly one enabled engine
#      claims the name (ambiguity routes to no engine and is logged).
# --------------------------------------------------------------------------- #

# Ordered by arbitration preference for ambiguous names. New engines append here.
#: Eviction frees this much MORE than the caller asked for. Every size that
#: reaches eviction is an estimate; one landing a few hundred MB short leaves the
#: load exactly on the edge, where it is admitted, allocates, and dies on a tiny
#: buffer. Measured on 2026-10-30/31: "Tried to allocate 20.00 MiB ... 8.69 MiB
#: is free", "190.00 MiB ... 18.69 MiB free", "12.00 MiB ... 8.69 MiB free" --
#: all on loads eviction had just reported as satisfied. The cost of the margin
#: is at most one more idle model unloaded.
_EVICT_HEADROOM_FRACTION = 0.10

#: Per-model override keys for the above. The fraction is the wrong shape for
#: what the headroom actually pays for: a model's PEAK above its weights. A VAE
#: decode of a 768x1344 image asks for about 1 GB in ONE allocation whatever the
#: checkpoint weighs, and a tenth of a 7.49 GB model is 0.75 GB -- so eviction
#: reported success and the decode died on 1008 MiB with 110 MiB free (measured
#: 2026-11-01, CyberRealistic-Pony). An absolute floor expresses that; a
#: fraction cannot.
_EVICT_HEADROOM_ABS_KEY = "evict_headroom_gb"
_EVICT_HEADROOM_FRACTION_KEY = "evict_headroom_fraction"

#: How often a wait-for-idle repeats itself in the log. The wait has no
#: deadline, so it must never be silent: a hung generation has to be legible AS
#: a hung generation rather than as an eviction that stopped responding.
_WAIT_IDLE_SAY_EVERY_S = 15.0

#: The default ceiling on how long a load waits for a co-located engine to let
#: a busy model finish and release the card (``server.gpu_swap_wait_timeout_s``).
#: It is a safety net, not a scheduling budget: the front's swap gate already
#: waits for the outgoing model's answers before it lets the incoming request
#: through, so reaching it means a generation that has not ended in two hours.
#: It used to be 180 s, and what that bought was a load placed on top of a model
#: mid-answer -- an OOM for an engine that wants the whole card.
DEFAULT_SWAP_WAIT_TIMEOUT_S = 7200.0

#: Engines that run a model in a server of their own on this box's GPU. A model
#: on one of them whose VRAM footprint cannot be estimated (a Hub pattern, an
#: EXL3 directory, nothing measured yet) is treated as needing the whole card:
#: these engines size themselves to the card, so "unknown" never means "small".
LOCAL_GPU_ENGINES = ("llamasrv", "llamampere", "strata", "qwenflash",
                     "magnitude", "maya", "glmflashlite", "k3", "kt", "colibri")


_NGL_ZERO = re.compile(r"(?:^|\s)(?:-ngl|--n-gpu-layers|--gpu-layers)(?:=|\s+)0+(?:\s|$)")


def _configured_off_gpu(cfg: dict, engine: str = None) -> bool:
    """Whether a model entry keeps the model off the GPU: ``device: cpu``,
    ``n_gpu_layers: 0``, an explicit ``used_vram_gb: 0``, or an ``extra_args``
    that sets the GPU layers to 0 (``-ngl 0`` and spellings) -- in the entry
    itself or in the block of the engine that SERVES it (``engine``, else the
    entry's ``backend``). Another engine's block describes how that engine
    would run it, not this one, and is ignored."""
    if not isinstance(cfg, dict):
        return False
    raw = cfg.get("_raw_cfg") if isinstance(cfg.get("_raw_cfg"), dict) else {}
    m = {**raw, **cfg}
    engine = str(engine or m.get("backend") or "").strip().lower()
    if str(m.get("device") or "").strip().lower() == "cpu":
        return True
    if "used_vram_gb" in m and m.get("used_vram_gb") in (0, 0.0, "0"):
        return True
    try:
        if m.get("n_gpu_layers") is not None and int(m["n_gpu_layers"]) == 0:
            return True
    except (TypeError, ValueError):
        pass
    args = [m.get("extra_args")]
    blk = m.get(engine) if engine else None
    if isinstance(blk, dict):
        args.append(blk.get("extra_args"))
        try:
            if blk.get("n_gpu_layers") is not None and int(blk["n_gpu_layers"]) == 0:
                return True
        except (TypeError, ValueError):
            pass
    for a in args:
        if isinstance(a, (list, tuple)):
            a = " ".join(str(x) for x in a)
        if a and _NGL_ZERO.search(" " + str(a) + " "):
            return True
    return False


class _HeldIndex(int):
    """An instance index that also carries the holder token of the reference
    it was acquired with. It IS the int callers already use (pool indexing,
    comparisons, passing it back to release_model_instance), so no caller
    changes; release reads ``hold_token`` to drop exactly that reference's
    holder entry, even when another thread releases it."""

    def __new__(cls, value, token=None):
        obj = int.__new__(cls, value)
        obj.hold_token = token
        return obj


def _on_event_loop_thread() -> bool:
    """True when called from a thread that is running an asyncio loop -- where
    a blocking wait would stall every request and the health endpoint."""
    try:
        import asyncio as _aio
        _aio.get_running_loop()
        return True
    except RuntimeError:
        return False


class VramSwapTimeout(RuntimeError):
    """A co-located engine did not release the card within
    ``server.gpu_swap_wait_timeout_s``: a model there was still serving.

    Raised instead of loading: on a card a big engine needs whole, loading on
    top of a model mid-answer is an OOM for both, and a quiet fallback to CPU
    offload is not what the operator asked for either. The request fails with
    this message; the next one tries again."""


class ModelLeaving(RuntimeError):
    """The requested model is being evicted and cannot be handed out now.

    Retryable (503 + Retry-After): the next attempt finds it gone and loads it
    again. Raised instead of returning the instance -- a model on its way out
    must never be given to a request that holds no reference to it."""


class EvictionFailed(RuntimeError):
    """A model's server did not exit when it was evicted, even after a hard kill.

    Its VRAM is still held, so the model stays registered (and counted) rather
    than being dropped from tracking as if the card were free."""

_ENGINE_BACKENDS = ("ds4", "colibri", "k3", "kt", "vllm", "llamasrv",
                    "llamampere", "strata", "qwenflash", "magnitude", "maya",
                    "glmflashlite", "runpod")


def _engine_config(engine: str):
    """The active config object for an engine backend, or None."""
    getter = {
        "ds4": get_active_ds4_config,
        "colibri": get_active_colibri_config,
        "k3": get_active_k3_config,
        "kt": get_active_ktransformers_config,
        "vllm": get_active_vllm_config,
        "llamasrv": get_active_llamasrv_config,
        "llamampere": get_active_llamampere_config,
        "strata": get_active_strata_config,
        "qwenflash": get_active_qwenflash_config,
        "magnitude": get_active_magnitude_config,
        "maya": get_active_maya_config,
        "glmflashlite": get_active_glmflashlite_config,
        "runpod": get_active_runpod_config,
    }.get(engine)
    return getter() if getter else None


def _engine_enabled(engine: str) -> bool:
    cfg = _engine_config(engine)
    return bool(cfg is not None and getattr(cfg, "enabled", False))


def _engine_model_id(engine: str) -> str:
    cfg = _engine_config(engine)
    return (getattr(cfg, "model_id", "") or "").lower() if cfg else ""


def _names_of_entry(m: dict) -> set:
    """Everything a model entry answers to, lowercased.

    An entry whose path is a URL also answers to the file the download cache
    keeps it in, ``<sha256(url)>_<file name>`` (codai.models.cache). Once the
    weights are fetched the model is loaded -- and keyed -- by that local file,
    and without this its entry, and every setting in it (the engine block, the
    companion files, the projector), was lost: a rented pod started llAmpere
    with none of the model's arguments (Aruba, 2026-12-15)."""
    path = str(m.get("path") or m.get("id") or "")
    names = {path.lower(), os.path.basename(path.rstrip("/")).lower(),
             str(m.get("alias") or "").lower(), str(m.get("id") or "").lower()}
    if path.lower().startswith(("http://", "https://")):
        from codai.models.cache import url_cache_filename
        names.add(url_cache_filename(path).lower())
    return names


def _public_model_name(name) -> str:
    """A model name fit to show a caller: a URL is reduced to its file name."""
    n = str(name or "")
    if n.lower().startswith(("http://", "https://")):
        return n.split("?", 1)[0].split("#", 1)[0].rstrip("/").rsplit("/", 1)[-1]
    return n


def _is_hub_spec(name) -> bool:
    """Whether ``name`` is a Hub file spec, ``org/repo:PATTERN`` (a split GGUF or
    one named file). Two such specs are one model only when they are equal: the
    fuzzy name match compares last path segments, and every shard set named
    ``.../IQ3_S/*`` ends in the same ``*`` -- so a second entry for another repo,
    or for the same repo on other cards, was answered by the first one's pod."""
    import re
    n = str(name or "")
    return bool(re.fullmatch(r"[\w.-]+/[\w.-]+:.+", n)) and not n.startswith(("/", "~", "."))


def _url_as_cache_file(name) -> str:
    """A URL as the file it is downloaded to; any other name unchanged.

    A model named by URL is loaded under the URL but registered under its
    cache file, and a request can arrive as either. They are one model, so the
    already-loaded check compares them by that file. Missing it, a pod evicted
    its own running model on EVERY request and relaunched llama-server: ~95 s
    per answer for a 1 s generation (Aruba, 2026-12-15, Qwen4 on an RTX 4090)."""
    n = str(name or "")
    if n.lower().startswith(("http://", "https://")):
        from codai.models.cache import url_cache_filename
        return url_cache_filename(n)
    return n


_URL_CACHE_FILE = re.compile(r"^[0-9a-f]{64}_.+")


def _env_seed_entries() -> list:
    """The entries this process was SEEDED with, read from the environment.

    A rented pod has no models.json: its catalogue arrives in
    CODERAI_SEED_MODELS and is registered in memory, on the ConfigManager the
    admin module happens to hold. Any process (or import order) where that
    global is not that object sees an EMPTY catalogue — and then a seeded
    model has no `backend` pin, resolves to no engine, produces no placement
    candidate, and the pod answers "not served over HTTP by this install"
    about a model it is serving perfectly well over loopback.

    Reading the environment needs no global and no import order. It is the
    same list the seeder used, so the two cannot disagree.
    """
    raw = os.environ.get("CODERAI_SEED_MODELS", "").strip()
    if not raw:
        return []
    global _SEED_CACHE
    cached = globals().get("_SEED_CACHE")
    if cached is not None and cached[0] == raw:
        return cached[1]
    try:
        import json as _json
        parsed = _json.loads(raw)
        if isinstance(parsed, dict):
            parsed = [parsed]
        out = [e for e in parsed if isinstance(e, dict) and e.get("path")]
    except Exception:
        out = []
    _SEED_CACHE = (raw, out)
    return out


_SEED_CACHE = None


#: Backends that serve a model somewhere else. A model pinned to one of these
#: has no local weights to resolve, so nothing here should download, cache or
#: path-resolve it -- on ANY install, whichever section lists it.
_REMOTE_BACKENDS = ("runpod", "remote", "node", "cluster")


#: Engines that run a server binary of their own: they, not this process's
#: llama.cpp, decide which tensor formats a GGUF may use.
_OWN_BINARY_BACKENDS = ("llamasrv", "llamampere", "vllm")


def _served_by_own_binary(entry) -> bool:
    """True when the models.json entry pins an engine that reads the weights with
    its own binary (llama-server forks, the managed engines, vLLM) or elsewhere."""
    if not isinstance(entry, dict):
        return False
    names = {str(entry.get(k) or "").strip().lower() for k in ("backend", "engine")}
    return bool(names & (set(_OWN_BINARY_BACKENDS) | set(MANAGED_ENGINES) | set(_REMOTE_BACKENDS)))


def _gguf_unreadable_reason(*names):
    """``(why, path, types)`` when llama.cpp cannot read this GGUF, else None.

    Called before eviction, because a model that cannot possibly load has no
    business turning other models out of the card first. Measured on zeiss: a
    27B quant that looked perfect — right architecture, every block present, an
    mmproj beside it — stored 402 of its 866 tensors in ggml type 143, a format
    from a fork. Nothing in the metadata says so, and the failure arrived after
    the eviction, six load attempts and a full read of the weights.

    Returns '' for anything it cannot decide, which is most things: a non-GGUF
    model, a path that is not local, a header it cannot parse, or a process
    without llama_cpp (the front has no CUDA libraries, so the import fails
    there and the check simply does not run — the engine, which is where this
    is reached before a GGUF load, has it).
    """
    import os as _os
    for name in names:
        entry = _model_entry_for(name) if name else None
        # The check is against THIS process's llama.cpp. A model served by a
        # server binary of its own (a fork such as llamAmpere, Strata, vLLM...)
        # or elsewhere is read by that, not by us: zeiss 2026-12-12, llamAmpere's
        # own 24 GB Qwen4 file (352 of 911 tensors in its AI6.5NL/AmpInt+ types)
        # was refused here before the fork that reads it was ever started.
        if _served_by_own_binary(entry):
            continue
        path = (entry or {}).get('path') or (name if isinstance(name, str) else '')
        if not isinstance(path, str) or not path.lower().endswith('.gguf'):
            continue
        if not _os.path.isfile(path):
            continue
        try:
            import llama_cpp as _lc
            from codai.backends import gguf_preflight as _pf
            bound = getattr(_lc, 'GGML_TYPE_COUNT', None)
            if not bound:
                return ''
            bad = _pf.unsupported_tensor_types(path, bound)
            if bad:
                return (_pf.explain_tensor_types(path, bad, bound), path, bad)
        except Exception:
            return None
        return None
    return None


def _model_entries_for(model_name: str) -> list:
    """Every models.json entry ``model_name`` answers to, best match first.

    An exact alias or id comes before a path or file name: two entries may
    share one GGUF (the same file served by two engines, or two configs of
    it), and only the alias tells them apart."""
    if not model_name:
        return []
    name = model_name.strip().lower()
    # A URL download in the cache is named by its file alone, wherever the cache
    # is: look it up by that file name (see _names_of_entry).
    _base = os.path.basename(name)
    if _base != name and _URL_CACHE_FILE.match(_base):
        name = _base
    found = []
    try:
        from codai.admin.routes import config_manager as cfg_mgr
        md = getattr(cfg_mgr, "models_data", None) if cfg_mgr else None
        if isinstance(md, dict):
            for lst in md.values():
                if not isinstance(lst, list):
                    continue
                for m in lst:
                    if isinstance(m, dict) and name in _names_of_entry(m):
                        found.append(m)
    except Exception:
        pass
    # Last resort, and only ever non-empty on a seeded pod: see
    # _env_seed_entries(). Deliberately AFTER the catalogue, so a real entry
    # (which an operator may have edited) always wins.
    if not found:
        found = [m for m in _env_seed_entries() if name in _names_of_entry(m)]
    exact = [m for m in found if name in (str(m.get("alias") or "").lower(),
                                          str(m.get("id") or "").lower())]
    return exact + [m for m in found if m not in exact]


def _model_entry_for(model_name: str, engine: str = ""):
    """The models.json entry (dict) matching ``model_name`` by path / basename /
    alias / id, or None.

    ``engine``: the engine asking. When several entries share the name (one
    GGUF served by Strata AND by llamAmpere), the one pinned to that engine is
    the answer -- otherwise the llamAmpere server read the Strata entry and its
    settings, or was routed to Strata outright (zeiss, 2026-12-13)."""
    entries = _model_entries_for(model_name)
    if not entries:
        return None
    eng = normalise_engine_key(engine) if engine else ""
    if eng and len(entries) > 1:
        for m in entries:
            if normalise_engine_key(m.get("backend") or "") == eng:
                return m
    return entries[0]


#: Engine keys that were renamed, old spelling -> current one. A models.json is
#: written by hand and by the admin UI and then lives for years: an entry
#: pinned to an engine that has since been renamed must keep being served, or
#: the rename silently unpins it -- `resolve_engine_backend` would find no
#: engine, the model would fall back to the ordinary in-process path, and the
#: only symptom is that a model configured for one engine is quietly answered
#: by another. Both spellings resolve; nothing has to be migrated.
_ENGINE_KEY_ALIASES = {"llamasrv_fork": "llamampere",
                       "lean-qwenflash": "qwenflash", "lean_qwenflash": "qwenflash",
                       "project-maya": "maya", "project_maya": "maya",
                       "glm-flash-lite": "glmflashlite", "glm_flash_lite": "glmflashlite"}


def normalise_engine_key(key: str) -> str:
    """An engine key as it is spelled TODAY, from whatever it was spelled as."""
    k = str(key or "").strip().lower()
    return _ENGINE_KEY_ALIASES.get(k, k)


def _pinned_backend(model_name: str) -> str:
    """The explicit ``backend`` pin on the model's entry, lowercased, or ''.

    Normalised through `normalise_engine_key`, so an entry pinned to an
    engine's former name still reaches it.
    """
    entry = _model_entry_for(model_name)
    return normalise_engine_key(entry.get("backend")) if entry else ""


def _engine_id_match(engine: str, model_name: str) -> bool:
    mid = _engine_model_id(engine)
    if not mid:
        return False
    name = model_name.lower()
    return name == mid or name.split("/")[-1] == mid


def _ds4_name_claims(model_name: str) -> bool:
    """ds4's own name/architecture rule (no pin, no enabled check).

    Routing is by GGUF ARCHITECTURE, not filename: ds4 serves only genuine
    ``deepseek4`` GGUFs (its own format); mainline DeepSeek GGUFs are left to
    llama.cpp. With no local file (HF id / not downloaded), fall back to a
    conservative V4-only name marker.
    """
    path = _resolve_local_gguf(model_name)
    if path:
        return (_gguf_architecture(path) or "").lower() == "deepseek4"
    name = model_name.lower()
    return "deepseek-v4" in name or "deepseek4" in name


def _colibri_name_claims(model_name: str) -> bool:
    """colibri's own name rule (no pin, no enabled check).

    colibri's model is a *directory* container (int4/native), not a GGUF, so there
    is no architecture to sniff — match the served families by narrow name markers.

    GLM-5.2 and Kimi-K3 auto-claim by name (colibri is their only current engine here).
    DeepSeek-V4 is deliberately NOT auto-claimed: ds4 owns the ``deepseek-v4`` name by
    default, so colibri-served DeepSeek is opt-in via an explicit ``backend: colibri``
    pin (or the colibri ``model_id`` alias) — the resolver would otherwise mark a
    ds4+colibri box ambiguous and route DeepSeek nowhere.
    """
    name = model_name.lower()
    short = name.split("/")[-1]
    return ("glm-5.2" in name or "glm5.2" in name or "colibri" in short
            or "kimi-k3" in name or "kimi_k3" in name or "kimik3" in name)


def _k3_name_claims(model_name: str) -> bool:
    """kimi-k3-in-c's own name rule (no pin, no enabled check). Serves Kimi-K3, whose
    checkpoint is a directory (not a GGUF), so match by narrow Kimi-K3 name markers.
    When colibri is ALSO enabled both claim Kimi by name — the resolver then flags it
    ambiguous and a ``backend`` pin chooses the engine, which is the intended UX."""
    name = model_name.lower()
    short = name.split("/")[-1]
    return "kimi-k3" in name or "kimi_k3" in name or "kimik3" in name or "kimi-k3" in short


def _kt_name_claims(model_name: str) -> bool:
    """ktransformers serves MANY families (DeepSeek/Kimi/Qwen/GLM/MiniMax), so it must
    NEVER auto-claim by a broad name marker — it would collide with every other engine.
    It routes ONLY via an explicit ``backend: "kt"`` pin (step 1) or its configured
    ``model_id`` alias (step 2)."""
    return False


def _vllm_name_claims(model_name: str) -> bool:
    """vLLM serves any HF/GGUF model, so it must NEVER auto-claim by a broad name marker.
    Routes ONLY via an explicit ``backend: "vllm"`` pin or its configured ``model_id``."""
    return False


def _llamasrv_name_claims(model_name: str) -> bool:
    """llama-server serves any GGUF -- the very same files the in-process
    llama-cpp-python path serves -- so it must NEVER auto-claim one. If it did,
    enabling this backend would quietly move the whole local GGUF catalogue off
    the default path. Routes ONLY via an explicit ``backend: "llamasrv"`` pin or
    its configured ``model_id``."""
    return False


def _llamampere_name_claims(model_name: str) -> bool:
    """Same rule as the stock server, for the same reason: it can serve every
    GGUF, so enabling a fork must not quietly move the catalogue onto it.
    Routes ONLY via ``backend: "llamampere"`` or its configured
    ``model_id``."""
    return False


def _runpod_name_claims(model_name: str) -> bool:
    """RunPod can serve any model, so it must NEVER auto-claim by a name marker.
    Routes ONLY via an explicit ``backend: "runpod"`` pin on the model entry."""
    return False


_ENGINE_NAME_CLAIMS = {
    "ds4": _ds4_name_claims,
    "colibri": _colibri_name_claims,
    "k3": _k3_name_claims,
    "kt": _kt_name_claims,
    "vllm": _vllm_name_claims,
    "llamasrv": _llamasrv_name_claims,
    "llamampere": _llamampere_name_claims,
    # The managed MoE engines serve GGUFs (or EXL3) other engines serve too, so
    # none of them may claim a model by its name: pin-only.
    "strata": lambda _n: False,
    "qwenflash": lambda _n: False,
    "magnitude": lambda _n: False,
    "maya": lambda _n: False,
    "glmflashlite": lambda _n: False,
    "runpod": _runpod_name_claims,
}


def resolve_engine_backend(model_name: str):
    """Decide which external managed engine (if any) serves ``model_name``.

    Returns the engine key ("ds4"/"colibri"/…) or None. See the module comment
    above for the precedence rules. This is the single arbiter — the
    ``*_should_handle`` helpers are thin wrappers over it, so no two engines ever
    claim the same model.
    """
    if not model_name:
        return None

    # 1. An explicit per-model backend pin is authoritative. A pin to an engine
    #    backend routes there when enabled (else nowhere); a pin to a *non-engine*
    #    backend (vulkan/nvidia/transformers/…) means "use the normal path", so it
    #    also blocks name-marker auto-grab.
    pin = _pinned_backend(model_name)
    if pin:
        return pin if (pin in _ENGINE_BACKENDS and _engine_enabled(pin)) else None

    # 2. An enabled engine's configured model_id alias.
    for eng in _ENGINE_BACKENDS:
        if _engine_enabled(eng) and _engine_id_match(eng, model_name):
            return eng

    # 3. Name/architecture auto-detect — unambiguous only.
    claimers = [eng for eng in _ENGINE_BACKENDS
                if _engine_enabled(eng) and _ENGINE_NAME_CLAIMS[eng](model_name)]
    if len(claimers) == 1:
        return claimers[0]
    if len(claimers) > 1:
        print(f"[engine-route] {model_name!r} is claimed by multiple enabled engines "
              f"{claimers}; pin a 'backend' on the model entry to disambiguate — "
              "routing to none", flush=True)
    return None


def ds4_should_handle(model_name: str) -> bool:
    """True when ds4 is the resolved engine backend for ``model_name``."""
    return resolve_engine_backend(model_name) == "ds4"


def colibri_should_handle(model_name: str) -> bool:
    """True when colibri is the resolved engine backend for ``model_name``."""
    return resolve_engine_backend(model_name) == "colibri"


def k3_should_handle(model_name: str) -> bool:
    """True when k3 (kimi-k3-in-c) is the resolved engine backend for ``model_name``."""
    return resolve_engine_backend(model_name) == "k3"


def kt_should_handle(model_name: str) -> bool:
    """True when kt (ktransformers) is the resolved engine backend for ``model_name``."""
    return resolve_engine_backend(model_name) == "kt"


def vllm_should_handle(model_name: str) -> bool:
    """True when vllm is the resolved engine backend for ``model_name``."""
    return resolve_engine_backend(model_name) == "vllm"


def llamasrv_should_handle(model_name: str) -> bool:
    """True when llamasrv (a managed llama-server) is the resolved engine."""
    return resolve_engine_backend(model_name) == "llamasrv"


def llamampere_should_handle(model_name: str) -> bool:
    """True when the FORK llama-server is the resolved engine."""
    return resolve_engine_backend(model_name) == "llamampere"


def runpod_should_handle(model_name: str) -> bool:
    """True when runpod is the resolved engine backend for ``model_name``."""
    return resolve_engine_backend(model_name) == "runpod"


def _model_is_remote(model_name: str, config=None) -> bool:
    """True for a model served from somewhere else — RunPod, or any endpoint named
    by ``service_url``.

    From the runtime config's backend pin (or its embedded ``_raw_cfg``), else the
    resolver. Such models hold NO local weights, so the manager must never
    download/cache them or estimate local VRAM for them.
    """
    if isinstance(config, dict) and str(config.get("service_url") or "").strip():
        return True
    try:
        from codai.backends.remote_openai import remote_should_handle
        if remote_should_handle(model_name):
            return True
    except Exception:
        pass
    if isinstance(config, dict):
        b = (config.get("backend") or "").strip().lower()
        if not b:
            raw = config.get("_raw_cfg")
            if isinstance(raw, dict):
                b = (raw.get("backend") or "").strip().lower()
        # A host is a machine of yours running a capability image: like a pod,
        # it holds the weights, and nothing about the model exists here.
        if b in ("runpod", "host"):
            return True
    try:
        return resolve_engine_backend(model_name) == "runpod"
    except Exception:
        return False


#: Back-compat alias — the predicate grew past RunPod to cover any remote endpoint.
_model_is_runpod = _model_is_remote


def _trim_cpu_ram() -> None:
    """Return freed CPU heap memory to the OS (and let the kernel reclaim swap).

    Python frees evicted-model tensors, but glibc's allocator keeps the pages in
    the process arena (RSS stays high; swap is not returned).  malloc_trim(0)
    releases the top of the heap back to the OS.  No-op on non-glibc platforms.
    """
    try:
        gc.collect()
        import ctypes, ctypes.util
        _libc_name = ctypes.util.find_library('c') or 'libc.so.6'
        _libc = ctypes.CDLL(_libc_name)
        if hasattr(_libc, 'malloc_trim'):
            _libc.malloc_trim(0)
    except Exception:
        pass


def _drop_prefix_caches() -> int:
    """Release reclaimable KV prefix caches across all loaded text backends.

    The GGUF LlamaRAMCache lives in host RAM and the HF KV slots in VRAM; both are
    pure caches that can be rebuilt on demand. Dropping them is a cheap rung on the
    RAM/VRAM-pressure ladder, run before evicting whole models. Returns the number
    of backends whose cache was cleared.
    """
    n = 0
    try:
        from codai.models.manager import multi_model_manager as _mm
    except Exception:
        return 0

    def _clear(obj):
        nonlocal n
        backend = getattr(obj, 'backend', None)
        fn = getattr(backend, 'clear_prefix_cache', None)
        if callable(fn):
            try:
                fn()
                n += 1
            except Exception:
                pass

    try:
        for pool in list(getattr(_mm, 'model_pools', {}).values()):
            for inst in list(getattr(pool, 'instances', [])):
                _clear(inst)
        for obj in list(getattr(_mm, 'models', {}).values()):
            _clear(obj)
    except Exception:
        pass
    return n


def _live_context_length(manager, model_id: str):
    """Ask the backend actually serving ``model_id``, or None.

    Two shapes, because the listing is built by the MULTI manager while the
    backend lives on a per-model one: a `ModelManager` carries `.backend`
    itself, a `MultiModelManager` carries a dict of loaded sub-managers in
    `.models`. Handling only the first was the bug -- `list_models` is a method
    of the second, so the live path could never have fired.

    Matched on what the backend says it SERVES. `current_model` holds a resolved
    path rather than an id, so it alone would miss almost every time.
    """
    def _ask(owner):
        b = getattr(owner, "backend", None)
        if b is None or not hasattr(b, "context_length"):
            return None
        names = {getattr(owner, "current_model", None),
                 getattr(b, "_served_name", None),
                 getattr(b, "_model_id", None)}
        return b.context_length() if model_id in names else None

    got = _ask(manager)
    if got:
        return got
    loaded = getattr(manager, "models", None)
    if isinstance(loaded, dict):
        sub = loaded.get(model_id)
        if sub is not None:
            got = _ask(sub)
            if got:
                return got
        # The dict is keyed by the manager's own scheme ("whisper:x", a path),
        # so a direct hit is not guaranteed even when the model IS loaded.
        for sub in list(loaded.values()):
            got = _ask(sub)
            if got:
                return got
    return None


def context_window_for(manager, model_id: str, meta: Dict[str, Any]):
    """The context window to publish for ``model_id``, or None if unknown.

    Order matters. A LOADED backend that can be asked wins, because the
    configured number and the served number disagree in practice and only the
    served one is true: an operator can set a per-model ``ctx`` that never
    reaches the launch arguments (measured on one install 2026-10-13 --
    ``ctx: 18432`` configured, ``--max-model-len 32768`` actually served), and a
    client trusting the config would plan around a window the model does not
    have. Config is the fallback, and ``None`` is a legitimate answer: a client
    must read it as "unknown", never as "unlimited".

    Module level rather than a closure inside the listing, so it can be tested
    for what it prefers and what it tolerates without building a whole listing.
    """
    try:
        live = _live_context_length(manager, model_id)
        if live:
            return int(live)
    except Exception:
        pass
    # Several spellings, because several backends own this number: the entry's
    # own keys, then the per-backend blocks a pod or a server is launched from.
    if not isinstance(meta, dict):
        return None
    for src in (meta, meta.get("vllm"), meta.get("runpod"), meta.get("llamacpp")):
        if not isinstance(src, dict):
            continue
        for k in ("max_model_len", "n_ctx", "ctx", "context_length"):
            v = src.get(k)
            if isinstance(v, (list, tuple)):
                v = v[0] if v else None
            try:
                if v and int(v) > 0:
                    return int(v)
            except (TypeError, ValueError):
                continue
    return None


class ModelManager:
    """Manages the loaded model and tokenizer."""

    def __init__(self, backend=None, backend_type=None):
        self.backend = backend
        self.backend_type = backend_type
        self.tool_parser = ModelParserAdapter()
    
    def _aggressive_vram_cleanup(self, model_manager):
        """
        Aggressively cleanup VRAM when switching between different model types.
        """
        try:
            import torch
            
            # First, try to move model to CPU if it has a model attribute
            if hasattr(model_manager, 'model') and model_manager.model is not None:
                model = model_manager.model
                if hasattr(model, 'to'):
                    try:
                        model.to('cpu')
                    except:
                        pass
                del model
            
            # Also handle backend directly if it's different
            if hasattr(model_manager, 'backend') and model_manager.backend is not None:
                backend = model_manager.backend
                
                if hasattr(backend, 'model') and backend.model is not None:
                    model = backend.model
                    if hasattr(model, 'to'):
                        try:
                            model.to('cpu')
                        except:
                            pass
                    del model
                
                if hasattr(backend, 'pipeline') and backend.pipeline is not None:
                    del backend.pipeline
                
                if hasattr(backend, 'vae') and backend.vae is not None:
                    del backend.vae
                
                if hasattr(backend, 'text_encoder') and backend.text_encoder is not None:
                    del backend.text_encoder
                
                if hasattr(backend, 'tokenizer') and backend.tokenizer is not None:
                    del backend.tokenizer
            
            # Force multiple rounds of garbage collection
            for _ in range(3):
                gc.collect()
            
            # Clear PyTorch cache
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            
            # Add delay to allow Vulkan to release memory
            time.sleep(2)
            
        except Exception as e:
            print(f"Warning during aggressive VRAM cleanup: {e}")
        finally:
            # Try to cleanup the model manager itself
            try:
                if hasattr(model_manager, 'cleanup'):
                    model_manager.cleanup()
            except:
                pass
        
    def load_model(self, model_name: str, backend_type: str = "auto", **kwargs):
        """Load the model with the specified backend."""
        # Looping is read by the engine at launch and only some engines have it.
        # A model that asks for it on one that does not is refused here, by
        # name, before any backend is built -- not served unlooped.
        from codai.models.looping import check_supported as _loop_check
        _loop_check(model_name, backend_type)
        # DeepSeek V4 via ds4: when enabled, route matching models to the managed
        # ds4-server proxy instead of the in-process nvidia/vulkan backends.
        if ds4_should_handle(model_name):
            from codai.backends.ds4 import Ds4Backend
            print(f"Routing '{model_name}' to ds4 (DeepSeek V4) backend")
            self.backend_type = "ds4"
            self.backend = Ds4Backend(get_active_ds4_config())
            self.backend.load_model(model_name, **kwargs)
            self.tool_parser = ModelParserAdapter(model_name=model_name)
            return

        # Remote: a model entry carrying `service_url` is served from somewhere
        # else entirely (another coderai, a llama.cpp/vLLM/SGLang server, a
        # rented pod). This is checked FIRST because it overrides every local
        # decision — no weights, no VRAM, no engine here. It is also what makes
        # the GGUF/llama.cpp catalogue remotizable: those models load in-process,
        # so pointing the model itself at a URL is the only redirect there is.
        from codai.backends.remote_openai import remote_should_handle
        if remote_should_handle(model_name):
            from codai.backends.remote_openai import RemoteOpenAIBackend
            print(f"Routing '{model_name}' to a remote OpenAI endpoint")
            self.backend_type = "remote"
            self.backend = RemoteOpenAIBackend()
            self.backend.load_model(model_name, **kwargs)
            self.tool_parser = ModelParserAdapter(model_name=model_name)
            return

        # GLM-5.2 via colibri: when enabled, drive the managed colibri C engine
        # (in-process mux protocol) instead of the normal nvidia/vulkan backends.
        if colibri_should_handle(model_name):
            from codai.backends.colibri import ColibriBackend
            print(f"Routing '{model_name}' to colibri (GLM-5.2 / DeepSeek-V4 / Kimi-K3) backend")
            self.backend_type = "colibri"
            self.backend = ColibriBackend(get_active_colibri_config())
            self.backend.load_model(model_name, **kwargs)
            self.tool_parser = ModelParserAdapter(model_name=model_name)
            return

        # Kimi-K3 via kimi-k3-in-c: when enabled, drive the managed k3 C engine
        # (same in-process mux protocol as colibri) instead of the normal backends.
        if k3_should_handle(model_name):
            from codai.backends.k3 import K3Backend
            print(f"Routing '{model_name}' to k3 (Kimi-K3 / kimi-k3-in-c) backend")
            self.backend_type = "k3"
            self.backend = K3Backend(get_active_k3_config())
            self.backend.load_model(model_name, **kwargs)
            self.tool_parser = ModelParserAdapter(model_name=model_name)
            return

        # ktransformers via SGLang: when enabled, proxy matching models to the managed
        # SGLang subprocess (CPU+GPU heterogeneous) instead of the normal backends.
        if kt_should_handle(model_name):
            from codai.backends.ktransformers import KtransformersBackend
            print(f"Routing '{model_name}' to ktransformers (SGLang) backend")
            self.backend_type = "kt"
            self.backend = KtransformersBackend(get_active_ktransformers_config())
            self.backend.load_model(model_name, **kwargs)
            self.tool_parser = ModelParserAdapter(model_name=model_name)
            return

        # vLLM: when enabled, proxy matching models to the managed vLLM OpenAI server
        # (isolated venv, continuous batching). Pin/alias-selected only.
        if vllm_should_handle(model_name):
            from codai.backends.vllm import VllmBackend
            print(f"Routing '{model_name}' to vLLM backend")
            self.backend_type = "vllm"
            self.backend = VllmBackend(get_active_vllm_config())
            self.backend.load_model(model_name, **kwargs)
            self.tool_parser = ModelParserAdapter(model_name=model_name)
            return

        # llama.cpp's own llama-server, as a managed subprocess: the alternative
        # to the in-process llama-cpp-python path for a GGUF that wants what only
        # the server has — speculative decoding (the draft-and-verify loop is in
        # llama.cpp's common/, not in libllama) and real slots with continuous
        # batching. Pin-selected only, so the default GGUF path is untouched.
        _managed = resolve_engine_backend(model_name)
        # The caller may already KNOW the engine: an engine node loads the model
        # the front assigned it, passing that entry's `backend`. If the name it
        # holds no longer matches an entry -- the config was reloaded and the
        # model's path or alias changed under a running engine -- the pin lookup
        # above finds nothing, and this used to fall through to the generic
        # loader and fail every retry with "Unknown backend: strata" (zeiss,
        # 2026-11-27). A managed engine named by the caller is a pin too.
        _bt = normalise_engine_key(backend_type)
        if _managed is None and _bt in MANAGED_ENGINES and _engine_enabled(_bt):
            _managed = _bt
        # The caller's engine wins over a name lookup that cannot tell entries
        # apart: a GGUF served by two engines is registered under its path for
        # one of them, and the path matches both entries. An entry pinned to
        # llamampere was launched on Strata that way (zeiss, 2026-12-13).
        if _bt in _ENGINE_BACKENDS and _bt != _managed and _engine_enabled(_bt):
            if _bt in MANAGED_ENGINES or _bt in ("llamampere", "llamasrv"):
                if _managed:
                    print(f"[engine-route] {model_name!r}: the entry being loaded is "
                          f"pinned to {_bt}; not {_managed}", flush=True)
                _managed = _bt
        if _managed in MANAGED_ENGINES:
            from codai.backends.managed_engine import ManagedEngineBackend
            print(f"Routing '{model_name}' to the managed {_managed} engine")
            self.backend_type = _managed
            self.backend = ManagedEngineBackend(_engine_config(_managed))
            self.backend.load_model(model_name, **kwargs)
            self.tool_parser = ModelParserAdapter(model_name=model_name)
            return
        if _managed == "llamampere" or (_managed is None and llamampere_should_handle(model_name)):
            from codai.backends.llamasrv import LlamaSrvBackend
            print(f"Routing '{model_name}' to a managed llama-server (fork)")
            self.backend_type = "llamampere"
            self.backend = LlamaSrvBackend(get_active_llamampere_config())
            self.backend.load_model(model_name, **kwargs)
            self.tool_parser = ModelParserAdapter(model_name=model_name)
            return
        if _managed == "llamasrv" or (_managed is None and llamasrv_should_handle(model_name)):
            from codai.backends.llamasrv import LlamaSrvBackend
            print(f"Routing '{model_name}' to a managed llama-server")
            self.backend_type = "llamasrv"
            self.backend = LlamaSrvBackend(get_active_llamasrv_config())
            self.backend.load_model(model_name, **kwargs)
            self.tool_parser = ModelParserAdapter(model_name=model_name)
            return

        # RunPod: proxy matching models to a remote GPU on RunPod (serverless
        # endpoint or a managed pod pool). Uses NO local VRAM and downloads
        # nothing — the remote worker holds the weights. Pin-selected only.
        if runpod_should_handle(model_name):
            from codai.backends.runpod import RunpodBackend
            print(f"Routing '{model_name}' to RunPod (remote GPU) backend")
            self.backend_type = "runpod"
            self.backend = RunpodBackend(get_active_runpod_config())
            self.backend.load_model(model_name, **kwargs)
            self.tool_parser = ModelParserAdapter(model_name=model_name)
            return

        available = detect_available_backends()

        # Check if model is a GGUF file. The name alone isn't reliable: a gguf's
        # alias may carry only the quant suffix (e.g. '…-q4_k_m') with no literal
        # 'gguf', which would mis-route it to the HF/transformers path. Fall back
        # to resolving the alias to an actual local .gguf file.
        is_gguf = model_name.endswith('.gguf') or 'gguf' in model_name.lower()
        if not is_gguf:
            try:
                if _resolve_local_gguf(model_name):
                    is_gguf = True
            except Exception:
                pass

        # Determine backend
        if backend_type == "auto":
            if available.get('nvidia'):
                backend_type = "nvidia"
                print("Auto-detected NVIDIA backend")
            elif available.get('vulkan'):
                backend_type = "vulkan"
                print("Auto-detected Vulkan backend")
            else:
                print("Warning: No GPU backend detected.")
                backend_type = "cpu"
        
        # If GGUF file and backend is nvidia/cuda, use llama-cpp-python with CUDA backend
        original_backend = None
        if is_gguf and backend_type in ("nvidia", "cuda"):
            original_backend = backend_type
            print(f"GGUF model detected, using llama-cpp-python (original backend: {original_backend})")
            backend_type = "vulkan"
        
        self.backend_type = backend_type
        
        # Create appropriate backend
        if backend_type == "nvidia":
            if not available.get('nvidia'):
                raise RuntimeError("NVIDIA backend requested but PyTorch/CUDA not available")
            self.backend = NvidiaBackend()
        elif backend_type == "vulkan":
            if not available.get('vulkan'):
                raise RuntimeError("Vulkan backend requested but llama-cpp-python not available")
            self.backend = VulkanBackend(original_backend=original_backend)
        else:
            raise ValueError(f"Unknown backend: {backend_type}")
        
        # Load the model
        self.backend.load_model(model_name, **kwargs)
        self.tool_parser = ModelParserAdapter(model_name=model_name)
        
    def format_messages(self, messages):
        """Format messages into a prompt string."""
        if self.backend is None:
            raise RuntimeError("No model loaded")
        return self.backend.format_messages(messages)
    
    def generate(self, prompt: str, max_tokens: Optional[int] = None,
                 temperature: float = 0.7, top_p: float = 1.0,
                 stop: Optional[List[str]] = None, **kwargs):
        """Generate text non-streaming."""
        if self.backend is None:
            raise RuntimeError("No model loaded")
        return self.backend.generate(prompt, max_tokens, temperature, top_p, stop)

    
    @staticmethod
    def _passthrough_kwargs(fn, passthrough) -> dict:
        """``{"passthrough": {...}}`` if ``fn`` takes it, else {}.

        Asked of the signature rather than negotiated by TypeError, for the same
        reason as ``_logprob_kwargs``: a backend that accepts it and raises
        TypeError for its own reasons must not be called twice.
        """
        if not passthrough:
            return {}
        try:
            import inspect
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return {}
        if "passthrough" not in params and not any(
                pp.kind == pp.VAR_KEYWORD for pp in params.values()):
            return {}
        return {"passthrough": dict(passthrough)}

    @staticmethod
    def _logprob_kwargs(fn, logprobs, top_logprobs) -> dict:
        """``{"logprobs": ..., "top_logprobs": ...}`` if ``fn`` takes them, else {}.

        The kwargs below are negotiated by catching TypeError and retrying with
        less; that cannot be used here, because a backend that accepts logprobs
        and raises TypeError for its own reasons would be called twice. The
        signature is asked instead.
        """
        if not logprobs:
            return {}
        try:
            import inspect
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return {}
        if "logprobs" not in params and not any(
                pp.kind == pp.VAR_KEYWORD for pp in params.values()):
            return {}
        out = {"logprobs": bool(logprobs)}
        if top_logprobs is not None and (
                "top_logprobs" in params
                or any(pp.kind == pp.VAR_KEYWORD for pp in params.values())):
            out["top_logprobs"] = top_logprobs
        return out

    def get_last_logprobs(self):
        """The backend's per-token log-probabilities for the last call, or None.

        Only the HTTP-proxy backends can report them (the server computed them);
        a backend that does not implement it answers None, and the response
        carries ``logprobs: null`` exactly as it did before.
        """
        fn = getattr(self.backend, "get_last_logprobs", None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception:
            return None

    def get_last_finish_reason(self):
        """Why the backend's REMOTE stopped generating, or None.

        Without this the remote's own reason never reached the caller, which
        then guessed from the token budget: a stream cut off at max_tokens --
        say, inside a long tool call -- was reported as "stop", and the client
        could not tell a finished answer from a truncated one.
        """
        fn = getattr(self.backend, "get_last_finish_reason", None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception:
            return None

    def get_last_reasoning(self):
        """Reasoning the backend separated out for the last call, or None.

        Only a proxy backend has any: the remote separated the thought itself
        and sent it in its own field. A local backend answers None and the
        caller separates the thought out of the generated text as before.
        """
        fn = getattr(self.backend, "get_last_reasoning", None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception:
            return None

    def get_last_tool_calls(self):
        """Tool calls the backend reported structurally for the last call, or None.

        Only a proxy backend has any: the remote server parsed the call itself
        and left the text empty. A local backend answers None and the caller
        parses the generated text as before.
        """
        fn = getattr(self.backend, "get_last_tool_calls", None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception:
            return None

    def generate_chat(self, messages: List[Dict], max_tokens: Optional[int] = None,
                      temperature: float = 0.7, top_p: float = 1.0,
                      stop: Optional[List[str]] = None, tools: Optional[List] = None,
                      response_format: Optional[Dict] = None, enable_thinking: bool = False,
                      repeat_penalty: float = 1.0, presence_penalty: float = 0.0,
                      frequency_penalty: float = 0.0, logprobs: Optional[bool] = None,
                      top_logprobs: Optional[int] = None,
                      passthrough: Optional[Dict] = None):
        """Generate chat completion non-streaming.

        Forwards client repetition controls to the backend (defaults are no-ops).
        ``logprobs`` is forwarded only to a backend whose signature accepts it, and
        read back afterwards with :meth:`get_last_logprobs`."""
        if self.backend is None:
            raise RuntimeError("No model loaded")
        _pen = dict(repeat_penalty=repeat_penalty, presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty)
        # Use generate_chat if available (Vulkan backend), otherwise format and use generate
        if hasattr(self.backend, 'generate_chat'):
            _lp = self._logprob_kwargs(self.backend.generate_chat, logprobs, top_logprobs)
            # Tried FIRST and dropped first: an unknown field is the caller's
            # business with the upstream server, never a reason to fail the
            # request on a backend that cannot carry it.
            _pt = self._passthrough_kwargs(self.backend.generate_chat, passthrough)
            # `_lp` and `_pt` are already SIGNATURE-gated, so they are empty for a
            # backend that cannot take them and never raise TypeError. Only
            # enable_thinking and the penalties are negotiated by TypeError, so
            # only those are peeled off here.
            #
            # They used to be peeled off TOGETHER with the passthrough: every
            # variant carrying `_pt` also carried `enable_thinking`, which a
            # proxy backend does not accept, so the first variants raised
            # TypeError and the ones that survived had dropped the passthrough.
            # A caller's `chat_template_kwargs` therefore never reached a pod --
            # which is how `enable_thinking: false` came back still thinking.
            _safe = dict(**_lp, **_pt)
            for _extra in (dict(enable_thinking=enable_thinking, **_pen, **_safe),
                           dict(enable_thinking=enable_thinking, **_safe),
                           dict(**_pen, **_safe),
                           dict(**_safe), {}):
                try:
                    return self.backend.generate_chat(messages, max_tokens, temperature, top_p,
                                                      stop, tools, response_format, **_extra)
                except TypeError:
                    continue
        else:
            # Fallback for NVIDIA backend
            from codai.pydantic.textrequest import ChatMessage
            prompt = self.format_messages([ChatMessage(**m) for m in messages])
            try:
                return self.backend.generate(prompt, max_tokens, temperature, top_p, stop, **_pen)
            except TypeError:
                return self.backend.generate(prompt, max_tokens, temperature, top_p, stop)
    
    async def generate_stream(self, prompt: str, max_tokens: Optional[int] = None,
                              temperature: float = 0.7, top_p: float = 1.0,
                              stop: Optional[List[str]] = None):
        """Generate text in streaming fashion."""
        if self.backend is None:
            raise RuntimeError("No model loaded")
        async with closing_stream(self.backend.generate_stream(
                prompt, max_tokens, temperature, top_p, stop)) as chunks:
            async for chunk in chunks:
                yield chunk
    
    async def generate_chat_stream(self, messages: List[Dict], max_tokens: Optional[int] = None,
                                    temperature: float = 0.7, top_p: float = 1.0,
                                    stop: Optional[List[str]] = None, tools: Optional[List] = None,
                                    response_format: Optional[Dict] = None, enable_thinking: bool = False,
                                    repeat_penalty: float = 1.0, presence_penalty: float = 0.0,
                                    frequency_penalty: float = 0.0, logprobs: Optional[bool] = None,
                                    top_logprobs: Optional[int] = None,
                                    passthrough: Optional[Dict] = None):
        """Generate chat completion streaming.

        Client-supplied repetition controls (repeat/presence/frequency penalty) are
        forwarded to the backend so a caller like Kilo can damp runaway loops via its
        own per-model settings. Defaults are no-ops, so unset clients are unaffected."""
        if self.backend is None:
            raise RuntimeError("No model loaded")
        _pen = dict(repeat_penalty=repeat_penalty, presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty)
        # Use generate_chat_stream if available (Vulkan backend), otherwise format and use generate_stream
        if hasattr(self.backend, 'generate_chat_stream'):
            # Try richest signature first, then progressively drop kwargs the backend
            # doesn't accept (older signatures) so we never hard-fail on plumbing.
            _lp = self._logprob_kwargs(self.backend.generate_chat_stream, logprobs, top_logprobs)
            _pt = self._passthrough_kwargs(self.backend.generate_chat_stream, passthrough)
            # `_lp` and `_pt` are already SIGNATURE-gated, so they are empty for a
            # backend that cannot take them and never raise TypeError. Only
            # enable_thinking and the penalties are negotiated by TypeError, so
            # only those are peeled off here.
            #
            # They used to be peeled off TOGETHER with the passthrough: every
            # variant carrying `_pt` also carried `enable_thinking`, which a
            # proxy backend does not accept, so the first variants raised
            # TypeError and the ones that survived had dropped the passthrough.
            # A caller's `chat_template_kwargs` therefore never reached a pod --
            # which is how `enable_thinking: false` came back still thinking.
            _safe = dict(**_lp, **_pt)
            for _extra in (dict(enable_thinking=enable_thinking, **_pen, **_safe),
                           dict(enable_thinking=enable_thinking, **_safe),
                           dict(**_pen, **_safe),
                           dict(**_safe), {}):
                try:
                    _gen = self.backend.generate_chat_stream(
                        messages, max_tokens, temperature, top_p, stop, tools,
                        response_format, **_extra)
                    break
                except TypeError:
                    continue
            async with closing_stream(_gen):
                async for chunk in _gen:
                    yield chunk
        else:
            # Fallback for NVIDIA backend
            from codai.pydantic.textrequest import ChatMessage
            prompt = self.format_messages([ChatMessage(**m) for m in messages])
            try:
                _gen = self.backend.generate_stream(prompt, max_tokens, temperature, top_p, stop, **_pen)
            except TypeError:
                _gen = self.backend.generate_stream(prompt, max_tokens, temperature, top_p, stop)
            async with closing_stream(_gen):
                async for chunk in _gen:
                    yield chunk
    
    @property
    def model_name(self) -> str:
        if self.backend is None:
            return "unknown"
        return self.backend.get_model_name()
    
    @property
    def model(self):
        if self.backend is None:
            return None
        return self.backend
    
    @property
    def tokenizer(self):
        # Only NVIDIA backend has a tokenizer
        if isinstance(self.backend, NvidiaBackend):
            return self.backend.tokenizer
        return None
    
    def get_context_size(self) -> int:
        """Get the model's context window size."""
        if self.backend is not None:
            return self.backend.get_context_size()
        return 2048  # Default fallback

    def get_last_usage(self) -> dict:
        """Return usage info (including cached_tokens) from the most recent call."""
        if self.backend is not None and hasattr(self.backend, 'get_last_usage'):
            return self.backend.get_last_usage()
        return {}
    
    def cleanup(self):
        if self.backend is not None:
            # A backend whose server would not exit raises EvictionFailed; the
            # backend is kept then (it still owns a live process).
            self.backend.cleanup()
            self.backend = None


class WhisperServerManager:
    """Manages whisper-server subprocess for audio transcription."""
    
    def __init__(self, server_path: str = None, port: int = 8744):
        self.server_path = server_path
        self.port = port
        self.process = None
        self.current_model = None
        self.base_url = f"http://127.0.0.1:{port}"
        self.lock = threading.Lock()
        self._active_requests = 0
        
        # Check if port is available
        if not self._is_port_available(port):
            for new_port in range(port + 1, port + 100):
                if self._is_port_available(new_port):
                    self.port = new_port
                    self.base_url = f"http://127.0.0.1:{new_port}"
                    print(f"Port {port} in use, using port {new_port} instead")
                    break
    
    def _is_port_available(self, port: int) -> bool:
        """Check if a port is available."""
        import socket
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('127.0.0.1', port))
                return True
        except OSError:
            return False
    
    def is_running(self) -> bool:
        """Check if whisper-server is running."""
        if self.process is None:
            return False
        return self.process.poll() is None
    
    # Where the whisper.cpp runtime libs ship in the image.
    _WHISPER_LIB_DIR = "/opt/coderai/local-libs"

    def _whisper_workdir(self):
        """A writable working directory for the whisper-server subprocess.

        whisper.cpp's ``--convert`` shells out to ffmpeg and writes its temp files
        relative to the process CWD. The engine runs in /opt/coderai/app (read-only),
        so conversion fails with "FFmpeg conversion failed." unless we give the
        subprocess a writable cwd."""
        import tempfile
        candidates = [
            os.environ.get("CODERAI_TMP"),
            "/cache/coderai-tmp",
            tempfile.gettempdir(),
        ]
        for base in candidates:
            if not base:
                continue
            d = os.path.join(base, "coderai-whisper-work")
            try:
                os.makedirs(d, exist_ok=True)
                probe = os.path.join(d, ".wtest")
                with open(probe, "w"):
                    pass
                os.remove(probe)
                return d
            except OSError:
                continue
        return None

    def _whisper_lib_env(self) -> dict:
        """Return an environment for the whisper-server subprocess with its runtime
        libs on LD_LIBRARY_PATH, and the libwhisper soname symlink ensured.

        The binary's RUNPATH points only at the (absent) build-machine dirs, so it
        needs LD_LIBRARY_PATH to find libwhisper.so.1 and its ggml libs; and the
        image ships libwhisper.so.1.8.3 without the libwhisper.so.1 soname symlink
        the loader asks for. Without both, launch fails instantly."""
        import glob
        import tempfile
        env = os.environ.copy()
        lib_dirs = []
        libd = self._WHISPER_LIB_DIR
        if os.path.isdir(libd):
            lib_dirs.append(libd)
            soname = os.path.join(libd, "libwhisper.so.1")
            if not os.path.exists(soname):
                cands = sorted(glob.glob(os.path.join(libd, "libwhisper.so.1.*")))
                if cands:
                    try:
                        os.symlink(cands[-1], soname)
                    except OSError:
                        # local-libs read-only: stage the soname link in a writable
                        # dir and put it first on the search path.
                        stage = os.path.join(tempfile.gettempdir(), "coderai-whisper-libs")
                        try:
                            os.makedirs(stage, exist_ok=True)
                            link = os.path.join(stage, "libwhisper.so.1")
                            if not os.path.exists(link):
                                os.symlink(cands[-1], link)
                            lib_dirs.insert(0, stage)
                        except OSError:
                            pass
        if lib_dirs:
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([prev] if prev else []))
        return env

    def start(self, model_path: str = None, gpu_device: int = 0):
        """Start whisper-server with the specified model."""
        with self.lock:
            if self.is_running():
                self.stop()

            if not self.server_path:
                print("Error: whisper-server path not set")
                return ""

            # Handle URL models - use centralized cache loading
            actual_model_path = model_path
            if model_path and (model_path.startswith('http://') or model_path.startswith('https://')):
                print(f"Loading model: {model_path}")
                actual_model_path = load_model(model_path)
                if not actual_model_path:
                    print(f"Failed to load model: {model_path}")
                    return ""

            cmd = [self.server_path]
            if actual_model_path:
                cmd.extend(["-m", actual_model_path])
            cmd.extend(["-dev", str(gpu_device)])
            # NOTE: no --convert. whisper.cpp's --convert shells out to ffmpeg with
            # an undrained pipe and DEADLOCKS on non-wav input (e.g. mp4) — hanging
            # the single-threaded server for hours and queuing every later request.
            # We convert to 16k mono wav ourselves in transcribe() (drained +
            # timed-out), so whisper-server only ever gets clean wav.
            cmd.extend(["--host", "127.0.0.1"])
            cmd.extend(["--port", str(self.port)])

            print(f"Starting whisper-server: {' '.join(cmd)}")

            # The whisper-server binary (a whisper.cpp build) has its RUNPATH baked to
            # the build machine's dirs (absent here), so it finds libwhisper.so.1 +
            # its ggml 0.9.7 libs only via LD_LIBRARY_PATH. The engine processes don't
            # export one, so without this the binary dies at launch with
            # "libwhisper.so.1: cannot open shared object file" and we see only the
            # opaque "whisper-server failed to start". Its libs live in
            # /opt/coderai/local-libs, which ships libwhisper.so.1.8.3 but no
            # libwhisper.so.1 soname symlink — create it (self-heal), falling back to
            # a writable staging dir if local-libs is read-only.
            env = self._whisper_lib_env()
            # whisper.cpp --convert writes ffmpeg temp files relative to CWD; the
            # engine's own CWD (/opt/coderai/app) is read-only, which makes every
            # conversion fail ("FFmpeg conversion failed."). Run from a writable dir.
            workdir = self._whisper_workdir()

            try:
                self.process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    cwd=workdir,
                    preexec_fn=lambda: signal.signal(signal.SIGTERM, signal.SIG_DFL)
                )
                self.current_model = actual_model_path

                if self._wait_for_server(30):
                    print(f"whisper-server started on {self.base_url}")
                    return actual_model_path
                else:
                    # Surface WHY it failed instead of the opaque message: if the
                    # process already exited, its stderr/stdout carry the reason
                    # (missing lib, no GPU/ICD, bad model). Drain non-blocking.
                    rc = self.process.poll() if self.process else None
                    detail = ""
                    if rc is not None and self.process is not None:
                        try:
                            out, err = self.process.communicate(timeout=2)
                            tail = (err or b"").decode("utf-8", "replace").strip() \
                                or (out or b"").decode("utf-8", "replace").strip()
                            if tail:
                                detail = " — " + " | ".join(tail.splitlines()[-5:])
                        except Exception:
                            pass
                    print(f"Error: whisper-server failed to start"
                          f" (exit={rc}){detail}")
                    self.stop()
                    return ""
            except Exception as e:
                print(f"Error starting whisper-server: {e}")
                return ""
    
    def stop(self):
        """Stop whisper-server."""
        with self.lock:
            if self.process:
                try:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
                except Exception as e:
                    print(f"Error stopping whisper-server: {e}")
                self.process = None
                self.current_model = None

    def cleanup(self):
        """Free VRAM by stopping the subprocess. Lets the generic VRAM-eviction
        path (_evict_one / unload_model) treat a running whisper-server like any
        other loaded model and actually release its GPU memory."""
        self.stop()

    @staticmethod
    def _to_wav_16k_mono(audio_data: bytes) -> bytes:
        """Convert arbitrary audio bytes to 16 kHz mono PCM WAV via ffmpeg.

        subprocess.run drains stdout/stderr (no pipe-fill deadlock) and a hard
        timeout means a bad/streaming file fails fast instead of hanging forever —
        the exact failure mode of whisper.cpp's own --convert."""
        import tempfile as _tf
        fd, src = _tf.mkstemp(suffix=".in")
        os.write(fd, audio_data)
        os.close(fd)
        fd, out = _tf.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            p = subprocess.run(
                ["ffmpeg", "-y", "-i", src, "-ar", "16000", "-ac", "1",
                 "-c:a", "pcm_s16le", "-f", "wav", out],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            if p.returncode != 0:
                raise RuntimeError("ffmpeg conversion failed: "
                                   + p.stderr.decode("utf-8", "replace")[-300:])
            with open(out, "rb") as f:
                return f.read()
        finally:
            for x in (src, out):
                try:
                    os.unlink(x)
                except OSError:
                    pass

    def transcribe(self, audio_data: bytes, language: str = None, prompt: str = None,
                   verbose: bool = True):
        """Send transcription request to whisper-server.

        ``verbose`` asks for ``verbose_json``, which carries the per-segment
        timings (and word timings on a build with DTW enabled). It defaults to
        ON because the caller discarded them either way before: the transcription
        route passed an empty segment list straight through, so every
        whisper.cpp model answered with text and nothing else -- no segments, no
        words -- while the HF and Vosk backends on the same endpoint returned
        both. The extra fields cost one JSON key and are ignored by a caller
        that asked for plain ``json``.
        """
        if not self.is_running():
            return {"error": "whisper-server not running"}
        with self.lock:
            self._active_requests += 1
        try:
            # Convert the upload to 16k mono WAV ourselves (drained pipes + a hard
            # timeout) so whisper.cpp never runs its deadlock-prone --convert. Any
            # container (mp4/m4a/webm/…) is normalised here; a genuinely bad file
            # fails fast instead of hanging the server.
            audio_data = self._to_wav_16k_mono(audio_data)
            files = {"file": ("audio.wav", audio_data, "audio/wav")}
            data = {}
            if verbose:
                data["response_format"] = "verbose_json"
            if language:
                data["language"] = language
            if prompt:
                data["prompt"] = prompt
            
            response = requests.post(
                f"{self.base_url}/inference",
                files=files,
                data=data,
                timeout=300
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return {"error": f"Server error: {response.status_code}", "detail": response.text}
        except Exception as e:
            return {"error": str(e)}
        finally:
            with self.lock:
                self._active_requests = max(0, self._active_requests - 1)

    def active_requests(self) -> int:
        with self.lock:
            return self._active_requests

    def is_idle(self) -> bool:
        return self.active_requests() == 0
    
    def _wait_for_server(self, timeout: int = 30) -> bool:
        """Wait for whisper-server to be ready."""
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                response = requests.get(f"{self.base_url}/health", timeout=2)
                if response.status_code == 200:
                    return True
            except:
                pass
            time.sleep(0.5)
        return False
    
    def get_status(self) -> dict:
        """Get whisper-server status."""
        return {
            "running": self.is_running(),
            "model": self.current_model,
            "url": self.base_url
        }

    def cleanup(self):
        """Stop the subprocess — called by the VRAM eviction/unload machinery."""
        print("whisper-server: evicted from VRAM, stopping subprocess")
        self.stop()


class ModelInstancePool:
    """
    Ref-counted pool of loaded instances for a single model key.

    When max_instances > 1 and all existing instances are handling at least one
    active request, the manager can load additional instances (up to the limit)
    to serve concurrent requests in parallel.  Each caller must call release()
    when it finishes using the instance so the ref-count stays accurate.
    """

    def __init__(self, max_instances: int = 1):
        self.instances: list = []
        self.ref_counts: list = []
        self.max_instances: int = max_instances
        self._lock = threading.Lock()
        # Session-affinity map: session_key -> instance index. Routes successive
        # requests of one conversation back to the instance that already holds its
        # warm KV prefix, instead of the purely load-based least-busy pick.
        self._affinity: dict = {}

    @property
    def count(self) -> int:
        return len(self.instances)

    @property
    def primary(self):
        return self.instances[0] if self.instances else None

    def add(self, model_obj) -> int:
        """Register a new instance; return its index."""
        with self._lock:
            idx = len(self.instances)
            self.instances.append(model_obj)
            self.ref_counts.append(0)
            return idx

    def acquire(self, session_key=None):
        """Return (idx, instance) of the chosen instance, incrementing its ref-count.

        When ``session_key`` is given, prefer the instance this session was last
        routed to (cache affinity) as long as it isn't markedly busier than the
        least-busy one; otherwise fall back to the least-busy instance and record
        the new mapping. With ``session_key=None`` the behaviour is unchanged
        (pure least-busy).
        """
        with self._lock:
            if not self.instances:
                return None
            least = min(range(len(self.instances)), key=lambda i: self.ref_counts[i])
            idx = least
            if session_key is not None:
                pinned = self._affinity.get(session_key)
                if pinned is not None and 0 <= pinned < len(self.instances):
                    # Honour affinity unless the pinned instance is busier than the
                    # least-busy one by more than one in-flight request (keeps a hot
                    # cache without letting one instance pile up under load).
                    if self.ref_counts[pinned] <= self.ref_counts[least] + 1:
                        idx = pinned
                self._affinity[session_key] = idx
                self._prune_affinity()
            self.ref_counts[idx] += 1
            return idx, self.instances[idx]

    def _prune_affinity(self) -> None:
        """Bound the affinity map so it can't grow without limit (caller holds lock)."""
        _CAP = 512
        if len(self._affinity) > _CAP:
            # Drop arbitrary oldest-inserted entries; dicts preserve insertion order.
            for k in list(self._affinity.keys())[: len(self._affinity) - _CAP]:
                self._affinity.pop(k, None)

    def release(self, idx: int) -> None:
        with self._lock:
            if 0 <= idx < len(self.ref_counts):
                self.ref_counts[idx] = max(0, self.ref_counts[idx] - 1)

    def least_busy_instance(self):
        """Return the instance with the lowest ref-count without incrementing."""
        with self._lock:
            if not self.instances:
                return None
            idx = min(range(len(self.instances)), key=lambda i: self.ref_counts[i])
            return self.instances[idx]

    def all_busy(self) -> bool:
        """True if every instance is handling at least one request."""
        with self._lock:
            return bool(self.ref_counts) and all(r > 0 for r in self.ref_counts)

    def can_add(self) -> bool:
        return len(self.instances) < self.max_instances

    def needs_new_instance(self) -> bool:
        """True when all instances are busy and we are below max_instances."""
        return self.all_busy() and self.can_add()

    def cleanup_all(self) -> None:
        """Free every instance. An instance whose server survived its stop
        (EvictionFailed) is KEPT in the pool, and the error re-raised once the
        others are freed, so the caller can keep accounting for its VRAM."""
        stuck = []
        first = None
        with self._lock:
            for obj in self.instances:
                try:
                    if hasattr(obj, 'cleanup'):
                        obj.cleanup()
                    elif hasattr(obj, 'to'):
                        obj.to('cpu')
                except Exception as e:
                    if type(e).__name__ == "EvictionFailed":
                        stuck.append(obj)
                        first = first or e
            self.instances[:] = stuck
            self.ref_counts[:] = [0] * len(stuck)
        if first is not None:
            raise first


#: Namespaces that other code keeps its OWN pipelines under inside
#: ``MultiModelManager.models``, built from a task rather than from a model
#: name. ``/v1/images/edits`` and ``/v1/images/inpaint`` each load a
#: task-specific pipeline for a model that may also be loaded for text-to-image,
#: so they key it by task. Name resolution has to skip these: a key is not a
#: model id, and treating one as an id sends it to ``from_pretrained``.
_TASK_NAMESPACES = ("img2img:", "inpaint:", "depth:", "segment:")


def _modes_from_caps(caps, model_type: str = "") -> Optional[list]:
    """Which directions a model generates in, inferred from its capabilities.

    A fallback for cards that say nothing. ``modes`` is how a client learns that
    a model has no text-to-image path WITHOUT sending one and reading a 501, and
    most cards never set it -- four Qwen-Image-Edit siblings published
    ``modes: null`` while advertising image_generation, so a capability sweep
    posted a prompt to an edit-only model and filed it as broken.

    Inferred, never invented: each mode here is backed by a capability flag the
    model already publishes, so this adds no new claim. A card that states its
    own modes always wins.
    """
    try:
        flags = set(caps.to_list() if hasattr(caps, "to_list") else (caps or []))
    except Exception:
        return None
    out = []
    if model_type == "image" or flags & {"image_generation", "image_to_image",
                                         "instruction_edit", "inpainting"}:
        if "image_generation" in flags:
            out.append("t2i")
        if flags & {"image_to_image", "instruction_edit"}:
            out.append("i2i")
    if model_type == "video" or flags & {"video_generation", "image_to_video",
                                         "video_to_video"}:
        if "video_generation" in flags:
            out.append("t2v")
        if "image_to_video" in flags:
            out.append("i2v")
        if "video_to_video" in flags:
            out.append("v2v")
    return out or None


def _group_ids(models, canonical_by_id: Dict[str, str]) -> None:
    """Mark which published ids are the same model, in place.

    One model is published under several ids deliberately: its alias, its repo
    id or file path, and the bare filename. An alias can stand for a
    round-robin group and a typed id can coexist with the checkpoint it names,
    so the ids are a feature. What was missing is any way for a client to tell
    which of them are one model -- a live catalogue published 206 ids for 119
    cards, and a capability sweep reported seventy "new models" that were names
    it had already tested.

    After this:

    * ``canonical_id`` is the same string on every id of one model, so grouping
      by it is sufficient;
    * ``alias_of`` is set ONLY on the non-canonical ids, so a client that skips
      the entries carrying it tests each model exactly once;
    * ``aliases`` on the canonical entry lists the other names it answers to.

    Two cards that share a checkpoint but differ in configuration are not the
    same model: they carry different canonical ids and are left as separate
    entries. A bare path that only one of them can claim (ids are unique in the
    listing) therefore groups with the card that claimed it, and the other card
    keeps its own canonical name -- which is the honest answer, since sending
    that path reaches the first card's settings.

    Only ids this listing actually published are named: a canonical id that was
    filtered out (parked, assigned to another engine) is not invented into an
    ``aliases`` list, and its surviving ids are left ungrouped rather than
    pointed at something a client cannot call.
    """
    published = {getattr(m, "id", None) for m in models}
    groups: Dict[str, list] = {}
    for m in models:
        mid = getattr(m, "id", None)
        if not mid:
            continue
        canon = canonical_by_id.get(mid) or mid
        if canon not in published:
            # The canonical name is not on offer here, so there is nothing to
            # point at. Leave this id standing on its own.
            canon = mid
        m.canonical_id = canon
        groups.setdefault(canon, []).append(mid)
    for canon, ids in groups.items():
        others = sorted(i for i in ids if i != canon)
        for m in models:
            mid = getattr(m, "id", None)
            if mid not in ids:
                continue
            if mid == canon:
                m.aliases = others or None
                m.alias_of = None
            else:
                m.alias_of = canon


class MultiModelManager:
    """
    Manages multiple models: main text model, audio transcription, and image generation.
    """

    def __init__(self):
        self.models: Dict[str, Any] = {}  # Can hold ModelManager, diffusers pipelines, sd.cpp models, etc.
        self.default_model: Optional[str] = None
        self.audio_models: List[str] = []
        self.tts_model: Optional[str] = None
        self.image_models: List[str] = []
        self.vision_models: List[str] = []
        self.video_models: List[str] = []       # video generation models (t2v / i2v / v2v)
        self.audio_gen_models: List[str] = []   # music / sfx generation (MusicGen, AudioLDM2…)
        self.embedding_models: List[str] = []   # text / multimodal embeddings
        self.spatial_models: List[str] = []     # depth estimation, segmentation, object detection
        self.config: Dict[str, Dict] = {}  # Store model configurations
        # In the front/engine split, the front assigns a subset of models.json to
        # this engine. When set, list_models() reports only these (so /v1/models per
        # engine reflects what it actually serves); None = report all (single-process).
        self._assigned_model_keys: Optional[set] = None
        self.model_registered_types: Dict[str, Set[str]] = {}
        self.tool_parser = ModelParserAdapter()
        self.current_model_key: Optional[str] = None
        self.load_mode: str = "ondemand"
        self._last_used: Dict[str, float] = {}  # model_key -> last-served monotonic ts (LRU)
        self._active_in_vram: Optional[str] = None  # backing field for active_in_vram property
        self.models_in_vram: set = set()  # all models currently in VRAM
        # Why models came and went, newest last. Load and eviction decisions were
        # previously only inferable from the log, and the log rotates: on one
        # production host 78% of it was per-request debug and the 2,000-line view
        # covered about four minutes, so by the time anyone looked at a slow render
        # the swaps behind it were gone. Bounded, in-memory, and cheap enough to
        # record unconditionally.
        self._history: deque = deque(maxlen=500)
        self._load_started: Dict[str, float] = {}
        self.model_aliases: Dict[str, str] = {}
        self.whisper_server: Optional[WhisperServerManager] = None  # legacy single-instance compat
        self.whisper_servers: Dict[str, WhisperServerManager] = {}  # id -> manager
        self.whisper_aliases: Dict[str, List[str]] = {}  # alias -> [model_id, ...]
        self._whisper_alias_counters: Dict[str, int] = {}  # alias -> next round-robin index
        self.model_backend_types: Dict[str, str] = {}
        self.tool_breaker = FuzzyToolBreaker(threshold=3)  # Circuit breaker for repetitive tool calls
        self._load_lock = threading.Lock()  # Prevents duplicate on-demand model loads
        # Set when NO model switch/load is in progress; cleared during load.
        # Callers that need to wait for a load to complete can poll this event.
        self._model_ready_event = threading.Event()
        self._model_ready_event.set()   # initially ready (nothing loading)
        self.model_pools: Dict[str, ModelInstancePool] = {}  # per-key instance pools
        # In-flight load reservations: model_key -> estimated GB. A big pipeline
        # (video) takes minutes to load and is only registered in self.models
        # AFTER the load completes — during that window the card is filling up
        # but nothing is tracked, so a concurrent load (e.g. an embedding model)
        # passes the free-VRAM check and both race into OOM. Reserving the
        # estimate up front makes _get_free_vram_gb conservative for the whole
        # load window and keeps sweep_orphan_vram from mislabeling an
        # in-progress load as a teardown leak.
        self._loading_reservations: Dict[str, float] = {}
        # model_key -> human compute-device description ("GPU RTX 3090",
        # "GPU Vulkan/AMD · CPU offload 12.4 GB", "CPU"). Populated by
        # record_vram_delta after each load; the Tasks page reads it so every
        # task shows WHERE it runs and whether the model is CPU-offloading.
        self.model_devices: Dict[str, str] = {}
        # Set once a CUDA device-side assert / unrecoverable CUDA error is seen.
        # The CUDA context is corrupted process-wide after such an error, so all
        # further GPU work is futile until the server is restarted.  We surface
        # this immediately instead of retrying loads dozens of times.
        self.cuda_context_poisoned: bool = False
        self.cuda_poison_reason: Optional[str] = None
        self._pending_new_instance: set = set()  # keys awaiting a second+ instance load
        self._global_max_instances: int = 1  # set from config at startup
        self._measured_vram_gb: Dict[str, float] = {}  # actual measured VRAM delta per model key
        self._last_load_errors: Dict[str, str] = {}  # model_key -> last failed load message
        # Model keys marked "keep resident": the small STT/diarization set that
        # should co-reside and be skipped by routine LRU eviction, so they don't
        # thrash each other. They're still evicted as a LAST RESORT when a load
        # (e.g. a big LLM) cannot otherwise fit — so they never block it.
        self._keep_resident: set = set()
        # Callbacks that free VRAM held *outside* the model manager (e.g. the
        # LoRA trainer caches its SD/SDXL base model between jobs). Each returns
        # the GB it freed (or None). Invoked as a last resort during eviction.
        self._external_vram_releasers: List[Any] = []
        # Out-of-band work that is NOT visible as a busy instance pool: a
        # lip-sync render, a LongCat generation, a transcription. acquire_stt_backend
        # pops the model pool, so _is_key_busy is permanently False for everything
        # registered through it — which makes eviction reach for a model that is
        # mid-generation. key -> depth (it nests).
        self._external_busy: Dict[str, int] = {}
        self._external_busy_lock = threading.RLock()

    @property
    def active_in_vram(self) -> Optional[str]:
        """Most-recently-used model key (None when nothing is active)."""
        return self._active_in_vram

    @active_in_vram.setter
    def active_in_vram(self, key: Optional[str]) -> None:
        # Single chokepoint for "this model was just used" — stamp the LRU clock so
        # both VRAM and RAM eviction order by true recency, not dict insertion order.
        self._active_in_vram = key
        if key:
            self._last_used[key] = time.monotonic()

    def register_external_vram_releaser(self, fn) -> None:
        """Register a callback that frees VRAM held outside the manager.

        Called during on-request eviction when freeing tracked models isn't
        enough. The callback must be safe to call when there's nothing to free
        (return 0.0 / None) and must not block on in-flight work it owns.
        """
        if callable(fn) and fn not in self._external_vram_releasers:
            self._external_vram_releasers.append(fn)

    def evict_cosited_siblings(self, needed_gb: float = 999.0) -> float:
        """Ask co-located sibling engines (a shared GPU) to release their VRAM.

        `unload_all_models()` only frees THIS engine's models; a sibling engine on
        the same card (the GGUF-isolation split) keeps its own model resident and
        can't be evicted locally. Before an EXCLUSIVE GPU operation that needs the
        whole card — LoRA training especially, which the front swap-gate doesn't
        cover — call this so the sibling's model is released too (otherwise training
        + a resident text model exceed VRAM and OOM). `needed_gb` defaults high so
        the sibling frees everything it can; it waits for a busy sibling to reach a
        safe point (the cosite releaser posts wait=True). Returns GB siblings freed."""
        total = 0.0
        for _rel in list(self._external_vram_releasers):
            try:
                freed = _rel(needed_gb)
                if freed:
                    total += float(freed)
            except (VramSwapTimeout, EvictionFailed):
                # The sibling still holds the card: the exclusive operation
                # that asked (training) must not start on top of it.
                raise
            except Exception as e:
                print(f"  Warning in external VRAM releaser: {e}")
        return total

    @staticmethod
    def _is_cuda_context_fatal(err: Exception) -> bool:
        """True for CUDA errors that corrupt the whole process context."""
        s = str(err).lower()
        return (
            'device-side assert' in s
            or 'cuda error' in s
            or 'cublas' in s and 'not initialized' in s
            or 'an illegal memory access' in s
            or 'misaligned address' in s
        )

    def _mark_cuda_poisoned_if_fatal(self, err: Exception) -> bool:
        """Record process-wide CUDA corruption. Returns True if poisoned."""
        if self.cuda_context_poisoned:
            return True
        if self._is_cuda_context_fatal(err):
            self.cuda_context_poisoned = True
            self.cuda_poison_reason = str(err).split('\n', 1)[0][:200]
            print("\n" + "=" * 72)
            print("FATAL: CUDA context corrupted (device-side assert / CUDA error).")
            print(f"  Reason: {self.cuda_poison_reason}")
            print("  All GPU operations will fail until coderai is RESTARTED.")
            print("  Failing fast instead of retrying. Restart the server.")
            print("=" * 72 + "\n")
            return True
        return False

    @property
    def image_model(self) -> Optional[str]:
        """Return the first image model or None."""
        return self.image_models[0] if self.image_models else None

    def get_loaded_model_keys(self) -> set:
        """Return the set of currently loaded model keys."""
        return set(self.models.keys())

    def has_loaded_model(self, model_key: str) -> bool:
        """Return True when the given model key is currently loaded."""
        return model_key in self.models
    
    def cleanup(self):
        """Cleanup all models and resources."""
        # Cleanup all model managers
        for key, manager in self.models.items():
            try:
                if hasattr(manager, 'cleanup'):
                    manager.cleanup()
            except Exception as e:
                print(f"Warning: Error cleaning up model {key}: {e}")
        self.models.clear()
        
        # Cleanup whisper server(s)
        for wsm in self.whisper_servers.values():
            try:
                wsm.stop()
            except Exception as e:
                print(f"Warning: Error cleaning up whisper server: {e}")
        if self.whisper_server and self.whisper_server not in self.whisper_servers.values():
            try:
                self.whisper_server.stop()
            except Exception:
                pass
        self.whisper_servers.clear()
        
        # Clear all model lists
        self.default_model = None
        self.audio_models.clear()
        self.image_models.clear()
        self.vision_models.clear()
        self.tts_model = None
    
    def _aggressive_vram_cleanup(self, model_manager):
        """Aggressively cleanup VRAM when switching between different model types."""
        try:
            import torch
            
            if hasattr(model_manager, 'model') and model_manager.model is not None:
                model = model_manager.model
                if hasattr(model, 'to'):
                    try:
                        model.to('cpu')
                    except:
                        pass
                del model
            
            if hasattr(model_manager, 'backend') and model_manager.backend is not None:
                backend = model_manager.backend
                
                if hasattr(backend, 'model') and backend.model is not None:
                    model = backend.model
                    if hasattr(model, 'to'):
                        try:
                            model.to('cpu')
                        except:
                            pass
                    del model
                
                if hasattr(backend, 'pipeline') and backend.pipeline is not None:
                    del backend.pipeline
                
                if hasattr(backend, 'vae') and backend.vae is not None:
                    del backend.vae
                
                if hasattr(backend, 'text_encoder') and backend.text_encoder is not None:
                    del backend.text_encoder
                
                if hasattr(backend, 'tokenizer') and backend.tokenizer is not None:
                    del backend.tokenizer
            
            for _ in range(3):
                gc.collect()
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            
            time.sleep(2)
            
        except Exception as e:
            print(f"Warning during aggressive VRAM cleanup: {e}")
        finally:
            try:
                if hasattr(model_manager, 'cleanup'):
                    model_manager.cleanup()
            except:
                pass
    
    def set_load_mode(self, mode: str):
        """Set the load mode: 'ondemand', 'loadall', or 'loadswap'."""
        self.load_mode = mode
    
    def set_default_model(self, model_name: str, config: Dict = None, backend_type: str = "auto"):
        """Set the default/main text model and download/cache it if needed."""
        self.default_model = model_name
        self.config[model_name] = config or {}
        self.model_backend_types[model_name] = backend_type
        self._remember_registered_type(model_name, "text")

        # RunPod-served models hold no local weights — the remote pod/endpoint pulls
        # them. Never download/cache locally; the backend resolves the remote URL on
        # first request.
        if _model_is_remote(model_name, self.config.get(model_name)):
            print(f"Model '{model_name}' is served remotely — skipping local download/cache")
            return

        # Download/cache the model at startup if it's a URL or HF ID
        resolved_model = self.load_model(model_name)
        if resolved_model != model_name:
            # Model was downloaded/cached, update the stored name
            self.default_model = resolved_model
            print(f"Model '{model_name}' cached as: {resolved_model}")
    
    def _load_default_model(self):
        """Load the default model on demand (thread-safe)."""
        if not self.default_model:
            return None

        # Fast path: already loaded (checked without lock for performance)
        if self.default_model in self.models and self.default_model not in self._pending_new_instance:
            return self._get_least_busy_instance(self.default_model)

        self._model_ready_event.clear()   # signal: load in progress
        with self._load_lock:
            # Re-check inside the lock to avoid duplicate loads from concurrent requests
            if self.default_model in self.models and self.default_model not in self._pending_new_instance:
                self._model_ready_event.set()
                return self._get_least_busy_instance(self.default_model)
            self._pending_new_instance.discard(self.default_model)

            config = self._config_for_model(self.default_model)
            backend_type = self.model_backend_types.get(self.default_model, "auto")

            try:
                from codai.api.state import get_global_args
                global_args = get_global_args()
            except Exception:
                global_args = None

            model_manager = ModelManager()
            try:
                # Build kwargs: per-model config takes precedence over global_args.
                # This ensures settings configured per-model in coderai (4-bit quant,
                # flash attention, offload strategy, …) are honoured on every load,
                # including on-demand reloads after VRAM eviction.
                kwargs = {}
                _ga = global_args  # shorthand

                def _cfg_or_global(cfg_key, ga_attr, default=None):
                    if cfg_key in config and config[cfg_key] is not None:
                        return config[cfg_key]
                    if _ga and hasattr(_ga, ga_attr):
                        v = getattr(_ga, ga_attr)
                        if v is not None:
                            return v
                    return default

                # Context window. The per-model config stores it as 'n_ctx'
                # (models.json), while older configs/CLI use 'ctx'. Read either,
                # and pass BOTH kwarg names downstream: the GGUF/llama.cpp backend
                # reads 'n_ctx', the transformers backend reads 'ctx'.
                # Context window. The per-model runtime cfg stores it under 'ctx'
                # (build_runtime_kwargs maps the entry's n_ctx → 'ctx'); 'n_ctx' is
                # also accepted. The PER-MODEL value must win over the global
                # vulkan.n_ctx fallback, so check the config keys first.
                ctx = config.get('ctx')
                if ctx is None:
                    ctx = config.get('n_ctx')
                if ctx is None and _ga is not None:
                    ctx = getattr(_ga, 'n_ctx', None)
                # Coerce to a positive int: a stray list/str (e.g. an old global
                # default wrapped in a list) would otherwise reach llama.cpp and
                # raise '<' int-vs-list at load.
                if isinstance(ctx, (list, tuple)):
                    ctx = ctx[0] if ctx else None
                try:
                    ctx = int(ctx) if ctx is not None else None
                except (TypeError, ValueError):
                    ctx = None
                if ctx:
                    kwargs['n_ctx'] = ctx
                    kwargs['ctx'] = ctx
                n_gpu_layers = _cfg_or_global('n_gpu_layers', 'n_gpu_layers')
                if n_gpu_layers is not None:
                    kwargs['n_gpu_layers'] = n_gpu_layers
                # Resolve to an absolute, writable offload dir: a relative per-model
                # './offload' (or the bare default) inherits the configured GLOBAL
                # offload directory instead of the read-only CWD (app tree in the OCI
                # image). Always pass it so backends never fall back to accelerate's
                # './offload' default.
                from codai.models.hf_loading import resolve_offload_dir as _resolve_off
                kwargs['offload_dir'] = _resolve_off(
                    _cfg_or_global('offload_dir', 'offload_dir'))
                manual_ram = _cfg_or_global('manual_ram_gb', 'ram')
                if manual_ram is not None:
                    kwargs['manual_ram_gb'] = manual_ram
                # flash_attn: the per-model config is the source of truth, and
                # the global (global_args.flash_attn ← offload.flash_attention)
                # is a default for models that say nothing.
                #
                # Resolved by PRESENCE, not truthiness. `config.get(k) or global`
                # cannot express "off": False and "unset" are the same value to
                # `or`, so a card that explicitly said `flash_attention: false`
                # fell through to the global and FA2 stayed on. Measured
                # 2026-10-28 on Qwen3.5-9B (flash_attention: false,
                # load_in_4bit: true): every request died with "FlashAttention
                # only support fp16 and bf16 data type", and before that error
                # was surfaced at all, with an empty completion -- the model had
                # been unusable since 2026-09-30 with its own off switch
                # already set.
                _fa = None
                for _fa_key in ('flash_attn', 'flash_attention'):
                    if _fa_key in config and config[_fa_key] is not None:
                        _fa = bool(config[_fa_key])
                        break
                if _fa is None:
                    _fa = bool(getattr(_ga, 'flash_attn', False))
                kwargs['flash_attn'] = _fa
                # Configured precision → torch dtype (parity with hf_loading); the
                # nvidia backend defaults fp16/fp32 when unset.
                kwargs['precision'] = config.get('precision')
                # The whole entry, so the backend can read settings it owns —
                # LoRA adapters among them (codai/models/text_loras.py).
                kwargs['model_config'] = config
                # KV-cache quantization (llama.cpp type_k/type_v) — pass through
                # to the backend, with the raw models.json entry as a fallback.
                _raw = config.get('_raw_cfg') if isinstance(config.get('_raw_cfg'), dict) else {}
                for _kvk in ('cache_type_k', 'cache_type_v', 'mmproj'):
                    _kvv = config.get(_kvk)
                    if _kvv is None:
                        _kvv = _raw.get(_kvk)
                    if _kvv:
                        kwargs[_kvk] = _kvv
                if _raw and '_raw_cfg' not in kwargs:
                    kwargs['_raw_cfg'] = _raw
                # Cards on other machines (llama.cpp RPC), per model only.
                _rpc = config.get('rpc_servers') if isinstance(config, dict) else None
                if not _rpc:
                    _rpc = _raw.get('rpc_servers')
                if _rpc:
                    kwargs['rpc_servers'] = _rpc
                # Cross-backend GPU pooling: per-model overrides global (global_args).
                kwargs['gpu_split'] = _cfg_or_global('gpu_split', 'gpu_split', False)
                _ts_val = _cfg_or_global('tensor_split', 'tensor_split', None)
                if _ts_val:
                    kwargs['tensor_split'] = _ts_val
                kwargs['split_strategy'] = _cfg_or_global('split_strategy', 'split_strategy', 'vram')
                # Per-MODEL secondary cap (single value; the legacy global scalar still
                # tightens it as a fallback) AND the GLOBAL per-card cap map. The engine
                # combines them per device, taking the lowest. The per-card map keys
                # physical cards (nvidia:<uuid> / amd:<pci>) so each card is capped
                # independently regardless of which model/engine uses it.
                _mcap = config.get('split_secondary_cap_gb') if isinstance(config, dict) else None
                _gcap = getattr(_ga, 'split_secondary_cap_gb', None) if _ga else None
                _caps = []
                for _c in (_mcap, _gcap):
                    try:
                        if _c not in (None, '', 0, '0'):
                            _caps.append(float(_c))
                    except (TypeError, ValueError):
                        pass
                kwargs['split_secondary_cap_gb'] = min(_caps) if _caps else None
                kwargs['_global_card_caps'] = getattr(_ga, 'split_card_caps_gb', None) or {}
                no_ram = _cfg_or_global('no_ram', 'no_ram', False)
                kwargs['no_ram'] = bool(no_ram)
                offload_strategy = _cfg_or_global('offload_strategy', 'offload_strategy', 'auto')
                if offload_strategy:
                    kwargs['offload_strategy'] = offload_strategy
                load_in_4bit = _cfg_or_global('load_in_4bit', 'load_in_4bit', False)
                kwargs['load_in_4bit'] = bool(load_in_4bit)
                load_in_8bit = _cfg_or_global('load_in_8bit', 'load_in_8bit', False)
                kwargs['load_in_8bit'] = bool(load_in_8bit)
                max_gpu_pct = _cfg_or_global('max_gpu_percent', 'max_gpu_percent')
                if max_gpu_pct is not None:
                    kwargs['max_gpu_percent'] = max_gpu_pct

                print(f"Loading default model on demand: {self.default_model}")
                _snap = self.vram_before_load()
                _ram_snap = self._load_rss_gb()
                kwargs['expected_vram_gb'] = self._get_model_used_vram_gb(self.default_model)
                # Reuse a learned stable GPU-layer split so the load jumps straight
                # to the config that fit (skips the OOM→move-to-RAM→retry dance).
                _ngl = self._learned_n_gpu_layers(self.default_model, kwargs.get('n_gpu_layers'))
                if _ngl is not None:
                    kwargs['n_gpu_layers'] = _ngl
                from codai.tasks import loading_task
                with loading_task(self.default_model, model_type="text"):
                    model_manager.load_model(self.default_model, backend_type=backend_type, **kwargs)
                self._last_load_errors.pop(self.default_model, None)
                self.add_model(self.default_model, model_manager)
                self.record_vram_delta(
                    self.default_model, _snap, ram_before=_ram_snap,
                    n_gpu_layers=getattr(getattr(model_manager, 'backend', None),
                                         'n_gpu_layers', None))
                self.current_model_key = self.default_model
                print(f"Model loaded successfully: {self.default_model}")
                self._model_ready_event.set()
                return model_manager
            except Exception as e:
                print(f"Error loading model {self.default_model}: {e}")
                self._last_load_errors[self.default_model] = str(e)
                self._mark_cuda_poisoned_if_fatal(e)
                self._model_ready_event.set()
                return None

    def _load_model_by_name(self, model_name: str, requested_id: str = None):
        """Load a model by name on demand (thread-safe).

        ``requested_id`` is the id the caller asked for before alias resolution —
        needed to tell same-path sibling configs apart when sizing VRAM."""
        if model_name in self.models and model_name not in self._pending_new_instance:
            return self._get_least_busy_instance(model_name)

        self._model_ready_event.clear()   # signal: load in progress
        with self._load_lock:
            # Re-check inside lock to prevent duplicate loads, but honour pending new instance.
            if model_name in self.models and model_name not in self._pending_new_instance:
                return self._get_least_busy_instance(model_name)
            self._pending_new_instance.discard(model_name)

            config = self._config_for_model(model_name)
            backend_type = self.model_backend_types.get(model_name, "auto")

            try:
                from codai.api.state import get_global_args
                global_args = get_global_args()
            except Exception:
                global_args = None

            model_manager = ModelManager()
            try:
                # Per-model config takes precedence over global_args (same logic as
                # _load_default_model so on-demand reloads respect per-model settings).
                kwargs = {}
                _ga = global_args

                def _cfg_or_global(cfg_key, ga_attr, default=None):
                    if cfg_key in config and config[cfg_key] is not None:
                        return config[cfg_key]
                    if _ga and hasattr(_ga, ga_attr):
                        v = getattr(_ga, ga_attr)
                        if v is not None:
                            return v
                    return default

                # Context window. The per-model config stores it as 'n_ctx'
                # (models.json), while older configs/CLI use 'ctx'. Read either,
                # and pass BOTH kwarg names downstream: the GGUF/llama.cpp backend
                # reads 'n_ctx', the transformers backend reads 'ctx'.
                # Context window. The per-model runtime cfg stores it under 'ctx'
                # (build_runtime_kwargs maps the entry's n_ctx → 'ctx'); 'n_ctx' is
                # also accepted. The PER-MODEL value must win over the global
                # vulkan.n_ctx fallback, so check the config keys first.
                ctx = config.get('ctx')
                if ctx is None:
                    ctx = config.get('n_ctx')
                if ctx is None and _ga is not None:
                    ctx = getattr(_ga, 'n_ctx', None)
                # Coerce to a positive int: a stray list/str (e.g. an old global
                # default wrapped in a list) would otherwise reach llama.cpp and
                # raise '<' int-vs-list at load.
                if isinstance(ctx, (list, tuple)):
                    ctx = ctx[0] if ctx else None
                try:
                    ctx = int(ctx) if ctx is not None else None
                except (TypeError, ValueError):
                    ctx = None
                if ctx:
                    kwargs['n_ctx'] = ctx
                    kwargs['ctx'] = ctx
                n_gpu_layers = _cfg_or_global('n_gpu_layers', 'n_gpu_layers')
                if n_gpu_layers is not None:
                    kwargs['n_gpu_layers'] = n_gpu_layers
                # Resolve to an absolute, writable offload dir: a relative per-model
                # './offload' (or the bare default) inherits the configured GLOBAL
                # offload directory instead of the read-only CWD (app tree in the OCI
                # image). Always pass it so backends never fall back to accelerate's
                # './offload' default.
                from codai.models.hf_loading import resolve_offload_dir as _resolve_off
                kwargs['offload_dir'] = _resolve_off(
                    _cfg_or_global('offload_dir', 'offload_dir'))
                manual_ram = _cfg_or_global('manual_ram_gb', 'ram')
                if manual_ram is not None:
                    kwargs['manual_ram_gb'] = manual_ram
                # flash_attn: the per-model config is the source of truth, and
                # the global (global_args.flash_attn ← offload.flash_attention)
                # is a default for models that say nothing.
                #
                # Resolved by PRESENCE, not truthiness. `config.get(k) or global`
                # cannot express "off": False and "unset" are the same value to
                # `or`, so a card that explicitly said `flash_attention: false`
                # fell through to the global and FA2 stayed on. Measured
                # 2026-10-28 on Qwen3.5-9B (flash_attention: false,
                # load_in_4bit: true): every request died with "FlashAttention
                # only support fp16 and bf16 data type", and before that error
                # was surfaced at all, with an empty completion -- the model had
                # been unusable since 2026-09-30 with its own off switch
                # already set.
                _fa = None
                for _fa_key in ('flash_attn', 'flash_attention'):
                    if _fa_key in config and config[_fa_key] is not None:
                        _fa = bool(config[_fa_key])
                        break
                if _fa is None:
                    _fa = bool(getattr(_ga, 'flash_attn', False))
                kwargs['flash_attn'] = _fa
                # Configured precision → torch dtype (parity with hf_loading); the
                # nvidia backend defaults fp16/fp32 when unset.
                kwargs['precision'] = config.get('precision')
                # The whole entry, so the backend can read settings it owns —
                # LoRA adapters among them (codai/models/text_loras.py).
                kwargs['model_config'] = config
                # KV-cache quantization (llama.cpp type_k/type_v) — pass through
                # to the backend, with the raw models.json entry as a fallback.
                _raw = config.get('_raw_cfg') if isinstance(config.get('_raw_cfg'), dict) else {}
                for _kvk in ('cache_type_k', 'cache_type_v', 'mmproj'):
                    _kvv = config.get(_kvk)
                    if _kvv is None:
                        _kvv = _raw.get(_kvk)
                    if _kvv:
                        kwargs[_kvk] = _kvv
                if _raw and '_raw_cfg' not in kwargs:
                    kwargs['_raw_cfg'] = _raw
                # Cards on other machines (llama.cpp RPC), per model only.
                _rpc = config.get('rpc_servers') if isinstance(config, dict) else None
                if not _rpc:
                    _rpc = _raw.get('rpc_servers')
                if _rpc:
                    kwargs['rpc_servers'] = _rpc
                # Cross-backend GPU pooling: per-model overrides global (global_args).
                kwargs['gpu_split'] = _cfg_or_global('gpu_split', 'gpu_split', False)
                _ts_val = _cfg_or_global('tensor_split', 'tensor_split', None)
                if _ts_val:
                    kwargs['tensor_split'] = _ts_val
                kwargs['split_strategy'] = _cfg_or_global('split_strategy', 'split_strategy', 'vram')
                # Per-MODEL secondary cap (single value; the legacy global scalar still
                # tightens it as a fallback) AND the GLOBAL per-card cap map. The engine
                # combines them per device, taking the lowest. The per-card map keys
                # physical cards (nvidia:<uuid> / amd:<pci>) so each card is capped
                # independently regardless of which model/engine uses it.
                _mcap = config.get('split_secondary_cap_gb') if isinstance(config, dict) else None
                _gcap = getattr(_ga, 'split_secondary_cap_gb', None) if _ga else None
                _caps = []
                for _c in (_mcap, _gcap):
                    try:
                        if _c not in (None, '', 0, '0'):
                            _caps.append(float(_c))
                    except (TypeError, ValueError):
                        pass
                kwargs['split_secondary_cap_gb'] = min(_caps) if _caps else None
                kwargs['_global_card_caps'] = getattr(_ga, 'split_card_caps_gb', None) or {}
                no_ram = _cfg_or_global('no_ram', 'no_ram', False)
                kwargs['no_ram'] = bool(no_ram)
                offload_strategy = _cfg_or_global('offload_strategy', 'offload_strategy', 'auto')
                if offload_strategy:
                    kwargs['offload_strategy'] = offload_strategy
                load_in_4bit = _cfg_or_global('load_in_4bit', 'load_in_4bit', False)
                kwargs['load_in_4bit'] = bool(load_in_4bit)
                load_in_8bit = _cfg_or_global('load_in_8bit', 'load_in_8bit', False)
                kwargs['load_in_8bit'] = bool(load_in_8bit)
                max_gpu_pct = _cfg_or_global('max_gpu_percent', 'max_gpu_percent')
                if max_gpu_pct is not None:
                    kwargs['max_gpu_percent'] = max_gpu_pct

                pool = self.model_pools.get(model_name)
                inst_num = pool.count + 1 if pool else 1
                print(f"Loading model on demand: {model_name}"
                      + (f" (instance {inst_num})" if inst_num > 1 else ""))
                # Evict resident models to make room before loading (idempotent —
                # a no-op when request_model already freed enough). Guards the
                # direct on-demand path, which otherwise loads on top of the
                # current model and OOMs (e.g. switching to a larger model).
                if inst_num == 1:
                    from codai.backends.gguf_preflight import GgufUnreadable
                    try:
                        self.ensure_vram_for(model_name, requested_id=requested_id)
                    except GgufUnreadable:
                        # A verdict, not a reservation failure: this build cannot
                        # read the file at all, so the load below would fail a
                        # minute later with llama.cpp's own wording after evicting
                        # whatever was resident. Let it reach the caller.
                        raise
                    except (VramSwapTimeout, EvictionFailed):
                        raise   # card not freed: never load on top of a live model
                    except Exception as _ev_e:
                        print(f"  (ensure_vram_for warning: {_ev_e})")
                    # Outside that except on purpose: a VRAM reservation failing
                    # is a warning (the load can still work), while a host-RAM
                    # refusal is the decision itself and must reach the caller.
                    self.ensure_host_ram_for(model_name, requested_id=requested_id)
                _snap = self.vram_before_load()
                _ram_snap = self._load_rss_gb()
                # Tell the backend how much VRAM this model is expected to need so
                # it can decide whether Flash-Attention-2 is safe (FA2 requires the
                # whole model on GPU; it device-side-asserts when layers offload).
                kwargs['expected_vram_gb'] = self._get_model_used_vram_gb(
                    model_name, requested_id=requested_id)
                # Reuse a learned stable GPU-layer split so the load jumps straight
                # to the config that fit (skips the OOM→move-to-RAM→retry dance).
                _ngl = self._learned_n_gpu_layers(model_name, kwargs.get('n_gpu_layers'))
                if _ngl is not None:
                    kwargs['n_gpu_layers'] = _ngl
                from codai.tasks import loading_task
                with loading_task(model_name, model_type="text"):
                    model_manager.load_model(model_name, backend_type=backend_type, **kwargs)
                self._last_load_errors.pop(model_name, None)
                self.add_model(model_name, model_manager)
                self.record_vram_delta(
                    model_name, _snap, ram_before=_ram_snap,
                    n_gpu_layers=getattr(getattr(model_manager, 'backend', None),
                                         'n_gpu_layers', None))
                self.current_model_key = model_name
                print(f"Model loaded successfully: {model_name}"
                      + (f" (instance {inst_num})" if inst_num > 1 else ""))
                self._model_ready_event.set()   # signal: ready
                return model_manager
            except Exception as e:
                print(f"Error loading model {model_name}: {e}")
                self._last_load_errors[model_name] = str(e)
                self._mark_cuda_poisoned_if_fatal(e)
                self._model_ready_event.set()   # signal: ready (even on failure)
                return None

    def set_audio_model(self, model_name: str, config: Dict = None):
        """Add an audio transcription model and download/cache it if needed."""
        if model_name not in self.audio_models:
            self.audio_models.append(model_name)
        self._store_type_config("audio", model_name, config)
        self._remember_registered_type(model_name, "audio")

        _be = (config or {}).get("backend") if isinstance(config, dict) else None
        if _be == "whisper-server":
            print(f"Registered whisper-server audio model: {model_name}")
            return
        # vosk = a local model directory; nemo/canary = served by an isolated venv
        # worker that pulls its own checkpoint; wav2vec2 = an HF model the
        # transformers pipeline pulls lazily on first request. None should be
        # eagerly downloaded here (that would block engine startup), unlike a
        # faster-whisper size which set_audio_model resolves/caches below.
        if _be in ("vosk", "nemo", "canary", "parakeet", "wav2vec2", "wav2vec",
                   "whisper-hf", "whisper-transformers", "crisperwhisper"):
            print(f"Registered {_be} audio model: {model_name}")
            return

        # Download/cache the model at startup if it's a URL or HF ID
        resolved_model = self.load_model(model_name)
        if resolved_model != model_name:
            # Model was downloaded/cached, update the stored name
            idx = self.audio_models.index(model_name)
            self.audio_models[idx] = resolved_model
            self.config[f"audio:{resolved_model}"] = self.config.pop(f"audio:{model_name}")
            print(f"Audio model '{model_name}' cached as: {resolved_model}")

    def register_whisper_server(self, model_id: str, server_path: str, model_path: str = None,
                                 port: int = 8744, gpu_device: int = 0, config: Dict = None,
                                 alias: str = None):
        """Register a whisper-server instance as an audio model."""
        wsm = WhisperServerManager(server_path=server_path, port=port)
        wsm._model_path = model_path
        wsm._gpu_device = gpu_device
        self.whisper_servers[model_id] = wsm
        # Keep legacy single-instance reference pointing to the first one registered
        if self.whisper_server is None:
            self.whisper_server = wsm
        # Register as allowed audio model with its config
        cfg = config or {}
        cfg.setdefault("load_mode", "on-request")
        if model_id not in self.audio_models:
            self.audio_models.append(model_id)
        self.config[f"audio:{model_id}"] = cfg
        self._remember_registered_type(model_id, "audio")
        # Register alias for round-robin routing
        if alias:
            wsm._alias = alias
            ids = self.whisper_aliases.setdefault(alias, [])
            if model_id not in ids:
                ids.append(model_id)
            self._whisper_alias_counters.setdefault(alias, 0)
        print(f"Registered whisper-server audio model: {model_id} (server: {server_path})"
              + (f" alias={alias}" if alias else ""))
        return wsm

    def _estimate_gguf_vram_gb(self, path: Optional[str]) -> float:
        """Rough VRAM footprint of a gguf from its on-disk size (weights ~= file)."""
        try:
            if path and os.path.isfile(path):
                return round(os.path.getsize(path) / 1e9 * 1.1, 2)
        except Exception:
            pass
        return 0.0

    def start_whisper_server(self, model_id: str, model_path: str = None,
                             gpu_device: int = None) -> bool:
        """Start a whisper-server RUNNER, treating it as a model load for VRAM
        accounting: estimate its footprint, evict other loaded models to make room,
        then register it in the loaded-model maps so a later load can evict IT in
        turn (and so the dashboard/eviction see its VRAM). 1:1 with its gguf."""
        wsm = self.whisper_servers.get(model_id)
        if wsm is None:
            return False
        ws_key = f"audio:{model_id}"
        # Honor keep_resident (co-residency group): a whisper-server model flagged
        # keep_resident joins the set that routine LRU eviction skips (still
        # last-resort-evictable for a bigger load), same as the STT backends.
        _cfg = self.config.get(ws_key, {}) if isinstance(self.config.get(ws_key), dict) else {}
        _raw = _cfg.get("_raw_cfg", _cfg) if isinstance(_cfg, dict) else {}
        if isinstance(_raw, dict) and _raw.get("keep_resident"):
            self._keep_resident.add(ws_key)
        if wsm.is_running():
            self.models[ws_key] = wsm
            self.models_in_vram.add(ws_key)
            return True
        mp = model_path or getattr(wsm, "_model_path", None)
        gd = gpu_device if gpu_device is not None else getattr(wsm, "_gpu_device", 0)
        needed = self._estimate_gguf_vram_gb(mp)
        if needed > 0:
            # whisper.cpp puts its encoder/decoder compute buffers on the card
            # beside the weights, and the file-size estimate accounts for neither.
            # Reserving the weights alone leaves a start that fits and a
            # transcription that does not.
            needed = round(needed + 0.6, 2)
        if needed > 0 and self._get_free_vram_gb() < needed:
            print(f"Whisper start: need ~{needed:.1f} GB VRAM for '{model_id}' — evicting")
            self._evict_models_for_vram(needed)
        wsm.start(mp, gpu_device=int(gd or 0))
        if not wsm.is_running():
            return False
        # Register it like a loaded model so eviction/accounting can see + evict it.
        self.models[ws_key] = wsm
        self.model_pools.pop(ws_key, None)
        self.active_in_vram = ws_key
        self.current_model_key = ws_key
        self.models_in_vram.add(ws_key)
        if needed > 0:
            self._measured_vram_gb.setdefault(ws_key, needed)
        return True

    def stop_whisper_server(self, model_id: str) -> bool:
        """Stop a whisper-server runner and clear its VRAM accounting (frees VRAM)."""
        wsm = self.whisper_servers.get(model_id)
        ws_key = f"audio:{model_id}"
        was = bool(wsm and wsm.is_running())
        if wsm is not None:
            try:
                wsm.stop()
            except Exception:
                pass
        self.models.pop(ws_key, None)
        self.model_pools.pop(ws_key, None)
        self.models_in_vram.discard(ws_key)
        self._measured_vram_gb.pop(ws_key, None)
        self._keep_resident.discard(ws_key)
        if self.active_in_vram == ws_key:
            self.active_in_vram = None
        if self.current_model_key == ws_key:
            self.current_model_key = None
        return was

    def resolve_whisper_alias(self, name: str) -> Optional[WhisperServerManager]:
        """Return the next round-robin WhisperServerManager for an alias, or None."""
        ids = self.whisper_aliases.get(name)
        if not ids:
            return None
        idx = self._whisper_alias_counters.get(name, 0) % len(ids)
        self._whisper_alias_counters[name] = idx + 1
        return self.whisper_servers.get(ids[idx])

    def resolve_whisper_server_key(self, name: str) -> Optional[str]:
        """The registered whisper-server runner that serves ``name``, or None.

        A whisper-server model is described by TWO models.json rows: a runner
        (``model_path`` + ``server_path`` + ``port``, registered under its
        ``id``) and a model row naming the weights (``path``, no
        ``model_path``), which is skipped at registration as "config, not a
        runner". But it is the model row that gives ``/v1/models`` its id, so a
        client reading the catalogue asks for the weights' name -- and that name
        matched no runner key, no alias, and so no whisper-server at all. The
        request then fell through to the generic audio path, which tried to
        treat ``whisper-large-v3-turbo-q8_0.bin`` as a HuggingFace repo id:

            500 ... is not a local folder and is not a valid model identifier
            listed on 'https://huggingface.co/models'

        So every name that identifies the same weights resolves here: the
        runner's own id, an alias (round-robin across its runners), and the
        weights path by full path, basename, or basename without extension.
        """
        if not name:
            return None
        if name in self.whisper_servers:
            return name
        mid = self.resolve_whisper_alias_model_id(name)
        if mid and mid in self.whisper_servers:
            return mid
        import os as _os
        want = str(name)
        wants = {want, _os.path.basename(want)}
        wants.add(_os.path.splitext(_os.path.basename(want))[0])
        wants = {w for w in wants if w}
        # Prefer an idle runner, so naming the weights load-balances the way an
        # alias does instead of always landing on the first one registered.
        matches = []
        for key, wsm in self.whisper_servers.items():
            mp = getattr(wsm, "_model_path", None)
            if not mp:
                continue
            cands = {str(mp), _os.path.basename(str(mp)),
                     _os.path.splitext(_os.path.basename(str(mp)))[0]}
            if wants & cands:
                matches.append(key)
        if not matches:
            return None
        try:
            idle = [k for k in matches if self.whisper_servers[k].is_idle()]
        except Exception:
            idle = []
        choices = idle or matches
        return choices[0] if len(choices) == 1 else random.choice(choices)

    def resolve_whisper_alias_model_id(self, name: str) -> Optional[str]:
        """Return an idle whisper-server model id for an alias, else a random one."""
        ids = self.whisper_aliases.get(name)
        if not ids:
            return None
        idle_ids = [mid for mid in ids if (self.whisper_servers.get(mid) and self.whisper_servers[mid].is_idle())]
        choices = idle_ids or list(ids)
        if len(choices) == 1:
            return choices[0]
        return random.choice(choices)
    
    def set_tts_model(self, model_name: str, config: Dict = None):
        """Set the text-to-speech model and download/cache it if needed."""
        self.tts_model = model_name
        self._store_type_config("tts", model_name, config)
        self._remember_registered_type(model_name, "tts")

        # Download/cache the model at startup if it's a URL or HF ID
        resolved_model = self.load_model(model_name)
        if resolved_model != model_name:
            # Model was downloaded/cached, update the stored name
            self.tts_model = resolved_model
            self.config[f"tts:{resolved_model}"] = self.config.pop(f"tts:{model_name}")
            print(f"TTS model '{model_name}' cached as: {resolved_model}")
    
    def set_image_model(self, model_name: str, config: Dict = None):
        """Add an image generation model and download/cache it if needed."""
        if model_name not in self.image_models:
            self.image_models.append(model_name)
        self._store_type_config("image", model_name, config)
        self._remember_registered_type(model_name, "image")

        # For image models, we don't download at startup since they may be large
        # and handled by different backends (diffusers vs sd.cpp)
        # The download will happen when the model is first requested
        print(f"Registered image model: {model_name}")
    
    def set_vision_model(self, model_name: str, config: Dict = None):
        """Add a vision model and download/cache it if needed."""
        if model_name not in self.vision_models:
            self.vision_models.append(model_name)
        self._store_type_config("vision", model_name, config)
        self._remember_registered_type(model_name, "vision")

        resolved_model = self.load_model(model_name)
        if resolved_model != model_name:
            idx = self.vision_models.index(model_name)
            self.vision_models[idx] = resolved_model
            self.config[f"vision:{resolved_model}"] = self.config.pop(f"vision:{model_name}")
            print(f"Vision model '{model_name}' cached as: {resolved_model}")

    def set_video_model(self, model_name: str, config: Dict = None):
        """Add a video generation model (t2v / i2v / v2v)."""
        if model_name not in self.video_models:
            self.video_models.append(model_name)
        self._store_type_config("video", model_name, config)
        self._remember_registered_type(model_name, "video")
        print(f"Registered video model: {model_name}")

    def set_audio_gen_model(self, model_name: str, config: Dict = None):
        """Add a music/audio generation model (MusicGen, AudioLDM2, …)."""
        if model_name not in self.audio_gen_models:
            self.audio_gen_models.append(model_name)
        self._store_type_config("audio_gen", model_name, config)
        self._remember_registered_type(model_name, "audio_gen")
        print(f"Registered audio-gen model: {model_name}")

    def set_embedding_model(self, model_name: str, config: Dict = None):
        """Add a text/image embedding model."""
        if model_name not in self.embedding_models:
            self.embedding_models.append(model_name)
        self._store_type_config("embedding", model_name, config)
        self._remember_registered_type(model_name, "embedding")
        print(f"Registered embedding model: {model_name}")

    def set_spatial_model(self, model_name: str, config: Dict = None):
        """Add a depth estimation / segmentation / object detection model."""
        if model_name not in self.spatial_models:
            self.spatial_models.append(model_name)
        self._store_type_config("spatial", model_name, config)
        self._remember_registered_type(model_name, "spatial")
        print(f"Registered spatial model: {model_name}")

    def _alias_from_config(self, alias: str) -> Optional[str]:
        """The ``path`` of a models.json entry whose ``alias`` is ``alias``.

        Reads the config file's current contents rather than the registry
        built at startup, so an entry added while the server runs can still be
        resolved. Returns None when nothing matches, which leaves the caller's
        existing behaviour untouched.
        """
        want = str(alias or "").strip().lower()
        if not want:
            return None
        try:
            from codai.admin.routes import config_manager
            md = getattr(config_manager, "models_data", {}) or {}
        except Exception:
            return None
        for section, entries in (md or {}).items():
            if not isinstance(entries, list):
                continue
            for e in entries:
                if not isinstance(e, dict):
                    continue
                if str(e.get("alias") or "").strip().lower() != want:
                    continue
                # A parked entry is not servable, and resolving its alias would
                # defeat the parking.
                if e.get("enabled") is False:
                    return None
                target = e.get("path") or e.get("model_path")
                if target and str(target).strip().lower() != want:
                    return str(target)
        return None

    def _sibling_model_key(self, model_type, resolved_name, requested_id):
        """A per-entry key when several configs share one weights path.

        Returns ``"<kind>:<alias>"`` when ALL of:

        * the caller named something (``requested_id``),
        * two or more distinct aliases point at ``resolved_name``,
        * ``requested_id`` is one of them.

        Otherwise None, and the caller keeps the ordinary path-based key. That
        narrowness is the point: one model with an alias, or a request that
        names the path, must behave exactly as before.
        """
        if not requested_id:
            return None
        want = str(resolved_name or "").strip()
        if not want:
            return None
        aliases = set()
        for _k, _c in (self.config or {}).items():
            if not isinstance(_c, dict):
                continue
            target = str(_c.get("path") or _c.get("model_path") or "").strip()
            alias = str(_c.get("alias") or "").strip()
            if alias and target == want:
                aliases.add(alias)
        if len(aliases) < 2 or requested_id not in aliases:
            return None
        return f"{(model_type or 'text')}:{requested_id}"

    def _store_type_config(self, kind: str, model_name: str, config: Dict = None):
        """Store a model's config under its type key, and under its ALIAS too.

        ``self.config`` is keyed ``<kind>:<model_name>`` where model_name is the
        weights path -- so two entries that share one path overwrite each
        other and only the last survives. That is not a corner case: it is how
        a base checkpoint is served under several configurations (lisa /
        lisa-32k differ only in context; LTX-2.3-10Eros / -PinkCherry differ
        only in which GGUF is their transformer).

        Measured 2026-10-27: a request for LTX-2.3-10Eros loaded PinkCherry's
        15.9 GB transformer, because PinkCherry comes second in models.json
        and had clobbered the shared key -- while being DISABLED, which should
        have kept it out of the registry altogether.

        So an entry carrying an alias is stored under that alias as well. The
        path key keeps its existing meaning (last writer wins, which is what
        every caller that knows only a path expects) and the alias key makes
        the sibling reachable by the only name that distinguishes it.
        """
        cfg = config or {}
        self.config[f"{kind}:{model_name}"] = cfg
        alias = str((cfg or {}).get("alias") or "").strip()
        if alias and alias != model_name:
            self.config[f"{kind}:{alias}"] = cfg

    def set_model_alias(self, alias: str, model_name: str):
        """Register an alias for a model."""
        self.model_aliases[alias] = model_name
        for model_type in self._registered_types_for(model_name):
            self._remember_registered_type(alias, model_type)

    def _resolve_config_key(self, name) -> Optional[str]:
        """Return the ACTUAL ``self.config`` key holding this model's config, tolerant
        of the id form the caller used (exact id → alias map → basename /
        basename-without-extension). Returns None when no entry matches.

        Writers (e.g. ``record_vram_delta``) MUST persist under this canonical key,
        not the raw request id: an on-demand load arrives as a *basename* while the
        real entry is keyed by full path, so writing measured fields under the
        basename creates a SECOND, stripped entry (only the measured_* keys, no
        mmproj / n_ctx / parser). ``_config_for_model``'s exact-match then finds that
        stripped basename entry FIRST on the next load and silently drops mmproj —
        the vision projector never loads and the model answers from text alone."""
        if not name:
            return None
        if self.config.get(name):
            return name
        target = self.model_aliases.get(name)
        if target and target != name and self.config.get(target):
            return target
        # Typed entries are keyed "<kind>:<name>" (see _store_type_config), so a
        # plain lookup by alias or path misses every non-text model -- and the
        # basename fallback below misses too, because "video:LTX-2.3-PinkCherry"
        # has no slash and basename() returns the WHOLE prefixed string.
        #
        # Measured 2026-10-28: _config_for_model('LTX-2.3-PinkCherry') returned
        # {} on a card that plainly had sequential_text_encoder=True, so the
        # feature logged "not enabled" and no per-model video/image setting was
        # reachable by the only name that distinguishes a multi-config sibling.
        # The kinds this name is actually registered as come first, so a path
        # registered under two types resolves to one of ITS types rather than
        # whichever the fixed order happened to name.
        _kinds = []
        try:
            _kinds = sorted(self._registered_types_for(name) or ())
        except Exception:
            _kinds = []
        for _kind in _kinds + ["text", "image", "video", "audio", "tts",
                               "vision", "audio_gen", "embedding", "spatial"]:
            for _n in (name, target):
                if _n and self.config.get(f"{_kind}:{_n}"):
                    return f"{_kind}:{_n}"
        import os
        base = os.path.basename(str(name))
        base_noext = base[:-5] if base.endswith(".gguf") else base
        for key, kcfg in self.config.items():
            if not kcfg:
                continue
            kbase = os.path.basename(str(key))
            kbase_noext = kbase[:-5] if kbase.endswith(".gguf") else kbase
            if kbase == base or kbase_noext == base_noext:
                return key
        return None

    def _config_for_model(self, name) -> dict:
        """Per-model config dict, tolerant of the id form the caller used.

        ``self.config`` is keyed by the registration id (usually the model's full
        path), but on-demand loads often arrive as a *basename* (e.g.
        ``gemma-…​.gguf``). A bare ``self.config.get(basename)`` then misses and
        returns ``{}``, so every per-model setting (n_ctx, flash_attn, parser,
        cache quant, …) is silently dropped and global defaults are used. Resolve
        through: exact id → alias map → basename / basename-without-extension."""
        if not name:
            return {}
        key = self._resolve_config_key(name)
        if key is not None:
            return self.config.get(key) or {}
        return {}
    
    def set_assigned_models(self, keys) -> None:
        """Restrict list_models() to the front-assigned subset (route-keys: alias /
        path / id). None = no restriction."""
        self._assigned_model_keys = set(keys) if keys is not None else None

    def _entry_assigned(self, m) -> bool:
        """True if a models.json entry is assigned to this engine (or no restriction)."""
        if self._assigned_model_keys is None:
            return True
        if isinstance(m, str):
            rk = m
        elif isinstance(m, dict):
            rk = m.get("alias") or m.get("path") or m.get("id")
        else:
            return True
        return rk in self._assigned_model_keys

    def get_all_allowed_identifiers(self) -> set:
        """
        Return the set of all model names, aliases, and identifiers that are
        valid for API requests.
        """
        allowed = set()

        # Default / text model
        if self.default_model:
            allowed.add(self.default_model)
            short = self.default_model.split("/")[-1] if "/" in self.default_model else self.default_model
            allowed.add(short)
            allowed.add("default")

        # Audio models
        if self.audio_models:
            allowed.add("audio")
            for m in self.audio_models:
                allowed.add(m)
                allowed.add(f"audio:{m}")
        for alias in self.whisper_aliases:
            allowed.add(alias)
            allowed.add(f"audio:{alias}")

        # TTS model
        if self.tts_model:
            allowed.add("tts")
            allowed.add(self.tts_model)
            allowed.add(f"tts:{self.tts_model}")

        # Image models
        if self.image_models:
            allowed.add("image")
            for m in self.image_models:
                allowed.add(m)
                allowed.add(f"image:{m}")

        # Vision models
        if self.vision_models:
            allowed.add("vision")
            for m in self.vision_models:
                allowed.add(m)
                allowed.add(f"vision:{m}")

        # Video models
        if self.video_models:
            allowed.add("video")
            for m in self.video_models:
                allowed.add(m)
                allowed.add(f"video:{m}")

        # Audio generation models
        if self.audio_gen_models:
            allowed.add("audio_gen")
            for m in self.audio_gen_models:
                allowed.add(m)
                allowed.add(f"audio_gen:{m}")

        # Embedding models
        if self.embedding_models:
            allowed.add("embedding")
            for m in self.embedding_models:
                allowed.add(m)
                allowed.add(f"embedding:{m}")

        # Spatial models (depth estimation, segmentation, detection)
        if self.spatial_models:
            allowed.add("spatial")
            for m in self.spatial_models:
                allowed.add(m)
                allowed.add(f"spatial:{m}")

        # Custom aliases
        for alias in self.model_aliases:
            allowed.add(alias)

        # Also include all models from config (covers configured-but-not-yet-loaded models)
        try:
            from codai.admin.routes import config_manager
            if config_manager is not None:
                md = config_manager.models_data
                for cat in ("text_models", "image_models", "audio_models",
                            "gguf_models", "tts_models", "vision_models",
                            "video_models", "audio_gen_models", "embedding_models",
                            "spatial_models"):
                    for m in md.get(cat, []):
                        if isinstance(m, str):
                            mid = m
                        elif m.get("backend") == "whisper-server":
                            mid = m.get("id") or ""
                        else:
                            mid = m.get("alias") or m.get("path") or m.get("id") or ""
                        raw = (m if isinstance(m, str) else m.get("path") or m.get("id") or "")
                        alias = "" if isinstance(m, str) else (m.get("alias") or "")
                        vals = [mid, raw]
                        if alias:
                            vals.append(alias)
                        for val in vals:
                            if val:
                                allowed.add(val)
                                short = val.split("/")[-1] if "/" in val else val
                                allowed.add(short)
                                # list_models advertises a gguf's filename WITHOUT
                                # the .gguf extension as an id (its auto-alias), so
                                # accept that name too — otherwise a request using
                                # the id from /v1/models is rejected as not allowed.
                                if short.lower().endswith(".gguf"):
                                    allowed.add(short[:-5])
        except Exception:
            pass

        return allowed

    def get_registered_model_type(self, name: str) -> Optional[str]:
        """
        Return the type a model is registered under ("text", "image", "audio",
        "tts", "vision", "video", "audio_gen", "embedding"), or None if unknown.
        Short-name (filename) matching is used so full paths resolve correctly.
        """
        def _matches(registered: str) -> bool:
            if name == registered:
                return True
            n_short = name.split("/")[-1] if "/" in name else name
            r_short = registered.split("/")[-1] if "/" in registered else registered
            return n_short == r_short

        requested_type = self._requested_type_from_registered_types(name)
        if requested_type:
            return requested_type
        if self._registered_types_for(name):
            return None

        if self.default_model and _matches(self.default_model):
            return "text"
        for m in self.image_models:
            if _matches(m):
                return "image"
        for m in self.audio_models:
            if _matches(m):
                return "audio"
        if self.tts_model and _matches(self.tts_model):
            return "tts"
        for m in self.vision_models:
            if _matches(m):
                return "vision"
        for m in self.video_models:
            if _matches(m):
                return "video"
        for m in self.audio_gen_models:
            if _matches(m):
                return "audio_gen"
        for m in self.embedding_models:
            if _matches(m):
                return "embedding"
        for m in self.spatial_models:
            if _matches(m):
                return "spatial"
        return None

    def _remember_registered_type(self, name: str, model_type: str) -> None:
        """Remember every configured type for a model identifier and short name."""
        if not name or not model_type:
            return
        for key in {name, name.split("/")[-1] if "/" in name else name}:
            self.model_registered_types.setdefault(key, set()).add(model_type)

    def _registered_types_for(self, name: str) -> Set[str]:
        """Return all configured types for a model identifier or its short name."""
        if not name:
            return set()
        short = name.split("/")[-1] if "/" in name else name
        types = set(self.model_registered_types.get(name, set()))
        types.update(self.model_registered_types.get(short, set()))
        for key, vals in self.model_registered_types.items():
            key_short = key.split("/")[-1] if "/" in key else key
            if key == name or key_short == short:
                types.update(vals)
        # Live admin saves update models.json/config_manager immediately, but an
        # already-running manager may not have had every category re-registered.
        # Treat the saved config as authoritative so entries with model_types like
        # text+image don't get rejected just because the image registration won.
        types.update(self._registered_types_from_config(name))
        return types

    def _registered_types_from_config(self, name: str) -> Set[str]:
        """Infer all configured types for a model from config_manager.models_data."""
        cat_type = {
            "text_models": "text",
            "gguf_models": "text",
            "vision_models": "vision",
            "image_models": "image",
            "audio_models": "audio",
            "tts_models": "tts",
            "video_models": "video",
            "audio_gen_models": "audio_gen",
            "embedding_models": "embedding",
            "spatial_models": "spatial",
        }
        cfg_cat_type = {
            "text_models": "text",
            "gguf_models": "text",
            "vision_models": "vision",
            "image_models": "image",
            "audio_models": "audio",
            "tts_models": "tts",
            "video_models": "video",
            "audio_gen_models": "audio_gen",
            "embedding_models": "embedding",
            "spatial_models": "spatial",
        }
        found: Set[str] = set()
        short = name.split("/")[-1] if "/" in name else name
        try:
            from codai.admin.routes import config_manager
            md = config_manager.models_data if config_manager is not None else {}
        except Exception:
            return found
        for cat, entries in md.items():
            default_type = cat_type.get(cat)
            if not default_type:
                continue
            for entry in entries or []:
                if isinstance(entry, str):
                    vals = [entry]
                    entry_types = [default_type]
                else:
                    raw = entry.get("path") or entry.get("id") or ""
                    alias = entry.get("alias") or ""
                    vals = [raw, alias]
                    raw_types = entry.get("model_types") or [entry.get("model_type") or cat]
                    entry_types = [cfg_cat_type.get(t, default_type) for t in raw_types if cfg_cat_type.get(t, default_type)]
                for val in vals:
                    if not val:
                        continue
                    val_short = val.split("/")[-1] if "/" in val else val
                    if val == name or val_short == short:
                        found.update(entry_types)
        return found

    def _requested_type_from_registered_types(self, name: str) -> Optional[str]:
        """Return a single registered type only when the model is not multi-type."""
        types = self._registered_types_for(name)
        return next(iter(types)) if len(types) == 1 else None

    def model_supports_type(self, name: str, model_type: Optional[str]) -> bool:
        """True when a configured multi-type model supports the requested type."""
        if not model_type:
            return True
        types = self._registered_types_for(name)
        if model_type in types:
            return True
        return model_type == "text" and "vision" in types

    def _config_for_model_key(self, model_key: str,
                              requested_id: str = None) -> Dict[str, Any]:
        """Return config for a key, falling back to compatible multi-type keys.

        ``requested_id`` is the id the caller actually asked for, before alias
        resolution, and it is the ONLY thing that separates sibling entries
        sharing one weights path. _get_model_used_vram_gb already disambiguates
        this way (lisa vs lisa-32k, 178000 ctx vs 32768 of the same file); the
        config used to LOAD the model did not, so it picked whichever sibling
        happened to register the path.

        Measured 2026-10-27: LTX-2.3-10Eros and LTX-2.3-PinkCherry both point
        at diffusers/LTX-2.3-Diffusers, differing only in which GGUF is their
        transformer. A request for 10Eros collapsed to the shared path and
        loaded PinkCherry's 15.9 GB checkpoint -- the wrong model entirely,
        and silently, since both are "valid" configs for that path.
        """
        if requested_id:
            for _k, _c in (self.config or {}).items():
                if isinstance(_c, dict) and _c.get("alias") == requested_id:
                    return _c
        cfg = self.config.get(model_key, {})
        if cfg:
            return cfg
        if ":" in model_key:
            _, bare = model_key.split(":", 1)
            return self.config.get(bare, {})
        bare = model_key
        for prefix in ("vision", "image", "audio", "tts", "video", "audio_gen", "embedding", "spatial"):
            cfg = self.config.get(f"{prefix}:{bare}", {})
            if cfg:
                return cfg
        # Basename/alias fallback (mirrors _config_for_model): an on-demand load
        # arrives as a basename while the entry is keyed by full path. Without this
        # the caller gets {} and any writeback creates a stripped duplicate entry
        # that later shadows the real config (mmproj/n_ctx dropped).
        key = self._resolve_config_key(model_key)
        if key is not None:
            return self.config.get(key) or {}
        return {}

    def is_allowed_model(self, requested_or_resolved: str, model_type: str = None) -> bool:
        """
        Check if a model name (raw request value *or* resolved name) is one of
        the models registered via the command line or their aliases.

        Args:
            requested_or_resolved: The model name/path/alias to check.
            model_type: Optional type hint ("image", "text", "audio", "tts",
                        "vision").  When provided the check is scoped to that
                        type first; if it fails it still falls back to the
                        full allowed set.

        Returns:
            True if the model is registered/allowed, False otherwise.
        """
        if not requested_or_resolved:
            return False

        # ds4-served DeepSeek V4 has no models.json entry; accept it for text when
        # the ds4 worker is enabled and the name matches.
        if model_type in (None, "text") and ds4_should_handle(requested_or_resolved):
            return True

        # colibri-served GLM-5.2 likewise has no models.json entry when addressed by
        # its model_id alias; accept it for text when colibri is enabled and matches.
        if model_type in (None, "text") and colibri_should_handle(requested_or_resolved):
            return True

        # k3 (kimi-k3-in-c) served Kimi-K3, same story: accept for text when it matches.
        if model_type in (None, "text") and k3_should_handle(requested_or_resolved):
            return True

        # ktransformers (SGLang) served models: accept for text when kt is the resolver's
        # pick (explicit backend:kt pin or the kt model_id alias).
        if model_type in (None, "text") and kt_should_handle(requested_or_resolved):
            return True

        # vLLM served models: accept for text when vllm is the resolver's pick
        # (explicit backend:vllm pin or the vllm model_id alias).
        if model_type in (None, "text") and vllm_should_handle(requested_or_resolved):
            return True

        # If a model_type is specified, reject models registered under a
        # different type (e.g. an image GGUF requested via /v1/chat/completions).
        if model_type:
            registered_types = self._registered_types_for(requested_or_resolved)
            if registered_types and not self.model_supports_type(requested_or_resolved, model_type):
                return False
            registered_type = self.get_registered_model_type(requested_or_resolved)
            if registered_type is not None and registered_type != model_type:
                # "vision" models are acceptable for "text" endpoints (multimodal)
                if not (model_type == "text" and registered_type == "vision"):
                    return False

        # Quick check against the full set of allowed identifiers
        allowed = self.get_all_allowed_identifiers()
        if requested_or_resolved in allowed:
            return True

        # A model named by URL is registered under the file the URL was
        # downloaded to (set_default_model renames it once fetched), while its
        # alias still points at the URL. Without this, the first request after
        # the download loaded the model and every later one was refused with
        #   Model '<url>' is not available. Use one of: <cache file>, ...
        # -- on a rented pod, after paying for the boot (Aruba, 2026-12-15).
        if requested_or_resolved.lower().startswith(("http://", "https://")):
            from codai.models.cache import url_cache_filename
            cached = url_cache_filename(requested_or_resolved)
            if any(a == cached or a.endswith("/" + cached) for a in allowed):
                return True

        # Also accept prefixed forms that the caller may have built
        if model_type and model_type != "text":
            prefixed = f"{model_type}:{requested_or_resolved}"
            if prefixed in allowed:
                return True

        # Short-name match: compare the last path component of the request
        # against all allowed identifiers
        req_short = requested_or_resolved.split("/")[-1] if "/" in requested_or_resolved else None
        if req_short and req_short in allowed:
            return True

        # Reverse short-name match: check if any allowed identifier ends with
        # the same filename as the request
        if req_short:
            for a in allowed:
                a_short = a.split("/")[-1] if "/" in a else a
                if a_short == req_short:
                    return True

        return False
    
    def get_model_for_request(self, requested_model: str):
        """Get the appropriate model manager for a request based on model name."""
        global global_args
        
        # Resolve custom aliases first. Keep the id the caller asked for:
        # sibling configs sharing one weights file (lisa / lisa-32k) are only
        # told apart by it, and this is the path text generation takes.
        _requested_id = requested_model
        if requested_model in self.model_aliases:
            requested_model = self.model_aliases[requested_model]
        # Never hand out a model that is being evicted (see _leaving_mark).
        self._wait_while_leaving(requested_model, _requested_id)
        
        # Handle empty or "default" model names
        if not requested_model or requested_model == "default":
            if self.default_model:
                if self.default_model in self.models:
                    return self._get_least_busy_instance(self.default_model)
                return self._load_default_model()
            return None

        # Handle "audio" alias
        if requested_model == "audio":
            if self.audio_models:
                key = f"audio:{self.audio_models[0]}"
                if key in self.models:
                    return self._get_least_busy_instance(key)
            return None

        # Handle "image" alias
        if requested_model == "image":
            if self.image_models:
                key = f"image:{self.image_models[0]}"
                if key in self.models:
                    return self._get_least_busy_instance(key)
            return None

        # Handle "tts" alias
        if requested_model == "tts":
            if self.tts_model:
                key = f"tts:{self.tts_model}"
                if key in self.models:
                    return self._get_least_busy_instance(key)
            return None

        # Handle prefixed models
        if requested_model.startswith("audio:"):
            key = f"audio:{requested_model[6:]}"
            if key in self.models:
                return self._get_least_busy_instance(key)
            return None

        if requested_model.startswith("tts:"):
            key = f"tts:{requested_model[4:]}"
            if key in self.models:
                return self._get_least_busy_instance(key)
            return None

        if requested_model.startswith("vision:") or requested_model.startswith("image:"):
            image_name = requested_model[7:] if requested_model.startswith("vision:") else requested_model[6:]
            key = f"image:{image_name}"
            if key in self.models:
                return self._get_least_busy_instance(key)
            return None

        # Check if it's the default model
        if self.default_model and (requested_model == self.default_model or
                                    requested_model.endswith(self.default_model.split("/")[-1])):
            if self.default_model in self.models:
                return self._get_least_busy_instance(self.default_model)
            return self._load_default_model()

        # Check if any loaded model matches
        for key in self.models:
            if requested_model in key or key.endswith(requested_model.split("/")[-1]):
                return self._get_least_busy_instance(key)
        
        # Validate the model is allowed before attempting to load it.
        # This prevents loading arbitrary models not registered via command line.
        if not self.is_allowed_model(requested_model):
            print(f"Model '{requested_model}' is not an allowed model. Rejecting request.")
            return None
        
        # Model not found but allowed - try to load it
        return self._load_model_by_name(requested_model, requested_id=_requested_id)
    
    def resolve_model_name(self, requested_model: str) -> Optional[str]:
        """
        Resolve a model name to its canonical form.
        
        Handles:
        - Aliases ("default", "image", "audio", "tts")
        - Custom aliases from model_aliases dict
        - Prefixed models ("image:", "audio:", "tts:", "vision:")
        - Default model resolution
        
        Returns the canonical model name/path, or None if not resolvable.
        """
        # Handle None or empty
        if not requested_model:
            return self.default_model
        
        # Resolve custom aliases first
        if requested_model in self.model_aliases:
            requested_model = self.model_aliases[requested_model]
        
        # Handle "default" alias
        if requested_model == "default":
            return self.default_model
        
        # Handle "audio" alias
        if requested_model == "audio":
            return f"audio:{self.audio_models[0]}" if self.audio_models else None
        
        # Handle "image" alias
        if requested_model == "image":
            return f"image:{self.image_models[0]}" if self.image_models else None
        
        # Handle "tts" alias
        if requested_model == "tts":
            return f"tts:{self.tts_model}" if self.tts_model else None
        
        # Handle "vision" alias
        if requested_model == "vision":
            return f"image:{self.vision_models[0]}" if self.vision_models else None

        # Handle "video" alias
        if requested_model == "video":
            return f"video:{self.video_models[0]}" if self.video_models else None

        # Handle prefixed models - normalize them
        if requested_model.startswith("audio:"):
            return requested_model
        if requested_model.startswith("tts:"):
            return requested_model
        if requested_model.startswith("video:"):
            return requested_model
        if requested_model.startswith("image:") or requested_model.startswith("vision:"):
            # Normalize vision: to image:
            if requested_model.startswith("vision:"):
                return f"image:{requested_model[7:]}"
            return requested_model
        
        # Check if it matches the default model (with or without path)
        if self.default_model:
            if requested_model == self.default_model:
                return self.default_model
            # Check if it's a short name match
            if requested_model.endswith(self.default_model.split("/")[-1]) or \
               self.default_model.endswith(requested_model.split("/")[-1]):
                return self.default_model
        
        # Check if it matches any loaded model key
        for key in self.models.keys():
            if requested_model in key or key.endswith(requested_model.split("/")[-1]):
                return key
        
        # Return as-is if no resolution
        return requested_model
    
    def get_currently_loaded_model_name(self) -> Optional[str]:
        """
        Get the canonical name of the model currently loaded in VRAM.

        Returns the model key from self.models if any model is loaded,
        or None if no models are loaded.
        """
        if not self.models:
            return None

        # If we have a tracked current model, return it
        if self.current_model_key and self.current_model_key in self.models:
            return self.current_model_key

        # Otherwise return the first loaded model (there should only be one in ondemand mode)
        return list(self.models.keys())[0] if self.models else None

    def get_cached_model_path(self, model_path: str) -> Optional[str]:
        """
        Check if a model is already cached.

        This is a proxy method to the cache module function.
        Returns the cached path if the model is cached, None otherwise.
        """
        return get_cached_model_path(model_path)

    def get_model_cache_dir(self) -> str:
        """
        Get the model cache directory.

        This is a proxy method to the cache module function.
        Returns the path to the model cache directory.
        """
        return get_model_cache_dir()

    def load_model(self, model_path: str, cache_dir: Optional[str] = None, file_pattern: str = '.gguf') -> Optional[str]:
        """
        Load a model with intelligent caching and resolution.

        Handles local files, URLs, and HuggingFace model IDs.
        Returns the resolved model path or identifier.
        """
        from codai.models.cache import is_huggingface_model_id

        # 0. A model pinned to a REMOTE backend has no local weights, by
        # definition. Resolving one here downloads something this install will
        # never run, and for a name that is not a repo id it used to reach
        # requests.get and raise -- which crash-looped an engine into
        # quarantine over a catalogue entry (see codai/models/cache for the
        # incident).
        #
        # This is also what lets ONE catalogue entry serve both kinds of
        # install: the same `vision_models` row runs on rented pods where it is
        # pinned `backend: runpod`, and loads locally on a box with a GPU where
        # it is not. The pin is the whole difference, and the section a model
        # is listed in must not override it.
        pin = ""
        try:
            entry = _model_entry_for(model_path) or {}
            pin = str(entry.get("backend") or "").strip().lower()
        except Exception:
            pin = ""
        if pin in _REMOTE_BACKENDS:
            print(f"[models] {model_path!r} is pinned to {pin!r}, which serves it "
                  f"elsewhere — not resolving local weights for it", flush=True)
            return model_path

        # 1. Check if it's a local file
        if os.path.isfile(model_path):
            print(f"Using local model: {model_path}")
            return model_path

        # 2. Check if it's a URL
        if model_path.startswith('http://') or model_path.startswith('https://'):
            print(f"Loading model from URL: {model_path}")
            return load_model(model_path, cache_dir, file_pattern)

        # 3. Check if it's a HuggingFace model ID
        if is_huggingface_model_id(model_path):
            # For diffusers models (most image models), return the identifier
            # The actual loading will be handled by the specific backend (diffusers, sd.cpp, etc.)
            print(f"Using HuggingFace model: {model_path}")
            return model_path

        # 4. Try as a generic model identifier with caching
        print(f"Resolving model: {model_path}")
        cached_path = get_cached_model_path(model_path)
        if cached_path:
            print(f"Using cached model: {cached_path}")
            return cached_path

        # 5. Try to download it
        return load_model(model_path, cache_dir, file_pattern)

    
    def _move_model_to_cpu(self, model_key: str):
        """
        Move a model from VRAM to CPU RAM (for loadswap mode).
        
        The model stays in self.models but is moved to CPU so it doesn't
        consume VRAM. It can be moved back to VRAM later.
        """
        model_obj = self.models.get(model_key)
        if model_obj is None:
            return
        
        print(f"Moving model '{model_key}' from VRAM to CPU RAM...")
        
        try:
            import torch
            
            # Case 1: ModelManager with a backend
            if isinstance(model_obj, ModelManager) and model_obj.backend is not None:
                backend = model_obj.backend
                if hasattr(backend, 'model') and backend.model is not None:
                    if hasattr(backend.model, 'to'):
                        try:
                            backend.model.to('cpu')
                            print(f"  Moved backend model to CPU")
                        except Exception as e:
                            print(f"  Warning: Could not move backend model to CPU: {e}")
                    # For llama-cpp-python models, we can't move to CPU easily
                    # They stay in memory but we track them
            
            # Case 2: Diffusers pipeline (has 'to' method)
            elif hasattr(model_obj, 'to') and callable(getattr(model_obj, 'to')):
                try:
                    model_obj.to('cpu')
                    print(f"  Moved diffusers pipeline to CPU")
                except Exception as e:
                    print(f"  Warning: Could not move pipeline to CPU: {e}")
            
            # Case 3: Object with a model attribute
            elif hasattr(model_obj, 'model') and model_obj.model is not None:
                if hasattr(model_obj.model, 'to'):
                    try:
                        model_obj.model.to('cpu')
                        print(f"  Moved inner model to CPU")
                    except Exception as e:
                        print(f"  Warning: Could not move inner model to CPU: {e}")
            
            # Clear CUDA cache after moving to CPU
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            
            gc.collect()
            
        except ImportError:
            print(f"  Warning: torch not available, cannot move model to CPU")
        except Exception as e:
            print(f"  Warning during CPU offload of '{model_key}': {e}")
    
    def _move_model_to_vram(self, model_key: str):
        """
        Move a model from CPU RAM back to VRAM (for loadswap mode).
        """
        model_obj = self.models.get(model_key)
        if model_obj is None:
            return
        
        print(f"Moving model '{model_key}' from CPU RAM to VRAM...")
        
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Case 1: ModelManager with a backend
            if isinstance(model_obj, ModelManager) and model_obj.backend is not None:
                backend = model_obj.backend
                if hasattr(backend, 'model') and backend.model is not None:
                    if hasattr(backend.model, 'to'):
                        try:
                            backend.model.to(device)
                            print(f"  Moved backend model to {device}")
                        except Exception as e:
                            print(f"  Warning: Could not move backend model to {device}: {e}")
            
            # Case 2: Diffusers pipeline
            elif hasattr(model_obj, 'to') and callable(getattr(model_obj, 'to')):
                try:
                    model_obj.to(device)
                    print(f"  Moved diffusers pipeline to {device}")
                except Exception as e:
                    print(f"  Warning: Could not move pipeline to {device}: {e}")
            
            # Case 3: Object with a model attribute
            elif hasattr(model_obj, 'model') and model_obj.model is not None:
                if hasattr(model_obj.model, 'to'):
                    try:
                        model_obj.model.to(device)
                        print(f"  Moved inner model to {device}")
                    except Exception as e:
                        print(f"  Warning: Could not move inner model to {device}: {e}")
            
        except ImportError:
            print(f"  Warning: torch not available, cannot move model to VRAM")
        except Exception as e:
            print(f"  Warning during VRAM load of '{model_key}': {e}")

    @staticmethod
    def _cross_gpu_pooling_enabled() -> bool:
        """True when cross-backend GPU pooling (offload.gpu_split) is on, so a model
        may span several cards and free-VRAM/eviction math must sum across them."""
        try:
            from codai.api.state import get_global_args
            return bool(getattr(get_global_args(), "gpu_split", False))
        except Exception:
            return False

    def _estimate_tracked_vram_gb(self) -> float:
        """Sum the estimated VRAM footprint of every currently-tracked model.

        Used to detect UNTRACKED in-use VRAM (a teardown leak): if the card reports
        far more VRAM in use than this accounts for, something dropped a model's
        registry entry but left its GPU tensors resident (e.g. activations pinned by
        an exception traceback). Offloaded models over-report here (their full
        footprint vs the small GPU-resident slice), which only makes the check
        CONSERVATIVE — it never false-positives on a legitimately offloaded model."""
        total = 0.0
        for key in list(self.models.keys()):
            try:
                total += self._get_model_used_vram_gb(key)
            except Exception:
                pass
        # A load in progress isn't in self.models yet but its weights are already
        # streaming onto the card — count the reservation so the orphan check
        # doesn't call an in-flight load a teardown leak.
        for key, gb in list(self._loading_reservations.items()):
            if key not in self.models:
                total += gb
        return total

    _engine_device_cache: Optional[str] = None

    @classmethod
    def engine_device_desc(cls) -> str:
        """Human name of this engine's compute device ("GPU RTX 3090",
        "GPU Vulkan/AMD", "CPU"). torch is only consulted when ALREADY imported
        — the GGUF engines must not pull in a ~1 GB torch just for a label."""
        if cls._engine_device_cache is not None:
            return cls._engine_device_cache
        import os
        import sys
        desc = None
        if 'torch' in sys.modules:
            try:
                _t = sys.modules['torch']
                if _t.cuda.is_available():
                    desc = f"GPU {_t.cuda.get_device_name(0)}"
            except Exception:
                pass
        if desc is None:
            be = (os.environ.get("CODERAI_ENGINE_BACKEND") or "").lower()
            if 'vulkan' in be or 'radeon' in be or 'amd' in be:
                desc = "GPU Vulkan/AMD"
            elif be in ('nvidia', 'cuda'):
                desc = "GPU CUDA"
            else:
                desc = "CPU"
        cls._engine_device_cache = desc
        return desc

    def device_for_model(self, name) -> Optional[str]:
        """Device description for a model in any id form (key, path, basename)."""
        if not name:
            return None
        n = str(name)
        d = self.model_devices.get(n)
        if d:
            return d
        import os
        base = os.path.basename(n)
        base_noext = base[:-5] if base.lower().endswith('.gguf') else base
        for k, v in self.model_devices.items():
            kb = os.path.basename(str(k).split(':', 1)[-1])
            kb_noext = kb[:-5] if kb.lower().endswith('.gguf') else kb
            if kb == base or kb_noext == base_noext:
                return v
        return None

    def note_loading(self, model_key: str, gb: float = 0.0) -> None:
        """Reserve VRAM for a load that is about to start (see
        _loading_reservations). Pass the model's estimate, or 0 to look it up."""
        try:
            if not gb or gb <= 0:
                gb = self._get_model_used_vram_gb(model_key)
            if gb and gb > 0:
                self._loading_reservations[model_key] = float(gb)
            # Remember when this load began. Load time is the number everyone
            # actually waits on -- one production day spent 2h04m of 21h30m
            # inside loads -- and it cannot be recovered after the fact.
            self._load_started[model_key] = time.monotonic()
        except Exception:
            pass

    def clear_loading(self, model_key: str) -> None:
        """Drop a load reservation (call from finally once the model is
        registered in self.models — or the load failed)."""
        self._loading_reservations.pop(model_key, None)

    def sweep_orphan_vram(self, context: str = "") -> None:
        """Reclaim any UNREFERENCED orphaned GPU memory and surface a diagnostic for
        the referenced kind. gc.collect() makes a just-dropped-but-not-collected
        pipeline collectable; empty_cache() returns it to the driver. A referenced
        leak can't be freed here (it must be fixed at its source) but is announced so
        a mystery OOM is traceable. Cheap; safe to call before every load."""
        import gc as _gc
        for _ in range(2):
            _gc.collect()
        try:
            import torch as _t
            if not _t.cuda.is_available():
                return
            _t.cuda.synchronize()
            _t.cuda.empty_cache()
        except Exception:
            return
        try:
            from codai.models.gpu_query import visible_gpu_memory
            gpus = visible_gpu_memory() or []
            if not gpus:
                return
            used_gb = sum(d["total"] - d["free"] for d in gpus) / 1e9
            tracked_gb = self._estimate_tracked_vram_gb()
            # ~1 GB driver/context baseline + slack before we call it a leak.
            orphan_gb = used_gb - tracked_gb - 1.0
            if orphan_gb > 2.0:
                print(f"  [vram]{(' ' + context) if context else ''} {used_gb:.1f} GB "
                      f"in use but tracked models account for only {tracked_gb:.1f} GB "
                      f"— ~{orphan_gb:.1f} GB untracked (teardown leak; not freeable "
                      f"here — referenced elsewhere)")
        except Exception:
            pass

    def _quant_signature(self, cfg: dict) -> str:
        """Hash of the settings that decide how much of the card a load needs.

        Weights-and-KV, not weights alone: a measurement taken under one KV
        configuration says nothing about another, and a stale one is worse than
        none because the learned GPU-layer split is reused as a cap.

        Deliberately does NOT include the model name. The signature is stored
        on one model's own entry, so identity is already implied -- and the
        two call sites do not have the same name to hand: the reader has a
        resolved path, the writer has only a config key. Hashing a name they
        derive differently would make every comparison a mismatch and discard
        every measurement.

        Not pipeline_cache._signature for the same reason, plus its cache
        version would invalidate measurements on an unrelated cache bump.
        """
        try:
            import hashlib
            import json as _json
            c = cfg or {}
            payload = {
                "precision": c.get("precision") or "bf16",
                "load_in_4bit": bool(c.get("load_in_4bit", False)),
                "load_in_8bit": bool(c.get("load_in_8bit", False)),
                "component_quantization": c.get("component_quantization") or {},
                # How the KV cache is sized and placed. It is not "how big the
                # weights are", but it decides how much of the card is left for
                # them, and therefore how many layers fit -- which is what
                # measured_n_gpu_layers records.
                #
                # Measured 2026-10-30: setting swa_full=False on a gemma card cut
                # its KV reservation by about 19 GB (the 25 sliding layers stop
                # reserving the full 178k context), so the learned split of 18
                # layers became far too conservative -- and without this it would
                # have survived the change and pinned the model to CPU anyway.
                # That is the layer-ratchet bug again, arriving through a
                # setting the signature did not watch.
                "n_ctx": c.get("n_ctx"),
                "swa_full": c.get("swa_full"),
                "cache_type_k": c.get("cache_type_k"),
                "cache_type_v": c.get("cache_type_v"),
                "kv_offload": c.get("kv_offload", c.get("offload_kqv")),
            }
            blob = _json.dumps(payload, sort_keys=True, default=str)
            return hashlib.sha256(blob.encode()).hexdigest()[:16]
        except Exception:
            return ""

    def _total_vram_gb(self) -> float:
        """Total VRAM (GB) of the largest visible NVIDIA GPU — used to size a vLLM
        instance's gpu_memory_utilization footprint. Falls back to 24 GB."""
        try:
            import pynvml
            pynvml.nvmlInit()
            best = 0.0
            for i in range(pynvml.nvmlDeviceGetCount()):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                tot = pynvml.nvmlDeviceGetMemoryInfo(h).total / (1024 ** 3)
                best = max(best, tot)
            pynvml.nvmlShutdown()
            if best > 0:
                return best
        except Exception:
            pass
        try:
            import torch
            if torch.cuda.is_available():
                return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        except Exception:
            pass
        return 24.0

    def _get_free_vram_gb(self, exclude_key: str = "") -> float:
        """Return estimated free VRAM in GB across the cards this engine can use.

        ``exclude_key`` leaves that model's OWN in-flight load reservation out of
        the subtraction. A reservation exists so OTHER loads do not count VRAM
        that is already spoken for; subtracting it from the reserving load's own
        view tells that load the room it just reserved does not exist.

        Measured on zeiss 2026-10-30. Eviction unloaded a resident 17.24 GB FLUX
        pipeline and reported "freed 13.4 GB (now 16.3 GB free)". Two seconds
        later the host-RAM admission check for the load that triggered it read
        0.0 GB free -- `max(0, 16.3 - 30.9)`, its own reservation -- concluded
        the whole 30.9 GB footprint had to spill to the host, and refused the
        load at 32.9 GB against 27.8 GB available. So the eviction cost another
        model its residency and bought nothing: with its own reservation
        excluded the spill is 30.9 - 16.3 = 14.6 GB, about 16.6 GB of host RAM,
        which fits.

        ALWAYS multi-device: sums every visible CUDA device (torch honours
        CUDA_VISIBLE_DEVICES, so it's scoped to this engine's NVIDIA cards — e.g.
        both 3090s — making same-backend eviction math correct even without split).
        AMD card(s) (amdgpu sysfs) are added when cross-backend pooling (gpu_split)
        is on, OR when no CUDA device is visible (a Radeon/Vulkan engine). CUDA and
        amdgpu sysfs never name the same card, so there's no double count."""
        cross = self._cross_gpu_pooling_enabled()
        cuda_free = 0.0
        cuda_count = 0
        try:
            # Context-free (pynvml → nvidia-smi → torch-if-inited), scoped to this
            # engine's cards via CUDA_VISIBLE_DEVICES — so the eviction/offload check
            # doesn't pin a ~256 MiB CUDA context in an engine (e.g. GGUF/llama.cpp)
            # that wouldn't otherwise create one.
            from codai.models.gpu_query import visible_gpu_memory
            for d in (visible_gpu_memory() or []):
                cuda_free += d["free"] / 1e9
                cuda_count += 1
        except Exception:
            pass
        total_free = cuda_free
        got = cuda_count > 0
        if cross or cuda_count == 0:
            try:
                import glob
                for total_path in sorted(glob.glob('/sys/class/drm/card*/device/mem_info_vram_total')):
                    used_path = total_path.replace('vram_total', 'vram_used')
                    with open(total_path) as f:
                        total = int(f.read().strip())
                    with open(used_path) as f:
                        used = int(f.read().strip())
                    total_free += (total - used) / 1e9
                    got = True
            except Exception:
                pass
        if got:
            # Subtract in-flight load reservations: that VRAM is spoken for even
            # if the loading model hasn't materialized all its weights yet.
            # max(0, …) — late in a load the reservation overlaps memory the
            # card already reports as used; being conservative here is the point.
            _reserved = sum(gb for k, gb in self._loading_reservations.items()
                            if k != exclude_key)
            return max(0.0, total_free - _reserved)
        return 999.0  # Unknown — assume enough

    @staticmethod
    def _free_vram_snapshot() -> float:
        """Return current free VRAM in BYTES summed across every device this engine
        can use, or -1 if nothing is measurable.

        MUST be multi-device: a model loaded with gpu_split spans several cards (and,
        under cross-backend pooling, a Radeon too). Measuring only the default CUDA
        device (device 0) means a split that lands most weights on the OTHER card
        yields a ~0 delta in record_vram_delta(), which trips its `delta <= 0` guard
        and never persists measured_vram_gb — so the estimate stays 0 and every load
        OOM-retries from scratch. Sum all CUDA devices (torch honours
        CUDA_VISIBLE_DEVICES, so this is scoped to this engine's cards) and add
        amdgpu sysfs when cross-pooling is on or no CUDA device is visible. CUDA and
        amdgpu sysfs never name the same card, so there's no double count."""
        total_free = 0.0
        cuda_count = 0
        try:
            # Context-free + CUDA_VISIBLE_DEVICES-scoped (see _get_free_vram_gb).
            from codai.models.gpu_query import visible_gpu_memory
            for d in (visible_gpu_memory() or []):
                total_free += float(d["free"])
                cuda_count += 1
        except Exception:
            pass
        got = cuda_count > 0
        cross = MultiModelManager._cross_gpu_pooling_enabled()
        if cross or cuda_count == 0:
            try:
                import glob
                for total_path in sorted(glob.glob('/sys/class/drm/card*/device/mem_info_vram_total')):
                    used_path = total_path.replace('vram_total', 'vram_used')
                    with open(total_path) as f:
                        total = int(f.read().strip())
                    with open(used_path) as f:
                        used = int(f.read().strip())
                    total_free += float(total - used)
                    got = True
            except Exception:
                pass
        return total_free if got else -1.0

    def vram_before_load(self) -> float:
        """Call immediately before loading a model; returns a snapshot for delta measurement."""
        return self._free_vram_snapshot()

    @staticmethod
    def _fp_extra_gb(ref) -> float:
        """Size of a companion weight file (an mmproj projector), 0.0 if absent."""
        try:
            from codai.models.footprint import extra_file_gb
            return extra_file_gb(ref)
        except Exception:
            return 0.0

    def record_vram_delta(self, model_key: str, free_before: float,
                          offloaded: bool = False, ram_before: float = -1.0,
                          n_gpu_layers=None, model_obj=None) -> None:
        """Call immediately after a model finishes loading to record its REAL memory
        footprint on this hardware, so the next load reuses it instead of repeating
        the OOM→move-layers-to-RAM retry dance.

        Records up to three SYSTEM-OWNED fields (never the user's ``used_vram_gb``):
          * ``measured_vram_gb``      — the model's FULL footprint: the bytes its
                                        tensors occupy (wherever they sit) plus
                                        the KV cache for the configured context
                                        plus a runtime reserve. Measured by
                                        walking the loaded object, which needs no
                                        quantization factor because a 4-bit
                                        parameter is literally a uint8 tensor.
                                        Falls back to the old process-memory
                                        delta when the object cannot be walked
                                        (a GGUF, an isolated subprocess worker)
                                        and no file size is available. Eviction
                                        frees against this.
          * ``measured_ram_gb``       — the part of those weights held on the host.
          * ``measured_n_gpu_layers`` — the layer split llama.cpp actually settled
                                        on (after any progressive CPU-offload retry).
        The TOTAL memory the model needs is ``measured_vram_gb + measured_ram_gb``.

        An OFFLOADED load is recorded too (NOT skipped): paired with
        ``measured_n_gpu_layers`` the figures are self-consistent — the next load
        goes straight to the same split and uses the same VRAM — so there's no
        under-estimate→full-GPU→OOM hazard the old skip was guarding against.

        Per-field persist rule: with ``force_vram_update`` set, refresh every run;
        otherwise only when ``used_vram_gb`` isn't configured (a configured value is
        authoritative). ``offloaded`` is accepted for back-compat but no longer skips.
        """
        if free_before < 0:
            return
        free_after = self._free_vram_snapshot()
        if free_after < 0:
            return
        # Persist measured fields onto the model's REAL config entry, under the key
        # it is actually stored (usually a full path), not the raw request id (often
        # a basename). Writing under the basename would spawn a second, stripped
        # entry {measured_* only} that _config_for_model's exact-match then returns
        # FIRST on the next load — dropping mmproj so vision silently breaks.
        canon_key = self._resolve_config_key(model_key) or model_key
        cfg = self.config.get(canon_key)
        if not cfg:
            cfg = self._config_for_model_key(model_key)
        cfgd = cfg if isinstance(cfg, dict) else {}
        force_update = bool(cfgd.get("force_vram_update"))
        user_pinned = cfgd.get("used_vram_gb") is not None

        # --- Measure the MODEL, not the process ---------------------------------
        # Preferred path: walk the loaded object and add up the bytes its tensors
        # really occupy, then add the KV cache for the configured context and a
        # runtime reserve. See codai/models/footprint.py for why the RSS delta
        # below is kept only as a fallback: it counts mmap'd weight-file pages and,
        # summed over a process tree, pages shared between those processes, and as
        # a delta it absorbs anything else that moved in the window. On one
        # production host the same unchanged LTX-2.5 config measured 22.11, 22.11,
        # 23.28, 4.50, 19.02 and 29.80 GB across six loads, and a 5.37 GB GGUF
        # measured 30.81 GB.
        fp = None
        _obj = model_obj if model_obj is not None else self.models.get(model_key)
        # A GGUF is not a torch object -- llama.cpp owns its memory and the
        # registry holds a ModelManager wrapper with no parameters() to walk. Its
        # weights ARE the file, byte for byte: it is loaded as stored, with no
        # dtype conversion. Pass that size so the walk has something to fall back
        # to; without it a 5.37 GB Q4_K_M measured 30.81 GB from the RSS delta.
        _file_gb = 0.0
        try:
            for _cand in (cfgd.get("model_path"), cfgd.get("path"),
                          model_key.split(":", 1)[-1]):
                if _cand and os.path.isfile(os.path.expanduser(str(_cand))):
                    _file_gb = os.path.getsize(os.path.expanduser(str(_cand))) / 1e9
                    break
            if _file_gb:
                _mmproj = cfgd.get("mmproj")
                if _mmproj:
                    _file_gb += self._fp_extra_gb(_mmproj)
        except Exception:
            _file_gb = 0.0
        try:
            from codai.models import footprint as _fpmod
            fp = _fpmod.measure(
                _obj, cfgd, self._model_type_of(model_key),
                file_size_gb=_file_gb,
                measured_kv_gb=cfgd.get("measured_kv_gb"),
                swa_full=bool(cfgd.get("swa_full", True)))
            if fp is not None and fp.empty_load:
                # We walked the model and it holds no weights. There is nothing
                # to fall back TO: a size taken from process memory would be
                # measuring everything except this model, which is how a load
                # that placed one layer came to be recorded as its footprint.
                print(f"  footprint: {'; '.join(fp.notes)} — recording NOTHING "
                      f"for this load")
                try:
                    self.record_history("load", model_key, reason="failed: "
                                        "the loaded model holds no weights")
                    self._load_started.pop(model_key, None)
                except Exception:
                    pass
                return
            if not fp.complete:
                print(f"  footprint: not accounted for ({'; '.join(fp.notes)}) — "
                      f"falling back to the process delta, and NOT persisting it")
                fp = None
        except Exception as e:
            print(f"  footprint: direct measurement unavailable ({e}); "
                  f"falling back to the process delta")
            fp = None

        # --- Host-RAM footprint -------------------------------------------------
        # Two very different numbers, and only the first is "weights offloaded to
        # CPU": `fp.weights_cpu_gb` is measured per module, while the fallback is
        # the process's RSS growth across the load. For a GGUF those are not the
        # same thing even approximately, because llama.cpp MMAPS the whole file:
        # host RSS grows by roughly the file size whatever the layer split, so
        # pages for layers that were then copied to the GPU are counted as if
        # they had been offloaded.
        #
        # Measured on zeiss 2026-10-30: Artemis-31B with 46 of 60 layers on the
        # GPU and ~15 GB resident on the card reported "19.52 GB was offloaded to
        # host RAM" -- the whole 18.2 GB file, near enough. The TOTAL stays
        # usable (and the sizing that consumed it was right), but the split is
        # not, so the line below says which of the two it is holding.
        # `ram_kind` says what the number actually is, because three different
        # things end up in `measured_ram` and only the first is weights that
        # were offloaded:
        #   None            a per-module measurement: genuinely on the host.
        #   'unsplit'       a GGUF's file size. The footprint has no torch
        #                   object to walk, so the total is the file and the
        #                   GPU/host split is unknown; it lands in
        #                   weights_cpu_gb only to keep the total right.
        #   'process-delta' the process's RSS growth across the load, which for
        #                   a memory-mapped GGUF is about the file size whatever
        #                   the layer split.
        measured_ram = None
        ram_kind = None
        if fp is not None:
            measured_ram = round(fp.weights_cpu_gb, 3) or None
            if not getattr(fp, "weights_split_known", True):
                ram_kind = 'unsplit'
        elif ram_before is not None and ram_before >= 0:
            try:
                rd = round(self._load_rss_gb() - ram_before, 3)
                if rd > 0:
                    measured_ram = rd
                    ram_kind = 'process-delta'
            except Exception:
                measured_ram = None

        # --- FULL model footprint (what measured_vram_gb represents) ------------
        # measured_vram_gb is the TOTAL memory the model needs — the GPU-resident
        # weights PLUS the portion offloaded to host RAM PLUS the runtime/activation
        # reserve. It is PLACEMENT-INDEPENDENT: offload just moves weights GPU<->CPU,
        # the model still needs this much in total. Recording only the GPU-resident
        # slice of an OFFLOADED load (~0.3 GB) made eviction think the model needed
        # ~nothing, so it never freed room (e.g. an idle image model) and the forward
        # then OOM'd. force_vram_update persists this full footprint every run.
        delta_gb = (free_before - free_after) / 1e9
        gpu_gb = max(0.0, delta_gb)
        measured_vram = None
        if fp is not None:
            measured_vram = fp.total_gb
            gpu_gb = fp.weights_gpu_gb
            self._measured_vram_gb[model_key] = measured_vram  # in-memory truth
            print(f"  footprint: {fp.describe()}")
        elif gpu_gb > 0 or (measured_ram and measured_ram > 0):
            reserve_gb = self._runtime_reserve_gb(
                cfgd, model_key, gpu_gb + (measured_ram or 0.0))
            measured_vram = round(gpu_gb + (measured_ram or 0.0) + reserve_gb, 3)
            self._measured_vram_gb[model_key] = measured_vram  # in-memory truth

        # --- Reject a partial load before it becomes authoritative --------------
        # A load that places a handful of modules and then raises still reaches
        # here, and force_vram_update would write its figure to disk as truth.
        # That is how 'Full-GPU load looks viable (4.5 GB peak need)' came to be
        # planned four seconds after a load that mapped ONE layer and crashed.
        # Guard by self-comparison rather than a disk walk: a collapse to under
        # half of what the SAME quantization previously measured is a partial
        # load, whereas a real drop (Wan2.2's 40.04 -> 11.73 GB) arrives together
        # with a quantization-signature change and is let through.
        if measured_vram is not None:
            try:
                _prev = float(cfgd.get("measured_vram_gb") or 0.0)
            except (TypeError, ValueError):
                _prev = 0.0
            _same_quant = (cfgd.get("measured_quant_sig")
                           and cfgd.get("measured_quant_sig") == self._quant_signature(cfgd))
            # A real model is never ~0 GB, so treat that as a failed measurement
            # whatever came before -- this is the case where the guard matters
            # most, and gating it on "> 0" skipped exactly it.
            _why = ""
            if measured_vram < 0.01:
                _why = "not a plausible size for a loaded model"
            elif _prev > 0 and _same_quant and measured_vram < 0.5 * _prev:
                _why = (f"less than half the {_prev:.2f} GB previously measured "
                        f"under the same quantization "
                        f"({cfgd.get('measured_quant_sig')})")
            _collapsed = bool(_why)
            if _collapsed:
                print(f"  footprint: {measured_vram:.3f} GB is {_why} — treating "
                      f"this as a PARTIAL load; keeping the previous figure and "
                      f"NOT persisting this one")
                if _prev > 0:
                    self._measured_vram_gb[model_key] = _prev
                else:
                    self._measured_vram_gb.pop(model_key, None)
                measured_vram = None
                measured_ram = None

        # --- Settled GPU-layer split (the value the retry loop landed on) -------
        measured_layers = None
        try:
            if n_gpu_layers is not None:
                measured_layers = int(n_gpu_layers)
        except (TypeError, ValueError):
            measured_layers = None

        # Record the compute device + offload state for the Tasks page.
        _dev = self.engine_device_desc()
        if offloaded or (measured_ram and measured_ram > 0.3):
            # Only state a SIZE when the number means offloaded weights. A
            # process delta would put the whole mmap'd file on the Tasks page as
            # "CPU offload", which is how a fully-GPU-resident GGUF came to look
            # like a wholly offloaded one.
            if measured_ram and ram_kind is None:
                _dev += f" · CPU offload {measured_ram:.1f} GB"
            elif offloaded:
                _dev += " · CPU offload"
        self.model_devices[model_key] = _dev

        # measured_vram already INCLUDES the offloaded RAM portion (full footprint),
        # so don't add measured_ram again here — that would double-count.
        if measured_ram is None:
            _host = "0.00 GB was offloaded to host RAM this load"
        elif ram_kind == 'unsplit':
            _host = (f"{measured_ram:.2f} GB is the whole weights total and its "
                     f"GPU/host split was NOT measured here (no torch object to "
                     f"walk; llama.cpp's own layer placement is the authority)")
        elif ram_kind == 'process-delta':
            _host = (f"host RSS grew {measured_ram:.2f} GB during this load "
                     f"(process delta, NOT the offloaded weights: a memory-mapped "
                     f"GGUF grows RSS by about its file size whatever the layer "
                     f"split)")
        else:
            _host = f"{measured_ram:.2f} GB was offloaded to host RAM this load"
        print(f"Measured footprint for '{model_key}': "
              f"{'%.2f' % measured_vram if measured_vram is not None else 'n/a'} GB total "
              f"(full model footprint, placement-independent; of which {_host}; "
              f"n_gpu_layers={measured_layers if measured_layers is not None else 'n/a'})")

        # Persist each system-owned field, accumulating into the in-memory config so
        # successive fields don't clobber each other. Each is written to models.json
        # via a single-field read-modify-write (safe vs. a sibling engine's stale view).
        working = dict(cfgd)

        def _persist(field, value, *, vram_guard=False):
            if value is None:
                return
            if not force_update and user_pinned:
                return  # configured & not forced → authoritative, leave as-is
            if vram_guard and not force_update:
                # Avoid churning models.json on a <=10% no-op VRAM change.
                prev = cfgd.get(field)
                try:
                    if prev is not None and abs(value - float(prev)) <= max(0.5, float(prev) * 0.10):
                        return
                except (TypeError, ValueError):
                    pass
            try:
                working[field] = value
                self.config[canon_key] = dict(working)
                from codai.admin.routes import config_manager
                if config_manager is not None:
                    # Target the exact entry by config_id so same-path sibling configs
                    # (multi-config) don't cross-contaminate each other's measured fields.
                    config_manager.persist_model_field(
                        canon_key, field, value, config_id=cfgd.get("config_id"))
                print(f"  Saved {field}={value} for '{model_key}' "
                      f"({'force_vram_update' if force_update else 'no used_vram_gb'})")
            except Exception as e:
                print(f"  Warning: could not persist {field}: {e}")

        try:
            _t0 = self._load_started.pop(model_key, None)
            self.record_history(
                "load", model_key,
                seconds=(time.monotonic() - _t0) if _t0 else None,
                vram_gb=measured_vram or self._measured_vram_gb.get(model_key),
                offloaded_gb=measured_ram,
                strategy=self.model_devices.get(model_key),
                measured=("model" if fp is not None else "process-delta"))
        except Exception:
            pass

        _persist("measured_vram_gb", measured_vram, vram_guard=True)
        # Only a real host measurement is a host-RAM footprint. 'unsplit' is the
        # GGUF's file size, banked in weights_cpu_gb to keep the TOTAL right; as
        # measured_ram_gb it told the RAM pre-check that a GPU/NVMe-tiered model
        # (Strata: shard 1 = 54.8 GB) holds its whole file on the host, and every
        # later load was refused (zeiss 2026-12-12).
        _persist("measured_ram_gb", None if ram_kind == 'unsplit' else measured_ram)
        # Stamp WHICH quantization this measurement describes, so a later
        # config change invalidates it instead of silently outliving it.
        if measured_vram:
            _persist("measured_quant_sig", self._quant_signature(cfgd))

        # --- Anti-ratchet guard for the learned GPU-layer split -------------
        # Never let a VRAM-CONTENDED (offloaded-to-CPU) load overwrite a HIGHER
        # known-good split. Without this, one unlucky load while another model
        # holds the card fits fewer layers, persists that reduced count, and
        # _learned_n_gpu_layers then reuses it as a hard cap FOREVER — the model
        # stays half on CPU even once the card is free again. (Observed on the
        # gemma-4-26B 32k config: a contended load ratcheted 31→20 and stuck,
        # spilling ~5.8 GB of weights + KV to CPU on a card with 11 GB free.)
        # A genuinely-too-big model still settles at its own free-card maximum
        # on an uncontended load, so preserving the higher value is safe; the
        # worst case is one offload-retry on a later truly-contended load.
        _this_offloaded = bool(offloaded) or (measured_ram is not None and measured_ram > 0)
        _prev_layers = cfgd.get("measured_n_gpu_layers")
        if (measured_layers is not None and _prev_layers is not None and _this_offloaded):
            try:
                if int(measured_layers) < int(_prev_layers):
                    print(f"  Keeping measured_n_gpu_layers={int(_prev_layers)} for "
                          f"'{model_key}': this load offloaded to CPU and fit only "
                          f"{int(measured_layers)} layers — not ratcheting down a "
                          f"VRAM-contended split (would pin the model to CPU).")
                    measured_layers = None
            except (TypeError, ValueError):
                pass
        _persist("measured_n_gpu_layers", measured_layers)

    def record_resident_fits(self, model_key: str, fits: bool) -> None:
        """Remember whether this model could be held entirely on the GPU.

        A system-owned learned field, like measured_n_gpu_layers: the estimate
        says what the weights weigh, and only an attempt says whether every
        component plus its activation peak fits at once.

        Measured 2026-10-29: LTX-2.5 was sized at 22.1 GB against 25.0 GB free
        and the resident attempt still OOMed on transformer, vocoder and
        prompt_enhancer -- its real footprint is 23.28 GB and resident needs
        all of it simultaneously. Without remembering that, every load pays the
        same failed attempt and teardown (measured: ~16 minutes to reach the
        same CPU-offload placement it would have chosen immediately).
        """
        try:
            cfg = self._config_for_model_key(model_key)
            if not isinstance(cfg, dict):
                return
            if bool(cfg.get("measured_resident_fits")) == bool(fits) and \
                    "measured_resident_fits" in cfg:
                return
            working = dict(cfg)
            working["measured_resident_fits"] = bool(fits)
            canon = self._resolve_config_key(model_key) or model_key
            self.config[canon] = working
            from codai.admin.routes import config_manager
            if config_manager is not None:
                # persist_model_field, NOT save_models(): the latter writes the
                # config manager's own view and never saw this change, so the
                # value lived in memory only and every restart paid the
                # discovery again. It also targets the entry by config_id, so
                # two configs sharing one checkpoint path do not overwrite each
                # other's measurement -- the same reason record_vram_delta uses
                # it for measured_vram_gb.
                try:
                    config_manager.persist_model_field(
                        canon, "measured_resident_fits", bool(fits),
                        config_id=cfg.get("config_id"))
                except Exception as _pe:
                    print(f"  Warning: could not persist "
                          f"measured_resident_fits: {_pe}")
            print(f"  Learned: '{model_key}' "
                  f"{'fits' if fits else 'does NOT fit'} fully on the GPU "
                  f"(measured_resident_fits={bool(fits)})")
        except Exception:
            pass

    def resident_known_not_to_fit(self, model_key: str) -> bool:
        """True only when an attempt has PROVEN it does not fit.

        Unknown means try: a model that has never been attempted, or one whose
        card has since changed, should still get its chance at the GPU.
        """
        try:
            cfg = self._config_for_model_key(model_key)
            if isinstance(cfg, dict) and "measured_resident_fits" in cfg:
                return not bool(cfg.get("measured_resident_fits"))
        except Exception:
            pass
        return False

    def _learned_n_gpu_layers(self, model_key: str, configured):
        """Prefer a previously-learned stable GPU-layer split over an auto guess.

        When ``n_gpu_layers`` is auto (-1 / None), reuse ``measured_n_gpu_layers``
        (recorded by record_vram_delta after the offload-retry settled) so a reload
        jumps straight to the split that fit — no OOM→move-to-RAM→retry on every
        load. An explicit positive pin in the config always wins."""
        if configured is not None and configured != -1:
            return configured
        cfg = self._config_for_model_key(model_key)
        if isinstance(cfg, dict):
            learned = cfg.get("measured_n_gpu_layers")
            if learned is not None:
                try:
                    iv = int(learned)
                    if iv >= 0:
                        return iv
                except (TypeError, ValueError):
                    pass
        return configured

    # In-process cache: model_id -> size_bytes (never stale within a run)
    _hf_size_cache: Dict[str, int] = {}

    @staticmethod
    def _hf_cached_model_size_bytes(model_id: str) -> int:
        """Return total weight-file bytes for a HuggingFace model.

        Tries in order:
        1. In-process memory cache (no I/O).
        2. Local HuggingFace hub cache scan.
        3. HuggingFace API (network, one call per model per process lifetime).

        For LoRA adapters (repos containing adapter_config.json) the size of
        the base model is added so that VRAM requirements are not
        underestimated.

        Returns 0 on any failure.
        """
        if model_id in MultiModelManager._hf_size_cache:
            return MultiModelManager._hf_size_cache[model_id]

        weight_exts = {'.safetensors', '.bin', '.gguf', '.ggml', '.pt'}

        def _resolve_base_model(base_model_id: str) -> int:
            from codai.models.cache import is_huggingface_model_id
            if not base_model_id or base_model_id == model_id:
                return 0
            if not is_huggingface_model_id(base_model_id):
                return 0
            return MultiModelManager._hf_cached_model_size_bytes(base_model_id)

        # --- Try local HF hub cache first (no network) ---
        try:
            from codai.models.cache import _scan_hf_cache as scan_cache_dir
            from codai.models.cache import get_all_cache_dirs
            import json as _json
            hf_dir = get_all_cache_dirs().get("huggingface")
            if hf_dir:
                info = scan_cache_dir(hf_dir)
                if info is None:
                    raise RuntimeError('hf cache scan unavailable')
                for repo in info.repos:
                    if repo.repo_id != model_id:
                        continue
                    revs = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
                    if revs:
                        rev = revs[0]
                        # Separate GGUF files (alternative quantizations of the same model)
                        # from dense weight files (safetensors/bin shards that collectively
                        # represent one model variant).  Summing all GGUFs produces wildly
                        # inflated estimates; instead take the largest single GGUF as the
                        # worst-case for that format, and sum the dense shards separately.
                        gguf_exts = {'.gguf', '.ggml'}
                        dense_exts = {'.safetensors', '.bin', '.pt'}
                        gguf_sizes = [
                            f.size_on_disk for f in rev.files
                            if os.path.splitext(f.file_name)[1].lower() in gguf_exts
                        ]
                        dense_total = sum(
                            f.size_on_disk for f in rev.files
                            if os.path.splitext(f.file_name)[1].lower() in dense_exts
                        )
                        # Use whichever single-load format is smaller (prefer the real
                        # on-disk format that will actually be used).
                        largest_gguf = max(gguf_sizes) if gguf_sizes else 0
                        total = dense_total if dense_total > 0 else largest_gguf
                        if total == 0:
                            total = largest_gguf  # fallback
                        # LoRA adapter: add base model size
                        for f in rev.files:
                            if f.file_name == "adapter_config.json":
                                try:
                                    with open(f.file_path) as fp:
                                        adapter_cfg = _json.load(fp)
                                    base_id = (
                                        adapter_cfg.get("base_model_name_or_path")
                                        or adapter_cfg.get("base_model")
                                    )
                                    total += _resolve_base_model(base_id)
                                except Exception:
                                    pass
                                break
                        if total > 0:
                            MultiModelManager._hf_size_cache[model_id] = total
                            return total
        except Exception:
            pass

        # --- Fallback: HuggingFace API (one network call, result cached) ---
        try:
            import urllib.request, urllib.parse, json as _json
            safe_id = urllib.parse.quote(model_id, safe="/")
            url = f"https://huggingface.co/api/models/{safe_id}"
            req = urllib.request.Request(url, headers={"User-Agent": "coderai/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = _json.loads(resp.read())
            gguf_sizes_api = []
            dense_total_api = 0
            has_adapter_config = False
            for sib in data.get("siblings", []):
                name = sib.get("rfilename", "")
                if name == "adapter_config.json":
                    has_adapter_config = True
                    continue
                ext = os.path.splitext(name)[1].lower()
                if ext not in weight_exts:
                    continue
                lfs = sib.get("lfs") or {}
                size = lfs.get("size") or sib.get("size") or 0
                if ext in {'.gguf', '.ggml'}:
                    gguf_sizes_api.append(size)
                else:
                    dense_total_api += size
            largest_gguf_api = max(gguf_sizes_api) if gguf_sizes_api else 0
            total = dense_total_api if dense_total_api > 0 else largest_gguf_api
            # LoRA adapter: fetch adapter_config.json to get the base model
            if has_adapter_config:
                try:
                    cfg_url = f"https://huggingface.co/{model_id}/resolve/main/adapter_config.json"
                    cfg_req = urllib.request.Request(cfg_url, headers={"User-Agent": "coderai/1.0"})
                    with urllib.request.urlopen(cfg_req, timeout=10) as resp:
                        adapter_cfg = _json.loads(resp.read())
                    base_id = (
                        adapter_cfg.get("base_model_name_or_path")
                        or adapter_cfg.get("base_model")
                    )
                    total += _resolve_base_model(base_id)
                except Exception:
                    pass
            if total > 0:
                MultiModelManager._hf_size_cache[model_id] = total
                return total
        except Exception:
            pass

        # Cache the miss too so we don't hammer the API on every call
        MultiModelManager._hf_size_cache[model_id] = 0
        return 0

    @staticmethod
    def _quant_divisor(mode) -> float:
        """Approx. VRAM reduction factor (vs fp16) for a quantization mode.

        Accepts the strings used in coderai configs / component_quantization,
        including GGUF file paths (the Qn level is sniffed from the name).
        Returns 1.0 for full precision / unknown.
        """
        s = str(mode or "").strip().lower()
        if not s or s in ("none", "full", "fp16", "bf16", "f16", "f32", "fp32", "default"):
            return 1.0
        # GGUF file or label → infer from the Qn tag (Q2..Q8).
        if "gguf" in s or s.endswith(".gguf") or s.startswith("q"):
            if "q2" in s or "2bit" in s:
                return 6.0
            if "q3" in s or "3bit" in s:
                return 5.0
            if "q4" in s or "4bit" in s:
                return 4.0
            if "q5" in s or "5bit" in s:
                return 3.2
            if "q6" in s or "6bit" in s:
                return 2.67
            if "q8" in s or "8bit" in s:
                return 2.0
            return 3.0  # unknown GGUF level — moderate default
        norm = s.replace("_", "").replace("-", "")
        if norm in ("4bit", "int4", "nf4", "fp4"):
            return 4.0
        if norm in ("8bit", "int8", "fp8"):
            return 2.0
        if norm in ("2bit", "int2"):
            return 6.0
        if norm in ("3bit", "int3"):
            return 5.0
        if norm in ("5bit",):
            return 3.2
        if norm in ("6bit",):
            return 2.67
        return 1.0

    def _disk_weights_gb(self, model_key: str, resolved_name: str,
                         cfg: dict) -> float:
        """GB of weights actually on disk for this model, or 0.0 when unknown.

        The same two sources the size-estimate passes use further down -- a local
        weights file, else the HF hub cache for the repo id -- read here so the
        `used_vram_gb` branch can sanity-check itself against them instead of
        short-circuiting past them. Pure and cheap: a stat, or the memoised hub
        cache scan. Never raises; 0.0 means "no opinion", which leaves the
        configured value untouched.
        """
        try:
            import os as _os
            for cand in (cfg.get("path"), resolved_name, model_key):
                p = str(cand or "")
                if not p:
                    continue
                _, ext = _os.path.splitext(p)
                if ext.lower() in (".safetensors", ".bin", ".pt", ".pth",
                                   ".ckpt", ".gguf") and _os.path.isfile(p):
                    return _os.path.getsize(p) / 1e9
            from codai.models.cache import is_huggingface_model_id
            for cand in (cfg.get("path"), resolved_name, model_key):
                p = str(cand or "")
                repo = p.split(":", 1)[1] if ":" in p else p
                if not repo or not is_huggingface_model_id(repo):
                    continue
                n = self._hf_cached_model_size_bytes(repo)
                if n and n > 0:
                    return n / 1e9
        except Exception:
            return 0.0
        return 0.0

    def _effective_quant_multiplier(self, cfg: dict,
                                    load_in_4bit: bool, load_in_8bit: bool,
                                    model_key: str = None,
                                    resolved_name: str = None) -> float:
        """Fraction of full-precision weight size that stays resident.

        When per-component quantization is configured AND the model's real
        per-component parameter shares can be scanned from disk, weight each
        component's quant divisor by its ACTUAL share of the parameters — so a
        pipeline that is e.g. 99 % 4-bit (Wan2.2: two 14B experts + text encoder
        quantized, only a 0.13B VAE dense) is estimated at ~0.28× rather than the
        blunt 0.475× a fixed 70/30 split would give (which inflated 25.8 GB →
        42.7 GB and forced needless offload). Falls back to a fixed-share
        heuristic, then to the global 4/8-bit flags.
        """
        comp_q = cfg.get("component_quantization") or {}

        def _comp_divisor(name: str) -> float:
            # VAEs are conv-only → bitsandbytes/quanto can't quantize them; they
            # stay dense regardless of what the config asks for.
            low = str(name).lower()
            if low == 'vae' or low.endswith('_vae') or low.startswith('vae'):
                return 1.0
            if name in comp_q:
                return self._quant_divisor(comp_q[name])
            if load_in_4bit:
                return 4.0
            if load_in_8bit:
                return 2.0
            return 1.0

        # --- Preferred: weight by real per-component parameter shares ---
        shares = {}
        if comp_q and model_key:
            try:
                shares = self._component_param_shares(model_key, resolved_name, cfg)
            except Exception:
                shares = {}
        if shares:
            total = sum(shares.values())
            if total > 0:
                mult = 0.0
                for comp, numel in shares.items():
                    div = _comp_divisor(comp)
                    eff = (1.0 / div) if div > 1.0 else 1.0
                    mult += (numel / total) * eff
                # bitsandbytes keeps fp32 absmax + scale tensors and fp16 compute
                # buffers alongside the packed 4-bit weights (~+12 %).
                return mult * 1.12

        divisors = [self._quant_divisor(v) for v in comp_q.values()]
        divisors = [d for d in divisors if d > 1.0]
        if divisors:
            avg_div = sum(divisors) / len(divisors)
            # No per-component scan available: assume ~70 % of the footprint is
            # shrunk by quantization and ~30 % (VAE, embeddings, fp16 compute
            # buffers, bitsandbytes scale/absmax tensors) stays dense.
            quantized_share = 0.7
            return quantized_share / avg_div + (1.0 - quantized_share)
        if load_in_4bit:
            # 4-bit nf4 keeps scale/absmax + fp16 buffers → effective ~0.3, not 0.25.
            return 0.3
        if load_in_8bit:
            return 0.55
        return 1.0

    @staticmethod
    def _model_type_of(model_key: str) -> str:
        """Extract the model type from a 'type:name' key (default 'text')."""
        return model_key.split(":", 1)[0] if ":" in model_key else "text"

    # bytes-per-element for safetensors dtype strings
    _DTYPE_BYTES = {
        'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2,
        'F8_E4M3': 1, 'F8_E5M2': 1, 'I64': 8, 'I32': 4,
        'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1,
    }
    _storage_dtype_cache: Dict[str, float] = {}
    # model key -> whether its weights are ALREADY quantized on disk.
    _prequantized_cache: Dict[str, bool] = {}

    @classmethod
    def _safetensors_numel_bytes(cls, path: str):
        """Return (total_numel, total_weight_bytes) for a .safetensors file.

        Only the header (8-byte length + JSON) is read, never the weights. Used
        to compute a parameter-weighted average bytes/elem across a model so a
        MIXED-precision model (e.g. fp32 transformer + bf16 text encoder) isn't
        misjudged from a single file.
        """
        try:
            import json as _json
            with open(path, 'rb') as f:
                n = int.from_bytes(f.read(8), 'little')
                if n <= 0 or n > 100_000_000:
                    return 0, 0
                header = _json.loads(f.read(n))
        except Exception:
            return 0, 0
        total_numel = 0
        total_bytes = 0
        for name, meta in header.items():
            if name == '__metadata__' or not isinstance(meta, dict):
                continue
            dt = meta.get('dtype')
            b = cls._DTYPE_BYTES.get(dt)
            if not b:
                continue
            numel = 1
            for d in (meta.get('shape') or []):
                numel *= max(1, int(d))
            total_numel += numel
            total_bytes += numel * b
        return total_numel, total_bytes

    def _storage_bytes_per_elem(self, model_key: str, resolved_name: str, cfg: dict) -> float:
        """Detect the on-disk weight precision (bytes/elem) for a model.

        Computes the PARAMETER-WEIGHTED average bytes/elem across all of the
        model's safetensors files (total weight bytes / total params), so a
        mixed-precision model is handled correctly. Defaults to 2.0 (fp16) when
        it can't be determined, so the normalization is a no-op rather than a
        wrong guess. Cached per model.
        """
        ck = resolved_name or model_key
        cached = self._storage_dtype_cache.get(ck)
        if cached is not None:
            return cached

        import os
        result = 2.0  # safe default: treat unknown as fp16 (normalization no-op)
        candidates = []
        for v in (resolved_name, cfg.get('path'), cfg.get('model_path'), cfg.get('model')):
            if v and isinstance(v, str):
                candidates.append(v)

        st_files = []  # (size, path)
        try:
            # Local file or directory.
            for c in candidates:
                if os.path.isfile(c) and c.endswith('.safetensors'):
                    st_files.append((os.path.getsize(c), c))
                elif os.path.isdir(c):
                    for root, _, files in os.walk(c):
                        for fn in files:
                            if fn.endswith('.safetensors'):
                                p = os.path.join(root, fn)
                                try:
                                    st_files.append((os.path.getsize(p), p))
                                except OSError:
                                    pass
            # HuggingFace hub cache.
            if not st_files:
                from codai.models.cache import _scan_hf_cache as scan_cache_dir
                from codai.models.cache import get_all_cache_dirs, is_huggingface_model_id
                hf_dir = get_all_cache_dirs().get("huggingface")
                for c in candidates:
                    repo_id = c.split(":", 1)[1] if ":" in c else c
                    if not (hf_dir and is_huggingface_model_id(repo_id)):
                        continue
                    info = scan_cache_dir(hf_dir)
                    if info is None:
                        raise RuntimeError('hf cache scan unavailable')
                    for repo in info.repos:
                        if repo.repo_id != repo_id:
                            continue
                        revs = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
                        if revs:
                            for fobj in revs[0].files:
                                if str(fobj.file_name).endswith('.safetensors'):
                                    st_files.append((fobj.size_on_disk, str(fobj.file_path)))
                    if st_files:
                        break
        except Exception:
            pass

        if st_files:
            # Parameter-weighted average across ALL files (mixed-precision aware).
            st_files.sort(reverse=True)  # largest first (cap the count we read)
            agg_numel = 0
            agg_bytes = 0
            for _, p in st_files[:64]:
                numel, wbytes = self._safetensors_numel_bytes(p)
                agg_numel += numel
                agg_bytes += wbytes
            if agg_numel > 0:
                result = agg_bytes / agg_numel

        self._storage_dtype_cache[ck] = result
        return result

    # component (top-level subfolder) -> total params, per model. Cached.
    _component_shares_cache: Dict[str, Dict[str, int]] = {}

    def _component_param_shares(self, model_key: str, resolved_name: str,
                                cfg: dict) -> Dict[str, int]:
        """Map each pipeline component → its parameter count (numel).

        Groups every ``.safetensors`` file by its TOP-LEVEL subfolder name
        (``transformer``, ``transformer_2``, ``text_encoder``, ``vae`` …) — i.e.
        the diffusers component layout — and sums the parameters per component.
        Used to weight the effective quantization multiplier by each component's
        real share of the model, so a pipeline that is 99 % quantized isn't
        treated as if 30 % stays dense. Returns {} when it can't be determined.
        """
        ck = resolved_name or model_key
        cached = self._component_shares_cache.get(ck)
        if cached is not None:
            return cached

        import os
        shares: Dict[str, int] = {}
        candidates = []
        for v in (resolved_name, cfg.get('path'), cfg.get('model_path'), cfg.get('model')):
            if v and isinstance(v, str):
                candidates.append(v)

        def _record(root_dir: str, file_path: str):
            rel = os.path.relpath(file_path, root_dir)
            comp = rel.split(os.sep)[0]
            # Files at the pipeline root (no subfolder) → bucket as 'root'.
            if comp.endswith('.safetensors'):
                comp = 'root'
            numel, _ = self._safetensors_numel_bytes(os.path.realpath(file_path))
            if numel > 0:
                shares[comp] = shares.get(comp, 0) + numel

        try:
            scanned = False
            for c in candidates:
                if os.path.isdir(c):
                    for r, _, files in os.walk(c):
                        for fn in files:
                            if fn.endswith('.safetensors'):
                                _record(c, os.path.join(r, fn))
                    scanned = True
                    break
            if not scanned:
                from codai.models.cache import _scan_hf_cache as scan_cache_dir
                from codai.models.cache import get_all_cache_dirs, is_huggingface_model_id
                hf_dir = get_all_cache_dirs().get("huggingface")
                for c in candidates:
                    repo_id = c.split(":", 1)[1] if ":" in c else c
                    if not (hf_dir and is_huggingface_model_id(repo_id)):
                        continue
                    info = scan_cache_dir(hf_dir)
                    if info is None:
                        raise RuntimeError('hf cache scan unavailable')
                    for repo in info.repos:
                        if repo.repo_id != repo_id:
                            continue
                        revs = sorted(repo.revisions,
                                      key=lambda rv: rv.last_modified, reverse=True)
                        if revs:
                            snap = str(revs[0].snapshot_path)
                            for fobj in revs[0].files:
                                fp = str(fobj.file_path)
                                if fp.endswith('.safetensors'):
                                    _record(snap, fp)
                    if shares:
                        break
        except Exception:
            shares = {}

        self._component_shares_cache[ck] = shares
        return shares

    # Repo-name markers for a checkpoint published pre-quantized. Only used
    # when config.json can't be read: the name is a hint, the file is proof.
    _PREQUANT_NAME_MARKERS = (
        "bnb-4bit", "bnb_4bit", "bnb-8bit", "bnb_8bit",
        "-4bit", "_4bit", "-8bit", "_8bit",
        "-awq", "_awq", "-gptq", "_gptq", "-nf4", "_nf4",
        "-int4", "_int4", "-int8", "_int8", "-fp8", "_fp8",
    )

    def _is_prequantized_checkpoint(self, model_key: str, resolved_name: str,
                                    cfg: dict) -> bool:
        """Whether this checkpoint's weights are ALREADY quantized on disk.

        The same situation as a GGUF, reached by a different route: a repo
        published pre-quantized (``unsloth/...-bnb-4bit``, an AWQ or GPTQ
        build, an fp8 release) stores a ``quantization_config`` in its
        ``config.json``, and transformers/diffusers then load those weights AS
        THEY ARE. Nothing dequantizes them.

        That matters because the estimate normalises storage precision to load
        precision, and ``_storage_bytes_per_elem`` correctly measures such a
        checkpoint at ~1 byte/elem. Dividing the default 2-byte load precision
        by that gives a factor of ~1.7 -- i.e. the estimate assumed the model
        would expand to bf16 on the way in.

        Measured on zeiss 2026-10-27: ``Z-Image-Turbo-unsloth-bnb-4bit``, a
        16.3 GB 4-bit checkpoint, estimated **30.03 GB** against a 24 GB card.
        Nothing could ever free that much, so every still was generated with
        the pipeline partly on the CPU -- ~72 s for one 768x1344 image from a
        few-step turbo model that should take seconds. The operator had no
        ``load_in_4bit`` set, and correctly so: there is nothing to ask for
        when the weights arrive quantized.

        Decided from ``config.json`` where it can be read (that is the field
        transformers itself dispatches on), falling back to the repo name.
        Cached per model; never raises.
        """
        ck = resolved_name or model_key or ""
        cached = self._prequantized_cache.get(ck)
        if cached is not None:
            return cached

        import json as _json
        import os

        result = False
        candidates = [v for v in (resolved_name, cfg.get("path"),
                                  cfg.get("model_path"), cfg.get("model"),
                                  model_key)
                      if v and isinstance(v, str)]

        # 1) config.json -- the authoritative answer. A diffusers pipeline keeps
        #    the quantized component one level down (transformer/, text_encoder/),
        #    so those are checked too.
        conf_paths = []
        for c in candidates:
            base = c.split(":", 1)[1] if ":" in c and not os.path.exists(c) else c
            if os.path.isdir(base):
                conf_paths.append(os.path.join(base, "config.json"))
                conf_paths.append(os.path.join(base, "model_index.json"))
                for sub in ("transformer", "text_encoder", "unet"):
                    conf_paths.append(os.path.join(base, sub, "config.json"))
        if not conf_paths:
            # HuggingFace hub cache: find the newest snapshot directory.
            try:
                from codai.models.cache import _scan_hf_cache as scan_cache_dir
                from codai.models.cache import (get_all_cache_dirs,
                                                is_huggingface_model_id)
                hf_dir = get_all_cache_dirs().get("huggingface")
                for c in candidates:
                    repo_id = c.split(":", 1)[1] if ":" in c else c
                    if not (hf_dir and is_huggingface_model_id(repo_id)):
                        continue
                    info = scan_cache_dir(hf_dir)
                    if info is None:
                        raise RuntimeError('hf cache scan unavailable')
                    for repo in info.repos:
                        if repo.repo_id != repo_id:
                            continue
                        revs = sorted(repo.revisions,
                                      key=lambda r: r.last_modified, reverse=True)
                        for fobj in (revs[0].files if revs else []):
                            fp = str(fobj.file_path)
                            if os.path.basename(fp) == "config.json":
                                conf_paths.append(fp)
                    if conf_paths:
                        break
            except Exception:
                pass

        for cp in conf_paths[:24]:
            try:
                with open(cp) as fh:
                    blob = _json.load(fh)
            except Exception:
                continue
            if not isinstance(blob, dict):
                continue
            # Top level, or nested under a component entry.
            if blob.get("quantization_config"):
                result = True
                break
            for v in blob.values():
                if isinstance(v, dict) and v.get("quantization_config"):
                    result = True
                    break
            if result:
                break

        # 2) The repo name, when no config could be read.
        if not result and not conf_paths:
            blob = " ".join(candidates).lower()
            result = any(m in blob for m in self._PREQUANT_NAME_MARKERS)

        self._prequantized_cache[ck] = result
        return result

    @staticmethod
    def _load_bytes_per_elem(cfg: dict) -> float:
        """Bytes/elem for the configured LOAD precision (default fp16 = 2)."""
        prec = str((cfg or {}).get('precision') or '').lower()
        if prec in ('f32', 'fp32', 'float32'):
            return 4.0
        if prec in ('f16', 'fp16', 'bf16', 'float16', 'bfloat16', 'half'):
            return 2.0
        return 2.0  # default load precision for HF/diffusers is half

    # LoRA adapters load into VRAM alongside the base weights; applying/fusing
    # them also briefly holds extra copies. Scale the raw adapter size to cover
    # that transient spike.
    _LORA_SPIKE_FACTOR = 1.3

    @classmethod
    def _path_or_hf_size_bytes(cls, spec: str) -> int:
        """Best-effort on-disk size for a LoRA/adapter spec (file, dir, or HF id)."""
        import os
        if not spec or not isinstance(spec, str):
            return 0
        try:
            if os.path.isfile(spec):
                return os.path.getsize(spec)
            if os.path.isdir(spec):
                total = 0
                for root, _, files in os.walk(spec):
                    for f in files:
                        if f.endswith((".safetensors", ".bin", ".pt", ".ckpt")):
                            try:
                                total += os.path.getsize(os.path.join(root, f))
                            except OSError:
                                pass
                return total
        except OSError:
            pass
        # HuggingFace repo id → scan local hub cache.
        try:
            from codai.models.cache import is_huggingface_model_id
            if is_huggingface_model_id(spec):
                return cls._hf_cached_model_size_bytes(spec)
        except Exception:
            pass
        return 0

    def _lora_vram_gb(self, specs) -> float:
        """Approx. extra VRAM (GB) for one or more LoRA adapters (× spike factor).

        `specs` may be a path/id string, a list of those, or a list of objects
        exposing a `.model` attribute (LoraConfig) / dicts with a 'model' key.
        """
        if not specs:
            return 0.0
        if isinstance(specs, (str, bytes)):
            specs = [specs]
        total_bytes = 0
        for s in specs:
            path = None
            if isinstance(s, str):
                path = s
            elif isinstance(s, dict):
                path = s.get("model") or s.get("path") or s.get("lora") or s.get("name")
            else:
                path = getattr(s, "model", None) or getattr(s, "path", None)
            if path:
                total_bytes += self._path_or_hf_size_bytes(path)
        if total_bytes <= 0:
            return 0.0
        return (total_bytes / 1e9) * self._LORA_SPIKE_FACTOR

    def _config_lora_vram_gb(self, cfg: dict) -> float:
        """Extra VRAM for LoRA(s) declared in the model config (lora_path/dir)."""
        if not isinstance(cfg, dict):
            return 0.0
        specs = []
        for key in ("lora_path", "lora_model_dir"):
            v = cfg.get(key)
            if v:
                specs.append(v)
        return self._lora_vram_gb(specs)

    @staticmethod
    def _kv_cache_size_factor(cache_type) -> float:
        """KV-cache bytes-per-element relative to f16 (=1.0), by llama.cpp cache
        type. Quantized caches are much smaller, so the runtime KV reserve should
        shrink accordingly (q4_0 ≈ 0.27× f16). Unset/unknown → f16 (1.0)."""
        t = str(cache_type or "").strip().lower().replace("-", "_")
        return {
            "": 1.0, "f16": 1.0, "f32": 2.0, "bf16": 1.0,
            "q8_0": 0.53,
            "q5_1": 0.34, "q5_0": 0.33,
            "q4_1": 0.28, "q4_0": 0.27,
        }.get(t, 1.0)

    def _runtime_reserve_gb(self, cfg: dict, model_key: str, base_gb: float) -> float:
        """Extra VRAM the model needs at RUNTIME beyond its resident weights.

        A model occupies its weights at load time, but inference allocates more:
        the KV cache (autoregressive text/vision, grows with context length),
        attention/temporal activations and the VAE-decode spike (diffusion
        image/video). The eviction estimate and the persisted measurement must
        account for this so we reserve enough headroom and don't OOM mid-run.
        Returned as GB to add on top of `base_gb` (the weight footprint).
        """
        if base_gb <= 0:
            return 0.0
        mtype = self._model_type_of(model_key)
        if mtype in ("text", "vision"):
            # KV cache + activations scale with context length.
            try:
                n_ctx = int(cfg.get("n_ctx") or cfg.get("context_size") or 2048)
            except (TypeError, ValueError):
                n_ctx = 2048
            ctx_factor = min(3.0, max(1.0, n_ctx / 4096.0))
            # The KV-cache part of the reserve scales with the cache quantization:
            # a q4_0 KV cache is ~4x smaller than f16, so reserving an f16-sized KV
            # for a quantized cache wildly over-estimates and forces needless CPU
            # offload at large n_ctx. Scale only the KV term (0.08*ctx_factor); the
            # 0.10 base (activations/compute buffers) is unaffected by KV dtype.
            kv_factor = (self._kv_cache_size_factor(cfg.get("cache_type_k"))
                         + self._kv_cache_size_factor(cfg.get("cache_type_v"))) / 2.0
            return base_gb * (0.10 + 0.08 * ctx_factor * kv_factor)   # ~0.13–0.34×
        if mtype == "video":
            return base_gb * 0.08   # temporal activations + VAE decode (tiling-capped)
        if mtype == "image":
            return base_gb * 0.08
        return base_gb * 0.08

    def _quantized_cache_gb(self, model_key: str, resolved_name: str, cfg: dict) -> float:
        """Actual on-disk size (GB) of this model's quantized pipeline cache, or 0.

        UNIVERSAL footprint rule: a model that loads ALREADY-QUANTIZED weights (our
        per-component / monolithic pipeline cache, a GGUF, a pre-quantized repo)
        needs exactly that many bytes — the stored size IS the real footprint, so NO
        quant factor applies. Only an unquantized source we quantize AT LOAD gets the
        quant reduction. The cache size is also authoritative over a stale
        used_vram_gb (e.g. one left as the fp32 disk size). Returns 0 when there's no
        cache, so the caller falls back to the factor-based estimate."""
        try:
            import glob
            from codai.models import pipeline_cache as _pc
            if not _pc.enabled():
                return 0.0
            name = resolved_name or model_key or ""
            # Strip a leading type prefix ("video:"/"image:"/…) — the cache is keyed
            # by the bare model name/path, as the loaders key it.
            if ":" in name and name.split(":", 1)[0] in (
                    "video", "image", "audio", "tts", "vision",
                    "audio_gen", "embedding", "spatial"):
                name = name.split(":", 1)[1]
            # Find the cache by MODEL NAME, not the exact config signature: the
            # signature suffix drifts with minor config edits, but ANY quantized
            # build of this model gives a sound footprint for eviction. Match
            # '<safe_name>__*', ignore in-progress '.building' dirs, take the largest.
            pattern = os.path.join(_pc.cache_root(), _pc._safe_name(name) + "__*")
            dirs = [d for d in glob.glob(pattern)
                    if os.path.isdir(d) and not d.endswith(".building")]
            if not dirs:
                return 0.0
            memo = getattr(self, "_cache_size_memo", None)
            if memo is None:
                memo = self._cache_size_memo = {}
            best = 0.0
            for cdir in dirs:
                try:
                    mtime = os.path.getmtime(cdir)
                except OSError:
                    mtime = 0.0
                cached = memo.get(cdir)
                if cached and cached[0] == mtime:
                    gb = cached[1]
                else:
                    total = 0
                    for root, _, files in os.walk(cdir):
                        for fn in files:
                            try:
                                total += os.path.getsize(os.path.join(root, fn))
                            except OSError:
                                pass
                    gb = total / 1e9
                    memo[cdir] = (mtime, gb)
                best = max(best, gb)
            # Ignore a trivially-small dir (only markers / an aborted build).
            return best if best >= 0.5 else 0.0
        except Exception:
            return 0.0

    def _get_model_used_vram_gb(self, model_key: str, resolved_name: str = None,
                                requested_id: str = None) -> float:
        """Return VRAM requirement in GB for a model.

        Priority:
        1. Explicit ``used_vram_gb`` in the model's config entry.
        2. Measured actual VRAM delta from a previous load of this model.
        3. File size of a local weight file, adjusted for quantization/offload.
        4. HuggingFace hub cache size (dense shards or largest GGUF), adjusted.
        Returns 0 when the requirement cannot be determined.
        """
        # ds4 (DeepSeek-V4) models are served by an external ds4-server that manages
        # its own memory (SSD-streamed MoE experts), so the GGUF file size (100GB+)
        # is NOT its VRAM footprint. Reporting that would make coderai try to evict
        # ~128 GB on every request (needless churn) and mis-message CPU/disk offload.
        # Use the measured value if we have one, else a modest fixed reserve.
        try:
            # LongCat-Video runs in an isolated-venv subprocess, so there is no torch
            # object here to size and the checkpoint on disk is ~83 GB across variants —
            # nothing like the footprint. Its key is longcat:<path>#<config_id|variant>,
            # and the measurement the worker writes back after a load is the only honest
            # figure: the 13.6B DiT is ~27 GB at bf16, but the real peak depends on the
            # variant (bf16/fp8/int8), the stage and the offload mode, and no official
            # number exists. Until measured, reserve the starting estimate.
            if str(model_key or "").startswith("longcat:"):
                measured = self._measured_vram_gb.get(model_key)
                if not measured and resolved_name:
                    measured = self._measured_vram_gb.get(resolved_name)
                if measured:
                    return float(measured)
                try:
                    from codai.api.longcat_worker import DEFAULT_VRAM_GB
                    return float(DEFAULT_VRAM_GB)
                except Exception:
                    return 24.0
            if ds4_should_handle(model_key) or (resolved_name and ds4_should_handle(resolved_name)):
                measured = self._measured_vram_gb.get(model_key)
                if not measured and resolved_name:
                    measured = self._measured_vram_gb.get(resolved_name)
                return float(measured) if measured else 12.0
            # colibri (GLM-5.2) is a normal citizen of the VRAM eviction system: it
            # streams MoE experts and pins only a CONFIGURABLE resident tier
            # (CUDA_EXPERT_GB), so — unlike ds4 — it coexists and is evicted like any
            # other model. Estimate its footprint from the configured tier (+ a small
            # allowance for non-expert weights/KV) so the standard coexist/evict math
            # works; the measured value wins once we have one.
            if colibri_should_handle(model_key) or (resolved_name and colibri_should_handle(resolved_name)):
                measured = self._measured_vram_gb.get(model_key)
                if not measured and resolved_name:
                    measured = self._measured_vram_gb.get(resolved_name)
                if measured:
                    return float(measured)
                cfg = get_active_colibri_config()
                ceg = (getattr(cfg, "cuda_expert_gb", "") or "").strip() if cfg else ""
                try:
                    if ceg and ceg.replace(".", "", 1).isdigit():
                        return float(ceg) + 3.0    # expert tier + non-expert weights/KV
                except (TypeError, ValueError):
                    pass
                return 14.0                          # modest default until measured
            # vLLM (external, isolated venv) pre-allocates gpu_memory_utilization × total
            # VRAM up front and manages it in its own process. Report THAT as its footprint
            # so the standard evict-before-load path frees enough room (with gmu=0.9 this
            # evicts ~everything, i.e. effectively exclusive; a low gmu co-tenants).
            if vllm_should_handle(model_key) or (resolved_name and vllm_should_handle(resolved_name)):
                measured = self._measured_vram_gb.get(model_key)
                if not measured and resolved_name:
                    measured = self._measured_vram_gb.get(resolved_name)
                if measured:
                    return float(measured)
                vcfg = get_active_vllm_config()
                gmu = float(getattr(vcfg, "gpu_memory_utilization", 0.9) or 0.9) if vcfg else 0.9
                total = self._total_vram_gb()
                return round(gmu * total, 1) if total > 0 else 20.0
        except Exception:
            pass
        # Resolve by basename/alias too — a model requested by basename would
        # otherwise miss self.config (keyed by full path), return 0, and skip the
        # eviction that makes room for it (→ OOM loading on top of a resident model).
        cfg = self._config_for_model(model_key)
        if not cfg and resolved_name:
            cfg = self._config_for_model(resolved_name)
        # Multi-config: two entries can share one weights file and differ only in
        # settings (lisa = the 26B at n_ctx 178000, lisa-32k = the same file at
        # 32768 — measured 51.97 GB vs 14.33 GB). When the key we were given is the
        # PATH, it matches whichever sibling registered it, so a request for the
        # small one was sized with the big one's footprint: "need 52.0 GB, have
        # 12.6 GB free" evicted the very model that was already serving, then
        # reloaded it at 18 of 65 layers. Prefer the config of the name actually
        # REQUESTED whenever it names a same-path sibling.
        # First, the reliable discriminator: an entry whose `alias` IS the id the
        # caller asked for. Aliases are unique per entry, so this needs no path
        # comparison and does not care how self.config happens to be keyed —
        # _config_for_model() resolves an alias THROUGH the alias map to the shared
        # path, which lands on the sibling and is exactly what went wrong here.
        _sized_by_alias = False
        if requested_id:
            for _k, _c in (self.config or {}).items():
                if isinstance(_c, dict) and _c.get('alias') == requested_id and _c is not cfg:
                    print(f"  [vram-est] sizing '{requested_id}' by its own config "
                          f"(shares a weights file with '{str(model_key).split('/')[-1]}')")
                    cfg = _c
                    _sized_by_alias = True
                    break
                if isinstance(_c, dict) and _c.get('alias') == requested_id:
                    _sized_by_alias = True      # already the right entry
                    break
        # Only when the alias did NOT settle it. This loop looks the candidate
        # up with _config_for_model, which resolves an alias THROUGH the alias
        # map to the shared path -- landing on whichever sibling registered it,
        # which is the exact mistake the block above exists to correct. Left
        # unguarded it overwrote the right answer with the wrong one: measured
        # 2026-11-01, "sizing 'Krea-2-RealDream' by its own config" was printed
        # and the estimate still came out as Krea-2-Turbo's 9.68 GB for a model
        # that measures 17.22 GB, because `resolved_name` is the shared path
        # and its config is the sibling's.
        for _cand in () if _sized_by_alias else (requested_id, resolved_name):
            if not _cand or _cand == model_key:
                continue
            _req = self._config_for_model(_cand)
            if _req and cfg and _req is not cfg:
                _p1 = str((cfg.get('path') or cfg.get('model_path') or '')).strip()
                _p2 = str((_req.get('path') or _req.get('model_path') or '')).strip()
                if _p1 and _p1 == _p2:
                    print(f"  [vram-est] '{_cand}' and '{model_key}' share "
                          f"{_p1.split('/')[-1]} — using the requested config's own size")
                    cfg = _req
                    break
        # Unwrap a forwarded `_raw_cfg` so we see the ORIGINAL model entry the
        # same way the loaders do (build_kwargs_from_config only copies a few
        # keys to the top level — component_quantization lives ONLY in _raw_cfg).
        # Without this the per-component quant map is invisible here and the
        # estimate stays at full precision (e.g. 54 GB instead of ~25 GB).
        if isinstance(cfg, dict) and isinstance(cfg.get('_raw_cfg'), dict):
            _merged = dict(cfg)
            for _k, _v in cfg['_raw_cfg'].items():
                _merged.setdefault(_k, _v)
            cfg = _merged

        # --- Read quantization / offload settings from model config ---
        # These come from the coderai model configuration and dramatically
        # change how much VRAM the model actually occupies.  Read them FIRST so
        # they apply to every estimate path, including the explicit value below.
        load_in_4bit = cfg.get("load_in_4bit", False)
        load_in_8bit = cfg.get("load_in_8bit", False)
        offload_strategy = cfg.get("offload_strategy") or "auto"
        max_gpu_percent = cfg.get("max_gpu_percent")  # explicit cap, 0-100

        explicit = cfg.get("used_vram_gb")

        # Effective quantization multiplier (fraction of full-precision weight
        # size that remains in memory). Honours BOTH the global load_in_4/8bit
        # flags AND per-component quantization (component_quantization map), so a
        # diffusion pipeline whose transformer/text_encoder are 4-bit isn't
        # wildly over-estimated at full precision.
        quant_mult = self._effective_quant_multiplier(
            cfg, load_in_4bit, load_in_8bit, model_key, resolved_name)

        # Precision normalization: used_vram_gb / disk-scan baselines are STORAGE
        # sizes at the on-disk dtype (e.g. Wan2.2 ships fp32 → 4 bytes/elem), but
        # the quant divisors are fp16-relative and the model loads at `precision`
        # (bf16/fp16 → 2 bytes). Without this a 4-bit fp32 model is ~2× over-
        # estimated (151 GB → 49 instead of ~24). factor = load_bytes/storage_bytes.
        _storage_bpe = self._storage_bytes_per_elem(model_key, resolved_name, cfg)
        _load_bpe = self._load_bytes_per_elem(cfg)
        prec_factor = (_load_bpe / _storage_bpe) if _storage_bpe > 0 else 1.0

        # GGUF files are ALREADY quantized on disk and llama.cpp loads the baked-in
        # quantization — it ignores load_in_4bit/load_in_8bit entirely. The stored
        # used_vram_gb and file-size baselines already reflect that quantized
        # footprint, so applying the 4/8-bit quant multiplier (or a storage→load
        # precision normalization) on top would 2–3× UNDER-estimate the real
        # resident size and let the loader try to fit a model that doesn't fit.
        _gguf_path = str(cfg.get("path") or resolved_name or model_key or "")
        _is_gguf = (_gguf_path.endswith(".gguf") or "gguf" in _gguf_path.lower()
                    or cfg.get("model_type") == "gguf_models")
        # An HF checkpoint published pre-quantized is the same case as a GGUF:
        # the bytes on disk ARE the loaded footprint, so neither the fp16-
        # relative quant divisor nor the storage->load precision normalization
        # applies. Without this a 4-bit release was inflated by ~1.7x and the
        # planner concluded it could not fit a card it fits comfortably.
        _is_prequant = False
        if not _is_gguf:
            try:
                _is_prequant = self._is_prequantized_checkpoint(
                    model_key, resolved_name, cfg)
            except Exception:
                _is_prequant = False
            if _is_prequant:
                quant_mult = 1.0
                prec_factor = 1.0

        if _is_gguf:
            quant_mult = 1.0
            prec_factor = 1.0
            # n_gpu_layers controls how much of a GGUF actually lands in VRAM.
            # With 0 layers on the GPU the weights live in CPU RAM / are mmap'd
            # from disk, so the GPU only needs compute/KV buffers — don't reserve
            # the whole model (which would force needless eviction of other
            # models on every load attempt). A partial positive count is left
            # conservative since the total layer count isn't known here.
            try:
                _ngl = int(cfg.get("n_gpu_layers")) if cfg.get("n_gpu_layers") is not None else -1
            except (TypeError, ValueError):
                _ngl = -1
            if _ngl == 0:
                quant_mult = 0.0

        def _dbg_est(source: str, value: float) -> float:
            try:
                from codai.api.state import get_global_debug
                if get_global_debug():
                    print(f"  [vram-est][debug] key='{model_key}' source={source} "
                          f"-> {value:.2f} GB | used_vram_gb={explicit} "
                          f"measured_cfg={cfg.get('measured_vram_gb')} "
                          f"component_quantization={cfg.get('component_quantization')} "
                          f"load_in_4bit={load_in_4bit} load_in_8bit={load_in_8bit} "
                          f"prequantized={_is_prequant} "
                          f"quant_mult={quant_mult:.3f} "
                          f"prec(load{_load_bpe:.0f}/disk{_storage_bpe:.0f})={prec_factor:.2f}")
            except Exception:
                pass
            return value

        def _apply_factors(raw_weights_gb: float, from_disk: bool = True) -> float:
            """Adjust raw weight size for quantization and GPU-offload settings.

            ``from_disk`` says whether the baseline was measured from the bytes
            on disk. The precision normalization (storage bytes-per-element ->
            load bytes-per-element) only means something there. A configured
            ``used_vram_gb`` is a VRAM figure by definition and by convention an
            UNQUANTIZED one, so the quantization multiplier applies to it and
            the precision ratio does not -- applying it halves a number that was
            already in the right units.

            Measured on zeiss 2026-10-31. gme-Qwen2-VL-7B-Instruct declares
            used_vram_gb=17.0 with load_in_4bit, and its config.json says
            torch_dtype float32, so:

                source=used_vram_gb -> 2.75 GB | used_vram_gb=17.0
                load_in_4bit=True quant_mult=0.300 prec(load2/disk4)=0.50

            17.0 x 0.300 = 5.1 GB, which matches the 5.64 GB the loader then
            measured; the extra x0.50 took it to 2.75. The load was admitted
            against that figure, really took 5.6 GB, left 954 MiB on the card,
            and the first forward pass died with "CUDA out of memory. Tried to
            allocate 1.02 GiB" -- an under-estimate in the one direction that
            cannot be recovered from.
            """
            gpu_gb = raw_weights_gb * quant_mult
            if from_disk:
                gpu_gb *= prec_factor

            # When offload is active the model is split across GPU + CPU RAM.
            # Only the GPU portion counts toward free-VRAM requirements.
            if offload_strategy and offload_strategy != "none":
                if max_gpu_percent is not None:
                    # User has set an explicit GPU cap — honour it.
                    gpu_gb = gpu_gb * max(0.0, min(1.0, float(max_gpu_percent) / 100.0))
                else:
                    # Conservative default: assume the model will use at most
                    # 93 % of whatever GPU headroom exists.  Since we don't know
                    # the exact GPU size here, cap the estimate at gpu_gb itself
                    # (no reduction) so eviction is still triggered when needed.
                    # The actual split is decided by transformers/accelerate at
                    # load time.
                    pass  # no reduction — be conservative

            # Add the runtime reserve (KV cache / activations / VAE-decode spike)
            # so the estimate reflects the model's PEAK footprint, not just its
            # resident weights — otherwise eviction frees too little and the run
            # OOMs mid-generation. Type-aware (ctx-scaled for text).
            return gpu_gb + self._runtime_reserve_gb(cfg, model_key, gpu_gb)

        # Resolve a real measurement (this run via `_measured_vram_gb`, or the
        # persisted, system-owned `measured_vram_gb` field from a prior load). It
        # already reflects quant/precision/offload, so it's used WITHOUT factors.
        measured = self._measured_vram_gb.get(model_key)
        if not measured:
            _cm = cfg.get("measured_vram_gb")
            # A measurement is only valid for the quantization it was taken
            # under. Change the map and the stored number describes a model
            # that no longer exists -- and because force_vram_update makes the
            # measurement WIN, the stale figure keeps deciding placement.
            #
            # Measured 2026-10-29: Wan2.2-TI2V-5B carried measured_vram_gb=40.0
            # from a load where only its text encoder was quantized (its map
            # named text_encoder and vae; vae is conv-only, so bitsandbytes
            # skipped it and an fp32 18.63 GB transformer loaded whole). Once
            # the transformer is quantized the same pipeline is about 10 GB,
            # but 40.0 would have gone on forcing CPU offload on a 25.3 GB card
            # until some unlucky load happened to re-measure it.
            _sig_now = self._quant_signature(cfg)
            _sig_then = cfg.get("measured_quant_sig")
            if _cm and _sig_now and _sig_then and _sig_then != _sig_now:
                print(f"  Ignoring measured_vram_gb={_cm} for '{model_key}': "
                      f"recorded under different quantization settings "
                      f"({_sig_then} != {_sig_now}); re-measuring this load.")
                _cm = None
            if _cm:
                try:
                    measured = float(_cm)
                except (TypeError, ValueError):
                    measured = None

        # force_vram_update: the real measurement ALWAYS wins — even over a
        # configured used_vram_gb — and is refreshed from reality every run.
        if bool(cfg.get("force_vram_update")) and measured:
            return _dbg_est("measured(force)", float(measured))

        # UNIVERSAL already-quantized rule: if a quantized pipeline cache for this
        # model exists on disk, those bytes ARE its full footprint — use the cache's
        # actual size with NO quant factor (it's already quantized). This beats a
        # stale used_vram_gb (which may be the unquantized disk size, e.g. an fp32
        # 151 GB) and needs no per-model tuning. Only models quantized AT LOAD fall
        # through to the factor-based estimate below.
        _cache_gb = self._quantized_cache_gb(model_key, resolved_name, cfg)
        if _cache_gb > 0:
            return _dbg_est(
                "quantized-cache-size",
                _cache_gb + self._runtime_reserve_gb(cfg, model_key, _cache_gb)
                + self._config_lora_vram_gb(cfg))

        # used_vram_gb set in config is AUTHORITATIVE — use it as-is (with the
        # usual quant/offload factors) and never override it with a measurement.
        # Per user intent: a configured value must remain unchanged even if the
        # resulting estimate is imperfect (unless force_vram_update is set).
        # Config-declared LoRA(s) are added on top — they load into VRAM beyond
        # the base weights. (Not added to forced/measured: forced is the user's
        # final number; a measurement already reflects any load-time adapters.)
        try:
            _explicit_val = float(explicit) if explicit is not None else None
        except (TypeError, ValueError):
            _explicit_val = None
        if _explicit_val is not None and _explicit_val > 0:
            # `used_vram_gb` is a STORAGE-size baseline: the quant/precision
            # factors are applied ON TOP of it. So a value below the weights
            # actually on disk is scaled DOWN again, and the error compounds in
            # the one direction that is dangerous -- the load proceeds and then
            # fails, instead of being refused or making room.
            #
            # It is not always a number anyone checked. The post-download
            # backfill writes `cached_size * 1.2`, and it runs from the download
            # thread, so an interrupted or still-running fetch leaves a figure
            # for a fraction of the checkpoint. Measured on zeiss 2026-10-30:
            # Qwen/Qwen3.5-9B carried used_vram_gb=7.795 for a 19 GB bf16
            # checkpoint (6.5 GB downloaded x 1.2), and with load_in_4bit the
            # estimate came out 7.795 x 0.300 + reserve = 3.13 GB. The loader
            # read 5.6 GB free, concluded it fitted three times over, tried a
            # full-GPU load of a model needing ~6.5 GB, and failed -- reporting
            # "needs about 3.1 GB ... 5.6 GB is free", which reads like a bug in
            # the eviction rather than in the number.
            #
            # The checkpoint on disk is measurable fact, available right here,
            # so it is used as a floor. Only ever upward: a configured value
            # that is already larger is the operator's, and this must not
            # quietly shrink it (the whole point of the field is that a
            # configured number stays put).
            # ONLY for a single-file / single-checkpoint model. A diffusers
            # repository's on-disk size is NOT a lower bound on its VRAM: the
            # cache holds every component (transformer, two text encoders, VAE)
            # and routinely duplicate formats and variants -- .bin beside
            # .safetensors, fp32 beside fp16 -- of which one subset loads.
            #
            # Measured the same night this floor was added, which is how the
            # mistake was found: FLUX.2-klein-4B declares used_vram_gb=17.0 and
            # really occupies 17.24 GB (the eviction log says so), while its
            # cached repo is ~23.7 GB. The floor raised the estimate to
            # 25.61 GB -- past the 24 GB card -- so every load declared "this
            # model needs more than the whole card", evicted the resident
            # fleet, and achieved nothing. An over-estimate on an image
            # pipeline costs other models their residency; the under-estimate
            # this floor exists to stop was a text model attempting a load that
            # could not fit. Different failure, different direction, and the
            # floor belongs only where it was measured to help.
            _mtype = ""
            try:
                _mtype = self._model_type_of(model_key) or ""
            except Exception:
                _mtype = ""
            _single_file = _mtype in ("text", "vision") and str(
                cfg.get("model_type") or "") not in ("image_models", "video_models")
            # Nor when another entry shares this weights file and declares a
            # different size. Two configs over one checkpoint differ for real:
            # lisa and lisa-32k are the same 26B GGUF at n_ctx 178000 and 32768,
            # measured 51.97 GB and 14.33 GB, and an acceleration variant points
            # at its sibling's weights on purpose. For the smaller of such a pair
            # the file on disk is not a bound at all -- the floor sized a 22 GB
            # card by its 126 GB sibling's checkpoint, which is the very
            # mis-sizing the same function's requested_id disambiguation exists
            # to undo. What this floor catches is a half-downloaded checkpoint,
            # and no sibling declares a size for one of those.
            _mypath = str((cfg.get('path') or cfg.get('model_path') or '')).strip()
            if _single_file and _mypath:
                for _sib in (self.config or {}).values():
                    if not isinstance(_sib, dict) or _sib is cfg:
                        continue
                    if str((_sib.get('path') or _sib.get('model_path')
                            or '')).strip() != _mypath:
                        continue
                    try:
                        _sib_val = float(_sib.get('used_vram_gb'))
                    except (TypeError, ValueError):
                        continue
                    if _sib_val > 0 and abs(_sib_val - _explicit_val) > 0.01:
                        _single_file = False
                        break
            _floor = (self._disk_weights_gb(model_key, resolved_name, cfg)
                      if _single_file else 0.0)
            if _floor and _floor > _explicit_val * 1.25:
                print(f"  used_vram_gb={_explicit_val:.3f} GB for '{model_key}' is "
                      f"well under the {_floor:.2f} GB of weights on disk — sizing "
                      f"against the disk instead (a value written before the "
                      f"download finished scales DOWN under quantization)",
                      flush=True)
                return _dbg_est("used_vram_gb(disk-floor)",
                                _apply_factors(_floor)
                                + self._config_lora_vram_gb(cfg))
            return _dbg_est("used_vram_gb",
                            _apply_factors(_explicit_val, from_disk=False)
                            + self._config_lora_vram_gb(cfg))
        if _explicit_val is not None and _explicit_val <= 0 and (measured or 0) > 0:
            # A configured ZERO is not a declaration that the model needs no
            # VRAM -- zero is this function's own "could not determine" sentinel
            # (see the docstring), and it is what the admin UI stores for a field
            # the operator never filled in. Honouring it as authoritative told
            # the planner a model was free, so nothing was evicted for it and it
            # was loaded with every layer aimed at a GPU that did not have room.
            #
            # Measured on zeiss, 2026-10-26: a 27B Q4_K_P with used_vram_gb=0 and
            # measured_vram_gb=18.0 estimated 0.00 GB against 8.6 GB free. The
            # load failed and retried down a ladder -- all -> 52 -> 39 -> 26
            # layers, each rung re-reading the weights -- for 11m50s, landed with
            # 39 of 66 layers on the CPU, and then generated so slowly that the
            # request outlived its client while still owning the GPU, queueing
            # every other model behind it.
            #
            # A real measurement is strictly better information than an unset
            # field, so it wins. An operator who truly wants no reservation has
            # n_gpu_layers=0, which is handled above and means it.
            return _dbg_est("measured-over-zero-config", float(measured))

        # No configured used_vram_gb → the real measurement is GROUND TRUTH.
        if measured:
            return _dbg_est("measured", float(measured))

        # Build a list of candidate paths/IDs to check
        candidates = []
        if resolved_name:
            candidates.append(resolved_name)
        # --- LongCat: a known resident set, not a directory sum ---
        _lc_gb = self._longcat_resident_gb(cfg, model_key, resolved_name, _load_bpe)
        if _lc_gb > 0:
            return _dbg_est("longcat-variant",
                            _lc_gb + self._runtime_reserve_gb(cfg, model_key, _lc_gb))

        candidates.append(model_key)
        if ":" in model_key:
            candidates.append(model_key.split(":", 1)[1])
        for field in ("path", "model_path", "model"):
            v = cfg.get(field)
            if v:
                candidates.append(v)

        import os
        local_exts = {'.gguf', '.ggml', '.bin', '.pt', '.safetensors'}

        # --- Pass 1: local file with a known extension ---
        for path in candidates:
            if not path:
                continue
            _, ext = os.path.splitext(path)
            if ext.lower() not in local_exts:
                continue
            try:
                size_bytes = os.path.getsize(path)
                weights_gb = size_bytes / 1e9
                # _apply_factors already adds the runtime reserve (incl. KV cache).
                return _apply_factors(weights_gb) + self._config_lora_vram_gb(cfg)
            except OSError:
                continue

        # --- Pass 2: HuggingFace repo ID → scan local HF hub cache ---
        from codai.models.cache import is_huggingface_model_id
        for candidate in candidates:
            if not candidate or not is_huggingface_model_id(candidate):
                continue
            # Strip any type prefix that survived (e.g. "image:org/repo")
            repo_id = candidate.split(":", 1)[1] if ":" in candidate else candidate
            if not is_huggingface_model_id(repo_id):
                continue
            size_bytes = self._hf_cached_model_size_bytes(repo_id)
            if size_bytes > 0:
                weights_gb = size_bytes / 1e9
                return _apply_factors(weights_gb) + self._config_lora_vram_gb(cfg)

        return 0

    @staticmethod
    def _safetensors_storage_bpe(directory: str) -> float:
        """Bytes per element of the dominant dtype stored in a safetensors folder.

        Read from the header — 8 bytes of length then that much JSON — so it costs
        one small read per component and never touches the weights.
        """
        import glob
        import json
        import struct

        widths = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4,
                  "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
                  "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1}
        files = sorted(glob.glob(os.path.join(directory, "*.safetensors")))
        if not files:
            return 0.0
        totals = {}
        try:
            with open(files[0], "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
        except (OSError, ValueError, struct.error):
            return 0.0
        for name, meta in header.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            dtype = str(meta.get("dtype") or "")
            shape = meta.get("shape") or []
            count = 1
            for dim in shape:
                count *= int(dim)
            totals[dtype] = totals.get(dtype, 0) + count
        if not totals:
            return 0.0
        return float(widths.get(max(totals, key=totals.get), 0) or 0.0)

    def _longcat_resident_gb(self, cfg: dict, model_key: str = "",
                             resolved: str = "", load_bpe: float = 2.0) -> float:
        """What a LongCat pipeline actually keeps on the card, or 0.0 if not LongCat.

        The generic path sizes a model by summing its whole HF cache entry. For
        LongCat that is ~74 GB — the bf16 DiT (51 GB, stored fp32), the INT8 DiT
        sitting beside it (13.6 GB), and an fp32 UMT5-XXL text encoder (22 GB) —
        so a 24 GB card was asked for 74.3 GB and everything else on the box was
        evicted before every generation.

        Only ONE DiT ever loads, chosen by ``variant``. Each component is scaled
        from its own stored dtype, because a single ratio cannot serve both an
        INT8 DiT that loads as-is and an fp32 encoder that is cast to bf16. And
        under offload the DiT and the encoder take turns on the card (see
        _place_pipeline in tools/longcat_service.py), so the peak is
        max(DiT, encoder) + VAE rather than their sum.
        """
        import os

        if str(cfg.get("backend") or "").strip().lower() != "longcat":
            return 0.0
        ref = str(cfg.get("path") or cfg.get("model_path") or resolved
                  or model_key.split(":", 1)[-1] or "")
        if not ref:
            return 0.0
        try:
            from codai.api.longcat_worker import common
            root = common().resolve_checkpoint(ref)
        except Exception:
            return 0.0
        if not os.path.isdir(root):
            return 0.0

        def _resident_gb(sub):
            """A component's size once loaded, from its size on disk."""
            base = os.path.join(root, sub)
            if not os.path.isdir(base):
                return 0.0
            total, seen = 0, set()
            for dirpath, _dirs, files in os.walk(base):
                for name in files:
                    try:
                        st = os.stat(os.path.join(dirpath, name))
                    except OSError:
                        continue
                    if st.st_ino in seen:      # the hub links blobs into snapshots
                        continue
                    seen.add(st.st_ino)
                    total += st.st_size
            disk_gb = total / 1e9
            stored = self._safetensors_storage_bpe(base)
            if stored <= 0:
                return disk_gb
            if stored <= 1.0:
                # Already quantised on disk (INT8, FP8): loaded as it is stored.
                return disk_gb
            return disk_gb * (float(load_bpe) / stored)

        variant = str(cfg.get("variant") or "bf16").strip().lower()
        dit = _resident_gb("base_model_int8" if variant == "int8" else "dit")
        if dit <= 0:
            return 0.0
        vae = _resident_gb("vae")
        encoder = _resident_gb("text_encoder")

        # A quantised text encoder is RESIDENT and much smaller, so it neither takes
        # turns with the DiT nor costs its bf16 size.
        te_quant = str(cfg.get("text_encoder_quant") or "none").strip().lower()
        try:
            from codai.api.longcat_worker import common as _lc_common
            te_fraction = _lc_common().component_quant_fraction(te_quant)
        except Exception:
            te_fraction = None
        if te_fraction is not None:
            # A MEASURED fraction of the bf16 size, not the bit width: bitsandbytes
            # quantises Linear layers only, and this encoder's embedding table is 6 GB
            # that stays put. The bits-per-weight figure was 3x too optimistic.
            encoder = encoder * float(te_fraction)
            return dit + encoder + vae

        offload = str(cfg.get("offload_strategy") or "").strip().lower()
        if offload and offload != "none":
            return max(dit, encoder) + vae
        return dit + encoder + vae

    # ------------------------------------------------------------------ #
    # leaving: a model on its way out of the card
    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    # holders: which threads hold a reference to a model
    # ------------------------------------------------------------------ #
    def _holders_state(self):
        d = self.__dict__
        if "_holders_lock" not in d:
            d["_holders_lock"] = threading.Lock()
            d.setdefault("_holders", {})
        return d["_holders"], d["_holders_lock"]

    def _hold_key(self, key):
        """Record one reference to ``key`` and return its token. The owner is
        the calling thread -- or nobody when taken on the event loop thread,
        which every request shares, so it identifies no one. The token travels
        with the reference (see _HeldIndex) and _unhold_key removes exactly
        that entry, whichever thread releases it."""
        if not key:
            return None
        holders, lock = MultiModelManager._holders_state(self)
        who = None if _on_event_loop_thread() else threading.get_ident()
        token = object()
        with lock:
            holders.setdefault(key, {})[token] = who
        return token

    def _unhold_key(self, key, token=None) -> None:
        """Drop the entry ``token`` names. Without a token (a caller that built
        its own index) only the calling thread's own entry may go -- never
        another thread's."""
        if not key:
            return
        holders, lock = MultiModelManager._holders_state(self)
        with lock:
            d = holders.get(key)
            if not d:
                return
            if token is not None:
                d.pop(token, None)
            else:
                me = threading.get_ident()
                mine = next((t for t, w in d.items() if w == me), None)
                if mine is not None:
                    d.pop(mine, None)
            if not d:
                holders.pop(key, None)

    def _holds_key(self, key) -> bool:
        """Whether the CALLING thread holds a reference to ``key`` (never true
        on the event loop thread)."""
        if not key or _on_event_loop_thread():
            return False
        holders, lock = MultiModelManager._holders_state(self)
        with lock:
            return threading.get_ident() in (holders.get(key) or {}).values()

    def _leaving_state(self):
        """``(dict key -> nesting depth, Condition)``, created on first
        use so a manager built without __init__ (tests) has them too."""
        d = self.__dict__
        if "_leaving_cv" not in d:
            d["_leaving_cv"] = threading.Condition()
            d.setdefault("_leaving", {})
        return d["_leaving"], d["_leaving_cv"]

    @contextlib.contextmanager
    def _leaving_mark(self, key: str):
        """Mark ``key`` as LEAVING for the length of the block.

        From the moment an eviction picks a model until it is gone, a new
        request for that model must not be handed the loaded instance -- that
        is what kept a busy model busy for ever while a load waited on it.
        Such a request waits (:meth:`_wait_while_leaving`) and then loads the
        model afresh, and the front, which reads ``leaving_models`` from the
        engine's health, stops treating it as resident. Nests: a key marked
        by the eviction pass and again by _evict_one stays marked until both
        are done."""
        leaving, cv = self._leaving_state()
        with cv:
            leaving[key] = leaving.get(key, 0) + 1
        try:
            yield
        finally:
            with cv:
                n = leaving.get(key, 1) - 1
                if n > 0:
                    leaving[key] = n
                else:
                    leaving.pop(key, None)
                cv.notify_all()

    def is_leaving(self, key: str) -> bool:
        leaving, cv = self._leaving_state()
        with cv:
            return bool(key) and key in leaving

    def leaving_models(self) -> list:
        """Keys being evicted right now (reported in the engine's health)."""
        leaving, cv = self._leaving_state()
        with cv:
            return sorted(leaving)

    def _leaving_key_for(self, *names) -> Optional[str]:
        """The leaving key one of ``names`` refers to, if any: the key itself,
        or the same model under its type prefix / by its file name."""
        leaving, cv = self._leaving_state()
        with cv:
            keys = list(leaving)
        if not keys:
            return None
        for n in names:
            if not n:
                continue
            n = str(n)
            for k in keys:
                if n == k or k.split(":", 1)[-1] == n \
                        or os.path.basename(k) == os.path.basename(n):
                    return k
        return None

    def _wait_while_leaving(self, *names, timeout: float = None) -> bool:
        """Block while the model behind ``names`` is being evicted; True when
        it was (the caller must then look it up again: it is gone).

        Never hands a leaving model out by returning early, except to a thread
        that already HOLDS a reference to it (the eviction is waiting for that
        very thread; making it wait would deadlock). Raises
        :class:`ModelLeaving` (retryable) at once on the event loop thread,
        where blocking would stall every request; otherwise it queues until
        the eviction is done, up to ``server.gpu_swap_wait_timeout_s``."""
        key = self._leaving_key_for(*names)
        if not key:
            return False
        if MultiModelManager._holds_key(self, key):
            return False
        if _on_event_loop_thread():
            raise ModelLeaving(f"'{key}' is being evicted to make room for another "
                               f"model; retry shortly")
        leaving, cv = self._leaving_state()
        print(f"  '{key}' is being evicted — this request waits for that to "
              f"finish and then loads it again", flush=True)
        # Queue for as long as the swap may take: this is the only queue a
        # setup without the front's swap gate (one engine) has. The leaving
        # model finishes its answers in flight, the eviction completes, and
        # this request then loads it again. Bounded by the same safety limit
        # as a sibling's release (server.gpu_swap_wait_timeout_s).
        limit = self._swap_wait_timeout_s() if timeout is None else timeout
        started = time.monotonic()
        said = 0.0
        while True:
            with cv:
                if key not in leaving:
                    return True
                cv.wait(1.0)
                if key not in leaving:
                    return True
            waited = time.monotonic() - started
            if waited >= limit:
                raise ModelLeaving(f"'{key}' was still being evicted after "
                                   f"{waited:.0f}s (server.gpu_swap_wait_timeout_s); "
                                   f"retry shortly")
            if waited - said >= _WAIT_IDLE_SAY_EVERY_S:
                said = waited
                print(f"  still waiting for '{key}' to finish leaving "
                      f"({waited:.0f}s)", flush=True)

    @contextlib.contextmanager
    def waiting_on_sibling(self, url: str):
        """Marks this engine as waiting for the co-located engine at ``url`` to
        release the card (an outgoing /internal/evict-vram in flight). If THAT
        engine now asks this one to wait for a busy model, the two may each be
        waiting on a request the other holds -- a mutual wait no timeout short
        of the safety limit would end -- so release_vram_for_sibling refuses
        that wait at once. Pairwise on purpose: a request from any OTHER engine
        is no cycle and is waited for as usual."""
        lock = self.__dict__.setdefault("_sibling_wait_lock", threading.Lock())
        key = (url or "").rstrip("/")
        with lock:
            w = self.__dict__.setdefault("_sibling_waits", {})
            w[key] = w.get(key, 0) + 1
        try:
            yield
        finally:
            with lock:
                w = self.__dict__.setdefault("_sibling_waits", {})
                n = w.get(key, 1) - 1
                if n > 0:
                    w[key] = n
                else:
                    w.pop(key, None)

    def is_waiting_on_sibling(self, url: str = None) -> bool:
        """Whether this engine is waiting on the engine at ``url`` (on any, when
        ``url`` is None)."""
        w = self.__dict__.get("_sibling_waits") or {}
        if url is None:
            return bool(w)
        return w.get((url or "").rstrip("/"), 0) > 0

    def _swap_wait_timeout_s(self) -> float:
        """``server.gpu_swap_wait_timeout_s`` (see DEFAULT_SWAP_WAIT_TIMEOUT_S)."""
        try:
            from codai.admin.routes import config_manager
            v = getattr(config_manager.config.server, "gpu_swap_wait_timeout_s",
                        DEFAULT_SWAP_WAIT_TIMEOUT_S)
            v = float(v)
            return v if v > 0 else DEFAULT_SWAP_WAIT_TIMEOUT_S
        except Exception:
            return DEFAULT_SWAP_WAIT_TIMEOUT_S

    def _is_key_busy(self, key: str) -> bool:
        """True if any instance for this key is currently serving a request.

        Evicting a busy model would move its tensors to CPU mid-forward-pass,
        which triggers a CUDA device-side assert in the in-flight request and
        corrupts the whole context.  Such models must NOT be evicted until idle.
        """
        with self._external_busy_lock:
            if self._external_busy.get(key, 0) > 0:
                return True
        pool = self.model_pools.get(key)
        if pool is not None:
            with pool._lock:
                return any(r > 0 for r in pool.ref_counts)
        # No pool (a managed engine such as Strata): its in-flight requests are
        # counted by _serving_change instead.
        serving = getattr(self, "_is_serving", None)
        return bool(serving is not None and serving(key))

    @contextlib.contextmanager
    def external_busy(self, key: str):
        """Mark `key` as serving a request for the length of this block.

        For work the instance pool cannot see — a subprocess engine's render, a
        generation on a remote worker. While it is held, eviction treats the model
        exactly like any other busy one: it is skipped, and a load that needs its
        VRAM waits for it to finish rather than pulling the card out from under
        it. That is the whole point — an in-flight render is not a candidate, it
        is something to queue behind.
        """
        with self._external_busy_lock:
            self._external_busy[key] = self._external_busy.get(key, 0) + 1
        _tok = MultiModelManager._hold_key(self, key)
        try:
            yield
        finally:
            MultiModelManager._unhold_key(self, key, _tok)
            with self._external_busy_lock:
                n = self._external_busy.get(key, 1) - 1
                if n > 0:
                    self._external_busy[key] = n
                else:
                    self._external_busy.pop(key, None)
            self._stamp_served(key)

    def _stamp_served(self, key: str) -> None:
        """A request on ``key`` just ended: its idle time starts now.

        ``_last_used`` was stamped only when a request began, so a long one
        counted as idle time. zeiss, 2026-12-11: a 25-minute turn (a 395K-token
        prompt read cold, then the answer) left Flash-Next "untouched for
        30 min" six minutes after it answered, and the idle unload threw away
        the conversation the next turn needed. A key never stamped stays
        unstamped (unload_idle_models leaves those alone on purpose).
        """
        last_used = getattr(self, "_last_used", None)
        if last_used is not None and last_used.get(key):
            last_used[key] = time.monotonic()

    def _wait_until_idle(self, key: str, timeout: float = None) -> bool:
        """Block until no instance of `key` is busy. Returns whether it went idle.

        ``timeout=None`` (the default) waits for as long as the model is still
        serving, because a request ends: eviction's rule is "wait for the busy
        model to finish, then take its VRAM", and a deadline is an exception to
        that rule dressed up as prudence. A 120 s one used to be the default,
        and what it bought was a load silently spilling to the CPU while the
        room it needed was merely in use -- measured on zeiss 2026-11-01, 1.5 GB
        short of 18.0 GB with the shortfall held by a model mid-request.

        Two things keep this from being an unbounded hang:

        * the caller never waits on the key it is making room FOR (``protect``),
          which is the one model that provably cannot go idle -- it is blocked
          on the memory this pass exists to free;
        * a model that vanishes from ``self.models`` while we wait has already
          released its VRAM, so the wait ends.

        A wait that outlasts ``_WAIT_IDLE_SAY_EVERY_S`` says so, and keeps
        saying so, so a genuinely hung generation shows up in the log as a hung
        generation instead of as an eviction that never returned.
        """
        import time as _time
        deadline = (_time.time() + timeout) if timeout is not None else None
        started = _time.time()
        said = 0.0
        while self._is_key_busy(key):
            if key not in self.models and key not in self.model_pools:
                # Unloaded under us: its VRAM is back, which is all we wanted.
                return True
            now = _time.time()
            if deadline is not None and now >= deadline:
                return False
            waited = now - started
            if waited - said >= _WAIT_IDLE_SAY_EVERY_S:
                said = waited
                print(f"  still waiting for '{key}' to finish serving "
                      f"({waited:.0f}s)", flush=True)
            _time.sleep(0.25)
        return True

    def unload_model(self, key: str) -> bool:
        """Fully unload ONE model by key: drop it from the cache + instance pool and
        free its VRAM/host RAM. Used when a config change (e.g. acceleration, which
        is fused at load time) needs the next request to reload the model fresh.

        Waits briefly if the model is mid-request; returns True if a model was
        actually unloaded."""
        if key not in self.models and key not in self.model_pools:
            return False
        if self._is_key_busy(key):
            # Bounded ON PURPOSE, unlike eviction. This is an operator action
            # with a caller waiting on an answer, and "not unloaded" is a
            # perfectly good answer; eviction has no such option, because the
            # alternative there is a load spilling to the CPU.
            if not self._wait_until_idle(key, timeout=120.0):
                print(f"  unload_model: '{key}' still busy — not unloaded")
                return False
        model_obj = self.models.pop(key, None)
        self.models_in_vram.discard(key)
        if self.current_model_key == key:
            self.current_model_key = None
        if self.active_in_vram == key:
            self.active_in_vram = None
        pool = self.model_pools.pop(key, None)
        if pool is not None:
            try:
                pool.cleanup_all()
            except Exception as e:
                print(f"  Warning cleaning pool for '{key}': {e}")
        if model_obj is not None:
            try:
                if hasattr(model_obj, 'cleanup'):
                    model_obj.cleanup()
                elif hasattr(model_obj, 'to'):
                    model_obj.to('cpu')
            except EvictionFailed as e:
                # Its server would not die: still loaded, still holding VRAM.
                self.models[key] = model_obj
                self.models_in_vram.add(key)
                if pool is not None:
                    self.model_pools[key] = pool
                print(f"  ✖ unload_model: '{key}' was NOT unloaded — {e}")
                return False
            except Exception as e:
                print(f"  Warning during unload of '{key}': {e}")
        del model_obj
        for _ in range(3):
            gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
        _trim_cpu_ram()
        return True

    @staticmethod
    def _pipeline_components(obj):
        """A diffusers pipeline's component modules by name, best effort."""
        try:
            comps = dict(getattr(obj, "components", None) or {})
        except Exception:
            comps = {}
        if not comps:
            for _n in ("transformer", "transformer_2", "unet", "vae",
                       "text_encoder", "text_encoder_2", "image_encoder"):
                _c = getattr(obj, _n, None)
                if _c is not None:
                    comps[_n] = _c
        return comps

    def _detach_components_shared_with_loaded(self, key, model_obj):
        """Unhook from ``model_obj`` anything another LOADED model still holds.

        Cards that share a weights file share their component MODULES, and
        eviction frees a pipeline by walking ``pipe.components`` and stripping
        their tensors. So unloading one sibling took the VAE and transformer
        of every other sibling with it, while those were still registered as
        loaded and believed to be on the card -- and nothing moved them back.
        Measured 2026-11-01 across the four Qwen-Image-Edit cards: the first
        edit failed slowly, every edit after it failed in under a second with

            Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type)
            should be the same

        and it stayed that way until the server was restarted.

        Returns ``(skip_free, detached_names)``. ``skip_free`` is True when
        another key holds this very OBJECT, in which case nothing may be freed
        at all -- dropping the registry entry is the whole of the eviction.

        Call AFTER the key has been removed from ``self.models``, so this
        model's own entry is not mistaken for a sharer.
        """
        try:
            others = [v for k, v in dict(self.models).items() if k != key]
        except Exception:
            return False, []
        if any(v is model_obj for v in others):
            return True, []
        mine = self._pipeline_components(model_obj)
        if not mine:
            return False, []
        held = set()
        for v in others:
            for c in self._pipeline_components(v).values():
                held.add(id(c))
        if not held:
            return False, []
        detached = []
        for name, comp in mine.items():
            if id(comp) not in held:
                continue
            try:
                setattr(model_obj, name, None)
                detached.append(name)
            except Exception:
                pass
        return False, detached

    def _evict_one(self, key, reason: str = ""):
        """Fully unload ONE model by key and free its VRAM + host RAM.

        Shared by VRAM- and RAM-driven eviction. Never pulls a model that is
        still mid-request: it waits for the request to finish and then takes the
        VRAM. There is no "and otherwise skip it" -- that branch existed, could
        only be reached through a deadline, and the deadline is gone.

        ``reason`` is recorded in the history so a swap can be explained after
        the fact rather than reconstructed from the log.

        For the whole call the model is LEAVING (:meth:`_leaving_mark`): no new
        request is handed it while the eviction waits for the ones in flight.

        A backend whose server survives its stop (even after the hard kill)
        raises :class:`EvictionFailed` from its cleanup. The model is then put
        back -- registered, counted in VRAM, measured size kept -- and the error
        is raised to the caller: the card is NOT free, and pretending it is
        sends the next load on top of a live process.
        """
        with self._leaving_mark(key):
            # Make absolutely sure nothing is mid-request on this model before we
            # pull its tensors off the GPU. Pulling them from under a running
            # generation crashes the CUDA context, so this wait is not a courtesy.
            if self._is_key_busy(key):
                self._wait_until_idle(key)
                if key not in self.models and key not in self.model_pools:
                    return      # finished and already unloaded; nothing left to do
            _free0 = self._get_free_vram_gb()
            _known = self._measured_vram_gb.get(key)
            model_obj = self.models.pop(key, None)
            self.models_in_vram.discard(key)
            _lu = self._last_used.pop(key, None)
            _kr = key in self._keep_resident
            self._keep_resident.discard(key)
            # Debug-only: ground-truth the object state before cleanup so an
            # orphaned/detached backend (VRAM that won't free) is visible.
            try:
                from codai.api.state import get_global_debug
                if get_global_debug():
                    _absent = object()           # identity sentinel: never == anything
                    _be = getattr(model_obj, 'backend', _absent)
                    _has_model = (getattr(_be, 'model', None) is not None
                                  if (_be is not _absent and _be is not None) else False)
                    _pool = self.model_pools.get(key)
                    # Only ModelManager-wrapped models carry `.backend`; a diffusers
                    # pipeline / sd.cpp model legitimately has none, so "no attr" is
                    # NOT a fault here -- while model_obj being None means the key was
                    # already gone from self.models and nothing was freed. Those two
                    # read identically through getattr's default, so name them apart.
                    if model_obj is None:
                        _bk = 'NO-ENTRY (key absent from self.models)'
                    elif _be is _absent:
                        _bk = 'n/a (not a ModelManager)'
                    elif _be is None:
                        _bk = 'None (detached -- VRAM may be stranded)'
                    else:
                        _bk = 'set'
                    print(f"  evict-debug '{key}': obj_id={id(model_obj)} "
                          f"obj_type={type(model_obj).__name__} backend={_bk} "
                          f"backend.model={'set' if _has_model else 'None'} "
                          f"pool_instances={_pool.count if _pool else 0}")
            except Exception:
                pass
            # Clean every instance in the pool (not just the primary) so extra
            # instances don't leak VRAM, then drop the pool.
            pool = self.model_pools.pop(key, None)
            _stuck = None
            if pool is not None:
                try:
                    pool.cleanup_all()
                except EvictionFailed as e:
                    _stuck = e
                except Exception as e:
                    print(f"  Warning cleaning pool for '{key}': {e}")
            if model_obj is not None:
                # Never free what another loaded model is still using. See
                # _detach_components_shared_with_loaded: freeing a pipeline walks
                # its components, and siblings on one weights file share those.
                _skip_free, _detached = self._detach_components_shared_with_loaded(
                    key, model_obj)
                if _detached:
                    print(f"  '{key}': {', '.join(_detached)} left alone — still "
                          f"held by another loaded model")
                if _skip_free:
                    print(f"  '{key}': the same pipeline object is loaded under "
                          f"another key — dropping this entry only, freeing nothing")
                    model_obj = None
            if model_obj is not None and _stuck is None:
                try:
                    if hasattr(model_obj, 'cleanup'):
                        model_obj.cleanup()
                    elif hasattr(model_obj, 'components'):
                        # Diffusers pipeline. device_map/accelerate-offloaded pipelines
                        # (balanced/disk/model/sequential) AND quantized (bitsandbytes)
                        # pipelines REJECT `.to('cpu')` — a naive move silently leaves the
                        # weights resident and strands VRAM (the OOM death spiral where the
                        # next load OOMs on a near-full card). Use the thorough free
                        # (remove accelerate hooks → drop component refs → empty_cache);
                        # it also correctly frees a plain full-GPU pipeline.
                        from codai.api.video import _free_pipeline_vram
                        _free_pipeline_vram(model_obj)
                    elif hasattr(model_obj, 'to'):
                        # Non-pipeline model with no device_map: a plain move frees it.
                        model_obj.to('cpu')
                except EvictionFailed as e:
                    _stuck = e
                except Exception as e:
                    print(f"  Warning during eviction of '{key}': {e}")
            if _stuck is not None:
                # Its server survived even a hard kill: the VRAM is still held.
                # Dropping the model from tracking now would tell every later load
                # the card is free when it is not -- so it goes back, counted.
                if model_obj is not None:
                    self.models[key] = model_obj
                    self.models_in_vram.add(key)
                if _lu is not None:
                    self._last_used[key] = _lu
                if _kr:
                    self._keep_resident.add(key)
                if pool is not None:
                    self.model_pools[key] = pool
                if _known:
                    self._measured_vram_gb.setdefault(key, _known)
                print(f"  ✖ ERROR: evicting '{key}' did not free its VRAM — {_stuck}. "
                      f"It stays registered as loaded; stop the process by hand or "
                      f"restart the engine.", flush=True)
                try:
                    self.record_history("evict-failed", key,
                                        reason=reason or "unspecified",
                                        error=str(_stuck))
                except Exception:
                    pass
                raise _stuck
            del model_obj
            for _ in range(3):
                gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except Exception:
                pass
            # Return freed CPU heap (the evicted model's host-side copy / offloaded
            # weights) to the OS, and let the kernel reclaim any swap backing it —
            # otherwise RSS stays high across evict/load cycles and the machine
            # slowly fills RAM + swap.
            _trim_cpu_ram()
            try:
                _freed = self._get_free_vram_gb() - _free0
                self.record_history("evict", key, reason=reason or "unspecified",
                                    freed_gb=max(0.0, _freed),
                                    expected_gb=_known)
            except Exception:
                pass

    @staticmethod
    def _get_process_ram_gb() -> float:
        """Host memory the server process TREE holds, in GB (0.0 on failure).

        Offloaded weights and worker subprocesses count against the global cap, so
        this covers the root process plus all children.

        Under the front/engine split the host-RAM cap is SHARED, not split: when the
        front spawned this engine it set CODERAI_FRONT_PID, so the root is the
        *front* — every engine then measures the same fleet-wide total (front + all
        engines + their workers) and enforces the single cap against it. In
        single-process mode the root is just this process, as before.

        Measured as proportional set size (``Pss_Anon + Pss_Shmem``), not summed
        RSS. Summing RSS over a tree counts pages SHARED between those processes
        once per process -- the interpreter, torch and the CUDA runtime are mapped
        into every engine -- and counts file-backed pages, which are page cache the
        kernel reclaims by itself and which evicting a model cannot free. PSS has
        already divided each shared page by its sharers, so summing it across the
        tree counts every page exactly once. On a 5-engine production host the two
        readings were 40.06 GB (RSS) against 37.91 GB (PSS), so the correction is
        modest -- but a cap should chase memory that freeing an allocation can
        actually release. See codai/models/proc_mem.py."""
        try:
            import os
            from codai.models import proc_mem
            return proc_mem.tree_held_gb(os.environ.get("CODERAI_FRONT_PID"))
        except Exception:
            pass
        # Fall back to the old summed-RSS reading rather than returning 0.0, which
        # would read as "no memory in use" and disable the cap entirely.
        try:
            import os
            import psutil
            root_pid = os.environ.get("CODERAI_FRONT_PID")
            proc = None
            if root_pid:
                try:
                    proc = psutil.Process(int(root_pid))
                except Exception:
                    proc = None
            if proc is None:
                proc = psutil.Process()
            total = proc.memory_info().rss
            for child in proc.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except Exception:
                    pass
            return total / 1e9
        except Exception:
            return 0.0

    @staticmethod
    def _get_own_ram_gb() -> float:
        """RSS of THIS engine's own process tree only (ignores the shared-fleet
        root), in GB. Used for per-engine *leak* detection so unbounded growth is
        attributed to the engine that actually has it — unlike the shared cap, which
        uses the whole fleet (:meth:`_get_process_ram_gb`)."""
        try:
            import psutil
            proc = psutil.Process()
            total = proc.memory_info().rss
            for child in proc.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except Exception:
                    pass
            return total / 1e9
        except Exception:
            return 0.0

    @staticmethod
    def _load_rss_gb() -> float:
        """RSS of this process tree, in GB, LESS any self-sized engine subtree.

        What a load's host-RAM delta is measured with. An engine that sizes its
        own RAM (Strata: it pins what the host leaves free, inside its cgroup)
        is not a footprint coderai can reuse: counting it recorded the whole
        host (zeiss 2026-12-12: measured_ram_gb=54.818 on a 54.8 GiB host), and
        the next load of that model was refused by the RAM pre-check for ever.
        """
        try:
            import psutil
            from codai.models import proc_mem
            total = 0
            for pid in proc_mem.tree_pids():
                try:
                    total += psutil.Process(pid).memory_info().rss
                except Exception:
                    pass
            return total / 1e9
        except Exception:
            return 0.0

    @staticmethod
    def _ram_cap_gb() -> Optional[float]:
        """The configured global RAM ceiling in GB, or None when no cap is set."""
        try:
            from codai.api.state import get_global_args
            ga = get_global_args()
            cap = getattr(ga, 'max_ram_gb', None) if ga else None
            return float(cap) if cap else None
        except Exception:
            return None

    @staticmethod
    def _evict_idle_on_ram_enabled() -> bool:
        """Whether idle models may be unloaded when over the RAM cap (default True)."""
        try:
            from codai.api.state import get_global_args
            ga = get_global_args()
            return bool(getattr(ga, 'evict_idle_on_ram', True)) if ga else True
        except Exception:
            return True

    def _evict_models_for_ram(self, target_gb: float, for_key: str = ""):
        """Unload idle models (LRU first) until process-tree RSS drops to target_gb.

        Same safety rules as VRAM eviction: never pulls a busy model, and the active
        model is only evicted as a last resort once idle.

        ``for_key`` names a model about to load that is NOT the live one (the
        host-RAM admission passes it). The live model is protected so that a
        request loop on one model does not unload and reload it; that reason
        does not hold when another model is asking for the room, so with
        ``for_key`` set an idle live model may go too, after every other idle
        model. Without it (the RAM watcher, the near-cap sweep) nothing
        changes."""
        if target_gb <= 0:
            return
        if self._get_process_ram_gb() <= target_gb:
            return
        _before = self._get_process_ram_gb()
        # Never RAM-evict the LIVE model — the one a request loop keeps reusing.
        # The video/image path tracks it via current_model_key (it does NOT set
        # active_in_vram), and an offloaded pipeline's host RAM IS the live model,
        # so unloading it between same-model requests just forces an immediate
        # reload — churning VRAM/RAM (and stranding device_map weights) while
        # freeing nothing that doesn't come right back. Other idle models are still
        # fair game. (Independent of offload mode: in full-GPU mode the live model
        # uses little host RAM, so protecting it costs nothing.)
        _live = {self.active_in_vram, self.current_model_key}
        for key in self._lru_order():
            if key in _live:
                continue
            if self._get_process_ram_gb() <= target_gb:
                break
            if self._is_key_busy(key):
                print(f"  '{key}' is busy serving a request — not evicting it (RAM)")
                continue
            print(f"RAM eviction: unloading '{key}' to free host RAM "
                  f"(RSS {self._get_process_ram_gb():.1f} GB > cap target {target_gb:.1f} GB)")
            try:
                self._evict_one(key)
            except EvictionFailed:
                continue        # still registered and counted; _evict_one said why
        # Last resort: a STALE active model (one no longer the live/current model)
        # if idle. The current/live model is never evicted here — that churn is
        # exactly what we're avoiding.
        if (self._get_process_ram_gb() > target_gb and self.active_in_vram
                and self.active_in_vram in self.models
                and self.active_in_vram != self.current_model_key):
            _active = self.active_in_vram
            if not self._is_key_busy(_active) and self._wait_until_idle(_active):
                print(f"RAM eviction: unloading stale active model '{_active}' to free host RAM")
                try:
                    self._evict_one(_active)
                    self.active_in_vram = None
                except EvictionFailed:
                    pass
        # A different model is loading: the live model is no longer being
        # protected from churn by its own request loop, so if it is idle it is
        # just another resident model. Measured 2026-12-22: an idle MoE model
        # holding ~43 GiB was the only one loaded, a second model needing
        # 50.2 GB was refused "short by 42.0 GB", and "freeing host RAM before
        # deciding" had unloaded nothing.
        if for_key and self._get_process_ram_gb() > target_gb:
            for key in self._lru_order():
                if key not in _live or key == for_key:
                    continue
                if self._get_process_ram_gb() <= target_gb:
                    break
                if self._is_key_busy(key):
                    print(f"  '{key}' is busy serving a request — not evicting it "
                          f"for the load of '{for_key}' (RAM)")
                    continue
                print(f"RAM eviction: unloading idle '{key}' for the load of "
                      f"'{for_key}' (RSS {self._get_process_ram_gb():.1f} GB > "
                      f"target {target_gb:.1f} GB)")
                try:
                    self._evict_one(key, reason=f"ram: the load of '{for_key}' "
                                                f"needed host RAM (was the live model)")
                except EvictionFailed:
                    continue
                if self.active_in_vram == key:
                    self.active_in_vram = None
                if self.current_model_key == key:
                    self.current_model_key = None
        _freed = _before - self._get_process_ram_gb()
        if _freed > 0.05:
            print(f"RAM eviction freed {_freed:.1f} GB (RSS now {self._get_process_ram_gb():.1f} GB)")

    def _lru_order(self):
        """Loaded model keys, least-recently-used first (for eviction)."""
        return sorted(self.models.keys(), key=lambda k: self._last_used.get(k, 0.0))

    def record_history(self, event: str, key: str, **fields) -> None:
        """Note that a model was loaded, evicted or swapped, and why.

        ``event`` is 'load', 'evict' or 'swap'. ``fields`` carries whatever the
        caller knows -- ``reason``, ``seconds``, ``vram_gb``, ``freed_gb``,
        ``strategy`` -- and is passed through as-is so a new call site can add
        detail without a schema change here.
        """
        try:
            rec = {"time": time.time(), "event": str(event), "model": key,
                   "engine": os.environ.get("CODERAI_ENGINE_NAME", "")}
            for k, v in fields.items():
                if v is not None:
                    rec[k] = round(v, 3) if isinstance(v, float) else v
            self._history.append(rec)
        except Exception:
            pass

    def get_history(self, limit: int = 200, event: str = None) -> list:
        """Most recent history entries first."""
        try:
            items = list(self._history)
        except Exception:
            return []
        if event:
            items = [r for r in items if r.get("event") == event]
        items.reverse()
        try:
            limit = max(1, min(500, int(limit)))
        except (TypeError, ValueError):
            limit = 200
        return items[:limit]

    def unload_idle_models(self, idle_seconds: float) -> list:
        """Unload models untouched for ``idle_seconds``; returns the keys freed.

        Eviction already frees a model when something else needs the memory.
        This covers the case where nothing does: a 3.5B music model held 7.9 GB
        of a 3090 and 2.1 GB of host RAM for hours after its last request,
        because the on-demand path keeps a model resident whenever there is
        room ("Ondemand mode - keeping 'audio_gen:ACE-Step' in VRAM alongside
        new model").

        Recency comes from ``_last_used``, which is stamped by the
        ``active_in_vram`` setter. A key that has never been stamped is left
        alone rather than assumed idle -- that is indistinguishable from a
        model loaded seconds ago by a path that forgot to stamp it, and
        unloading it would be the opposite of what is wanted.
        """
        try:
            idle_seconds = float(idle_seconds or 0)
        except (TypeError, ValueError):
            return []
        if idle_seconds <= 0:
            return []
        now = time.monotonic()
        freed = []
        for key in list(self._lru_order()):
            if key in self._keep_resident:
                continue
            last = self._last_used.get(key)
            if last is None or last <= 0:
                continue                      # never stamped — don't guess
            age = now - last
            if age < idle_seconds:
                continue
            serving = getattr(self, "_is_serving", None)
            if self._is_key_busy(key) or (serving is not None and serving(key)):
                continue
            print(f"Idle unload: '{key}' has been untouched for {age / 60.0:.0f} min "
                  f"(limit {idle_seconds / 60.0:.0f} min) — freeing it")
            try:
                self._evict_one(key, reason=f"idle for {age / 60.0:.0f} min")
                freed.append(key)
            except Exception as e:
                print(f"  Idle unload of '{key}' failed: {e}")
        return freed

    def ensure_free_vram(self, gb: float, reason: str = "") -> float:
        """Make sure ``gb`` is free right now, evicting others if it is not.

        Different question from :meth:`ensure_vram_for`, which asks "can this
        model be LOADED": a model that is already resident still needs room for
        the pass it is about to run. Measured on a production render,
        2026-10-29: an in-process CrisperWhisper sat resident while the TTS and
        visual models for the same job loaded around it, filling the card to
        the edge; its next window then failed on an 86 MiB allocation, once per
        scene, and every caption lost its word timings.

        Returns the free VRAM afterwards, so a caller can log what it got
        rather than what it asked for.
        """
        if not gb or gb <= 0:
            return self._get_free_vram_gb()
        free = self._get_free_vram_gb()
        if free >= gb:
            return free
        print(f"Need {gb:.2f} GB free VRAM"
              + (f" for {reason}" if reason else "")
              + f", have {free:.2f} GB — evicting to make room")
        self._evict_models_for_vram(gb)
        return self._get_free_vram_gb()

    def _evict_headroom_gb(self, needed_gb: float, key: str = "") -> float:
        """Extra VRAM to free beyond what a load needs, in GB.

        Configurable per model, because the headroom pays for the model's peak
        ABOVE its weights and that is not proportional to them. The global
        default is a fraction (:data:`_EVICT_HEADROOM_FRACTION`); a model may
        add an absolute floor with ``evict_headroom_gb``, or its own fraction
        with ``evict_headroom_fraction``.

        The two combine as a MAX rather than one overriding the other: the
        fraction already protects large loads from an estimate that lands a few
        hundred MB short, and the floor protects small ones from a peak that
        does not scale with them. Measured 2026-11-01 on CyberRealistic-Pony --
        7.49 GB of weights, 0.75 GB of fractional headroom, and a VAE decode
        that asked for 1008 MiB with 110 MiB left on the card.
        """
        try:
            base = float(needed_gb or 0.0) * float(_EVICT_HEADROOM_FRACTION)
        except (TypeError, ValueError):
            base = 0.0
        cfg = {}
        try:
            raw = (self.config.get(key) or {}) if key else {}
            if isinstance(raw, dict):
                cfg = dict(raw)
                nested = raw.get("_raw_cfg")
                if isinstance(nested, dict):
                    for k, v in nested.items():
                        cfg.setdefault(k, v)
        except Exception:
            cfg = {}
        try:
            frac = cfg.get(_EVICT_HEADROOM_FRACTION_KEY)
            if frac is not None:
                base = max(base, float(needed_gb or 0.0) * float(frac))
        except (TypeError, ValueError):
            pass
        try:
            floor = cfg.get(_EVICT_HEADROOM_ABS_KEY)
            if floor is not None:
                base = max(base, float(floor))
        except (TypeError, ValueError):
            pass
        return max(0.0, base)

    def _evict_models_for_vram(self, needed_gb: float, protect="",
                               for_key: str = "", whole_card: bool = False):
        """Unload loaded models (LRU first) until we have at least needed_gb free VRAM.

        Never evicts a model that is actively serving a request — doing so would
        move its weights off the GPU mid-generation and crash the CUDA context.
        A busy model is WAITED FOR and then evicted, in every pass: the idle
        models go first (they cost nothing), then the busy ones under a single
        wait budget, then the active model, then the keep-resident set. Until
        2026-11-01 the first pass was the exception — it printed "is busy
        serving a request — not evicting it" and moved on — so a load spilled to
        the CPU whenever the room it needed was in use rather than unavailable.

        ``for_key`` is the model the room is being made for, used only to read
        its per-model eviction headroom (see :meth:`_evict_headroom_gb`); it
        falls back to ``protect``, which is the same model wherever the caller
        passes it.

        ``protect`` is the key this room is being made FOR, and it is never
        evicted and never waited on. It may be a single key or a COLLECTION of
        them, because one pipeline object can be reachable under several keys:
        siblings that share a checkpoint are separate entries, and a caller
        that got its pipeline from one of them while naming another would
        otherwise evict the very object it is about to use. Measured
        2026-11-01: an edit on Krea-2-RealDream protected that key, evicted
        'image:Krea-2-Edit' -- the key the pipeline it held was registered
        under -- and the call then failed with "Input type (CUDABFloat16Type)
        and weight type (CPUBFloat16Type) should be the same", because
        _evict_one had moved those weights to the CPU. Without it the second pass goes after the
        active model as a fallback -- which, when the caller is a resident model
        asking for scratch space, is the caller itself. Measured on zeiss
        2026-10-31, after a gme-Qwen2-VL-7B encode ran out of memory:

            [embeddings] encode OOM (Tried to allocate 1.02 GiB ... 954 MiB
            free) — evicting to make room and retrying
            Active model 'embedding:…gme-Qwen2-VL-7B-Instruct' is busy —
            waiting for it to go idle before eviction…

        It cannot go idle: it is blocked on the memory this pass was called to
        free. So the pass spent its whole wait budget on a model it must not
        touch, while 17.8 GB sat idle in the sibling engine on the same card --
        and the external releaser that would have asked for it runs only after
        the wait.
        """
        if needed_gb <= 0:
            return

        # Always free a little MORE than asked. Every figure that reaches here is
        # an estimate, and an estimate landing a few hundred MB short puts the
        # load exactly on the edge: it is admitted, allocates, and then fails on
        # a 20 MiB buffer. Measured repeatedly on 2026-10-30/31 -- "Tried to
        # allocate 20.00 MiB ... 8.69 MiB is free", "190.00 MiB ... 18.69 MiB
        # free", "12.00 MiB ... 8.69 MiB free" -- loads that eviction had just
        # "satisfied". 10% of the request is cheap (one more idle model at
        # worst) and takes the edge case out of reach.
        #
        # The headroom is what eviction TARGETS, not what it reports: the
        # shortfall warning below still measures against what the caller asked
        # for, so freeing enough for the load but not the headroom is a success
        # and stays silent.
        # One key or many; normalised once so every test below is a membership
        # test rather than an equality that silently misses the other spellings.
        if isinstance(protect, str):
            _protected = {protect} if protect else set()
        else:
            _protected = {k for k in (protect or ()) if k}
        _protect_one = next(iter(_protected)) if len(_protected) == 1 else ""
        _headroom = self._evict_headroom_gb(needed_gb, for_key or _protect_one)
        target_gb = needed_gb + _headroom
        if whole_card:
            # Size unknown on an engine that sizes itself to the card: free
            # everything there is (see ensure_vram_for). No headroom on top of
            # "all of it", and no target that the card could ever satisfy, so
            # every pass -- the sibling engines included -- runs to the end.
            target_gb = float("inf")

        _failed = []

        def _no_vram(key) -> bool:
            # Only for whole-card: "evict everything" means everything that
            # holds VRAM. A CPU-resident model gives the load nothing back.
            if not whole_card:
                return False
            return self._holds_no_vram(key)

        def _evict_key(key, reason=""):
            # A server that survived its stop keeps its VRAM and stays
            # registered (see _evict_one); go on with the other candidates and
            # say so at the end instead of abandoning the pass.
            try:
                self._evict_one(key, reason=reason)
            except EvictionFailed as e:
                _failed.append((key, str(e)))

        def _size_label(key: str) -> str:
            m = self._measured_vram_gb.get(key)
            e = self._get_model_used_vram_gb(key)
            if m:
                return f"measured {m:.2f} GB"
            if e:
                return f"estimated {e:.2f} GB"
            return "size unknown"

        _free_before = self._get_free_vram_gb()

        # First pass: evict idle non-active models in LRU order. Skip the
        # keep-resident set (the small co-resident STT/diarization models) — they
        # are only evicted as a last resort below. A model that is busy is put
        # on _busy_candidates for the sweep that follows this loop.
        _busy_candidates = []
        for key in self._lru_order():
            if key in _protected:
                continue
            if key == self.active_in_vram:
                continue
            if key in self._keep_resident:
                continue
            if _no_vram(key):
                continue
            if self._get_free_vram_gb() >= target_gb:
                break
            if self._is_key_busy(key):
                # NOTED, not abandoned. Waiting for a model to finish and then
                # taking its VRAM is already what this method does to the active
                # model and to the keep-resident set; ordinary LRU models were
                # the one exception, and that exception is what put loads on the
                # CPU while the room they needed was merely in use rather than
                # unavailable. Measured on zeiss 2026-11-01: eviction freed
                # 12.2 GB of the 18.0 GB needed and stopped 1.5 GB short "held
                # by a busy model", and Z-Image-Turbo loaded with CPU offload.
                #
                # Deferred to a second sweep rather than waited on here, so a
                # cheap idle eviction further down the LRU order never queues
                # behind a wait that may not be needed at all.
                _busy_candidates.append(key)
                continue
            print(f"On-request VRAM eviction: unloading '{key}' ({_size_label(key)}) to free VRAM")
            _evict_key(key, reason=f"vram: another load needed {needed_gb:.1f} GB")

        # Busy sweep: the models the first pass passed over, oldest first, each
        # waited for and then evicted. No budget and no fallback -- the rule is
        # wait for it to finish, then take its VRAM, and it holds here exactly
        # as it holds for the active model and the keep-resident set below.
        if self._get_free_vram_gb() < target_gb and _busy_candidates:
            for key in _busy_candidates:
                if self._get_free_vram_gb() >= target_gb:
                    break
                if key not in self.models:
                    # It finished and something else unloaded it while we were
                    # working through this list; its VRAM is already back.
                    continue
                print(f"  '{key}' is busy serving a request — waiting for it to "
                      f"finish, then evicting it (no new request is given it)")
                # LEAVING from here: the requests in flight finish, no new one
                # joins them -- otherwise a model in steady use never goes idle.
                with self._leaving_mark(key):
                    if not self._wait_until_idle(key):
                        continue    # unloaded under us; its VRAM is already back
                    if key not in self.models:
                        continue
                    print(f"On-request VRAM eviction: unloading '{key}' "
                          f"({_size_label(key)}) after it finished serving")
                    if key == self.active_in_vram:
                        self.active_in_vram = None
                    _evict_key(key, reason=f"vram: another load needed "
                                           f"{needed_gb:.1f} GB (waited for it "
                                           f"to finish serving)")

        # Second pass: evict the active model if still not enough AND it is idle
        # (unless it's keep-resident — that's handled by the last-resort pass).
        if (self._get_free_vram_gb() < target_gb and self.active_in_vram
                and self.active_in_vram not in _protected
                and self.active_in_vram not in self._keep_resident
                and self.active_in_vram in self.models
                and not _no_vram(self.active_in_vram)):
            _active = self.active_in_vram
            if self._is_key_busy(_active):
                print(f"  Active model '{_active}' is busy — waiting for it to go idle "
                      f"before eviction…")
            # No else: the wait has no deadline, so the only ways out are the
            # model going idle or it being unloaded under us, and both mean its
            # VRAM is available.
            with self._leaving_mark(_active):
                self._wait_until_idle(_active)
                if _active in self.models:
                    print(f"On-request VRAM eviction: unloading active model '{_active}' "
                          f"({_size_label(_active)}) to free VRAM")
                    _evict_key(_active, reason=f"vram: another load needed {needed_gb:.1f} GB "
                                              f"(was the active model)")
            self.active_in_vram = None

        # Last resort among tracked models: evict the keep-resident set (the small
        # co-resident STT/diarization models) so a genuinely-larger load — e.g. a
        # 26B LLM — can still fit. They yield rather than block it; that's the
        # "never fight the LLM" half of the co-residency policy.
        if self._get_free_vram_gb() < target_gb and self._keep_resident:
            for key in list(self._lru_order()):
                if key not in self._keep_resident or _no_vram(key):
                    continue
                if self._get_free_vram_gb() >= target_gb:
                    break
                if self._is_key_busy(key):
                    print(f"  keep-resident '{key}' is busy — waiting for it to "
                          f"finish, then evicting it")
                    with self._leaving_mark(key):
                        self._wait_until_idle(key)
                    if key not in self.models:
                        continue
                print(f"On-request VRAM eviction (last resort): unloading keep-resident "
                      f"'{key}' ({_size_label(key)}) to fit a larger load")
                if key == self.active_in_vram:
                    self.active_in_vram = None
                _evict_key(key)

        # Last resort: ask external holders (e.g. the LoRA trainer's cached base
        # model) to release their VRAM. These aren't tracked models, so eviction
        # above can't see them — this is what stops a cached training base from
        # forcing the next image request into CPU/disk offload.
        if self._get_free_vram_gb() < target_gb and self._external_vram_releasers:
            for _rel in list(self._external_vram_releasers):
                # Ask for the SHORTFALL, not the whole load: what this engine
                # freed itself is already free, and a sibling told the full
                # figure evicts models it did not need to. "Everything" for a
                # whole-card load is passed as inf.
                _short = (float("inf") if whole_card
                          else max(0.0, target_gb - self._get_free_vram_gb()))
                try:
                    freed = _rel(_short)
                    if freed:
                        print(f"On-request VRAM eviction: external releaser freed {freed:.1f} GB")
                except (VramSwapTimeout, EvictionFailed):
                    raise
                except Exception as e:
                    print(f"  Warning in external VRAM releaser: {e}")
                if self._get_free_vram_gb() >= target_gb:
                    break

        # Report what we actually freed so a failure to free is visible.
        _free_after = self._get_free_vram_gb()
        if _free_after < needed_gb:
            if _failed:
                # A server that would not die still holds the room this load
                # needs; loading anyway lands on top of it.
                raise EvictionFailed("could not free VRAM: " + "; ".join(
                    f"'{k}': {e}" for k, e in _failed))
            if whole_card:
                print(f"  Freed {_free_after - _free_before:.1f} GB for a load of "
                      f"unknown size (now {_free_after:.1f} GB free)")
                return
            # Say WHICH of the three it was. The old wording blamed "busy
            # models or VRAM held elsewhere" unconditionally, and that was
            # usually false: measured over one production day, 10 of 12 of
            # these were a model asking for more than the entire card (25.4 to
            # 40.0 GB against 25.3 GB usable) and FOUR of them printed
            # "freed 0.0 GB (now 25.3 GB free)" -- i.e. the card was already
            # completely empty. Not one was blocked by a busy model.
            #
            # That matters because the message is the first thing anyone reads
            # when a model lands on the CPU, and it pointed at the scheduler
            # when the real causes were an under-declared size and a model
            # larger than the GPU.
            _total_gb = 0.0
            try:
                _total_gb = self._total_vram_gb()
            except Exception:
                _total_gb = 0.0
            if _total_gb and needed_gb > _total_gb:
                _why = (f"this model needs more than the whole card "
                        f"({needed_gb:.1f} GB needed, {_total_gb:.1f} GB "
                        f"total) — eviction cannot help; quantize it further "
                        f"or correct used_vram_gb if that figure is wrong")
            elif _free_after >= _free_before + 0.1:
                _why = (f"freed what it could; {needed_gb - _free_after:.1f} GB "
                        f"short, held by a busy model or another process")
            else:
                _why = ("nothing could be freed; either the card is already "
                        "empty or every other owner is outside this engine")
            print(f"  ⚠ Eviction freed {_free_after - _free_before:.1f} GB "
                  f"(now {_free_after:.1f} GB free, needed {needed_gb:.1f} GB): "
                  f"{_why} — the new model will load with CPU/disk offload.")

    def release_idle_vram(self, needed_gb: float = 0.0,
                          wait_for_busy: bool = False,
                          wait_timeout: float = None) -> float:
        """Free VRAM for a co-located engine; returns the GB freed.

        A thin wrapper over :meth:`release_vram_for_sibling`, kept for callers
        that only want the figure."""
        return self.release_vram_for_sibling(
            needed_gb, wait_for_busy=wait_for_busy,
            wait_timeout=wait_timeout)["freed_gb"]

    def _release_order(self, keys) -> list:
        """Eviction order for a sibling's request, cheapest first: idle before
        busy, then least recently used, then the smallest (cheapest to load
        again)."""
        def _size(k):
            # Recorded figures only: the full estimator can scan the HF cache,
            # which is far too slow to run per model on every sibling request.
            try:
                cfg = (getattr(self, "config", {}) or {}).get(k) or {}
                return float(self._measured_vram_gb.get(k)
                             or cfg.get("measured_vram_gb")
                             or cfg.get("used_vram_gb") or 0.0)
            except Exception:
                return 0.0
        return sorted(keys, key=lambda k: (bool(self._is_key_busy(k)),
                                           self._last_used.get(k, 0.0),
                                           _size(k)))

    def release_vram_for_sibling(self, needed_gb: float = 0.0,
                                 wait_for_busy: bool = False,
                                 wait_timeout: float = None,
                                 asker: str = None) -> dict:
        """Evict models to free VRAM for a CO-LOCATED engine sharing this GPU
        (several engines -- torch, gguf, llama-server, a managed MoE engine --
        can sit on one card, and none can evict another's models, so the one
        needing room asks the others via /internal/evict-vram).

        Frees what was ASKED FOR, cheapest first (:meth:`_release_order`), and
        stops: the old pass 1 evicted every idle model whatever the figure, so a
        sibling needing 2 GB cost this engine its whole working set.
        ``needed_gb`` of 0 keeps that old meaning (no figure: every idle model,
        no waiting); ``inf`` means the whole card.

        A busy model is not skipped once idle ones are spent: with
        ``wait_for_busy`` it becomes LEAVING (no new request is given it), its
        in-flight answers finish, and then it is evicted -- a clean swap. The
        front's swap gate normally drains it before the sibling ever asks, so
        the wait is a safety net, bounded by ``wait_timeout``
        (``server.gpu_swap_wait_timeout_s`` when None). Running out of it is
        reported (``timed_out``) and logged loudly, and the caller refuses its
        load rather than placing it on top of a model mid-answer.

        Returns ``{"freed_gb", "evicted", "timed_out", "failed"}``."""
        import time as _time
        before = self._get_free_vram_gb()
        if wait_timeout is None or wait_timeout <= 0:
            wait_timeout = self._swap_wait_timeout_s()
        try:
            needed_gb = float(needed_gb or 0.0)
        except (TypeError, ValueError):
            needed_gb = 0.0
        evicted, timed_out, failed = [], [], []

        def _freed() -> float:
            return max(0.0, self._get_free_vram_gb() - before)

        def _enough() -> bool:
            return needed_gb > 0 and _freed() >= needed_gb

        def _evict(key, why):
            try:
                print(f"  [cosite-evict] releasing '{key}' for a co-located engine"
                      + (f" ({why})" if why else ""))
                self._evict_one(key, reason="cosite: a co-located engine needed "
                                            "the GPU" + (f" ({why})" if why else ""))
                if key == self.active_in_vram:
                    self.active_in_vram = None
                evicted.append(key)
            except EvictionFailed as e:
                failed.append(key)
                print(f"  [cosite-evict] '{key}' could not be released: {e}")
            except Exception as e:
                failed.append(key)
                print(f"  [cosite-evict] failed to release '{key}': {e}")

        order = self._release_order(list(self._lru_order()))
        _busy = []
        for key in order:
            if _enough():
                break
            if self._is_key_busy(key):
                _busy.append(key)
                continue
            _evict(key, "")

        mutual = False
        if wait_for_busy and _busy and needed_gb > 0 and not _enough() \
                and asker and self.is_waiting_on_sibling(asker):
            # This engine is itself waiting for THE ASKING engine to free the
            # card, and that engine now asks it to wait for its own busy model. If that
            # model's request is what is waiting on the other engine, both sit
            # until the safety limit. Refuse this half at once: the asker
            # fails its load (503), which releases what IT holds, and the
            # other wait completes.
            mutual = True
            timed_out = [k for k in _busy
                         if k in self.models or k in self.model_pools]
            print(f"  [cosite-evict] ✖ {asker} asked to wait for busy {timed_out} "
                  f"while this engine is itself waiting on {asker} — a mutual "
                  f"wait; refusing instead of waiting", flush=True)
            _busy = []
        if wait_for_busy and _busy and needed_gb > 0 and not _enough():
            _deadline = _time.time() + wait_timeout
            for key in _busy:
                if _enough():
                    break
                if key not in self.models and key not in self.model_pools:
                    continue  # already gone
                with self._leaving_mark(key):
                    _remaining = _deadline - _time.time()
                    print(f"  [cosite-evict] '{key}' is serving — it takes no new "
                          f"request; waiting for its answers in flight to finish, "
                          f"then releasing it (safety limit {_remaining:.0f}s)")
                    if self._wait_until_idle(key, timeout=max(0.0, _remaining)):
                        if key in self.models or key in self.model_pools:
                            _evict(key, "after its answers finished")
                    else:
                        timed_out.append(key)
                        print(f"  [cosite-evict] ✖ '{key}' was still serving after "
                              f"{wait_timeout:.0f}s (server.gpu_swap_wait_timeout_s): "
                              f"NOT released; the co-located engine refuses its "
                              f"load rather than loading on top of it", flush=True)
                        break
        return {"freed_gb": _freed(), "evicted": evicted,
                "timed_out": timed_out, "failed": failed, "mutual": mutual}

    def release_model_for_card(self, name: str, wait_timeout: float = None,
                               reason: str = "") -> dict:
        """Unload ONE model because a request on another card needs a card it
        also holds (a multi-card model: see codai/frontproxy/multicard.py).

        The engine owning that other card cannot evict a model it did not load,
        so the front asks this engine. ``name`` is the key this engine reports
        the model under (exact match first, then the same loose match as the
        admin unload). A busy model takes no new request, finishes the answers
        in flight -- bounded by ``wait_timeout`` (server.gpu_swap_wait_timeout_s
        when None) -- and is then evicted; still serving at the limit, it is
        left loaded and reported in ``timed_out`` (the front refuses its
        request with 429).

        Returns ``{"evicted", "timed_out", "failed", "was_loaded"}``."""
        keys = list(self.models.keys()) + [k for k in self.model_pools.keys()
                                           if k not in self.models]
        key = name if name in keys else None
        if key is None and name:
            tail = str(name).split("/")[-1]
            for k in keys:
                if k.endswith(f":{name}") or k.split("/")[-1] == tail:
                    key = k
                    break
        out = {"evicted": [], "timed_out": [], "failed": [], "was_loaded": False}
        if key is None:
            return out
        out["was_loaded"] = True
        if wait_timeout is None or wait_timeout <= 0:
            wait_timeout = self._swap_wait_timeout_s()
        why = reason or "another card's request needed a card it also uses"
        with self._leaving_mark(key):
            if self._is_key_busy(key):
                print(f"  [multi-card] '{key}' is serving — it takes no new request; "
                      f"waiting for its answers in flight, then releasing it "
                      f"(safety limit {wait_timeout:.0f}s)")
                if not self._wait_until_idle(key, timeout=wait_timeout):
                    out["timed_out"].append(key)
                    print(f"  [multi-card] ✖ '{key}' was still serving after "
                          f"{wait_timeout:.0f}s: NOT released", flush=True)
                    return out
            if key not in self.models and key not in self.model_pools:
                out["evicted"].append(key)       # went while we waited
                return out
            try:
                print(f"  [multi-card] releasing '{key}' ({why})")
                self._evict_one(key, reason=f"multi-card: {why}")
                if key == self.active_in_vram:
                    self.active_in_vram = None
                out["evicted"].append(key)
            except EvictionFailed as e:
                out["failed"].append(key)
                print(f"  [multi-card] '{key}' could not be released: {e}")
            except Exception as e:
                out["failed"].append(key)
                print(f"  [multi-card] failed to release '{key}': {e}")
        return out

    def ensure_vram_for(self, model_key: str, resolved_name: str = None,
                        extra_vram_gb: float = 0.0, requested_id: str = None) -> None:
        """Make room in VRAM for a model about to load — ANY type, ANY load mode.

        Universal guarantee: before loading a model that is not already resident,
        if its estimated VRAM need exceeds the free VRAM, evict other loaded
        models (LRU first, then the active one) until there is enough room.
        `_evict_models_for_vram` already frees one-or-more models as needed and
        never touches a model that is busy serving a request.

        `extra_vram_gb` is added to the model's own estimate — used to reserve
        room for per-request additions the base estimate can't know about (e.g.
        dynamically-applied LoRA adapters).
        """
        # Already resident? Then there is nothing to reserve. Without this, a
        # request for a model that is ALREADY loaded asks "do I have 22.9 GB free?"
        # — and the answer is no precisely BECAUSE that model is occupying the card,
        # so it evicts itself to make room for itself. It can look up as not-loaded
        # under one of its ids (self.models is keyed by the alias, the reservation
        # arrives with the path), so check every id this request answers to.
        for _k in (model_key, resolved_name, requested_id):
            if _k and _k in self.models:
                return
        # Before anything is turned out of the card: can this file be read at
        # all? Cheap (header + tensor index, no weights) and it keeps a load
        # that was never going to work from costing every other resident model.
        _verdict = _gguf_unreadable_reason(model_key, resolved_name, requested_id)
        if _verdict:
            from codai.backends.gguf_preflight import GgufUnreadable
            _why, _path, _types = _verdict
            raise GgufUnreadable(f"{model_key}: {_why}", path=_path, types=_types)
        needed_gb = self._get_model_used_vram_gb(model_key, resolved_name, requested_id)
        if needed_gb <= 0 and self._unknown_size_takes_whole_card(
                model_key, resolved_name, requested_id):
            # No estimate at all (a Hub pattern, an EXL3 directory, never
            # measured) for a model whose engine sizes itself to the card.
            # Returning here used to skip eviction entirely, so the engine
            # started on a card another model still filled.
            total = 0.0
            try:
                total = float(self._total_vram_gb() or 0.0)
            except Exception:
                total = 0.0
            print(f"Loading '{model_key}': VRAM need unknown — treating it as "
                  f"needing the whole card ({total:.1f} GB) and evicting "
                  f"everything else on it")
            self._evict_models_for_vram(max(total, 1.0), protect=model_key,
                                        for_key=model_key, whole_card=True)
            return
        if extra_vram_gb and extra_vram_gb > 0:
            needed_gb += extra_vram_gb
        if needed_gb <= 0:
            return
        free_gb = self._get_free_vram_gb()
        if free_gb < needed_gb:
            _extra = f" (+{extra_vram_gb:.1f} GB LoRA/extra)" if extra_vram_gb else ""
            print(f"Loading '{model_key}': need {needed_gb:.1f} GB VRAM{_extra}, "
                  f"have {free_gb:.1f} GB free — evicting models to make room")
            self._evict_models_for_vram(needed_gb)

    def _holds_no_vram(self, key: str) -> bool:
        """A loaded model that occupies no VRAM: configured off the GPU (see
        _configured_off_gpu) or measured at ~0 GB on the card."""
        try:
            cfg = (getattr(self, "config", {}) or {}).get(key) or {}
            eng = (cfg.get("backend") if isinstance(cfg, dict) else None) or \
                (getattr(self, "model_backend_types", {}) or {}).get(key)
            if _configured_off_gpu(cfg, eng):
                return True
            m = self._measured_vram_gb.get(key)
            return m is not None and float(m) < 0.05
        except Exception:
            return False

    def _unknown_size_takes_whole_card(self, model_key: str, resolved_name=None,
                                       requested_id=None) -> bool:
        """Whether a model with NO VRAM estimate must be given the whole card.

        Only for a model served on this box's GPU by an engine that runs it in
        a server of its own (LOCAL_GPU_ENGINES) -- those size themselves to the
        card -- and never for one configured off the GPU (``n_gpu_layers: 0``,
        ``device: cpu``, an explicit ``used_vram_gb: 0``) or served remotely.
        An unsized in-process model (a CPU speech model, a small embedder) keeps
        the old behaviour: no eviction on a guess."""
        cfg = {}
        try:
            bts = getattr(self, "model_backend_types", {}) or {}
            for k in (requested_id, resolved_name, model_key):
                if k:
                    cfg = _model_entry_for(k, engine=str(bts.get(model_key) or "")) or {}
                    if cfg:
                        break
        except Exception:
            cfg = {}
        if not cfg:
            for k in (model_key, resolved_name, requested_id):
                if k and isinstance(getattr(self, "config", {}).get(k), dict):
                    cfg = self.config.get(k) or {}
                    break
        raw = cfg.get("_raw_cfg") if isinstance(cfg.get("_raw_cfg"), dict) else {}
        merged = {**raw, **cfg}
        try:
            if _model_is_remote(str(requested_id or resolved_name or model_key), merged):
                return False
        except Exception:
            pass
        engine = str(merged.get("backend") or "").strip().lower()
        if engine not in LOCAL_GPU_ENGINES:
            engine = ""
            for n in (requested_id, resolved_name, model_key):
                try:
                    e = resolve_engine_backend(str(n)) if n else None
                except Exception:
                    e = None
                if e:
                    engine = e
                    break
        if _configured_off_gpu(merged, engine):
            return False
        return engine in LOCAL_GPU_ENGINES

    @staticmethod
    def _ram_admission_enabled() -> bool:
        """Whether a load may be refused for want of host RAM (default True)."""
        try:
            from codai.api.state import get_global_args
            ga = get_global_args()
            return bool(getattr(ga, 'ram_admission', True)) if ga else True
        except Exception:
            return True

    @staticmethod
    def _ram_admission_floor_gb() -> float:
        """Host RAM never promised to a load, in GB."""
        from codai.models import host_ram
        try:
            from codai.api.state import get_global_args
            ga = get_global_args()
            val = getattr(ga, 'ram_admission_floor_gb', None) if ga else None
            return float(val) if val is not None else host_ram.DEFAULT_FLOOR_GB
        except Exception:
            return host_ram.DEFAULT_FLOOR_GB

    def _host_ram_budget(self):
        """The host-RAM budget a load may take right now."""
        from codai.models import host_ram, proc_mem
        return host_ram.budget(
            kernel_available_gb=proc_mem.host_available_gb(),
            cap_gb=self._ram_cap_gb(),
            fleet_held_gb=self._get_process_ram_gb(),
            floor_gb=self._ram_admission_floor_gb(),
        )

    #: Backends whose engine sizes its own host RAM (see _self_sized_ram_need).
    SELF_SIZED_BACKENDS = ("strata",)

    def _self_sized_ram_need(self, cfg: dict) -> Optional[float]:
        """For a model on a self-sizing engine: its fixed cgroup size in GiB, or 0
        (sized from what is free at launch). None for every other model."""
        backend = str((cfg or {}).get("backend") or "").strip().lower()
        if backend not in self.SELF_SIZED_BACKENDS:
            return None
        blk = (cfg or {}).get(backend)
        val = (blk or {}).get("ram_cgroup_gb") if isinstance(blk, dict) else None
        if val in (None, "", 0):
            try:
                from codai.admin.routes import config_manager
                val = getattr(getattr(config_manager.config, backend, None),
                              "ram_cgroup_gb", 0)
            except Exception:
                val = 0
        try:
            return max(0.0, float(val or 0))
        except (TypeError, ValueError):
            return 0.0

    #: Engines that declare their host-RAM need from their own settings
    #: (see _declared_ram_need) rather than from "file size minus free VRAM".
    DECLARED_RAM_BACKENDS = ("llamasrv", "llamampere", "magnitude")

    @staticmethod
    def _engine_setting(backend: str, ent: dict, field: str):
        """A per-model engine setting: the entry's ``<backend>`` block (or a
        block under one of the engine's former keys), else the engine-wide
        config. None when neither has it."""
        blk = ent.get(backend) if isinstance(ent.get(backend), dict) else None
        cfg_obj = None
        try:
            getter = {"llamasrv": get_active_llamasrv_config,
                      "llamampere": get_active_llamampere_config,
                      "magnitude": get_active_magnitude_config}.get(backend) \
                or globals().get(f"get_active_{backend}_config")
            cfg_obj = getter() if getter else None
        except Exception:
            cfg_obj = None
        if not blk:
            for old in (getattr(cfg_obj, "LEGACY_ENGINE_KEYS", ()) or ()):
                if isinstance(ent.get(old), dict):
                    blk = ent[old]
                    break
        if blk and blk.get(field) not in (None, ""):
            return blk.get(field)
        return getattr(cfg_obj, field, None) if cfg_obj is not None else None

    def _declared_ram_need(self, ent: dict, model_key: str, resolved_name=None,
                           requested_id=None):
        """The host RAM a model on a llama-server engine or Magnitude will
        take, from that engine's own settings. ``Need``, True (the engine sizes
        itself from what is free: no pre-check), or None (not one of these
        engines, or nothing to go on -- the generic estimate applies).

        The generic estimate is "the file minus the free VRAM", which for an
        MoE engine that streams its experts from disk is the wrong question: a
        154 GB DeepSeek file on a 24 GB card read as a 130 GB host need and was
        refused on a 62 GiB host it runs on. What these engines really hold:

        * llama-server / llamAmpere -- the pinned hot-expert RAM tier
          (``ram_tier`` in MiB, --moe-ram-mib) plus the non-expert weights
          that do not fit in the free VRAM, plus the load staging allowance.
          Routed experts outside the tier are file-backed (mmap) and
          reclaimable. A fixed memory cgroup (``ram_cgroup_gb``) is the need
          when set; ``measured_ram_gb`` wins when recorded.
        * Magnitude -- its host memory ceiling ``ram_max_gb`` (GiB; a smaller
          measured figure wins). 0 means Magnitude sizes itself from what the
          host leaves free: no pre-check, as for Strata.

        The need is in GiB, the unit of the budget it is compared with
        (MemAvailable and the caps, shown as "GB"): a 50 GiB group counted as
        53.7 was refused with 50.9 GiB to give.

        This only changes what the RAM check is told; it adds no eviction."""
        from codai.models import host_ram
        backend = str((ent or {}).get("backend") or "").strip().lower()
        if backend not in self.DECLARED_RAM_BACKENDS:
            return None
        try:
            measured = float(ent.get("measured_ram_gb") or 0) or None
        except (TypeError, ValueError):
            measured = None

        def _num(v):
            try:
                return float(v or 0)
            except (TypeError, ValueError):
                return 0.0

        if backend == "magnitude":
            cap_gib = _num(self._engine_setting(backend, ent, "ram_max_gb"))
            if cap_gib <= 0:
                print(f"Loading '{model_key}': Magnitude sizes its own host RAM "
                      f"(no ram_max_gb); no pre-check")
                return True
            if measured and measured < cap_gib:
                return host_ram.Need(round(measured, 2), "measured",
                                     f"measured {measured:.1f} GB (ram_max_gb "
                                     f"{cap_gib:g} GiB)")
            return host_ram.Need(round(cap_gib, 2), "declared",
                                 f"Magnitude's ram_max_gb is {cap_gib:g} GiB")

        # llama-server / llamAmpere
        if measured:
            return host_ram.Need(round(measured, 2), "measured",
                                 f"measured {measured:.1f} GB on an earlier load")
        if str(self._engine_setting(backend, ent, "ram_cgroup") or "").strip().lower() \
                not in ("", "off", "false", "0", "none"):
            grp_gib = _num(self._engine_setting(backend, ent, "ram_cgroup_gb"))
            if grp_gib > 0:
                return host_ram.Need(round(grp_gib, 2), "cgroup",
                                     f"its server runs in a {grp_gib:g} GiB memory cgroup")
        path = None
        for cand in (ent.get("path"), resolved_name, model_key, requested_id):
            if not cand:
                continue
            c = str(cand)
            if not os.path.isfile(c):
                try:
                    c = _resolve_local_gguf(c) or ""
                except Exception:
                    c = ""
            if c and os.path.isfile(c):
                path = c
                break
        if not path:
            return None
        try:
            from codai.backends.gguf_mtp import layout_split
            total_b, expert_b, lookup_b = layout_split(path)
        except Exception:
            total_b, expert_b, lookup_b = 0, 0, 0
        if total_b <= 0:
            return None
        tier = str(self._engine_setting(backend, ent, "ram_tier") or "off").strip().lower()
        tier_gb = 0.0
        tier_txt = "no RAM tier"
        if tier not in ("off", "auto", "", "0", "none", "false"):
            try:
                tier_gb = float(tier) / 1024
                tier_txt = f"a {float(tier):g} MiB RAM tier"
            except ValueError:
                tier_gb = 0.0
        elif tier == "auto":
            tier_txt = "an auto-sized RAM tier (fits what is free)"
        # Per-layer token lookup tables (PLE / Engram) are read row by row from
        # the mapped file on the CPU: page cache, like the streamed experts.
        non_expert_gb = max(0, total_b - expert_b - lookup_b) / 2**30
        # Experts loaded into RAM (mmap off) stay there: a need, not page cache.
        from codai.models.llama_ram import pinned_host_bytes
        pinned_b, pinned_txt = pinned_host_bytes(
            path, self._engine_setting(backend, ent, "extra_args"), tier)
        streams = f"{expert_b / 2**30:.1f} GB of experts"
        if pinned_b:
            tier_gb, tier_txt = pinned_b / 2**30, pinned_txt
            if pinned_b == expert_b:
                streams = "no experts"
        try:
            free_vram = float(self._get_free_vram_gb(exclude_key=model_key) or 0.0)
        except TypeError:
            free_vram = float(self._get_free_vram_gb() or 0.0)
        except Exception:
            free_vram = 0.0
        free_vram /= 1.073741824      # reported in decimal GB
        spill_gb = max(0.0, non_expert_gb - free_vram)
        need = tier_gb + spill_gb + host_ram.STAGING_GB
        return host_ram.Need(
            round(need, 2), "declared",
            f"{tier_txt} + {spill_gb:.1f} GB of {non_expert_gb:.1f} GB non-expert "
            f"weights that do not fit the free VRAM + {host_ram.STAGING_GB:g} GB "
            f"staging; {streams}"
            + (f" and {lookup_b / 2**30:.1f} GB of per-layer token tables"
               if lookup_b else "") + " stream from disk")

    def _load_entry(self, cfg: dict, model_key: str, resolved_name=None,
                    requested_id=None) -> dict:
        """The models.json entry a load is judged by: ``cfg`` when it carries a
        backend, else the entry for the name the client asked for first (one
        file can have an entry per engine, and only the alias says which)."""
        if (cfg or {}).get("backend"):
            return cfg
        bts = getattr(self, "model_backend_types", {}) or {}
        for k in (requested_id, resolved_name, model_key):
            if k:
                ent = _model_entry_for(k, engine=str(bts.get(model_key) or ""))
                if ent:
                    return ent
        return {}

    def _reserve_budget(self, ent: dict):
        """For a model whose server runs in a memory group of a fixed size: the
        host's total less the reserve (``ram_keep_gb``, the model's or its
        engine's; "auto" = the machine-wide ``offload.ram_keep_gb``) less what
        coderai already holds, as a ``Budget`` in GiB. None when no reserve
        applies or the total cannot be read.

        The engine refuses to start such a group past this line
        (engine_cgroup.check_fixed); judging it here as well lets the load make
        room first, as any load over its budget does."""
        from types import SimpleNamespace
        from codai.models import engine_cgroup, host_ram
        backend = str((ent or {}).get("backend") or "").strip().lower()
        if not backend:
            return None
        raw = self._engine_setting(backend, ent or {}, "ram_keep_gb")
        try:
            keep = engine_cgroup.keep_gib(
                SimpleNamespace(ram_keep_gb="auto" if raw in (None, "") else raw), backend)
        except RuntimeError:
            keep = None
        total = engine_cgroup.meminfo_gib("MemTotal")
        if keep is None or total is None:
            return None
        readings = []
        try:
            readings.append(float(self._get_process_ram_gb() or 0.0) / 1.073741824)
        except Exception:
            pass
        anon = engine_cgroup.coderai_anon_gib()
        if anon is not None:
            readings.append(anon)
        held = max(readings) if readings else 0.0
        room = max(0.0, total - keep - held)
        return host_ram.Budget(
            round(room, 2), "reserve",
            f"the host's {total:g} GiB less the {keep:g} GiB reserve and the "
            f"{held:.1f} GiB coderai already holds")

    def _admission_budget(self, need, ent: dict):
        """The budget ``need`` is judged by: the host-RAM budget, and for a
        fixed memory group (basis "cgroup") also :meth:`_reserve_budget`,
        whichever is smaller."""
        bud = self._host_ram_budget()
        if getattr(need, "basis", "") != "cgroup":
            return bud
        res = self._reserve_budget(ent)
        return res if res is not None and res.gb < bud.gb else bud

    def _self_sized_verdict(self, cfg: dict, model_key: str, resolved_name=None,
                            requested_id=None):
        """For a model on a self-sizing engine (Strata): True when it may load
        without a further check, or the ``Need`` of its cgroup when that must be
        judged. None for every other model.

        Strata pins only what the host leaves free and streams the rest from
        disk, so a file bigger than the host is normal for it: judging it by the
        file (or by a file size once recorded as measured_ram_gb) refused every
        load of an 83 GB model on a 54 GB host. The registered cfg is the
        runtime kwargs, without the entry's backend or engine blocks, so the
        entry is read itself -- by the name the client asked for first: one file
        can have an entry per engine, and only the alias says which.
        """
        from codai.models import host_ram
        ent = self._load_entry(cfg, model_key, resolved_name, requested_id)
        declared = self._declared_ram_need(ent or {}, model_key, resolved_name,
                                           requested_id)
        if declared is True:
            return True
        if declared is not None:
            if host_ram.verdict(declared, self._admission_budget(declared, ent)).ok:
                return True
            return declared
        gib = self._self_sized_ram_need(ent or {})
        if gib is None:
            return None
        if gib <= 0:
            print(f"Loading '{model_key}': its engine sizes its own host RAM "
                  f"from what the host leaves free; no pre-check")
            return True
        need = host_ram.Need(round(gib, 2), "cgroup",
                             f"its engine runs in a {gib:g} GiB memory cgroup")
        if host_ram.verdict(need, self._admission_budget(need, ent)).ok:
            return True
        return need

    def ensure_host_ram_for(self, model_key: str, resolved_name: str = None,
                            requested_id: str = None, cfg: dict = None) -> None:
        """Refuse a load that cannot fit in host RAM, before it starts.

        The counterpart of :meth:`ensure_vram_for`, and the reason it exists is
        that it had none. VRAM pressure is answered by eviction and, failing
        that, by a CUDA OOM the server catches and reports. Host-RAM pressure is
        answered by the kernel's OOM killer, which takes the whole engine with
        it: four times in five hours on a 54 GB host the night this was written,
        each time while an unquantized card staged its weights, each time
        reported to the client as "crashes the engine" (see
        :mod:`codai.models.host_ram`).

        So the ladder here ends differently. Make room first -- trim, then evict
        idle models, exactly as RAM pressure is handled elsewhere -- and if the
        load still does not fit, raise :class:`~codai.models.host_ram.HostRamExhausted`.
        One model then fails with its size, the budget and the fix, while every
        other model keeps serving.

        Never refuses a model that is already resident (it is not about to
        allocate anything), and never refuses on a footprint it could not
        determine.
        """
        from codai.models import host_ram
        if not self._ram_admission_enabled():
            return
        for _k in (model_key, resolved_name, requested_id):
            if _k and _k in self.models:
                return

        if cfg is None:
            cfg = {}
            for _k in (model_key, resolved_name, requested_id):
                if _k and _k in self.config:
                    cfg = self.config.get(_k) or {}
                    break

        # An engine that sizes its own RAM (Strata) is judged by its memory
        # cgroup, not by its file (see _self_sized_verdict).
        _self = self._self_sized_verdict(cfg, model_key, resolved_name, requested_id)
        if _self is True:
            return
        need = _self
        try:
            _measured = cfg.get("measured_ram_gb")
            _measured = float(_measured) if _measured else None
        except (TypeError, ValueError):
            _measured = None

        need = need or host_ram.estimate_need(
            total_need_gb=self._get_model_used_vram_gb(
                model_key, resolved_name, requested_id),
            # This load's OWN reservation must not count against it: it is the
            # load being judged, and the VRAM it reserved is the VRAM it will
            # use. Including it reported 0.0 GB free immediately after an
            # eviction had freed 16.3 GB, so the whole footprint looked like a
            # host spill and the load was refused — after the eviction had
            # already cost another model its residency.
            free_vram_gb=self._get_free_vram_gb(exclude_key=model_key),
            measured_ram_gb=_measured,
            offload_strategy=cfg.get("offload_strategy"),
            no_ram=bool(cfg.get("no_ram")),
        )
        # A fixed memory group is also held to the reserve (see _reserve_budget).
        _ent = (self._load_entry(cfg, model_key, resolved_name, requested_id)
                if need.basis == "cgroup" else {})
        bud = self._admission_budget(need, _ent)
        if host_ram.verdict(need, bud).ok:
            return
        if need.basis == "unknown":
            # Nothing was ever measured or configured for this model, so the
            # only figure on the table is the load buffer — a guess about every
            # model rather than a fact about this one. Refusing on it would
            # block a 300 MB embedder on a tight host for no reason. Say that
            # the protection does not cover this load, and let it proceed.
            print(f"Loading '{model_key}': host-RAM admission has no footprint "
                  f"for this model, so it cannot be checked — proceeding "
                  f"unguarded (budget {bud.gb:.1f} GB; {bud.detail})")
            return

        print(f"Loading '{model_key}': needs ~{need.gb:.1f} GB host RAM "
              f"({need.detail}), budget is {bud.gb:.1f} GB ({bud.detail}) — "
              f"freeing host RAM before deciding")
        try:
            _trim_cpu_ram()
        except Exception:
            pass
        if self._evict_idle_on_ram_enabled() and bud.binding == "reserve":
            # The reserve binds: coderai itself has to come down by the
            # shortfall, so evict (idle models, LRU first) toward that.
            _target = (self._get_process_ram_gb()
                       - (need.gb - bud.gb) * 1.073741824)
            if _target > 0:
                self._evict_models_for_ram(_target, for_key=model_key)
            else:
                print(f"  the reserve cannot house a {need.gb:.1f} GiB group even "
                      f"with nothing else resident — not evicting")
        elif self._evict_idle_on_ram_enabled():
            _cap = self._ram_cap_gb()
            if _cap:
                # Evict toward what THIS LOAD needs, not toward the cap.
                #
                # The target was `cap * 0.85`, and _evict_models_for_ram returns
                # immediately when the fleet already holds less than its target —
                # which is exactly the state a big host-resident model is refused
                # in. Measured 2026-11-01: a 26.2 GB video load was refused with
                # the fleet holding 25.7 GB of a 43 GB cap. The budget was
                # 13.3 GB, the eviction target 36.5 GB, so nothing was unloaded
                # and the refusal landed one second after the line announcing
                # that host RAM would be freed before deciding. Every loaded
                # model stayed resident and the load that needed the room died.
                #
                # For `need` to fit under the cap the fleet has to come down to
                # cap - floor - need, so ask for that. Capped at the old target,
                # so this can only evict where it used to evict nothing. A room
                # figure of zero or less means the cap itself cannot house this
                # model even with an empty fleet: evicting would cost every
                # resident model and still refuse, so don't.
                _room = _cap - self._ram_admission_floor_gb() - need.gb
                if _room > 0:
                    # for_key: this model is not resident under any of its ids
                    # (checked at the top), so whatever is live is another
                    # model and may make room for it once idle.
                    self._evict_models_for_ram(min(_cap * 0.85, _room),
                                               for_key=model_key)
                else:
                    print(f"  the {_cap:.0f} GB server RAM cap cannot house a "
                          f"{need.gb:.1f} GB load even with nothing else "
                          f"resident — not evicting")
            else:
                # No cap configured, so there is no target to evict towards --
                # free what has gone quiet and re-measure against the kernel's
                # figure. 30 s rather than "any idle model": a model being used
                # in a request loop is idle between its own requests, and pulling
                # it to admit another load just trades one reload for another.
                self.unload_idle_models(30.0)

        bud = self._admission_budget(need, _ent)
        if host_ram.verdict(need, bud).ok:
            print(f"  host RAM freed — {bud.gb:.1f} GB now available, load admitted")
            return
        raise host_ram.HostRamExhausted(
            str(requested_id or resolved_name or model_key), need, bud,
            host_ram.remedy_for(cfg, need.basis))

    def request_model(self, requested_model: str, model_type: str = None,
                      extra_vram_gb: float = 0.0) -> Dict[str, Any]:
        """
        Central method for API modules to request a model.
        
        Handles per-model load modes:
        
        **load**: Model is pre-loaded at startup and stays in VRAM.
        
        **on-request**: Model is loaded when first needed. Before loading,
        checks free VRAM against the model's used_vram_gb config. If not
        enough VRAM, evicts other loaded models until there is enough, then
        loads the model.
        
        Legacy global modes (ondemand/loadall/loadswap) are still supported
        for backward compatibility.
        
        Args:
            requested_model: The model name/alias from the API request
            model_type: The type of model being requested ("image", "text", "audio", "tts", "vision")
                       Used to resolve empty/None model names to the appropriate default.
        
        Returns:
            Dict with:
                - 'model_key': The key used to store/retrieve the model in self.models
                - 'model_name': The resolved model name/path/HF ID
                - 'model_object': The loaded model object if already loaded, None otherwise
                - 'config': The stored configuration for this model
                - 'already_loaded': True if the model is already loaded and ready in VRAM
        """
        # Wait if the GPU is reserved for an exclusive op (LoRA training, here or on
        # a co-located sibling): don't load a model that would contend with it.
        try:
            from codai.models import gpu_lock
            gpu_lock.wait_until_free(context=f"request '{requested_model}'")
        except Exception:
            pass
        # Fail fast if the CUDA context is already corrupted — loading anything
        # onto a poisoned context just re-triggers the same async assert.
        if self.cuda_context_poisoned:
            return {
                'model_key': None,
                'model_name': requested_model,
                'model_object': None,
                'config': {},
                'already_loaded': False,
                'error': ("CUDA context corrupted by an earlier device-side assert "
                          f"({self.cuda_poison_reason}). Restart coderai to recover."),
            }

        # Thermal protection: before serving a request, wait if the CPU/GPU are
        # too hot so a long sequence of heavy generations can't overheat the
        # machine and trip its power-off protection. No-op when disabled or cool.
        try:
            from codai.models.thermal import wait_until_safe
            wait_until_safe(context=f"{model_type or 'model'}:{requested_model}")
        except Exception as _therr:
            # Never let thermal monitoring failures block serving.
            print(f"[thermal] monitor unavailable ({_therr}) — serving without wait")

        from codai.api.state import get_load_mode
        mode = get_load_mode()

        # Step 1: Resolve the model name from aliases
        # The id the caller actually asked for, kept intact through every
        # resolution step: sibling configs sharing one weights file are only
        # distinguishable by it (see the alias note below).
        _requested_id = requested_model
        resolved_name = None
        model_key = None
        
        # If no model specified, use the default for the given type
        if not requested_model or requested_model == model_type:
            if model_type == "image":
                resolved_name = self.image_models[0] if self.image_models else None
            elif model_type == "audio":
                resolved_name = self.audio_models[0] if self.audio_models else None
            elif model_type == "tts":
                resolved_name = self.tts_model
            elif model_type == "vision":
                resolved_name = self.vision_models[0] if self.vision_models else None
            elif model_type == "video":
                resolved_name = self.video_models[0] if self.video_models else None
            elif model_type == "audio_gen":
                resolved_name = self.audio_gen_models[0] if self.audio_gen_models else None
            elif model_type == "embedding":
                resolved_name = self.embedding_models[0] if self.embedding_models else None
            elif model_type == "spatial":
                resolved_name = self.spatial_models[0] if self.spatial_models else None
            else:
                resolved_name = self.default_model
        else:
            # Resolve custom aliases. Keep the ORIGINAL id: an alias can point at
            # a weights file shared by several configs (lisa = 178000 ctx,
            # lisa-32k = 32768 of the same file), and once it is collapsed to the
            # path every downstream lookup picks whichever sibling registered the
            # path — which sized lisa-32k at lisa's 51.97 GB and evicted the model
            # that was serving the request.
            if requested_model in self.model_aliases:
                requested_model = self.model_aliases[requested_model]
            else:
                # The alias map is built ONCE, when models.json is read at
                # startup. The /v1/models listing re-reads models.json on every
                # call, so a model added to the config while the server runs is
                # ADVERTISED immediately and cannot be loaded at all: the alias
                # resolves to nothing, the raw alias is handed to diffusers as a
                # repo id, and the caller gets
                # "Repository Not Found for url .../api/models/<alias>" -- a 401
                # against HuggingFace for a model sitting on the local disk.
                # Measured 2026-10-27 with a freshly added Wan2.2-TI2V-5B, whose
                # weights were cached and whose `path` was correct.
                #
                # So an alias the map has not seen is looked up in the config
                # itself before giving up. Advertising and serving then agree,
                # which is the whole contract of /v1/models.
                _late = self._alias_from_config(requested_model)
                if _late:
                    self.set_model_alias(requested_model, _late)
                    requested_model = _late

            # Handle "default" alias
            if requested_model == "default":
                resolved_name = self.default_model
            # Handle type-specific aliases
            elif requested_model == "image":
                resolved_name = self.image_models[0] if self.image_models else None
            elif requested_model == "audio":
                resolved_name = self.audio_models[0] if self.audio_models else None
            elif requested_model == "tts":
                resolved_name = self.tts_model
            elif requested_model == "vision":
                resolved_name = self.vision_models[0] if self.vision_models else None
            elif requested_model == "video":
                resolved_name = self.video_models[0] if self.video_models else None
            elif requested_model == "audio_gen":
                resolved_name = self.audio_gen_models[0] if self.audio_gen_models else None
            elif requested_model == "embedding":
                resolved_name = self.embedding_models[0] if self.embedding_models else None
            elif requested_model == "spatial":
                resolved_name = self.spatial_models[0] if self.spatial_models else None
            # Handle prefixed models (e.g., "image:model_name")
            elif requested_model.startswith("image:"):
                resolved_name = requested_model[6:]
            elif requested_model.startswith("audio:"):
                resolved_name = requested_model[6:]
            elif requested_model.startswith("tts:"):
                resolved_name = requested_model[4:]
            elif requested_model.startswith("vision:"):
                resolved_name = requested_model[7:]
            elif requested_model.startswith("video:"):
                resolved_name = requested_model[6:]
            elif requested_model.startswith("audio_gen:"):
                resolved_name = requested_model[10:]
            elif requested_model.startswith("embedding:"):
                resolved_name = requested_model[10:]
            elif requested_model.startswith("spatial:"):
                resolved_name = requested_model[8:]
            else:
                resolved_name = requested_model
        
        if not resolved_name:
            return {
                'model_key': None,
                'model_name': None,
                'model_object': None,
                'config': {},
                'already_loaded': False,
            }
        
        # Step 1b: Validate that the resolved model is an allowed/registered model.
        # This prevents API callers from requesting arbitrary models that were not
        # specified on the command line (or registered as aliases).
        if not self.is_allowed_model(resolved_name, model_type):
            # Check if the model exists but is registered under a different type
            registered_type = self.get_registered_model_type(resolved_name)
            if registered_type is not None and registered_type != model_type:
                endpoint_hint = {
                    "image": "POST /v1/images/generations",
                    "audio": "POST /v1/audio/transcriptions",
                    "tts": "POST /v1/audio/speech",
                    "video": "POST /v1/videos/generations",
                }.get(registered_type, f"the {registered_type} endpoint")
                print(f"Model type mismatch: '{resolved_name}' is a {registered_type} model, "
                      f"requested via {model_type} endpoint")
                return {
                    'model_key': None,
                    'model_name': None,
                    'model_object': None,
                    'config': {},
                    'already_loaded': False,
                    'error': (f"Model '{resolved_name}' is a {registered_type} model and cannot be used "
                              f"for {model_type} generation. Use {endpoint_hint} instead."),
                }
            allowed_ids = sorted(self.get_all_allowed_identifiers())
            print(f"Model validation failed: '{resolved_name}' is not an allowed model. "
                  f"Allowed models: {allowed_ids}")
            return {
                'model_key': None,
                'model_name': None,
                'model_object': None,
                'config': {},
                'already_loaded': False,
                # File names only: a URL can carry a private download path or
                # token, and this message goes back to whoever asked.
                'error': (f"Model '{_public_model_name(resolved_name)}' is not available. "
                          f"Use one of: {', '.join(sorted({_public_model_name(a) for a in allowed_ids}))}"),
            }
        
        # Step 1c: Resolve short-name to canonical registered name (e.g. "Foo" → "org/Foo")
        _type_registry = {
            "image": self.image_models,
            "audio": self.audio_models,
            "tts": [self.tts_model] if self.tts_model else [],
            "vision": self.vision_models,
            "video": self.video_models,
            "audio_gen": self.audio_gen_models,
            "embedding": self.embedding_models,
            "spatial": self.spatial_models,
        }
        _candidates = _type_registry.get(model_type, []) if model_type else []
        if resolved_name not in _candidates:
            for _m in _candidates:
                if "/" in _m and _m.split("/")[-1] == resolved_name:
                    resolved_name = _m
                    break

        # Step 1d: Canonicalize a GGUF text model to its absolute file path, so EVERY
        # name form (bare id, basename.gguf, full path, alias) collapses to ONE
        # model_key — and therefore one self.models entry and one instance pool.
        # Without this, two CONCURRENT first-requests under different forms (e.g. a
        # bare name and an alias) each compute a distinct key and each load an
        # instance, exceeding max_model_instances=1. (The earlier fuzzy match only
        # catches the case where one is ALREADY loaded.)
        if not model_type or model_type == "text":
            try:
                _canon_path = _resolve_local_gguf(resolved_name)
                if _canon_path:
                    resolved_name = _canon_path
            except Exception:
                pass

        # Step 2: Build the model key (prefixed with type)
        #
        # Siblings first: when two or more config entries name the SAME weights
        # path, one key means one entry in self.models, so the second model is
        # served by the first one's resident pipeline -- HTTP 200 with the
        # wrong weights, silently. Measured 2026-10-27: LTX-2.3-PinkCherry
        # requested while LTX-2.3-10Eros was resident never loaded its own
        # transformer and generated from 10Eros's. It also meant both wrote
        # measured_vram_gb to the same key and corrupted each other's sizing.
        #
        # Only a real collision splits the key, and only when the caller named
        # an alias: a lone model, or a request that names the path, keeps the
        # key it has always had. That matters because collapsing every name
        # form to ONE key is deliberate elsewhere (see the GGUF note above) --
        # this is not a licence to key by whatever the caller typed.
        _sib_key = self._sibling_model_key(model_type, resolved_name,
                                           _requested_id)
        if _sib_key:
            model_key = _sib_key
        elif model_type and model_type != "text":
            model_key = f"{model_type}:{resolved_name}"
        else:
            model_key = resolved_name
        
        # Step 3: Check if already loaded in self.models
        existing_model = self.models.get(model_key)

        # Fuzzy fallback: if not found by exact key, check for org-prefix and
        # .gguf-extension variations, so all name forms of ONE model map to the
        # SAME loaded instance (e.g. "image:Model" vs "image:org/Model", and a bare
        # "gemma-…-Q4_0" request vs the loaded "/AI/…/gemma-…-Q4_0.gguf"). Without
        # the .gguf normalization the bare name missed the loaded model and a SECOND
        # instance was loaded despite max_model_instances=1.
        if existing_model is None and not _is_hub_spec(resolved_name):
            type_prefix = f"{model_type}:" if model_type and model_type != "text" else ""

            def _norm_id(s):
                s = (s or "").split("/")[-1]
                return s[:-5] if s.lower().endswith(".gguf") else s

            short = _norm_id(resolved_name)
            short_file = _norm_id(_url_as_cache_file(resolved_name))
            for k, v in self.models.items():
                # Keys from another namespace are keys, not model names. The
                # image edit endpoints keep their own pipelines in self.models
                # under "img2img:<repo>" / "inpaint:<repo>", and matching one
                # here set resolved_name to the KEY -- so the caller went on to
                # ask HuggingFace for a repo literally called
                # "img2img:nesaorg/PonyRealism-Uncensored" and got
                # "Repo id must use alphanumeric chars" on a model that loads
                # perfectly well. Those endpoints look their keys up exactly;
                # this fuzzy pass must leave them alone.
                if (k.startswith(_TASK_NAMESPACES)
                        and not (type_prefix and k.startswith(type_prefix))):
                    continue
                k_name = k[len(type_prefix):] if type_prefix and k.startswith(type_prefix) else k
                if (k_name == resolved_name or k_name.split("/")[-1] == resolved_name.split("/")[-1]
                        or _norm_id(k_name) == short
                        or _norm_id(_url_as_cache_file(k_name)) == short_file):
                    model_key = k
                    resolved_name = k_name
                    existing_model = v
                    break

        # A model being evicted right now is not "already loaded": wait for the
        # eviction to finish, then go on as for a model that is not resident
        # (this load then makes room for it the usual way).
        if existing_model is not None and self._wait_while_leaving(model_key):
            existing_model = self.models.get(model_key)

        # =====================================================================
        # PER-MODEL LOAD MODE: Check per-model config first.
        # Per-model "load" = pre-loaded (treat as loadall for this model).
        # Per-model "on-request" = load when needed with VRAM management.
        # =====================================================================
        per_model_cfg = self._config_for_model_key(model_key, _requested_id)
        per_model_load_mode = per_model_cfg.get("load_mode")  # "load" | "on-request" | None

        if per_model_load_mode == "on-request":
            if existing_model is not None:
                # Already loaded — just return it
                self.current_model_key = model_key
                self.active_in_vram = model_key
                self.models_in_vram.add(model_key)
                return {
                    'model_key': model_key,
                    'model_name': resolved_name,
                    'model_object': existing_model,
                    'config': per_model_cfg,
                    'already_loaded': True,
                }
            # Not loaded — make room in VRAM (evict other models as needed).
            self.ensure_vram_for(model_key, resolved_name, extra_vram_gb,
                                 requested_id=_requested_id)
            self.ensure_host_ram_for(model_key, resolved_name, _requested_id)
            return {
                'model_key': model_key,
                'model_name': resolved_name,
                'model_object': None,
                'config': per_model_cfg,
                'already_loaded': False,
            }

        if per_model_load_mode == "load":
            # Pre-loaded model — just return it (or signal caller to load it)
            if existing_model is not None:
                self.current_model_key = model_key
                self.active_in_vram = model_key
                return {
                    'model_key': model_key,
                    'model_name': resolved_name,
                    'model_object': existing_model,
                    'config': per_model_cfg,
                    'already_loaded': True,
                }
            # A "load" model that is NOT currently resident was evicted to make
            # room for an on-request model (e.g. the text model bumped for a video
            # model).  Make room again so it returns to VRAM instead of CPU.
            self.ensure_vram_for(model_key, resolved_name, extra_vram_gb,
                                 requested_id=_requested_id)
            self.ensure_host_ram_for(model_key, resolved_name, _requested_id)
            return {
                'model_key': model_key,
                'model_name': resolved_name,
                'model_object': None,
                'config': per_model_cfg,
                'already_loaded': False,
            }

        # =====================================================================
        # LOADALL MODE: All models should be pre-loaded. Just return it.
        # =====================================================================
        if mode == "loadall":
            if existing_model is not None:
                self.current_model_key = model_key
                self.active_in_vram = model_key
                return {
                    'model_key': model_key,
                    'model_name': resolved_name,
                    'model_object': existing_model,
                    'config': self.config.get(model_key, {}),
                    'already_loaded': True,
                }
            # Model not loaded yet in loadall mode - caller needs to load it
            # (this happens for models not pre-loaded at startup, e.g., image models)
            print(f"Loadall mode: Model '{model_key}' not pre-loaded, will load now")
            self.ensure_vram_for(model_key, resolved_name, extra_vram_gb,
                                 requested_id=_requested_id)
            self.ensure_host_ram_for(model_key, resolved_name, _requested_id)
            return {
                'model_key': model_key,
                'model_name': resolved_name,
                'model_object': None,
                'config': self.config.get(model_key, {}),
                'already_loaded': False,
            }
        
        # =====================================================================
        # LOADSWAP MODE: Keep all models in memory. Swap active model between
        # VRAM and CPU RAM. Only the active model should be in VRAM.
        # =====================================================================
        if mode == "loadswap":
            if existing_model is not None:
                # Model is loaded (either in VRAM or CPU RAM)
                if self.active_in_vram == model_key:
                    # Already the active model in VRAM
                    self.current_model_key = model_key
                    return {
                        'model_key': model_key,
                        'model_name': resolved_name,
                        'model_object': existing_model,
                        'config': self.config.get(model_key, {}),
                        'already_loaded': True,
                    }
                else:
                    # Model is in CPU RAM - need to swap
                    # First, move current VRAM model to CPU
                    if self.active_in_vram and self.active_in_vram in self.models:
                        print(f"Loadswap: Moving '{self.active_in_vram}' from VRAM to CPU RAM")
                        self._move_model_to_cpu(self.active_in_vram)
                    
                    # Also check the legacy model_manager singleton
                    from codai.models.manager import model_manager as _legacy_mm
                    if _legacy_mm.backend is not None and self.active_in_vram is None:
                        print(f"Loadswap: Moving legacy model_manager model to CPU")
                        self._move_model_to_cpu_legacy(_legacy_mm)
                    
                    # Now move the requested model to VRAM
                    print(f"Loadswap: Moving '{model_key}' from CPU RAM to VRAM")
                    self._move_model_to_vram(model_key)
                    self.active_in_vram = model_key
                    self.current_model_key = model_key
                    
                    return {
                        'model_key': model_key,
                        'model_name': resolved_name,
                        'model_object': existing_model,
                        'config': self.config.get(model_key, {}),
                        'already_loaded': True,
                    }
            else:
                # Model not loaded at all - move current VRAM model to CPU first
                if self.active_in_vram and self.active_in_vram in self.models:
                    print(f"Loadswap: Moving '{self.active_in_vram}' from VRAM to CPU RAM")
                    self._move_model_to_cpu(self.active_in_vram)
                
                # Also check the legacy model_manager singleton
                from codai.models.manager import model_manager as _legacy_mm
                if _legacy_mm.backend is not None and self.active_in_vram is None:
                    print(f"Loadswap: Moving legacy model_manager model to CPU")
                    self._move_model_to_cpu_legacy(_legacy_mm)
                
                # Caller needs to load the model fresh (into VRAM)
                self.active_in_vram = model_key  # Will be set once loaded
                return {
                    'model_key': model_key,
                    'model_name': resolved_name,
                    'model_object': None,
                    'config': self.config.get(model_key, {}),
                    'already_loaded': False,
                }
        
        # =====================================================================
        # ONDEMAND MODE (default): One model in memory at a time — but if a model
        # has max_instances > 1 and all instances are busy, load another copy.
        # =====================================================================
        if existing_model is not None:
            pool = self.model_pools.get(model_key)
            if pool is None:
                # Pool wasn't created yet (model registered outside add_model); adopt it now.
                pool = ModelInstancePool(max_instances=self._get_max_instances(model_key))
                pool.add(existing_model)
                self.model_pools[model_key] = pool

            if pool.needs_new_instance():
                # _requested_id, or a same-path sibling's config is used: the
                # three Krea cards share unsloth/Krea-2-Turbo, and without it
                # Krea-2-RealDream (19.0 GB, civitai fp8 transformer) was sized
                # by Krea-2-Turbo's entry (14.0 GB with a GGUF transformer,
                # 9.68 GB after its quant multiplier) against a model that
                # measures 17.22 GB. See _get_model_used_vram_gb, whose
                # disambiguation needs the requested id to fire at all.
                needed_gb = self._get_model_used_vram_gb(
                    model_key, resolved_name, _requested_id)
                free_gb = self._get_free_vram_gb()
                if needed_gb > 0 and free_gb >= needed_gb:
                    print(f"Ondemand: all {pool.count} instance(s) of '{model_key}' busy — "
                          f"loading instance {pool.count + 1}/{pool.max_instances} "
                          f"(need {needed_gb:.1f} GB, have {free_gb:.1f} GB free)")
                    self._pending_new_instance.add(model_key)
                    return {
                        'model_key': model_key,
                        'model_name': resolved_name,
                        'model_object': None,
                        'config': self.config.get(model_key, {}),
                        'already_loaded': False,
                    }

            self.current_model_key = model_key
            self.active_in_vram = model_key
            return {
                'model_key': model_key,
                'model_name': resolved_name,
                'model_object': existing_model,
                'config': self.config.get(model_key, {}),
                'already_loaded': True,
            }
        
        # Model not loaded - need to unload whatever is currently loaded
        # Check if there's anything to unload
        has_models_in_multi = len(self.models) > 0
        
        # Also check the legacy model_manager singleton
        from codai.models.manager import model_manager as _legacy_mm
        has_legacy_model = _legacy_mm.backend is not None
        
        if has_models_in_multi or has_legacy_model:
            loaded_canonical = self.get_currently_loaded_model_name()
            if not loaded_canonical and has_legacy_model:
                loaded_canonical = "legacy_model_manager"
            
            if loaded_canonical and loaded_canonical != model_key:
                # _requested_id for the same reason as above: this is the
                # figure the "need N GB, have M GB free" decision is made on.
                needed_gb = self._get_model_used_vram_gb(
                    model_key, resolved_name, _requested_id)
                free_gb = self._get_free_vram_gb()

                # Require headroom beyond raw weight size for activation buffers
                # and generation scratch (30% of model size + 1 GB base).
                headroom_gb = max(1.0, needed_gb * 0.30)
                # ds4 (DeepSeek-V4) is served by an external ds4-server that streams
                # MoE experts and wants the WHOLE GPU for its expert cache — coderai's
                # modest VRAM estimate for it is not its real footprint. Co-residing
                # another model starves that cache (layer-0 "ffn batch encode failed").
                # So a ds4 model claims VRAM exclusively: evict everything else.
                _new_is_ds4 = (ds4_should_handle(model_key)
                               or (resolved_name and ds4_should_handle(resolved_name)))
                if _new_is_ds4:
                    print(f"Ondemand mode - ds4 model '{model_key}' needs exclusive VRAM "
                          f"— unloading all other models so ds4-server gets the full GPU")
                    self.unload_all_models()
                elif needed_gb > 0 and free_gb >= needed_gb + headroom_gb:
                    print(f"Ondemand mode - keeping '{loaded_canonical}' in VRAM alongside new model "
                          f"(need {needed_gb:.1f} GB + {headroom_gb:.1f} GB headroom, have {free_gb:.1f} GB free)")
                else:
                    print(f"Ondemand mode - model switch detected (requested '{model_key}', "
                          f"loaded '{loaded_canonical}'):")
                    # Evict one-or-more models (LRU first) until there is enough
                    # room — preserves coexistence of models that still fit rather
                    # than nuking everything.
                    self._evict_models_for_vram(needed_gb + headroom_gb)
                    # If still short, fall back to cleaning the legacy singleton.
                    if has_legacy_model and self._get_free_vram_gb() < needed_gb:
                        try:
                            print(f"  -> Cleaning up legacy model_manager…")
                            _legacy_mm.cleanup()
                        except Exception as e:
                            print(f"  Warning: Error cleaning up legacy model_manager: {e}")
        
        # Global RAM cap: before loading the new model, if host RSS is near the cap
        # and idle-eviction is enabled, unload idle LRU models to make real RAM room.
        # Whatever still doesn't fit is handled by the clamped CPU budget in
        # hf_loading (overflow spills to the disk offload folder).
        _cap = self._ram_cap_gb()
        if _cap and self._evict_idle_on_ram_enabled():
            _rss = self._get_process_ram_gb()
            if _rss > _cap * 0.9:
                print(f"Global RAM cap {_cap:.1f} GB — RSS {_rss:.1f} GB near limit; "
                      f"evicting idle models before load of '{model_key}'")
                self._evict_models_for_ram(_cap * 0.85)

        # Return info for the caller to load the model
        return {
            'model_key': model_key,
            'model_name': resolved_name,
            'model_object': None,
            'config': self.config.get(model_key, {}),
            'already_loaded': False,
        }
    
    def _move_model_to_cpu_legacy(self, legacy_mm):
        """Move the legacy model_manager's model to CPU (for loadswap mode)."""
        try:
            import torch
            if legacy_mm.backend is not None:
                if hasattr(legacy_mm.backend, 'model') and legacy_mm.backend.model is not None:
                    if hasattr(legacy_mm.backend.model, 'to'):
                        try:
                            legacy_mm.backend.model.to('cpu')
                            print(f"  Moved legacy model_manager model to CPU")
                        except Exception as e:
                            print(f"  Warning: Could not move legacy model to CPU: {e}")
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            gc.collect()
        except Exception as e:
            print(f"  Warning during legacy model CPU offload: {e}")
    
    def unload_all_models(self):
        """
        Fully unload ALL models from VRAM. Used in ondemand mode when switching
        between different model types (e.g., text -> image or image -> text).
        
        This handles all model types:
        - ModelManager instances (have cleanup() method)
        - Diffusers pipelines (need to be moved to CPU and deleted)
        - stable-diffusion-cpp StableDiffusion instances
        - Any other model objects
        """
        print("=== FULL VRAM CLEANUP: Unloading all models ===")
        
        for key in list(self.models.keys()):
            model_obj = self.models.get(key)
            if model_obj is None:
                continue
            
            print(f"Unloading '{key}' from VRAM...")
            try:
                # Method 1: ModelManager with cleanup()
                if hasattr(model_obj, 'cleanup') and callable(getattr(model_obj, 'cleanup')):
                    model_obj.cleanup()
                # Method 2: Diffusers pipeline (has 'to' method to move to CPU)
                elif hasattr(model_obj, 'to') and callable(getattr(model_obj, 'to')):
                    try:
                        model_obj.to('cpu')
                    except:
                        pass
                    del model_obj
                # Method 3: Object with 'model' attribute (e.g., wrapper)
                elif hasattr(model_obj, 'model') and model_obj.model is not None:
                    if hasattr(model_obj.model, 'cleanup'):
                        model_obj.model.cleanup()
                    elif hasattr(model_obj.model, 'to'):
                        try:
                            model_obj.model.to('cpu')
                        except:
                            pass
                    del model_obj
                # Method 4: Just delete it
                else:
                    del model_obj
            except Exception as e:
                print(f"Warning during cleanup of '{key}': {e}")
            
            # Remove from dict
            if key in self.models:
                del self.models[key]
        
        # Reset tracking state
        self.current_model_key = None
        self.active_in_vram = None
        self.models_in_vram = set()
        self.model_pools.clear()
        self._pending_new_instance.clear()
        
        # Force garbage collection
        for _ in range(3):
            gc.collect()
        
        # Clear CUDA cache if available
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                print("CUDA cache cleared")
        except:
            pass
        
        # Small delay to let GPU memory settle
        time.sleep(1)
        print("=== FULL VRAM CLEANUP: Complete ===")
    
    def _get_max_instances(self, model_key: str) -> int:
        """Per-model max_instances, falling back to the global default."""
        per_model = self.config.get(model_key, {}).get("max_instances")
        if per_model is not None:
            return int(per_model)
        return self._global_max_instances

    def _get_least_busy_instance(self, key: str):
        """Return the least-busy instance for key without incrementing its ref-count."""
        pool = self.model_pools.get(key)
        if pool and pool.count > 0:
            obj = pool.least_busy_instance()
            if obj is not None:
                self.current_model_key = key
                return obj
        obj = self.models.get(key)
        if obj is not None:
            self.current_model_key = key
        return obj

    def add_model(self, key: str, manager):
        """Add a model (ModelManager, diffusers pipeline, sd.cpp model, etc.) for a specific key."""
        pool = self.model_pools.get(key)
        if pool is None:
            pool = ModelInstancePool(max_instances=self._get_max_instances(key))
            self.model_pools[key] = pool
        pool.add(manager)
        self.models[key] = pool.primary  # backward compat: always the first instance
        self.active_in_vram = key
        self.models_in_vram.add(key)

    def acquire_stt_backend(self, model_key: str, needed_gb: float,
                            uses_gpu: bool, loader, keep_resident: bool = False):
        """Load (or reuse) a non-whisper STT backend (wav2vec2 / vosk / NeMo) as a
        VRAM-tracked, evictable model.

        Mirrors :meth:`start_whisper_server` for the generic STT backends: evict
        other models to make room for a GPU backend BEFORE loading, then register
        the backend in the loaded-model maps so the normal eviction path can free
        it later (``_evict_one`` calls the backend's ``cleanup()`` — which drops the
        transformers pipeline / stops the isolated NeMo worker, releasing VRAM).
        ``loader`` is a no-arg callable returning the backend instance."""
        lock = getattr(self, "_stt_load_lock", None)
        if lock is None:
            import threading
            lock = self._stt_load_lock = threading.RLock()
        with lock:
            if keep_resident:
                self._keep_resident.add(model_key)
            else:
                self._keep_resident.discard(model_key)
            existing = self.models.get(model_key)
            if existing is not None:
                self._last_used[model_key] = time.monotonic()
                self.current_model_key = model_key
                if uses_gpu:
                    self.active_in_vram = model_key
                    self.models_in_vram.add(model_key)
                return existing
            if uses_gpu and needed_gb and needed_gb > 0:
                try:
                    if self._get_free_vram_gb() < needed_gb:
                        print(f"STT load: need ~{needed_gb:.1f} GB VRAM for "
                              f"'{model_key}' — evicting to make room")
                        self._evict_models_for_vram(needed_gb)
                except (VramSwapTimeout, EvictionFailed):
                    raise       # the card was not freed: do not load on top
                except Exception as e:
                    print(f"  STT VRAM pre-eviction warning for '{model_key}': {e}")
            backend = loader()
            # Register like a loaded model so eviction/accounting can see + free it.
            self.models[model_key] = backend
            self.model_pools.pop(model_key, None)
            self._last_used[model_key] = time.monotonic()
            self.current_model_key = model_key
            if uses_gpu:
                self.models_in_vram.add(model_key)
                self.active_in_vram = model_key
                if needed_gb and needed_gb > 0:
                    self._measured_vram_gb.setdefault(model_key, float(needed_gb))
            return backend

    def acquire_model_instance(self, model_key: str, session_key=None):
        """Acquire an instance, incrementing its ref-count.

        ``session_key`` (optional) routes successive requests of one conversation
        back to the instance holding its warm KV prefix; without it the least-busy
        instance is chosen. Returns (instance_idx, model_obj) or None if no
        instance is loaded. Callers MUST call release_model_instance() when done.
        """
        _leaving = getattr(self, "is_leaving", None)
        if (_leaving is not None and _leaving(model_key)
                and not MultiModelManager._holds_key(self, model_key)):
            # Being evicted: taking a reference now would keep it busy and
            # hold the eviction (and the load waiting on it) indefinitely. The
            # caller falls through to get_model_for_request, which waits for the
            # eviction to finish and loads it again. A request that ALREADY
            # holds it is the exception: the eviction is waiting for that
            # request, so refusing it a second reference is a deadlock.
            return None
        pool = self.model_pools.get(model_key)
        if pool and pool.count > 0:
            got = pool.acquire(session_key=session_key)
            if got:
                tok = MultiModelManager._hold_key(self, model_key)
                return _HeldIndex(got[0], tok), got[1]
            return got
        obj = self.models.get(model_key)
        if obj is not None:
            self._serving_change(model_key, +1)
            tok = MultiModelManager._hold_key(self, model_key)
            return _HeldIndex(0, tok), obj
        return None

    def _serving_change(self, key: str, delta: int) -> None:
        """Count requests on a model that has no instance pool (a managed engine
        such as Strata is one object in ``models``, not a pool).

        zeiss, 2026-12-11: a 30-minute Flash-Next turn had no pool ref-count, so
        the idle unload took the model mid-answer and the engine drain cancelled
        the request (0.6.120 made the idle unload read this count). 2026-12-12:
        the eviction a model SWITCH makes asks _is_key_busy, which did not read
        it, so a request for another model on the same engine (Qwen4 on Strata)
        would have evicted Flash-Next mid-turn; _is_key_busy reads it now.

        Every change is timestamped: a count left by a request that never
        released stops counting as busy after SERVING_STALE_S, so a leak cannot
        hold a switch -- which waits on a busy model without a budget -- for ever.
        """
        lock = getattr(self, "_external_busy_lock", None)
        if lock is None:
            return
        with lock:
            serving = self.__dict__.setdefault("_serving", {})
            at = self.__dict__.setdefault("_serving_at", {})
            n = serving.get(key, 0) + delta
            if n > 0:
                serving[key] = n
                at[key] = time.monotonic()
            else:
                serving.pop(key, None)
                at.pop(key, None)

    def _is_serving(self, key: str) -> bool:
        lock = getattr(self, "_external_busy_lock", None)
        if lock is None:
            return False
        with lock:
            if self.__dict__.get("_serving", {}).get(key, 0) <= 0:
                return False
            at = self.__dict__.get("_serving_at", {}).get(key)
            if at is not None and time.monotonic() - at > SERVING_STALE_S:
                said = self.__dict__.setdefault("_serving_stale_said", set())
                if key not in said:
                    said.add(key)
                    print(f"  '{key}' has counted as serving for over "
                          f"{SERVING_STALE_S // 3600} h without a change: treating "
                          f"it as idle (a request that never released?)", flush=True)
                return False
            return True

    def release_model_instance(self, model_key: str, instance_idx: int) -> None:
        """Release a previously acquired instance, decrementing its ref-count."""
        pool = self.model_pools.get(model_key)
        if pool and pool.count > 0:
            pool.release(instance_idx)
        else:
            self._serving_change(model_key, -1)
        MultiModelManager._unhold_key(self, model_key,
                                      getattr(instance_idx, "hold_token", None))
        self._stamp_served(model_key)
    
    def get_model(self, key: str) -> Optional[ModelManager]:
        """Get a model manager by key."""
        return self.models.get(key)
    
    def get_current_model(self) -> Optional[ModelManager]:
        """Get the currently active model."""
        if self.current_model_key:
            return self.models.get(self.current_model_key)
        if self.default_model:
            return self.models.get(self.default_model)
        return None
    
    def find_capable_model(self, *capabilities: str) -> Optional[str]:
        """Return the id of the first configured model whose capabilities include
        any of the requested ones, in the priority order given. Used to auto-pick
        a default for endpoints that have no per-type default list (e.g. video
        upscaling). Returns None when nothing configured matches."""
        try:
            infos = self.list_models()
        except Exception:
            return None
        for want in capabilities:
            for info in infos:
                caps = getattr(info, "capabilities", None) or []
                if want in caps:
                    return info.id
        return None

    def list_models(self, all_engines: bool = False,
                    include_disabled: bool = False) -> List[ModelInfo]:
        """List all available models (configured + runtime aliases) with type/capability metadata.

        all_engines=True bypasses the per-engine assignment filter so the admin
        config UI sees every configured model — otherwise, on a multi-engine node,
        models pinned to a secondary engine (e.g. whisper-servers on `radeon`) are
        hidden from the primary's list, which serves /admin/api/models.

        include_disabled=True additionally lists entries parked as
        ``enabled: false``. It is a SEPARATE question from all_engines, found
        out the hard way: hiding them behind all_engines meant they stayed
        hidden only on a per-engine list, while the one list clients actually
        read -- the node-wide one the system worker serves, which must pass
        all_engines=True because it has no engine of its own -- advertised
        every parked model and answered 500 for it. Only the admin config view
        asks for them, because that is where they get re-enabled."""
        from codai.models.capabilities import detect_model_capabilities, ModelCapabilities

        models = []
        seen_ids: set = set()
        # id -> the canonical id of the model it belongs to (see _add).
        _canon: Dict[str, str] = {}

        CAT_TYPE = {
            "text_models": "text",
            "gguf_models": "text",
            "vision_models": "vision",
            "image_models": "image",
            "audio_models": "audio",
            "tts_models": "tts",
            "video_models": "video",
            "audio_gen_models": "audio_gen",
            "embedding_models": "embedding",
            "spatial_models": "spatial",
        }

        # Minimum capability guaranteed by a model's config category.
        # Applied when heuristic name detection doesn't recognise the model ID.
        TYPE_MIN_CAP = {
            "image":     "image_generation",
            "video":     "video_generation",
            "audio":     "speech_to_text",
            "tts":       "text_to_speech",
            "audio_gen": "audio_generation",
            "embedding": "embeddings",
            "spatial":   "depth_estimation",
            "moderation": "moderation",
        }

        def _add(model_id: str, model_type: str = None, meta: Dict[str, Any] = None,
                 canonical: str = None):
            if model_id in seen_ids:
                return
            seen_ids.add(model_id)
            # Which model this id belongs to. One model is published under
            # several ids on purpose (alias, repo id or path, bare filename),
            # and a client had no way to tell them apart -- 206 ids for 119
            # cards, so a capability sweep tested some models three times. The
            # canonical id is the same on every id of one model; _group_ids
            # below turns that into alias_of/aliases.
            _canon[model_id] = canonical or model_id
            meta = meta or {}
            # Use saved capabilities from config when available; fall back to heuristic.
            saved_caps = meta.get("capabilities") or []
            if saved_caps:
                caps = ModelCapabilities()
                for f in saved_caps:
                    if hasattr(caps, f):
                        setattr(caps, f, True)
            else:
                caps = detect_model_capabilities(model_id)
            # Apply minimum capability for the config-declared category when
            # detection found nothing -- or found ONLY its own fallback.
            #
            # Detection is a name heuristic and its default is
            # `text_generation`, which is not "nothing": it is an answer, and a
            # wrong one for an entry the operator filed under image_models.
            # Because the old test was `not caps.to_list()`, that default won
            # and the model was advertised as a text model. Measured
            # 2026-10-25: Z-Image, MOSS-Image-SFT and Kromoss all came back
            # `type: image, capabilities: [text_generation]`, so no client
            # would ever have sent them an image request -- while
            # FLUX.2-klein-4B, whose NAME the heuristic happens to recognise,
            # was right. A model's category is configuration; a guess from its
            # name does not get to overrule it.
            _detected = caps.to_list()
            _bare_default = _detected == ["text_generation"]
            if model_type and model_type in TYPE_MIN_CAP and (
                    not _detected or (_bare_default and model_type != "text")):
                if _bare_default:
                    caps = ModelCapabilities()      # drop the wrong guess
                setattr(caps, TYPE_MIN_CAP[model_type], True)
            resolved_type = model_type or (caps.to_list()[0].split("_")[0] if caps.to_list() else "text")
            # A GGUF text model with no projector cannot read an image, whatever
            # its card says. llama.cpp needs an mmproj file to turn pixels into
            # embeddings; without one the request reaches the model as a text
            # placeholder and the answer describes nothing. Advertising
            # `image_to_text` there sends clients to a model that will now
            # (correctly) refuse them, so the listing has to agree with the
            # runtime. Only local GGUF entries are judged here: an HF checkpoint
            # loads its own vision tower when it has one, and a remote/pod-served
            # model is the remote's business.
            if caps.image_to_text and resolved_type == "text":
                _p = str(meta.get("path") or meta.get("model_path") or "")
                _backend = str(meta.get("backend") or "").lower()
                if (_p.lower().endswith(".gguf") and not meta.get("mmproj")
                        and _backend not in ("vllm", "runpod", "remote", "colibri")):
                    caps.image_to_text = False
            # A video model carries its geometry: the frame rate it was trained at,
            # the frame counts its VAE can decode, how much one render holds and
            # whether it continues natively. Without it every client plans video by
            # guessing from the model NAME, which is how township ended up with a
            # hand-maintained table per family. Never fatal: an unknown family
            # degrades to the Wan-shaped default, and a failure here must not cost
            # the whole listing.
            video_geom = None
            if resolved_type == "video" or "video_generation" in caps.to_list():
                try:
                    from codai.models import video_geometry
                    video_geom = video_geometry.geometry_for(model_id, meta)
                except Exception:
                    video_geom = None
            # A speaking model carries what it can SAY, the same way an STT
            # model already does. Without this every TTS entry published
            # `languages: null` while the STT entries published theirs, so a
            # client was told nothing and could only find a language by trying
            # it -- which is how XTTS-v2's seventeen got taken for two. Derived,
            # never fatal, and the card still wins (see family_languages).
            tts_languages, tts_voices = None, None
            if resolved_type == "tts" or "text_to_speech" in caps.to_list():
                try:
                    from codai.api import tts_backends
                    tts_languages = tts_backends.family_languages(
                        model_id, meta) or None
                    _v = tts_backends.family_voices(model_id, config=meta)
                    tts_voices = _v.get("voices") or None
                except Exception:
                    tts_languages, tts_voices = None, None
            models.append(ModelInfo(
                id=model_id,
                canonical_id=_canon.get(model_id) or model_id,
                type=resolved_type,
                capabilities=caps.to_list(),
                backend=meta.get("backend"),
                model_path=meta.get("model_path"),
                server_path=meta.get("server_path"),
                alias=meta.get("alias"),
                port=meta.get("port"),
                gpu_device=meta.get("gpu_device"),
                load_mode=meta.get("load_mode"),
                languages=meta.get("languages") or tts_languages or None,
                voices=tts_voices,
                supports_translation=meta.get("supports_translation"),
                video=video_geom,
                max_model_len=context_window_for(self, model_id, meta),
                defaults=(meta.get("defaults") or None),
                # `modes` may live in `defaults` (where a card's settings
                # naturally go) or at the top level; both are read, because an
                # operator should not have to remember which.
                # `video_subtypes` is the long-standing spelling on a video
                # entry; `modes` and `defaults.modes` are the newer general
                # ones. All three are read, because an operator should not have
                # to remember which a given model type uses.
                modes=((meta.get("defaults") or {}).get("modes")
                       or meta.get("modes")
                       or meta.get("video_subtypes")
                       # Nothing on the card: infer from the capabilities it
                       # already publishes, so "can this take a prompt alone?"
                       # is answerable without sending one.
                       or _modes_from_caps(caps, resolved_type)),
                license=((meta.get("defaults") or {}).get("license")
                         or meta.get("license") or meta.get("licence") or None),
                available=meta.get("available"),
            ))

        # --- Models from config (the authoritative source) ---
        try:
            from codai.admin.routes import config_manager
            if config_manager is not None:
                md = config_manager.models_data
                for cat in ("text_models", "vision_models", "image_models",
                            "audio_models", "tts_models", "gguf_models",
                            "video_models", "audio_gen_models", "embedding_models",
                            "spatial_models"):
                    mtype = CAT_TYPE.get(cat, "text")
                    for m in md.get(cat, []):
                        # Only list models the front assigned to THIS engine (so a
                        # per-engine /v1/models reflects what it actually serves).
                        # The admin config view passes all_engines=True to see them all.
                        if not all_engines and not self._entry_assigned(m):
                            continue
                        # A model PARKED as disabled is not available, so it is
                        # not advertised. `enabled: false` was honoured when
                        # deciding whether to rent a pod for it and nowhere
                        # else, so an entry configured ahead of a blocker --
                        # weights downloaded, settings written, waiting on a
                        # dependency -- was offered to clients and answered
                        # 500. Only the admin config view asks for them.
                        if (not include_disabled and isinstance(m, dict)
                                and m.get("enabled") is False):
                            continue
                        if isinstance(m, str):
                            mid = m
                        else:
                            raw = m.get("path") or m.get("id") or ""
                            alias = m.get("alias") or ""
                            # A path given as a URL is never published as a model
                            # id: the URL can carry a private download path or a
                            # token, and /v1/models goes to every key holder. The
                            # file name stands for it (the model still resolves by
                            # its alias, id or file name).
                            if raw.lower().startswith(("http://", "https://")):
                                raw = raw.split("?", 1)[0].split("#", 1)[0].rstrip("/").split("/")[-1]
                            # Auto-derive a clean alias for GGUF files that have no
                            # explicit alias so the full filesystem path isn't exposed.
                            if not alias and raw.lower().endswith(".gguf"):
                                stem = raw.split("/")[-1][:-5]  # filename without .gguf
                                alias = stem
                            # whisper-server aliases are round-robin group keys shared across
                            # multiple instances — don't expose the alias as a separate model
                            if m.get("backend") == "whisper-server":
                                mid = raw
                            else:
                                mid = alias or raw
                                if raw and raw != mid:
                                    _add(raw, mtype, m, canonical=mid)
                                    short = raw.split("/")[-1] if "/" in raw else raw
                                    if short != raw:
                                        _add(short, mtype, m, canonical=mid)
                        if mid:
                            _add(mid, mtype, m if isinstance(m, dict) else None,
                                 canonical=mid)
                            short = mid.split("/")[-1] if "/" in mid else mid
                            if short != mid:
                                _add(short, mtype,
                                     m if isinstance(m, dict) else None,
                                     canonical=mid)
        except Exception:
            pass

        # --- OCR engines (a node subsystem, not model-manager models) ---
        # Surfaced so clients can discover them via /v1/models; invoked at /v1/ocr
        # with ?engine=<id>. Listed once per node (collect_models dedups by id).
        try:
            from codai.admin.routes import config_manager
            ocr = getattr(config_manager, "config", None)
            ocr = getattr(ocr, "ocr", None) if ocr is not None else None
            if ocr is not None and getattr(ocr, "enabled", False):
                _ocr_engines = []
                if getattr(ocr, "paddle_enabled", False):
                    _ocr_engines.append("paddle")
                if getattr(ocr, "doctr_enabled", False):
                    _ocr_engines.append("doctr")
                if getattr(ocr, "surya_enabled", False) and getattr(ocr, "surya_accept_license", False):
                    _ocr_engines.append("surya")
                if getattr(ocr, "olmocr_enabled", False):
                    _ocr_engines.append("olmocr")
                if (getattr(ocr, "chandra_enabled", False)
                        and getattr(ocr, "chandra_accept_license", False)):
                    _ocr_engines.append("chandra")
                for _eng in _ocr_engines:
                    _add(_eng, "ocr", {"capabilities": ["ocr"], "backend": "ocr"})
        except Exception:
            pass

        # --- Moderation (served at /v1/moderation) — like OCR and diarization,
        # built-in endpoints rather than model-manager models, so their models
        # are surfaced here. Published even when a model is NOT loadable, with
        # `available` saying so: a caller screening adult renders needs to know
        # a check is unavailable BEFORE sending content for it, and an absent
        # entry reads as "this server does no moderation" rather than "this
        # check would fail". ---
        try:
            from codai.api.moderation import available_models as _mod_models
            for _m in _mod_models():
                _add(_m["id"], "moderation",
                     {"capabilities": _m["capabilities"],
                      "backend": "moderation",
                      "role": _m["role"],
                      "available": _m["available"]})
        except Exception:
            pass

        # --- Speaker diarization (pyannote) — a built-in endpoint, not a
        # model-manager model, so surface its configured model here so /v1/models
        # advertises it (served at /v1/audio/diarization). ---
        try:
            from codai.api import pyannote_worker
            _diar = pyannote_worker._default_model()
            if _diar:
                _add(_diar, "audio", {"capabilities": ["speaker_diarization"],
                                      "backend": "pyannote"})
                _add("diarization", "audio", {"capabilities": ["speaker_diarization"],
                                              "backend": "pyannote"})
        except Exception:
            pass

        # --- Fallback: runtime default_model ---
        if not models and self.default_model:
            model_id = self.default_model
            if not (model_id.startswith("http://") or model_id.startswith("https://")):
                short_name = model_id.split("/")[-1] if "/" in model_id else model_id
                if short_name != model_id:
                    _add(short_name, "text")
                _add(model_id, "text")
                _add("default", "text")

        # --- Runtime-registered non-text models ---
        if self.audio_models:
            _add("audio", "audio")
            for m in self.audio_models:
                _add(f"audio:{m}", "audio")

        if self.tts_model:
            _add("tts", "tts")
            _add(f"tts:{self.tts_model}", "tts")

        if self.image_models:
            _add("image", "image")
            for m in self.image_models:
                _add(f"image:{m}", "image")

        if self.vision_models:
            _add("vision", "vision")
            for m in self.vision_models:
                _add(f"vision:{m}", "vision")

        if self.video_models:
            _add("video", "video")
            for m in self.video_models:
                _add(f"video:{m}", "video")

        if self.audio_gen_models:
            _add("audio_gen", "audio_gen")
            for m in self.audio_gen_models:
                _add(f"audio_gen:{m}", "audio_gen")

        if self.embedding_models:
            _add("embedding", "embedding")
            for m in self.embedding_models:
                _add(f"embedding:{m}", "embedding")

        if self.spatial_models:
            _add("spatial", "spatial")
            for m in self.spatial_models:
                _add(f"spatial:{m}", "spatial")

        # --- Custom aliases ---
        for alias in self.model_aliases:
            _add(alias)

        # --- DeepSeek V4 via ds4 (no models.json entry; surfaced when enabled) ---
        ds4_cfg = get_active_ds4_config()
        if ds4_cfg is not None and getattr(ds4_cfg, "enabled", False):
            mid = getattr(ds4_cfg, "model_id", "deepseek-v4") or "deepseek-v4"
            _add(mid, "text", {"backend": "ds4"})

        colibri_cfg = get_active_colibri_config()
        if colibri_cfg is not None and getattr(colibri_cfg, "enabled", False):
            mid = getattr(colibri_cfg, "model_id", "glm-5.2-colibri") or "glm-5.2-colibri"
            _add(mid, "text", {"backend": "colibri"})

        k3_cfg = get_active_k3_config()
        if k3_cfg is not None and getattr(k3_cfg, "enabled", False):
            mid = getattr(k3_cfg, "model_id", "kimi-k3") or "kimi-k3"
            _add(mid, "text", {"backend": "k3"})

        kt_cfg = get_active_ktransformers_config()
        if kt_cfg is not None and getattr(kt_cfg, "enabled", False):
            mid = getattr(kt_cfg, "model_id", "ktransformers") or "ktransformers"
            _add(mid, "text", {"backend": "kt"})

        # vLLM serves models from the model list (backend:vllm entries already surface
        # via the normal path). Only add a synthetic entry when a single model_id is
        # explicitly configured (the ds4/kt-style single-model convenience).
        vllm_cfg = get_active_vllm_config()
        if vllm_cfg is not None and getattr(vllm_cfg, "enabled", False):
            mid = (getattr(vllm_cfg, "model_id", "") or "").strip()
            if mid:
                _add(mid, "text", {"backend": "vllm"})

        _group_ids(models, _canon)
        return models


# =============================================================================
# Singleton Instances
# =============================================================================

# Global singleton instances for convenience
model_manager = ModelManager()
multi_model_manager = MultiModelManager()
