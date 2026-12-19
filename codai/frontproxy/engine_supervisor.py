# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Spawn and supervise engine subprocesses for the front proxy.

One engine per GPU (or a configured count). Each engine is this same codebase
relaunched with ``--engine-only --internal-port P`` and ``CUDA_VISIBLE_DEVICES``
pinned to its GPU, so inside the engine its GPU is always ``cuda:0`` and the
existing per-process VRAM/eviction logic is untouched.

The supervisor polls each engine's auth-free ``/internal/engine-state`` to keep the
:class:`EngineRegistry` current (health, resident models, VRAM) and respawns an
engine that dies or stops answering — which is also how a CUDA-poisoned engine
recovers (the front and sibling engines survive).
"""

import atexit
import collections
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Optional

import httpx

from codai.frontproxy.registry import Engine, EngineRegistry


def _engine_preexec():
    """Run in the child just before exec: put the engine in its OWN process group
    (so the terminal's Ctrl-C reaches only the front, which then stops engines
    deterministically) and ask the kernel to SIGKILL the engine if the front dies
    unexpectedly — even by SIGKILL, where our atexit/handlers can't run. Linux-only;
    best-effort elsewhere."""
    try:
        os.setsid()
    except Exception:
        pass
    try:
        import ctypes
        # prctl(PR_SET_PDEATHSIG, SIGKILL) — parent-death signal.
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, 9, 0, 0, 0)
    except Exception:
        pass
    # Step this engine, and everything it goes on to spawn, one tier ABOVE the
    # front in the OOM killer's order. An engine holding a model is always near the
    # top of the kernel's badness list — that is how coderai-nvidia came to be the
    # victim of a leak in an unrelated process — and the front is the one process
    # whose death loses everything, including the ability to respawn an engine.
    # Raising is unprivileged; see codai/util/oom.py for why it can only go this way.
    try:
        from codai.util import oom
        oom.mark("engine")
    except Exception:
        pass


def _port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    """True if ``port`` can be bound right now on ``host``."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def detect_gpus() -> list:
    """Return CUDA GPU indices via nvidia-smi (no torch). Empty when none found."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.run(
            [smi, "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return []
        return [int(line.strip()) for line in out.stdout.splitlines() if line.strip()]
    except Exception:
        return []


def _gpu_selectors(spec: dict, env: dict) -> list:
    """Which physical cards an engine owns, as selectors thermal can match against:
    NVIDIA UUIDs (precise) and/or vendor keywords ("nvidia"/"amd"/"intel").

    Derived from the engine's CUDA_VISIBLE_DEVICES (UUIDs), its ``gpus`` vendor
    keyword, its Vulkan ICD, and its backend."""
    sels = []
    for tok in (env.get("CUDA_VISIBLE_DEVICES") or "").split(","):
        tok = tok.strip()
        if tok.startswith("GPU-"):
            sels.append(tok)          # precise NVIDIA UUID
        elif tok.isdigit():
            sels.append("nvidia")     # index → vendor fallback
    vmap = {"radeon": "amd", "amd": "amd", "intel": "intel", "nvidia": "nvidia"}
    gpus_kw = (spec.get("gpus") or "").strip().lower()
    if gpus_kw in vmap:
        sels.append(vmap[gpus_kw])
    icd = (env.get("VK_ICD_FILENAMES") or "").lower()
    if "radeon" in icd or "amd" in icd:
        sels.append("amd")
    elif "intel" in icd:
        sels.append("intel")
    elif "nvidia" in icd:
        sels.append("nvidia")
    if (spec.get("backend") or "").lower() == "nvidia" and not sels:
        sels.append("nvidia")
    sels = list(dict.fromkeys(sels))
    # When we have precise NVIDIA UUIDs, drop the broad "nvidia" vendor so two
    # separate NVIDIA engines don't each match every NVIDIA card.
    if any(s.startswith("GPU-") for s in sels):
        sels = [s for s in sels if s != "nvidia"]
    return sels


def canonical_cards(selectors, nvidia_uuids=None) -> frozenset:
    """The physical cards a CODERAI_ENGINE_GPUS selector string names, as one
    canonical id per card.

    The same card reaches the supervisor spelled three ways -- a CUDA index
    ("0", from vllm.gpu), the vendor keyword ("nvidia", every NVIDIA card) and
    its UUID ("GPU-1a2b...", from CUDA_VISIBLE_DEVICES) -- and co-location was
    decided by comparing those strings exactly, so two engines on one card
    could fail to see each other as siblings and get a swap gate each.

    NVIDIA cards become their lower-cased UUID (an index is looked up in
    ``nvidia_uuids``, which is in nvidia-smi index order; "nvidia" is all of
    them). Without a UUID list an index and "nvidia" both fall back to the
    vendor, the rule _gpu_selectors already uses. Other vendors stay a vendor
    keyword ("amd", "intel")."""
    toks = [t.strip() for t in str(selectors or "").split(",") if t.strip()]
    uuids = [str(u).strip().lower() for u in (nvidia_uuids or ()) if u]
    out = set()
    for t in toks:
        tl = t.lower()
        if tl.startswith("gpu-"):
            out.add(tl)
        elif tl.isdigit():
            i = int(tl)
            out.add(uuids[i] if 0 <= i < len(uuids) else "nvidia")
        elif tl == "nvidia":
            out.update(uuids or ["nvidia"])
        elif tl in ("amd", "radeon"):
            out.add("amd")
        else:
            out.add(tl)
    return frozenset(out)


def card_groups(selectors_by_name: dict, nvidia_uuids=None) -> dict:
    """``{name: group_id}`` -- engines whose cards overlap share one group.

    Overlap rather than equality, transitively: an engine on every NVIDIA card
    and one pinned to card 0 can both put a model on card 0, so they must take
    turns on it. ``group_id`` is "gpu:" + the sorted union of the group's
    canonical cards; an engine with no selector gets no group."""
    cards = {n: canonical_cards(sel, nvidia_uuids)
             for n, sel in selectors_by_name.items()}
    parent = {n: n for n in cards if cards[n]}

    def _find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    names = list(parent)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if cards[a] & cards[b]:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[rb] = ra
    union = {}
    for n in names:
        union.setdefault(_find(n), set()).update(cards[n])
    return {n: "gpu:" + ",".join(sorted(union[_find(n)])) for n in names}


class EngineSupervisor:
    def __init__(self, config, args, registry: EngineRegistry, models_path=None,
                 internal_token=None, debug=False):
        self.config = config
        self.args = args
        self.registry = registry
        self.models_path = models_path   # for computing per-engine model assignment
        self.internal_token = internal_token  # shared secret stamped on engine calls
        self.debug = debug               # --debug-engine: verbose engine lifecycle
        self._health = {}                # engine_id -> last healthy bool (for debug)
        self._assign_mtime = 0.0         # models.json mtime → live re-assignment
        self._pending_reload = {}        # engine.name -> owned list awaiting an idle engine
        self._reload_retry_at = {}       # node name -> epoch before which no push is retried
        self._stopped = threading.Event()
        self._poll_thread = None
        self._logs = {}   # engine_id -> deque tail
        self._restart_lock = threading.RLock()
        self._restart_times = {}         # engine_id -> [exit epoch,...] (crash-loop window)
        self._quarantined = set()        # engine_ids taken out of respawn (GPU lost, etc.)
        # Called (poll thread) with an engine on its first successful poll after
        # a spawn, before requests waiting for it are released. The front sets it
        # to replay runtime model registrations (codai/frontproxy/app.py).
        self.on_engine_ready = None
        # Serialise terminal writes across engine pump threads + track whether the
        # last thing we printed was an in-place tqdm progress line (so the next
        # normal line finalises it with a newline).
        self._log_lock = threading.Lock()
        self._log_progress_tag = None    # tag currently owning the \r line, or None
        self._log_last_pct = {}          # tag -> last printed % (non-TTY throttle)

    def _assign_models(self, engines) -> None:
        """Give each engine the set of models it owns (via CODERAI_ENGINE_MODELS), so
        a model is registered on exactly one engine. With a single engine there's
        nothing to partition — it owns everything."""
        if not self.models_path or len(engines) < 2:
            return
        try:
            from codai.frontproxy.assignment import compute_assignment
            default_engine = getattr(self.config.server, "default_engine", None)
            ds4 = getattr(self.config, "ds4", None)
            colibri = getattr(self.config, "colibri", None)
            k3 = getattr(self.config, "k3", None)
            kt = getattr(self.config, "ktransformers", None)
            vllm = getattr(self.config, "vllm", None)
            llamasrv = getattr(self.config, "llamasrv", None)
            llamampere = getattr(self.config, "llamampere", None)
            assignment = compute_assignment(engines, self.models_path,
                                            default_engine, ds4, colibri, k3, kt,
                                            vllm, llamasrv, llamampere)
            for e in engines:
                owned = assignment.get(e.name, [])
                e.assigned_models = set(owned)   # the front's router enforces this
                # Also hand the set to the engine so it only registers/pre-loads its
                # assigned models (avoids e.g. whisper-server starting on every
                # engine). models.json itself stays full for the admin view.
                e.env["CODERAI_ENGINE_MODELS"] = json.dumps(owned)
                print(f"[front] engine '{e.name}' assigned {len(owned)} model(s): "
                      f"{', '.join(owned) if owned else '(none)'}", flush=True)
        except Exception as exc:
            print(f"[front] model assignment skipped: {exc}", flush=True)

    def _alloc_port(self) -> int:
        """Next free internal port at/above internal_port_base, skipping the front's
        own port and any port already in use, so engines never collide with the
        front or each other (or a stale process on the base port)."""
        p = self._port_cursor
        front_port = int(getattr(self.config.server, "port", 0) or 0)
        while p == front_port or not _port_is_free(p):
            p += 1
        self._port_cursor = p + 1
        return p

    # ----------------------------------------------------------------- planning
    def _set_cosited_urls(self, engines) -> None:
        """Tell each engine the internal URLs of co-located engines (same GPU), via
        CODERAI_COSITED_URLS, so it can ask them to release VRAM when its own
        eviction can't free enough on a shared card (the GGUF-isolation split puts
        two engines — torch + gguf — on one NVIDIA card). Co-location is matched by
        CODERAI_ENGINE_GPUS selectors that name the same physical card once
        normalized (see canonical_cards): an index, the vendor keyword and a
        UUID for one card are one card. Each engine also gets the card group
        it belongs to (CODERAI_GPU_GROUP), which keys the front's swap gate."""
        local = [e for e in engines
                 if getattr(e, "role", "engine") != "system"
                 and (e.env.get("CODERAI_ENGINE_GPUS") or "").strip()]
        if not local:
            return
        sels = {id(e): e.env.get("CODERAI_ENGINE_GPUS") for e in local}
        uuids = None
        if any(t.strip().isdigit() or t.strip().lower() == "nvidia"
               for v in sels.values() for t in str(v).split(",")):
            try:
                from codai.frontproxy.gpu_detect import nvidia_gpus
                uuids = [g.get("uuid") for g in nvidia_gpus() if g.get("uuid")]
            except Exception:
                uuids = None
        groups = card_groups(sels, uuids)
        for e in local:
            mine = groups.get(id(e))
            if not mine:
                continue
            e.env["CODERAI_GPU_GROUP"] = mine
            sibs = [f"http://127.0.0.1:{o.port}" for o in local
                    if o is not e and groups.get(id(o)) == mine]
            if sibs:
                e.env["CODERAI_COSITED_URLS"] = ",".join(sibs)

    def _build_engines(self) -> list:
        """Return the list of Engine objects to launch.

        Explicit ``engine_specs`` (heterogeneous: per-engine backend + env, e.g. an
        NVIDIA card and a Radeon card) take precedence. Otherwise auto-detect the
        LOCAL hardware and create one engine per GPU vendor actually present —
        NVIDIA (CUDA), AMD/Radeon (Vulkan), Intel (Vulkan) — so e.g. a box with an
        NVIDIA + a Radeon gets both engines without any config. A machine with no
        GPU gets a single CPU engine.
        """
        srv = self.config.server
        self._port_cursor = srv.internal_port_base
        specs = getattr(srv, "engine_specs", None)
        engines = []

        # Cross-backend GPU pooling ("use both cards for ONE model") is granted ONLY to
        # the engine that LEADS a split — never blanket-applied to every engine. Default:
        # each engine is isolated to its own backend's card(s). A per-model split names
        # its lead engine (the model's `engine` field, stored by the "Split — <engine>
        # first" UI); only that lead engine's card is un-isolated so it can pull in the
        # foreign GPU. Every OTHER engine stays pinned to its own vendor's ICD — so a
        # plain model on a non-lead engine (e.g. radeon embeddings) can never drift onto
        # the wrong card just because some unrelated model enabled a split.
        def _vendor_of(name):
            n = (name or "").strip().lower()
            if "nvidia" in n or n == "nv":
                return "nvidia"
            if "radeon" in n or "amd" in n:
                return "amd"
            if "intel" in n:
                return "intel"
            return n
        # An explicit GLOBAL offload.gpu_split means "pool every model across all cards" —
        # honour that by crossing all engines. Otherwise cross only the per-model lead(s).
        _global_cross = bool(getattr(getattr(self.config, "offload", None), "gpu_split", False))
        _split_lead_vendors = set()
        if not _global_cross and self.models_path:
            try:
                import json as _json
                with open(self.models_path) as _mf:
                    _md = _json.load(_mf)
                for _lst in _md.values():
                    if not isinstance(_lst, list):
                        continue
                    for _e in _lst:
                        if isinstance(_e, dict) and _e.get("gpu_split"):
                            # Lead = the model's pinned engine (its card); default to the
                            # primary (nvidia) when a split model leaves it unspecified.
                            _split_lead_vendors.add(_vendor_of(_e.get("engine")) or "nvidia")
            except Exception:
                pass

        def _cross_for(vendor_kw):
            """Cross-backend visibility for an engine of this vendor: only if it leads a
            split (or a global pool is on)."""
            return _global_cross or (_vendor_of(vendor_kw) in _split_lead_vendors)
        if specs:
            from codai.frontproxy.gpu_detect import vendor_env
            for idx, spec in enumerate(specs):
                backend = (spec.get("backend") or "auto").strip()
                # Vendor keyword → all of that vendor's cards on this machine. A
                # plain nvidia backend defaults to "nvidia" (unambiguous); Vulkan
                # vendors must be named ("radeon"/"amd"/"intel"). Explicit env wins.
                gpus_kw = (spec.get("gpus") or "").strip().lower()
                if not gpus_kw and not spec.get("env") and backend == "nvidia":
                    gpus_kw = "nvidia"
                detected = vendor_env(gpus_kw, allow_cross=_cross_for(gpus_kw)) if gpus_kw else {}
                explicit = {str(k): str(v) for k, v in (spec.get("env") or {}).items()}
                env = {**detected, **explicit}     # explicit overrides detected
                # Tell the engine which physical cards it owns, so thermal
                # protection scopes GPU cooldowns to this engine (CPU stays global).
                sels = _gpu_selectors(spec, env)
                if sels and "CODERAI_ENGINE_GPUS" not in env:
                    env["CODERAI_ENGINE_GPUS"] = ",".join(sels)
                caps = set(spec.get("capabilities") or [])
                engines.append(Engine(
                    id=idx, gpu=None, port=self._alloc_port(), primary=(idx == 0),
                    name=spec.get("name") or f"engine#{idx}",
                    backend=backend, env=env, capabilities=caps,
                ))
            self._set_cosited_urls(engines)
            engines.extend(self._build_remote_engines(len(engines)))
            return engines

        # Auto: one engine per GPU vendor actually present on this machine. Vendors
        # come from Vulkan enumeration AND the sysfs PCI-vendor fallback, so AMD/Intel
        # are detected even without vulkaninfo installed.
        from codai.frontproxy.gpu_detect import nvidia_gpus, gpu_vendors, vendor_env
        vendors = gpu_vendors()
        # (engine name, vendor keyword, backend). NVIDIA first so it's the primary
        # (it owns admin/sessions and has the broadest capabilities). NVIDIA needs
        # CUDA, so it's gated on nvidia-smi rather than the Vulkan/sysfs presence.
        plan = []
        if nvidia_gpus():
            plan.append(("nvidia", "nvidia", "nvidia"))
        if "amd" in vendors:
            plan.append(("radeon", "amd", "vulkan"))
        if "intel" in vendors:
            plan.append(("intel", "intel", "vulkan"))

        if not plan:
            engines.append(Engine(id=0, gpu=None, port=self._alloc_port(),
                                  primary=True, name="cpu", backend="auto", env={}))
            engines.extend(self._build_remote_engines(1))
            return engines

        isolate = bool(getattr(srv, "isolate_gguf_engine", True))
        from codai.frontproxy.registry import _DEFAULT_CAPS
        next_id = len(plan)
        for idx, (name, vkw, backend) in enumerate(plan):
            env = vendor_env(vkw, allow_cross=_cross_for(vkw))
            sels = _gpu_selectors({"backend": backend, "gpus": vkw}, env)
            if sels:
                env["CODERAI_ENGINE_GPUS"] = ",".join(sels)
            # Process-isolate GGUF from torch on NVIDIA: llama.cpp's CUDA backend and
            # PyTorch in one process corrupt the CUDA context (the next torch kernel
            # after a GGUF run dies with "CUDA error: invalid argument"). So the torch
            # engine drops `gguf` and a sibling gguf engine on the SAME card (own
            # process → own CUDA context) serves llama.cpp. Both are real engine
            # subprocesses, so routing/VRAM/thermal apply unchanged.
            split_gguf = isolate and backend == "nvidia"
            caps = (set(_DEFAULT_CAPS.get("nvidia", set())) - {"gguf"}) if split_gguf else set()
            engines.append(Engine(id=idx, gpu=None, port=self._alloc_port(),
                                  primary=(idx == 0), name=name,
                                  backend=backend, env=env, capabilities=caps))
            if split_gguf:
                # backend="nvidia" so a GGUF load takes the proven CUDA-llama path
                # (manager sets original_backend="nvidia" → VulkanBackend forces CUDA);
                # caps forced to {gguf} so the router only ever sends it GGUF work, so
                # torch never runs a CUDA kernel here and can't be poisoned by llama.cpp.
                engines.append(Engine(
                    id=next_id, gpu=None, port=self._alloc_port(), primary=False,
                    name=f"{name}-gguf", backend="nvidia", env=dict(env),
                    capabilities={"gguf"}))
                next_id += 1

        # vLLM is a first-class engine NODE (not just a capability): when enabled, spawn a
        # dedicated engine on the NVIDIA card(s) whose ONLY capability is "vllm", so it
        # shows up in the engine/task page alongside nvidia/nvidia-gguf/radeon and the
        # router sends it exactly the models pinned backend:vllm. It's a real subprocess
        # (own process/CUDA context), so routing/VRAM/thermal apply like any engine. CUDA-
        # only. Its VllmBackend launches+proxies the actual vLLM server per model.
        vllm_cfg = getattr(self.config, "vllm", None)
        if vllm_cfg is not None and getattr(vllm_cfg, "enabled", False) and nvidia_gpus():
            venv = vendor_env("nvidia", allow_cross=False)
            gpu = (getattr(vllm_cfg, "gpu", "") or "").strip()
            if gpu:
                venv["CUDA_VISIBLE_DEVICES"] = gpu
                venv["CODERAI_ENGINE_GPUS"] = gpu
            else:
                sels = _gpu_selectors({"backend": "nvidia", "gpus": "nvidia"}, venv)
                if sels:
                    venv["CODERAI_ENGINE_GPUS"] = ",".join(sels)
            engines.append(Engine(
                id=next_id, gpu=None, port=self._alloc_port(), primary=False,
                name="vllm", backend="nvidia", env=venv, capabilities={"vllm"}))
            next_id += 1

        # A managed llama-server is an engine node for the same reasons vLLM is:
        # its own process with its own CUDA context, so routing, VRAM accounting
        # and thermal apply to it like any engine, and it gets a row on the
        # engine/task page. The node is where the subprocess is OWNED -- the
        # router sends it exactly the models pinned backend:llamasrv, and
        # LlamaSrvBackend builds and launches the binary per served GGUF.
        # Two of them: stock llama.cpp and a fork are separate engines, each
        # owning its own server processes, so both can serve at once and a fork
        # can be measured rather than believed. Separate nodes also mean one can
        # be restarted (or crash) without touching the other's models.
        # The managed MoE engines (Strata, lean-qwenflash, Magnitude) are the
        # same shape -- an OpenAI server per model, owned by the node that
        # routes to it -- so they are engine nodes the same way.
        for _attr, _name in (("llamasrv", "llamasrv"),
                             ("llamampere", "llamampere"),
                             ("strata", "strata"), ("qwenflash", "qwenflash"),
                             ("magnitude", "magnitude"), ("maya", "maya"),
                             ("glmflashlite", "glmflashlite")):
            _cfg = getattr(self.config, _attr, None)
            if _cfg is None or not getattr(_cfg, "enabled", False) \
                    or not nvidia_gpus():
                continue
            venv = vendor_env("nvidia", allow_cross=False)
            sels = _gpu_selectors({"backend": "nvidia", "gpus": "nvidia"}, venv)
            if sels:
                venv["CODERAI_ENGINE_GPUS"] = ",".join(sels)
            engines.append(Engine(
                id=next_id, gpu=None, port=self._alloc_port(), primary=False,
                name=_name, backend="nvidia", env=venv,
                capabilities={_name}))
            next_id += 1

        self._set_cosited_urls(engines)
        engines.extend(self._build_remote_engines(next_id))
        return engines

    # ------------------------------------------------------------- cluster nodes
    #: Remote nodes get ids from here up, so they never collide with local
    #: engines (small ids) or the system worker (900).
    _NODE_ID_BASE = 500

    def _node_specs(self) -> list:
        """The nodes this head uses: ``cluster.nodes`` from config, plus — with
        discovery + auto_join — every member found on the LAN holding the same
        cluster token. A listed node with a blank api_key gets the shared
        token, so one secret really is the whole setup."""
        ccfg = getattr(self.config, "cluster", None)
        try:
            from codai.cluster.nodes import enabled_nodes
            specs = enabled_nodes(ccfg)
        except Exception as exc:
            print(f"[front] cluster nodes not read: {exc}", flush=True)
            specs = []
        token = (getattr(ccfg, "token", "") or "") if ccfg else ""
        if token:
            for sp in specs:
                if not sp.api_key:
                    sp.api_key = token
        disc = getattr(self, "discovery", None)
        if (disc is not None and token and ccfg is not None
                and getattr(ccfg, "enabled", False) and getattr(ccfg, "auto_join", True)):
            try:
                from codai.cluster.discovery import member_node_specs
                known = [sp.name for sp in specs] + [sp.url for sp in specs]
                # Every listed node, enabled or not, blocks auto-join of the same name.
                for n in (getattr(ccfg, "nodes", None) or []):
                    if isinstance(n, dict):
                        known += [str(n.get("name") or ""), str(n.get("url") or "").rstrip("/")]
                found = member_node_specs(disc.members(), token, known,
                                          timeout_s=float(getattr(ccfg, "poll_timeout_s", 4.0) or 4.0))
                for sp in found:
                    sp.discovered = True
                specs += found
            except Exception as exc:
                print(f"[front] discovered nodes not merged: {exc}", flush=True)
        return specs

    def _make_remote_engine(self, spec, eid: int) -> Engine:
        from codai.cluster.nodes import async_clients, sync_client
        caps = set(spec.capabilities)
        e = Engine(id=eid, gpu=None, port=0, primary=False, name=spec.name,
                   backend="node", env={}, remote=True, url=spec.url,
                   # Until the node reports, assume the common formats so the
                   # assignment has something to work with; the first poll
                   # replaces this with what the node actually offers.
                   capabilities=caps or {"transformers", "gguf", "whisper"},
                   caps_fixed=bool(caps))
        e.http_short, e.http_long = async_clients(spec)
        e.http_sync = sync_client(spec)
        e.node_sig = self._node_sig(spec)
        e.discovered = bool(getattr(spec, "discovered", False))
        return e

    def _build_remote_engines(self, next_id: int) -> list:
        """One Engine per enabled ``cluster.nodes`` entry — polled, assigned and
        routed like a local engine, spawned by nobody."""
        out = []
        for i, spec in enumerate(self._node_specs()):
            e = self._make_remote_engine(spec, self._NODE_ID_BASE + i)
            print(f"[front] cluster node '{spec.name}' at {spec.url} "
                  f"({'caps ' + ','.join(sorted(spec.capabilities)) if spec.capabilities else 'capabilities as reported'})",
                  flush=True)
            out.append(e)
        return out

    @staticmethod
    def _node_sig(spec) -> tuple:
        return (spec.name, spec.url, spec.api_key, spec.verify, spec.ca_pem,
                tuple(sorted(spec.capabilities)))

    def _sync_cluster_nodes(self) -> None:
        """Add/remove remote engines when cluster.nodes changes in config.json
        (the front refreshes self.config in place on a settings save)."""
        specs = {s.name: s for s in self._node_specs()}
        current = {e.name: e for e in self.registry.remotes()}
        changed = False
        for name, e in current.items():
            spec = specs.get(name)
            if spec is not None and getattr(e, "node_sig", None) == self._node_sig(spec):
                continue
            print(f"[front] cluster node '{name}' "
                  f"{'changed' if spec else 'removed'} — dropping its engine", flush=True)
            self.registry.remove(e.id)
            try:
                e.http_sync.close()
            except Exception:
                pass
            changed = True
        used = {e.id for e in self.registry.remotes()}
        kept = {e.name for e in self.registry.remotes()}
        for i, (name, spec) in enumerate(specs.items()):
            if name in kept:
                continue
            eid = self._NODE_ID_BASE + i
            while eid in used:
                eid += 1
            used.add(eid)
            e = self._make_remote_engine(spec, eid)
            self.registry.add(e)
            if name not in current:
                print(f"[front] cluster node '{name}' added at {spec.url}", flush=True)
            changed = True
        if changed:
            self._assign_mtime = 0.0     # force a fresh assignment push

    def _entries_for(self, idents: list) -> list:
        """The models.json entries (as dicts) behind these routable ids — what a
        node needs to register a model it does not have in its own catalogue."""
        if not self.models_path or not idents:
            return []
        try:
            with open(self.models_path) as f:
                data = json.load(f)
        except Exception:
            return []
        from codai.frontproxy.assignment import _CATEGORIES, _route_key
        want = set(idents)
        out = []
        for cat in _CATEGORIES:
            for entry in data.get(cat, []) or []:
                if isinstance(entry, dict) and _route_key(entry) in want:
                    from codai.cluster.nodes import portable_entry
                    e = portable_entry(entry)
                    e.setdefault("model_type", cat)
                    out.append(e)
        return out

    def _push_node_reload(self, engine: Engine, owned: list) -> None:
        payload = {"assigned": owned, "entries": self._entries_for(owned)}
        r = engine.http_sync.post(engine.url + "/cluster/reload-config", json=payload)
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code} {(r.text or '')[:160]}")
        try:
            d = r.json()
        except Exception:
            d = {}
        refused = d.get("refused") or []
        if refused:
            print(f"[front] node '{engine.name}' could not register: "
                  f"{'; '.join(str(x) for x in refused[:5])}", flush=True)

    # ------------------------------------------------------------------ spawning
    def _engine_cmd(self, port: int, mode: str = "--engine-only") -> list:
        """Build the command to relaunch this codebase as an engine (or, with
        mode='--system-only', the coderai-system worker)."""
        # sys.argv[0] is the launcher script (``coderai``); preserve all original
        # args (config dir, model selection, …) and append the worker flags. Strip
        # any flag that would re-trigger front mode or fix a different port.
        passthrough = []
        skip_next = False
        for a in sys.argv[1:]:
            if skip_next:
                skip_next = False
                continue
            if a in ("--engine-only", "--system-only"):
                continue
            if a == "--internal-port":
                skip_next = True
                continue
            passthrough.append(a)
        return [sys.executable, sys.argv[0], *passthrough,
                mode, "--internal-port", str(port)]

    def _spawn(self, engine: Engine) -> None:
        if engine.remote:
            return            # a node runs itself; the poll below finds it
        env = dict(os.environ)
        # Engine stdout is a pipe (not a TTY), so CPython block-buffers print()
        # output — debug lines (e.g. --debug-requests) would stall in the buffer
        # until it fills or the process exits, unlike tqdm which flushes stderr
        # itself. Force unbuffered so engine logs reach the front terminal live.
        env["PYTHONUNBUFFERED"] = "1"
        # Per-engine env block (device pinning, Vulkan ICD, etc.). Empty-string
        # values are honoured (e.g. CUDA_VISIBLE_DEVICES="" hides all CUDA cards).
        for k, v in (engine.env or {}).items():
            env[str(k)] = str(v)
        # Config-driven per-engine env overrides (low-level driver tuning, e.g.
        # RADV_DEBUG=syncshaders on the radeon). Applied AFTER the auto-detected
        # block so the user's value wins.
        try:
            _eov = (getattr(self.config.server, "engine_env_overrides", None)
                    or {}).get(engine.name) or {}
            for k, v in _eov.items():
                env[str(k)] = str(v)
            if _eov:
                print(f"[front] {engine.name}: env overrides "
                      f"{ {k: v for k, v in _eov.items()} }", flush=True)
        except Exception:
            pass
        # The global host-RAM cap (offload.max_ram_gb) is SHARED across all engines,
        # not split: tell each engine the front's PID so it measures the whole
        # fleet's RAM (front + every engine + workers) against the one cap.
        env["CODERAI_FRONT_PID"] = str(os.getpid())
        # Only the primary engine talks to the AISBF broker, so N engines don't
        # register N times under the same provider id.
        if engine.primary:
            env["CODERAI_ENGINE_PRIMARY"] = "1"
        # Shared secret: the engine rejects any HTTP request that doesn't carry it,
        # so only the front (which has it) can reach the engine on localhost.
        if self.internal_token:
            env["CODERAI_INTERNAL_TOKEN"] = self.internal_token
        # Resolve this engine's concurrency limits (global default, or a per-engine
        # override keyed by engine name) and hand them down so a bigger card can run
        # more in parallel than a smaller one.
        srv = self.config.server
        mdl = self.config.models
        par = (srv.max_parallel_requests_overrides or {}).get(engine.name,
                                                              srv.max_parallel_requests)
        inst = (getattr(mdl, "max_model_instances_overrides", None) or {}).get(
            engine.name, getattr(mdl, "max_model_instances", 1))
        if par is not None:
            env["CODERAI_MAX_PARALLEL"] = str(int(par))
        if inst is not None:
            env["CODERAI_MAX_MODEL_INSTANCES"] = str(int(inst))
        # Per-engine AMD GPU power-state lock (e.g. {"radeon": "high"}) — the
        # engine applies it to its amdgpu card(s) at startup to avoid Polaris
        # DPM-transition hangs under sustained Vulkan compute.
        _dpm = (getattr(srv, "dpm_force_performance_level_overrides", None)
                or {}).get(engine.name)
        if _dpm:
            env["CODERAI_DPM_FORCE"] = str(_dpm)
        # Force this engine's backend (the engine reads this in --engine-only mode
        # and overrides config.backend.type) so a Vulkan/Radeon engine doesn't
        # auto-pick CUDA, and vice-versa.
        if engine.backend and engine.backend != "auto":
            env["CODERAI_ENGINE_BACKEND"] = engine.backend
        # The engine names its own process (coderai-<name>) from this.
        env["CODERAI_ENGINE_NAME"] = str(engine.name)
        cmd = self._engine_cmd(
            engine.port,
            mode="--system-only" if getattr(engine, "role", "engine") == "system"
                 else "--engine-only")
        tag = engine.name + (f"(gpu{engine.gpu})" if engine.gpu is not None else "")
        print(f"[front] launching {tag} on port {engine.port}: {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
            preexec_fn=_engine_preexec if os.name == "posix" else None,
        )
        engine.proc = proc
        engine.parked = False
        engine.last_used = time.monotonic()
        engine.booting = True
        # A freshly (re)spawned engine is never paused/frozen — clear any thermal
        # supervision state left over from the previous process.
        engine.therm_paused = False
        engine.therm_sigstopped = False
        engine.therm_stop_checks = 0
        # Enlarge the kernel pipe buffer for this engine's stdout. The engine
        # prints (incl. large --debug dumps) synchronously from its event-loop
        # thread; if this pipe fills before the pump thread drains it, that
        # print() BLOCKS and freezes the engine's event loop — the front then
        # sees the health poll stall and flips the engine to 'not responding'.
        # A bigger buffer absorbs bursts so a momentary drain lag can't stall it.
        try:
            import fcntl
            F_SETPIPE_SZ = 1031  # not exposed as fcntl.F_SETPIPE_SZ on all builds
            fcntl.fcntl(proc.stdout.fileno(), F_SETPIPE_SZ, 1 << 20)  # 1 MiB
        except Exception:
            pass
        tail = self._logs.setdefault(engine.id, collections.deque(maxlen=30))
        threading.Thread(target=self._pump_logs, args=(tag, proc, tail, engine),
                         daemon=True).start()

    # tqdm progress line, e.g. "Loading weights:  12%|██ | 50/427 [..]" → desc, n, total.
    _PROGRESS_RE = re.compile(r'^(.*?):\s*\d+%\|.*?\|\s*(\d+)/(\d+)')
    # Phase markers that name the model being loaded / signal completion.
    _LOAD_START_RE = re.compile(
        r'(?:Loading model on demand|Loading HuggingFace model|Loading model):\s*(\S.*)')
    _LOAD_DONE_RE = re.compile(r'Model loaded successfully|failed to load|Error loading')

    def _pump_logs(self, tag, proc, tail, engine):
        # The loop below ends when the engine's stdout hits EOF (the write end was
        # closed or redirected) or raises. Historically it did so SILENTLY — the
        # thread just returned — so an engine that stops feeding its stdout (e.g. a
        # native library redirecting fd 1, or the pipe iterator breaking) simply
        # vanished from the logs with no trace, looking like "debug turned off".
        # Wrap the body so a single bad line can't kill the pump, and always
        # announce why/when the stream ended so the disappearance is diagnosable.
        reason = "stdout EOF"
        try:
            for raw in proc.stdout:
                try:
                    line = raw.rstrip()
                    if not line:
                        continue
                    tail.append(line)
                    self._note_load_progress(engine, line)
                    self._emit_log(tag, line)
                except Exception as line_exc:
                    try:
                        self._emit_log(tag, f"[pump] dropped a log line: {line_exc!r}")
                    except Exception:
                        pass
        except Exception as exc:
            reason = f"pump error: {exc!r}"
        alive = proc.poll() is None
        # Judged by the PROCESS, not the engine: a request may already have woken
        # the engine again, and its new process must not make the deliberate
        # stop of this one read as a crash.
        if not alive and getattr(proc, "_coderai_idle_stop", False):
            try:
                self._emit_log(tag, f"[pump] engine stopped (on demand, idle) "
                                    f"rc={proc.returncode}")
            except Exception:
                pass
            return
        try:
            self._emit_log(
                tag,
                f"[pump] log stream ended ({reason}); engine "
                + ("still ALIVE — its output is now lost until relaunch"
                   if alive else f"exited rc={proc.returncode}"))
        except Exception:
            pass

    def _emit_log(self, tag, line):
        """Print an engine log line, rendering tqdm progress bars as a single
        in-place updating line (carriage return) on a TTY instead of one line per
        update. On a non-TTY (redirected to a file) we keep newlines but throttle
        to whole-percent changes so the log isn't flooded."""
        pm = self._PROGRESS_RE.match(line)
        is_progress = bool(pm)
        ts = time.strftime('%H:%M:%S')
        with self._log_lock:
            tty = False
            try:
                tty = sys.stdout.isatty()
            except Exception:
                pass
            if is_progress and tty:
                # Overwrite the current line; pad to clear any longer previous one.
                print(f"\r[{ts}][{tag}] {line}\033[K", end="", flush=True)
                self._log_progress_tag = tag
                return
            if is_progress:
                # Non-TTY: only emit when the integer percent advanced.
                try:
                    pct = int(round(int(pm.group(2)) / max(1, int(pm.group(3))) * 100))
                except Exception:
                    pct = -1
                if pct == self._log_last_pct.get(tag):
                    return
                self._log_last_pct[tag] = pct
            # A normal line: finalise any in-place progress line first.
            if self._log_progress_tag is not None:
                print(flush=True)
                self._log_progress_tag = None
            print(f"[{ts}][{tag}] {line}", flush=True)

    def _note_load_progress(self, engine, line):
        """Track model-load progress from the engine's log stream so the front can
        show a 'loading' task even while the engine's event loop is GIL-blocked and
        unpollable. Best-effort string matching; never raises."""
        try:
            m = self._LOAD_START_RE.search(line)
            if m:
                engine.loading = {"model": m.group(1).strip().split("  ")[0],
                                  "message": "Loading", "step": 0, "total": 0}
                return
            if self._LOAD_DONE_RE.search(line):
                engine.loading = None
                return
            pm = self._PROGRESS_RE.match(line)
            if pm:
                desc = pm.group(1).strip() or "Loading"
                # Only treat known model-load bars as a load (ignore unrelated tqdm,
                # e.g. LoRA training steps which have their own task).
                if engine.loading is None:
                    if not re.search(r'Loading (weights|checkpoint shards|'
                                     r'pipeline components|shards)|Fetching', desc,
                                     re.IGNORECASE):
                        return
                    engine.loading = {"model": "", "message": "", "step": 0, "total": 0}
                step, total = int(pm.group(2)), int(pm.group(3))
                engine.loading.update(
                    message=f"{desc}: {step}/{total}", step=step, total=total)
        except Exception:
            pass

    # -------------------------------------------------------------------- lifecycle
    def _set_primary(self, engines) -> None:
        """The primary engine owns admin/sessions/config. Honour the configured
        engine (server.default_engine) as the primary when it's present; otherwise
        keep the first engine (the build order) as primary."""
        de = (getattr(self.config.server, "default_engine", None) or "").strip().lower()
        if not de or len(engines) < 2:
            return
        match = next((e for e in engines
                      if e.name.lower() == de or (e.backend or "").lower() == de), None)
        if match is None:
            return   # configured engine isn't present — leave the default primary
        for e in engines:
            e.primary = (e is match)
        print(f"[front] primary engine: '{match.name}' (from settings.default_engine)",
              flush=True)

    def start(self) -> None:
        engines = self._build_engines()
        self._set_primary(engines)       # configured engine owns admin/sessions
        self._assign_models(engines)     # set CODERAI_ENGINE_MODELS before spawning
        self._mark_on_demand(engines)
        for engine in engines:
            self.registry.add(engine)
            if engine.parked:
                continue                 # on demand: started by the first request
            self._spawn(engine)
            if engine.remote:
                # Nothing was spawned with an env: the node learns what it owns
                # (and the entries behind it) by a push once it answers.
                self._pending_reload[engine.name] = sorted(engine.assigned_models)
        # The coderai-system worker: cache scan + HF downloads + cache management,
        # off the GPU engines so they never block generation. One instance.
        sysw = Engine(id=900, gpu=None, port=self._alloc_port(), role="system",
                      name="system", backend="none")
        self._system_worker = sysw
        self.registry.add(sysw)
        self._spawn(sysw)
        # The llama.cpp RPC servers THIS machine contributes to the cluster.
        self.rpc_manager = None
        try:
            from codai.cluster.rpc import RpcServerManager, parse_rpc_servers
            ccfg = getattr(self.config, "cluster", None)
            specs = parse_rpc_servers(getattr(ccfg, "rpc_servers", None)) if ccfg else []
            if specs:
                self.rpc_manager = RpcServerManager(
                    specs, binary=getattr(ccfg, "rpc_bin", "") or "",
                    advertise=getattr(ccfg, "advertise_host", "") or "")
                self.rpc_manager.start()
        except Exception as exc:
            print(f"[front] rpc servers not started: {exc}", flush=True)
        # mDNS: announce this install, find the others (codai/cluster/discovery.py).
        self.discovery = None
        self._discovery_sig = None
        self._sync_discovery()
        self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._poll_thread.start()
        # Central thermal supervisor: monitor temps from the front (responsive even
        # when an engine is GIL-blocked) and drive cooperative pause/resume, with a
        # SIGSTOP escalation for an engine that can't honour the pause in time.
        self._thermal_thread = None
        if getattr(self.config.thermal, "supervisor_enabled", True):
            self._thermal_thread = threading.Thread(target=self._thermal_loop,
                                                    daemon=True)
            self._thermal_thread.start()
        atexit.register(self.stop_all)

    # ------------------------------------------------------------ on-demand engines
    def _on_demand_enabled(self) -> bool:
        """server.engine_on_demand, with two overrides from the environment:
        CODERAI_ENGINE_ON_DEMAND=0/1 wins outright, and on a RunPod pod
        (RUNPOD_POD_ID set) the default is OFF. A pod reports ready from its
        front, and a pool sends it work on that word: an engine still parked
        behind a "ready" pod turns its first request into an engine boot,
        which is exactly the cold start the warm pod was rented to avoid. A
        pod is rented for its GPU; the host RAM an idle engine holds is not
        what it is short of."""
        env = (os.environ.get("CODERAI_ENGINE_ON_DEMAND") or "").strip().lower()
        if env:
            return env in ("1", "true", "yes", "on")
        if (os.environ.get("RUNPOD_POD_ID") or "").strip():
            return False
        return bool(getattr(self.config.server, "engine_on_demand", True))

    def _idle_stop_s(self) -> float:
        try:
            return max(0.0, float(getattr(self.config.server,
                                          "engine_idle_stop_s", 300.0) or 0.0))
        except (TypeError, ValueError):
            return 0.0

    def _always_on(self) -> set:
        raw = getattr(self.config.server, "engine_always_on", None) or []
        if isinstance(raw, str):
            raw = raw.split(",")
        return {str(n).strip().lower() for n in raw if str(n).strip()}

    def _preload_keys(self) -> set:
        """Routable ids of the models marked ``load_mode: "load"`` -- the ones an
        engine loads as it starts. An engine owning one must start at boot, or the
        operator's "load this at startup" would silently become "on first use"."""
        if not self.models_path:
            return set()
        try:
            with open(self.models_path) as f:
                data = json.load(f)
        except Exception:
            return set()
        from codai.frontproxy.assignment import _CATEGORIES, _route_key
        out = set()
        for cat in _CATEGORIES:
            for entry in data.get(cat, []) or []:
                if isinstance(entry, dict) and entry.get("load_mode") == "load":
                    k = _route_key(entry)
                    if k:
                        out.add(k)
        return out

    def _mark_on_demand(self, engines) -> None:
        """Decide, before anything is spawned, which engines start now and which
        wait for their first request (server.engine_on_demand).

        Never on demand: the primary (it owns admin, sessions, the broker and the
        RunPod pools, and is the fallback for everything), cluster nodes (nobody
        here spawns them), a single-engine install (the one engine IS the
        primary), and engines listed in server.engine_always_on. An on-demand
        engine owning a model marked to load at startup still starts at boot."""
        local = [e for e in engines if not e.remote]
        if not self._on_demand_enabled() or len(local) < 2:
            return
        always = self._always_on()
        preload = self._preload_keys()
        for e in local:
            if e.primary or getattr(e, "role", "engine") != "engine":
                continue
            if e.name.lower() in always:
                continue
            e.on_demand = True
            owns_preload = sorted(set(e.assigned_models or ()) & preload)
            if owns_preload:
                print(f"[front] engine '{e.name}' is on demand but owns model(s) "
                      f"marked to load at startup ({', '.join(owns_preload)}) — "
                      f"starting it now", flush=True)
                continue
            e.parked = True
            e.healthy = False
            print(f"[front] engine '{e.name}' is on demand — not started until a "
                  f"request or a load needs it (server.engine_on_demand)", flush=True)

    def wake(self, engine: Engine, reason: str = "") -> bool:
        """Start a parked on-demand engine. Returns True when a start was issued.

        Also refreshes the idle clock of an engine that is already up, so an
        engine a request has just been routed to cannot be stopped under it.
        Idempotent and thread-safe; never counts as a crash restart."""
        engine.last_used = time.monotonic()
        if engine.remote or not engine.parked:
            return False
        with self._restart_lock:
            if not engine.parked or self._stopped.is_set():
                return False
            if engine.id in self._quarantined:
                return False          # crash-looped: only a manual restart revives it
            if not _port_is_free(engine.port):
                print(f"[front] engine '{engine.name}': port {engine.port} is in use "
                      f"by another process — starting it anyway; it will fail to "
                      f"bind if the port stays taken", flush=True)
            print(f"[front] starting on-demand engine '{engine.name}'"
                  + (f" ({reason})" if reason else ""), flush=True)
            # A deliberate start is not a respawn: it must not count towards the
            # crash-loop breaker.
            self._restart_times.pop(engine.id, None)
            self._spawn(engine)
        return True

    def _engine_ready(self, engine) -> None:
        cb = self.on_engine_ready
        if cb is None:
            return
        try:
            cb(engine)
        except Exception as exc:
            print(f"[front] engine '{engine.name}' start hook failed: {exc}",
                  flush=True)

    def is_quarantined(self, engine) -> bool:
        return engine.id in self._quarantined

    @staticmethod
    def _active_tasks(engine) -> bool:
        for t in (getattr(engine, "tasks", None) or []):
            if isinstance(t, dict) and t.get("status") in ("running", "queued", "paused"):
                return True
        return False

    def _engine_busy(self, engine) -> bool:
        """Anything that makes stopping this engine unsafe or wasteful. Errs on
        the side of busy: an engine whose last poll failed is treated as busy,
        because a GIL-blocked load answers no poll."""
        try:
            stale_after = max(10.0, 3.0 * float(self.config.server.proxy_status_timeout))
        except Exception:
            stale_after = 12.0
        poll_stale = (time.monotonic() - float(getattr(engine, "last_ok", 0.0) or 0.0)
                      > stale_after)
        return bool(
            not engine.healthy
            or poll_stale
            or int(getattr(engine, "inflight", 0) or 0) > 0
            or engine.loaded_models
            or int(getattr(engine, "services", 0) or 0) > 0
            or getattr(engine, "loading", None)
            or self._active_tasks(engine)
            or engine.draining
            or getattr(engine, "therm_paused", False)
            or getattr(engine, "therm_sigstopped", False)
            or engine.name in self._pending_reload)

    def _maybe_idle_stop(self, engine) -> bool:
        """Stop an on-demand engine that has held nothing for engine_idle_stop_s.
        Returns True when it was stopped."""
        if not engine.on_demand or engine.parked or engine.remote:
            return False
        limit = self._idle_stop_s()
        if limit <= 0 or not self._on_demand_enabled():
            return False
        now = time.monotonic()
        if self._engine_busy(engine):
            engine.last_used = now
            return False
        if now - float(getattr(engine, "last_used", now) or now) < limit:
            return False
        return self._park(engine, f"idle for {limit:.0f}s with no model loaded")

    def _park(self, engine, reason: str) -> bool:
        """Stop an engine on purpose. It is marked parked BEFORE it is signalled,
        under the in-flight lock, so the poll loop never reads its exit as a crash
        and a request that slipped in first keeps it running."""
        with self._restart_lock:
            if engine.parked or self._stopped.is_set():
                return False
            with engine._inflight_lock:
                if engine.inflight > 0:
                    return False
                engine.parked = True
            proc = engine.proc
            if proc is not None:
                try:
                    proc._coderai_idle_stop = True     # read by _pump_logs
                except Exception:
                    pass
            print(f"[front] stopping on-demand engine '{engine.name}' ({reason}); "
                  f"it starts again on the next request", flush=True)
            self.registry.update_state(engine.id, healthy=False, loaded_models=[],
                                       loaded_info=[], tasks=[], cooling=None)
            engine.vram = None
            engine.loading = None
            engine.booting = False
            engine.services = 0
            self._health.pop(engine.id, None)
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                # Long enough for the engine's atexit hooks to stop any server
                # subprocess it still owns (normally none: see _engine_busy).
                try:
                    proc.wait(timeout=30)
                except Exception:
                    pass
                if proc.poll() is None:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    try:
                        proc.wait(timeout=3)
                    except Exception:
                        pass
            self._reap_spawned(engine)
        return True

    @staticmethod
    def _reap_spawned(engine) -> None:
        """Stop any engine server the stopped process left behind (a detached
        Strata is not its child and outlives a kill): codai.models.spawned."""
        if getattr(engine, "remote", False):
            return
        try:
            from codai.models import spawned
            spawned.reap(str(engine.name))
        except Exception as exc:
            print(f"[front] reaping {engine.name}'s engine servers failed: {exc}", flush=True)

    def _push_assignment_if_changed(self, client) -> None:
        """When models.json changes (admin add/remove model), re-compute the
        per-engine assignment and push it live to every engine + the front's
        router, so /v1/models and routing reflect the change without a restart."""
        if not self.models_path:
            return
        # The coderai-system worker isn't an inference engine — exclude it from
        # assignment (it owns no models), but still queue it a reload so it re-reads
        # models.json (its cache view reflects admin add/remove).
        real = [e for e in self.registry.all()
                if getattr(e, "role", "engine") != "system"]
        try:
            mtime = os.path.getmtime(self.models_path)
        except OSError:
            return
        if mtime == self._assign_mtime:
            return
        self._assign_mtime = mtime
        assignment = {}
        if len(real) >= 2:
            try:
                from codai.frontproxy.assignment import compute_assignment
                default_engine = getattr(self.config.server, "default_engine", None)
                ds4 = getattr(self.config, "ds4", None)
                colibri = getattr(self.config, "colibri", None)
                k3 = getattr(self.config, "k3", None)
                kt = getattr(self.config, "ktransformers", None)
                vllm = getattr(self.config, "vllm", None)
                llamasrv = getattr(self.config, "llamasrv", None)
                llamampere = getattr(self.config, "llamampere", None)
                assignment = compute_assignment(real, self.models_path,
                                                default_engine, ds4, colibri, k3, kt,
                                                vllm, llamasrv, llamampere)
            except Exception as exc:
                print(f"[front] live reassignment skipped: {exc}", flush=True)
                assignment = {}
            for e in real:
                e.assigned_models = set(assignment.get(e.name, []))
                if not e.remote:
                    # What the engine reads at its NEXT start -- an on-demand
                    # engine is started long after boot, and must not come up
                    # owning the boot-time list.
                    e.env["CODERAI_ENGINE_MODELS"] = json.dumps(
                        assignment.get(e.name, []))
        # Queue a reload to EVERY worker (engines + system) so they re-read
        # models.json. Pushing to a mid-generation engine would block on its GIL, so
        # _flush_pending_reloads() delivers each once that worker is idle.
        for e in self.registry.all():
            self._pending_reload[e.name] = assignment.get(e.name, [])
        print(f"[front] models.json changed — reload queued for "
              f"{', '.join(e.name for e in self.registry.all())}", flush=True)
        self._flush_pending_reloads(client)

    def _flush_pending_reloads(self, client) -> None:
        """Deliver any queued reload-config pushes to engines that are now idle.
        Busy engines (inflight > 0) are left queued for a later poll iteration."""
        if not self._pending_reload:
            return
        now = time.time()
        for e in self.registry.all():
            if e.name not in self._pending_reload:
                continue
            if e.parked:
                # Nothing to push to: it reads models.json and its assignment
                # (CODERAI_ENGINE_MODELS, kept current above) when it starts.
                self._pending_reload.pop(e.name, None)
                continue
            if getattr(e, "inflight", 0) > 0:
                continue   # still generating — keep it queued
            if e.remote and (not e.healthy or self._reload_retry_at.get(e.name, 0) > now):
                continue   # a node that is down is retried when it answers again
            owned = self._pending_reload.pop(e.name)
            try:
                if e.remote:
                    self._push_node_reload(e, owned)
                else:
                    client.post(e.url + "/internal/reload-config", json={"assigned": owned})
                print(f"[front] reload-config pushed to idle engine '{e.name}' "
                      f"({len(owned)} models)", flush=True)
            except Exception as exc:
                # Push failed (engine may have gone busy/unhealthy mid-call); requeue.
                self._pending_reload[e.name] = owned
                if e.remote:
                    self._reload_retry_at[e.name] = now + 30.0
                print(f"[front] reload-config push to '{e.name}' failed: {exc}; requeued",
                      flush=True)

    # ------------------------------------------------------------- thermal monitor
    def _thermal_settings(self):
        """Build ThermalSettings from the live config.thermal (same thresholds the
        engines would use), so the front and engines agree on what 'hot' means."""
        from codai.models.thermal import ThermalSettings
        tc = self.config.thermal
        return ThermalSettings(
            cpu_enabled=tc.cpu_enabled, gpu_enabled=tc.gpu_enabled,
            cpu_high=tc.cpu_high, cpu_resume=tc.cpu_resume,
            gpu_high=tc.gpu_high, gpu_resume=tc.gpu_resume,
            gpu_overrides=getattr(tc, "gpu_overrides", None),
            poll_seconds=tc.poll_seconds)

    @staticmethod
    def _engine_cards(engine, all_cards) -> list:
        """The physical cards this engine owns, by its CODERAI_ENGINE_GPUS selectors
        — the same matching rule the engine's own thermal check uses. No scope
        (single-engine / legacy) → it owns every card."""
        raw = (engine.env or {}).get("CODERAI_ENGINE_GPUS", "") or ""
        sels = {s.strip() for s in raw.split(",") if s.strip()}
        if not sels:
            return list(all_cards)
        return [c for c in all_cards
                if c.get("vendor") in sels or (c.get("uuid") and c["uuid"] in sels)]

    def _thermal_signal(self, engine, sig) -> None:
        """Freeze/resume this engine's heavy native compute WITHOUT freezing its
        Python HTTP server, so it can still ack pause/resume and report health.

        The old behaviour SIGSTOP-ed the whole process group (``os.killpg``), which
        froze the engine's own process too — for a subprocess backend (colibri/ds4/
        whisper-server) that left the front unable to talk to it, causing the resume
        message to fail and a SIGSTOP/SIGCONT thrash. Instead, signal the engine's
        native compute CHILDREN (everything in the group except the engine's own PID);
        that stops the CPU/GPU heat source while the parent stays responsive. When
        there are no such children (an in-process torch engine), fall back to killpg
        so those still stop."""
        proc = getattr(engine, "proc", None)
        if proc is None:
            return
        try:
            pgid = os.getpgid(proc.pid)
        except Exception:
            try:
                proc.send_signal(sig)
            except Exception:
                pass
            return
        # Children = group members other than the engine's own process.
        children = []
        try:
            for name in os.listdir("/proc"):
                if not name.isdigit():
                    continue
                cpid = int(name)
                if cpid == proc.pid:
                    continue
                try:
                    if os.getpgid(cpid) == pgid:
                        children.append(cpid)
                except Exception:
                    continue
        except Exception:
            children = []
        if children:
            for cpid in children:
                try:
                    os.kill(cpid, sig)
                except Exception:
                    pass
            return
        # No child compute process (in-process engine): stop the whole group.
        try:
            os.killpg(pgid, sig)
        except Exception:
            try:
                proc.send_signal(sig)
            except Exception:
                pass

    def _thermal_signal_group(self, engine, sig) -> None:
        """Signal the engine's WHOLE process group (legacy behaviour) — used by
        shutdown/restart where we do want to reach every child in one shot."""
        proc = engine.proc
        if proc is None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except Exception:
            try:
                proc.send_signal(sig)
            except Exception:
                pass

    def _thermal_post(self, client, engine, action: str, reason: str) -> bool:
        try:
            client.post(engine.url + f"/internal/thermal-{action}",
                        json={"reason": reason})
            return True
        except Exception:
            return False

    @staticmethod
    def _thermal_reason(gtemp, cpu_t, settings) -> str:
        bits = []
        if gtemp is not None and gtemp >= settings.gpu_high:
            bits.append(f"GPU {gtemp:.0f}°C")
        if cpu_t is not None and cpu_t >= settings.cpu_high:
            bits.append(f"CPU {cpu_t:.0f}°C")
        return ", ".join(bits) or "hot"

    def _thermal_resume_if_frozen(self, engine) -> None:
        """Wake an engine we SIGSTOPped — used before a shutdown/restart so the
        normal SIGTERM path works (a stopped process ignores SIGTERM until SIGCONT)."""
        if getattr(engine, "therm_sigstopped", False):
            self._thermal_signal(engine, signal.SIGCONT)
            engine.therm_sigstopped = False

    def _thermal_apply(self, client, engine, settings, want_pause: bool,
                       want_resume_ok: bool, gtemp, cpu_t, escalate_n: int) -> None:
        """Drive one engine's pause/resume state with hysteresis (pause at *_high,
        resume only once back at/below *_resume), escalating to SIGSTOP if a paused
        engine keeps generating (stuck in a native call it can't interrupt)."""
        if not engine.therm_paused:
            if not want_pause:
                return
            # idle -> paused: ask the engine to stop cooperatively.
            engine.therm_paused = True
            engine.therm_stop_checks = 0
            engine.therm_sigstopped = False
            reason = self._thermal_reason(gtemp, cpu_t, settings)
            engine.cooling = {"gpu": gtemp, "cpu": cpu_t,
                              "message": f"thermal pause: {reason}"}
            ok = self._thermal_post(client, engine, "pause", reason)
            print(f"[front] thermal: pausing engine '{engine.name}' ({reason})"
                  f"{'' if ok else ' [pause msg failed — will escalate if busy]'}",
                  flush=True)
            return

        # Already paused.
        if want_resume_ok:
            if engine.therm_sigstopped:
                self._thermal_signal(engine, signal.SIGCONT)
                engine.therm_sigstopped = False
                print(f"[front] thermal: SIGCONT engine '{engine.name}' (cooled)",
                      flush=True)
            ok = self._thermal_post(client, engine, "resume", "")
            if ok:
                engine.therm_paused = False
                engine.therm_stop_checks = 0
                engine.cooling = None
                print(f"[front] thermal: resuming engine '{engine.name}' "
                      f"(GPU {self._fmt_t(gtemp)} CPU {self._fmt_t(cpu_t)})", flush=True)
            else:
                print(f"[front] thermal: resume msg to '{engine.name}' failed — "
                      f"will retry next check", flush=True)
            return

        # Still hot and still paused.
        if engine.therm_sigstopped:
            return   # already frozen; just wait for cooldown
        if int(getattr(engine, "inflight", 0) or 0) <= 0:
            engine.therm_stop_checks = 0   # cooperatively idle — the pause worked
            return
        # Engine is still running work after we asked it to pause: it's stuck in a
        # native call. Count consecutive busy checks, then freeze it at the OS level.
        engine.therm_stop_checks += 1
        if engine.therm_stop_checks >= max(1, escalate_n):
            self._thermal_signal(engine, signal.SIGSTOP)
            engine.therm_sigstopped = True
            engine.cooling = {"gpu": gtemp, "cpu": cpu_t,
                              "message": "thermal pause (SIGSTOP — engine was busy)"}
            print(f"[front] thermal: engine '{engine.name}' ignored pause for "
                  f"{engine.therm_stop_checks} checks (inflight={engine.inflight}) "
                  f"— SIGSTOP", flush=True)

    @staticmethod
    def _fmt_t(t) -> str:
        return f"{t:.0f}°C" if isinstance(t, (int, float)) else "n/a"

    def _thermal_loop(self) -> None:
        from codai.frontproxy.gpu_detect import gpu_stats
        from codai.models import thermal as _thermal
        _auth = ({"x-coderai-internal": self.internal_token}
                 if self.internal_token else {})
        client = httpx.Client(timeout=self.config.server.proxy_status_timeout,
                              headers=_auth)
        try:
            while not self._stopped.is_set():
                settings = self._thermal_settings()
                period = max(2.0, settings.poll_seconds)
                if not (settings.cpu_enabled or settings.gpu_enabled):
                    self._stopped.wait(period)
                    continue
                try:
                    try:
                        cards = gpu_stats()
                    except Exception:
                        cards = []
                    cpu_t = _thermal.read_cpu_temp() if settings.cpu_enabled else None
                    cpu_hot = (cpu_t is not None and cpu_t >= settings.cpu_high)
                    cpu_warm = (cpu_t is not None and cpu_t > settings.cpu_resume)
                    escalate_n = int(getattr(self.config.thermal,
                                             "stop_escalate_checks", 3) or 3)
                    for engine in self.registry.all():
                        if getattr(engine, "role", "engine") == "system":
                            continue   # the cache/downloads worker isn't on the GPU
                        if engine.remote:
                            continue   # the node's own front watches its cards
                        if engine.parked:
                            continue   # not running: nothing to pause
                        ecards = (self._engine_cards(engine, cards)
                                  if settings.gpu_enabled else [])
                        gpu_hot = gpu_warm = False
                        temps = []
                        for c in ecards:
                            t = c.get("temp")
                            if t is None:
                                continue
                            # Broken-sensor guard: no real GPU reports ≥150°C
                            # (observed: amdgpu SMU stuck at a constant 511°C =
                            # 0x1FF invalid-ADC after a GPU reset). Believing it
                            # would SIGSTOP-freeze the engine forever on a
                            # healthy card — ignore the reading instead.
                            if t >= 150:
                                if not getattr(self, "_warned_bad_sensor", False):
                                    self._warned_bad_sensor = True
                                    print(f"[front] thermal: IGNORING impossible "
                                          f"GPU temp {t:.0f}°C from "
                                          f"'{c.get('name') or c.get('vendor')}' — "
                                          f"broken/stuck sensor; power-cycle to "
                                          f"restore it. Thermal protection for "
                                          f"that card is disabled until it reads "
                                          f"sane values.", flush=True)
                                continue
                            temps.append(t)
                            high, resume = settings.gpu_thresholds(c.get("vendor"))
                            if t >= high:
                                gpu_hot = True
                            if t > resume:
                                gpu_warm = True
                        engine.therm_temp = max(temps) if temps else None
                        # CPU is shared hardware: when it's over the limit, EVERY engine
                        # pauses (a hot CPU is a global event). What matters is that the
                        # engine actually heating it (colibri, dense/attention on CPU)
                        # honours the pause — handled by the targeted SIGSTOP below and
                        # colibri's cooperative PAUSE frame — so the CPU cools and all
                        # engines resume together.
                        want_pause = (settings.gpu_enabled and gpu_hot) or cpu_hot
                        want_resume_ok = (not (settings.gpu_enabled and gpu_warm)
                                          and not cpu_warm)
                        self._thermal_apply(client, engine, settings, want_pause,
                                            want_resume_ok, engine.therm_temp, cpu_t,
                                            escalate_n)
                except Exception as exc:
                    if self.debug:
                        print(f"[front] thermal monitor error: {exc}", flush=True)
                self._stopped.wait(period)
        finally:
            client.close()

    def _poll_loop(self) -> None:
        _auth = ({"x-coderai-internal": self.internal_token}
                 if self.internal_token else {})
        client = httpx.Client(timeout=self.config.server.proxy_status_timeout,
                              headers=_auth)
        try:
            self._assign_mtime = (os.path.getmtime(self.models_path)
                                  if self.models_path else 0.0)
        except OSError:
            self._assign_mtime = 0.0
        while not self._stopped.is_set():
            try:
                self._sync_cluster_nodes()
            except Exception as exc:
                if self.debug:
                    print(f"[front] cluster node sync error: {exc}", flush=True)
            try:
                self._sync_discovery()
            except Exception as exc:
                print(f"[front] discovery sync error: {exc}", flush=True)
            disc = getattr(self, "discovery", None)
            if disc is not None and disc.started_at:
                # Re-announce when what this machine offers changes (an engine
                # came up with new capabilities), so heads see the right set.
                caps = tuple(self._local_capabilities())
                if caps != getattr(self, "_announced_caps", None):
                    self._announced_caps = caps
                    disc.refresh()
            self._push_assignment_if_changed(client)
            self._flush_pending_reloads(client)   # deliver queued reloads to idle engines
            for engine in self.registry.all():
                if engine.remote:
                    self._poll_remote(engine)
                    continue
                # A quarantined engine (repeated crash-loop; e.g. GPU off-bus) stays
                # down until a manual restart_engine() revives it — don't poll/respawn.
                if engine.id in self._quarantined:
                    continue
                # A parked on-demand engine is stopped on purpose: not polled (a
                # poll would only fail) and never respawned from here.
                if engine.parked:
                    continue
                # Respawn engines whose process has exited.
                if engine.proc is not None and engine.proc.poll() is not None:
                    self._maybe_restart(engine)
                    continue
                healthy = False
                try:
                    # When this poll STARTED: the state it returns was taken
                    # after this instant (the swap gate compares it with when
                    # the new owner was seen loaded).
                    _polled_at = time.monotonic()
                    r = client.get(engine.url + "/internal/engine-state")
                    if r.status_code == 200:
                        d = r.json()
                        healthy = True
                        _was_booting = bool(engine.booting)
                        loaded = d.get("loaded_models") or []
                        # Cooling indicator: the FRONT's thermal supervisor owns the
                        # pause state (it's what pauses ALL engines on a global CPU
                        # cooldown). The engine only self-reports cooling while it's
                        # sitting in its OWN wait_until_safe loop (i.e. it has an
                        # in-flight request). An engine the front paused while idle
                        # reports cooling=None — so blindly taking the engine's report
                        # here would ERASE the front's pause indicator and the Tasks
                        # page would show that engine as running mid-cooldown. While
                        # the front holds this engine paused, keep the front's
                        # indicator (sentinel False = don't touch); only let the
                        # engine's self-report through once the front isn't pausing it.
                        _cooling = (False if getattr(engine, "therm_paused", False)
                                    else d.get("cooling"))
                        self.registry.update_state(
                            engine.id, healthy=True,
                            loaded_models=loaded,
                            loaded_info=d.get("loaded_info") or [],
                            vram=d.get("vram"),
                            tasks=d.get("tasks") or [],
                            cooling=_cooling,
                            leaving_models=d.get("leaving_models") or [],
                            state_polled_at=_polled_at,
                        )
                        # First answer since this process was spawned: hand it
                        # what it must know before taking requests (runtime model
                        # registrations an earlier process -- or a sibling --
                        # was taught), THEN let waiting requests through: the
                        # front holds them while `booting` is set.
                        try:
                            engine.services = int(d.get("services") or 0)
                        except (TypeError, ValueError):
                            engine.services = 0
                        if _was_booting:
                            self._engine_ready(engine)
                        engine.booting = False
                        # Backstop: the engine answered, so it's no longer GIL-blocked
                        # loading. Clear the log-parsed loading state (the real task,
                        # if any, now comes through the poll).
                        if engine.loading is not None:
                            engine.loading = None
                    else:
                        self.registry.update_state(engine.id, healthy=False)
                except Exception:
                    # Connection refused / timeout. If the process is ALIVE it's
                    # almost certainly just GIL-busy generating (the engine-state
                    # handler couldn't answer in time), NOT dead — keep its
                    # last-known state so a busy engine doesn't flap to "not
                    # responding" and drop out of the UI/routing mid-generation.
                    # True death is caught by the process-exit check above
                    # (_maybe_restart); only downgrade when the process is gone.
                    if not engine.is_alive():
                        self.registry.update_state(engine.id, healthy=False)
                    else:
                        healthy = self._health.get(engine.id, True)
                # --debug-engine: report health transitions (ready / lost).
                if self.debug and self._health.get(engine.id) != healthy:
                    self._health[engine.id] = healthy
                    print(f"[front] engine '{engine.name}' "
                          f"{'ready' if healthy else 'not responding'}", flush=True)
                try:
                    self._maybe_idle_stop(engine)
                except Exception as exc:
                    print(f"[front] idle stop of '{engine.name}' skipped: {exc}",
                          flush=True)
            self._stopped.wait(self.config.server.proxy_status_timeout)
        client.close()

    def _discovery_wanted(self):
        """(signature, kwargs) of the discovery the config asks for, or (None, None)."""
        ccfg = getattr(self.config, "cluster", None)
        if ccfg is None or not getattr(ccfg, "discovery", False):
            return None, None
        srv = self.config.server
        kw = dict(name=(getattr(ccfg, "node_name", "") or "").strip(),
                  port=int(getattr(srv, "port", 8776) or 8776),
                  token=getattr(ccfg, "token", "") or "",
                  advertise_host=getattr(ccfg, "advertise_host", "") or "",
                  scheme="https" if getattr(srv, "https", False) else "http",
                  serve=bool(getattr(ccfg, "serve", True)))
        return tuple(sorted(kw.items())), kw

    def _sync_discovery(self) -> None:
        """Start, restart or stop discovery to match the (live-refreshed) config."""
        sig, kw = self._discovery_wanted()
        if sig == self._discovery_sig:
            return
        if self.discovery is not None:
            try:
                self.discovery.stop()
            except Exception:
                pass
            self.discovery = None
        self._discovery_sig = sig
        if kw is None:
            return
        try:
            from codai.cluster.discovery import Discovery
            from codai import __version__
            self.discovery = Discovery(version=__version__,
                                       capabilities=self._local_capabilities, **kw)
            if not self.discovery.start():
                self.discovery.stop()
                # keep the object: its .error tells the Cluster page why
        except Exception as exc:
            print(f"[front] discovery not started: {exc}", flush=True)

    def _local_capabilities(self) -> list:
        """Union of the local engines' capabilities (what we announce on mDNS)."""
        caps = set()
        for e in self.registry.all():
            if not e.remote and getattr(e, "role", "engine") == "engine":
                caps |= set(e.capabilities or ())
        return sorted(caps)

    def _poll_remote(self, engine: Engine) -> None:
        """One state poll of a cluster node. Its front answers from its own
        registry, so this is cheap and never waits on a busy GPU engine there.

        Recovery: a node that comes back after being unreachable has very
        likely restarted, and the model entries this head pushed live only in
        its memory — so its assignment is queued for a fresh push, and the
        models it was assigned load again there without anyone clicking."""
        healthy = False
        was_healthy = bool(engine.healthy)
        try:
            r = engine.http_sync.get(engine.url + engine.state_path)
            if r.status_code == 200:
                d = r.json()
                healthy = bool(d.get("healthy", True))
                self.registry.update_state(
                    engine.id, healthy=healthy,
                    loaded_models=d.get("loaded_models") or [],
                    loaded_info=d.get("loaded_info") or [],
                    vram=d.get("vram"), tasks=d.get("tasks") or [],
                    cooling=d.get("cooling"),
                    capabilities=d.get("capabilities"),
                    node_engines=d.get("engines"),
                    rpc_servers=d.get("rpc_servers"),
                    last_error="" if healthy else "node reports no healthy engine")
            elif r.status_code in (401, 403):
                self.registry.update_state(engine.id, healthy=False,
                                           last_error=f"{r.status_code}: the node refused "
                                           "the token (create one on its Tokens page)")
            elif r.status_code == 404:
                self.registry.update_state(engine.id, healthy=False,
                                           last_error="404: not a coderai front, or "
                                           "cluster.serve is off there")
            else:
                self.registry.update_state(engine.id, healthy=False,
                                           last_error=f"HTTP {r.status_code}")
        except Exception as exc:
            self.registry.update_state(engine.id, healthy=False,
                                       last_error=str(exc)[:200])
        if healthy and not was_healthy and self._health.get(engine.id) is False:
            owned = sorted(engine.assigned_models)
            if owned:
                self._pending_reload[engine.name] = owned
                self._node_recoveries = getattr(self, "_node_recoveries", 0) + 1
                print(f"[front] node '{engine.name}' is back — re-pushing its "
                      f"{len(owned)} assigned model(s)", flush=True)
        if self._health.get(engine.id) != healthy:
            self._health[engine.id] = healthy
            if self.debug or not healthy:
                print(f"[front] node '{engine.name}' "
                      f"{'reachable' if healthy else 'not responding: ' + engine.last_error}",
                      flush=True)

    def _maybe_restart(self, engine: Engine) -> None:
        with self._restart_lock:
            if self._stopped.is_set():
                return
            if engine.id in self._quarantined:
                return
            if engine.parked:
                return        # stopped on purpose (idle): not a crash
            code = engine.proc.poll() if engine.proc else None
            tail = " | ".join(list(self._logs.get(engine.id, []))[-3:])
            # Circuit breaker: a GPU that has fallen off the bus (e.g. the Polaris
            # secondary-bus-reset bug) makes its engine exit on every launch. Without
            # a breaker the supervisor respawns it ~1/s forever — hammering a dead
            # card and flooding the log. Quarantine after `crashloop_max` exits within
            # `crashloop_window` seconds; a manual restart_engine() clears it.
            now = time.time()
            window = float(getattr(self.config.server, "engine_crashloop_window", 120.0) or 0.0)
            maxn = int(getattr(self.config.server, "engine_crashloop_max", 5) or 0)
            hist = self._restart_times.setdefault(engine.id, [])
            if window > 0:
                hist[:] = [t for t in hist if now - t < window]
            hist.append(now)
            if maxn > 0 and len(hist) >= maxn:
                self._quarantined.add(engine.id)
                engine.booting = False      # nothing is starting: nobody may wait on it
                self.registry.update_state(engine.id, healthy=False)
                print(f"[front] engine#{engine.id} ({engine.name}) exited {len(hist)}x "
                      f"in {window:.0f}s (code {code}) — QUARANTINED, not respawning. "
                      f"GPU likely lost (reset/off-bus); reboot or manual restart "
                      f"needed. {tail}", flush=True)
                return
            print(f"[front] engine#{engine.id} exited (code {code}); respawning "
                  f"({len(hist)}/{maxn} in {window:.0f}s). {tail}", flush=True)
            self.registry.update_state(engine.id, healthy=False)
            time.sleep(1.0)   # avoid a tight crash loop
            self._spawn(engine)

    def restart_engine(self, engine_id: int, drain_grace: Optional[float] = None) -> bool:
        _e = self.registry.get(engine_id)
        if _e is not None and _e.remote:
            return False      # a node is restarted from its own admin page
        """Forcibly kill and respawn one engine (e.g. it's stuck in a loop).

        Before killing, mark the engine ``draining`` so the router stops sending it
        NEW requests, and wait up to ``drain_grace`` seconds for in-flight (streaming)
        requests to finish — so a config-triggered bounce doesn't sever active SSE
        streams mid-response. After the grace window any stragglers are dropped.

        Holds the restart lock so the poll loop's own respawn can't double-spawn."""
        engine = self.registry.get(engine_id)
        if engine is None:
            return False
        if drain_grace is None:
            drain_grace = float(getattr(self.config.server,
                                        "engine_restart_drain_grace", 30.0) or 0.0)
        with self._restart_lock:
            # A manual restart is an explicit "try again" — clear any crash-loop
            # quarantine and history so the engine is respawned below (e.g. after the
            # GPU has been power-cycled / recovered).
            self._quarantined.discard(engine_id)
            self._restart_times.pop(engine_id, None)
            # If we'd thermally frozen it, wake it so it can drain in-flight work and
            # honour SIGTERM (a stopped process ignores both until continued).
            self._thermal_resume_if_frozen(engine)
            engine.therm_paused = False
            proc = engine.proc
            if proc is not None and proc.poll() is None and drain_grace > 0:
                engine.draining = True
                self.registry.update_state(engine_id, healthy=False)
                deadline = time.time() + drain_grace
                waited = False
                # A leaked in-flight entry would make this wait the whole grace
                # period for a request that finished long ago, so clear the stale
                # ones before believing the count. The ceiling comes from config
                # (0 = never reap) and is far above any real request.
                try:
                    _ttl = float(getattr(self.config.server,
                                         "inflight_max_age_s", 3600.0) or 0.0)
                    if _ttl > 0:
                        engine.reap_stale_requests(_ttl)
                except Exception:
                    pass
                while engine.inflight > 0 and time.time() < deadline \
                        and not self._stopped.is_set():
                    if not waited:
                        print(f"[front] draining engine#{engine_id} ({engine.name}): "
                              f"waiting for {engine.inflight} in-flight request(s) "
                              f"(up to {drain_grace:.0f}s)", flush=True)
                        waited = True
                    time.sleep(0.25)
                if engine.inflight > 0:
                    print(f"[front] drain grace elapsed; bouncing engine#{engine_id} "
                          f"with {engine.inflight} request(s) still in flight",
                          flush=True)
                elif waited:
                    print(f"[front] engine#{engine_id} drained cleanly", flush=True)
            try:
                proc = engine.proc
                if proc is not None and proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=8)
                    except Exception:
                        pass
                    if proc.poll() is None:
                        try:
                            proc.kill()
                            proc.wait(timeout=3)
                        except Exception:
                            pass
                self.registry.update_state(engine_id, healthy=False)
                self._reap_spawned(engine)
                print(f"[front] restarting engine#{engine_id} ({engine.name}) on request",
                      flush=True)
                self._spawn(engine)
            finally:
                engine.draining = False
        return True

    def wait_ready(self, timeout: float = 1800.0) -> bool:
        """Block until at least the primary engine answers (best effort)."""
        deadline = time.time() + timeout
        while time.time() < deadline and not self._stopped.is_set():
            prim = self.registry.primary()
            if prim and prim.healthy:
                return True
            time.sleep(1.0)
        return bool(self.registry.primary())

    def stop_all(self, grace: float = 8.0) -> None:
        """Stop every engine, escalating to SIGKILL of the engine's whole process
        group if it doesn't exit within ``grace`` seconds — so a stuck (e.g.
        mid-CUDA) engine, and any children it spawned (whisper-server, ds4), are
        guaranteed dead. Idempotent and safe to call from a signal handler."""
        self._stopped.set()
        try:
            if getattr(self, "rpc_manager", None) is not None:
                self.rpc_manager.stop()
        except Exception:
            pass
        try:
            if getattr(self, "discovery", None) is not None:
                self.discovery.stop()
        except Exception:
            pass

        def _signal_group(proc, sig):
            # Engines are started in their own session (setsid), so killing the
            # process group reaps the engine + its grandchildren in one shot.
            try:
                os.killpg(os.getpgid(proc.pid), sig)
            except Exception:
                try:
                    proc.send_signal(sig)
                except Exception:
                    pass

        # Wake any thermally-frozen engine first: a SIGSTOPped process ignores
        # SIGTERM until it's continued, so without this the polite phase below would
        # do nothing and we'd wait out the full grace before SIGKILL.
        for e in self.registry.all():
            self._thermal_resume_if_frozen(e)
        procs = [(e, e.proc) for e in self.registry.all()
                 if e.proc is not None and e.proc.poll() is None]
        # Phase 1: polite SIGTERM to each group.
        for _engine, proc in procs:
            _signal_group(proc, signal.SIGTERM)
        # Phase 2: wait up to `grace`, then SIGKILL whatever is still alive.
        deadline = time.time() + grace
        for _engine, proc in procs:
            remaining = max(0.0, deadline - time.time())
            try:
                proc.wait(timeout=remaining)
            except Exception:
                pass
        for _engine, proc in procs:
            if proc.poll() is None:
                _signal_group(proc, signal.SIGKILL)
                try:
                    proc.wait(timeout=3)
                except Exception:
                    pass
        self._reap_orphan_workers()
        print("[front] all engines stopped", flush=True)

    def _reap_orphan_workers(self) -> None:
        """SIGKILL any lingering download_worker processes — including orphans
        (``ppid=1``) left by an earlier instance that crashed or was killed before
        the parent-death signal could reap them. They hold huggingface_hub's
        per-blob file lock, so leaving them alive makes the next re-download deadlock
        at 0%. Scans /proc by cmdline so it catches workers this front never
        spawned. POSIX-only; a no-op (and harmless) elsewhere."""
        proc_root = "/proc"
        if not os.path.isdir(proc_root):
            return
        my_pid = os.getpid()
        killed = 0
        for entry in os.listdir(proc_root):
            if not entry.isdigit():
                continue
            pid = int(entry)
            if pid == my_pid:
                continue
            try:
                with open(os.path.join(proc_root, entry, "cmdline"), "rb") as fh:
                    cmdline = fh.read().replace(b"\x00", b" ").decode("utf-8", "replace")
            except Exception:
                continue
            if "codai.admin.download_worker" not in cmdline:
                continue
            try:
                os.kill(pid, signal.SIGKILL)
                killed += 1
            except Exception:
                pass
        if killed:
            print(f"[front] reaped {killed} orphaned download worker(s)", flush=True)
