# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""The front: a thin, always-responsive reverse proxy in front of the engines.

It imports no torch/transformers/diffusers, so its event loop is never blocked by
model work. It streams requests/responses (incl. SSE) to the engine chosen by
:mod:`codai.frontproxy.router`, and serves an aggregated, cached status so the web
UI stays live even while an engine is busy loading a model.
"""

import asyncio
import json
import re
import sys
import time
from typing import Optional

import httpx

#: Floor and ceiling for how many requests the front may have in flight to one
#: engine. The floor is well above httpx's default of 100, which was the
#: binding limit on a campaign nobody could see; the ceiling is here so a
#: mistyped config cannot ask for a file descriptor per page of a million-page
#: corpus.
_FWD_MIN, _FWD_MAX = 256, 32768


def _forward_ceiling(config) -> int:
    """How many concurrent forwards this install is configured for.

    From the OCR page ceiling, because that is the one knob that says how many
    remote calls may be outstanding at once, plus a quarter again for
    everything else the front proxies while they are. Falls back to the floor
    rather than to httpx's default: an unreadable config must not silently
    reinstate the limit this exists to remove.
    """
    want = 0
    try:
        want = int(getattr(getattr(config, "ocr", None), "max_concurrency", 0) or 0)
    except Exception:
        want = 0
    if want <= 0:
        return _FWD_MIN
    return max(_FWD_MIN, min(_FWD_MAX, want + max(64, want // 4)))
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

#: /v1 paths that must answer WITHOUT credentials. Readiness probes first: a
#: probe behind auth is read as "backend down" by every health checker, and
#: surya-ocr's vLLM client probes {service_url}/health. The progress endpoints
#: are polled by the browser mid-generation and carry no secrets.
_API_AUTH_EXEMPT = {
    "/v1/health",
    "/v1/images/progress",
    "/v1/video/progress",
    "/v1/audio/progress",
    "/v1/loras/progress",
}
#: The Anthropic Messages endpoints (codai/frontproxy/anthropic_routes.py): they
#: take the key as x-api-key too, and answer a refusal in Anthropic's shape.
_ANTHROPIC_PATHS = {"/v1/messages", "/v1/messages/count_tokens"}
from starlette.background import BackgroundTask

from codai.api.disconnect import ClientGone, ManagedStream, unless_client_left
from codai.api.http_call import or_undo
from codai.frontproxy.registry import EngineRegistry
from codai.frontproxy.engine_supervisor import EngineSupervisor
from codai.frontproxy import router as _router
from codai.frontproxy.reqqueue import FrontQueue, QueueFull
from codai.frontproxy.multicard import parse_cards as _parse_cards

# Hop-by-hop headers that must not be forwarded verbatim (RFC 7230 §6.1) plus
# length/host headers that the client/StreamingResponse recompute.
_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
}
# Also strip any client-supplied internal token so a caller can't spoof/override the
# real one the front injects — only the front's httpx default header reaches engines.
_DROP_REQ = _HOP_BY_HOP | {"host", "content-length", "x-coderai-internal",
                          "x-coderai-broker-authed"}
# Also drop date/server from relayed engine responses: the front's own ASGI server
# (uvicorn/starlette) adds its own Date and Server headers, so keeping the engine's
# too produces DUPLICATE header lines — which nginx logs as a warning on every
# request, flooding the terminal. Strip them here so each appears exactly once.
_DROP_RESP = _HOP_BY_HOP | {"content-length", "date", "server"}

# Admin paths handled by the coderai-system worker (cache scan, HF downloads, cache
# management) rather than a GPU engine — so they stay responsive during generation
# and survive engine restarts. Matched as substrings of the request path.
_SYSTEM_PATHS = (
    "/admin/api/cached-models", "/admin/api/cache-stats", "/admin/api/cache",
    "/admin/api/model-download", "/admin/api/download-stream",
    "/admin/api/downloads", "/admin/api/download-cancel",
    "/admin/api/model-upload", "/admin/api/model-free-disk",
    "/admin/api/hf-search", "/admin/api/hf-files", "/admin/api/hf-model-info",
    "/admin/api/hf-model-files", "/admin/api/ds4/default-models",
    "/admin/api/colibri/default-models",
    "/admin/api/model-add-known", "/admin/api/model-mark-download",
    "/admin/api/model-unmark-download",
    # Config-based reads/edits (no GPU): the system worker has config_manager +
    # models.json, so these stay fast and never touch the busy engine.
    "/admin/api/models", "/admin/api/accel-presets", "/admin/api/accel-loras",
    "/admin/api/turboquant-info", "/admin/api/model-enable",
    "/admin/api/model-disable",
)


#: Engine backends that proxy a model server over HTTP, as _required_cap names
#: them. Their engine stops the model when it is disconnected, see
#: FrontProxy._stops_with_its_client. A test holds this list to the manager's,
#: which cannot be imported here: it brings torch with it.
_HTTP_BACKENDS = {"ds4", "kt", "vllm", "llamasrv", "llamampere", "strata",
                  "qwenflash", "magnitude", "maya", "glmflashlite", "runpod"}

#: Non-streaming inference: how often, how long apart, and on which engine
#: statuses the front retries (the engine declined before doing any work). The
#: streaming path has the same budget, behind keepalives: 6 tries, 5 s apart.
_NONSTREAM_RETRIES = 5
_NONSTREAM_RETRY_S = 5.0
_NONSTREAM_RETRY_STATUS = {425, 429, 503}


async def _client_gone(request) -> bool:
    """True once the client of ``request`` has disconnected."""
    try:
        return bool(await request.is_disconnected())
    except Exception:
        return False


class FrontProxy:
    def __init__(self, config, config_dir=None):
        self.config = config
        self.default_engine = getattr(config.server, "default_engine", None)
        # Per-model engine pins are read from models.json (torch-free) and refreshed
        # when the file changes, so admin edits take effect without a front restart.
        import os
        self._models_path = os.path.join(config_dir, "models.json") if config_dir else None
        self._pins: dict = {}
        self._pins_mtime: float = -1.0
        # The front owns config as the authority for reads (settings GET, status,
        # capacity). A settings SAVE still runs on the engine (it applies live
        # runtime changes — thermal, RAM monitor — that only exist there) and
        # persists config.json; the front re-reads it on mtime change so everything
        # it serves stays current. self.config is mutated in place so components
        # holding a reference (admin_data, supervisor) see the refresh.
        self._config_dir = config_dir
        self._config_path = os.path.join(config_dir, "config.json") if config_dir else None
        self._config_mtime: float = -1.0
        # Last-good /v1/models list per engine. An engine that's mid-load is
        # GIL-blocked and misses health polls; without this its models (incl. a
        # freshly-added one) would flicker out of the aggregated /v1/models while
        # it loads. Keyed by engine name.
        self._engine_models_cache: dict = {}
        # Front-managed generation queue: admission control + ordering + queue
        # position, sized per-model to max_instances so the engine never queues.
        self.reqqueue = FrontQueue()
        # Per-shared-GPU model-swap scheduler (GGUF-isolation split): serialize which
        # model owns a shared card so two forwards never contend for VRAM, batching
        # same-model requests before swapping. Keyed by the engines' shared-GPU
        # selector; created lazily for engines that actually have a co-located sibling.
        self._swap_gates = {}
        # Models that hold VRAM on more than one card (codai/frontproxy/multicard.py):
        # key -> (monotonic time admitted, engine) for a request just let through,
        # so the cards count as held before the engine reports the model; one lock
        # so two admissions never plan against the same holders at once; the
        # NVIDIA UUID list canonical card ids are resolved against (lazy).
        self._mc_claims: dict = {}
        self._mc_lock = None
        self._mc_uuids = None
        # Per-engine request-rate throttle state (engine name → asyncio.Lock /
        # per-engine throttle lock & token. See _rate_acquire/_rate_release.
        self._rate_locks: dict = {}
        self._rate_last: dict = {}
        # Recent inference activity (front-tracked, since the front relays every
        # request) so the Overview dashboard's activity table is served natively
        # without asking the engine. Newest first; bounded.
        import collections as _collections
        self._recent_activity = _collections.deque(maxlen=25)
        # Prometheus counters + per-key usage (codai/frontproxy/metrics.py), and
        # the conversation → engine map for prefix-cache-aware routing.
        from codai.frontproxy.metrics import Metrics
        from codai.frontproxy.affinity import PrefixAffinity
        self.metrics = Metrics()
        _ccfg = getattr(config, "cluster", None)
        self.affinity = PrefixAffinity(
            ttl_s=float(getattr(_ccfg, "prefix_affinity_ttl_s", 1800.0) or 0.0))
        self._key_names: dict = {}
        self._key_names_at = 0.0
        # Last-good per-model instance detail from an engine (synced only when the
        # engine is idle), so model-loaded-status can serve loaded/running from the
        # front's own state without ever hitting a busy engine.
        self._mls_cache: dict = {}
        self.registry = EngineRegistry()
        self.supervisor: Optional[EngineSupervisor] = None
        self._node_files: dict = {}
        # Runtime model registrations (/v1/models/register through this front,
        # and entries a cluster head pushed): in memory, per engine PROCESS. An
        # engine started later -- on demand, after an idle stop, or after a
        # crash -- would not know them, so they are replayed to every engine on
        # its first answer after a spawn. [(json bytes, auth headers)], in order,
        # one per distinct body.
        self._runtime_regs: list = []
        # Per-run secret shared only with the engines (passed via env at spawn). The
        # front stamps every engine request with it and engines reject requests that
        # lack it, so nothing on localhost can talk to an engine bypassing the front.
        import secrets
        self.internal_token = secrets.token_urlsafe(32)
        _auth = {"x-coderai-internal": self.internal_token}
        # Short client for status/UI; long client (no read timeout) for generation
        # that may legitimately wait for a model load.
        self._short = httpx.AsyncClient(timeout=config.server.proxy_status_timeout,
                                        headers=_auth)
        # HOW MANY REQUESTS MAY BE IN FLIGHT TO AN ENGINE AT ONCE.
        #
        # httpx defaults to max_connections=100, and this client was built with
        # `pool=None` -- wait forever for a free connection. Together those two
        # defaults are a hard ceiling on everything the front forwards, and
        # nothing anywhere said so.
        #
        # Measured on a live orchestrator, mid-campaign: 514 client requests
        # established to the front, 100 of them forwarded, the rest waiting on
        # the connection pool. Throughput 0.42 pages/s where the fleet was
        # sized for ~3.3, mean page latency 238 s against a measured service
        # time of ~19 s -- the difference was almost entirely queueing for a
        # connection. Cost per page came out 12x the measured baseline, because
        # the pods were being paid for and could not be reached.
        #
        # It also wedged the control plane: /v1/runpod/status is not under
        # /admin/api/, so it takes this same unbounded path and simply never
        # answered (http=000 at 30 s, three times in a row, while /healthz
        # answered in 2.1 ms). A client sizing its in-flight window from
        # `summary.pods_ready` -- which is what the throughput guide tells it to
        # do -- was therefore also flying blind.
        #
        # Sized from the OCR page ceiling the operator configured, because that
        # is the number of concurrent forwards this install has asked for, plus
        # headroom for everything else the front proxies. A connection parked on
        # a socket costs a file descriptor, which is why the ceiling can be this
        # large; the real limits remain the page semaphore and the pods.
        _fwd = _forward_ceiling(config)
        self._long = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=None, write=None,
                                  # BOUNDED, unlike the read timeout. A page may
                                  # legitimately take minutes to be READ; waiting
                                  # minutes for a connection to start reading it
                                  # is a queue, and an unbounded queue reports as
                                  # a hang. 30 s then surfaces as a 502 the client
                                  # can retry instead of a socket that never
                                  # answers.
                                  pool=30.0),
            limits=httpx.Limits(max_connections=_fwd,
                                max_keepalive_connections=max(32, _fwd // 4)),
            headers=_auth)
        # The CONTROL client. Separate pool, small and fixed, for the handful of
        # paths that say what the server is doing: its whole value is having a
        # free connection when the forwarding pool is full, which is exactly
        # when someone is asking. Nothing on the request path may use it.
        self._ctl = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=20.0, write=10.0, pool=10.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            headers=_auth)
        # Last-good primary task list. The primary engine can't answer the short
        # tasks poll while it's GIL-busy generating, so without this its running
        # generation would vanish from the Tasks page on every poll under load.
        self._primary_tasks_cache: list = []
        self._primary_tasks_at: float = 0.0
        self._broker = None
        self.debug_engine = False   # --debug-engine: verbose engine lifecycle

    async def aclose(self):
        await self._short.aclose()
        await self._long.aclose()
        await self._ctl.aclose()
        for e in self.registry.remotes():
            for c in (e.http_short, e.http_long):
                try:
                    await c.aclose()
                except Exception:
                    pass

    # A cluster node is reached through ITS clients (its token, its trust
    # settings) and never with the caller's credentials: the head's user is not
    # a user of the node. Local engines keep the shared clients.
    #: Paths that must answer while the forwarding pool is full. All of them
    #: are reads of, or commands to, the fleet -- the things an operator or a
    #: client needs precisely when the install is saturated. A pod that cannot
    #: be released because the release call cannot get a connection keeps
    #: billing, which is the most expensive way for this to fail.
    _CONTROL_PATHS = ("/v1/runpod/status", "/v1/runpod/spend",
                      "/v1/runpod/scale", "/v1/runpod/release",
                      "/healthz", "/metrics")

    def _is_control_path(self, path: str) -> bool:
        p = str(path or "")
        return any(p == c or p.startswith(c + "/") for c in self._CONTROL_PATHS)

    def _lc(self, engine, path: str = ""):
        if path and self._is_control_path(path) and not getattr(engine, "remote", False):
            return self._ctl
        return engine.http_long if getattr(engine, "remote", False) and engine.http_long \
            else self._long

    def _sc(self, engine):
        return engine.http_short if getattr(engine, "remote", False) and engine.http_short \
            else self._short

    @staticmethod
    def _eh(engine, headers):
        """Headers to send an engine: for a node, the caller's session/bearer
        is dropped so the client's default (the node's token) applies."""
        if not getattr(engine, "remote", False):
            return headers
        out = {}
        for k, v in dict(headers or {}).items():
            if k.lower() in ("authorization", "cookie", "x-coderai-internal"):
                continue
            out[k] = v
        return out

    # ------------------------------------------------- runtime registrations
    _MAX_RUNTIME_REGS = 500

    def remember_registration(self, body: bytes, headers) -> None:
        """Keep a successful /v1/models/register body (and the credentials it
        was accepted with) for replay to engines that start later."""
        if not body:
            return
        auth = {k: v for k, v in dict(headers or {}).items()
                if k.lower() in ("authorization", "cookie")}
        regs = [r for r in self._runtime_regs if r[0] != body]
        regs.append((bytes(body), auth))
        self._runtime_regs = regs[-self._MAX_RUNTIME_REGS:]

    def replay_registrations(self, engine) -> int:
        """Register every remembered runtime model on ``engine`` (sync: runs on
        the supervisor's poll thread, before requests waiting for the engine are
        released). Registration is idempotent on the engine, so replaying what
        it already knows is harmless. Returns how many bodies were accepted."""
        if (getattr(engine, "remote", False)
                or getattr(engine, "role", "engine") != "engine"
                or not self._runtime_regs):
            return 0
        ok = 0
        with httpx.Client(timeout=httpx.Timeout(30.0, connect=5.0)) as c:
            for body, auth in list(self._runtime_regs):
                hdrs = dict(auth)
                hdrs["content-type"] = "application/json"
                if self.internal_token:
                    hdrs["x-coderai-internal"] = self.internal_token
                try:
                    r = c.post(engine.url + "/v1/models/register", content=body,
                               headers=hdrs)
                    if r.status_code == 200:
                        ok += 1
                    else:
                        print(f"[front] replaying a model registration to "
                              f"'{engine.name}': HTTP {r.status_code} "
                              f"{(r.text or '')[:160]}", flush=True)
                except Exception as exc:
                    print(f"[front] replaying a model registration to "
                          f"'{engine.name}' failed: {exc}", flush=True)
        if ok:
            print(f"[front] engine '{engine.name}': replayed {ok} runtime model "
                  f"registration(s)", flush=True)
        return ok

    # ------------------------------------------------------- on-demand engines
    def _engine_start_timeout(self) -> float:
        try:
            return max(1.0, float(getattr(self.config.server,
                                          "engine_start_timeout_s", 300.0) or 300.0))
        except (TypeError, ValueError):
            return 300.0

    def _engine_waiting(self, engine) -> bool:
        """True while a request to ``engine`` must wait before being forwarded:
        it is a parked on-demand engine, or one just started that has not
        answered its first poll. A running engine that is merely busy is never
        waited on here -- requests queue on it as they always did."""
        if engine is None or getattr(engine, "remote", False):
            return False
        if not getattr(engine, "on_demand", False):
            return False
        sup = self.supervisor
        if sup is not None and sup.is_quarantined(engine):
            # Crash-looped and taken out of respawn: nothing is coming up, so
            # waiting would only hold the caller for engine_start_timeout_s.
            return False
        if engine.parked:
            return True
        return bool(getattr(engine, "booting", False)) and not engine.healthy

    async def _wake_engine(self, engine, reason: str = "") -> None:
        """Start a parked on-demand engine (or just refresh its idle clock).
        The spawn runs in a thread: Popen of a large process is not free."""
        if engine is None or getattr(engine, "remote", False):
            return
        sup = self.supervisor
        if sup is None:
            return
        if engine.parked:
            import asyncio as _asyncio
            await _asyncio.to_thread(sup.wake, engine, reason)
        else:
            engine.last_used = time.monotonic()

    async def _engine_up(self, engine, reason: str = "") -> bool:
        """Make sure ``engine`` is running before a request is forwarded to it:
        start it if parked, then wait (bounded by server.engine_start_timeout_s)
        for its first successful poll. True when it is up (or nothing needed
        doing); False on timeout -- the caller then forwards anyway and reports
        whatever the connection says, exactly as for an engine that is down."""
        await self._wake_engine(engine, reason)
        if not self._engine_waiting(engine):
            return True
        import asyncio as _asyncio
        deadline = time.monotonic() + self._engine_start_timeout()
        while self._engine_waiting(engine) and time.monotonic() < deadline:
            if engine.parked:        # stopped again meanwhile: start it again
                await self._wake_engine(engine, reason)
            await _asyncio.sleep(0.5)
        return not self._engine_waiting(engine)

    # ------------------------------------------------------------------ broker
    def start_broker(self):
        """Run the AISBF broker here in the front (always-responsive, one
        registration for the whole node) instead of inside a model engine. Brokered
        requests are dispatched to the right engine through the same router/proxy."""
        cfg = getattr(self.config, "broker", None)
        if cfg is None or not getattr(cfg, "enabled", False):
            print("[front] AISBF broker not started (broker.enabled is false in config)",
                  flush=True)
            return
        try:
            from codai.broker import build_broker_runtime_config, BrokerConfigError
            from codai.broker.client import BrokerClient
            from codai.broker.service import BrokerService
            from codai.broker.dispatcher import execute_broker_request
        except Exception as exc:
            print(f"[front] broker not available: {exc}", flush=True)
            return
        try:
            runtime = build_broker_runtime_config(cfg)
        except BrokerConfigError as exc:
            print(f"[front] broker disabled (invalid config): {exc}", flush=True)
            return
        if not runtime.enabled:
            return
        client = BrokerClient(runtime)

        async def _dispatch(message):
            envelope = client.message_to_envelope(message)
            return await execute_broker_request(None, envelope,
                                                executor=self.broker_execute)
        client.dispatcher = _dispatch

        # Streaming dispatcher: for stream=true inference, yield engine SSE chunks so
        # the broker client relays them token-by-token (chunk envelopes) instead of
        # buffering the whole reply.
        from codai.broker.dispatcher import (resolve_broker_request,
                                             BrokerDispatchError)

        async def _stream_dispatch(message):
            envelope = client.message_to_envelope(message)
            try:
                headers, body = resolve_broker_request(envelope)
            except BrokerDispatchError:
                yield 'data: {"error":"unsupported broker request"}\n\n'
                return
            async for chunk in self.broker_execute_stream(
                    method=envelope.method, path=envelope.path, headers=headers,
                    query=envelope.query, body=body):
                yield chunk
        client.stream_dispatcher = _stream_dispatch
        # Gate the out-of-band `pending` keepalives by the per-model / global
        # load_status_updates flag (default on). Returns True when the model is
        # unknown so the relay deadline is still protected by default.
        client.status_gate = self._load_status_enabled
        self._broker = BrokerService(client)   # app=None → keep our dispatcher
        self._broker.start()
        print("[front] AISBF broker started (front-managed, routes to engines)",
              flush=True)

    async def stop_broker(self):
        if self._broker is not None:
            await self._broker.stop()
            self._broker = None

    async def collect_models(self, headers):
        """Full node model list. Served from the coderai-system worker (config-based
        list_models, off the GPU engines) in a single fast call, so /v1/models never
        fans out to — or stalls on — a busy engine. Falls back to a per-engine union
        only if the worker is unavailable. Returns ("ok", {...}) or ("passthrough",
        httpx.Response)."""
        sysw = self._system_engine()
        if sysw is not None:
            try:
                r = await self._short.get(sysw.url + "/v1/models", headers=headers)
                if r.status_code == 200:
                    data = r.json().get("data") or []
                    self._engine_models_cache["__system__"] = data  # last-good
                    return ("ok", {"object": "list", "data": data})
            except Exception:
                pass
            # Worker briefly unreachable: serve its last-good list if we have one.
            cached = self._engine_models_cache.get("__system__")
            if cached:
                return ("ok", {"object": "list", "data": cached})

        seen, order, relay = {}, [], None
        for e in self.registry.all():
            if getattr(e, "role", "engine") == "system":
                continue
            models = None
            if e.healthy:
                try:
                    r = await self._sc(e).get(e.url + "/v1/models",
                                              headers=self._eh(e, headers))
                    if r.status_code == 200:
                        try:
                            models = r.json().get("data") or []
                        except Exception:
                            models = None
                    else:
                        relay = relay or r
                except Exception:
                    models = None
            if models is not None:
                self._engine_models_cache[e.name] = models   # refresh last-good
            else:
                # Unhealthy/unreachable (e.g. mid-load, GIL-blocked): fall back to
                # this engine's last-known list so its models stay listed — they're
                # still assigned to it and will serve once it's free again.
                models = self._engine_models_cache.get(e.name) or []
            for m in models:
                mid = m.get("id")
                if mid and mid not in seen:
                    seen[mid] = m
                    order.append(mid)
        if not order and relay is not None:
            return ("passthrough", relay)
        return ("ok", {"object": "list", "data": [seen[i] for i in order]})

    async def broker_execute(self, *, method, path, headers, query, body):
        _clean_path = path.split("?", 1)[0].rstrip("/")
        # Brokered capabilities must describe the WHOLE node. Routing this to a
        # single engine would report only that engine's CUDA-visible card (its
        # torch hardware summary), so a multi-GPU node looks like it has one card.
        # Build it here in the (torch-free) front, which enumerates every physical
        # GPU via nvidia-smi + sysfs.
        if method.upper() == "GET" and _clean_path == "/coderai/capabilities":
            from codai.broker.capabilities import (
                build_capabilities_document, build_hardware_summary)
            import json as _json
            doc = build_capabilities_document(hardware=build_hardware_summary())
            return {"status_code": 200,
                    "headers": {"content-type": "application/json"},
                    "body": _json.dumps(doc).encode()}
        # Brokered models.list must reflect the WHOLE node (union across engines),
        # not a single engine's assigned subset.
        if method.upper() == "GET" and _clean_path == "/v1/models":
            hdrs = {k: v for k, v in (headers or {}).items() if k.lower() not in _DROP_REQ}
            kind, val = await self.collect_models(hdrs)
            if kind == "ok":
                import json as _json
                return {"status_code": 200,
                        "headers": {"content-type": "application/json"},
                        "body": _json.dumps(val).encode()}
            return {"status_code": val.status_code, "headers": dict(val.headers),
                    "body": val.content}
        return await self._broker_execute_route(method=method, path=path,
                                                headers=headers, query=query, body=body)

    async def _broker_execute_route(self, *, method, path, headers, query, body):
        """Executor for brokered requests: route to an engine over HTTP and return
        the buffered response (the broker dispatcher base64s/relays it)."""
        import json as _json
        import asyncio as _asyncio
        model = None
        if method.upper() == "POST" and _router.is_inference_path(path):
            try:
                model = (_json.loads(body or b"{}") or {}).get("model")
            except Exception:
                model = None
        _is_infer = _router.is_inference_path(path)

        _akey = self._affinity_key(path, body, headers)

        def _pick():
            e = _router.pick_engine(
                self.registry, path, method, model,
                required_cap=self._required_cap(path, model),
                default_engine=self.default_engine, pinned=self._pin_for(model),
                pin_fallback=bool(self._model_info(model).get("engine_fallback")),
                prefer=self.affinity.get(_akey))
            if e is not None:
                self.affinity.remember(_akey, e.name)
            return e

        # Brokered requests must not hard-fail in the startup/reload window where no
        # engine is ready yet (e.g. an OOM-triggered evict+reload in progress). Wait
        # + retry for readiness, attempt-bound, mirroring the streaming path; only
        # return the 503 once exhausted.
        engine = _pick()
        if engine is None and _is_infer:
            for _ in range(6):
                await _asyncio.sleep(5.0)
                engine = _pick()
                if engine is not None:
                    break
        if engine is None:
            print("[front] broker route: NO ENGINE for path=%s model=%r "
                  "(required_cap=%r pin=%r) — returning 503"
                  % (path, model, self._required_cap(path, model), self._pin_for(model)),
                  flush=True)
            return {"status_code": 503, "headers": {"content-type": "application/json"},
                    "body": b'{"error":"No engine is ready yet."}'}
        # A parked on-demand engine starts now, overlapping its boot with the
        # gates below; the request waits for it just before it is forwarded.
        await self._wake_engine(engine, f"request for {model or path}")
        _mc_refused = await self._multicard_admit(engine, model, path, method)
        if _mc_refused:
            from codai.frontproxy.multicard import BUSY_MESSAGE, RETRY_AFTER_S
            return {"status_code": 429,
                    "headers": {"content-type": "application/json",
                                "retry-after": str(RETRY_AFTER_S)},
                    "body": _json.dumps({"error": BUSY_MESSAGE,
                                         "reason": _mc_refused}).encode()}
        send_headers = {k: v for k, v in (headers or {}).items()
                        if k.lower() not in _DROP_REQ}
        # Mark this as a broker-relayed, already-authenticated request so the engine
        # skips its end-user Bearer check (the AISBF broker authenticated upstream).
        # Signed with the internal token; the engine accepts it only if it matches.
        if self.internal_token:
            send_headers["x-coderai-broker-authed"] = self.internal_token
        # Shared-GPU swap gate (all inference kinds): wait out any in-flight swap on
        # a shared card so this request doesn't contend for VRAM.
        _swap_tok = _rate_tok = None
        try:
            _swap_tok = await self._swap_acquire(engine, model, path, method)
            _rate_tok = await self._rate_acquire(engine, path, method)
        except Exception:
            pass
        # Front-managed generation queue (text only) — same per-model gate as the
        # direct proxy path, so brokered and direct requests share one queue.
        _qkey = None
        if (method.upper() == "POST" and _router.is_inference_path(path)
                and self._queues_at_front(path, model)
                and not self._computed_off_this_gpu(engine, model, path)):
            _qkey = self._queue_key(model)
            try:
                await self.reqqueue.acquire(
                    _qkey, self._model_capacity(model), self._queue_max_waiting(),
                    rid=engine.name + ":" + (model or ""), model=model or "",
                    engine=engine.name)
            except BaseException as exc:
                self._swap_release(_swap_tok)
                self._rate_release(_rate_tok)
                if not isinstance(exc, QueueFull):
                    raise                   # cancelled while queued
                return {"status_code": 503,
                        "headers": {"content-type": "application/json"},
                        "body": b'{"error":"Server busy: the generation queue is '
                                b'full, please retry shortly."}'}
        # Count brokered inference as in-flight too (with metadata) so it shows on
        # the Tasks page even when the engine is too busy to report it itself.
        _rid = engine.enter_request(
            {"model": model or "", "kind": self._task_kind(path), "path": path}
            if _router.is_inference_path(path) else None)
        import time as _t
        _started = _t.time()
        _status = 502
        # Not-ready statuses (engine up but model still loading/reloading) and
        # connection failures (engine just (re)starting) are retried rather than
        # relayed as an error — mirrors the streaming path. A 4xx is a real client
        # error and is returned as-is.
        _RETRY_STATUS = {425, 429, 500, 502, 503, 504}
        r = None
        try:
            for _attempt in range(6):
                _last = (_attempt >= 5)
                await self._engine_up(engine, f"request for {model or path}")
                try:
                    r = await self._lc(engine, path).request(method, engine.url + path,
                                                 headers=self._eh(engine, send_headers),
                                                 params=query or {},
                                                 content=body or b"")
                except Exception as exc:
                    if _is_infer and not _last:
                        await _asyncio.sleep(5.0)
                        continue
                    print("[front] broker route: engine#%s (%s) unreachable for %s: %s"
                          % (engine.id, engine.name, path, exc), flush=True)
                    return {"status_code": 502,
                            "headers": {"content-type": "application/json"},
                            "body": ('{"error":"engine#%s unreachable: %s"}'
                                     % (engine.id, exc)).encode()}
                _status = r.status_code
                if _is_infer and _status in _RETRY_STATUS and not _last:
                    await _asyncio.sleep(5.0)
                    continue
                break
        finally:
            engine.exit_request(_rid)
            if _qkey is not None:
                await self.reqqueue.release(_qkey)
            self._swap_release(_swap_tok)
            self._rate_release(_rate_tok)
            if _router.is_inference_path(path):
                self._record_activity(model, self._task_kind(path), _status, _started,
                                      engine=engine, headers=headers)
        # Surface the engine's actual reply so a brokered request that "doesn't get
        # executed" (e.g. an instant small error body) is diagnosable from the log.
        print("[front] broker route: %s %s -> engine#%s(%s) status=%s bytes=%d preview=%r"
              % (method, path, engine.id, engine.name, r.status_code,
                 len(r.content), r.content[:200]), flush=True)
        return {"status_code": r.status_code, "headers": dict(r.headers),
                "body": r.content}

    async def broker_execute_stream(self, *, method, path, headers, query, body):
        """Streaming executor for brokered inference: route to the engine, open a
        streamed SSE response, and YIELD each chunk as it arrives (as text). The
        broker client wraps each yielded chunk in a ``chunk`` envelope and sends a
        terminal ``done`` — so the AISBF relay streams tokens to the client instead
        of buffering the whole reply. Shares the per-model queue + in-flight tracking
        with the buffered path."""
        import json as _json
        import asyncio as _asyncio
        model = None
        if method.upper() == "POST" and _router.is_inference_path(path):
            try:
                model = (_json.loads(body or b"{}") or {}).get("model")
            except Exception:
                model = None
        _is_infer = _router.is_inference_path(path)
        # Brokered streaming must behave like the direct/buffered path: when the
        # target model isn't ready yet (an engine still warming up, or an
        # OOM-triggered evict+reload in progress) DO NOT relay the instant
        # not-ready reply to the client — over the broker that lands as a single
        # empty SSE chunk (the "empty reply" symptom). Instead wait + retry for
        # readiness, attempt-bound, and only surface an error once exhausted. The
        # engine's own /v1/chat/completions handler already waits ~5min for a load;
        # this guards the window before it even accepts the request (no engine
        # ready, or a non-200 not-ready status).
        _MAX_TRIES = 6
        _RETRY_WAIT = 5.0
        # Load-status SSE: while we wait for an engine/model to become ready, emit
        # a NON-content chunk (empty delta.content + x_queue_info) so a watching
        # client sees "still loading" without polluting the assembled reply. Gated
        # by the per-model / global load_status_updates flag (default on); the
        # out-of-band broker `pending` keepalive is gated by the same flag in the
        # broker client. This runs in the front-proxy event loop, which stays
        # responsive even while the engine is GIL-blocked loading the model.
        _status_on = self._load_status_enabled(model)
        import time as _t0

        def _status_sse(msg):
            return "data: " + _json.dumps({
                "id": "chatcmpl-load",
                "object": "chat.completion.chunk",
                "created": int(_t0.time()),
                "model": model or "",
                "choices": [{"index": 0, "delta": {"content": ""},
                             "finish_reason": None}],
                "x_queue_info": {"status": "loading", "message": msg},
            }) + "\n\n"

        _akey = self._affinity_key(path, body, headers)

        def _pick():
            e = _router.pick_engine(
                self.registry, path, method, model,
                required_cap=self._required_cap(path, model),
                default_engine=self.default_engine, pinned=self._pin_for(model),
                pin_fallback=bool(self._model_info(model).get("engine_fallback")),
                prefer=self.affinity.get(_akey))
            if e is not None:
                self.affinity.remember(_akey, e.name)
            return e

        engine = _pick()
        if engine is None and _is_infer:
            for _ in range(_MAX_TRIES):
                if _status_on:
                    yield _status_sse("waiting for an engine to come up")
                await _asyncio.sleep(_RETRY_WAIT)
                engine = _pick()
                if engine is not None:
                    break
        if engine is None:
            yield 'data: {"error":"No engine is ready yet."}\n\n'
            return
        await self._wake_engine(engine, f"request for {model or path}")
        _mc_refused = await self._multicard_admit(engine, model, path, method)
        if _mc_refused:
            from codai.frontproxy.multicard import BUSY_MESSAGE, RETRY_AFTER_S
            yield "data: " + _json.dumps({"error": BUSY_MESSAGE, "status": 429,
                                          "retry_after": RETRY_AFTER_S,
                                          "reason": _mc_refused}) + "\n\n"
            return
        send_headers = {k: v for k, v in (headers or {}).items()
                        if k.lower() not in _DROP_REQ}
        if self.internal_token:
            send_headers["x-coderai-broker-authed"] = self.internal_token
        _swap_tok = _rate_tok = None
        try:
            _swap_tok = await self._swap_acquire(engine, model, path, method)
            _rate_tok = await self._rate_acquire(engine, path, method)
        except Exception:
            pass
        _qkey = None
        if (method.upper() == "POST" and _is_infer
                and self._queues_at_front(path, model)
                and not self._computed_off_this_gpu(engine, model, path)):
            _qkey = self._queue_key(model)
            try:
                await self.reqqueue.acquire(
                    _qkey, self._model_capacity(model), self._queue_max_waiting(),
                    rid=engine.name + ":" + (model or ""), model=model or "",
                    engine=engine.name)
            except BaseException as exc:
                self._swap_release(_swap_tok)
                self._rate_release(_rate_tok)
                if not isinstance(exc, QueueFull):
                    raise                   # cancelled while queued
                yield ('data: {"error":"Server busy: the generation queue is full, '
                       'please retry shortly."}\n\n')
                return
        _rid = engine.enter_request(
            {"model": model or "", "kind": self._task_kind(path), "path": path}
            if _is_infer else None)
        import time as _t
        _started = _t.time()
        _status = 502
        # Statuses that mean "not ready / try again" rather than a real client
        # error: the engine is up but still loading/reloading the model. A 4xx is a
        # genuine error and must be relayed as-is, not retried. We do NOT inject any
        # placeholder ("thinking…") chunk — we just wait for the real response. The
        # model-load wait is held open engine-side (/v1/chat/completions waits
        # ~5min) and at the broker protocol level (periodic `pending` keepalives
        # keep the relay deadline extended).
        _RETRY_STATUS = {425, 429, 500, 502, 503, 504}
        rp_resp = None
        try:
            for _attempt in range(_MAX_TRIES):
                _last = (_attempt >= _MAX_TRIES - 1)
                # An on-demand engine still starting: hold the stream open with
                # status chunks until it answers (bounded), then forward.
                # With load-status updates off the wait still is not silent at
                # the socket: an SSE comment line, like the direct path's
                # "silent" mode -- no event for parsers, but the relay sees
                # bytes during a start that can take minutes.
                if self._engine_waiting(engine):
                    _up = _asyncio.ensure_future(
                        self._engine_up(engine, f"request for {model or path}"))
                    try:
                        while not _up.done():
                            if _status_on:
                                yield _status_sse("starting engine " + engine.name)
                            else:
                                yield ": starting engine " + engine.name + "\n\n"
                            await _asyncio.wait({_up}, timeout=_RETRY_WAIT)
                    finally:
                        if not _up.done():
                            _up.cancel()
                # Connection-level failure means the engine isn't accepting yet
                # (just (re)starting): wait + retry instead of relaying an instant
                # "unreachable" (which lands as a single empty SSE chunk).
                try:
                    rp_req = self._lc(engine, path).build_request(method, engine.url + path,
                                                      headers=self._eh(engine, send_headers),
                                                      params=query or {},
                                                      content=body or b"")
                    rp_resp = await self._lc(engine).send(rp_req, stream=True)
                except Exception as exc:
                    if _is_infer and not _last:
                        if _status_on:
                            yield _status_sse("engine starting up")
                        await _asyncio.sleep(_RETRY_WAIT)
                        continue
                    yield ('data: {"error":"engine#%s unreachable: %s"}\n\n'
                           % (engine.id, exc))
                    break
                _status = rp_resp.status_code
                # Not-ready (model still loading / mid OOM-reload): retry instead of
                # relaying the empty/error reply. No tokens were generated on a
                # non-200, so re-sending the body is safe (no duplicate output).
                if _is_infer and _status in _RETRY_STATUS and not _last:
                    await rp_resp.aclose()
                    if _status_on:
                        yield _status_sse("model loading")
                    await _asyncio.sleep(_RETRY_WAIT)
                    continue
                _meas = (_status == 200 and "text/event-stream"
                         in (rp_resp.headers.get("content-type") or ""))
                ntok = 0
                _gen_t0 = None      # wall-clock of the first streamed token (for tok/s)
                async for raw in rp_resp.aiter_raw():
                    if not raw:
                        continue
                    if _meas:
                        ntok += raw.count(b"data:")
                        m = (engine.active or {}).get(_rid)
                        if m is not None:
                            m["step"] = ntok
                            # Publish tokens/s too, measured from the first token so the
                            # model-load/queue wait doesn't drag the average down. The
                            # Tasks page reads m["rate"] (see _merge_engine_tasks); without
                            # this it showed token progress but a frozen 0 speed.
                            if _gen_t0 is None:
                                _gen_t0 = _t.time()
                            else:
                                _el = _t.time() - _gen_t0
                                if _el > 0:
                                    m["rate"] = round(ntok / _el, 1)
                    yield raw.decode("utf-8", "replace")
                await rp_resp.aclose()
                break
        finally:
            if rp_resp is not None:
                # The relay may have been dropped between two chunks: the engine
                # stops the model when this connection closes.
                try:
                    await rp_resp.aclose()
                except Exception:
                    pass
            engine.exit_request(_rid)
            if _qkey is not None:
                await self.reqqueue.release(_qkey)
            self._swap_release(_swap_tok)
            self._rate_release(_rate_tok)
            if _is_infer:
                self._record_activity(model, self._task_kind(path), _status, _started,
                                      engine=engine, headers=headers)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _filter_headers(headers, drop) -> list:
        return [(k, v) for k, v in headers.items() if k.lower() not in drop]

    def _model_info(self, model: Optional[str]) -> dict:
        """Return {"engine": pin, "backend": backend} for a model from models.json.

        Builds a {model id / alias / short-name → info} map, refreshed on file mtime
        change. Used for per-model engine pins and capability detection (e.g. a
        ``whisper-server`` backend → the ``whisper`` capability)."""
        if not model or not self._models_path:
            return {}
        import os
        try:
            mtime = os.path.getmtime(self._models_path)
        except OSError:
            return {}
        if mtime != self._pins_mtime:
            self._pins = self._load_pins()
            self._pins_mtime = mtime
        m = model.lower()
        return self._pins.get(m) or self._pins.get(m.split("/")[-1]) or {}

    def _pin_for(self, model: Optional[str]) -> Optional[str]:
        return self._model_info(model).get("engine")

    #: Generated files that live on a cluster node: name -> engine. A node's
    #: answer names its files by ITS base URL; the head rewrites them to its
    #: own and fetches from the node when the client comes for them.
    _FILE_URL_RE = re.compile(rb'https?://[^"\s]*?/v1/files/([^"\s/?]+)')

    def _rewrite_node_files(self, engine, raw: bytes, request: Request) -> bytes:
        if not getattr(engine, "remote", False) or b"/v1/files/" not in (raw or b""):
            return raw
        proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "http").split(",")[0]
        host = request.headers.get("host") or ""
        prefix = (request.headers.get("x-forwarded-prefix") or "").rstrip("/")
        base = f"{proto}://{host}{prefix}".encode("latin-1") if host else prefix.encode("latin-1")
        files = self._node_files

        def _sub(m):
            files[m.group(1).decode("latin-1")] = engine
            return base + b"/v1/files/" + m.group(1)
        return self._FILE_URL_RE.sub(_sub, raw)

    async def _serve_node_file(self, request: Request, name: str):
        engine = self._node_files.get(name)
        if engine is None or not engine.healthy:
            return None
        try:
            rp_req = self._lc(engine).build_request(
                "GET", engine.url + "/v1/files/" + name, headers=self._eh(engine, {}))
            rp_resp = await self._lc(engine).send(rp_req, stream=True)
        except Exception as exc:
            return JSONResponse({"error": f"node {engine.name} unreachable: {exc}"},
                                status_code=502)

        async def _it():
            try:
                async for chunk in rp_resp.aiter_raw():
                    yield chunk
            finally:
                await rp_resp.aclose()
        return StreamingResponse(_it(), status_code=rp_resp.status_code,
                                 headers=dict(self._filter_headers(rp_resp.headers, _DROP_RESP)))

    async def _maybe_fanout(self, request: Request, path: str, model: Optional[str],
                            body_bytes: Optional[bytes]):
        """Split this request over several engines when the model asks for it
        and the request carries more than one unit of work; None = serve as
        one request. Never raises: a fan-out that cannot happen falls back."""
        from codai.cluster import fanout as _fan
        kind = _fan.kind_for(path)
        if kind is None:
            return None
        _t0 = time.time()
        ct = (request.headers.get("content-type") or "").lower()
        if model is None and "multipart/form-data" in ct:
            body_bytes = await request.body()
            model = self._peek_model_multipart(body_bytes)
        dcfg = _fan.parse_distribute(self._model_info(model).get("distribute"))
        if not dcfg["enabled"]:
            return None
        cap = self._required_cap(path, model)
        engines = _fan.choose_engines(self.registry, model or "", cap, dcfg["nodes"],
                                      dcfg["max_parts"])
        if len(engines) < 2:
            return None
        try:
            if kind == "audio":
                await request.body()          # cache it: form() re-reads, fallback forwards
                res = await _fan.run_transcription(self, request, path, engines, model or "", dcfg)
            elif kind == "files":
                await request.body()
                res = await _fan.run_ocr_batch(self, request, path, engines, model or "", dcfg)
            else:
                if "application/json" not in ct or not body_bytes:
                    return None
                try:
                    body = json.loads(body_bytes)
                except Exception:
                    return None
                if not isinstance(body, dict) or body.get("stream"):
                    return None
                if kind == "text:input":
                    res = await _fan.run_speech(self, request, path, body, engines, model or "", dcfg)
                else:
                    res = await _fan.run_json(self, request, path, kind, body, engines,
                                              model or "", dcfg)
        except Exception as exc:
            print(f"[fanout] {path} {model}: not split ({exc}); serving as one request",
                  flush=True)
            return None
        if res is None:
            return None
        self._record_activity(model, self._task_kind(path), res.status, _t0,
                              engine="fanout", headers=request.headers)
        return Response(content=res.content, status_code=res.status, media_type=res.media_type)

    def _load_pins(self) -> dict:
        import json as _json
        info: dict = {}
        try:
            data = _json.load(open(self._models_path))
        except Exception:
            return info
        for key, lst in data.items():
            if not isinstance(lst, list):
                continue
            for m in lst:
                if not isinstance(m, dict):
                    continue
                rec = {"engine": (m.get("engine") or "").strip() or None,
                       "backend": (m.get("backend") or "").strip() or None,
                       "path": (m.get("path") or m.get("id") or "").strip() or None,
                       # Canonical model id (NOT the alias) — what the loaded-model
                       # list should display so each model shows once, by its id.
                       "model_id": (m.get("id") or m.get("path")
                                    or m.get("alias") or "").strip() or None,
                       "service_url": bool(str(m.get("service_url") or "").strip()),
                       "engine_fallback": bool(m.get("engine_fallback")),
                       # Per-model concurrency ceiling — the front queue sizes its
                       # gate to this so it never over-subscribes the engine.
                       "max_instances": m.get("max_instances"),
                       # Per-model override for load-status signalling (None =
                       # inherit the global models.load_status_updates).
                       "load_status_updates": m.get("load_status_updates"),
                       # Per-model wait-keepalive mode (None = inherit global
                       # models.wait_status_mode): silent | invisible | visible.
                       "wait_status_mode": m.get("wait_status_mode"),
                       # Optional burst-to-RunPod spillover config for a LOCAL model
                       # (enabled + triggers + serverless target). Used by the front
                       # to reroute when local can't serve.
                       "runpod_spillover": (m.get("runpod_spillover")
                                            if isinstance(m.get("runpod_spillover"), dict) else None),
                       # Work-parallel fan-out over engines/nodes (cluster/fanout.py).
                       "distribute": (m.get("distribute")
                                      if isinstance(m.get("distribute"), dict) else None),
                       # Cards the model uses besides its engine's, and which of
                       # its cards may evict it (codai/frontproxy/multicard.py).
                       "alias": (m.get("alias") or "").strip().lower() or None,
                       "uses_cards": _parse_cards(m.get("uses_cards")),
                       "evicted_by_cards": _parse_cards(m.get("evicted_by_cards"))}
                for field_ in (m.get("path"), m.get("id"), m.get("alias")):
                    if not field_:
                        continue
                    f = str(field_).lower()
                    base = f.split("/")[-1]
                    info[f] = rec
                    info[base] = rec
                    # A gguf's automatic alias is its filename without '.gguf' — index
                    # the stem too so a bare-alias request resolves to this record
                    # (and thus its pin / gguf capability), not just the '.gguf' form.
                    if base.endswith(".gguf"):
                        info[base[:-5]] = rec
                        info[f[:-5]] = rec
        return info

    def _record_activity(self, model, kind, status, started_at, engine=None, headers=None):
        """Append one completed inference to the recent-activity ring (newest first),
        for the front-native Overview dashboard — and count it for /metrics,
        attributed to the API key (``headers``) and the engine that served it."""
        try:
            import time as _t
            now = _t.time()
            dur = now - (started_at or now)
            self._recent_activity.appendleft({
                "time": started_at or now,
                "model": model or "", "type": kind or "text",
                "status": int(status or 0),
                "duration": round(dur, 1),
            })
            ename = getattr(engine, "name", engine) if engine is not None else ""
            self.metrics.observe(self._key_label(headers), model, kind, status,
                                 ename or "", dur)
        except Exception:
            pass

    def _key_label(self, headers) -> str:
        """Who made the request, for metering: the NAME of the API token (Tokens
        page), ``session`` for a browser session, ``anonymous`` otherwise. Token
        values never leave the process; the name map is refreshed every 30 s."""
        try:
            if headers is None:
                return "anonymous"
            get = headers.get if hasattr(headers, "get") else (lambda k, d="": d)
            auth = get("authorization") or get("Authorization") or ""
            if auth.lower().startswith("bearer "):
                tok = auth[7:].strip()
                import time as _t
                if _t.time() - self._key_names_at > 30.0 and self._config_dir:
                    try:
                        from pathlib import Path
                        from codai.admin.auth import SessionManager
                        data = SessionManager(Path(self._config_dir))._load_auth_data()
                        self._key_names = {t.get("token", ""): (t.get("name") or f"token{t.get('id')}")
                                           for t in data.get("tokens", []) if t.get("token")}
                    except Exception:
                        pass
                    self._key_names_at = _t.time()
                if tok in self._key_names:
                    return self._key_names[tok]
                ccfg = getattr(self.config, "cluster", None)
                if ccfg is not None and getattr(ccfg, "token", "") and tok == ccfg.token:
                    return "cluster"
                return "unknown-token"
            cookie = get("cookie") or get("Cookie") or ""
            if "session" in cookie:
                return "session"
        except Exception:
            pass
        return "anonymous"

    def _affinity_key(self, path, body, headers=None):
        ccfg = getattr(self.config, "cluster", None)
        if ccfg is not None:
            if not getattr(ccfg, "prefix_affinity", True):
                return None
            self.affinity.ttl_s = float(getattr(ccfg, "prefix_affinity_ttl_s", 1800.0) or 0.0)
        from codai.frontproxy.affinity import conversation_key
        return conversation_key(path, body, headers)

    async def _spill_open(self, model, trigger, path, body_bytes):
        """Open a burst request against this model's RunPod spillover target.

        Returns ``(response, done)`` where ``done`` is an awaitable that closes the
        upstream response and releases whatever was borrowed, or ``None`` to keep
        normal (local) behaviour. Fully guarded: every failure path returns None so
        the caller falls back to local rather than erroring the request.

        Two target kinds, same contract to the caller:
          * serverless — a plain reverse-proxy hop to an OpenAI-compatible URL;
          * pods       — borrow a pod from the managed pool (provision on demand,
            health-gated, billed against the same caps), and give it straight back.
        """
        try:
            if not (model and body_bytes):
                return None
            sp = self._model_info(model).get("runpod_spillover")
            if not isinstance(sp, dict) or not sp.get("enabled"):
                return None
            if not sp.get(trigger):
                return None
            target = sp.get("target") if isinstance(sp.get("target"), dict) else {}
            rp = getattr(self.config, "runpod", None)
            if rp is None or not getattr(rp, "enabled", False) or not getattr(rp, "api_key", ""):
                return None
            mode = (target.get("mode") or "serverless").lower()
            if mode == "pods":
                return await self._spill_open_pod(model, trigger, path, body_bytes,
                                                  target, rp)
            return await self._spill_open_serverless(model, trigger, path, body_bytes,
                                                     target, rp)
        except Exception as exc:
            try:
                print("[runpod-spill] failed, falling back to local: %s" % exc, flush=True)
            except Exception:
                pass
            return None

    async def _spill_open_serverless(self, model, trigger, path, body_bytes, target, rp):
        """A serverless endpoint is OpenAI-compatible, so this is one proxy hop."""
        eid = (target.get("endpoint_id") or "").strip()
        if not eid:
            return None
        # /v1/chat/completions -> <serverless_base>/<eid>/openai/v1/chat/completions
        p = path.split("?", 1)[0]
        suffix = p[len("/v1"):] if p.startswith("/v1/") else "/chat/completions"
        base = (getattr(rp, "serverless_base", "") or "https://api.runpod.ai/v2").rstrip("/")
        url = f"{base}/{eid}/openai/v1{suffix}"
        body = self._rewrite_model(body_bytes, (target.get("served_model") or "").strip())
        headers = {"Authorization": f"Bearer {rp.api_key}",
                   "Content-Type": "application/json"}
        print("[runpod-spill] model=%s trigger=%s -> serverless %s"
              % (model, trigger, eid), flush=True)
        rp_req = self._long.build_request("POST", url, headers=headers, content=body)
        rp_resp = await self._long.send(rp_req, stream=True)

        async def _done():
            await rp_resp.aclose()

        return rp_resp, _done

    async def _spill_open_pod(self, model, trigger, path, body_bytes, target, rp):
        """Burst to a coderai-managed RunPod POD rather than a serverless endpoint.

        The pool does the work — provision on demand, health-gate, scale, reap, and
        bill against the same caps a fully-remote model uses. We borrow a pod for
        this one request and give it straight back, so an overflow that never
        recurs is torn down by the idle reaper instead of lingering.

        This runs in the FRONT process, which is torch-free: runpod_worker and
        runpod_client are stdlib + requests at import time, so that holds.
        """
        import asyncio as _asyncio
        pool = handle = None
        try:
            from codai.api import runpod_worker as _rw
            mcfg = _rw.parse_model_runpod(target)
            served = (target.get("served_model") or "").strip() or (model or "")
            # Two models bursting to the same pool share its pods: the overflow
            # from both lands on one card until it saturates, rather than each
            # renting its own. Refused for engines pinned to a single model.
            shared = (target.get("pool") or "").strip().lower()
            key = f"spill:pool:{shared}" if shared else \
                "spill:" + (self._queue_key(model) or str(model))
            if shared:
                _rw.shared_pool_key(mcfg, model or "", "")   # raises if not shareable
            pool = _rw.get_pod_pool(key, rp, mcfg, served, shared=bool(shared))
            # Provisioning blocks for MINUTES on a cold pod. Keeping it off the
            # loop was never enough: on the shared default executor, N of these
            # waits occupy every thread the process has, and an unrelated
            # request that merely needs one — the admin page asking what the
            # fleet is doing — queues behind a pod boot. Its own pool.
            from codai.api.thread_pool import run_on_pod_pool
            handle, url = await or_undo(
                run_on_pod_pool(pool.acquire), lambda got: pool.release(got[0]))
        except Exception as exc:
            print("[runpod-spill] pod acquire failed, falling back to local: %s" % exc,
                  flush=True)
            if pool is not None and handle is not None:
                try:
                    pool.release(handle)
                except Exception:
                    pass
            return None

        body = self._rewrite_model(body_bytes, (target.get("served_model") or "").strip())
        dest = url.rstrip("/") + path.split("?", 1)[0]
        print("[runpod-spill] model=%s trigger=%s -> pod %s" % (model, trigger, dest),
              flush=True)
        try:
            _hdrs = {"Content-Type": "application/json"}
            _key = getattr(pool, "api_key", "")
            if _key:
                # The pod refuses anything without the token it was launched with.
                _hdrs["Authorization"] = f"Bearer {_key}"
            rp_req = self._long.build_request("POST", dest, headers=_hdrs, content=body)
            rp_resp = await self._long.send(rp_req, stream=True)
        except BaseException as exc:
            try:
                pool.release(handle)
            except Exception:
                pass
            if not isinstance(exc, Exception):
                raise                       # the client left; nothing to fall back for
            print("[runpod-spill] pod request failed, falling back to local: %s" % exc,
                  flush=True)
            return None

        async def _done():
            # Close the upstream response AND hand the pod back, whatever happened:
            # a pod never released stays "in flight" forever, the idle reaper will
            # not touch it, and the bill does not stop.
            try:
                await rp_resp.aclose()
            finally:
                try:
                    pool.release(handle)
                except Exception:
                    pass

        return rp_resp, _done

    async def _spill_to_runpod(self, model, trigger, request, path, body_bytes):
        """Burst one request to RunPod, as a Response. None = stay local."""
        opened = await unless_client_left(
            request, self._spill_open(model, trigger, path, body_bytes))
        if opened is None:
            return None
        rp_resp, done = opened
        # Not a background task: that is skipped when sending fails, and a pod
        # that is never handed back keeps billing.
        return ManagedStream(
            rp_resp.aiter_raw(), status_code=rp_resp.status_code,
            headers=dict(self._filter_headers(rp_resp.headers, _DROP_RESP)),
            media_type=rp_resp.headers.get("content-type"),
            on_close=done)

    async def _spill_chunks(self, model, trigger, path, body_bytes):
        """Burst one request to RunPod, as raw chunks for the SSE generator path.

        Yields nothing and returns False when the burst is unavailable, so the
        caller can fall back to the local queue having emitted nothing.
        """
        opened = await self._spill_open(model, trigger, path, body_bytes)
        if opened is None:
            return
        rp_resp, done = opened
        try:
            async for chunk in rp_resp.aiter_raw():
                yield chunk
        finally:
            await done()

    @staticmethod
    def _rewrite_model(body_bytes, served: str):
        """Point the request at the name the remote knows the model by."""
        if not served or not body_bytes:
            return body_bytes
        try:
            import json as _j
            obj = _j.loads(body_bytes or b"{}")
            if isinstance(obj, dict):
                obj["model"] = served
                return _j.dumps(obj).encode()
        except Exception:
            pass
        return body_bytes

    def _spill_on_busy(self, model) -> bool:
        """True when this model should offload the moment no local slot is free,
        instead of queueing behind the running generation."""
        sp = self._model_info(model).get("runpod_spillover")
        return bool(isinstance(sp, dict) and sp.get("enabled") and sp.get("on_busy"))

    def _queue_key(self, model: Optional[str]) -> str:
        """Stable gate key for a model: its canonical id (so every alias/path of
        the same model shares one gate), else the raw model string."""
        info = self._model_info(model)
        return (info.get("model_id") or model or "").lower()

    def _swap_cap(self) -> int:
        try:
            return int(getattr(self.config.server, "gpu_swap_batch", 10) or 10)
        except Exception:
            return 10

    def _swap_gate_for(self, engine):
        """Return the shared-GPU model-swap gate for `engine`, or None when it isn't
        on a shared card (nothing to serialize). Co-location is the same signal the
        supervisor uses for cross-engine VRAM release: an engine with a co-located
        sibling carries CODERAI_COSITED_URLS; engines sharing a card carry the same
        CODERAI_GPU_GROUP (normalized card ids), which keys the gate so all of
        them share one."""
        try:
            if engine is None or getattr(engine, "role", "engine") == "system":
                return None
            env = getattr(engine, "env", None) or {}
            if not env.get("CODERAI_COSITED_URLS"):
                return None  # no sibling on this card → no cross-engine contention
            # One gate per PHYSICAL card: the supervisor names the card group
            # (CODERAI_GPU_GROUP) from the normalized selectors, so an engine
            # whose card was given as an index and one given by UUID still
            # share a gate. The raw selector string is the fallback for an
            # engine started without it.
            gkey = (env.get("CODERAI_GPU_GROUP") or env.get("CODERAI_ENGINE_GPUS")
                    or getattr(engine, "url", "") or "shared")
            gate = self._swap_gates.get(gkey)
            if gate is None:
                from codai.frontproxy.reqqueue import GpuSwapGate
                gate = GpuSwapGate(
                    cap=self._swap_cap(),
                    log=lambda m: print("[front] " + m, flush=True))
                self._swap_gates[gkey] = gate
            return gate
        except Exception:
            return None

    def _queues_at_front(self, path: str, model) -> bool:
        """Whether this request takes a slot in the front per-model queue.

        Text always has, and video never did: every acquire site was guarded by
        `_task_kind(path) == "text"`, so `max_instances` configured on a video model had
        no effect at the front and nothing bounded concurrent generations but the engine
        itself and the swap gate.

        Video now queues when — and only when — the operator has set `max_instances` on
        the entry. Queueing it unconditionally would change behaviour for every existing
        video model and start returning 503 at `queue_max_size`, which is not something
        to impose on deployments that never asked for it. Setting the field IS the ask."""
        kind = self._task_kind(path)
        if kind == "text":
            return True
        if kind != "video":
            return False
        try:
            return bool(self._model_info(model).get("max_instances"))
        except Exception:
            return False

    def _stops_with_its_client(self, engine, path: str, model) -> bool:
        """Whether dropping a non-streaming request stops the work behind it.

        True for text from a model server the engine reaches over HTTP: it closes
        that connection and the server stops. A model running INSIDE the engine
        cannot be interrupted mid-answer. Dropping its request would free the
        queue slot and the card here while it still generates, and the next model
        would be loaded on top of it -- so such a request is held to its end, as
        it always was."""
        if not (path or "").rstrip("/").endswith("/completions"):
            return False
        if getattr(engine, "remote", False):
            return True             # a node's own front makes this same decision
        return bool(self._model_info(model).get("service_url")
                    or self._required_cap(path, model) in _HTTP_BACKENDS)

    def _swap_owner_key(self, engine, model: Optional[str], path: Optional[str] = None) -> str:
        """The model identity that determines GPU residency for the swap gate. Same
        model → same owner (runs free); different model → a swap. Falls back to the
        engine name for inference without an explicit model."""
        # All OCR shares ONE owner: the OCR subsystem holds one set of engine pools and
        # does its own internal eviction between them, so for the purpose of "who owns
        # the card" paddle and surya are the same tenant. (It also means the front need
        # not read the `engine` form field out of a multipart body carrying a PDF.)
        if path is not None and _router.is_ocr_path(path):
            return "ocr"
        return self._queue_key(model) or getattr(engine, "name", "") or "?"

    def _computed_off_this_gpu(self, engine, model: Optional[str], path: str) -> bool:
        """True when this request will NOT be computed on this box's GPU — a cluster
        node, a RunPod pod, or an external API endpoint does the work.

        Such a request holds no local VRAM, so making it wait at the swap gate (or in
        the local queue) would add latency and swaps for nothing."""
        try:
            if getattr(engine, "remote", False):
                return True          # a cluster node: its cards are its own business
            if (self._model_info(model).get("backend") or "").lower() == "runpod":
                return True          # a rented GPU elsewhere
            if _router.is_ocr_path(path) and self._ocr_is_external():
                return True
        except Exception:
            pass
        return False

    def _ocr_is_external(self) -> bool:
        """True when no ENABLED OCR engine would run on this box's GPU — every one of
        them is served by an endpoint somewhere else.

        Decided across all enabled engines rather than the one this request asked for:
        the engine arrives as a multipart form field, and buffering a 100 MB PDF in the
        front just to read it would cost more than the gate saves. Erring towards
        gating is the safe direction — a needless turn costs latency, a missed turn
        costs VRAM contention."""
        try:
            o = self.config.ocr
        except Exception:
            return False
        local = []
        if getattr(o, "paddle_enabled", False):
            local.append(True)       # in-process / isolated venv: always this box
        if getattr(o, "doctr_enabled", False):
            local.append(True)
        if getattr(o, "surya_enabled", False) and getattr(o, "surya_accept_license", False):
            mode = (getattr(o, "surya_serve", "local") or "local").strip().lower()
            external = mode == "model" or (mode in ("llamacpp", "server") and bool(
                (getattr(o, "surya_server_url", "") or "").strip()))
            local.append(not external)
        if getattr(o, "olmocr_enabled", False):
            mode = (getattr(o, "olmocr_serve", "model") or "model").strip().lower()
            external = mode == "server" and bool(
                (getattr(o, "olmocr_server_url", "") or "").strip())
            local.append(not external)
        if (getattr(o, "chandra_enabled", False)
                and getattr(o, "chandra_accept_license", False)):
            mode = (getattr(o, "chandra_serve", "model") or "model").strip().lower()
            external = mode == "server" and bool(
                (getattr(o, "chandra_server_url", "") or "").strip())
            local.append(not external)
        return bool(local) and not any(local)

    def _resident_on(self, engine, key: str) -> bool:
        """True when the model behind `key` is already loaded on `engine` (per
        its last health poll), so serving it needs NO swap/eviction.

        A model the engine reports as LEAVING (being evicted -- by its own
        engine for another load, or for a sibling on the same card) is not
        resident for this purpose: it is still in ``loaded_models`` until the
        eviction completes, and a request let through on that would refill the
        very model the swap is waiting to drain."""
        try:
            if not key:
                return False
            for m in (getattr(engine, "leaving_models", None) or ()):
                canon = (self._model_info(str(m)).get("model_id") or str(m)).lower()
                if canon == key or str(m).lower() == key:
                    return False
            for m in (engine.loaded_models or ()):
                canon = (self._model_info(str(m)).get("model_id") or str(m)).lower()
                if canon == key or str(m).lower() == key:
                    return True
        except Exception:
            pass
        return False

    def _rate_interval_ms(self, engine) -> int:
        try:
            return int((getattr(self.config.server,
                                "engine_request_min_interval_ms", None) or {}
                        ).get(engine.name, 0) or 0)
        except Exception:
            return 0

    async def _rate_acquire(self, engine, path, method):
        """Begin a throttled inference request to `engine`. Holds a per-engine
        lock for the WHOLE request; _rate_release frees it only AFTER a full
        `engine_request_min_interval_ms` idle gap has elapsed past completion —
        so consecutive requests to the engine are always separated by at least
        that much idle GPU time (a stability lever for a card that wedges under
        continuous back-to-back compute). Returns a token for _rate_release, or
        None when no throttle applies (non-inference or interval 0/unset)."""
        if engine is None or str(method).upper() != "POST" \
                or not _router.is_inference_path(path):
            return None
        # Pick up a live settings save (the admin POST persists to config.json;
        # this re-reads it on mtime change) so a changed rate limit applies to
        # the very next request without a restart.
        try:
            self._refresh_config_if_changed()
        except Exception:
            pass
        if self._rate_interval_ms(engine) <= 0:
            return None
        import asyncio as _a
        lock = self._rate_locks.get(engine.name)
        if lock is None:
            lock = self._rate_locks[engine.name] = _a.Lock()
        await lock.acquire()
        return (engine.name, lock)

    def _rate_release(self, token) -> None:
        """Release a throttle token `interval` ms from now (scheduled on the
        loop, non-blocking) so the NEXT request can't start until a full idle
        gap has passed. Synchronous + call-later so it always runs, even from a
        finally during request cancellation."""
        if not token:
            return
        name, lock = token
        try:
            import asyncio as _a
            ms = 0
            try:
                ms = int((getattr(self.config.server,
                                  "engine_request_min_interval_ms", None) or {}
                          ).get(name, 0) or 0)
            except Exception:
                ms = 0
            if ms > 0:
                _a.get_event_loop().call_later(
                    ms / 1000.0, lambda: lock.locked() and lock.release())
            else:
                if lock.locked():
                    lock.release()
        except Exception:
            try:
                if lock.locked():
                    lock.release()
            except Exception:
                pass

    async def _swap_acquire(self, engine, model, path, method):
        """Acquire this engine's shared-GPU swap slot for a GPU-inference request.
        Returns a (gate, key) token for _swap_release, or None when no gate applies
        (single-card engine, non-inference request, or work computed off this box)."""
        if str(method).upper() != "POST" or not _router.is_gpu_inference_path(path):
            return None
        # RunPod, an external API or a cluster node computes it elsewhere: no local VRAM
        # is involved, so there is nothing to serialize.
        if self._computed_off_this_gpu(engine, model, path):
            return None
        gate = self._swap_gate_for(engine)
        if gate is None:
            return None
        key = self._swap_owner_key(engine, model, path)
        # A model that is ALREADY resident on this engine needs no swap — its
        # own per-model queue governs its concurrency, and serializing it
        # behind the current GPU owner would block cross-model parallelism
        # (e.g. three co-resident embedders serving one request each). It
        # still goes THROUGH the gate, as a resident request: the gate counts
        # it, so a swap waits for it to finish, and refuses it the fast path
        # once another model is waiting for the card or the model is leaving.
        await gate.acquire(key, resident=self._swap_resident(engine, key, gate))
        return (gate, key)

    def _swap_resident(self, engine, key: str, gate) -> bool:
        """Whether a request for ``key`` may take the gate's resident path:
        loaded on ``engine`` per its last poll, not reported leaving by the
        engine, and not marked leaving by the gate (a swap away from it is in
        progress and that poll may predate the eviction)."""
        try:
            if not self._resident_on(engine, key):
                return False
            if gate.is_leaving(key):
                self._note_owner_loaded(gate)
            # The START of the poll that reported `key` loaded: only a poll
            # begun after the new owner was seen loaded proves the swap left
            # `key` alone (a poll begun earlier may predate the eviction).
            return not gate.is_leaving(key, getattr(engine, "state_polled_at", None)
                                       or None)
        except Exception:
            return False

    def _note_owner_loaded(self, gate) -> None:
        """Tell the gate when a poll shows its current owner loaded, so models
        the swap left alone stop counting as leaving one poll later (instead of
        after the new owner's first answer, which can take an hour)."""
        owner = gate.snapshot().get("owner")
        if not owner:
            return
        try:
            engines = list(self.registry.all())
        except Exception:
            return
        for e in engines:
            if getattr(e, "remote", False):
                continue
            if self._resident_on(e, owner):
                # last_ok = when that poll's ANSWER arrived: the owner was
                # loaded no later than this. Any eviction its load made happened
                # before the load began (ensure_vram_for runs first), so it is
                # over too -- whether or not the engine registers a model before
                # its weights are fully in.
                gate.note_owner_loaded(getattr(e, "last_ok", None))

    def _swap_release(self, token) -> None:
        """Synchronous on purpose: called from `finally` blocks that may run while
        the request coroutine is being cancelled — a sync release always completes
        and frees the slot, where an awaited one could be cancelled mid-way and
        strand the slot (blocking every queued swap behind it)."""
        if token is not None:
            try:
                token[0].release(token[1])
            except Exception:
                pass

    # ------------------------------------------------------------ multi-card
    #: How long a multi-card model just admitted counts as holding its cards
    #: before its engine reports it (resident, answering or queued for it) --
    #: and only until that engine answers a poll taken after the admission.
    _MC_CLAIM_GRACE_S = 60.0

    def _mc_nvidia_uuids(self) -> list:
        if getattr(self, "_mc_uuids", None) is None:
            try:
                from codai.frontproxy.gpu_detect import nvidia_gpus
                self._mc_uuids = [g.get("uuid") for g in nvidia_gpus() if g.get("uuid")]
            except Exception:
                self._mc_uuids = []
        return self._mc_uuids

    def _mc_canon(self, selectors) -> frozenset:
        from codai.frontproxy.engine_supervisor import canonical_cards
        if isinstance(selectors, (list, tuple, set, frozenset)):
            selectors = ",".join(str(x) for x in selectors)
        return canonical_cards(selectors or "", self._mc_nvidia_uuids())

    def _mc_cards_of(self, engine) -> frozenset:
        """The physical cards a LOCAL engine owns (canonical ids); empty for a
        cluster node, the system worker or an engine with no card selector."""
        if engine is None or getattr(engine, "remote", False) \
                or getattr(engine, "role", "engine") == "system":
            return frozenset()
        sel = ((getattr(engine, "env", None) or {}).get("CODERAI_ENGINE_GPUS") or "").strip()
        return self._mc_canon(sel) if sel else frozenset()

    def _mc_local_engines(self) -> list:
        try:
            return [e for e in self.registry.all()
                    if not getattr(e, "remote", False)
                    and getattr(e, "role", "engine") != "system"]
        except Exception:
            return []

    def _mc_records(self) -> list:
        """The models.json records that name cards besides their engine's."""
        if not getattr(self, "_models_path", None):
            return []
        self._model_info("\x00")          # refreshes the map on an mtime change
        seen, out = set(), []
        for rec in (getattr(self, "_pins", None) or {}).values():
            if id(rec) in seen or not rec.get("uses_cards") or not rec.get("model_id"):
                continue
            seen.add(id(rec))
            out.append(rec)
        return out

    def _mc_describe(self, key: str, engine, rec: dict, loaded_key=None):
        from codai.frontproxy.multicard import Holder
        own = self._mc_cards_of(engine)
        every = own | self._mc_canon(rec.get("uses_cards") or [])
        if rec.get("evicted_by_cards"):
            ev = self._mc_canon(rec.get("evicted_by_cards")) & every
        else:
            ev = every
        return Holder(key=key, engine=engine, own_cards=own, all_cards=every,
                      evictable_by=frozenset(ev), loaded_key=loaded_key)

    def _mc_holder(self, rec: dict):
        """The multi-card model of ``rec`` as a Holder when it holds its cards:
        loaded on an engine, answering, waiting at the front for its engine, or
        admitted a moment ago. None when it holds nothing."""
        key = (rec.get("model_id") or "").lower()
        if not key:
            return None
        engines = self._mc_local_engines()
        names = {key, rec.get("alias") or key}
        shared_path = (rec.get("path") or "").lower()
        for e in engines:
            for m in (getattr(e, "loaded_models", None) or ()):
                ml = str(m).lower()
                # By id or alias. A file path is not proof: two entries may
                # serve one file (one with the extra card, one without), and
                # the path then means whichever entry was read last.
                if ml in names or (ml != shared_path
                                   and self._model_info(str(m)) is rec):
                    return self._mc_describe(key, e, rec, loaded_key=str(m))
        for e in engines:
            for meta in list((getattr(e, "active", None) or {}).values()):
                if self._queue_key((meta or {}).get("model")) == key:
                    return self._mc_describe(key, e, rec)
        pinned = self._engine_by_name(rec.get("engine")) if rec.get("engine") else None
        waiting = False
        for gate in list((getattr(self, "_swap_gates", None) or {}).values()):
            try:
                snap = gate.snapshot()
            except Exception:
                continue
            if key in (snap.get("running_by") or {}) or any(
                    w.get("key") == key for w in snap.get("waiting") or ()):
                waiting = True
        try:
            for w in self.reqqueue.snapshot():
                if self._queue_key(w.get("model")) == key:
                    waiting = True
                    pinned = pinned or self._engine_by_name(w.get("engine"))
        except Exception:
            pass
        claim = (getattr(self, "_mc_claims", None) or {}).get(key)
        if claim is not None:
            at, ceng = claim
            fresh = (time.monotonic() - at < self._MC_CLAIM_GRACE_S
                     and float(getattr(ceng, "last_ok", 0.0) or 0.0) <= at)
            if fresh:
                return self._mc_describe(key, ceng, rec)
            self._mc_claims.pop(key, None)
        if waiting and pinned is not None:
            return self._mc_describe(key, pinned, rec)
        return None

    def _mc_plan(self, engine, model, recs):
        from codai.frontproxy.multicard import plan_admission
        key = self._queue_key(model)
        rec = self._model_info(model)
        req_mc = self._mc_describe(key, engine, rec) if rec.get("uses_cards") else None
        holders = [h for h in (self._mc_holder(r) for r in recs) if h is not None]
        engines = [(e, self._mc_cards_of(e), bool(getattr(e, "loaded_models", None)))
                   for e in self._mc_local_engines()]
        plan = plan_admission(
            req_key=key, req_engine=engine,
            req_cards=(req_mc.all_cards if req_mc is not None else self._mc_cards_of(engine)),
            req_resident=self._resident_on(engine, key),
            req_multicard=req_mc, holders=holders, engines=engines)
        return plan, req_mc

    async def _multicard_admit(self, engine, model, path, method) -> Optional[str]:
        """Apply the multi-card rules (codai/frontproxy/multicard.py) to a GPU
        request before it goes to ``engine``: evict a multi-card model whose
        card this request needs and may take, clear the cards a multi-card
        model borrows before it loads. Returns None to go ahead, or the reason
        the request must be refused (429, Retry-After 900)."""
        if str(method).upper() != "POST" or not _router.is_gpu_inference_path(path):
            return None
        if engine is None or self._computed_off_this_gpu(engine, model, path):
            return None
        recs = self._mc_records()
        if not recs:
            return None                       # no multi-card model configured
        plan, req_mc = self._mc_plan(engine, model, recs)
        if not (plan.refuse or plan.evict_models or plan.clear_engines):
            # Nothing to evict or refuse: no lock, so a request that touches no
            # multi-card model never waits behind one that is making room.
            if req_mc is not None:
                self.__dict__.setdefault("_mc_claims", {})[req_mc.key] = (
                    time.monotonic(), engine)
            return None
        import asyncio as _a
        if getattr(self, "_mc_lock", None) is None:
            self._mc_lock = _a.Lock()
        async with self._mc_lock:
            # Planned again under the lock: another admission may have changed
            # what holds the cards while this one waited for it.
            plan, req_mc = self._mc_plan(engine, model, recs)
            if plan.refuse:
                print(f"[front] [multi-card] refused {model!r} on {engine.name}: "
                      f"{plan.refuse}", flush=True)
                return plan.refuse
            for eng, h, why in plan.evict_models:
                if not h.loaded_key:
                    why2 = f"'{h.key}' is loading or answering and holds the card"
                    print(f"[front] [multi-card] refused {model!r}: {why2}", flush=True)
                    return why2
                ok, detail = await self._mc_evict_model(eng, h, why)
                if not ok:
                    return f"'{h.key}' could not be released: {detail}"
            for eng, why in plan.clear_engines:
                ok, detail = await self._mc_clear_engine(eng, why)
                if not ok:
                    return f"card of engine '{eng.name}' could not be cleared: {detail}"
            if req_mc is not None:
                self.__dict__.setdefault("_mc_claims", {})[req_mc.key] = (
                    time.monotonic(), engine)
        return None

    def _mc_post_timeout(self):
        return httpx.Timeout(connect=10.0, read=None, write=30.0, pool=30.0)

    async def _mc_post(self, engine, path: str, payload: dict):
        headers = {"x-coderai-internal": getattr(self, "internal_token", None) or ""}
        return await self._lc(engine).post(engine.url + path, json=payload,
                                           headers=headers,
                                           timeout=self._mc_post_timeout())

    async def _mc_evict_model(self, engine, holder, why: str):
        """Ask ``engine`` to unload one multi-card model (it waits for the
        model's answers in flight, bounded by server.gpu_swap_wait_timeout_s)."""
        print(f"[front] [multi-card] evicting '{holder.key}' from {engine.name}: {why}",
              flush=True)
        try:
            r = await self._mc_post(engine, "/internal/evict-model",
                                    {"model": holder.loaded_key, "reason": why})
            d = r.json() if r.status_code == 200 else {}
        except httpx.ConnectError:
            return True, "engine not running"
        except Exception as exc:
            return False, f"request failed: {exc}"
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}"
        if d.get("timed_out"):
            return False, "still answering after the wait limit"
        if d.get("failed") or d.get("ok") is False:
            return False, str(d.get("error") or "eviction failed")
        gone = {holder.loaded_key} | set(d.get("evicted") or ())
        engine.loaded_models = {k for k in (engine.loaded_models or ()) if k not in gone}
        (getattr(self, "_mc_claims", None) or {}).pop(holder.key, None)
        return True, ""

    async def _mc_clear_engine(self, engine, why: str):
        """Ask ``engine`` to free its whole card (every model it holds; a busy
        one finishes its answers first)."""
        print(f"[front] [multi-card] clearing {engine.name}'s card: {why}", flush=True)
        try:
            r = await self._mc_post(engine, "/internal/evict-vram",
                                    {"needed_gb": 1.0e6, "wait": True})
            d = r.json() if r.status_code == 200 else {}
        except httpx.ConnectError:
            return True, "engine not running"
        except Exception as exc:
            return False, f"request failed: {exc}"
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}"
        if d.get("timed_out"):
            return False, "a model there was still answering after the wait limit"
        if d.get("failed") or d.get("ok") is False:
            return False, str(d.get("error") or ", ".join(d.get("failed") or ()) or "refused")
        gone = set(d.get("evicted") or ())
        engine.loaded_models = {k for k in (engine.loaded_models or ()) if k not in gone}
        return True, ""

    @staticmethod
    def _mc_busy_response(reason: str) -> JSONResponse:
        from codai.frontproxy.multicard import BUSY_MESSAGE, RETRY_AFTER_S
        return JSONResponse({"error": BUSY_MESSAGE, "reason": reason},
                            status_code=429,
                            headers={"Retry-After": str(RETRY_AFTER_S)})

    def _model_capacity(self, model: Optional[str]) -> int:
        """Per-model concurrency = its max_instances, falling back to the global
        server default. This is the number of front queue slots for the model."""
        info = self._model_info(model)
        # RunPod-served models run on REMOTE GPUs with their own pod-level scaling
        # (max_pods) — they must bypass the LOCAL global concurrency gate, which
        # exists to protect local VRAM. Return an effectively-unlimited local cap so
        # the front never queues them behind the small local default; RunPod's own
        # max_pods / serverless workers are the real limit.
        if (info.get("backend") or "").lower() == "runpod":
            return 1_000_000
        mi = info.get("max_instances")
        if mi:
            try:
                return max(1, int(mi))
            except (TypeError, ValueError):
                pass
        _models = getattr(self.config, "models", None)
        return max(1, int(getattr(_models, "max_model_instances", 1) or 1))

    def _load_status_enabled(self, model: Optional[str]) -> bool:
        """Whether to emit load-status signals (out-of-band broker `pending`
        keepalives + a non-content SSE status chunk) while a model is loading /
        not ready. Per-model ``load_status_updates`` in models.json wins; else the
        global ``models.load_status_updates`` (default True)."""
        ov = self._model_info(model).get("load_status_updates")
        if ov is not None:
            return bool(ov)
        _models = getattr(self.config, "models", None)
        return bool(getattr(_models, "load_status_updates", True))

    def _wait_status_mode(self, model: Optional[str]) -> str:
        """Resolve the wait-keepalive mode (silent|invisible|visible) for the DIRECT
        streaming path: per-model ``wait_status_mode`` in models.json wins, else the
        global ``models.wait_status_mode`` (default invisible). For back-compat,
        derive from load_status_updates when no mode is set anywhere."""
        ov = self._model_info(model).get("wait_status_mode")
        if not ov:
            ov = getattr(getattr(self.config, "models", None), "wait_status_mode", None)
        if not ov:
            ov = "invisible" if self._load_status_enabled(model) else "silent"
        ov = str(ov).strip().lower()
        return ov if ov in ("silent", "invisible", "visible") else "invisible"

    @staticmethod
    def _peek_stream(body_bytes) -> bool:
        try:
            import json as _j
            return bool((_j.loads(body_bytes or b"{}") or {}).get("stream"))
        except Exception:
            return False

    @staticmethod
    def _peek_thinking(body_bytes) -> bool:
        """Best-effort detection of whether reasoning/thinking is requested, so the
        wait keepalive can use the reasoning channel (no content pollution)."""
        try:
            import json as _j
            d = _j.loads(body_bytes or b"{}") or {}
        except Exception:
            return False
        if d.get("enable_thinking") is True or d.get("thinking") is True:
            return True
        if d.get("reasoning_effort") or d.get("reasoning"):
            return True
        ctk = d.get("chat_template_kwargs")
        if isinstance(ctk, dict) and ctk.get("enable_thinking"):
            return True
        return False

    def _queue_max_waiting(self) -> int:
        self._refresh_config_if_changed()
        return max(0, int(getattr(self.config.server, "queue_max_size", 6) or 0))

    def _refresh_config_if_changed(self) -> None:
        """Re-read config.json into self.config (in place) when it changes, so the
        front's config-derived endpoints reflect a settings save (which the engine
        persists) without a restart. Cheap: only acts on an mtime change."""
        if not self._config_path:
            return
        import os
        try:
            mtime = os.path.getmtime(self._config_path)
        except OSError:
            return
        if mtime == self._config_mtime:
            return
        self._config_mtime = mtime
        try:
            from codai.config import ConfigManager
            cm = ConfigManager(self._config_dir)
            cm.load()
            new = cm.config
            for f in ("server", "backend", "models", "offload", "vulkan", "image",
                      "whisper", "archive", "thermal", "jobs", "enhance", "ds4", "colibri",
                      "k3", "ktransformers", "vllm",
                      # The front's burst-to-RunPod path reads config.runpod, and
                      # `remotes` decides capability routing: without these a
                      # settings save reached neither until a restart.
                      "runpod", "remotes", "cluster",
                      "compaction", "broker", "system_prompt", "tools_closer_prompt",
                      "grammar_guided", "parser", "tmp_dir"):
                if hasattr(new, f):
                    setattr(self.config, f, getattr(new, f))
            self.default_engine = getattr(self.config.server, "default_engine", None)
        except Exception:
            pass

    def _required_cap(self, path: str, model: Optional[str]) -> Optional[str]:
        ds4 = getattr(self.config, "ds4", None)
        colibri = getattr(self.config, "colibri", None)
        k3 = getattr(self.config, "k3", None)
        kt = getattr(self.config, "ktransformers", None)
        vllm = getattr(self.config, "vllm", None)
        # Both llama-server engines. These were missing, so a model routed by a
        # configured `model_id` alias (rather than by an explicit backend pin)
        # resolved to no capability here and was left unassigned.
        lsrv = getattr(self.config, "llamasrv", None)
        lsrv_fork = getattr(self.config, "llamampere", None)
        info = self._model_info(model)
        cap = _router.required_capability(
            model, path=path,
            backend=info.get("backend"),
            ds4_model_id=getattr(ds4, "model_id", None) if ds4 else None,
            ds4_enabled=bool(getattr(ds4, "enabled", False)) if ds4 else False,
            colibri_model_id=getattr(colibri, "model_id", None) if colibri else None,
            colibri_enabled=bool(getattr(colibri, "enabled", False)) if colibri else False,
            k3_model_id=getattr(k3, "model_id", None) if k3 else None,
            k3_enabled=bool(getattr(k3, "enabled", False)) if k3 else False,
            kt_model_id=getattr(kt, "model_id", None) if kt else None,
            kt_enabled=bool(getattr(kt, "enabled", False)) if kt else False,
            vllm_model_id=getattr(vllm, "model_id", None) if vllm else None,
            vllm_enabled=bool(getattr(vllm, "enabled", False)) if vllm else False,
            llamasrv_model_id=getattr(lsrv, "model_id", None) if lsrv else None,
            llamasrv_enabled=bool(getattr(lsrv, "enabled", False)) if lsrv else False,
            llamampere_model_id=(getattr(lsrv_fork, "model_id", None)
                                    if lsrv_fork else None),
            llamampere_enabled=(bool(getattr(lsrv_fork, "enabled", False))
                                   if lsrv_fork else False))
        # The name heuristic can't see that a bare alias (e.g. '…-q4_k_m', no
        # literal 'gguf') backs a .gguf file, so it falls through to
        # 'transformers' (CUDA-only) and the request never reaches a Vulkan/AMD
        # engine. Correct it from the model's configured path. (whisper/ds4 take
        # precedence above and are left untouched.)
        if cap == "transformers":
            mpath = (info.get("path") or "").lower()
            if mpath.endswith(".gguf"):
                cap = "gguf"
        return cap

    @staticmethod
    def _peek_model(body: bytes, content_type: str) -> Optional[str]:
        ct = (content_type or "").lower()
        if not body:
            return None
        if "application/json" in ct:
            try:
                return (json.loads(body) or {}).get("model")
            except Exception:
                return None
        # multipart/form-data (audio transcriptions/translations, image edits):
        # the `model` is a small text field. Extract it WITHOUT fully parsing the
        # body — it carries the (up to 100MB) uploaded file. Routing needs the
        # model to honour its engine pin (e.g. a whisper-server pinned to radeon);
        # without it the request routes by capability alone and can land on an
        # engine that has no whisper-server registered → "Invalid model size".
        if "multipart/form-data" in ct:
            return FrontProxy._peek_model_multipart(body)
        return None

    @staticmethod
    def _peek_model_multipart(body: bytes) -> Optional[str]:
        """Pull the value of the `model` form field out of a multipart body.

        Anchors on the part header ``Content-Disposition: … name="model"`` and
        reads the value up to the next CRLF. A ``bytes.find`` for a short needle
        over the whole body is C-fast even at 100MB, and the file part's own
        ``name="file"`` never matches this anchor."""
        try:
            marker = body.find(b'name="model"\r\n')
            if marker == -1:
                marker = body.find(b'name="model"')
                if marker == -1:
                    return None
            sep = body.find(b"\r\n\r\n", marker)
            if sep == -1:
                return None
            start = sep + 4
            end = body.find(b"\r\n", start)
            if end == -1:
                return None
            val = body[start:end].decode("utf-8", "replace").strip()
            return val or None
        except Exception:
            return None

    # High-frequency dashboard pollers: serve with a short timeout and a graceful
    # fallback so a momentarily-blocked engine loop can never hang the web UI.
    _POLL_PATHS = {"/admin/api/tasks", "/admin/api/system-stats"}

    async def poll(self, request: Request) -> Response:
        prim = self.registry.primary()
        if prim is None:
            return JSONResponse({"engine": "down", "tasks": [], "queue": []})
        is_tasks = request.url.path.rstrip("/").endswith("/tasks")
        # If the primary is mid-generation, don't poke it (the call would just burn
        # the timeout). Serve the merged/synthesized task list from the front's
        # last-good cache + live in-flight tracking — no engine hit during work.
        if is_tasks and int(getattr(prim, "inflight", 0) or 0) > 0:
            # In-flight: try a SHORT poll FIRST. An image/diffusers generation
            # releases the GIL, so the engine can still answer with the REAL
            # step/total progress (otherwise the task page only shows "working…").
            # Only fall back to the synthesized list when the engine is genuinely
            # GIL-bound (text gen) and the quick poll times out — keeping the page
            # responsive either way.
            try:
                headers = self._filter_headers(request.headers, _DROP_REQ)
                r = await self._short.get(
                    prim.url + request.url.path, headers=headers,
                    params=request.query_params,
                    timeout=httpx.Timeout(connect=2.0, read=1.5, write=2.0, pool=2.0))
                if r.status_code == 200:
                    data = r.json()
                    _ptasks = data.get("tasks") or []
                    self._primary_tasks_cache = _ptasks
                    self._primary_tasks_at = time.monotonic()
                    data["tasks"] = self._merge_engine_tasks(prim, _ptasks)
                    data["cooling_engines"] = self._cooling_engines()
                    return JSONResponse(data)
            except Exception:
                pass
            ptasks = (self._primary_tasks_cache or []) \
                if (time.monotonic() - self._primary_tasks_at) < 120 else []
            return JSONResponse({"engine": "busy", "stale": True,
                                 "tasks": self._merge_engine_tasks(prim, ptasks),
                                 "cooling_engines": self._cooling_engines(),
                                 "queue": []})
        try:
            headers = self._filter_headers(request.headers, _DROP_REQ)
            r = await self._short.get(prim.url + request.url.path, headers=headers,
                                      params=request.query_params)
            if is_tasks and r.status_code == 200:
                try:
                    data = r.json()
                    _ptasks = data.get("tasks") or []
                    # Cache the primary's live task list as last-good, so when a later
                    # poll times out (engine GIL-busy generating) we can still show its
                    # running work instead of dropping it from the page.
                    self._primary_tasks_cache = _ptasks
                    self._primary_tasks_at = time.monotonic()
                    data["tasks"] = self._merge_engine_tasks(prim, _ptasks)
                    data["cooling_engines"] = self._cooling_engines()
                    return JSONResponse(data)
                except Exception:
                    pass
            return Response(content=r.content, status_code=r.status_code,
                            headers=dict(self._filter_headers(r.headers, _DROP_RESP)),
                            media_type=r.headers.get("content-type"))
        except Exception:
            # Engine busy (event loop blocked by GIL-heavy work) — don't hang the UI.
            # Fall back to the last-good primary task list (recent) so a running
            # generation stays visible while the engine can't answer the poll, plus
            # the running tasks the supervisor saw on the other engines.
            ptasks = []
            if is_tasks and (time.monotonic() - self._primary_tasks_at) < 120:
                ptasks = self._primary_tasks_cache or []
            tasks = self._merge_engine_tasks(prim, ptasks) if is_tasks else []
            return JSONResponse({"engine": "loading", "stale": True,
                                 "tasks": tasks, "queue": []})

    @staticmethod
    def _has_cred(request: Request) -> bool:
        """Light auth: a session cookie or bearer token is merely PRESENT. Used for
        low-sensitivity, front-served telemetry (GPU stats, engine status tiles) that
        must stay live even while the primary engine is busy generating — full session
        validation round-trips to that (possibly saturated) engine, which would make
        the dashboard's own status panels vanish exactly when you want to watch them.

        The session cookie is port-specific (``session_<port>``) so two instances on
        the same host don't clobber each other's cookie, so accept any ``session`` /
        ``session_*`` cookie — matching the engine's get_current_user. Checking only
        the literal ``session`` name 401'd every front-served telemetry call."""
        for k in request.cookies:
            if k == "session" or k.startswith("session_"):
                return True
        return request.headers.get("authorization", "").lower().startswith("bearer ")

    async def is_admin(self, request: Request) -> bool:
        """Authorize a front-handled admin action by validating the caller's session
        against the primary engine (which owns sessions). 200 → authorized.

        Probes the engine's /admin/api/whoami (admin-gated). NOTE: do not point this
        at /admin/api/status — that route is front-only (removed from the engine in
        def78c1), so probing it on the engine 404s and silently fails every
        front-handled admin action (model load/unload, engine mgmt)."""
        prim = self.registry.primary()
        if prim is None:
            return False
        try:
            headers = self._filter_headers(request.headers, _DROP_REQ)
            r = await self._short.get(prim.url + "/admin/api/whoami", headers=headers)
            return r.status_code == 200
        except Exception:
            return False

    async def gpu_stats(self, request: Request) -> Response:
        """Serve per-card GPU stats (util/VRAM/temperature) FROM THE FRONT, using the
        torch-free gpu_detect enumeration (nvidia-smi + AMD sysfs). This keeps the
        dashboard's temps/stats live even when an engine is saturated generating —
        previously /admin/api/gpu-stats fell through to the generic proxy and blocked
        on the busy engine, hanging the whole UI. Run in a thread so the subprocess
        (nvidia-smi) never blocks the front's event loop. Auth is light on purpose:
        GPU telemetry is low-sensitivity, and full session validation lives on the
        (possibly busy) engine, which would defeat the point — so we only require a
        session cookie or bearer token to be present."""
        if not self._has_cred(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        import asyncio
        from codai.frontproxy.gpu_detect import gpu_stats as _gpu_stats
        try:
            cards = await asyncio.to_thread(_gpu_stats)
        except Exception as exc:
            return JSONResponse({"cards": [], "error": str(exc)})
        return JSONResponse({"cards": cards})

    async def system_stats(self, request: Request) -> Response:
        """CPU/GPU/RAM/VRAM telemetry for the Tasks header, built on the FRONT
        (psutil + torch-free gpu_detect) so it stays live while an engine is busy
        generating. Run in a thread so the brief CPU sample never blocks the loop."""
        if not self._has_cred(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        import asyncio
        try:
            return JSONResponse(await asyncio.to_thread(self._build_system_stats))
        except Exception as exc:
            return JSONResponse({"cpu": {}, "gpu": {}, "ram": None, "vram": None,
                                 "error": str(exc)})

    @staticmethod
    def _build_system_stats() -> dict:
        cpu = {"util": None, "temp": None, "cores": None}
        ram = None
        try:
            import psutil
            cores = psutil.cpu_count() or 1
            cpu["cores"] = cores
            # System-wide load sampled briefly, scaled to the per-core sum the tile
            # expects (0..cores*100).
            avg = psutil.cpu_percent(interval=0.15)
            cpu["util"] = round((avg or 0.0) * cores / 100.0 * 100.0, 1)
            try:
                temps = psutil.sensors_temperatures() or {}
                for key in ("k10temp", "coretemp", "zenpower", "cpu_thermal"):
                    if temps.get(key):
                        cpu["temp"] = max(t.current for t in temps[key]
                                          if t.current is not None)
                        break
            except Exception:
                pass
            vm = psutil.virtual_memory()
            ram = {"used": round(vm.used / 1e9, 2), "total": round(vm.total / 1e9, 2),
                   "percent": vm.percent}
        except Exception:
            pass
        gpu = {"util": None, "temp": None, "name": None}
        vram = None
        try:
            from codai.frontproxy.gpu_detect import gpu_stats as _gs
            cards = _gs()
            if cards:
                utils = [c.get("util") for c in cards if c.get("util") is not None]
                temps = [c.get("temp") for c in cards if c.get("temp") is not None]
                gpu["util"] = round(sum(utils) / len(utils), 1) if utils else None
                gpu["temp"] = max(temps) if temps else None
                gpu["name"] = (cards[0]["name"] if len(cards) == 1
                               else f"{len(cards)} GPUs")
                used = sum((c.get("mem_used") or 0) for c in cards)
                total = sum((c.get("mem_total") or 0) for c in cards)
                if total:
                    vram = {"used": round(used, 2), "total": round(total, 2),
                            "free": round(total - used, 2),
                            "percent": round(used / total * 100, 1),
                            "gpu": gpu["name"]}
        except Exception:
            pass
        return {"cpu": cpu, "gpu": gpu, "ram": ram, "vram": vram}

    async def batch(self, request: Request) -> Response:
        """Fan out several engine GET reads CONCURRENTLY (server-side) and return
        them in one response.

        A page that needs ~10 ``/admin/api/*`` reads otherwise fires ~10 browser
        requests; the browser caps ~6 connections per host, so during a generation
        (engine event loop GIL-busy) the stuck requests saturate that limit and the
        whole page freezes. Here the front issues all of them at once over its own
        (un-capped) connection pool, each individually bounded, so the browser makes
        ONE request and a slow/blocked sub-call returns an error marker without
        holding up the rest. Body: {"paths": ["/admin/api/models", …]}. Returns
        {"results": {path: {status, json|text|error, stale?}}}."""
        if not self._has_cred(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        try:
            payload = await request.json()
            paths = payload.get("paths") or []
        except Exception:
            paths = []
        prim = self.registry.primary()
        if prim is None or not isinstance(paths, list) or not paths:
            return JSONResponse({"results": {}})
        headers = self._filter_headers(request.headers, _DROP_REQ)
        _bound = httpx.Timeout(connect=10.0, read=12.0, write=12.0, pool=12.0)

        async def _one(p):
            if (not isinstance(p, str) or "/admin/api/" not in p
                    or "stream" in p):
                return p, {"status": 400, "error": "unsupported path"}
            try:
                r = await self._long.request("GET", prim.url + p, headers=headers,
                                             timeout=_bound)
                ctype = (r.headers.get("content-type") or "").lower()
                out = {"status": r.status_code}
                if "application/json" in ctype:
                    try:
                        out["json"] = r.json()
                    except Exception:
                        out["text"] = r.text
                else:
                    out["text"] = r.text
                return p, out
            except Exception:
                return p, {"status": 503, "error": "engine busy (generating)",
                           "stale": True}

        import asyncio as _asyncio
        # Cap fan-out width so a pathological request can't spawn unbounded calls.
        pairs = await _asyncio.gather(*[_one(p) for p in paths[:24]])
        return JSONResponse({"results": dict(pairs)})

    def _canonical_loaded(self, keys) -> list:
        """Map an engine's loaded-model keys to canonical model ids, deduped.

        A model can be resident under several keys — its real id/path, the
        auto-derived gguf stem, an explicit alias, a type-prefixed key (``audio:`` …).
        Resolve each to the model's configured id so the loaded-model list shows each
        model once, by its actual id rather than an alias."""
        seen: dict = {}
        for k in sorted(keys):
            canon = (self._model_info(k).get("model_id") or k)
            seen.setdefault(canon, None)
        return list(seen.keys())

    def _canonical_info(self, loaded_info) -> dict:
        """loaded_info entries keyed by CANONICAL model id (same mapping as
        _canonical_loaded), deduping the several key forms one resident model
        reports under; keeps the largest footprint among duplicates."""
        out: dict = {}
        for m in (loaded_info or []):
            if not isinstance(m, dict):
                continue
            k = str(m.get("model") or "")
            canon = (self._model_info(k).get("model_id") or k)
            prev = out.get(canon)
            if prev is None or (m.get("vram_gb") or 0) > (prev.get("vram_gb") or 0):
                out[canon] = {**m, "model": canon}
        return out

    def engines_list(self) -> list:
        out = []
        for e in self.registry.all():
            if getattr(e, "role", "engine") == "system":
                continue   # the cache/downloads worker isn't a GPU engine tile
            try:
                pid = e.proc.pid if e.proc else None
            except Exception:
                pid = None
            out.append({"id": e.id, "name": e.name, "backend": e.backend,
                        "gpu": e.gpu, "healthy": e.healthy, "primary": e.primary,
                        # running | starting | stopped | down. "stopped" is an
                        # on-demand engine with nothing to do: not an error.
                        "state": e.state(),
                        "on_demand": bool(getattr(e, "on_demand", False)),
                        "vram": e.vram, "cooling": bool(e.cooling),
                        "temp": getattr(e, "therm_temp", None),
                        "thermal_paused": bool(getattr(e, "therm_paused", False)),
                        "thermal_frozen": bool(getattr(e, "therm_sigstopped", False)),
                        "loaded_models": self._canonical_loaded(e.loaded_models),
                        "loaded_info": self._canonical_info(
                            getattr(e, "loaded_info", None)),
                        "inflight": int(getattr(e, "inflight", 0) or 0),
                        "processing": (int(getattr(e, "inflight", 0) or 0) > 0
                                       or bool(getattr(e, "loading", None))),
                        "pid": pid,
                        "capabilities": sorted(e.capabilities or ()),
                        "remote": bool(getattr(e, "remote", False)),
                        "discovered": bool(getattr(e, "discovered", False)),
                        "url": e.url if getattr(e, "remote", False) else "",
                        "node_engines": list(getattr(e, "node_engines", []) or []),
                        "rpc_servers": list(getattr(e, "rpc_servers", []) or []),
                        "last_error": getattr(e, "last_error", "") or "",
                        "assigned_models": sorted(e.assigned_models or ())})
        return out

    def _running_models(self) -> list:
        """Canonical ids of models currently SERVING a request, from the front's
        own in-flight tracking (engine.active). Front-native, so it's accurate even
        while the engine is too busy to answer its own status."""
        running = set()
        for e in self.registry.all():
            for _rid, m in list((e.active or {}).items()):
                mid = m.get("model")
                if mid:
                    running.add(self._model_info(mid).get("model_id") or mid)
        return sorted(running)

    async def model_loaded_status(self, request: Request):
        """Loaded-model status, served from the FRONT's own state.

        The front issues every load/unload and the supervisor keeps each engine's
        resident set in the registry (refreshed by the cheap engine-state poll that
        answers even mid-generation), so ``loaded`` + ``running`` come from the front
        with no engine round-trip. Richer per-model instance detail (instances /
        configured_max) is synced from the engine ONLY when it's idle — never adding
        load during generation — and cached for use while it's busy."""
        running = self._running_models()
        loaded = set()
        for e in self.registry.all():
            if getattr(e, "role", "engine") == "system":
                continue
            loaded |= set(e.loaded_models or [])
        data = {
            "loaded": sorted(self._canonical_loaded(loaded)),
            "running": running,
            "instances": self._mls_cache.get("instances", {}),
            "configured_max": self._mls_cache.get("configured_max", {}),
        }
        prim = self.registry.primary()
        # Sync instance detail only when the primary is idle (inflight == 0).
        if prim is not None and int(getattr(prim, "inflight", 0) or 0) == 0:
            try:
                headers = self._filter_headers(request.headers, _DROP_REQ)
                r = await self._short.get(prim.url + request.url.path, headers=headers,
                                          params=request.query_params)
                if r.status_code == 200:
                    ed = r.json()
                    if isinstance(ed, dict):
                        self._mls_cache = {
                            "instances": ed.get("instances", {}) or {},
                            "configured_max": ed.get("configured_max", {}) or {}}
                        data["instances"] = self._mls_cache["instances"]
                        data["configured_max"] = self._mls_cache["configured_max"]
                        merged = loaded | set(ed.get("loaded") or [])
                        data["loaded"] = sorted(self._canonical_loaded(merged))
            except Exception:
                pass
        return JSONResponse(data)

    #: Admin actions a node accepts from a head, keyed by the head-side admin path.
    _NODE_ADMIN_PATHS = {"/admin/api/model-load": "/cluster/model-load",
                         "/admin/api/model-unload": "/cluster/model-unload"}

    async def _forward_to_engine(self, request: Request, engine, body: bytes):
        """Re-issue an admin POST verbatim to a specific engine and relay its reply.

        A cluster node has no session of ours: the few admin actions it takes
        from a head (load/unload) go to its token-guarded /cluster/ twins."""
        send_headers = self._filter_headers(request.headers, _DROP_REQ)
        path = request.url.path
        if getattr(engine, "remote", False):
            path = self._NODE_ADMIN_PATHS.get(path)
            if path is None:
                return JSONResponse(
                    {"detail": f"{request.url.path} is not something a node takes "
                               f"from a head — do it on {engine.name}'s own admin page"},
                    status_code=501)
        # Counted in flight like any proxied request: an admin load can run for
        # minutes, and an on-demand engine must not be stopped under it.
        _rid = engine.enter_request(None)
        try:
            r = await self._lc(engine).request(
                request.method, engine.url + path,
                headers=self._eh(engine, send_headers), params=request.query_params,
                content=body or b"")
        except Exception as exc:
            return JSONResponse(
                {"detail": f"engine {engine.name} unreachable: {exc}"}, status_code=502)
        finally:
            engine.exit_request(_rid)
        return Response(content=r.content, status_code=r.status_code,
                        headers=dict(self._filter_headers(r.headers, _DROP_RESP)),
                        media_type=r.headers.get("content-type"))

    @staticmethod
    def _key_matches_path(key: str, path: str) -> bool:
        from codai.frontproxy.registry import _short_stem
        return (key == path or key.endswith(f":{path}")
                or key.endswith(path.split("/")[-1])
                or _short_stem(key) == _short_stem(path))

    def _engine_by_name(self, name: Optional[str]):
        if not name:
            return None
        for e in self.registry.all():
            if e.name == name:
                return e
        return None

    async def model_unload(self, request: Request):
        """Route an admin model-unload to the engine that actually has the model
        loaded. Unload is otherwise proxied to the primary, which doesn't hold a
        model loaded on a secondary engine and reports it as never-loaded."""
        if not await self.is_admin(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        body = await request.body()
        try:
            path = (json.loads(body or b"{}") or {}).get("path", "")
        except Exception:
            path = ""
        target = None
        if path:
            for e in self.registry.all():
                if any(self._key_matches_path(k, path) for k in e.loaded_models):
                    target = e
                    break
        if target is None:
            target = self.registry.primary()
        if target is None:
            return JSONResponse({"detail": "No engine available"}, status_code=503)
        resp = await self._forward_to_engine(request, target, body)
        # The front issues the unload, so it updates its OWN resident-model list
        # immediately (the supervisor's engine-state poll later reconciles) — the
        # models page reflects it at once instead of waiting a poll cycle.
        if path and 200 <= getattr(resp, "status_code", 500) < 300:
            target.loaded_models = {k for k in target.loaded_models
                                    if not self._key_matches_path(k, path)}
        return resp

    async def model_load(self, request: Request):
        """Route an admin model-load to the model's pinned engine (or one that's
        already serving it), so loading a secondary-engine model from the UI lands
        on the right engine instead of always the primary."""
        if not await self.is_admin(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        body = await request.body()
        try:
            path = (json.loads(body or b"{}") or {}).get("path", "")
        except Exception:
            path = ""
        target = None
        if path:
            # Already loaded somewhere? Reuse that engine.
            for e in self.registry.all():
                if any(self._key_matches_path(k, path) for k in e.loaded_models):
                    target = e
                    break
            # Otherwise honour the model's engine pin from models.json.
            if target is None:
                target = self._engine_by_name(self._pin_for(path))
            if target is None:
                # The engine the front ASSIGNED it to -- which may be a stopped
                # on-demand engine: start it rather than load on the primary.
                _owner = self.registry.engine_owning(path)
                if _owner is not None and getattr(_owner, "on_demand", False):
                    target = _owner
        if target is not None and self._engine_waiting(target):
            await self._engine_up(target, f"load of {path}")
        if target is None or not target.healthy:
            target = self.registry.primary()
        if target is None:
            return JSONResponse({"detail": "No engine available"}, status_code=503)
        resp = await self._forward_to_engine(request, target, body)
        # Front-maintained resident list: mark the model loaded on its engine as
        # soon as the load succeeds (supervisor poll reconciles the exact keys).
        if path and 200 <= getattr(resp, "status_code", 500) < 300:
            target.loaded_models = set(target.loaded_models) | {path}
        return resp

    async def task_action(self, request: Request) -> Response:
        """Per-task actions (cancel / interrupt / pause / resume / restart, and
        DELETE remove) must reach the engine that OWNS the task. A task can run on
        ANY engine (or the system worker, for downloads), so the catch-all's
        always-the-primary routing makes a task on another engine read 'Task not
        found'. Front-only synthetic Tasks-page entries have no engine task at all.

        Resolve it here: handle the front-synthetic ids, else fan the request out to
        every engine — each validates the same session cookie (HMAC), so the engine
        that owns the task acts on it and the rest 404; the first success wins."""
        if not await self.is_admin(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        # The task id is the last or second-to-last path segment (…/{id} for DELETE,
        # …/{id}/{action} for POST).
        parts = [p for p in request.url.path.split("/") if p]
        task_id = parts[-1] if request.method == "DELETE" else (
            parts[-2] if len(parts) >= 2 else "")
        # Front-only synthetic entries (see _merge_engine_tasks): no engine task.
        if task_id.startswith("queued-"):
            # A front-queued (not-yet-running) request is owned by the waiting client
            # coroutine; it drops out when that client disconnects. There's nothing
            # to cancel on an engine.
            return JSONResponse(
                {"detail": "Queued request — it cancels when the client disconnects."},
                status_code=409)
        if task_id.startswith(("inflight-", "loading-")):
            return JSONResponse({"detail": "Task not found"}, status_code=404)
        # Real task id: fan out to every live engine (incl. the system worker, which
        # owns download/cache tasks). First 2xx wins; otherwise relay the last reply.
        body = await request.body()
        last = None
        for e in self.registry.all():
            if not e.is_alive():
                continue
            resp = await self._forward_to_engine(request, e, body)
            code = getattr(resp, "status_code", 502)
            if 200 <= code < 300:
                return resp
            last = resp
        return last if last is not None else JSONResponse(
            {"detail": "Task not found"}, status_code=404)

    async def _stream_with_keepalive(self, request: Request, engine, path: str,
                                     body_bytes: bytes, model, mode: str,
                                     thinking: bool):
        """Direct streaming inference with a wait-keepalive so the client doesn't
        time out while a front queue slot is acquired and the engine loads the model.

        Mirrors broker_execute_stream but returns a StreamingResponse: commit to a
        200 text/event-stream up front, emit keepalive chunks (per ``mode`` /
        ``thinking``) while waiting, then relay the engine's real SSE; end the stream
        cleanly if the engine dies mid-flight."""
        import json as _json
        import asyncio as _asyncio
        import time as _t

        def _ka(msg: str) -> bytes:
            # "silent" still keeps the connection alive — but as an SSE COMMENT
            # (a ':' line), which keeps the socket/stream open without emitting any
            # chat.completion.chunk (no event for parsers, no content, no metadata).
            if mode == "silent":
                return (": " + msg + "\n\n").encode()
            if thinking:
                delta = {"reasoning_content": msg}
            elif mode == "visible":
                delta = {"content": msg}
            else:                       # invisible
                delta = {"content": ""}
            return ("data: " + _json.dumps({
                "id": "chatcmpl-wait", "object": "chat.completion.chunk",
                "created": int(_t.time()), "model": model or "",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                "x_queue_info": {"status": "loading", "message": msg},
            }) + "\n\n").encode()

        send_headers = self._filter_headers(request.headers, _DROP_REQ)
        _KA = 3.0            # keepalive cadence while waiting
        _MAX_TRIES = 6
        _RETRY = 5.0
        _RETRY_STATUS = {425, 429, 500, 502, 503, 504}

        def _granted(fut) -> bool:
            return fut.done() and not fut.cancelled() and fut.exception() is None

        async def _gen():
            _qkey = None
            _acq = None
            _rid = None
            _status = 502
            _started = _t.time()
            rp_resp = None
            _swap_tok = None
            _swap_acq = None
            try:
                # 0. Shared-GPU swap gate: if a different model owns the card, wait
                #    for the swap (keepalive so the client doesn't time out).
                _gate = (None if self._computed_off_this_gpu(engine, model, path)
                         else self._swap_gate_for(engine))
                if _gate is not None:
                    _skey = self._swap_owner_key(engine, model, path)
                    _swap_acq = _asyncio.ensure_future(_gate.acquire(
                        _skey, resident=self._swap_resident(engine, _skey, _gate)))
                    while True:
                        try:
                            await _asyncio.wait_for(_asyncio.shield(_swap_acq),
                                                    timeout=_KA)
                            _swap_tok = (_gate, _skey)
                            break
                        except _asyncio.TimeoutError:
                            yield _ka("waiting for GPU (another model is finishing)")
                # 1. Front per-model queue slot (text only) — keepalive while waiting.
                if (self._queues_at_front(path, model)
                        and not self._computed_off_this_gpu(engine, model, path)):
                    _qkey = self._queue_key(model)
                    _slot_held = False
                    # `on_busy`: if there is no free local slot RIGHT NOW, burst
                    # rather than queue behind the running generation. Nothing has
                    # been emitted yet, so a burst that cannot be opened falls
                    # through to the normal wait below.
                    if self._spill_on_busy(model):
                        _slot_held = await self.reqqueue.try_acquire(
                            _qkey, self._model_capacity(model))
                        if not _slot_held:
                            _spilled = False
                            async for _chunk in self._spill_chunks(
                                    model, "on_busy", path, body_bytes):
                                _spilled = True
                                yield _chunk
                            if _spilled:
                                # No local slot was ever taken — clear the key so
                                # the cleanup below does not release one, which
                                # would hand a phantom slot to the next waiter.
                                _qkey = None
                                return
                    if not _slot_held:
                        _acq = _asyncio.ensure_future(self.reqqueue.acquire(
                            _qkey, self._model_capacity(model), self._queue_max_waiting(),
                            rid=engine.name + ":" + (model or ""), model=model or "",
                            engine=engine.name))
                        while True:
                            try:
                                await _asyncio.wait_for(_asyncio.shield(_acq), timeout=_KA)
                                break
                            except _asyncio.TimeoutError:
                                yield _ka("queued — waiting for a free slot")
                            except QueueFull:
                                yield (b'data: {"error":"Server busy: the generation '
                                       b'queue is full, please retry shortly."}\n\n')
                                return
                    # slot held now (granted immediately, or after the wait)

                _rid = engine.enter_request(
                    {"model": model or "", "kind": self._task_kind(path), "path": path})

                # 2. Send to the engine; retry on not-ready (model still loading),
                #    keepalive between attempts.
                for _attempt in range(_MAX_TRIES):
                    _last = (_attempt >= _MAX_TRIES - 1)
                    # An on-demand engine still starting: keepalive until it
                    # answers (bounded by server.engine_start_timeout_s).
                    if self._engine_waiting(engine):
                        _up = _asyncio.ensure_future(
                            self._engine_up(engine, f"request for {model or path}"))
                        try:
                            while not _up.done():
                                yield _ka("starting engine " + engine.name)
                                await _asyncio.wait({_up}, timeout=_KA)
                        finally:
                            if not _up.done():
                                _up.cancel()
                    try:
                        rp_req = self._lc(engine).build_request(
                            "POST", engine.url + path, headers=self._eh(engine, send_headers),
                            params=request.query_params, content=body_bytes)
                        rp_resp = await self._lc(engine).send(rp_req, stream=True)
                    except Exception as exc:
                        if not _last:
                            yield _ka("engine starting up")
                            await _asyncio.sleep(_RETRY)
                            continue
                        yield ('data: {"error":"engine#%s unreachable: %s"}\n\n'
                               % (engine.id, exc)).encode()
                        return
                    _status = rp_resp.status_code
                    if _status in _RETRY_STATUS and not _last:
                        try:
                            await rp_resp.aclose()
                        except Exception:
                            pass
                        yield _ka("model loading")
                        await _asyncio.sleep(_RETRY)
                        continue
                    break

                # 3. Relay the real stream, counting tokens for the Tasks page.
                if rp_resp is not None:
                    _m = (engine.active or {}).get(_rid)
                    t0 = _t.monotonic(); ntok = 0; last = 0.0
                    try:
                        async for raw in rp_resp.aiter_raw():
                            ntok += raw.count(b"data:")
                            now = _t.monotonic()
                            if now - last >= 0.5:
                                last = now; dt = now - t0
                                if _m is not None:
                                    _m["step"] = ntok
                                    _m["rate"] = round(ntok / dt, 1) if dt > 0 else 0.0
                            yield raw
                    except httpx.HTTPError as exc:
                        print(f"[front] upstream engine#{engine.id} ({engine.name}) "
                              f"closed the stream early on {path}: {exc!r}", flush=True)
            finally:
                if rp_resp is not None:
                    try:
                        await rp_resp.aclose()
                    except Exception:
                        pass
                # Cancel a still-pending queue acquire (client gave up mid-wait); the
                # queue drops the waiter on cancellation.
                if _acq is not None and not _acq.done():
                    _acq.cancel()
                if _rid is not None:
                    engine.exit_request(_rid)
                # Only a slot that was granted: a refused acquire (queue full) is
                # done too, and releasing for it let one request too many run.
                if _qkey is not None and (_acq is None or _granted(_acq)):
                    try:
                        await self.reqqueue.release(_qkey)
                    except Exception:
                        pass
                # Release / cancel the shared-GPU swap slot.
                if _swap_acq is not None and not _swap_acq.done():
                    _swap_acq.cancel()
                elif _swap_acq is not None and _swap_tok is None and _granted(_swap_acq):
                    _swap_tok = (_gate, _skey)      # granted as the client left
                self._swap_release(_swap_tok)
                if _router.is_inference_path(path):
                    self._record_activity(model, self._task_kind(path), _status, _started,
                                          engine=engine, headers=request.headers)

        return ManagedStream(_gen(), status_code=200,
                             media_type="text/event-stream")

    def _cooling_engines(self) -> list:
        """Which engines are in thermal cooldown right now (for the Tasks banner).

        Covers both a locally-reported cooldown (engine.cooling, from the engine's
        own checkpoint loop) and a front-driven supervisor pause (engine.therm_paused)
        — the latter matters when the engine is SIGSTOPped and can't report at all."""
        out = []
        for e in self.registry.all():
            if e.cooling:
                out.append({"engine": e.name, "gpu": e.cooling.get("gpu"),
                            "cpu": e.cooling.get("cpu"),
                            "message": e.cooling.get("message")})
            elif getattr(e, "therm_paused", False):
                out.append({
                    "engine": e.name, "gpu": getattr(e, "therm_temp", None),
                    "cpu": None,
                    "message": ("thermal pause (frozen)"
                                if getattr(e, "therm_sigstopped", False)
                                else "thermal pause")})
        return out

    @staticmethod
    def _task_kind(path: str) -> str:
        """Coarse task kind from the inference path, for synthesized in-flight tasks."""
        p = (path or "").lower()
        if "/chat/completions" in p or "/completions" in p:
            return "text"
        if "/images" in p:
            return "image"
        if "/video" in p:
            return "video"
        if "/audio/speech" in p or "/tts" in p:
            return "tts"
        if "/audio" in p or "/transcri" in p:
            return "audio"
        if "/embeddings" in p:
            return "embedding"
        return "text"

    def _merge_engine_tasks(self, primary, primary_tasks: list) -> list:
        """Tasks from all engines, each tagged with the engine *name* it runs on.

        Also injects SYNTHETIC entries for requests the front itself has in flight
        (engine.active) that aren't already represented by a real task — so work
        shows on the Tasks page even when the target engine is too GIL-busy
        generating to report it. Deduped by (engine, model)."""
        merged = []
        seen = set()
        # Primary's tasks (from its authed response) — tag with the primary name.
        def _mark_cooling(t, e):
            """Surface a thermal cooldown on the task entry itself (the row reads
            t.cooling / t.cooling_message), so a paused-for-heat task shows why."""
            if e is not None and getattr(e, "cooling", None) and t.get("status") == "running":
                t["cooling"] = True
                _cm = e.cooling.get("message") if isinstance(e.cooling, dict) else None
                t.setdefault("cooling_message", _cm or "paused for thermal cooldown")
        for t in primary_tasks:
            if isinstance(t, dict):
                t = dict(t)
                t.setdefault("engine", primary.name if primary else None)
                _mark_cooling(t, primary)
                seen.add(t.get("id"))
            merged.append(t)
        # Tasks the supervisor saw on the other engines.
        for e in self.registry.all():
            if primary is not None and e.id == primary.id:
                continue
            for t in (e.tasks or []):
                if not isinstance(t, dict) or t.get("id") in seen:
                    continue
                t = dict(t)
                t["engine"] = e.name
                _mark_cooling(t, e)
                merged.append(t)
                seen.add(t.get("id"))
        # Synthetic "loading" tasks parsed from the log stream, for any engine that
        # is loading a model but whose event loop is GIL-blocked (so its real
        # loading task never reached us). Skip if a real loading task for the same
        # engine already surfaced above.
        have_loading = {(t.get("engine"), t.get("model")) for t in merged
                        if isinstance(t, dict) and t.get("kind") == "loading"}
        for e in self.registry.all():
            ld = e.loading
            if not ld or (e.name, ld.get("model")) in have_loading:
                continue
            merged.append({
                "id": f"loading-{e.name}",
                "kind": "loading",
                "title": f"Loading {ld.get('model') or 'model'}",
                "model": ld.get("model") or "",
                "status": "running",
                "step": ld.get("step", 0),
                "total": ld.get("total", 0),
                "rate": 0.0,
                "message": ld.get("message") or "Loading",
                "engine": e.name,
                "active": True,
                "cancellable": False,
                "pausable": False,
                "restartable": False,
            })
        # Overlay the front's LIVE in-flight counts onto the matching real task.
        # The primary's task list is often served from the last-good cache while the
        # engine is briefly busy, which FROZE the token count (step) even though the
        # speed — a cumulative average over growing elapsed time — kept drifting, so
        # it looked like "only the speed updates". The front is itself relaying the
        # SSE stream and counting tokens (engine.active, refreshed ~2×/s by the
        # streaming proxy), so use that as the live source of step/rate.
        live = {}            # (engine, model) → {step, rate}
        live_by_engine = {}  # engine → list of live in-flight metas
        for e in self.registry.all():
            for _rid, m in list((e.active or {}).items()):
                meta = {"step": m.get("step") or 0, "rate": m.get("rate") or 0.0}
                k = (e.name, m.get("model") or "")
                if k not in live or meta["step"] > live[k]["step"]:
                    live[k] = meta
                live_by_engine.setdefault(e.name, []).append(meta)
        for t in merged:
            if not isinstance(t, dict) or t.get("status") != "running":
                continue
            lm = live.get((t.get("engine"), t.get("model") or ""))
            # Exact (engine, model) match failed — the client's model string (alias /
            # path) can differ from the task's resolved name. Fall back to the engine's
            # sole live generation when there's exactly one (the common case).
            if lm is None and t.get("kind") in ("text", "generation"):
                eng_live = live_by_engine.get(t.get("engine")) or []
                if len(eng_live) == 1:
                    lm = eng_live[0]
            if not lm:
                continue
            if (lm["step"] or 0) > (t.get("step") or 0):
                t["step"] = lm["step"]
            if lm["rate"]:
                t["rate"] = lm["rate"]

        # Synthetic in-flight tasks for requests the front dispatched but that have
        # no real task yet (engine too busy to report). Dedup by (engine, model) so
        # we don't double-show a generation the engine already reported.
        import time as _t
        have = {(t.get("engine"), t.get("model")) for t in merged if isinstance(t, dict)}
        for e in self.registry.all():
            for rid, m in list((e.active or {}).items()):
                key = (e.name, m.get("model") or "")
                if key in have:
                    continue
                have.add(key)
                merged.append({
                    "id": f"inflight-{rid}",
                    "kind": m.get("kind") or "text",
                    "title": (m.get("model") or "generation"),
                    "model": m.get("model") or "",
                    "status": "running",
                    "step": m.get("step") or 0, "total": 0,
                    "rate": m.get("rate") or 0.0,
                    "message": "generating",
                    "started_at": m.get("started_at"),
                    "engine": e.name,
                    "active": True,
                    "cancellable": False,
                    "pausable": False,
                    "restartable": False,
                })
        # Front-queued (not yet running) generations: requests waiting on the
        # front's per-model gate. The engine hasn't seen them yet, so only the
        # front can report them — show each with its queue position.
        for q in self.reqqueue.snapshot():
            merged.append({
                "id": f"queued-{q.get('rid')}-{q.get('position')}",
                "kind": "text",
                "title": (q.get("model") or "generation"),
                "model": q.get("model") or "",
                "status": "queued",
                "position": q.get("position"),
                "step": 0, "total": 0, "rate": 0.0,
                "message": f"queued (#{q.get('position')})",
                "started_at": q.get("enqueued_at"),
                "engine": q.get("engine"),
                "active": True,
                "cancellable": True,
                "pausable": False,
                "restartable": False,
            })
        return merged

    def _system_engine(self):
        """The coderai-system worker, if it's up."""
        for e in self.registry.all():
            if getattr(e, "role", "engine") == "system" and e.is_alive():
                return e
        return None

    async def _proxy_passthrough(self, request: Request, engine) -> Response:
        """Stream a request through to a specific worker (used for the coderai-system
        worker). The worker is always responsive, so the long (no-read-timeout)
        client is safe and handles both buffered JSON and SSE (download-stream)."""
        method = request.method
        url = engine.url + request.url.path
        headers = self._filter_headers(request.headers, _DROP_REQ)
        content = (request.stream()
                   if method in ("POST", "PUT", "PATCH") else None)
        _p = request.url.path
        rp_req = self._lc(engine, _p).build_request(
            method, url, headers=self._eh(engine, headers),
            params=request.query_params, content=content)
        try:
            rp_resp = await self._lc(engine, _p).send(rp_req, stream=True)
        except Exception as exc:
            return JSONResponse(
                {"error": f"coderai-system worker unreachable: {exc}"}, status_code=502)

        async def _release():
            await rp_resp.aclose()

        return StreamingResponse(
            rp_resp.aiter_raw(), status_code=rp_resp.status_code,
            headers=dict(self._filter_headers(rp_resp.headers, _DROP_RESP)),
            media_type=rp_resp.headers.get("content-type"),
            background=BackgroundTask(_release))

    # -------------------------------------------------------------------- proxy
    async def proxy(self, request: Request) -> Response:
        path = request.url.path
        method = request.method

        # Cache scan / HF downloads / cache management → the coderai-system worker
        # (off the GPU engines, always responsive). Falls through to normal routing
        # if the worker isn't up yet.
        if any(s in path for s in _SYSTEM_PATHS):
            sysw = self._system_engine()
            if sysw is not None:
                return await self._proxy_passthrough(request, sysw)

        # A generated file that a cluster node holds is fetched from that node.
        if method == "GET" and path.startswith("/v1/files/") and self._node_files:
            served = await self._serve_node_file(request, path.rsplit("/", 1)[-1])
            if served is not None:
                return served

        # Inference JSON bodies are small: buffer so we can route by `model`, then
        # forward the buffered bytes. Everything else streams through unbuffered.
        body_bytes: Optional[bytes] = None
        model = None
        if method == "POST" and _router.is_inference_path(path):
            body_bytes = await request.body()
            model = self._peek_model(body_bytes, request.headers.get("content-type", ""))
        _is_register = (method == "POST"
                        and path.split("?", 1)[0].rstrip("/") == "/v1/models/register")
        if _is_register:
            body_bytes = await request.body()      # small JSON; kept for replay

        # Work-parallel fan-out (codai/cluster/fanout.py): a model configured to
        # distribute has its n images / input list / sentences / audio chunks /
        # document batch spread over every engine that holds it, here and on the
        # nodes, and the parts merged back into one answer.
        if method == "POST":
            fanned = await self._maybe_fanout(request, path, model, body_bytes)
            if fanned is not None:
                return fanned

        _akey = self._affinity_key(path, body_bytes, request.headers)
        engine = _router.pick_engine(
            self.registry, path, method, model,
            required_cap=self._required_cap(path, model),
            default_engine=self.default_engine, pinned=self._pin_for(model),
            pin_fallback=bool(self._model_info(model).get("engine_fallback")),
            prefer=self.affinity.get(_akey))
        if engine is not None:
            self.affinity.remember(_akey, engine.name)
            if _router.is_inference_path(path):
                # Start a parked on-demand engine now, so its boot overlaps the
                # queue/gates; each forward below waits for it to answer.
                await self._wake_engine(engine, f"request for {model or path}")
        if engine is None:
            # No local engine can serve it (none ready / no GPU meeting specs).
            # If this model has RunPod spillover for that case, burst to the cloud.
            spilled = await self._spill_to_runpod(model, "on_no_gpu", request, path, body_bytes)
            if spilled is not None:
                return spilled
            return JSONResponse(
                {"error": "No engine is ready yet (still starting/loading)."},
                status_code=503)

        # Models that hold more than one card: evict / clear what this request
        # needs, or refuse it while a card it needs is protected (429).
        if method == "POST":
            _mc_refused = await self._multicard_admit(engine, model, path, method)
            if _mc_refused:
                return self._mc_busy_response(_mc_refused)

        # Bound page-data reads with a finite timeout + graceful fallback, so a
        # busy engine can never hang a page *forever*. The catch-all otherwise uses
        # _long (no read timeout): a handful of stuck /admin/api GETs then saturate
        # the browser's ~6-connections-per-host limit and freeze the whole page
        # behind them. Excludes endpoints that are legitimately slow (HF hub
        # lookups) or streaming (…-stream, SSE), which keep the unbounded path.
        if (method == "GET" and "/admin/api/" in path and "stream" not in path
                and "/hf-" not in path
                and "text/event-stream"
                not in (request.headers.get("accept", "").lower())):
            try:
                r = await self._lc(engine).request(
                    "GET", engine.url + path,
                    headers=self._eh(engine, self._filter_headers(request.headers, _DROP_REQ)),
                    params=request.query_params,
                    timeout=httpx.Timeout(connect=10.0, read=12.0, write=12.0,
                                          pool=12.0))
            except Exception:
                return JSONResponse(
                    {"error": "engine busy (generating); data temporarily "
                              "unavailable", "stale": True}, status_code=503)
            return Response(
                content=r.content, status_code=r.status_code,
                headers=dict(self._filter_headers(r.headers, _DROP_RESP)),
                media_type=r.headers.get("content-type"))

        # Streaming inference always goes through the keepalive path: the WHOLE point
        # is to hold the connection open (from the front, which stays responsive even
        # when the engine is stuck/GIL-blocked loading) while we acquire a queue slot
        # and the engine loads the model. The mode only changes the payload —
        # "silent" still keeps the socket alive (SSE comments), "invisible"/"visible"
        # add status, thinking uses the reasoning channel.
        if (method == "POST" and _router.is_inference_path(path)
                and body_bytes is not None and self._peek_stream(body_bytes)):
            return await self._stream_with_keepalive(
                request, engine, path, body_bytes, model,
                self._wait_status_mode(model), self._peek_thinking(body_bytes))

        # Front-managed generation queue (text only). Acquire a per-model slot
        # before dispatching: if all max_instances slots are busy this awaits
        # (showing as "queued" on the Tasks page) until one frees; if too many are
        # already waiting it returns 503. A client disconnect while queued cancels
        # this await and drops it from the queue. Other inference kinds (images,
        # audio, embeddings…) pass through unqueued.
        _qkey = None
        if (method == "POST" and _router.is_inference_path(path)
                and self._queues_at_front(path, model)
                and not self._computed_off_this_gpu(engine, model, path)):
            _qkey = self._queue_key(model)
            _slot_held = False
            # `on_busy`: offload the moment there is no free local slot, rather
            # than queueing behind the running generation. Local stays primary —
            # the first request runs here; only the overlap goes to the cloud.
            # Nothing has been acquired yet at this point (the swap/rate gates come
            # later), so returning here needs no cleanup.
            if self._spill_on_busy(model):
                _slot_held = await self.reqqueue.try_acquire(
                    _qkey, self._model_capacity(model))
                if not _slot_held:
                    spilled = await self._spill_to_runpod(
                        model, "on_busy", request, path, body_bytes)
                    if spilled is not None:
                        return spilled
                    # Burst unavailable (cold pod failed, budget cap, misconfig):
                    # fall through and queue locally, exactly as before.
            try:
                if not _slot_held:
                    async def _wait_for_slot():
                        await self.reqqueue.acquire(
                            _qkey, self._model_capacity(model),
                            self._queue_max_waiting(),
                            rid=engine.name + ":" + (model or ""), model=model or "",
                            engine=engine.name)
                    await unless_client_left(request, _wait_for_slot())
            except QueueFull:
                # Local model at capacity — burst to RunPod if spillover is enabled
                # for the concurrency case; else 503.
                spilled = await self._spill_to_runpod(
                    model, "on_concurrency_full", request, path, body_bytes)
                if spilled is not None:
                    return spilled
                return JSONResponse(
                    {"error": "Server busy: the generation queue is full, "
                              "please retry shortly."}, status_code=503)

        url = engine.url + path
        headers = self._filter_headers(request.headers, _DROP_REQ)
        content = body_bytes if body_bytes is not None else request.stream()

        # Shared-GPU swap gate (all inference kinds, incl. image/video): wait for the
        # card if a different model currently owns it, so this forward never contends.
        _swap_tok = _rate_tok = None

        async def _give_back():
            if _qkey is not None:
                await self.reqqueue.release(_qkey)
            self._swap_release(_swap_tok)
            self._rate_release(_rate_tok)

        # Watched only once the body is in: listening for the disconnect reads
        # from the same channel the body arrives on.
        _client = (request if method == "POST" and body_bytes is not None
                   and _router.is_inference_path(path) else None)
        try:
            _swap_tok = await unless_client_left(
                _client, self._swap_acquire(engine, model, path, method))
            _rate_tok = await unless_client_left(
                _client, self._rate_acquire(engine, path, method))
        except (ClientGone, asyncio.CancelledError):
            await _give_back()
            raise
        except Exception:
            pass
        if not self._stops_with_its_client(engine, path, model):
            _client = None

        rp_req = self._lc(engine, path).build_request(
            method, url, headers=self._eh(engine, headers), params=request.query_params,
            content=content)
        # Count this as in-flight on the chosen engine so a restart can drain it:
        # decremented only once the response is fully streamed (or send failed).
        # Attach metadata (model/kind) for inference so the front can show a task
        # for it even when the engine is too busy to answer its own Tasks poll.
        _meta = ({"model": model or "", "kind": self._task_kind(path), "path": path}
                 if _router.is_inference_path(path) else None)
        _rid = engine.enter_request(_meta)
        import time as _t
        _started = _t.time()
        try:
            await self._engine_up(engine, f"request for {model or path}")
            rp_resp = await unless_client_left(
                _client, self._lc(engine, path).send(rp_req, stream=True))
            # A NON-streaming inference request gets the same wait the streaming
            # path has: the engine answers 503 while the model is not resident
            # yet (loading, or freeing host RAM / VRAM for it), and the streaming
            # path retries that behind keepalives -- so a cold model answered
            # stream:true and 503'd stream:false (zeiss, 2026-11-27). Only the
            # "not ready / declined before starting" statuses are retried: the
            # engine did no work, so a retry cannot run a generation twice.
            if (method == "POST" and _router.is_inference_path(path)
                    and body_bytes is not None):
                for _try in range(_NONSTREAM_RETRIES):
                    if rp_resp.status_code not in _NONSTREAM_RETRY_STATUS:
                        break
                    # Nobody is waiting any more: stop. Each retry asks the
                    # engine for the model again, so retrying for a client that
                    # left re-ran a failed load up to five more times for nobody
                    # (zeiss, 2026-12-12: ~15 reloads in a day).
                    if await _client_gone(request):
                        print(f"[front] {model or path}: client left while the engine "
                              f"answered {rp_resp.status_code}; not retrying", flush=True)
                        break
                    try:
                        await rp_resp.aclose()
                    except Exception:
                        pass
                    # The engine is doing nothing for us meanwhile, so whatever
                    # serves the model, leaving ends the wait here.
                    await unless_client_left(request, asyncio.sleep(_NONSTREAM_RETRY_S))
                    if await _client_gone(request):
                        print(f"[front] {model or path}: client left during the retry "
                              f"wait; not retrying", flush=True)
                        # Released by the handler below; nobody reads the answer.
                        raise ClientGone()
                    rp_req = self._lc(engine, path).build_request(
                        method, url, headers=self._eh(engine, headers),
                        params=request.query_params, content=body_bytes)
                    rp_resp = await unless_client_left(
                        _client, self._lc(engine, path).send(rp_req, stream=True))
        except BaseException as exc:
            engine.exit_request(_rid)
            await _give_back()
            if isinstance(exc, ClientGone):
                print(f"[front] {model or path}: client left after "
                      f"{_t.time() - _started:.1f}s; request dropped", flush=True)
            if isinstance(exc, ClientGone) or not isinstance(exc, Exception):
                raise
            return JSONResponse(
                {"error": f"Engine#{engine.id} unreachable: {exc}"}, status_code=502)

        if _is_register and rp_resp.status_code == 200 and body_bytes:
            # Accepted by one engine process; every other engine (stopped on
            # demand, or restarted later) learns it when it next starts.
            self.remember_registration(body_bytes, dict(request.headers))

        # Released from TWO places, and neither alone is enough.
        #
        # Starlette awaits a response's background task only AFTER the body has
        # been sent: `await self.stream_response(send)` then `await
        # self.background()`. When the client disconnects mid-stream the send
        # raises, the exception propagates, and the background task never runs --
        # so the in-flight count keeps the request for ever. That count is what
        # the hourly autoupgrade's idle guard reads, and with MAX_DEFERRALS=0 a
        # non-zero count stops the install upgrading at all: one leaked entry and
        # the host silently sits on old code until someone restarts it by hand.
        #
        # The relay generator's `finally` DOES run on a disconnect (Starlette
        # closes the iterator), but not when the body is returned without
        # streaming. So both call this, and exit_request is idempotent per rid.
        _released = False

        async def _release():
            nonlocal _released
            if _released:
                return
            _released = True
            try:
                await rp_resp.aclose()
            finally:
                engine.exit_request(_rid)
                await _give_back()
                if _meta is not None:
                    self._record_activity(model, self._task_kind(path),
                                          rp_resp.status_code, _started,
                                          engine=engine, headers=request.headers)

        # A node's JSON answer may name files by the node's own URL: rewrite
        # them to this front (small bodies only; streams pass untouched).
        _rct = (rp_resp.headers.get("content-type") or "").lower()
        if getattr(engine, "remote", False) and "application/json" in _rct:
            try:
                raw = await rp_resp.aread()
            finally:
                await _release()
            raw = self._rewrite_node_files(engine, raw, request)
            hdrs = dict(self._filter_headers(rp_resp.headers, _DROP_RESP))
            hdrs.pop("content-length", None)
            return Response(content=raw, status_code=rp_resp.status_code, headers=hdrs,
                            media_type=rp_resp.headers.get("content-type"))

        # Measure throughput from the SSE stream the front relays, and publish it on
        # the in-flight metadata. This gives the Tasks page a live it/s for the
        # synthesized task even while the engine is too busy to report its own — each
        # SSE "data:" event is ~one token for chat/text completions.
        _meas = (_rid is not None and rp_resp.status_code == 200
                 and "text/event-stream" in (rp_resp.headers.get("content-type") or ""))

        async def _relay_iter():
            import time as _t
            t0 = _t.monotonic(); ntok = 0; last = 0.0
            try:
                async for raw in rp_resp.aiter_raw():
                    if _meas:
                        ntok += raw.count(b"data:")
                        now = _t.monotonic()
                        if now - last >= 0.5:          # refresh ~2×/s, keep it cheap
                            last = now
                            dt = now - t0
                            m = (engine.active or {}).get(_rid)
                            if m is not None:
                                m["step"] = ntok
                                m["rate"] = round(ntok / dt, 1) if dt > 0 else 0.0
                    yield raw
            except httpx.HTTPError as exc:
                # The upstream engine dropped the connection mid-stream — almost
                # always because it CRASHED (e.g. a CUDA ggml_abort → SIGABRT on a
                # VRAM-OOM during a large-context decode) or was restarted. The body
                # is already partly sent, so we can't swap in a clean JSON error; just
                # stop relaying. The supervisor respawns the engine. Without this the
                # truncated read escapes as an unhandled ASGI exception (a noisy
                # traceback) on every such crash.
                print(f"[front] upstream engine#{engine.id} ({engine.name}) closed the "
                      f"stream early on {path}: {exc!r}", flush=True)
                return
            finally:
                # Runs on normal completion AND when Starlette closes the iterator
                # because the client went away -- which is the case the background
                # task below never reaches.
                await _release()

        resp_headers = self._filter_headers(rp_resp.headers, _DROP_RESP)
        return ManagedStream(
            _relay_iter(),
            status_code=rp_resp.status_code,
            headers=dict(resp_headers),
            media_type=rp_resp.headers.get("content-type"),
            background=BackgroundTask(_release),
            on_close=_release,
        )

    # ----------------------------------------------------------------- status
    async def status(self, request: Request) -> Response:
        """Aggregate /admin/api/status across engines, with a last-good cache.

        Proxies the user's authed request to the primary engine (sessions live
        there), then overlays cross-engine VRAM/loaded-model totals from the
        registry so the dashboard reflects every GPU. On engine timeout, serve the
        cache plus an ``engine: loading|down`` marker — the UI never hangs.
        """
        # Status is served ENTIRELY from the front's own state (registry, config,
        # models.json, live torch-free GPU/RAM stats, front-tracked activity). The
        # engine is never asked — it only generates; the front owns stats. This
        # keeps Overview instant and correct regardless of engine load.
        if not self._has_cred(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        self._refresh_config_if_changed()
        return JSONResponse(self._native_status())

    def _enabled_models_and_aliases(self):
        """(enabled_model_ids, {alias: [ids]}) parsed from models.json. Best-effort."""
        import json as _json
        enabled, aliases, seen = [], {}, set()
        if not self._models_path:
            return enabled, aliases
        try:
            data = _json.load(open(self._models_path))
        except Exception:
            return enabled, aliases
        for _key, lst in (data.items() if isinstance(data, dict) else []):
            if not isinstance(lst, list):
                continue
            for m in lst:
                if not isinstance(m, dict) or m.get("enabled") is False:
                    continue
                mid = (m.get("id") or m.get("path") or m.get("alias") or "").strip()
                if mid and mid not in seen:
                    seen.add(mid)
                    enabled.append(mid)
                alias = (m.get("alias") or "").strip()
                if alias and mid:
                    aliases.setdefault(alias, []).append(mid)
        return enabled, aliases

    def _native_status(self) -> dict:
        """Status built entirely from the front's own state (registry, config,
        models.json, live torch-free GPU stats) — no engine round-trip — so the
        Overview dashboard stays live while the engine is GIL-busy generating.
        Fields only the engine knows (recent_activity, the RAM watcher) are carried
        over from the last good engine status when available."""
        cfg = self.config
        loaded = set()
        for e in self.registry.all():
            loaded |= set(e.loaded_models or [])
        loaded_ids = self._canonical_loaded(loaded)
        enabled, aliases = self._enabled_models_and_aliases()
        vram = None
        try:
            from codai.frontproxy.gpu_detect import gpu_stats as _gs
            cards = _gs()
            used = sum((c.get("mem_used") or 0) for c in cards)
            total = sum((c.get("mem_total") or 0) for c in cards)
            if total:
                vram = {"used": round(used, 2), "free": round(total - used, 2),
                        "total": round(total, 2),
                        "gpu": cards[0]["name"] if len(cards) == 1
                               else f"{len(cards)} GPUs"}
        except Exception:
            pass
        active = sum(int(getattr(e, "inflight", 0) or 0) for e in self.registry.all())
        # System RAM, read on the front (torch-free) via psutil when available.
        ram = None
        try:
            import psutil
            vm = psutil.virtual_memory()
            ram = {"used": round((vm.total - vm.available) / 1e9, 2),
                   "free": round(vm.available / 1e9, 2),
                   "total": round(vm.total / 1e9, 2)}
        except Exception:
            pass
        body = {
            "status": "ok",
            "engine": "ok",
            "backend": getattr(getattr(cfg, "backend", None), "type", None),
            "load_mode": getattr(getattr(cfg, "models", None),
                                 "default_load_mode", None),
            "loaded_models": loaded_ids,
            "models_loaded": len(loaded_ids),
            "enabled_models": enabled,
            "enabled_aliases": aliases,
            "vram": vram,
            "ram": ram,
            "requests": {"active": active, "total": len(self._recent_activity)},
            "recent_activity": list(self._recent_activity),
        }
        return body


class _PollNoiseFilter:
    """Hide web-UI traffic from the front's access log unless --debug-web.

    The admin dashboard constantly polls/reads (status, gpu-stats, tasks, settings,
    downloads, model-loaded-status, models, …) plus loads static assets — all noise
    for normal operation. So drop **read** requests (GET/HEAD/OPTIONS) to /admin,
    /static, /, and /favicon. Real API calls (/v1/...) and admin **mutations**
    (POST/PUT/PATCH/DELETE — model-configure, deletes, etc.) still log.
    """
    _READ = ("GET", "HEAD", "OPTIONS")
    _WEB_PREFIXES = ("/admin", "/static", "/login", "/logout")
    _WEB_EXACT = ("/", "/favicon.ico")

    def filter(self, record):
        try:
            a = record.args
            if isinstance(a, (tuple, list)) and len(a) >= 3:
                method = str(a[1]).upper()
                path = str(a[2]).split("?", 1)[0]
                if method in self._READ and (
                        path in self._WEB_EXACT
                        or any(path == p or path.startswith(p + "/") or path == p
                               for p in self._WEB_PREFIXES)):
                    return False
        except Exception:
            pass
        return True


def _front_log_config(debug_web: bool):
    """uvicorn log config that prefixes every front-process line with ``[front]``
    (so it's never confused with an engine's ``[nvidia]``/``[radeon]`` lines) and
    routes codai/broker logs through the same handler. Drops poll noise unless
    --debug-web."""
    import copy
    import uvicorn
    lc = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    for fmt in lc.get("formatters", {}).values():
        if "fmt" in fmt and not fmt["fmt"].startswith(("[front]", "[%(asctime)s]")):
            # Prefix each line with an HH:MM:SS timestamp + the [front] tag so it
            # matches the engine log format ([HH:MM:SS][nvidia] …).
            fmt["fmt"] = "[%(asctime)s][front] " + fmt["fmt"]
            fmt["datefmt"] = "%H:%M:%S"
    # Surface codai/broker logs (the broker now runs here) via uvicorn's handler.
    lc.setdefault("loggers", {})
    lc["loggers"]["codai"] = {"handlers": ["default"], "level": "INFO", "propagate": False}
    if not debug_web:
        lc.setdefault("filters", {})["pollnoise"] = {
            "()": "codai.frontproxy.app._PollNoiseFilter"}
        lc["handlers"].get("access", {}).setdefault("filters", []).append("pollnoise")
    return lc


def build_app(config, config_dir=None) -> FastAPI:
    front = FrontProxy(config, config_dir=config_dir)
    def _api_request_authorised(request) -> bool:
        """True when this inbound /v1 request carries acceptable credentials.

        Mirrors codai.api.ratelimit.BearerAuthMiddleware so the front and the
        engine agree: the env token a capability image is locked with, the shared
        cluster token a head presents, an API token from auth.json, or a
        logged-in browser session. One difference on purpose: the front does NOT
        fall open when nothing is configured. That fallback is why an exposed
        orchestrator served /v1 to anyone.
        """
        import hmac as _hmac
        import os
        auth = request.headers.get("authorization", "") or ""
        tok = auth[7:].strip() if auth.lower().startswith("bearer ") else ""

        # In-process requests from the ASGI broker bridge carry no real token.
        if request.scope.get("server") == ("internal", 80):
            return True
        # Requests the broker relays on behalf of an already-authenticated
        # caller: the aisbf layer authenticated them, and the marker is the
        # internal token, unforgeable by an external client.
        _int = os.environ.get("CODERAI_INTERNAL_TOKEN") or getattr(front, "internal_token", "")
        if _int and request.headers.get("x-coderai-broker-authed", "") == _int:
            return True
        if tok:
            _env = os.environ.get("CODERAI_API_TOKEN", "")
            if _env and _hmac.compare_digest(tok, _env):
                return True
            ccfg = getattr(config, "cluster", None)
            shared = (getattr(ccfg, "token", "") or "") if ccfg is not None else ""
            if not shared:
                shared = os.environ.get("CODERAI_CLUSTER_TOKEN", "") or ""
            if shared and _hmac.compare_digest(tok, shared):
                return True
        if not config_dir:
            # No user database to check against and no env token matched. Refuse:
            # an install with no credentials must not be an open relay.
            return False
        try:
            from pathlib import Path as _Path
            from codai.admin.auth import SessionManager as _SM
            sm = _SM(_Path(config_dir))
            if tok and sm.verify_token(tok):
                return True
            # A path-scoped key: only the exact calls it lists.
            if tok and sm.token_allows(tok, request.method, request.url.path):
                return True
            cookie = request.cookies.get("session", "") or ""
            if cookie.endswith(".MUST_CHANGE"):
                cookie = cookie[:-12]
            if cookie and sm.validate_session(cookie):
                return True
        except Exception:
            return False
        return False

    app = FastAPI(title="CoderAI Front", docs_url=None, redoc_url=None,
                  openapi_url=None)
    app.state.front = front

    # ---------------------------------------------------------------- API auth
    # The front is the PUBLIC face, and until now it was not an enforcement
    # point: it answers some /v1 paths from its own registry (/v1/models) and
    # proxies the rest, so whether a request needed a token depended on which
    # component happened to serve it. Reproduced on a published image with no
    # Authorization header at all: GET /v1/models -> 200. Enforce here, with the
    # same rules the engine uses, so the answer no longer depends on routing.
    @app.middleware("http")
    async def _api_bearer_gate(request: Request, call_next):
        path = request.url.path
        if not path.startswith("/v1/"):
            return await call_next(request)
        # Readiness and progress endpoints must answer without credentials: a
        # probe that 401s is read as "backend down" by every health checker.
        if path in _API_AUTH_EXEMPT:
            return await call_next(request)
        # Anthropic clients send the key as x-api-key: it is the bearer.
        # (read from the scope: request.headers would be cached before the
        # x-api-key -> bearer rewrite below and hide it from the check)
        _anth = path in _ANTHROPIC_PATHS or (
            path == "/v1/models" and any(
                k.lower() == b"anthropic-version"
                for k, _ in request.scope.get("headers") or []))
        if _anth:
            from codai.frontproxy.anthropic_routes import bearer_from_x_api_key
            bearer_from_x_api_key(request.scope)
        if _api_request_authorised(request):
            return await call_next(request)
        if _anth:
            from codai.anthropic_messages import error_body, new_request_id
            return JSONResponse(
                error_body("authentication_error", "invalid x-api-key / bearer: "
                           "send a key created in Admin -> Tokens", new_request_id()),
                status_code=401)
        return JSONResponse(
            {"error": {"message": "Missing or invalid API key. Send "
                                  "'Authorization: Bearer <token>' — create one "
                                  "in Admin -> Tokens.",
                       "type": "invalid_request_error", "code": "invalid_api_key"}},
            status_code=401, headers={"WWW-Authenticate": "Bearer"})

    @app.on_event("startup")
    async def _startup():
        # The front blocks on pool.acquire() for whole pod boots, so it needs
        # the sized pools at least as much as the engine does.
        try:
            from codai.api.thread_pool import install_default_executor
            install_default_executor()
        except Exception as exc:
            print(f"[threads] could not size the default pool: {exc}", flush=True)
        # The front is the process the CLIENT talks to, so a stall here is the
        # one it experiences. Exported on /metrics as coderai_loop_*.
        try:
            from codai.api import loop_watch
            loop_watch.install()
        except Exception as exc:
            print(f"[loop] could not watch the event loop: {exc}", flush=True)
        front.supervisor = EngineSupervisor(config, None, front.registry,
                                            models_path=front._models_path,
                                            internal_token=front.internal_token,
                                            debug=front.debug_engine)
        front.supervisor.on_engine_ready = front.replay_registrations
        front.supervisor.start()
        front.start_broker()

    @app.on_event("shutdown")
    async def _shutdown():
        await front.stop_broker()
        if front.supervisor:
            front.supervisor.stop_all()
        await front.aclose()

    @app.get("/healthz", include_in_schema=False)
    async def _healthz():
        prim = front.registry.primary()
        return {"ok": True, "engine_ready": bool(prim and prim.healthy),
                "engines": [{"id": e.id, "gpu": e.gpu, "healthy": e.healthy,
                             "state": e.state()}
                            for e in front.registry.all()]}

    # Status/UI poll endpoints get the cached, cross-engine-aggregated handler so a
    # busy engine can never hang the dashboard.
    @app.get("/admin/api/status", include_in_schema=False)
    async def _status(request: Request):
        return await front.status(request)

    @app.get("/admin/api/model-loaded-status", include_in_schema=False)
    async def _model_loaded_status(request: Request):
        return await front.model_loaded_status(request)

    # Load/unload must target the engine that owns (or is pinned to) the model, not
    # always the primary. Registered before the catch-all so they aren't proxied.
    @app.post("/admin/api/model-load", include_in_schema=False)
    async def _model_load(request: Request):
        return await front.model_load(request)

    @app.post("/admin/api/model-unload", include_in_schema=False)
    async def _model_unload(request: Request):
        return await front.model_unload(request)

    @app.get("/admin/api/tasks", include_in_schema=False)
    async def _tasks(request: Request):
        return await front.poll(request)

    # Per-task actions must reach the engine that OWNS the task (any engine, not
    # just the primary), else the UI reads "Task not found". Registered before the
    # catch-all so they're routed here instead of proxied to the primary.
    @app.api_route("/admin/api/tasks/{task_id}/{action}", methods=["POST"],
                   include_in_schema=False)
    async def _task_action(task_id: str, action: str, request: Request):
        return await front.task_action(request)

    @app.delete("/admin/api/tasks/{task_id}", include_in_schema=False)
    async def _task_remove(task_id: str, request: Request):
        return await front.task_action(request)

    @app.get("/admin/api/system-stats", include_in_schema=False)
    async def _system_stats(request: Request):
        return await front.system_stats(request)

    # GPU stats are served by the FRONT (torch-free gpu_detect) so temps/util stay
    # live even when an engine is busy generating — registered before the catch-all
    # so it isn't proxied to a (possibly blocked) engine.
    @app.get("/admin/api/gpu-stats", include_in_schema=False)
    async def _gpu_stats(request: Request):
        return await front.gpu_stats(request)

    # Aggregate several engine reads into ONE response (concurrent, bounded) so a
    # page makes one browser request instead of ~10 — avoids saturating the
    # browser's per-host connection limit and freezing during a generation.
    @app.post("/admin/api/batch", include_in_schema=False)
    async def _batch(request: Request):
        return await front.batch(request)

    # /v1/models is the union across engines (each engine registers only the models
    # the front assigned to it). Registered before the catch-all so it's aggregated.
    @app.get("/v1/models", include_in_schema=False)
    async def _models(request: Request):
        # An Anthropic client (anthropic-version header) gets its own shape:
        # the chat models under claude-coderai-* names. Everyone else, the
        # OpenAI list below, unchanged.
        from codai.frontproxy.anthropic_routes import models_list, wants_anthropic_models
        if wants_anthropic_models(request):
            return await models_list(front, request)
        headers = front._filter_headers(request.headers, _DROP_REQ)
        kind, val = await front.collect_models(headers)
        if kind == "passthrough":
            return Response(content=val.content, status_code=val.status_code,
                            headers=dict(front._filter_headers(val.headers, _DROP_RESP)),
                            media_type=val.headers.get("content-type"))
        return JSONResponse(val)

    # /v1/models/history is the MERGE across engines, newest first: a swap is a
    # cross-engine event (one engine evicts so a co-located one can load), so
    # reading a single engine's copy tells only half the story. Registered before
    # the catch-all so it is aggregated rather than proxied to one engine.
    @app.get("/v1/models/history", include_in_schema=False)
    async def _models_history(request: Request):
        headers = front._filter_headers(request.headers, _DROP_REQ)
        merged = []
        for e in front.registry.all():
            if getattr(e, "parked", False):
                continue          # stopped on demand: nothing to ask, nothing to wake
            try:
                r = await front._short.get(e.url + "/v1/models/history",
                                           headers=headers,
                                           params=request.query_params)
                if r.status_code == 200:
                    rows = (r.json() or {}).get("history") or []
                    for row in rows:
                        row.setdefault("engine", getattr(e, "name", "") or "")
                    merged.extend(rows)
            except Exception:
                continue          # an engine that is busy or down just contributes nothing
        merged.sort(key=lambda r: r.get("time") or 0, reverse=True)
        try:
            limit = max(1, min(500, int(request.query_params.get("limit") or 200)))
        except (TypeError, ValueError):
            limit = 200
        return JSONResponse({"history": merged[:limit]})

    # Engine management (front-owned: it runs the supervisor). Registered before
    # the catch-all so they aren't proxied to an engine.
    @app.get("/admin/api/engines", include_in_schema=False)
    async def _engines(request: Request):
        # Light auth (cookie/bearer present) like /admin/api/gpu-stats: the data is
        # the front's OWN cached registry (engine name/health/VRAM/loaded models),
        # not the engines themselves. Validating the session against the primary
        # engine would 401 whenever it's busy generating — making the task page's
        # engine tiles disappear exactly when the operator wants to see them.
        if not front._has_cred(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        return JSONResponse({"engines": front.engines_list()})

    @app.post("/admin/api/engines/{eid}/restart", include_in_schema=False)
    async def _engine_restart(eid: int, request: Request):
        if not await front.is_admin(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        ok = bool(front.supervisor and front.supervisor.restart_engine(eid))
        return JSONResponse({"success": ok}, status_code=200 if ok else 404)

    # ------------------------------------------------------------ cluster
    # This install as a NODE of another coderai (codai/cluster/nodes.py). The
    # head holds an API token of this install; these answer from the front's
    # own registry, so they stay live while an engine here is busy.
    def _cluster_token_ok(request: Request) -> bool:
        ccfg = getattr(config, "cluster", None)
        if ccfg is not None and not getattr(ccfg, "serve", True):
            return False
        auth = request.headers.get("authorization", "")
        if not auth.lower().startswith("bearer "):
            return False
        tok = auth[7:].strip()
        if not tok:
            return False
        # The shared cluster token (Settings → Cluster) is enough: it is what a
        # head that found this node on the LAN presents.
        import hmac as _hmac
        shared = (getattr(ccfg, "token", "") or "") if ccfg is not None else ""
        if shared and _hmac.compare_digest(shared, tok):
            return True
        if not config_dir:
            return False
        try:
            from pathlib import Path
            from codai.admin.auth import SessionManager
            return SessionManager(Path(config_dir)).verify_token(tok)
        except Exception:
            return False

    def _node_name() -> str:
        ccfg = getattr(config, "cluster", None)
        name = (getattr(ccfg, "node_name", "") or "").strip() if ccfg else ""
        if not name:
            import socket
            name = socket.gethostname()
        return name

    def _rpc_endpoints() -> list:
        sup = front.supervisor
        mgr = getattr(sup, "rpc_manager", None) if sup else None
        try:
            return mgr.endpoints() if mgr else []
        except Exception:
            return []

    @app.get("/cluster/state", include_in_schema=False)
    async def _cluster_state(request: Request):
        if not _cluster_token_ok(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        from codai.cluster.nodes import aggregate_state
        st = aggregate_state(front.registry, rpc_endpoints=_rpc_endpoints(),
                             node_name=_node_name())
        return JSONResponse(st)

    @app.get("/cluster/rpc-servers", include_in_schema=False)
    async def _cluster_rpc(request: Request):
        if not _cluster_token_ok(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        return JSONResponse({"rpc_servers": _rpc_endpoints()})

    @app.post("/cluster/reload-config", include_in_schema=False)
    async def _cluster_reload(request: Request):
        """The head tells this node which of ITS models this node owns, with
        the entries behind them. Entries this node's catalogue lacks are
        registered in memory on the primary engine (a path that exists here,
        else a HuggingFace id/URL), so the head can name a model this node
        never heard of and have it served."""
        if not _cluster_token_ok(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        try:
            data = await request.json()
        except Exception:
            data = {}
        entries = [e for e in (data.get("entries") or []) if isinstance(e, dict)]
        assigned = list(data.get("assigned") or [])
        # Registration is in memory, per engine process — and this front
        # routes a model it did not assign itself to whichever of its engines
        # fits, so EVERY engine here must know the entry, not just the primary.
        targets = [e for e in front.registry.all()
                   if getattr(e, "role", "engine") != "system" and not e.remote
                   and e.healthy]
        if not targets:
            return JSONResponse({"ok": False, "error": "no engine is up here"},
                                status_code=503)
        refused, added, known = [], set(), set()
        if entries:
            from codai.cluster.nodes import localize_entries
            payload, refused = localize_entries(entries, _node_name())
            if payload:
                hdrs = {"x-coderai-internal": front.internal_token,
                        "authorization": request.headers.get("authorization", "")}
                # Engines that are stopped (on demand) or restart later learn
                # these when they start.
                front.remember_registration(json.dumps(payload).encode(),
                                            {"authorization": hdrs["authorization"]})
                for e in targets:
                    try:
                        r = await front._long.post(e.url + "/v1/models/register",
                                                   json=payload, headers=hdrs)
                        if r.status_code == 200:
                            d = r.json()
                            added |= set(d.get("added") or [])
                            known |= set(d.get("already_known") or [])
                            for x in d.get("refused") or []:
                                if x not in refused:
                                    refused.append(x)
                        else:
                            refused.append(f"{e.name}: HTTP {r.status_code} "
                                           f"{(r.text or '')[:120]}")
                    except Exception as exc:
                        refused.append(f"{e.name}: {exc}")
        return JSONResponse({"ok": True, "assigned": len(assigned), "added": sorted(added),
                             "already_known": sorted(known - added), "refused": refused})

    async def _cluster_admin_twin(request: Request, admin_path: str, fn):
        """Run one of the front's own admin actions on behalf of a head: the
        node's token stands in for the admin session the action needs."""
        if not _cluster_token_ok(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        from pathlib import Path
        from codai.admin.auth import SessionManager
        sm = SessionManager(Path(config_dir))
        admin = next((u.get("username") for u in sm.list_users()
                      if u.get("role") == "admin" and u.get("username")), None)
        if not admin:
            return JSONResponse({"detail": "no admin user on this node"}, status_code=503)
        cookie = sm.create_session(admin)
        try:
            body = await request.body()
            scope = dict(request.scope)
            scope["path"] = admin_path
            scope["raw_path"] = admin_path.encode()
            scope["headers"] = [(k, v) for k, v in request.scope["headers"]
                                if k not in (b"cookie", b"authorization")] + \
                               [(b"cookie", f"session={cookie}".encode())]

            async def _receive():
                return {"type": "http.request", "body": body, "more_body": False}
            fake = Request(scope, _receive)
            return await fn(fake)
        finally:
            try:
                sm.destroy_session(cookie)
            except Exception:
                pass

    @app.post("/cluster/model-load", include_in_schema=False)
    async def _cluster_model_load(request: Request):
        return await _cluster_admin_twin(request, "/admin/api/model-load", front.model_load)

    @app.post("/cluster/model-unload", include_in_schema=False)
    async def _cluster_model_unload(request: Request):
        return await _cluster_admin_twin(request, "/admin/api/model-unload", front.model_unload)

    @app.get("/admin/api/cluster", include_in_schema=False)
    async def _cluster_overview(request: Request):
        """Everything this front can send work to, with reachability — the
        /admin/cluster page. Front-native (registry + config), no engine hit."""
        if not front._has_cred(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        import asyncio as _aio
        from codai.cluster.overview import build_overview
        data = await _aio.get_event_loop().run_in_executor(
            None, build_overview, front, _rpc_endpoints())
        return JSONResponse(data)

    @app.get("/cluster/logs", include_in_schema=False)
    async def _cluster_logs(request: Request):
        """This front's recent output (its own lines and every engine line it
        re-emits), for a head's Cluster page. Node side."""
        if not _cluster_token_ok(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        try:
            n = max(1, min(2000, int(request.query_params.get("lines", "200"))))
        except ValueError:
            n = 200
        return JSONResponse({"node": _node_name(), "lines": recent_log_lines(n)})

    @app.get("/admin/api/cluster/logs", include_in_schema=False)
    async def _cluster_node_logs(request: Request):
        """Head side: the log tail of one node (``?node=NAME``), or of this
        front when ``node`` is blank."""
        if not front._has_cred(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        name = (request.query_params.get("node") or "").strip()
        try:
            n = max(1, min(2000, int(request.query_params.get("lines", "200"))))
        except ValueError:
            n = 200
        if not name:
            return JSONResponse({"node": _node_name(), "lines": recent_log_lines(n)})
        eng = next((e for e in front.registry.remotes() if e.name == name), None)
        if eng is None:
            return JSONResponse({"error": f"no node named {name!r}"}, status_code=404)
        try:
            r = await eng.http_short.get(eng.url + "/cluster/logs", params={"lines": n})
            if r.status_code != 200:
                return JSONResponse({"node": name, "error": f"HTTP {r.status_code}",
                                     "lines": []}, status_code=502)
            return JSONResponse(r.json())
        except Exception as exc:
            return JSONResponse({"node": name, "error": str(exc)[:200], "lines": []},
                                status_code=502)

    @app.get("/admin/api/usage", include_in_schema=False)
    async def _usage(request: Request):
        """Requests, errors and time per API key / model / kind since the front
        started — the same numbers /metrics exports, as a table."""
        if not front._has_cred(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        return JSONResponse(front.metrics.usage_tables())

    @app.get("/metrics", include_in_schema=False)
    async def _metrics(request: Request):
        """Prometheus exposition. Open when ``server.metrics_public`` is on,
        otherwise the same light credential the telemetry endpoints take."""
        pub = bool(getattr(config.server, "metrics_public", False))
        if not pub and not front._has_cred(request) and not _cluster_token_ok(request):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        from codai.frontproxy.metrics import render
        return Response(content=render(front), media_type="text/plain; version=0.0.4; charset=utf-8")

    # Serve the admin / Studio UI pages from the FRONT (rendered here, sessions
    # validated locally) so navigating the dashboard never waits on a GIL-busy
    # engine mid-generation. The engine handles only generation; pages live here.
    # Registered before the catch-all so page GETs aren't proxied. Login/logout/
    # change-password POST and all /admin/api/* data calls still fall through.
    try:
        from codai.frontproxy.ui_pages import register_ui_pages
        register_ui_pages(app, config_dir)
    except Exception as _exc:
        print(f"[front] could not register local UI pages ({_exc}); "
              f"pages will be proxied to the engine", flush=True)

    # Front-served admin DATA endpoints backed purely by auth.json (tokens, users)
    # — answered from disk so they stay live while the engine is busy generating.
    try:
        from codai.frontproxy.admin_data import register_admin_data
        register_admin_data(app, config_dir, config=config,
                            on_config_read=front._refresh_config_if_changed)
    except Exception as _exc:
        print(f"[front] could not register local admin-data endpoints ({_exc}); "
              f"they will be proxied to the engine", flush=True)

    # Anthropic Messages API (/v1/messages, /v1/messages/count_tokens): translated
    # to chat/completions and run through this same proxy, in process.
    from codai.frontproxy.anthropic_routes import register_anthropic
    register_anthropic(app, front)

    # Catch-all reverse proxy for everything else (admin UI, /v1 inference, files…).
    @app.api_route("/{path:path}", include_in_schema=False,
                   methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
    async def _proxy(path: str, request: Request):
        return await front.proxy(request)

    return app


def _serve_front(app, **uvicorn_kwargs) -> None:
    """Serve the front with uvicorn, but own the SIGINT/SIGTERM handling so a
    Ctrl-C ALWAYS tears the engines down — even if uvicorn's graceful shutdown
    hangs draining an in-flight proxy stream to a stuck (e.g. mid-CUDA) engine.

    On the first signal we ask uvicorn to exit AND arm a watchdog that force-stops
    the engines (escalating to SIGKILL of their process groups) after a short
    grace, regardless of whether the drain ever completes. A second Ctrl-C stops
    them immediately. As a backstop, engines are also stopped after serve returns.
    """
    import signal
    import threading
    import uvicorn

    supervisor = getattr(app.state.front, "supervisor", None)
    server = uvicorn.Server(uvicorn.Config(app, **uvicorn_kwargs))
    server.install_signal_handlers = lambda: None   # we manage signals ourselves

    state = {"hits": 0}

    def _handle(signum, _frame):
        state["hits"] += 1
        server.should_exit = True
        if state["hits"] >= 2:
            server.force_exit = True
            if supervisor is not None:
                supervisor.stop_all(grace=0.0)
            return
        try:
            print("\n[front] shutdown requested — stopping engines "
                  "(Ctrl-C again to force)…", flush=True)
        except Exception:
            pass   # a closed log pipe must not stop the shutdown below

        def _watchdog():
            # If the graceful drain hasn't finished promptly, force engines down
            # so a stuck upstream stream can't keep them (and us) alive.
            time.sleep(6.0)
            if supervisor is not None:
                supervisor.stop_all(grace=ENGINE_STOP_GRACE_S)
            server.force_exit = True
        threading.Thread(target=_watchdog, daemon=True).start()

    for _sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(_sig, _handle)
        except Exception:
            pass

    try:
        server.run()
    finally:
        # Backstop: whatever path we exited by, make sure no engine survives us.
        if supervisor is not None:
            supervisor.stop_all(grace=ENGINE_STOP_GRACE_S)


#: How long an engine gets to exit after SIGTERM at shutdown before its group is
#: SIGKILLed: it stops its model servers first, each of which may write its
#: prompt cache to disk (llamasrv_worker.STOP_WAIT_S). Under supervisord's
#: stopwaitsecs and the container's stop timeout.
ENGINE_STOP_GRACE_S = 25.0


class _TimestampedStdout:
    """Wrap a text stream so every new line begins with an ``[HH:MM:SS]`` tag.

    Lines that already carry a timestamp — engine lines re-emitted by the
    supervisor and uvicorn lines, both of which start with ``[`` + a digit — are
    passed through untouched (no double timestamp), as are in-place tqdm progress
    updates (which start with a carriage return). Splits only on ``\\n`` so a
    ``\\r`` inside a progress line is treated as ordinary content, preserving the
    single-line overwrite rendering. Unknown attributes (isatty/flush/fileno/…)
    delegate to the wrapped stream so TTY detection and flushing keep working."""

    def __init__(self, stream):
        self._stream = stream
        self._at_line_start = True
        self._partial = ""

    def _ring(self, text: str) -> None:
        """Keep the last lines (complete ones) for /cluster/logs."""
        try:
            self._partial += text
            if '\n' not in self._partial:
                return
            *lines, self._partial = self._partial.split('\n')
            for ln in lines:
                if ln.startswith('\r'):
                    ln = ln.rsplit('\r', 1)[-1]     # a progress bar: keep its last state
                if ln.strip():
                    _LOG_RING.append(ln[:400])
        except Exception:
            pass

    def write(self, s):
        if not s:
            return 0
        ts = f'[{time.strftime("%H:%M:%S")}]'
        parts = s.split('\n')
        buf = []
        for idx, part in enumerate(parts):
            if idx > 0:
                buf.append('\n')
                self._at_line_start = True
            if not part:
                continue
            if self._at_line_start:
                already_ts = part[:1] == '[' and part[1:2].isdigit()
                if not part.startswith('\r') and not already_ts:
                    buf.append(ts)
                self._at_line_start = False
            buf.append(part)
        out = ''.join(buf)
        self._ring(out)
        return self._stream.write(out)

    def __getattr__(self, name):
        return getattr(self._stream, name)


_LOG_RING = __import__("collections").deque(maxlen=2000)


def recent_log_lines(n: int = 200) -> list:
    """The front's last ``n`` output lines (what `docker logs` would show)."""
    items = list(_LOG_RING)
    return items[-n:] if n < len(items) else items


def run_front(config, args) -> None:
    """Build the front app, start engine supervision, and serve on the public port."""
    # Timestamp every terminal line the front emits (raw prints, uvicorn logs, and
    # re-emitted engine output) at HH:MM:SS. Installed before uvicorn binds its log
    # handlers so they write through the wrapped stream.
    if not isinstance(sys.stdout, _TimestampedStdout):
        sys.stdout = _TimestampedStdout(sys.stdout)
    config_dir = getattr(args, "config", None) if args is not None else None
    app = build_app(config, config_dir=config_dir)
    app.state.front.debug_engine = getattr(args, "debug_engine", False)
    host = config.server.host
    port = config.server.port
    from codai import __tagline__, __version__
    print(f"\n[front] CoderAI {__version__} — {__tagline__}")
    print(f"[front] front proxy on http://{host}:{port}")
    print(f"[front] Admin UI: http://{host}:{port}/admin")

    _log_config = _front_log_config(getattr(args, "debug_web", False))
    if config.server.https:
        import ssl
        keyfile = config.server.https_key_path
        certfile = config.server.https_cert_path
        if not (keyfile and certfile):
            print("[front] HTTPS requested but no cert/key configured; using HTTP.")
            _serve_front(app, host=host, port=port, log_config=_log_config)
            return
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile, keyfile)
        # uvicorn.Server reads ssl via Config(ssl_*), so pass cert/key paths.
        _serve_front(app, host=host, port=port, log_config=_log_config,
                     ssl_keyfile=keyfile, ssl_certfile=certfile)
    else:
        _serve_front(app, host=host, port=port, log_config=_log_config)
