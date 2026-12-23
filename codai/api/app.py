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

"""
FastAPI application module for codai API.
Contains the FastAPI app initialization, lifespan, and core endpoints.
"""

import asyncio
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import List, Optional, Union

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, ConfigDict, Field

from codai.broker.client import BrokerClient
from codai.broker.service import BrokerService

logger = logging.getLogger(__name__)

# Import from codai modules
from codai.pydantic.textrequest import ModelList
from codai.models.manager import model_manager, multi_model_manager
from codai.broker import build_capabilities_document, build_hardware_summary

# Import global state functions - re-export for backward compatibility
from codai.api.state import (
    get_load_mode,
    set_load_mode,
    get_global_args,
    set_global_args,
    set_global_file_path,
    get_global_debug,
    set_global_debug,
)

# Aliases for backward compatibility
global_debug = False
global_file_path = None


def set_global_debug_wrapper(debug: bool):
    """Set the global debug flag."""
    global global_debug
    global_debug = debug
    set_global_debug(debug)


def set_global_file_path_wrapper(path: str):
    """Set the global file path."""
    global global_file_path
    global_file_path = path
    set_global_file_path(path)


#: Boot phases recorded on the way up, served by /boot. Bounded and trivial:
#: this must never be a reason a process fails to start.
_BOOT_PHASES: list = []
_BOOT_T0 = time.time()


try:                              # before the first boot_phase() call
    from codai.api.podlog import install as _install_podlog
    _install_podlog()
except Exception:
    pass                          # a logging aid must never stop a boot


def boot_phase(what: str) -> None:
    """Record and print one boot step, with seconds since process start.

    Printed as well as recorded: the phases have to be in the pod console for
    the window before the port opens, and readable over HTTP after it.
    """
    line = f"[boot +{time.time() - _BOOT_T0:.1f}s] {what}"
    if len(_BOOT_PHASES) < 200:
        _BOOT_PHASES.append(line)
    print(line, flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    import asyncio as _asyncio
    boot_phase("lifespan start")

    # WHICH BUILD IS THIS. boot.sh already says so, but its phases are written
    # before the app exists -- to the container's stdout and the pod's own boot
    # log -- and the orchestrator collects a pod's log from the APP, so what it
    # fetches begins here. A pod serving a cached `:latest` therefore could not
    # be told from one serving a fresh image using the log an operator actually
    # reads, which is the question these variables were baked in to answer
    # (2026-10-22: an FP8 cache proved the new image only by inference, because
    # this line was not in the collected log).
    _tag = os.environ.get("CODERAI_IMAGE_TAG") or ""
    if _tag or os.environ.get("CODERAI_GIT_SHA"):
        boot_phase(f"build: image={_tag or 'unknown'} "
                   f"git={os.environ.get('CODERAI_GIT_SHA') or 'unknown'} "
                   f"profile={os.environ.get('PROFILE') or 'none'}")

    # Before anything schedules work: every `asyncio.to_thread` in this process
    # uses the loop's default executor, and an untold loop sizes it for
    # incidental background work rather than for a fan-out of blocking pod
    # calls. See codai/api/thread_pool.py.
    try:
        from codai.api.thread_pool import install_default_executor
        install_default_executor()
    except Exception as exc:
        print(f"[threads] could not size the default pool: {exc}", flush=True)

    # Operator-supplied caption fonts, before any render can ask for one. This
    # writes a fontconfig snippet into the user config, so the ffmpeg/libass
    # SUBPROCESS that burns captions resolves the same families this process
    # does -- a font found only here would still be substituted there.
    try:
        from codai.compose.media import register_operator_fonts
        _fdirs = register_operator_fonts()
        if _fdirs:
            boot_phase(f"fonts: registered {', '.join(_fdirs)}")
    except Exception as exc:
        print(f"[fonts] could not register operator fonts: {exc}", flush=True)

    # And then watch whether that loop is actually free. A synchronous call made
    # from a coroutine stops every request in the process, which from outside
    # looks like an overloaded upstream rather than a server that is not
    # running. See codai/api/loop_watch.py.
    try:
        from codai.api import loop_watch
        loop_watch.install()
    except Exception as exc:
        print(f"[loop] could not watch the event loop: {exc}", flush=True)

    async def _archive_cleanup_loop():
        from codai.api.archive import archive_manager
        while True:
            await _asyncio.sleep(3600)
            try:
                archive_manager.run_cleanup()
            except Exception:
                pass

    cleanup_task = _asyncio.create_task(_archive_cleanup_loop())
    broker_service = None
    broker_runtime = getattr(app.state, "broker_runtime", None)
    if broker_runtime is not None:
        broker_service = BrokerService(BrokerClient(broker_runtime), app)
        app.state.broker_service = broker_service
        broker_service.start()
    # Run initial cleanup on startup
    try:
        from codai.api.archive import archive_manager
        archive_manager.run_cleanup()
    except Exception:
        pass

    # Models this instance was seeded with (CODERAI_SEED_MODELS). A pod image
    # runs uvicorn on this app directly — it never executes codai/main.py — so
    # the startup registration that lives there does not happen here, and a
    # seeded pod would answer "not available" for everything. Registering in the
    # lifespan covers BOTH entry points.
    try:
        import codai.admin.routes as _admin_routes
        from codai.api.models_transfer import register_model_runtime
        _cm = getattr(_admin_routes, "config_manager", None)
        if _cm is None:
            # Nobody built one: under bare uvicorn neither main.py nor
            # build_system_app ran, so config_manager is still the module's
            # initial None and BOTH the seed list and the catalogue write below
            # would silently do nothing. Build it here — it is the same
            # ConfigManager over the same config_dir the other entry points use,
            # and loading it is what parses CODERAI_SEED_MODELS.
            from codai.platform_paths import legacy_style_config_dir
            from codai.config import ConfigManager
            _cm = ConfigManager(str(legacy_style_config_dir()))
            _cm.load()
            _admin_routes.set_config_manager(_cm)
            print("[seed] config manager bootstrapped for a bare-uvicorn start",
                  flush=True)
        _seeds = [e for e in (getattr(_cm, "_pending_seed_entries", None) or [])
                  if isinstance(e, dict) and e.get("path")]
        boot_phase(f"registering {len(_seeds)} seeded model(s)")
        for _entry in _seeds:
            register_model_runtime(_entry,
                                   _entry.get("model_type") or "text_models")
        if _seeds:
            boot_phase("seeded models registered: "
                       + ", ".join(str(e.get("alias") or e.get("path"))
                                   for e in _seeds)[:200])
    except Exception as _exc:
        boot_phase(f"SEED REGISTRATION FAILED: {_exc}")

    # Start any RunPod pod configured to stay warm. Pools are otherwise created
    # on first use, so the first request after a restart would still pay the cold
    # boot that `keep_warm` exists to avoid. In a thread: provisioning blocks for
    # minutes and must not hold up startup.
    try:
        import threading as _th
        from codai.api.runpod_worker import warm_configured_pools
        _th.Thread(target=warm_configured_pools, daemon=True,
                   name="runpod-warm").start()
    except Exception:
        pass

    # KV-aware admission control. Started HERE, in the lifespan, for the same
    # reason the seed registration is: a pod image runs uvicorn on this app
    # directly and never executes codai/main.py, so anything started only there
    # does not exist on a pod -- and a pod is the case this controller is for.
    try:
        from codai.api import admission
        import codai.admin.routes as _ar
        _cm = getattr(_ar, "config_manager", None)
        _srv = getattr(getattr(_cm, "config", None), "server", None)
        if _srv is not None:
            admission.start(_srv)
    except Exception as exc:
        print(f"[admission] not started: {exc}", flush=True)

    boot_phase("startup complete — accepting requests")

    yield

    try:
        from codai.api import admission
        if admission.controller is not None:
            await admission.controller.stop()
    except Exception:
        pass

    if broker_service is not None:
        await broker_service.stop()

    cleanup_task.cancel()
    try:
        await cleanup_task
    except _asyncio.CancelledError:
        pass

    # Shutdown
    multi_model_manager.cleanup()
    model_manager.cleanup()
    # Stop whisper-server if running
    if multi_model_manager.whisper_server:
        multi_model_manager.whisper_server.stop()


# Create the FastAPI app
app = FastAPI(
    title="OpenAI-Compatible API",
    description="OpenAI-compatible API supporting NVIDIA (CUDA) and Vulkan backends",
    version="2.0.0",
    lifespan=lifespan,
)


# Import routers from submodules
from codai.api.transcriptions import router as transcriptions_router
from codai.api.images import router as images_router
from codai.api.tts import router as tts_router
from codai.api.text import router as text_router
from codai.api.video import router as video_router
from codai.api.compose import router as compose_router
from codai.api.uploads import router as uploads_router
from codai.api.audio_gen import router as audio_gen_router
from codai.api.audio_stems import router as audio_stems_router
from codai.api.audio_clean import router as audio_clean_router
from codai.api.embeddings import router as embeddings_router
from codai.api.pipelines import router as pipelines_router
from codai.api.custom_pipelines import router as custom_pipelines_router
from codai.api.voice_clone import router as voice_clone_router
from codai.api.voice_convert import router as voice_convert_router
from codai.api.faceswap import router as faceswap_router
from codai.api.characters import router as characters_router
from codai.api.loras import router as loras_router
from codai.api.heretic import router as heretic_router
from codai.api.spatial import router as spatial_router
from codai.api.environments import router as environments_router
from codai.api.ocr import router as ocr_router
from codai.api.moderation import router as moderation_router
from codai.api.rerank import router as rerank_router
from codai.api.count_tokens import router as count_tokens_router
from codai.admin.routes import router as admin_router

# Import and add middleware
from codai.api.log import log_requests
from codai.api.ratelimit import RateLimitMiddleware, BearerAuthMiddleware
# Remote gateway: /v1 requests addressed to a model or capability configured as
# remote are replayed to that endpoint instead of being served here. Registered
# FIRST so it ends up innermost — auth, rate limiting and request logging all run
# before it. It no-ops without touching the body when nothing is configured remote.
from codai.api.remote_gateway import RemoteGatewayMiddleware
app.add_middleware(RemoteGatewayMiddleware)

app.middleware("http")(log_requests)
app.add_middleware(RateLimitMiddleware)
app.add_middleware(BearerAuthMiddleware)

# Reverse-proxy support: update ASGI scope with forwarded headers so that
# request.url, redirects, and url_for() reflect the public-facing URL.
try:
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware
    app.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")
except ImportError:
    pass


class _InternalAuthMiddleware:
    """Reject any HTTP request that doesn't carry the front's internal token.

    Active only when CODERAI_INTERNAL_TOKEN is set (i.e. this process is an engine
    spawned by the front). It binds 127.0.0.1, but this also blocks anything else on
    localhost from talking to the engine directly and bypassing the front. In
    single-process mode the token is unset and this is a no-op."""

    def __init__(self, app):
        self._app = app
        self._token = os.environ.get("CODERAI_INTERNAL_TOKEN")

    async def __call__(self, scope, receive, send):
        if self._token and scope.get("type") == "http":
            # The OCR fan-out gateway is the one exception, and it has to be: the
            # client is an OCR engine running as a subprocess of THIS process, and
            # it speaks plain OpenAI — surya's client sends a bearer token and
            # nothing else, and its /health and /v1/models probes send no headers
            # at all, so it cannot present the internal token however much we
            # would like it to. The path is not open: every route under it demands
            # a live lease (codai.ocr.gateway), a secret minted per attachment and
            # held only in memory, and BearerAuthMiddleware checks it too.
            if str(scope.get("path", "")).startswith("/v1/ocr/attach/"):
                await self._app(scope, receive, send)
                return
            headers = dict(scope.get("headers", []))
            got = headers.get(b"x-coderai-internal", b"").decode("latin-1")
            if got != self._token:
                await send({"type": "http.response.start", "status": 403,
                            "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body",
                            "body": b'{"error":"forbidden: engines are reachable only '
                                    b'through the front proxy"}'})
                return
        await self._app(scope, receive, send)


class _ForwardedPrefixMiddleware:
    """Populate ASGI root_path from X-Forwarded-Prefix / X-Script-Name headers."""

    def __init__(self, app):
        self._app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            headers = dict(scope.get("headers", []))
            prefix = (
                headers.get(b"x-forwarded-prefix", b"")
                or headers.get(b"x-script-name", b"")
            )
            if prefix:
                scope = dict(scope)
                scope["root_path"] = prefix.decode().rstrip("/")
        await self._app(scope, receive, send)


app.add_middleware(_ForwardedPrefixMiddleware)
# Added last → outermost: the internal-token gate runs before anything else, so a
# request without the front's token never reaches a route.
app.add_middleware(_InternalAuthMiddleware)

# Mount static files for admin dashboard
from fastapi.staticfiles import StaticFiles
from pathlib import Path
admin_static_dir = Path(__file__).parent.parent / "admin" / "static"
if admin_static_dir.exists():
    app.mount("/static/admin", StaticFiles(directory=str(admin_static_dir)), name="admin_static")

# Serve a favicon at the conventional /favicon.ico path so browsers stop 404-ing on it.
from fastapi.responses import FileResponse, Response as _FaviconResponse
_favicon_path = admin_static_dir / "favicon.ico"


@app.get("/logs", include_in_schema=False)
async def pod_logs(since: int = 0, limit: int = 2000):
    """This process's own output, from ``since`` onwards, with a cursor.

    The missing half of ``/boot``: that covers the way up, this covers the life
    after it. A rented pod is the one machine whose logs cannot be read from
    outside — RunPod serves none — so it has to be able to say it itself, and
    the renting install drains this into a file it keeps after the pod is gone.

    Same guard as every other pod route: on a pod the bearer token is required
    (CODERAI_API_TOKEN), so this is not a way to read an install's log without
    one.
    """
    from codai.api.podlog import tail
    return {"ok": True, **tail(since=since, limit=limit)}


@app.get("/boot", include_in_schema=False)
async def boot_progress():
    """What this process did on the way up, with timings.

    A pod is opaque: from container start to the first answered request there
    were minutes of silence, and a boot that failed looked exactly like a boot
    that was merely slow. The RunPod log API answered HTTP 400 when we went
    looking, so the pod has to be able to say it itself — this is readable the
    instant the port opens, which is well before the pod is useful.

    Includes boot.sh's phases (container start, GPU, seed list) when present, so
    one request covers the whole boot rather than just the Python half.
    """
    import os as _os
    out = {"ok": True, "pid": _os.getpid(), "phases": list(_BOOT_PHASES)}
    log = _os.environ.get("CODERAI_BOOT_LOG", "/tmp/coderai-boot.log")
    try:
        with open(log) as fh:
            out["container"] = [ln.rstrip("\n") for ln in fh][-40:]
    except OSError:
        pass          # not a pod, or the wrapper was bypassed
    return out


@app.get("/healthz", include_in_schema=False)
async def healthz():
    """Cheap liveness probe that touches no torch/model state.

    The front proxy's engine supervisor polls this to distinguish a *slow* engine
    (busy loading a model — the event loop may be blocked, so this can be late but
    will eventually answer) from a *dead* one (connection refused). It must stay
    trivial and dependency-free so it returns the instant the loop is free."""
    import os as _os
    return {"ok": True, "pid": _os.getpid()}


# Stock vLLM serves its readiness probe at /health, and clients written against
# it hard-code that path: surya-ocr's vLLM client probes {service_url}/health and
# declares the backend down on anything else, which left /v1/ocr permanently
# "not ready" against a coderai front. Aliases, so both conventions work.
# /v1/health is exempt from the Bearer check (see ratelimit._PROGRESS_PATHS):
# a readiness probe that needs a token is not a readiness probe.
@app.get("/health", include_in_schema=False)
@app.get("/v1/health", include_in_schema=False)
async def health_alias():
    return await healthz()


_ENGINE_VRAM_CACHE = {"at": 0.0, "vram": None, "names": {}}
_ENGINE_VRAM_TTL = 4.0   # seconds


def _cached_engine_vram():
    """This engine's CUDA VRAM, cached with a short TTL so the frequently-polled
    health endpoint doesn't hit the CUDA context on every call (which can stall
    behind a running forward pass and make the engine look 'not responding').
    Device names are static, so cached for the process lifetime."""
    import time as _t
    now = _t.monotonic()
    if _ENGINE_VRAM_CACHE["vram"] is not None and \
            (now - _ENGINE_VRAM_CACHE["at"]) < _ENGINE_VRAM_TTL:
        return _ENGINE_VRAM_CACHE["vram"]
    vram = None
    try:
        # Query VRAM context-free so an engine that never loads a torch model (the
        # GGUF/llama.cpp engine) doesn't pin a ~256 MiB CUDA context just to answer
        # this poll. Scope to THIS engine's cards: visible_gpu_memory() honours
        # CUDA_VISIBLE_DEVICES, so the Vulkan/Radeon engine (CUDA_VISIBLE_DEVICES="")
        # reports nothing here and falls back to its amdgpu card via sysfs — instead
        # of leaking the NVIDIA card's VRAM.
        from codai.models.gpu_query import visible_gpu_memory, amd_gpu_memory
        gpus = visible_gpu_memory() or amd_gpu_memory()
        if gpus:
            used = free = total = 0
            devs = []
            _names = _ENGINE_VRAM_CACHE["names"]
            for d in gpus:
                i, f, t = d["index"], d["free"], d["total"]
                used += (t - f); free += f; total += t
                if i not in _names:
                    _names[i] = d["name"]
                dev = {"index": i, "name": _names[i],
                       "free": round(f / 1e9, 2), "total": round(t / 1e9, 2)}
                # Utilisation and temperature when the collector could read
                # them. Reported per card so a caller can see WHICH card is
                # busy; absent rather than zero when unknown.
                for key in ("util", "temp"):
                    if isinstance(d.get(key), (int, float)):
                        dev[key] = round(float(d[key]), 1)
                devs.append(dev)
            n = len(devs)
            label = (devs[0]["name"] if n == 1 else f"{n}× GPU")
            vram = {"used": round(used / 1e9, 2), "free": round(free / 1e9, 2),
                    "total": round(total / 1e9, 2), "gpu": label,
                    "devices": devs, "device_count": n}
    except Exception:
        vram = _ENGINE_VRAM_CACHE["vram"]   # keep last-good on transient error
    _ENGINE_VRAM_CACHE["vram"] = vram
    _ENGINE_VRAM_CACHE["at"] = now
    return vram


@app.get("/internal/engine-state", include_in_schema=False)
async def internal_engine_state():
    """Auth-free engine introspection for the front proxy's router/aggregator.

    Engines bind 127.0.0.1 only, so this is not publicly reachable. Returns which
    models are resident (for model→engine routing) and this engine's GPU/VRAM (for
    cross-engine status aggregation). Kept cheap so it answers even mid-generation.
    """
    import os as _os
    try:
        loaded = list(multi_model_manager.models.keys())
    except Exception:
        loaded = []
    # Whisper-server models run as their own subprocess (tracked in whisper_servers,
    # not in .models). Surface each running server under both its id and `audio:`
    # alias so the front's cross-engine aggregation shows it as loaded — including
    # when it runs on a secondary engine.
    try:
        for _wid, _wsm in multi_model_manager.whisper_servers.items():
            if _wsm.is_running():
                loaded.append(_wid)
                loaded.append(f"audio:{_wid}")
                # Also surface the backing gguf path so the GGUF-file row in the
                # models page reflects that the file is in use by a running server.
                _mp = getattr(_wsm, "_model_path", None)
                if _mp:
                    loaded.append(_mp)
    except Exception:
        pass
    # A LoRA training job loads its base pipeline OUTSIDE the model manager (and
    # unloads all manager models first), so without this the engine would report 0
    # loaded models mid-training even though the GPU is fully busy. Surface the base
    # model being trained so the engines card reflects what's actually resident.
    try:
        from codai.api.loras import active_training_model
        _tm = active_training_model()
        if _tm and _tm not in loaded:
            loaded.append(_tm)
    except Exception:
        pass
    # VRAM is CACHED with a short TTL: this endpoint is polled every couple seconds
    # by the front's health monitor, and calling torch.cuda.mem_get_info /
    # get_device_name on EVERY poll can serialize behind the running generation on
    # the CUDA context and stall the handler past the poll timeout — which is exactly
    # what flips a busy engine to "not responding". Refresh at most every few seconds
    # (device names cached permanently — they don't change), so mid-generation polls
    # return the last snapshot instantly instead of blocking.
    vram = _cached_engine_vram()
    # Running tasks so the front can show cross-engine activity without needing a
    # session on this engine (sessions live only on the primary).
    tasks = []
    try:
        from codai.tasks import task_registry
        # Report active tasks AND the most recent terminal (done/cancelled/error) ones,
        # so the front's Tasks page can show the last-N history for EVERY engine — not
        # just running work. Without the terminal ones, finished generations on a
        # non-primary engine (e.g. radeon) never reach the front and vanish from the
        # page. Newest-first; cap the terminal slice to keep the ~2s status poll small.
        _all = task_registry.list()   # newest-first (active + recent terminal)
        _active = [t for t in _all if t.get("status") in ("running", "queued", "paused")]
        _recent = [t for t in _all if t.get("status") not in ("running", "queued", "paused")]
        tasks = _active + _recent[:10]
    except Exception:
        tasks = []
    # This engine's thermal cooldown state, so the front can show WHICH engine is
    # cooling (each engine pauses on its own GPUs; CPU pauses everything).
    cooling = None
    try:
        from codai.models import thermal
        cs = thermal.get_cooldown_state()
        if cs.get("active"):
            cooling = {"gpu": cs.get("gpu"), "cpu": cs.get("cpu"),
                       "message": cs.get("message")}
    except Exception:
        cooling = None
    # Whether the front's thermal supervisor currently holds this engine in a
    # cooperative pause (so the front can confirm the engine acknowledged it).
    paused = False
    try:
        from codai.models import thermal as _therm
        paused = _therm.external_pause_active()
    except Exception:
        paused = False
    # Per-model memory footprint for the engines card tooltip: measured VRAM
    # (in-memory truth from record_vram_delta, falling back to the config
    # estimate) plus the separately-measured host-RAM slice when the model is
    # CPU-offloading.
    loaded_info = []

    def _footprint(_k):
        """One model's footprint. Runs in a THREAD -- see below."""
        try:
            # A load that happened while the card was already full measures
            # a ~0 VRAM delta (free_before ≈ free_after) — never report that
            # as the model's footprint; take the max of measurement and the
            # config estimate.
            _meas = multi_model_manager._measured_vram_gb.get(_k) or 0
            _est = multi_model_manager._get_model_used_vram_gb(_k) or 0
            return max(float(_meas), float(_est))
        except Exception:
            return 0

    try:
        _seen_li = set()
        for _k in loaded:
            if _k in _seen_li:
                continue
            _seen_li.add(_k)
            # Off the event loop, deliberately. _get_model_used_vram_gb can
            # walk the HuggingFace cache (scan_cache_dir stats every blob of
            # every repo), which on a 900 GB cache takes seconds -- and this
            # endpoint is polled. The loop watchdog recorded 6631 stalls over
            # 0.5s with a worst of 13.0s, every one of them this call stack,
            # during which NO request of any kind was served.
            _vg = await asyncio.to_thread(_footprint, _k)
            _cfg = {}
            try:
                _cfg = multi_model_manager._config_for_model_key(_k) or {}
            except Exception:
                pass
            _rg = _cfg.get("measured_ram_gb") or 0
            # A model served by a PROXY backend (vLLM in its own process, a pod,
            # a remote) was never loaded here, so there is nothing measured: the
            # numbers above are a config ESTIMATE and the device string is a
            # decision about a load that never happened. Reported as truth, that
            # estimate claimed "CPU offload 8.1 GB" for a 4-bit model vLLM had
            # fitted entirely on the card -- the exact opposite of the fact an
            # operator needs. Say "served elsewhere" and leave the numbers out.
            _proxied = False
            try:
                _be = multi_model_manager.models.get(_k)
                _proxied = bool(getattr(_be, "_served_name", None)) or (
                    type(getattr(_be, "backend", _be)).__name__
                    in ("VllmBackend", "RunpodBackend", "RemoteOpenAIBackend"))
            except Exception:
                _proxied = False
            if _proxied:
                loaded_info.append({"model": _k, "device": "served by its own engine"})
                continue
            loaded_info.append({
                "model": _k,
                "vram_gb": round(float(_vg), 2) if _vg else 0,
                "ram_gb": round(float(_rg), 2) if _rg else 0,
                "device": multi_model_manager.model_devices.get(_k) or "",
            })
    except Exception:
        loaded_info = []
    # How close this node is to the limits that actually bind: host memory (the
    # measured ceiling -- an OCR pod was OOM-killed at 128 in-flight while the
    # GPU was never the constraint) and the serving engine's KV cache, queue
    # depth and PREEMPTION count. Reserved VRAM is not one of them: vLLM claims
    # its gpu_memory_utilization share up front, so it reads ~90% from boot
    # whether the pod is serving one request or sixty-four.
    load = {}
    try:
        from codai.api import serving_load, vllm_worker as _vw
        urls = _vw.running_service_urls()
        load = serving_load.snapshot(urls[0] if urls else "")
    except Exception:
        load = {}
    # What the admission controller has decided, and the cache size it decided
    # against. Reported rather than acted on from outside: the gate itself is on
    # the pod, because that is where the measurement is.
    admission = {}
    try:
        from codai.api import admission as _adm, vllm_worker as _vw2
        admission = dict(_adm.snapshot())
        for _k, _v in (_vw2.kv_capacity() or {}).items():
            admission[_k] = _v
    except Exception:
        admission = {}
    # Server subprocesses this engine owns (llama-server, vLLM, managed MoE
    # engines). Counted from the modules' own tables, and only if a module was
    # ever imported -- nothing is imported here to find out. The front never
    # idle-stops an engine with one running: some are launched detached and
    # would outlive the engine, holding VRAM nothing knows how to free.
    services = 0
    try:
        import sys as _sys
        for _mn in ("codai.api.llamasrv_worker", "codai.api.vllm_worker",
                    "codai.api.managed_engine_worker",
                    # The music workers' services hold the models' VRAM in
                    # a process of their own; counted so the engine that
                    # owns one is never idle-stopped out from under it.
                    "codai.api.acemusic_worker", "codai.api.acestep_worker"):
            _m = _sys.modules.get(_mn)
            if _m is not None:
                services += len(getattr(_m, "_services", None) or {})
    except Exception:
        services = 0
    gpu_reserved = None
    try:
        from codai.models import gpu_lock as _gl
        gpu_reserved = _gl.local_reason()
    except Exception:
        gpu_reserved = None
    # Loaded models being evicted right now: the front must not route a new
    # request to one on the strength of loaded_models (see Engine.leaving_models).
    try:
        leaving = list(multi_model_manager.leaving_models())
    except Exception:
        leaving = []
    return {"ok": True, "pid": _os.getpid(), "loaded_models": loaded,
            "leaving_models": leaving,
            # The same key gpu_lock._notify_siblings sends as "from", so a
            # sibling's adopted entry and its release notice match.
            "engine": _os.environ.get("CODERAI_ENGINE_NAME") or str(_os.getpid()),
            "gpu_reserved": gpu_reserved,
            "services": services,
            "loaded_info": loaded_info, "load": load, "admission": admission,
            "vram": vram, "tasks": tasks, "cooling": cooling, "paused": paused}


@app.post("/internal/evict-vram", include_in_schema=False)
async def internal_evict_vram(request: Request):
    """A co-located sibling engine (same GPU) asks this engine to release VRAM it
    can't evict itself — several engines can share one NVIDIA card. Frees what the
    caller asks for (``needed_gb``; JSON has no infinity, so a huge figure means
    the whole card), cheapest first; with ``wait`` a busy model stops taking new
    requests, finishes the ones in flight and is evicted too — a clean cross-engine
    swap instead of the sibling loading into its VRAM and both OOMing. A model
    still serving after the safety limit is reported in ``timed_out``. Runs in a
    thread so eviction's blocking CUDA frees don't stall the event loop."""
    import asyncio, json as _json
    try:
        data = _json.loads((await request.body()) or b"{}") or {}
    except Exception:
        data = {}
    try:
        needed_gb = float(data.get("needed_gb") or 0.0)
    except (TypeError, ValueError):
        needed_gb = 0.0
    wait = bool(data.get("wait", True))
    # No figure from the caller: this engine's own server.gpu_swap_wait_timeout_s.
    try:
        wait_timeout = float(data.get("wait_timeout") or 0.0) or None
    except (TypeError, ValueError):
        wait_timeout = None
    try:
        from codai.models.manager import multi_model_manager
        res = await asyncio.to_thread(
            multi_model_manager.release_vram_for_sibling, needed_gb, wait,
            wait_timeout, str(data.get("from_url") or "") or None)
        return {"ok": True, "freed_gb": float(res.get("freed_gb") or 0.0),
                "evicted": list(res.get("evicted") or []),
                "timed_out": list(res.get("timed_out") or []),
                "failed": list(res.get("failed") or []),
                "mutual": bool(res.get("mutual"))}
    except Exception as e:
        return {"ok": False, "error": str(e), "freed_gb": 0.0}


@app.post("/internal/evict-model", include_in_schema=False)
async def internal_evict_model(request: Request):
    """The front asks this engine to unload ONE model: a request on another
    card needs a card this model also holds (a model spanning two cards, see
    codai/frontproxy/multicard.py), and the engine owning that card cannot evict
    what it did not load. A busy model finishes its answers in flight first
    (bounded by ``wait_timeout``, else server.gpu_swap_wait_timeout_s)."""
    import asyncio, json as _json
    try:
        data = _json.loads((await request.body()) or b"{}") or {}
    except Exception:
        data = {}
    name = str(data.get("model") or "").strip()
    if not name:
        return {"ok": False, "error": "model required", "evicted": []}
    try:
        wait_timeout = float(data.get("wait_timeout") or 0.0) or None
    except (TypeError, ValueError):
        wait_timeout = None
    try:
        from codai.models.manager import multi_model_manager
        res = await asyncio.to_thread(
            multi_model_manager.release_model_for_card, name, wait_timeout,
            str(data.get("reason") or ""))
        return {"ok": True, **res}
    except Exception as e:
        return {"ok": False, "error": str(e), "evicted": []}


@app.post("/internal/gpu-reserve", include_in_schema=False)
async def internal_gpu_reserve(request: Request):
    """A co-located sibling engine (same GPU) reserves the card for an exclusive op
    (LoRA training). While reserved, this engine's model-load paths wait, so it
    doesn't load a model and contend with the sibling's training VRAM."""
    import json as _json
    try:
        data = _json.loads((await request.body()) or b"{}") or {}
    except Exception:
        data = {}
    try:
        from codai.models import gpu_lock
        gpu_lock.set_sibling(str(data.get("from") or "sibling"),
                             data.get("reason") or "sibling-reserved")
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.post("/internal/gpu-release", include_in_schema=False)
async def internal_gpu_release(request: Request):
    """Lift a sibling engine's GPU reservation (its exclusive op finished)."""
    import json as _json
    try:
        data = _json.loads((await request.body()) or b"{}") or {}
    except Exception:
        data = {}
    try:
        from codai.models import gpu_lock
        gpu_lock.set_sibling(str(data.get("from") or "sibling"), None)
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.post("/internal/thermal-pause", include_in_schema=False)
async def internal_thermal_pause(request: Request):
    """Front-driven thermal pause: the supervisor (which monitors temps centrally)
    asks this engine to stop generating. Honoured cooperatively at the next safe
    point — request entry / between tokens — via codai.models.thermal."""
    import json as _json
    try:
        data = _json.loads((await request.body()) or b"{}") or {}
    except Exception:
        data = {}
    try:
        from codai.models import thermal as _therm
        _therm.set_external_pause(True, reason=str(data.get("reason") or "thermal"))
    except Exception as e:
        return {"ok": False, "error": str(e)}
    # Gracefully idle any in-flight colibri generation via the PAUSE mux frame — it
    # decodes autonomously once submitted, so the between-tokens external-pause flag
    # alone can't stop it; this lets the cooperative pause actually cool the box
    # without the front escalating to SIGSTOP.
    try:
        from codai.api import colibri_worker
        colibri_worker.pause_all()
    except Exception:
        pass
    return {"ok": True, "paused": True}


@app.post("/internal/thermal-resume", include_in_schema=False)
async def internal_thermal_resume(request: Request):
    """Lift the front-driven thermal pause once the hardware has cooled."""
    try:
        from codai.models import thermal as _therm
        _therm.set_external_pause(False)
    except Exception as e:
        return {"ok": False, "error": str(e)}
    try:
        from codai.api import colibri_worker
        colibri_worker.resume_all()
    except Exception:
        pass
    return {"ok": True, "paused": False}


@app.post("/internal/reload-config", include_in_schema=False)
async def internal_reload_config(request: Request):
    """Live config refresh pushed by the front when models.json changes: re-read
    models.json and update this engine's assigned-model set, so /v1/models and
    request validation reflect added/removed models without a restart. Weights are
    untouched — (re)loading still happens lazily on the next request."""
    import json as _json
    try:
        body = await request.body()
        data = _json.loads(body or b"{}") or {}
    except Exception:
        data = {}
    n = 0
    try:
        from codai.admin.routes import config_manager
        if config_manager is not None and getattr(config_manager, "models_path", None):
            with open(config_manager.models_path) as _f:
                config_manager.models_data = _json.load(_f)
            _cats = ("text_models", "gguf_models", "vision_models", "image_models",
                     "audio_models", "tts_models", "video_models", "audio_gen_models",
                     "embedding_models", "spatial_models")
            n = sum(len(config_manager.models_data.get(c, []) or []) for c in _cats)
    except Exception as e:
        return {"ok": False, "error": str(e)}

    # Also re-read config.json. The admin API is served by the SYSTEM worker, so
    # a settings save updates that process's config — not this engine's, which is
    # where the remote gateway and the engine blocks are read. Without this,
    # configuring a remote capability or a RunPod account silently does nothing
    # until a restart.
    try:
        from codai.config import ConfigManager
        from codai.admin.routes import config_manager as _cm
        if _cm is not None and getattr(_cm, "config_dir", None):
            fresh = ConfigManager(str(_cm.config_dir))
            fresh.load()
            # The engine blocks too: a saved llamampere / strata / ... setting
            # otherwise reached a running engine only at its next restart.
            for _f in ("remotes", "runpod", "ds4", "colibri", "k3", "ktransformers",
                       "vllm", "server", "models", "offload", "image", "jobs",
                       "enhance", "ocr", "thermal", "broker", "cluster",
                       "llamasrv", "llamampere", "strata", "qwenflash", "magnitude",
                       "maya", "glmflashlite"):
                if hasattr(fresh.config, _f):
                    setattr(_cm.config, _f, getattr(fresh.config, _f))
    except Exception as exc:
        print(f"[reload] config.json refresh failed: {exc}", flush=True)

    try:
        from codai.models.manager import multi_model_manager
        assigned = data.get("assigned")
        if assigned is not None:
            multi_model_manager.set_assigned_models(set(assigned))
    except Exception:
        pass
    # A model's loop setting is read by its engine at launch: re-reading
    # models.json changes nothing for a model that is already loaded. Unload
    # the ones whose setting changed, so the next request launches them with
    # the new one. (This push is delivered only to an idle engine.)
    # Off the event loop: stopping a server waits for its process to exit.
    # The same holds for every other launch setting -- the per-engine block
    # (strata, llamampere, ...), the context, the projector: a running engine
    # server keeps what it started with, so a model whose settings changed is
    # unloaded and relaunched with them on its next request.
    def _unload_stale_loops():
        from codai.models.looping import stale_loop_models
        from codai.models.launch_sig import stale_launch_models
        from codai.models.manager import multi_model_manager as _mmm
        done = []
        loops = set(stale_loop_models(_mmm.models))
        _assigned = data.get("assigned")
        stale = stale_launch_models(
            _mmm.models, forget_unlisted=True,
            # An empty assignment means "no restriction" (one engine), not
            # "serve nothing": never unload everything on it.
            assigned=set(_assigned) if isinstance(_assigned, list) and _assigned else None)
        for key in list(dict.fromkeys(list(loops) + stale)):
            if _mmm.unload_model(key):
                done.append(key)
                what = "loop setting" if key in loops else "launch settings or listing"
                print(f"[reload] {key}: {what} changed — unloaded; the next "
                      "request loads it with the new settings", flush=True)
        return done
    unloaded = []
    try:
        import asyncio as _aio
        unloaded = await _aio.to_thread(_unload_stale_loops)
    except Exception as exc:
        print(f"[reload] loop-change check failed: {exc}", flush=True)

    # Invalidate the cached-models scan (it merges per-model config) so a saved
    # config edit is visible immediately when an engine serves the models page
    # (single-process / system-worker-down fallback).
    try:
        from codai.admin.routes import _invalidate_cache_scan
        _invalidate_cache_scan()
    except Exception:
        pass
    return {"ok": True, "models": n, "unloaded": unloaded}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    if _favicon_path.exists():
        return FileResponse(str(_favicon_path), media_type="image/x-icon")
    return _FaviconResponse(status_code=404)

# Include routers from submodules
app.include_router(transcriptions_router, tags=["Audio"])
app.include_router(images_router, tags=["Images"])
app.include_router(tts_router, tags=["Audio"])
app.include_router(text_router, tags=["Text"])
app.include_router(video_router, tags=["Video"])
# Composition and generic media uploads. Registered BEFORE the /v1/files/{filename}
# download route defined further down so /v1/files/upload and /v1/files/blob/{hash}
# are matched as themselves rather than as a filename.
app.include_router(compose_router, tags=["Video"])
app.include_router(uploads_router, tags=["Files"])
app.include_router(audio_gen_router, tags=["Audio"])
app.include_router(audio_stems_router, tags=["Audio"])
app.include_router(audio_clean_router, tags=["Audio"])
app.include_router(embeddings_router, tags=["Embeddings"])
app.include_router(pipelines_router, tags=["Pipelines"])
app.include_router(custom_pipelines_router, tags=["Pipelines"])
app.include_router(voice_clone_router, tags=["Audio"])
app.include_router(voice_convert_router, tags=["Audio"])
app.include_router(faceswap_router, tags=["Images"])
app.include_router(characters_router, tags=["Characters"])
app.include_router(loras_router, tags=["LoRAs"])
app.include_router(heretic_router, tags=["Heretic"])
app.include_router(environments_router, tags=["Environments"])
app.include_router(spatial_router, tags=["Spatial / 3D"])
app.include_router(ocr_router, tags=["OCR"])
# Retrieval chunking. A pure CPU text operation (no tokenizer, no model,
# no GPU), so every image serves it -- including the light-core ones.
from codai.api.chunking import router as chunking_router   # noqa: E402
app.include_router(chunking_router, tags=["Chunking"])
# The address an attached OCR engine drives: one stable URL of ours, forwarded
# per request to the least-busy server that holds the model. Not in the schema —
# it is machine-to-machine, authenticated by a lease rather than an API token.
from codai.ocr.gateway import router as ocr_gateway_router      # noqa: E402
app.include_router(ocr_gateway_router, include_in_schema=False)
app.include_router(rerank_router, tags=["Rerank"])
app.include_router(count_tokens_router, tags=["Text"])
app.include_router(moderation_router, tags=["Moderation"])
from codai.api.models_transfer import router as models_transfer_router
app.include_router(models_transfer_router, tags=["Models"])
from codai.api.model_test import router as model_test_router
app.include_router(model_test_router, tags=["Models"])
app.include_router(admin_router, tags=["Admin"])

# Only the admin *API* (POST /login, /admin/api/*) belongs here. The GUI PAGES
# live in frontproxy/ui_pages.py and are registered by the FRONT, deliberately:
# this app is what a capability pod runs, and a rented pod must not serve an
# admin login page on a public address. A pod image is not an orchestrator.


@app.exception_handler(400)
async def bad_request_says_why(request: Request, exc: HTTPException):
    """Log WHY a 400 happened on an upload path, then answer it unchanged.

    A malformed or truncated multipart body is rejected by the ASGI framework
    before any handler runs, so nothing of ours ever saw it and nothing was
    logged: a live run had 19 of 137 batches answered 400 and the only record
    anywhere was the access line. The client knew its documents had failed and
    this side could not say what was wrong with them -- not the filename, not
    the size, not even that it was the body rather than a field.

    Behaviour is unchanged; this only makes the class diagnosable.
    """
    detail = getattr(exc, "detail", "") or ""
    print(f"[http] 400 on {request.method} {request.url.path}: {detail!r} "
          f"(content-type {request.headers.get('content-type', '-')!r}, "
          f"content-length {request.headers.get('content-length', '-')}, "
          f"peer {getattr(getattr(request, 'client', None), 'host', '-')})",
          flush=True)
    return JSONResponse(status_code=400, content={"detail": detail or "bad request"})


#: Field names whose VALUE is never logged, matched case-insensitively as a
#: substring. A rejected body is diagnostic material, not a place to find a
#: credential, and a client that puts one in the wrong field must not have it
#: copied into a log that outlives the request.
_NEVER_LOG = ("token", "key", "secret", "password", "authorization", "bearer",
              "credential", "cookie")

#: How much of a long string value is shown. Enough to recognise a wrong
#: format, far too little to be a copy of the content.
_VALUE_CLIP = 80


def _loggable(name: str, value):
    """One field, reduced to what names the mistake and nothing more.

    A 422 body is the only thing that can say WHICH field a client got wrong,
    and on this install a training body carries dataset rows -- legal
    documents. So the shape is logged rather than the content: scalars in
    full, because `pods: "8"` versus `pods: 8` is exactly the kind of thing
    that gets rejected, and anything long or nested as a type and a size.
    """
    if any(w in str(name).lower() for w in _NEVER_LOG):
        return "<redacted>"
    if isinstance(value, bool) or value is None:
        return repr(value)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        if len(value) <= _VALUE_CLIP:
            return repr(value)
        return f"<str, {len(value)} chars, starts {value[:_VALUE_CLIP]!r}>"
    if isinstance(value, (list, tuple)):
        return f"<{type(value).__name__}, {len(value)} item(s)>"
    if isinstance(value, dict):
        return f"<object, keys {sorted(map(str, value))[:12]}>"
    return f"<{type(value).__name__}>"


@app.exception_handler(RequestValidationError)
async def validation_error_says_which_field(request: Request,
                                            exc: RequestValidationError):
    """Log WHICH field a 422 rejected, then answer it unchanged.

    A 422 is raised by the framework before any handler runs, so the only
    record was the access line: `POST /v1/loras/train/text 422`. Measured
    cost: a client was rejected twice in thirty seconds and neither side could
    say what was wrong with the body -- the client had the body and not the
    rule, this side had the rule and logged neither.

    The errors themselves are logged in full (they name the field and the
    rule), and the body is logged as SHAPE rather than content -- see
    :func:`_loggable`. Behaviour is unchanged; the response is the one FastAPI
    would have sent.
    """
    try:
        errs = exc.errors()
    except Exception:
        errs = []
    where = f"{request.method} {request.url.path}"
    peer = getattr(getattr(request, "client", None), "host", "-")
    lines = []
    for e in errs[:20]:
        loc = ".".join(str(x) for x in (e.get("loc") or ()))
        lines.append(f"{loc or '<body>'}: {e.get('msg') or e.get('type')}")
    print(f"[http] 422 on {where} (peer {peer}): "
          + ("; ".join(lines) if lines else "no detail"), flush=True)
    # The body's SHAPE, which is what says whether a field was missing, misnamed
    # or the wrong type.
    try:
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            # "EMPTY OBJECT" IN WORDS. An empty join printed `422 body shape:`
            # and nothing, which reads as a failure to describe the body
            # rather than as the finding -- and the finding is the whole
            # answer: a client whose retry sends `{}` after a 502 is reported
            # as "name: Field required" and looks like a schema disagreement.
            # Measured: two such retries per restart from a live client.
            shape = ", ".join(f"{k}={_loggable(k, v)}"
                              for k, v in sorted(body.items())[:40])
            print(f"[http] 422 body shape: "
                  + (shape or "{} — the body carried NO fields at all"),
                  flush=True)
        elif body is not None:
            print(f"[http] 422 body was {type(body).__name__}, not an object",
                  flush=True)
    except Exception as exc2:
        print(f"[http] 422 body could not be described: {exc2}", flush=True)
    return JSONResponse(status_code=422,
                        content={"detail": jsonable_encoder(errs)})


@app.exception_handler(StarletteHTTPException)
async def http_error_says_why(request: Request, exc: StarletteHTTPException):
    """Log the reason for a 5xx raised as an HTTPException, then answer it unchanged.

    A 400 is a statement about the request; a 500 is a statement about us, and
    this side logged the first and not the second. A capability sweep recorded

        POST /v1/embeddings model=geoclip          -> 500
        POST /v1/embeddings model=geoclip-location -> 500

    and the engine log held the thermal check, the VRAM estimate and then
    `DEBUG: Response status: 500` -- no detail, no traceback, no mention of a
    model. The detail existed ("Embedding failed: cannot identify image file
    <_io.BytesIO object ...>") and went only to the client, which in a sweep is
    a row in somebody else's report. Finding it meant replaying the request by
    hand against the running server.

    Registered on the EXCEPTION CLASS, not on status 500. Starlette pulls a
    handler registered for `500` (or `Exception`) out of the status table and
    gives it to ServerErrorMiddleware, which fires only for an UNHANDLED
    exception -- so `raise HTTPException(status_code=500, ...)`, which is how
    nearly every 500 in this codebase is raised, went straight past the first
    version of this handler and logged nothing. The 400 handler above works
    because 400 gets no such special treatment.

    A status-keyed handler still wins over this one, so that 400 handler keeps
    its own richer line.

    Behaviour is unchanged; this only makes the class diagnosable.
    """
    status = int(getattr(exc, "status_code", 500) or 500)
    detail = getattr(exc, "detail", "") or ""
    if status >= 500:
        print(f"[http] {status} on {request.method} {request.url.path}: "
              f"{detail!r} (peer "
              f"{getattr(getattr(request, 'client', None), 'host', '-')})",
              flush=True)
    headers = getattr(exc, "headers", None)
    return JSONResponse(status_code=status,
                        content={"detail": detail or "error"},
                        headers=headers)


@app.exception_handler(401)
async def unauthorized_redirect(request: Request, exc: HTTPException):
    """Redirect browser clients to login page on 401; return JSON for API clients."""
    accept = request.headers.get("accept", "")
    if "text/html" in accept:
        from fastapi.responses import RedirectResponse
        from codai.api.urlutils import get_public_prefix
        prefix = get_public_prefix(request)
        return RedirectResponse(url=f"{prefix}/login", status_code=302)
    return JSONResponse(status_code=401, content={"detail": exc.detail})


from codai.tasks import TaskCancelled, task_registry


@app.exception_handler(TaskCancelled)
async def task_cancelled_handler(request: Request, exc: TaskCancelled):
    """A worker observed its task was cancelled and unwound. Finish the task
    (cancelled) and return 499 (client-closed-request style). The task id is
    carried on the exception so any generation/training worker can simply
    `raise` without bookkeeping."""
    tid = exc.args[0] if exc.args else None
    if tid:
        task_registry.finish(tid, "cancelled", "cancelled by user")
    return JSONResponse(status_code=499, content={"detail": "Task cancelled", "task_id": tid})


from codai.models.host_ram import HostRamExhausted


@app.exception_handler(HostRamExhausted)
async def host_ram_exhausted_handler(request: Request, exc: HostRamExhausted):
    """A load was refused for want of host RAM.

    503, because this is the server declining to start work it cannot finish,
    and the condition is transient: the same request succeeds once a resident
    model is evicted or a smaller build is asked for. Registered once here
    rather than caught per route — the refusal can come from any path that
    loads a model (chat, images, video, audio), and every one of them should
    report the numbers instead of a bare 500.

    Before this existed the request did not fail at all: the host ran out of
    memory, the kernel killed the engine, and the client saw a dropped
    connection while every other model's requests died with it.
    """
    return JSONResponse(
        status_code=503,
        content={"error": {"message": exc.message(),
                           "type": "insufficient_host_memory",
                           "param": exc.model,
                           "code": "host_ram_exhausted",
                           "needed_gb": exc.need.gb,
                           "available_gb": exc.budget.gb,
                           "shortfall_gb": exc.shortfall_gb}},
    )


from codai.backends.gguf_preflight import GgufUnreadable


@app.exception_handler(GgufUnreadable)
async def gguf_unreadable_handler(request: Request, exc: GgufUnreadable):
    """A load was refused because this build cannot read the file.

    501, not 503: unlike the host-RAM refusal this is not transient and no
    amount of evicting or retrying changes it. The file stores weights in a
    quantization format the installed llama.cpp has no implementation for, so
    the honest answer is that the server will not be able to serve this model
    until it is replaced or the engine is upgraded — and a client that retries a
    503 forever should not be invited to.

    The type ids are carried out because they are the actionable part and
    nothing else reports them: they live in the GGUF tensor index, which no
    error message reads back to you.
    """
    return JSONResponse(
        status_code=501,
        content={"error": {"message": str(exc),
                           "type": "unsupported_model_format",
                           "param": exc.path,
                           "code": "gguf_unreadable",
                           "tensor_types": {str(k): v for k, v in exc.types.items()}}},
    )


from codai.models.manager import VramSwapTimeout, EvictionFailed, ModelLeaving


@app.exception_handler(ModelLeaving)
async def model_leaving_handler(request: Request, exc: ModelLeaving):
    """The model asked for is being evicted right now. 503 with Retry-After: the
    retry finds it gone and loads it again. It is never handed out mid-eviction."""
    return JSONResponse(
        status_code=503, headers={"Retry-After": "5"},
        content={"error": {"message": str(exc), "type": "model_swapping",
                           "code": "model_leaving"}},
    )


@app.exception_handler(VramSwapTimeout)
@app.exception_handler(EvictionFailed)
async def gpu_not_freed_handler(request: Request, exc: Exception):
    """A load was refused because the card could not be freed for it: a model
    on a co-located engine was still serving after the swap safety limit, or an
    evicted model's server would not exit. 503 -- transient, the next request
    tries again -- with the reason, instead of loading on top of a live model."""
    return JSONResponse(
        status_code=503,
        content={"error": {"message": str(exc),
                           "type": "gpu_busy",
                           "code": ("gpu_swap_timeout" if isinstance(exc, VramSwapTimeout)
                                    else "eviction_failed")}},
    )


@app.get("/v1/models", response_model=ModelList, summary="List available models", tags=["Core"])
async def list_models():
    """List available models."""
    models = multi_model_manager.list_models()
    return ModelList(data=models)


@app.get("/v1/models/history", summary="Model load / eviction history", tags=["Core"])
async def models_history(limit: int = 200, event: str = None):
    """When models were loaded and evicted on this engine, and why.

    Answers the question a slow render actually raises -- which swaps happened,
    what they cost, what triggered them -- without having to reconstruct it from
    the log, which rotates: on one production host 78% of the log was
    per-request debug and the 2,000-line view covered about four minutes.

    Each entry carries ``time``, ``event`` ('load' | 'evict'), ``model`` and
    ``engine``, plus whatever the call site knew: ``seconds`` (how long the load
    took), ``vram_gb`` (measured footprint), ``offloaded_gb``, ``strategy``, and
    for an eviction ``reason`` and ``freed_gb``. Newest first, in-memory and
    bounded, so it is empty after a restart.
    """
    return JSONResponse({"history": multi_model_manager.get_history(limit, event)})


def _admin_scoped_token(request) -> str:
    """The caller's bearer token when it carries the admin scope, else "".

    BearerAuthMiddleware has already established that the request is authorised;
    this is the narrower question of whether this particular key may read what
    the install spends.
    """
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        return ""
    token = auth[7:].strip()
    try:
        # The live SessionManager is the one the admin app built; auth.py only
        # defines the class. Imported lazily to keep app import order unchanged.
        from codai.admin.routes import session_manager
        if session_manager is None:
            return ""
        if session_manager.token_is_admin(token):
            return token
        # A key scoped to exactly this call was granted it on purpose: the
        # operator listed this path when minting it.
        if session_manager.token_allows(token, request.method, request.url.path):
            return token
        return ""
    except Exception:
        return ""


@app.get("/v1/runpod/spend", summary="RunPod spend and pod status", tags=["Core"])
async def runpod_spend(request: Request):
    """What the rented GPUs are costing, for an admin-scoped API key.

    The same figures the admin page shows, served over the normal API so an
    external monitor can poll them without an admin session. Ordinary keys are
    refused: a key that may ask a model a question has no business reading the
    account's spend.
    """
    if not _admin_scoped_token(request):
        raise HTTPException(status_code=403,
                            detail="this endpoint needs an admin-scoped API key")
    from codai.api import runpod_worker, runpod_ledger

    # THREE INDEPENDENT SNAPSHOTS, each with its own deadline, on the CONTROL
    # pool.
    #
    # They used to be one function on one thread from the default executor, and
    # that shape failed twice over. The thread had to be obtained from the pool
    # the request path also draws on, so during a boot wave there was none to
    # be had -- /v1/runpod/status answered nothing for 25s while /healthz
    # answered in 2.9ms. And once it did run, the three sources were sequential
    # with no bound between them, so the slowest decided the whole answer.
    #
    # This endpoint is the one surface an operator has for seeing WHY a server
    # is busy. It must therefore be incapable of hanging: whatever is not back
    # in time is reported as degraded and the rest is served. A partial answer
    # now beats a complete one after the incident.
    from codai.api.thread_pool import run_on_control_pool

    async def _part(fn, fallback, label):
        try:
            return await asyncio.wait_for(
                run_on_control_pool(fn), timeout=SNAPSHOT_PART_TIMEOUT_S)
        except asyncio.TimeoutError:
            # The thread keeps running and will finish; what we give up on is
            # WAITING for it, which is the only part that was hurting anyone.
            degraded.append(f"{label} did not answer in "
                            f"{SNAPSHOT_PART_TIMEOUT_S:.0f}s")
            return fallback
        except Exception as exc:                # noqa: BLE001 - reported, not raised
            degraded.append(f"{label} failed: {exc}")
            return fallback

    degraded: list = []
    pods, ledger, schedules = await asyncio.gather(
        _part(runpod_worker.pods_status, [], "the pod snapshot"),
        _part(runpod_ledger.totals, {"per_model": {}, "global": {}},
              "the spend ledger"),
        _part(runpod_worker.pools_schedule_status, [], "the warm-pod schedule"))
    # EVERY POD IN THE LISTING, not only the healthy ones.
    #
    # RunPod bills a pod from the moment it is created. A pod spends ~12
    # minutes booting -- pulling the image, then loading weights -- and is not
    # healthy for any of it, so counting only healthy pods reported a fleet
    # that is entirely in paid boot as FREE. Measured 2026-10-18: this field
    # said $0.59 while the account billed $4.72, and $0.00 while 13 pods billed
    # $7.67. A client reading it concluded nothing was being spent and kept
    # feeding work, which is the most expensive way for a number to be wrong.
    #
    # The healthy subset is still reported, separately and under a name that
    # says what it is: the ratio of the two is how much of the bill is boot,
    # which is the figure that tells an operator a ramp is too steep.
    live_hourly = sum((p.get("hourly_usd") or 0.0) for p in pods)
    serving_hourly = sum((p.get("hourly_usd") or 0.0) for p in pods
                         if p.get("healthy"))
    live_cost = sum((p.get("live_cost_usd") or 0.0) for p in pods)
    caps = {}
    try:
        # THE SHARED MANAGER LIVES IN `codai.admin.routes`. `codai.config` has
        # no `config_manager`, so this import raised every time and the except
        # swallowed it: `caps` has been silently empty in every answer this
        # endpoint has ever given, which is how an operator polling it never
        # saw the spend ceilings it is supposed to report. Same mistake, same
        # shape, as the one that pinned both thread pools to their floors.
        try:
            from codai.admin.routes import config_manager
        except Exception:
            from codai.config import config_manager
        cfg = config_manager.config.runpod if config_manager and config_manager.config else None
        if cfg is not None:
            caps = {"global_max_hourly_usd": cfg.global_max_hourly_usd,
                    "global_cost_limit_usd": cfg.global_cost_limit_usd,
                    "global_cost_period": cfg.global_cost_period,
                    "enabled": cfg.enabled}
    except Exception:
        caps = {}
    try:
        summary = runpod_worker.fleet_summary(pods)
    except Exception:
        summary = {}
    out = {"summary": summary, "pods": pods, "ledger": ledger, "caps": caps,
           "schedules": schedules,
           "live_hourly_usd": round(live_hourly, 4),
           "live_hourly_serving_usd": round(serving_hourly, 4),
           "live_hourly_booting_usd": round(live_hourly - serving_hourly, 4),
           "live_uncommitted_usd": round(live_cost, 4)}
    if degraded:
        # Named, because a zero that means "nothing is running" and a zero that
        # means "we could not look" must not read the same -- a monitor that
        # cannot tell them apart reports an idle fleet during an incident.
        out["degraded"] = degraded
    return out


@app.get("/v1/runpod/status", summary="RunPod fleet status", tags=["Core"])
async def runpod_status(request: Request):
    """How many pods are running, where, and which model — for an admin key.

    The same document as /v1/runpod/spend; this is the name to poll when the
    question is "what is the fleet doing" rather than "what is it costing".
    """
    return await runpod_spend(request)


class RunpodScaleRequest(BaseModel):
    model: str = Field(..., description="Model id whose pod pool to scale.")
    pods: int = Field(..., ge=0,
                      description="Warm pods to hold, clamped to the model's max_pods. "
                                  "0 releases the lease.")
    max_pods: Optional[int] = Field(
        None, ge=0,
        description="Cap the fleet at this many pods for the life of this "
                    "lease. May only NARROW the model's configured max_pods: a "
                    "larger number is clamped to it and reported back in "
                    "`notes`. `pods` is a FLOOR and says nothing about how "
                    "large the pool may grow, so a staged batch that wants "
                    "8 pods for its first stage sets both. 0 drops this "
                    "lease's own cap; omit to leave it as it is.")
    teardown: bool = Field(False,
                           description="Give the surplus pods back NOW rather than "
                                       "waiting out scale_down_after_s. Never goes "
                                       "below the model's own min_pods, and a pod "
                                       "with requests on it drains first.")
    gpu_types: Optional[Union[str, List[str]]] = Field(
        None,
        description="Cards THIS lease will accept, in preference order (a list, "
                    "or a comma-separated string). May only NARROW the model's "
                    "configured gpu_types: a card the operator did not list is "
                    "ignored and reported back in `notes`, and narrowing to "
                    "nothing allowed is a 400. Omit to use the model's own "
                    "preference.")
    allow_other_gpus: Optional[bool] = Field(
        None,
        description="false makes this lease wait for one of its gpu_types "
                    "instead of taking whatever else fits. May only be turned "
                    "OFF by a request: asking for true where the operator set "
                    "false is ignored and reported. Omit to use the model's own "
                    "setting.")
    wait_s: Optional[float] = Field(
        None, ge=0, le=600,
        description="How long to wait for the pool to answer before returning "
                    "`pending`. The work CONTINUES either way -- this bounds "
                    "the reply, not the scaling. 0 returns immediately with a "
                    "request id. Default 20s.")
    model_config = ConfigDict(extra="allow")


#: Background scale requests, by id, so a caller that stopped waiting can find
#: out how it ended. Bounded: a scale is a handful of fields and old ones are
#: dropped, because this must never become a place memory accumulates.
_scale_jobs: "dict" = {}
_scale_jobs_lock = threading.Lock()
SCALE_JOBS_MAX = 64
SCALE_WAIT_DEFAULT_S = 20.0

#: How long the fleet snapshot waits for any ONE of its three sources.
#:
#: Short on purpose. Each source is a few lock acquisitions and a small file
#: read; one that has not answered in this long is held by something, and
#: naming it as degraded is more useful than waiting for it.
SNAPSHOT_PART_TIMEOUT_S = 5.0


def _scale_job_put(job_id: str, payload: dict) -> None:
    with _scale_jobs_lock:
        _scale_jobs[job_id] = payload
        while len(_scale_jobs) > SCALE_JOBS_MAX:
            _scale_jobs.pop(next(iter(_scale_jobs)))


@app.post("/v1/runpod/scale", summary="Ask for warm pods on a model", tags=["Core"])
async def runpod_scale(body: RunpodScaleRequest, request: Request):
    """Let a client hold N pods warm for a model, up to its configured max_pods.

    For a client that KNOWS what is coming — a batch of a thousand documents —
    and would otherwise discover the pool one cold start at a time. The
    orchestrator already grows a pool under load
    (``scale_up_inflight_per_pod``), so this is not needed for ordinary traffic;
    it removes the ramp, it does not replace the autoscaler.

    The same call gives them back: ``pods: 0`` releases the lease, and
    ``teardown: true`` sheds the surplus immediately instead of waiting out
    ``scale_down_after_s``. A client that has just finished a batch knows the
    work has stopped, which the autoscaler can only infer from a timer — but it
    still cannot scale through the operator's own ``min_pods``, and a pod with
    requests on it drains rather than dying under them.

    ``gpu_types`` and ``allow_other_gpus`` let a lease say which cards it will
    accept. A caller measuring throughput knows something the operator cannot --
    that a number taken on a different card is not comparable with yesterday's,
    and that waiting for the right one beats paying a fallback's price for a
    result it cannot use. It may only ever NARROW the model's own choice, never
    widen it, and the narrowing dies with the lease: there is deliberately no way
    for a request to change a model's configuration.

    Deliberately NOT admin-scoped: the gate is per model
    (``allow_client_scale``), the number is clamped to ``max_pods``, and the
    ``max_pods`` is the other half of that, and the half that bounds what a
    batch may cost. ``pods`` is a FLOOR: it says what to hold ready, and the
    autoscaler is still free to grow the pool to the configured ``max_pods``
    for as long as work keeps arriving. A client running a staged batch — 8
    pods for the first stage, 32 for the next — needs to say how large the
    fleet may BECOME, which it does by sending both. Like ``gpu_types`` it may
    only ever narrow the operator's own number and it dies with the lease.
    ``pods: 0`` with a ``max_pods`` keeps the cap and holds nothing warm, which
    is what a client with a long tail of work wants; ``pods: 0`` alone releases
    the whole lease.

    The lease expires (``client_scale_ttl_s``, default 30 min) so a client that
    dies holding four A40s stops paying for them by itself. The account's $/hr and
    spend caps still refuse to provision regardless of what is asked here.
    """
    from codai.api import runpod_worker
    import uuid

    # OFF THE EVENT LOOP, and this is the important half. This endpoint used to
    # call straight into the pool from the coroutine, so while it hunted for
    # capacity -- dozens of (card, region) candidates, one network round trip
    # each -- the whole server was blocked. /v1/runpod/status stopped answering
    # during exactly the operation someone would poll it about, which makes a
    # slow rental look identical to an outage.
    job_id = uuid.uuid4().hex[:12]
    from codai.api.thread_pool import run_on_control_pool
    task = asyncio.create_task(run_on_control_pool(
        runpod_worker.set_client_pods,
        body.model, body.pods, teardown=bool(body.teardown),
        gpu_types=body.gpu_types, allow_other_gpus=body.allow_other_gpus,
        max_pods=body.max_pods))

    def _done(t):
        try:
            _scale_job_put(job_id, {"id": job_id, "state": "done",
                                    "result": t.result()})
        except BaseException as exc:            # noqa: BLE001 - recorded, not raised
            _scale_job_put(job_id, {"id": job_id, "state": "failed",
                                    "error": str(exc)})
    task.add_done_callback(_done)

    wait_s = (SCALE_WAIT_DEFAULT_S if body.wait_s is None
              else max(0.0, float(body.wait_s)))
    try:
        if wait_s <= 0:
            raise asyncio.TimeoutError
        return await asyncio.wait_for(asyncio.shield(task), timeout=wait_s)
    except asyncio.TimeoutError:
        # The scaling CONTINUES. Answering is what stopped, so a caller with a
        # 60s client timeout gets an answer instead of a dead socket, and a
        # rental that is merely slow stops looking like an outage.
        _scale_job_put(job_id, {"id": job_id, "state": "running"})
        return {"accepted": True, "pending": True, "request_id": job_id,
                "model": body.model, "requested": body.pods,
                "detail": (f"still finding capacity after {wait_s:.0f}s — the "
                           f"request is running; poll /v1/runpod/scale/"
                           f"{job_id}, or /v1/runpod/status for the fleet")}
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        # A narrowing that leaves nothing allowed: the caller's mistake, and it
        # must not quietly fall back to the operator's default.
        raise HTTPException(status_code=400, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"scale failed: {exc}")


@app.get("/v1/runpod/scale/{request_id}", summary="How a scale request ended",
         tags=["Core"])
async def runpod_scale_result(request_id: str):
    """The result of a scale that was still running when its caller gave up."""
    with _scale_jobs_lock:
        got = _scale_jobs.get(str(request_id or "").strip())
    if got is None:
        raise HTTPException(
            status_code=404,
            detail=f"no scale request {request_id!r} — it finished long enough "
                   f"ago to have been dropped, or it was never made. "
                   f"/v1/runpod/status has the fleet either way.")
    return got


class RunpodReleaseRequest(BaseModel):
    pod_id: str = Field(..., description="The pod to terminate, as reported by "
                                         "/v1/runpod/status.")
    reason: str = Field("released by client",
                        description="Recorded in the log and the spend ledger.")
    drain: bool = Field(True, description="Stop routing new work to the pod, let "
                        "the requests on it finish, then terminate it (or at "
                        "drain_timeout_s). The default: a client releasing a pod "
                        "almost never means to throw away the work on it.")
    drain_timeout_s: Optional[float] = Field(None, description="How long a drain "
                        "may take before the pod is terminated anyway. Default 900.")
    force: bool = Field(False, description="Terminate now, discarding any requests "
                        "in flight -- the button for a wedged pod. Overrides drain.")
    model_config = ConfigDict(extra="allow")


@app.post("/v1/runpod/release", summary="Terminate one pod by id", tags=["Core"])
async def runpod_release(body: RunpodReleaseRequest, request: Request):
    """Stop ONE pod, whatever pool it is in and whether or not it is in one.

    Every other path scales a POOL, which means a pod with no floor to lower
    could not be stopped from here at all: one adopted from another process,
    one left behind by a crash, one whose pool was reconfigured underneath it.
    The only remaining way to stop those billing was the RunPod console, and a
    pod this process cannot see is precisely the one that needs a button.

    ADMIN-SCOPED, unlike /v1/runpod/scale. Leasing warm pods is bounded by the
    model's own max_pods and expires by itself; terminating a named pod is
    neither bounded nor reversible, and the pod may be serving someone else's
    request. The reply says how many were in flight when it went.
    """
    if not _admin_scoped_token(request):
        raise HTTPException(status_code=403,
                            detail="terminating a named pod needs an "
                                   "admin-scoped API key")
    from codai.api import runpod_worker
    try:
        from codai.api.thread_pool import run_on_control_pool
        # Drained by default. Releasing a full pod outright sent every request
        # on it back to retry at once: a rotation that released six pods
        # together put ~45 retries on the rest in the same second (Aruba,
        # 2026-11-27). The automatic paths (scale-down, fleet release) already
        # drained; this by-id release was the one that did not.
        if body.drain and not body.force:
            try:
                timeout = float(body.drain_timeout_s or runpod_worker.DRAIN_TIMEOUT_S)
            except (TypeError, ValueError):
                timeout = runpod_worker.DRAIN_TIMEOUT_S
            return await run_on_control_pool(runpod_worker.drain_and_release_pod,
                                             body.pod_id, body.reason,
                                             max(10.0, timeout))
        return await run_on_control_pool(runpod_worker.release_pod,
                                         body.pod_id, body.reason)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"release failed: {exc}")


class RunpodRepurposeRequest(BaseModel):
    pod_id: str = Field(..., description="The pod to move, as reported by "
                                        "/v1/runpod/status.")
    to_pool: str = Field("", description="The pool to hand it to. Empty means "
                                        "the pool it came from, which with no "
                                        "image is a dry run: it restarts in "
                                        "place and goes back where it was.")
    image: str = Field("", description="The image to run instead. Empty leaves "
                                      "the image alone.")
    use_pool_env: bool = Field(True,
        description="Rewrite the pod's environment from the destination pool's "
                    "own launch plan (served model, bearer, admission gate). A "
                    "pod keeps the environment it BOOTED with, so a new image "
                    "without this comes up configured as the old pool.")
    restart: bool = Field(True, description="Restart the container in place so "
                                           "the change takes effect now.")
    force: bool = Field(False, description="Proceed even with requests in "
                                          "flight, discarding them.")
    wait_s: float = Field(900.0, description="How long to wait for the pod to "
                                            "answer before giving up and "
                                            "leaving it parked.")
    model_config = ConfigDict(extra="allow")


@app.post("/v1/runpod/repurpose", summary="Move a rented pod to another pool "
                                          "or image, in place", tags=["Core"])
async def runpod_repurpose(body: RunpodRepurposeRequest, request: Request):
    """Re-image a pod you already hold instead of renting the one you want.

    For when the card is sold out and you are standing on one. RunPod's `stop`
    releases the compute, so the ordinary way round — give this pod back, rent
    the right one — joins a queue that may not come back. A restart in place
    does not.

    The orchestration is in `runpod_worker.repurpose_pod`, including the step
    that matters: the pod is PARKED first, because its own pool terminates a
    pod that stops answering for ~135 seconds and these images boot in 6-14
    minutes. The reply says whether the machine survived; the hand-over to the
    destination pool finishes in the background and goes to the log.

    With no image and no destination this is a DRY RUN — worth doing once on an
    expendable pod before trusting it with a card you cannot re-rent.

    ADMIN-SCOPED, for the same reason /v1/runpod/release is: it is neither
    bounded nor reversible, and it takes a pod away from whoever is using it.
    """
    if not _admin_scoped_token(request):
        raise HTTPException(status_code=403,
                            detail="repurposing a pod needs an admin-scoped "
                                   "API key")
    from codai.api import runpod_worker
    env = None
    if body.use_pool_env and (body.image or body.to_pool):
        try:
            # With the pod's card: a pool that picks its engine per card
            # (engine_by_gpu) launches each card with a different env.
            _gpu = str((runpod_worker.registry_entry(body.pod_id) or {})
                       .get("gpu") or "")
            env = runpod_worker.pool_launch_env(body.to_pool, gpu=_gpu)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"could not work out the environment pool "
                       f"{body.to_pool!r} would launch with ({exc}). Pass "
                       f"use_pool_env=false to leave the pod's own "
                       f"environment alone.")
    try:
        from codai.api.thread_pool import run_on_control_pool
        return await run_on_control_pool(
            runpod_worker.repurpose_pod, body.pod_id, body.to_pool,
            body.image, env, body.restart, body.wait_s, body.force)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"repurpose failed: {exc}")


@app.get("/coderai/capabilities", summary="Server capability document", tags=["Core"])
async def get_broker_capabilities():
    """Return broker capability metadata."""
    return build_capabilities_document(hardware=build_hardware_summary())


@app.get("/v1/files/{filename}", summary="Download a generated file", tags=["Files"])
async def get_file(filename: str):
    """Serve uploaded/generated files.

    Generated files come from the output directory. An uploaded one (``up-``
    prefix, from /v1/files/upload) may instead sit in the cache store this
    install falls back to when no output directory is configured, so it is
    looked up there as well — otherwise an upload could be accepted and then
    not served back."""
    from codai.compose import media
    bases = [global_file_path]
    if filename.startswith(media.UPLOAD_PREFIX):
        bases.append(media.uploads_dir())
    for base in bases:
        if not base:
            continue
        # Prevent path traversal: resolve to real paths and confirm the result
        # stays inside the directory we are serving from.
        safe_base = os.path.realpath(base)
        candidate = os.path.realpath(os.path.join(base, filename))
        if not (candidate == safe_base or candidate.startswith(safe_base + os.sep)):
            raise HTTPException(status_code=403, detail="Access denied")
        if os.path.isfile(candidate):
            return FileResponse(candidate)
    raise HTTPException(status_code=404, detail="File not found")


_IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.gif'}
_VIDEO_EXTS = {'.mp4', '.webm', '.avi', '.mov'}
_AUDIO_EXTS = {'.wav', '.mp3', '.ogg', '.flac', '.aac', '.m4a'}


@app.get("/v1/archive", summary="List archived generations", tags=["Files"])
async def list_archive(request: Request):
    """List all generated files in the output directory."""
    if not global_file_path or not os.path.isdir(global_file_path):
        return {"files": []}
    from codai.api.urlutils import build_file_url
    files = []
    try:
        names = os.listdir(global_file_path)
    except OSError:
        return {"files": []}
    for fname in names:
        fpath = os.path.join(global_file_path, fname)
        if not os.path.isfile(fpath):
            continue
        ext = os.path.splitext(fname)[1].lower()
        if ext in _IMAGE_EXTS:
            ftype = 'image'
        elif ext in _VIDEO_EXTS:
            ftype = 'video'
        elif ext in _AUDIO_EXTS:
            ftype = 'audio'
        else:
            continue
        stat = os.stat(fpath)
        files.append({
            'filename': fname,
            'type': ftype,
            'size': stat.st_size,
            'created': stat.st_mtime,
            'url': build_file_url(fname, request),
        })
    files.sort(key=lambda f: f['created'], reverse=True)
    return {"files": files}


@app.delete("/v1/archive/{filename}", summary="Delete an archived file", tags=["Files"])
async def delete_archive_file(filename: str):
    """Delete a generated file from the output directory."""
    if not global_file_path:
        raise HTTPException(status_code=404, detail="File not found")
    safe_base = os.path.realpath(global_file_path)
    candidate = os.path.realpath(os.path.join(global_file_path, filename))
    if not (candidate == safe_base or candidate.startswith(safe_base + os.sep)):
        raise HTTPException(status_code=403, detail="Access denied")
    if not os.path.isfile(candidate):
        raise HTTPException(status_code=404, detail="File not found")
    os.remove(candidate)
    return {"deleted": filename}
