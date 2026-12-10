# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Simple in-process token-bucket rate limiter middleware.

Each distinct (client-IP, route-prefix) pair gets its own bucket.
Limits are configured via RateLimitConfig.  The defaults below are
intentionally generous; tighten them through the config file or CLI.

Endpoints covered:
  /v1/chat/completions      — expensive LLM inference
  /v1/images/               — image generation
  /v1/audio/                — TTS / STT / audio generation
  /v1/video/                — video generation
  /v1/embeddings            — embedding
  /v1/completions           — legacy completions
"""

import hmac
import os
import time
import threading
from collections import defaultdict
from typing import Dict, Tuple

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware


# Lightweight, read-only generation-progress polls. Clients (e.g. the township
# script) poll these ~once/second WHILE a generation runs, so they must be exempt
# from BOTH auth and rate limiting — otherwise the polls consume the rate budget
# and the actual generation request gets 429'd (and the polls themselves 429,
# leaving the step bar stuck).
_PROGRESS_PATHS = {
    "/v1/images/progress",
    "/v1/video/progress",
    "/v1/audio/progress",
    "/v1/loras/progress",
    # Readiness probes. vLLM-shaped clients (surya-ocr's among them) probe
    # /health or /v1/health before sending anything and treat a 401 as "down",
    # so these must answer without a token, exactly as /healthz does.
    "/v1/health",
}


#: Read-only job-status documents, polled for as long as a job runs. They are
#: NOT in _PROGRESS_PATHS because that set also waives authentication, and a
#: composition's status names its output URL -- it is per-job and per-caller, so
#: it stays behind the Bearer check. What it must not do is spend the generation
#: budget: /v1/video/ allows 10 requests a minute, and a client that renders,
#: edits and polls from one IP spent that budget on the polls and got 429 on the
#: real work. Matched as a prefix because the job id is part of the path, and
#: only for GET, so the sibling POST .../cancel stays limited.
_STATUS_POLL_PREFIXES = (
    "/v1/video/compose/",
    "/v1/video/talking-head/",
)


def _is_status_poll(method: str, path: str) -> bool:
    """Whether this is a cheap read-only status poll of a long-running job."""
    if str(method or "").upper() != "GET":
        return False
    return any(path.startswith(p) for p in _STATUS_POLL_PREFIXES)


def _unauthorized():
    return JSONResponse(
        status_code=401,
        content={
            "error": {
                "message": "Invalid API key. Provide a valid Bearer token.",
                "type": "invalid_request_error",
                "code": "invalid_api_key",
            }
        },
    )



def _cluster_token() -> str:
    try:
        from codai.admin.routes import config_manager
        return getattr(getattr(config_manager.config, "cluster", None), "token", "") or ""
    except Exception:
        return ""

class BearerAuthMiddleware(BaseHTTPMiddleware):
    """Reject /v1/ API requests that lack a valid Bearer token or active web session."""

    _EXEMPT_PATHS = _PROGRESS_PATHS

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if not path.startswith("/v1/") or path in self._EXEMPT_PATHS:
            return await call_next(request)

        # Requests from the ASGI broker bridge are in-process and have no real
        # Bearer token. Identify them by the sentinel server tuple set in asgi_bridge.py.
        if request.scope.get("server") == ("internal", 80):
            return await call_next(request)

        # Requests the front relays on behalf of an ALREADY-authenticated caller —
        # the AISBF broker authenticates at the aisbf layer (registration token), so
        # those requests carry no end-user Bearer. The front marks them with the
        # internal shared token in x-coderai-broker-authed. It's unforgeable by
        # external clients (only the front knows the token, and the front strips any
        # client-supplied copy), so trust it and skip the end-user Bearer check.
        # NOTE: this is NOT the plain internal token, which rides on EVERY front→engine
        # request (direct included) — so direct requests still require a real Bearer.
        _int = os.environ.get("CODERAI_INTERNAL_TOKEN")
        if _int and request.headers.get("x-coderai-broker-authed", "") == _int:
            return await call_next(request)

        # A token supplied by the environment. This is how a REMOTE coderai — a
        # capability pod — is locked: it has no auth.json to seed, and a RunPod
        # proxy URL is reachable by anyone who learns it, so the pod must refuse
        # requests that don't carry the token its owner launched it with.
        auth_header = request.headers.get("authorization", "")
        _env_token = os.environ.get("CODERAI_API_TOKEN", "")
        if _env_token and auth_header.lower().startswith("bearer "):
            if hmac.compare_digest(auth_header[7:].strip(), _env_token):
                return await call_next(request)
        # An OCR engine attached to the fan-out gateway. It is a subprocess of
        # this install with no account and no API token; the credential it was
        # given is a lease, minted per attachment and held only in memory, and it
        # authorises nothing but its own gateway path.
        #
        # The lease is taken from the PATH, not the header, because the engine's
        # probes carry no header: surya checks /health and /v1/models with a bare
        # httpx GET (see surya/inference/backends/spawn.py) and refuses to attach
        # at all if /health is not 200. A bearer is still accepted and still has
        # to be a valid lease — it is what its chat requests send.
        if path.startswith("/v1/ocr/attach/"):
            try:
                from codai.ocr.gateway import token_is_valid
                lease_tok = path[len("/v1/ocr/attach/"):].split("/", 1)[0]
                if token_is_valid(lease_tok):
                    return await call_next(request)
            except Exception:
                pass
        # The shared cluster token (Settings → Cluster, or CODERAI_CLUSTER_TOKEN
        # on a capability image): what a head that discovered this install
        # presents on every request it forwards here.
        if auth_header.lower().startswith("bearer "):
            _ctok = os.environ.get("CODERAI_CLUSTER_TOKEN", "") or _cluster_token()
            if _ctok and hmac.compare_digest(auth_header[7:].strip(), _ctok):
                return await call_next(request)

        from codai.admin import routes as _admin_routes
        sm = _admin_routes.session_manager
        if sm is None:
            # No local user database. With an env token configured we have already
            # checked it above, so anything reaching here is unauthenticated.
            if _env_token:
                return _unauthorized()
            return await call_next(request)

        # Accept a valid Bearer token
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
            if sm.verify_token(token):
                return await call_next(request)
            # A path-scoped key: only the exact calls it lists.
            if sm.token_allows(token, request.method, request.url.path):
                return await call_next(request)

        # Accept a valid web session cookie (logged-in browser user)
        cookie = request.cookies.get("session", "")
        if cookie.endswith(".MUST_CHANGE"):
            cookie = cookie[:-12]
        if cookie and sm.validate_session(cookie):
            return await call_next(request)

        return _unauthorized()


# Per-route-prefix defaults: (max_requests, window_seconds)
_DEFAULT_LIMITS: Dict[str, Tuple[int, int]] = {
    "/v1/chat/completions": (60, 60),
    "/v1/completions":      (60, 60),
    "/v1/images/":          (30, 60),
    "/v1/audio/":           (60, 60),
    "/v1/video/":           (10, 60),
    # Embeddings are cheap and legitimately arrive in bulk (indexers embedding
    # whole corpora at several req/s) — keep this an abuse guard, not a throttle.
    "/v1/embeddings":       (1200, 60),
}

# API prefixes that count against the request queue
_QUEUED_PREFIXES = ("/v1/",)

# Global toggle — set to False to disable rate limiting entirely.
RATE_LIMITING_ENABLED = True


def _env_limits() -> Dict[str, Tuple[int, int]]:
    """Per-prefix overrides from the environment, as ``prefix=count/window``.

    This exists because the limit was a module constant: 60 requests per minute
    on /v1/chat/completions, with no config and no way to move it. On a RENTED
    POD that is the orchestrator's own ceiling — one client IP, so one bucket —
    and it silently discarded most of a GPU that was being paid for by the hour.
    It was also measured as if it were hardware: three OCR engines appeared to
    "fall over" at 32 concurrent pages, and all three were simply out of window.

        CODERAI_SERVER_RATE_LIMITS="/v1/chat/completions=600/60,/v1/audio/=300/60"
        CODERAI_SERVER_RATE_LIMIT_ENABLED=0     # off entirely
    """
    raw = (os.environ.get("CODERAI_SERVER_RATE_LIMITS") or "").strip()
    out: Dict[str, Tuple[int, int]] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        prefix, _, spec = item.partition("=")
        count, _, window = spec.partition("/")
        try:
            out[prefix.strip()] = (int(count), int(window or 60))
        except ValueError:
            continue
    return out


def _limits_enabled() -> bool:
    flag = (os.environ.get("CODERAI_SERVER_RATE_LIMIT_ENABLED") or "").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return RATE_LIMITING_ENABLED


class _Bucket:
    """Fixed-window counter."""
    __slots__ = ("count", "window_start")

    def __init__(self, now: float):
        self.count = 0
        self.window_start = now



class RateLimitMiddleware(BaseHTTPMiddleware):
    """Apply per-IP, per-route-prefix rate limiting to API endpoints."""

    def __init__(self, app, limits: Dict[str, Tuple[int, int]] = None):
        super().__init__(app)
        self._limits = dict(limits or _DEFAULT_LIMITS)
        self._limits.update(_env_limits())
        self._enabled = _limits_enabled()
        if not self._enabled:
            print("[ratelimit] disabled by CODERAI_SERVER_RATE_LIMIT_ENABLED",
                  flush=True)
        else:
            moved = {k: v for k, v in _env_limits().items()}
            if moved:
                print(f"[ratelimit] overridden: {moved}", flush=True)
        # (client_ip, prefix) → _Bucket
        self._buckets: Dict[Tuple[str, str], _Bucket] = defaultdict(lambda: _Bucket(time.monotonic()))
        self._lock = threading.Lock()

    def _get_prefix(self, path: str) -> str:
        for prefix in self._limits:
            if path.startswith(prefix):
                return prefix
        return ""

    # Lightweight polling endpoints that must never be rate-limited
    _EXEMPT_PATHS = _PROGRESS_PATHS

    async def dispatch(self, request: Request, call_next):
        if not self._enabled:
            return await call_next(request)

        path = request.url.path

        if path in self._EXEMPT_PATHS or _is_status_poll(request.method, path):
            return await call_next(request)

        # Queue-size enforcement for authenticated API requests (not for status
        # polls). PER-MODEL: the request is rejected only when its own model's
        # queue is full — other loaded models keep accepting and run in
        # parallel. (request.body() caches, so downstream handlers still read it.)
        if path not in self._EXEMPT_PATHS and any(path.startswith(p) for p in _QUEUED_PREFIXES):
            from codai.queue.manager import queue_manager
            _model = None
            if request.method == "POST" and "json" in (
                    request.headers.get("content-type") or ""):
                try:
                    import json as _json
                    _model = (_json.loads(await request.body() or b"{}")
                              or {}).get("model")
                except Exception:
                    _model = None
            if await queue_manager.is_full_for(_model or ""):
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": {
                            "message": "Server queue is full. Please retry later.",
                            "type": "rate_limit_error",
                            "code": 429,
                        }
                    },
                    headers={"Retry-After": "5"},
                )

        prefix = self._get_prefix(path)
        if not prefix:
            return await call_next(request)

        max_req, window = self._limits[prefix]
        client_ip = (
            request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )
        key = (client_ip, prefix)
        now = time.monotonic()

        with self._lock:
            bucket = self._buckets[key]
            if now - bucket.window_start >= window:
                bucket.count = 0
                bucket.window_start = now
            bucket.count += 1
            count = bucket.count

        remaining = max(0, max_req - count)
        reset_at = int(time.time() + (window - (now - self._buckets[key].window_start)))

        if count > max_req:
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "message": "Rate limit exceeded. Please slow down.",
                        "type": "rate_limit_error",
                        "code": 429,
                    }
                },
                headers={
                    "X-RateLimit-Limit": str(max_req),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_at),
                    "Retry-After": str(window),
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(max_req)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Reset"] = str(reset_at)
        return response
