# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Remote gateway — forward any /v1 request to a coderai running elsewhere.

The isolated-venv subsystems each grew a ``service_url`` of their own, and text
models can be pointed at any OpenAI endpoint (codai/backends/remote_openai.py).
Everything else — images, video, embeddings, rerank, OCR, TTS, STT, voice
cloning, audio generation, stems, 3D, pipelines — loads its model in-process
with no service layer to redirect. Writing thirteen more services would be the
long way round; this is the short one.

Because a coderai exposes the whole API, *another coderai* is a perfectly good
remote for any of them. This middleware sits in front of the routes and, when a
request is addressed to something configured as remote, replays it verbatim to
that endpoint and streams the answer back. The client sees no difference; the
local process never loads the model.

Two levels of routing, most specific first:

1. per model — a models.json entry with ``service_url`` (the same field the
   remote text backend uses), matched against the request's ``model``;
2. per capability — ``remotes.endpoints`` in config.json, e.g.
   ``{"images": "http://gpu-box:8000", "video": "https://pod-xyz/"}``,
   keyed by the capability the path belongs to.

Chat and completions are deliberately NOT handled here: those go through
RemoteOpenAIBackend, which keeps usage accounting, tool parsing and the model
manager's bookkeeping intact.

Cost: when nothing is configured as remote the middleware returns on its first
branch and the body is never buffered.
"""

from codai.api import pod_http
import json
import os
import time
import threading
import re
from typing import Optional, Tuple

#: Path prefix -> capability name. Longest prefix wins, so the specific audio
#: paths are matched before the generic ones.
_CAPABILITY_PREFIXES = (
    ("/v1/audio/transcriptions", "stt"),
    ("/v1/audio/translations", "stt"),
    ("/v1/audio/diarization", "speaker"),
    ("/v1/audio/speaker", "speaker"),
    ("/v1/audio/speakers", "speaker"),
    ("/v1/audio/speech", "tts"),
    ("/v1/audio/clone", "voice"),
    ("/v1/audio/voices", "voice"),
    ("/v1/audio/convert", "voice"),
    ("/v1/audio/watermark", "voice"),
    ("/v1/audio/generate", "audio_gen"),
    # Progress polling has to follow the job: it is the remote that is rendering.
    ("/v1/audio/progress", "audio_gen"),
    ("/v1/audio/stems", "stems"),
    ("/v1/audio/cleanup", "audio_clean"),
    ("/v1/images/to3d", "spatial"),
    ("/v1/images/from3d", "spatial"),
    ("/v1/images/faceswap", "faceswap"),
    ("/v1/images", "images"),
    ("/v1/video/to3d", "spatial"),
    ("/v1/video/from3d", "spatial"),
    ("/v1/video", "video"),
    ("/v1/3d", "spatial"),
    ("/v1/embeddings", "embeddings"),
    # Moderation runs where the models are. It rides the IMAGES capability
    # rather than inventing one of its own: its models are an image
    # classifier and a face detector, the images pod already carries that
    # kind of weight, and a `moderation` capability would be one nothing
    # advertises -- so every request would fall back to local anyway. Keeping
    # it with images also means a pod that generated the picture can screen it
    # without the bytes crossing the wire twice.
    ("/v1/moderation", "images"),
    # Retrieval chunking rides the EMBEDDINGS capability rather than inventing
    # one of its own. Two reasons: chunks are on their way to be embedded, so
    # the machine that will embed them is the natural place to cut them; and the
    # embeddings image is full-core, so it carries the chunker. Inventing a
    # `chunk` capability would mean a capability nothing advertises, and renting
    # a GPU pod to run a regex split.
    #
    # It is pure CPU either way -- token counts are characters /
    # chars_per_token, no tokenizer, no model -- so forwarding it is about WHERE
    # the CPU is, which matters when the orchestrator is the busy box.
    ("/v1/chunk", "embeddings"),
    ("/v1/rerank", "rerank"),
    ("/v1/ocr", "ocr"),
    ("/v1/loras", "loras"),
    ("/v1/faceswap", "faceswap"),
)

#: filename -> the remote base that produced it. A generated file lives on the
#: machine that rendered it, and `response_format: "url"` hands the client a URL
#: built from THAT machine's base — unreachable from here, and a 404 if fetched
#: locally. So rewrite those URLs to point at this instance and remember where to
#: fetch them from. Bounded: this is a routing hint, not a store.
_FILE_ORIGINS: "OrderedDict[str, str]" = None
_FILE_ORIGINS_MAX = 4096


def _remember_file(filename: str, base: str) -> None:
    global _FILE_ORIGINS
    from collections import OrderedDict
    if _FILE_ORIGINS is None:
        _FILE_ORIGINS = OrderedDict()
    _FILE_ORIGINS[filename] = base
    _FILE_ORIGINS.move_to_end(filename)
    while len(_FILE_ORIGINS) > _FILE_ORIGINS_MAX:
        _FILE_ORIGINS.popitem(last=False)


def file_origin(filename: str) -> str:
    return (_FILE_ORIGINS or {}).get(filename, "")


#: Handled by RemoteOpenAIBackend instead — see the module docstring. The two
#: transfer endpoints are here for a different reason: an upload is addressed to
#: the instance it is sent to (that is the whole point of sending it), so
#: forwarding one would bounce the weights straight back out again.
_SKIP_PATHS = ("/v1/chat/completions", "/v1/completions", "/v1/models",
               "/v1/models/upload", "/v1/models/uploaded", "/v1/models/register",
               # The test run dispatches its own probe; forwarding the test
               # itself would test the remote's routing, not ours.
               "/v1/models/test",
               # …and this one answers "what does THIS process believe?", which
               # is only meaningful locally. Forwarded, it would report the pod's
               # view of a config the pod does not have — the exact confusion it
               # was added to end.
               "/v1/models/test/state",
               # This install's own media store: an upload must land where THIS
               # front serves /v1/files from, and the existence check answers for
               # this store. Forwarding either would put the bytes on a pod that
               # is gone an hour later.
               "/v1/files/upload", "/v1/files/blob/{hash}",
               # /v1/decision is a thin local wrapper: it calls /v1/chat/completions
               # itself (which IS routed to the model, wherever it runs) and only
               # turns the first-token logprobs into a letter distribution. The
               # model call travels; this scoring step stays on the front.
               "/v1/decision",
               # A token count answers from a model already loaded HERE, or
               # estimates; it never loads one, so there is nothing to send to a
               # pod (and a pod-served model is estimated by design).
               "/v1/chat/count_tokens")

#: Paths that are this install's own, matched by prefix at run time (the literal
#: route templates above are what the coverage test reads).
#:
#: ``/v1/runpod`` is THIS install's control plane: it rents, reports and
#: releases the pods. It carries a ``model`` field like an inference request, so
#: the gateway read it as one, resolved the model to its pod — and FORWARDED the
#: scale request to a pod, renting one in order to deliver it. The pod has no
#: runpod configuration of its own, so it answered
#:
#:     404 {"detail": "'datalab-to/surya-ocr-2' has no runpod block"}
#:
#: which reads exactly like the orchestrator refusing a name it should know.
#: Teardown was the worst case: asking to give six pods back rented a seventh to
#: ask it on, blocked for minutes hunting capacity, and then reported that the
#: model does not exist. An operator could not turn off $3.54/hr from the API.
#: ``/v1/loras`` is this install's adapter store and registry. An upload must
#: land in THIS blob store — it is where a pod is sent its adapters from, and
#: the content id this install hands out has to resolve here. Forwarded to a
#: pod, the bytes would go to a machine that is gone an hour later and the id
#: would resolve nowhere. It carries no `model` field today, so it happens to
#: stay local by accident; that is luck, not design, and the same shape of
#: accident as /v1/runpod, which did not stay local.
#: ``/v1/ocr/attach`` is an OCR engine's attachment to THIS install's gateway.
#: The lease in the path was minted here and lives in this process's memory, so
#: forwarding the request hands a pod a token it never issued — which it
#: correctly refuses:
#:
#:     404 {"error": {"message": "unknown OCR engine lease"}}
#:
#: surya's client swallows that and returns an empty generation, so every page
#: came back unread with the GPU never asked to read one. Measured: the pod's
#: vLLM logged a single 6-token warm-up for a whole document, and $88 of surya
#: time in a day produced nothing. The gateway behind this prefix does its own
#: forwarding, with its own pool and its own lease — that is the hop, and it
#: must start here.
_LOCAL_PREFIXES = ("/v1/files/upload", "/v1/files/blob", "/v1/runpod",
                   "/v1/loras", "/v1/ocr/attach")

#: Orchestration endpoints: a sequence of calls to other endpoints, not a model.
#: They are NEVER forwarded as a whole — the chain stays here and each step goes
#: out as its own /v1 request through the front (codai/broker/asgi_bridge.py), so
#: every step is placed by its OWN model's configuration. Forwarding the
#: orchestration instead would move the logic to a pod and place every step by
#: that pod's catalogue, which is the opposite of what these are for.
#: ``/v1/video/compose`` is one of these: it calls speech, music and transcription
#: endpoints itself, and the visuals it was given may be files only this install
#: holds. Forwarded to a video pod it would find neither the models nor the files.
_ORCHESTRATION_PREFIXES = ("/v1/pipelines", "/v1/characters", "/v1/environments",
                           "/v1/video/compose", "/v1/video/talking-head",
                           "/v1/video/presenter")

#: `model` field in a multipart body, without paying for a full form parse.
_MULTIPART_MODEL = re.compile(
    rb'name="model"\r?\n(?:[^\r\n]*\r?\n)*?\r?\n([^\r\n]*)', re.IGNORECASE)


def _inline_chunk_template(path: str, headers: dict, body: bytes) -> bytes:
    """Resolve a NAMED /v1/chunk structure template into its object before the
    request leaves this machine.

    A template registered in THIS install's config does not exist on the
    remote. Forwarded by name it would come back 404 `unknown_template` -- or,
    far worse, match a DIFFERENT template that happens to share the name and
    return different chunk boundaries with no indication that anything
    happened. Chunk boundaries that silently differ by which machine answered
    make a retrieval index unmeasurable, which is the whole thing
    docs/chunking.md warns about.

    Built-in names are inlined too, which they did not used to be. "Every
    coderai has those" is true of the NAME and not of what it means: `it-legal`
    was widened to accept markdown headings in 0.3.87 and `it-legal-strict` did
    not exist before it, so a pod on an older image resolves the same name to
    different anchors — or 404s on one it has never heard of. A pod fleet is
    mixed-version by nature; one rented an hour ago is running whatever
    `:latest` meant then.

    Sending the object makes the request a few hundred bytes larger and makes
    the boundaries a property of THIS install's version, which is the only way
    an index stays comparable across a fleet.

    Never raises: a body it cannot parse is forwarded untouched, and the remote
    then answers for itself.
    """
    if (path or "").rstrip("/") != "/v1/chunk":
        return body
    if "json" not in (headers.get("content-type") or "").lower():
        return body            # multipart goes to /v1/chunk/file; same rule there
    try:
        import json as _json
        obj = _json.loads(body or b"{}")
        if not isinstance(obj, dict):
            return body
        name = obj.get("structure")
        if not isinstance(name, str) or not name.strip():
            return body        # already inline, or defaulted
        from codai.api.chunking import resolve_template, _registered_templates
        tpl = resolve_template(name, _registered_templates())
        if not isinstance(tpl, dict):
            return body
        obj["structure"] = tpl
        print(f"[remote] /v1/chunk: inlining the {name!r} template so the remote "
              f"cuts on the same boundaries this install would", flush=True)
        return _json.dumps(obj).encode("utf-8")
    except Exception:
        return body


def capability_for(path: str) -> str:
    """The capability a /v1 path belongs to, or '' when it maps to none."""
    p = (path or "").rstrip("/") or "/"
    best = found = ""
    for prefix, cap in _CAPABILITY_PREFIXES:
        # `-` as well as `/`: /v1/audio/speaker-verify is a sibling of
        # /v1/audio/speaker, not a different capability.
        if (p == prefix or p.startswith(prefix + "/") or p.startswith(prefix + "-")) \
                and len(prefix) > len(best):
            best, found = prefix, cap
    return found if best else ""


def _remotes_config():
    try:
        from codai.admin.routes import config_manager
        return getattr(getattr(config_manager, "config", None), "remotes", None)
    except Exception:
        return None


def _as_url_list(v) -> list:
    """An endpoint value: one URL, a comma/newline-separated string, or a list."""
    if isinstance(v, (list, tuple)):
        items = [str(x) for x in v]
    else:
        items = str(v or "").replace("\n", ",").split(",")
    out = []
    for x in items:
        x = x.strip().rstrip("/")
        if x and x not in out:
            out.append(x)
    return out


def capability_endpoint_lists() -> dict:
    """capability -> [URL, …] (config first, then env). Several URLs for one
    capability form a pool: the first healthy, least-busy one takes each
    request, and a URL that stops answering is skipped until it is back."""
    cfg = _remotes_config()
    out = {}
    if cfg is not None and getattr(cfg, "enabled", True):
        eps = getattr(cfg, "endpoints", None)
        if isinstance(eps, dict):
            for k, v in eps.items():
                urls = _as_url_list(v)
                if urls:
                    out[str(k).strip().lower()] = urls
    # CODERAI_REMOTE_IMAGES_URL=… etc. — handy for a container with no config edit.
    for _, cap in _CAPABILITY_PREFIXES:
        if cap in out:
            continue
        val = os.environ.get(f"CODERAI_REMOTE_{cap.upper()}_URL", "").strip()
        if val:
            out[cap] = _as_url_list(val)
    return out


def capability_endpoints() -> dict:
    """The configured capability -> URL map (the first URL of each pool)."""
    return {cap: urls[0] for cap, urls in capability_endpoint_lists().items() if urls}


class EndpointPool:
    """Several fixed URLs serving one capability.

    Health is probed lazily and remembered briefly; a URL that fails a request
    is marked down for a while and the request moves to the next one
    (``failover``). Nothing is started or billed — these are machines that
    are simply there.
    """
    _HEALTH_TTL = 15.0
    _DOWN_FOR = 30.0

    def __init__(self, capability: str, urls: list, api_key: str = ""):
        self.capability = capability
        self.urls = list(urls)
        self.api_key = api_key
        self._lock = threading.Lock()
        self._inflight = {u: 0 for u in self.urls}
        self._down_until = {}
        self._healthy_until = {}

    def _healthy(self, url: str) -> bool:
        now = time.time()
        if self._down_until.get(url, 0) > now:
            return False
        if self._healthy_until.get(url, 0) > now:
            return True
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            r = pod_http.get(url + "/healthz", headers=headers, timeout=4)
            ok = r.status_code == 200
        except Exception:
            ok = False
        if ok:
            self._healthy_until[url] = now + self._HEALTH_TTL
        else:
            self._down_until[url] = now + self._DOWN_FOR
        return ok

    def acquire(self, timeout: float = 0.0, affinity: str = ""):
        with self._lock:
            order = sorted(self.urls, key=lambda u: self._inflight.get(u, 0))
        for url in order:
            if self._healthy(url):
                with self._lock:
                    self._inflight[url] = self._inflight.get(url, 0) + 1
                return url, url
        raise RuntimeError(
            f"none of the {len(self.urls)} remote(s) for {self.capability!r} answers "
            f"/healthz: {', '.join(self.urls)}")

    def release(self, handle) -> None:
        with self._lock:
            if handle in self._inflight and self._inflight[handle] > 0:
                self._inflight[handle] -= 1

    def failover(self, failed_url: str):
        """Mark a URL down and hand back another healthy one, or None."""
        with self._lock:
            self._down_until[failed_url] = time.time() + self._DOWN_FOR
            self._healthy_until.pop(failed_url, None)
        self.release(failed_url)
        try:
            _handle, url = self.acquire()
            return url
        except Exception:
            return None


_ENDPOINT_POOLS: dict = {}
_ENDPOINT_POOLS_LOCK = threading.Lock()


def get_endpoint_pool(capability: str, urls: list) -> EndpointPool:
    cfg = _remotes_config()
    key = (capability, tuple(urls))
    with _ENDPOINT_POOLS_LOCK:
        pool = _ENDPOINT_POOLS.get(key)
        if pool is None:
            pool = EndpointPool(capability, urls,
                                api_key=(getattr(cfg, "api_key", "") if cfg else "") or "")
            _ENDPOINT_POOLS[key] = pool
        return pool


def capability_pods() -> dict:
    """The configured capability -> RunPod pod block map (``remotes.pods``).

    A capability listed here is served by a coderai-managed pod: provisioned on
    the first request, health-checked, scaled to ``max_pods``, and reaped after
    ``idle_timeout_s`` — the same budgets and lifecycle a RunPod-served LLM gets,
    which is what stops a forgotten image/video pod billing all night.
    """
    cfg = _remotes_config()
    if cfg is None or not getattr(cfg, "enabled", True):
        return {}
    pods = getattr(cfg, "pods", None)
    if not isinstance(pods, dict):
        return {}
    return {str(k).strip().lower(): (v if isinstance(v, dict) else {})
            for k, v in pods.items()}


def model_placement(model: str) -> tuple:
    """Where this specific model runs: ("local"|"url"|"pod"|"", detail).

    Per-model placement beats the capability map, so two models of the SAME kind
    can differ — one video model pinned local while another runs on a pod. A
    model with nothing set returns "" and falls through to the capability
    setting.
    """
    if not model:
        return "", None
    try:
        from codai.models.manager import _model_entry_for
        entry = _model_entry_for(model) or {}
    except Exception:
        entry = {}
    # An explicit local pin opts this model OUT of a capability-wide remote.
    if str(entry.get("placement") or "").strip().lower() == "local":
        return "local", None
    url = _model_remote(model)
    if url:
        return "url", url
    backend = str(entry.get("backend") or "").strip().lower()
    block = entry.get("runpod") if isinstance(entry.get("runpod"), dict) else None
    if backend == "runpod" and block is not None:
        return "pod", (entry, block)
    # A capability image on a machine you already have: an endpoint and a
    # token, optionally a command to start it. Same acquire/release shape as a
    # pod, none of the renting machinery.
    hblock = entry.get("host") if isinstance(entry.get("host"), dict) else None
    if backend == "host" and hblock is not None and (
            str(hblock.get("url") or "").strip() or hblock.get("hosts")):
        return "host", (entry, hblock)
    return "", None


def _model_remote(model: str) -> str:
    if not model:
        return ""
    try:
        from codai.backends.remote_openai import model_remote_url
        return model_remote_url(model)
    except Exception:
        return ""


#: (expires_at, answer) — `any_remote_configured` runs per request, so don't walk
#: the whole model list every time. A few seconds stale is harmless: the worst
#: case is one request served locally right after a remote is configured.
_ANY_CACHE = [0.0, False]
_ANY_TTL = 5.0


def any_remote_configured() -> bool:
    """True when *something* could be remote. Keeps the hot path free."""
    import time
    now = time.time()
    if now < _ANY_CACHE[0]:
        return _ANY_CACHE[1]
    answer = _any_remote_configured_uncached()
    _ANY_CACHE[0], _ANY_CACHE[1] = now + _ANY_TTL, answer
    return answer


def _any_remote_configured_uncached() -> bool:
    """Is ANYTHING on this install placed somewhere other than here?

    This gate decides whether the middleware looks at a request at all, so
    anything it cannot see is served locally no matter what `model_placement`
    would have said. It has to agree with `model_placement` on every way a
    model can be placed away from this box, or the two disagree silently and
    the symptom is a model loading HERE while the admin page, the test page
    and /v1/models/test/state all report it as remote.

    That is exactly what happened: it knew about capability endpoints,
    capability pods and `service_url`, and NOT about a per-model `backend`.
    An install whose remote models are all per-model RunPod pods -- no
    capability pods, no service_url anywhere -- answered False, so the gateway
    short-circuited EVERY request and the GPU-less orchestrator tried to load
    bge-m3 itself. Five minutes of downloading from HuggingFace, then a 500.

    OCR was unaffected and that is why this survived: the OCR manager asks
    `placement.choose` itself rather than going through this middleware.
    """
    if capability_endpoints() or capability_pods():
        return True
    try:
        from codai.admin.routes import config_manager
        md = getattr(config_manager, "models_data", None)
        if isinstance(md, dict):
            for lst in md.values():
                if not isinstance(lst, list):
                    continue
                for m in lst:
                    if not isinstance(m, dict):
                        continue
                    if str(m.get("service_url") or "").strip():
                        return True
                    # The same two tests `model_placement` makes, and for the
                    # same reason: a block without its backend is a leftover,
                    # and a backend without its block is nothing to route to.
                    backend = str(m.get("backend") or "").strip().lower()
                    if backend == "runpod" and isinstance(m.get("runpod"), dict):
                        return True
                    if backend == "host" and isinstance(m.get("host"), dict):
                        hb = m["host"]
                        if str(hb.get("url") or "").strip() or hb.get("hosts"):
                            return True
    except Exception:
        pass
    return False


def _model_from_body(body: bytes, content_type: str, field: str = "model") -> str:
    """Pull the requested model out of a JSON or multipart body.

    ``field`` because not every endpoint calls it "model": /v1/ocr names its
    engine in a field called `engine`, so a per-model placement for OCR resolved
    correctly and was then refused by the gateway, which could not see which
    engine the request was for.
    """
    if not body:
        return ""
    ctype = (content_type or "").lower()
    if "json" in ctype or body[:1] in (b"{", b"["):
        try:
            obj = json.loads(body)
        except Exception:
            return ""
        return str(obj.get(field) or "") if isinstance(obj, dict) else ""
    if "multipart/form-data" in ctype:
        pat = (_MULTIPART_MODEL if field == "model"
               else re.compile(rb'name="' + field.encode() +
                               rb'"\r?\n(?:[^\r\n]*\r?\n)*?\r?\n([^\r\n]*)',
                               re.IGNORECASE))
        m = pat.search(body[:262144])
        if m:
            return m.group(1).decode("utf-8", "replace").strip()
    if "application/x-www-form-urlencoded" in ctype:
        from urllib.parse import parse_qs
        vals = parse_qs(body.decode("utf-8", "replace")).get(field)
        return (vals or [""])[0]
    return ""


#: Endpoints whose "which model" field is not called `model`.
_MODEL_FIELD = {"/v1/ocr": "engine", "/v1/ocr/batch": "engine"}


#: base url -> when it first answered, for the first-minute retry above.
_READY_AT: dict = {}


def _pod_ready_at(base: str) -> float:
    """When ``base`` was first handed out by a pool; now, if never seen."""
    b = (base or "").rstrip("/")
    if b not in _READY_AT:
        _READY_AT[b] = time.time()
    return _READY_AT[b]


def _rewrite_request_field(body: bytes, headers: dict, field: str, value: str):
    """Replace one field's value in a JSON or multipart body. (body, headers).

    Multipart is edited in place on the bytes — the boundary and every other
    part are untouched — and Content-Length is corrected, because the length
    of the value changed and a stale length truncates or hangs the upload.
    """
    ctype = (headers.get("content-type") or "").lower()
    if "json" in ctype or (body[:1] in (b"{", b"[")):
        try:
            obj = json.loads(body)
            if isinstance(obj, dict):
                obj[field] = value
                body = json.dumps(obj).encode()
        except Exception:
            return body, headers
    elif "multipart/form-data" in ctype:
        pat = re.compile(rb'(name="' + field.encode() +
                         rb'"\r?\n(?:[^\r\n]*\r?\n)*?\r?\n)([^\r\n]*)', re.IGNORECASE)
        body, n = pat.subn(lambda m: m.group(1) + value.encode(), body, count=1)
        if not n:
            return body, headers
    else:
        return body, headers
    headers = dict(headers)
    headers["content-length"] = str(len(body))
    return body, headers


class Target:
    """Where a request is going: a fixed URL, or a pod pool to borrow one from."""

    def __init__(self, url: str = "", pool=None, reason: str = ""):
        self.url = (url or "").rstrip("/")
        self.pool = pool
        self.reason = reason
        self.api_key = ""
        #: The model entry whose weights must be pushed before serving, when the
        #: remote has no way to fetch them (`source: "upload"`).
        self.upload_entry = None
        #: The model entry whose LOCAL text adapters must be pushed before the
        #: pod loads the model. Only a coderai pod can receive them.
        self.lora_entry = None
        #: (field, value): rewrite one request field before forwarding. A pod
        #: told to serve OCR with docTR still received `engine=surya` in the
        #: request itself, and the OCR route honours the request's field over
        #: its configured default — so the pod's env said docTR and the pod
        #: still answered "surya is not enabled". The env sets the default; this
        #: sets what the request asks for.
        self.rewrite_field = None

    def acquire(self):
        """Return (base_url, release). A pool provisions on demand and bills."""
        if self.pool is None:
            return self.url, (lambda: None)
        handle, url = self.pool.acquire()
        # The pod is locked to the pool's bearer token; carry it or every
        # forwarded request comes back 401.
        self.api_key = getattr(self.pool, "api_key", "") or self.api_key
        return url.rstrip("/"), (lambda: self.pool.release(handle))


#: Header that overrides placement for ONE request: "local" keeps it here,
#: "remote" insists on the configured remote. It exists for the test run — you
#: cannot verify that a pod works by sending it a request that the configuration
#: decides to serve locally — and is never sent by normal clients.
PLACEMENT_HEADER = "x-coderai-placement"


def _capability_sibling_target(cap: str) -> Optional["Target"]:
    """A remote already configured for SOME model of ``cap``, or None.

    Capability-only requests (`/v1/chunk`) name no model, so the per-model
    placement that moved everything else cannot place them. Rather than make an
    operator configure the same destination twice — once for bge-m3, once for
    the embeddings capability — this finds a model of the capability that is
    already remote and borrows its destination.

    Safe because the sibling is of the SAME capability: whatever image serves
    that model has this capability's dependencies in it. It would not be safe
    to borrow across capabilities, and this never does.
    """
    if not cap:
        return None
    try:
        from codai.admin.routes import config_manager
        md = getattr(config_manager, "models_data", None) or {}
    except Exception:
        return None
    from codai.api.runpod_worker import model_capability
    for section, lst in md.items():
        if not isinstance(lst, list):
            continue
        for entry in lst:
            if not isinstance(entry, dict) or entry.get("enabled") is False:
                continue
            name = (str(entry.get("id") or "").strip()
                    or str(entry.get("path") or "").strip())
            # The SECTION is the kind — a bare entry does not carry it, which is
            # the same trap that filed every seeded model under text_models.
            if not name or model_capability(dict(entry, model_type=section),
                                            include_text=True) != cap:
                continue
            try:
                where, detail = model_placement(name)
            except Exception:
                continue
            if where == "pod":
                _entry, block = detail
                from codai.api.runpod_worker import get_model_pod_pool
                t = Target(pool=get_model_pod_pool(name, _entry, block),
                           reason=f"capability {cap!r} on {name}'s pod")
            elif where == "url":
                t = Target(url=detail, reason=f"capability {cap!r} on {name}'s host")
            elif where == "host":
                _entry, hblock = detail
                from codai.api.host_worker import get_host_pool
                t = Target(pool=get_host_pool(name, hblock),
                           reason=f"capability {cap!r} on {name}'s host")
            else:
                continue
            print(f"[remote-gateway] {cap!r} has no remote of its own — using "
                  f"{name}'s, which already serves this capability", flush=True)
            return t
    return None


def adapter_entry_to_send(entry: dict, mcfg, model: str = ""):
    """The entry whose adapter bytes a pod must be sent, or None.

    A pooled pod is seeded with an adapter's CONTENT ID and the bytes are sent
    separately -- `seed_model_env` says it outright: "the pod is told the id
    when it is created and sent the bytes before the first request". Skip the
    sending and the pod registers the NAME, answers requests for it, and
    serves the BASE model's weights under it. Nothing fails.

    Measured on a pool whose only member was the adapter itself: the pod came
    ready, answered in 5.4s, and returned output byte-identical to the base --
    same md5 over 400 characters -- because it had never received the 159 MB
    it was named after. There was no `sent adapter` line for it at all. The
    teach path does push an adapter, but only when a pod 404s on the name, and
    a pod seeded with the id does not 404, so that net never fires.

    This used to be decided inline under a bare `except Exception: pass`,
    which is the worst place for it: every reason an adapter might not be sent
    became silence, and the symptom was a pod quietly serving untuned weights.
    """
    try:
        from codai.api.runpod_worker import resolve_pod_engine
        from codai.models.text_loras import configured_specs, portable_specs
        specs = configured_specs(entry or {})
        if not specs:
            return None
        _portable, needs_sending = portable_specs(specs)
        if not needs_sending:
            return None             # every adapter is one the pod can fetch
        engine = resolve_pod_engine(mcfg, model,
                                    str((entry or {}).get("path") or ""), entry)
        if engine in ("coderai", "custom"):
            return entry
        # A bare vLLM or llama.cpp image has no endpoint to receive the bytes,
        # so the adapter cannot be served there. Say so: the alternative is a
        # pod answering under the adapter's name with untuned weights.
        print(f"[remote-gateway] {model!r}: {len(needs_sending)} adapter(s) "
              f"cannot be sent to a {engine!r} pod — it has no upload "
              f"endpoint. The pod will serve the BASE model under this name; "
              f"use a coderai-* image to serve the adapter", flush=True)
        return None
    except Exception as exc:
        # Not swallowed. A pod serving base weights under an adapter's name is
        # indistinguishable from a working adapter until someone compares
        # outputs, so the one clue has to survive.
        print(f"[remote-gateway] {model!r}: could not work out whether its "
              f"adapter(s) need sending ({exc}) — the pod may serve the base "
              f"model under this name", flush=True)
        return None


def resolve_target(path: str, method: str, query: str, body: bytes,
                   content_type: str, force: str = "") -> Optional["Target"]:
    """Decide where this request should go, or None to serve it locally.

    ``force`` is the one-request override: "local" pins it here whatever the
    configuration says, "remote" refuses to fall back to local so a test cannot
    quietly pass by running in the wrong place.
    """
    force = (force or "").strip().lower()
    if force == "local":
        return None
    if not path.startswith("/v1/") or path in _SKIP_PATHS:
        return None
    if path.startswith(_ORCHESTRATION_PREFIXES) or path.startswith(_LOCAL_PREFIXES):
        return None
    # A generated file is fetched from whichever remote rendered it.
    if path.startswith("/v1/files/"):
        base = file_origin(path[len("/v1/files/"):])
        return Target(url=base, reason="generated file") if base else None
    cap = capability_for(path)
    field = _MODEL_FIELD.get(path, "model")
    model = _model_from_body(body, content_type, field)
    if not model and query:
        from urllib.parse import parse_qs
        model = (parse_qs(query).get(field) or [""])[0]

    # Per model first, so two models of the same kind can be placed differently.
    where, detail = model_placement(model)
    if where == "local":
        return None                              # pinned here, whatever the capability says
    if where == "url":
        target = Target(url=detail, reason=f"model {model!r}")
        # A capability image locks itself with CODERAI_API_TOKEN, so a
        # hand-run one behind a plain service_url answers 401 to everything
        # unless the entry carries its token. `service_token` is that.
        try:
            from codai.models.manager import _model_entry_for
            target.api_key = str((_model_entry_for(model) or {}).get("service_token")
                                 or "").strip()
        except Exception:
            pass
        return target
    if where == "host":
        entry, hblock = detail
        from codai.api.host_worker import get_host_pool
        target = Target(pool=get_host_pool(model, hblock),
                        reason=f"model {model!r} on a host you run")
        target.api_key = str(hblock.get("api_key") or "").strip()
        return target
    if where == "pod":
        entry, block = detail
        from codai.api.runpod_worker import (get_model_pod_pool, parse_model_runpod,
                                             resolve_model_source, pod_ocr_engine)
        target = Target(pool=get_model_pod_pool(model, entry, block),
                        reason=f"model {model!r} on its own RunPod pod")
        mcfg = parse_model_runpod(block)
        if cap == "ocr":
            # WITH THE IMAGE, because what a pod can serve depends on it: a
            # pipeline image (coderai-vllm-ocr) serves surya/chandra/olmOCR
            # itself and carries no docTR, while a plain one is the other way
            # round. Asked without it, this rewrote every OCR forward to docTR
            # and a pipeline pod answered "docTR is not enabled".
            from codai.api.runpod_worker import pod_image_for_entry
            try:
                _img = pod_image_for_entry(entry, mcfg)
            except Exception:
                _img = str(block.get("image") or "")
            served = pod_ocr_engine(model, _img)
            if served and served != model.strip().lower():
                target.rewrite_field = (_MODEL_FIELD.get(path, "model"), served)
        kind, _ = resolve_model_source(entry, mcfg)
        if kind == "upload":
            target.upload_entry = entry
        # THE MODEL'S OWN ADAPTER, not only its pool siblings'. See
        # `adapter_entry_to_send` for what went wrong and how it was found.
        target.lora_entry = adapter_entry_to_send(entry, mcfg, model)
        return target
    if not cap:
        if force == "remote":
            raise RuntimeError(
                f"nothing configures {model or path!r} to run remotely — set a "
                "service_url or a RunPod pod on the model, or a remote for its "
                "capability")
        return None
    url = capability_endpoints().get(cap, "")
    # "runpod" as the endpoint is shorthand for "use the pod block for this
    # capability" — so the common case needs no second config block.
    if url and url.strip().lower() != "runpod":
        # Several URLs for the capability form a pool with failover.
        urls = capability_endpoint_lists().get(cap, [])
        if len(urls) > 1 and urls[0] == url:
            return Target(pool=get_endpoint_pool(cap, urls),
                          reason=f"capability {cap!r} ({len(urls)} remotes)")
        return Target(url=url, reason=f"capability {cap!r}")
    pods = capability_pods()
    if url or cap in pods:
        from codai.api.runpod_worker import get_capability_pool
        return Target(pool=get_capability_pool(cap, pods.get(cap) or {}),
                      reason=f"capability {cap!r} on a RunPod pod")
    # Nothing binds the CAPABILITY — but a model of it may already be running
    # remotely, and its pod can serve this. /v1/chunk is the case: it carries no
    # model, so only the capability map places it, and an install with bge-m3 on
    # a pod was told "nothing configures 'embeddings' to run remotely" while a
    # coderai-embeddings pod — which has the chunker in it — sat there idle.
    #
    # Only on an explicit `remote`: a capability-only request has no model to
    # pay for a cold start, and renting a GPU to run a regex split is not
    # something to do because nobody said otherwise.
    if force == "remote":
        sibling = _capability_sibling_target(cap)
        if sibling is not None:
            return sibling
        raise RuntimeError(
            f"nothing configures {model or cap!r} to run remotely — set a "
            "service_url or a RunPod pod on the model, or a remote for its "
            "capability")
    return None


class RemoteGatewayMiddleware:
    """Replay /v1 requests bound for a remote coderai and stream the answer back."""

    #: Fallback when no config is loaded yet.
    MAX_BODY_MB = float(os.environ.get("CODERAI_REMOTE_MAX_BODY_MB", "512"))

    def __init__(self, app):
        self._app = app

    @property
    def max_body_bytes(self) -> int:
        """Bodies larger than this are served locally rather than buffered in RAM."""
        cfg = _remotes_config()
        try:
            mb = float(getattr(cfg, "max_body_mb", 0) or 0) or self.MAX_BODY_MB
        except (TypeError, ValueError):
            mb = self.MAX_BODY_MB
        return int(mb * 1024 * 1024)

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self._app(scope, receive, send)
        path = scope.get("path") or ""
        if not path.startswith("/v1/") or path in _SKIP_PATHS:
            return await self._app(scope, receive, send)
        headers_early = {k.decode("latin-1").lower(): v.decode("latin-1")
                         for k, v in scope.get("headers") or []}
        if headers_early.get(PLACEMENT_HEADER, "").strip().lower() == "local":
            return await self._app(scope, receive, send)
        if not any_remote_configured() \
                and headers_early.get(PLACEMENT_HEADER, "").strip().lower() != "remote":
            return await self._app(scope, receive, send)

        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers") or []}
        try:
            clen = int(headers.get("content-length") or 0)
        except ValueError:
            clen = 0
        cap = self.max_body_bytes
        if clen > cap:
            print(f"[remote-gateway] {path}: body {clen / 1e6:.0f} MB exceeds the "
                  f"{cap / 1e6:.0f} MB buffer cap — serving locally", flush=True)
            return await self._app(scope, receive, send)

        body, messages = await _drain(receive, cap)
        replay = _replayer(messages)
        if body is None:                       # over the cap mid-stream
            return await self._app(scope, replay, send)

        try:
            target = resolve_target(path, scope.get("method", "GET"),
                                    (scope.get("query_string") or b"").decode("latin-1"),
                                    body, headers.get("content-type", ""),
                                    force=headers.get(PLACEMENT_HEADER, ""))
        except Exception as exc:
            # A misconfigured remote must not silently fall back to running the
            # model here — that is how you discover it by watching local VRAM.
            return await _error(send, 502, f"remote routing failed: {exc}")
        if not target:
            return await self._app(scope, replay, send)
        body = _inline_chunk_template(scope.get("path") or "", headers, body)
        await self._forward(scope, headers, body, target, send)

    async def _forward(self, scope, headers, body, target, send):
        import asyncio
        # A request that goes to a pod can spend minutes on a rented GPU, and
        # it appeared NOWHERE on the Tasks page: nothing registered it. It is a
        # task like any other — it just runs somewhere else, and the entry says
        # where, from "acquiring" (which may mean renting and booting a pod)
        # through to the answer.
        from codai.tasks import task_registry
        path = scope.get("path") or ""
        cap = capability_for(path) or "remote"
        model = _model_from_body(body, headers.get("content-type", ""),
                                 _MODEL_FIELD.get(path, "model"))
        tid = task_registry.register("remote", title=f"{cap} {path}",
                                     model=model or cap, cancellable=False,
                                     pausable=False)
        task_registry.start(tid)
        try:
            task_registry.update(tid, message=f"acquiring: {target.reason}")
        except Exception:
            pass
        try:
            base, release = await asyncio.to_thread(target.acquire)
        except Exception as exc:
            task_registry.finish(tid, "error", f"no remote: {exc}"[:200])
            return await _error(send, 502,
                                f"could not reach a remote for this request: {exc}")
        try:
            task_registry.update(tid, message=f"on {base}")
        except Exception:
            pass
        try:
            if target.rewrite_field:
                body, headers = _rewrite_request_field(
                    body, headers, *target.rewrite_field)
            # Weights the remote cannot fetch itself, when asked to upload them.
            if target.upload_entry:
                await asyncio.to_thread(ensure_model_uploaded, base, target.api_key,
                                        target.upload_entry)
            # A text LoRA is applied when the model LOADS, so the adapter has to
            # be on the pod before the first request — not carried by it.
            if target.lora_entry is not None:
                await asyncio.to_thread(ensure_text_loras, base, target.api_key,
                                        target.lora_entry)
                target.lora_entry = None        # sent once per pod
            # Ship any LoRA the request names, so the remote can actually load it.
            if b'"loras"' in (body or b"") and "json" in headers.get("content-type", ""):
                body = await asyncio.to_thread(
                    sync_loras, base, target.api_key, body)
            _fail = (target.pool.failover if hasattr(target.pool, "failover") else None)
            await self._send_upstream(scope, headers, body, base, target.reason, send,
                                      api_key=target.api_key, on_unreachable=_fail)
            task_registry.finish(tid, "done")
        except Exception as exc:
            task_registry.finish(tid, "error", str(exc)[:200])
            raise
        finally:
            release()

    async def _send_upstream(self, scope, headers, body, base, reason, send,
                             api_key: str = "", retried: bool = False,
                             on_unreachable=None):
        import asyncio
        path = scope.get("path")
        qs = (scope.get("query_string") or b"").decode("latin-1")
        dest = base.rstrip("/") + path + (f"?{qs}" if qs else "")
        fwd = {k: v for k, v in headers.items()
               if k in ("content-type", "accept", "accept-language")}
        cfg = _remotes_config()
        # A pod's own token wins: it is the one that pod was launched with.
        key = api_key or (getattr(cfg, "api_key", "") if cfg else "") \
            or os.environ.get("CODERAI_REMOTE_API_KEY", "")
        if key:
            fwd["Authorization"] = f"Bearer {key}"
        elif headers.get("authorization"):
            fwd["Authorization"] = headers["authorization"]
        print(f"[remote-gateway] {path} -> {base} ({reason})", flush=True)

        def _call():
            import requests
            return pod_http.request(scope.get("method", "POST"), dest, data=body or None,
                                    headers=fwd, stream=True, timeout=(30, 3600))
        try:
            # On the pod pool: one forwarded page can hold this thread for
            # minutes, and `ocr.max_concurrency` of them must not be able to
            # exhaust the executor every other endpoint shares.
            from codai.api.thread_pool import run_on_pod_pool
            resp = await run_on_pod_pool(_call)
            # The first request into a pod that came up seconds ago can land
            # before the far side is really serving — RunPod's proxy answers
            # 404 until its route settles, a catalogue may lag its /v1/models
            # listing by a moment. Two verification runs failed exactly this
            # way, 0 s after "ready", and passed unchanged a minute later. A
            # not-found/unavailable answer in the first minute is retried a
            # few times before it is believed.
            for _wait in (3, 6, 10):
                if resp.status_code not in (404, 502, 503):
                    break
                if time.time() - _pod_ready_at(base) > 60:
                    break
                print(f"[remote-gateway] {base} answered {resp.status_code} "
                      f"{time.time() - _pod_ready_at(base):.0f}s after coming up — "
                      f"retrying in {_wait}s", flush=True)
                resp.close()
                await asyncio.sleep(_wait)
                resp = await asyncio.to_thread(_call)
        except Exception as exc:
            # A pool of remotes: this one is down, move the request to the
            # next healthy one before giving up.
            if on_unreachable is not None:
                nxt = await asyncio.to_thread(on_unreachable, base)
                if nxt and nxt != base:
                    print(f"[remote-gateway] {base} unreachable ({exc}); "
                          f"failing over to {nxt}", flush=True)
                    return await self._send_upstream(
                        scope, headers, body, nxt, reason, send, api_key=api_key,
                        retried=retried, on_unreachable=on_unreachable)
            return await _error(send, 502, f"remote endpoint {base} unreachable: {exc}")

        ctype = resp.headers.get("Content-Type") or "application/json"
        out = [(b"content-type", ctype.encode("latin-1"))]
        for h in ("content-disposition", "cache-control"):
            if resp.headers.get(h):
                out.append((h.encode(), resp.headers[h].encode("latin-1")))

        # A JSON answer may carry /v1/files/… URLs built from the REMOTE's base.
        # Those are useless to the client (wrong host, and a 404 if fetched here),
        # so rewrite them to this instance and remember where the file actually
        # is. Small bodies only: everything else streams through untouched.
        if "json" in ctype.lower():
            raw = await asyncio.to_thread(lambda: resp.content)
            resp.close()

            # "I do not know that model" is recoverable: teach the remote and try
            # once more. This is what makes a pod an extension of this system
            # rather than a fixed catalogue frozen at boot — any request may name
            # a model the pod has never heard of.
            if _is_unknown_model(resp.status_code, raw) and not retried:
                model = _model_from_body(body, headers.get("content-type", ""))
                if await asyncio.to_thread(teach_model, base, api_key, model):
                    return await self._send_upstream(
                        scope, headers, body, base, reason, send,
                        api_key=api_key, retried=True)

            raw = _rewrite_file_urls(raw, base, _local_base(scope, headers))
            out = [h for h in out if h[0] != b"content-length"]
            out.append((b"content-length", str(len(raw)).encode()))
            await send({"type": "http.response.start", "status": resp.status_code,
                        "headers": out})
            return await send({"type": "http.response.body", "body": raw})

        await send({"type": "http.response.start", "status": resp.status_code,
                    "headers": out})
        it = resp.iter_content(chunk_size=65536)
        while True:
            chunk = await asyncio.to_thread(lambda: next(it, None))
            if chunk is None:
                break
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b""})
        resp.close()


#: Any absolute URL pointing at a served file.
_FILE_URL = re.compile(rb'https?://[^"\s]*?/v1/files/([^"\s/?]+)')


def _local_base(scope, headers) -> str:
    """This instance's public base URL, as the client reached it."""
    proto = (headers.get("x-forwarded-proto") or scope.get("scheme") or "http").split(",")[0]
    host = headers.get("host") or ""
    prefix = (headers.get("x-forwarded-prefix") or "").rstrip("/")
    return f"{proto}://{host}{prefix}" if host else prefix


def _rewrite_file_urls(raw: bytes, remote_base: str, local_base: str) -> bytes:
    """Point every /v1/files/ URL at us, and note which remote holds the file."""
    if b"/v1/files/" not in raw:
        return raw

    def _sub(m):
        name = m.group(1).decode("latin-1")
        _remember_file(name, remote_base)
        return (local_base.encode("latin-1") if local_base else b"") + b"/v1/files/" + m.group(1)

    return _FILE_URL.sub(_sub, raw)


def sync_loras(base: str, api_key: str, body: bytes) -> bytes:
    """Make sure a remote can load the LoRAs this request names.

    A LoRA lives as a file on THIS machine — trained here, or uploaded here. A
    pod has never seen it, so a request naming `{"model": "/AI/loras/x.safetensors"}`
    would fail there. The blob store is content-addressed, so each adapter is
    hashed, checked against the remote's /v1/loras/blob/<hash>, uploaded only
    when missing, and the reference rewritten to that id. Repeat requests upload
    nothing.

    QLoRA adapters need no special handling: the quantisation lives in how the
    BASE model is loaded, while the adapter is the same safetensors file.

    Anything that cannot be resolved to a local file — an HF repo id, a URL —
    is left untouched: the remote can fetch those itself. Failure anywhere
    returns the body unchanged, so the request still goes out and fails (or
    succeeds) on the remote's own terms rather than here.
    """
    import hashlib
    import requests

    try:
        obj = json.loads(body or b"{}")
    except Exception:
        return body
    if not isinstance(obj, dict):
        return body
    specs = obj.get("loras")
    if not isinstance(specs, list) or not specs:
        return body

    from codai.api.loras import resolve_lora_ref
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    changed = False
    for spec in specs:
        if not isinstance(spec, dict):
            continue
        if str(spec.get("id") or "").startswith("sha256:"):
            continue                       # already content-addressed
        try:
            local = resolve_lora_ref(spec)
        except Exception:
            local = None
        if not local or not os.path.isfile(local):
            continue                       # an HF id or URL — the remote resolves it
        try:
            with open(local, "rb") as fh:
                data = fh.read()
            digest = hashlib.sha256(data).hexdigest()
            have = pod_http.get(f"{base}/v1/loras/blob/{digest}",
                                headers=headers, timeout=30)
            if have.status_code != 200:
                up = pod_http.post(f"{base}/v1/loras/upload", data=data,
                                   headers={**headers,
                                            "Content-Type": "application/octet-stream"},
                                   timeout=1800)
                up.raise_for_status()
                print(f"[remote-gateway] uploaded LoRA {os.path.basename(local)} "
                      f"({len(data) / 1e6:.0f} MB) to {base}", flush=True)
        except Exception as exc:
            print(f"[remote-gateway] could not send LoRA {local} to {base}: {exc}",
                  flush=True)
            continue
        # Keep weight/name; drop the local path, which means nothing over there.
        for key in ("model", "path", "url", "file", "data"):
            spec.pop(key, None)
        spec["id"] = f"sha256:{digest}"
        changed = True
    return json.dumps(obj).encode() if changed else body


#: (base_url, model name) already pushed — a pod keeps what it was sent, so the
#: check is worth skipping on the second request. A new pod has a new URL, so it
#: pays the upload again: pod storage is disposable.
_UPLOADED: set = set()
#: Where each of those landed on its pod, for callers that need the pod path.
_UPLOADED_PATHS: dict = {}


#: (base, path, size, mtime) -> blob id, for adapters this process has already
#: put on that pod. A Target is rebuilt for EVERY request, so without this the
#: adapter was re-read and re-hashed on each one — 159 MB of disk and a round
#: trip per request — only to learn the pod already had it. Keyed on the pod's
#: URL, so a new pod re-sends; keyed on size+mtime, so a RETRAINED adapter at the
#: same path is sent again rather than served stale.
_LORA_SENT: dict = {}


def push_lora_file(base: str, api_key: str, path: str) -> str:
    """Put one adapter in a remote's blob store; return its ``sha256:`` id.

    Takes a single file, or a PEFT adapter DIRECTORY — vLLM loads a text LoRA
    from a directory (``adapter_config.json`` plus weights), so a trained adapter
    is bundled into one deterministic tar and unpacked on the far side. Without
    that, the only adapters that could reach a pod were HuggingFace repo ids.

    Content-addressed, so a pod that already has it is told nothing and a repeat
    costs one existence check — or nothing at all, once this process knows. Returns
    '' when the transfer fails, which the caller reports rather than silently
    serving a model without its adapter.
    """
    import hashlib

    from codai.models.text_loras import bundle_dir

    if not path or not os.path.exists(path):
        return ""
    is_dir = os.path.isdir(path)
    try:
        stamp = _lora_stamp(path)
    except Exception:
        stamp = None
    cached = _LORA_SENT.get((base, path, stamp)) if stamp else None
    if cached:
        return cached
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        if is_dir:
            data = bundle_dir(path)
            if not data:
                return ""
        else:
            with open(path, "rb") as fh:
                data = fh.read()
        digest = hashlib.sha256(data).hexdigest()
        have = pod_http.get(f"{base}/v1/loras/blob/{digest}", headers=headers, timeout=30)
        if have.status_code != 200:
            up = pod_http.post(f"{base}/v1/loras/upload", data=data,
                               headers={**headers,
                                        "Content-Type": "application/octet-stream"},
                               timeout=1800)
            up.raise_for_status()
            print(f"[remote-gateway] sent adapter {os.path.basename(path.rstrip('/'))}"
                  f"{' (bundled directory)' if is_dir else ''} "
                  f"({len(data) / 1e6:.0f} MB) to {base}", flush=True)
        blob = f"sha256:{digest}"
        if stamp:
            _LORA_SENT[(base, path, stamp)] = blob
        return blob
    except Exception as exc:
        print(f"[remote-gateway] could not send adapter {path} to {base}: {exc}",
              flush=True)
        return ""


def _lora_stamp(path: str):
    """(size, mtime) for a file, or for every file in an adapter directory.

    What makes the cache safe to trust: retrain the adapter in place and the
    stamp moves, so it is sent again instead of the pod keeping the old weights.
    """
    if os.path.isfile(path):
        st = os.stat(path)
        return (st.st_size, int(st.st_mtime))
    out = []
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for name in sorted(files):
            st = os.stat(os.path.join(root, name))
            out.append((name, st.st_size, int(st.st_mtime)))
    return tuple(out)


def ensure_text_loras(base: str, api_key: str, entry: dict) -> dict:
    """Send a text model's LOCAL adapters to a coderai pod.

    A text LoRA is part of how the model loads, not something the request
    carries, so it has to be on the pod before the model is loaded there. Only a
    coderai pod can receive one — a vLLM or llama.cpp pod has no endpoint to
    upload to, which is why those need a HuggingFace repo id instead.

    Returns the config the REMOTE should use: the same entry with local adapter
    paths replaced by the content ids it now holds. An adapter that could not be
    sent is dropped from that config, so the pod loads the model without it
    rather than failing on a path it cannot see.
    """
    from codai.models.text_loras import configured_specs, local_path, is_portable

    specs = configured_specs(entry or {})
    if not specs:
        return dict(entry or {})

    rewritten, dropped = [], []
    for spec in specs:
        source = str(spec.get("source") or "")
        if is_portable(source):
            rewritten.append({**spec, "source": source})
            continue
        from codai.models.text_loras import canonical_id
        source = canonical_id(source)
        path = local_path(source)
        if not path:
            dropped.append(source)
            continue
        # A PEFT adapter directory travels as one bundled blob; push_lora_file
        # takes either shape.
        blob = push_lora_file(base, api_key, path)
        if blob:
            rewritten.append({**spec, "source": blob})
        else:
            dropped.append(source)

    out = {k: v for k, v in (entry or {}).items()
           if k not in ("lora_path", "lora_model_dir", "loras", "lora_scale")}
    if rewritten:
        out["loras"] = [{"path": s["source"], "weight": s.get("weight", 1.0),
                         "name": s.get("name")} for s in rewritten]
    if dropped:
        print(f"[remote-gateway] adapters not available remotely: {', '.join(dropped)}",
              flush=True)
    return out


#: (base_url, model) already taught to a remote. A pod keeps what it learns, and
#: a new pod has a new URL, so this never goes stale in a harmful way.
_REGISTERED: set = set()


def teach_model(base: str, api_key: str, model: str) -> bool:
    """Tell a remote about a model it does not know, so it can fetch and serve it.

    A pod is seeded at boot with what we knew then. Making it an EXTENSION of the
    local system means any request can name any model afterwards — so when a
    remote says "not available", we send it that model's entry (resolved to
    something it can fetch) and let it try again. Uploading is used only when the
    model exists nowhere else.

    Returns True when something was registered, i.e. a retry is worth making.
    """
    import requests

    if not model:
        return False
    try:
        from codai.models.manager import _model_entry_for
        entry = _model_entry_for(model) or {}
    except Exception:
        entry = {}
    if not entry:
        return False
    # The entry THIS pod was launched with: a pool that picks its engine per
    # card (runpod.engine_by_gpu) runs another file and engine on some cards.
    try:
        from codai.api.runpod_worker import entry_for_pod
        entry = entry_for_pod(base, entry)
    except Exception:
        pass
    # Keyed on WHICH adapter, not just the name. A retrain keeps the name and
    # changes the content id, and a remote still holding the old one answers
    # from the old weights — or, when it holds neither, from the base.
    try:
        from codai.models.text_loras import configured_specs
        stamp = tuple(sorted(str(s.get("source") or "")
                             for s in configured_specs(entry)))
    except Exception:
        stamp = ()
    if (base, model, stamp) in _REGISTERED:
        return False

    from codai.api.runpod_worker import (parse_model_runpod, resolve_model_source,
                                         seed_model_env)
    block = entry.get("runpod") if isinstance(entry.get("runpod"), dict) else {}
    mcfg = parse_model_runpod(block)
    kind, value = resolve_model_source(entry, mcfg)
    if kind == "upload":
        ensure_model_uploaded(base, api_key, entry)
        _REGISTERED.add((base, model, stamp))
        return True
    if kind not in ("hf", "url") or not value:
        print(f"[remote-gateway] cannot teach {model!r} to {base}: no HuggingFace id "
              "or URL it could fetch — set hf_repo/model_url, or source: upload",
              flush=True)
        return False

    # The NAME the request asked for has to travel, or the pod registers the entry
    # under its `path` and the model is unreachable by the name it was asked for.
    # For an adapter that is fatal rather than cosmetic: a LoRA's path IS its base,
    # so `diogene-alpha` registered as `cyankiwi/Qwen3.8-27B-AWQ-INT4` and
    # collapsed into the base — taught successfully, still 404, and the base
    # answering under the adapter's name would have been the silent version.
    served = (getattr(mcfg, "served_model", "") or "").strip() \
        or str(entry.get("id") or "").strip() or str(model or "").strip()
    # WITH THE ENGINE. Without it seed_model_env pops `backend` -- a RunPod
    # model carries `backend: "runpod"`, which is this install's placement and
    # means nothing on the pod, so it is stripped and the pod falls through to
    # its own default. On a pod with no local GPU backend that default is "cpu":
    #
    #   503 Model 'lora-alpha' failed to load: Unknown backend: cpu
    #
    # The SEED path has passed the engine since the same bug bit diogene-alpha.
    # Teaching did not, so a model seeded CORRECTLY at boot was then
    # re-registered by teach -- which happens whenever an adapter has to be
    # sent -- and the good entry was overwritten with a backend-less one. The
    # model worked until something taught it, which is why it looked
    # intermittent.
    engine = ""
    try:
        from codai.api.runpod_worker import engine_pod_backend
        engine = engine_pod_backend(entry, mcfg)
    except Exception:
        engine = ""
    payload = seed_model_env(entry, served, value, engine=engine)
    if not payload:
        return False
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        r = pod_http.post(f"{base}/v1/models/register", data=payload,
                          headers=headers, timeout=60)
        if not r.ok:
            print(f"[remote-gateway] {base} refused {model!r}: "
                  f"{r.status_code} {(r.text or '')[:160]}", flush=True)
            return False
        print(f"[remote-gateway] taught {base} about {model!r} ({value})", flush=True)
        _REGISTERED.add((base, model, stamp))
        return True
    except Exception as exc:
        print(f"[remote-gateway] could not teach {model!r} to {base}: {exc}", flush=True)
        return False


def teach_pod(base: str, api_key: str, model: str) -> bool:
    """Make a pod able to serve ``model``: its adapters first, then its entry.

    A pool hands back whichever pod it has, and a pod rented for one name of a
    SHARED pool has never heard of the others — adoption checks the image, the
    GPU class and the bearer token, none of which say anything about the
    catalogue. So the pod that a request lands on may simply not know the model,
    and says so with a 404 that is permanent: the pod is kept warm, so nothing
    ever replaces it.

    Renting a second card for a name the running one could serve is the
    expensive answer. This is the other one: send the adapter bytes, register
    the entry, and let the caller try again on the same pod.

    ``teach_model`` alone is not enough for an adapter — it registers a content
    id the pod does not hold yet.
    """
    try:
        from codai.models.manager import _model_entry_for
        entry = _model_entry_for(model) or {}
    except Exception:
        entry = {}
    if entry:
        try:
            ensure_text_loras(base, api_key, entry)
        except Exception as exc:
            print(f"[remote-gateway] could not send {model!r}'s adapters to {base}: "
                  f"{exc}", flush=True)
            return False
    return teach_model(base, api_key, model)


def _upload_seed(entry: dict, name: str) -> str:
    """The entry a pod should register for an uploaded file, as seed JSON.

    The upload used to register only ``{path, model_type, alias}``. Everything
    else that describes the model stayed behind: its ENGINE (a RunPod model
    carries ``backend: "runpod"``, which is this install's placement, so the pod
    fell through to its own default -- "cpu" on a GPU pod -- and answered
    ``Unknown backend: cpu``), its per-engine block (llamampere's ctx, slots,
    ``--jinja``), ``thinking``, ``n_ctx``. The hf/url path has sent all of that
    through ``seed_model_env`` since the same fault bit diogene-alpha; upload
    never did, so an engine model sourced by upload could not be served at all.

    The row is built exactly as teach_model builds the hf/url one, with the
    uploaded file's NAME as its path; the pod puts its own location there.
    """
    try:
        from codai.api.runpod_worker import (engine_pod_backend, parse_model_runpod,
                                             seed_model_env)
        block = entry.get("runpod") if isinstance(entry.get("runpod"), dict) else {}
        mcfg = parse_model_runpod(block)
        served = ((getattr(mcfg, "served_model", "") or "").strip()
                  or str(entry.get("id") or "").strip()
                  or str(entry.get("alias") or "").strip())
        return seed_model_env(entry, served, source=name,
                              engine=engine_pod_backend(entry, mcfg)) or ""
    except Exception as exc:
        print(f"[remote-gateway] could not build the upload entry for {name}: {exc}",
              flush=True)
        return ""


def _register_uploaded(base: str, headers: dict, seed: str, pod_path: str) -> bool:
    """Register ``seed`` on the pod against the file it already holds."""
    try:
        rows = json.loads(seed)
    except Exception:
        return False
    rows = rows if isinstance(rows, list) else [rows]
    stem = os.path.basename(str(pod_path or "").rstrip("/"))
    for row in rows:
        if isinstance(row, dict) and \
                os.path.basename(str(row.get("path") or "").rstrip("/")) == stem:
            row["path"] = pod_path
    try:
        r = pod_http.post(f"{base}/v1/models/register", data=json.dumps(rows),
                          headers={**headers, "Content-Type": "application/json"},
                          timeout=60)
        return bool(r.ok)
    except Exception as exc:
        print(f"[remote-gateway] could not register uploaded {stem} on {base}: {exc}",
              flush=True)
        return False


def ensure_model_uploaded(base: str, api_key: str, entry: dict) -> str:
    """Push a model's weights to a remote that cannot fetch them itself.

    Only for `source: "upload"` — coderai resolves a HuggingFace repo id or a URL
    first, because those cost nothing here and run at datacenter speed. Uploading
    is the deliberate fallback for weights that exist nowhere else: a local merge,
    a file whose host is gone, something you are not going to publish.

    The model's full entry travels with the bytes (see ``_upload_seed``), so the
    pod serves it on the right engine with this install's settings. Returns the
    path the weights have on the pod, or "" when they are not there.
    """
    import requests

    try:
        from codai.api.runpod_worker import entry_for_pod
        entry = entry_for_pod(base, entry)
    except Exception:
        pass
    path = str((entry or {}).get("path") or "")
    if not path or not os.path.exists(path):
        return ""
    name = os.path.basename(path.rstrip("/"))
    if (base, name) in _UPLOADED:
        return _UPLOADED_PATHS.get((base, name), "") or name
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    seed = _upload_seed(entry, name)
    is_dir = os.path.isdir(path)
    size = (os.path.getsize(path) if not is_dir else
            sum(os.path.getsize(os.path.join(r, f))
                for r, _, fs in os.walk(path) for f in fs))
    try:
        have = pod_http.get(f"{base}/v1/models/uploaded",
                            params={"name": name, "bytes": 0 if is_dir else size},
                            headers=headers, timeout=30)
        if have.status_code == 200:
            # The bytes are there already (an earlier request, or a pod adopted
            # across a restart). The ENTRY may not be: register it against the
            # file the pod holds, or a warm pod serves it engine-less forever.
            try:
                pod_path = str((have.json() or {}).get("path") or "")
            except Exception:
                pod_path = ""
            if seed and pod_path:
                _register_uploaded(base, headers, seed, pod_path)
            _UPLOADED.add((base, name))
            _UPLOADED_PATHS[(base, name)] = pod_path
            return pod_path or name
    except Exception as exc:
        print(f"[remote-gateway] upload check failed for {name}: {exc}", flush=True)
        return ""

    section = (entry.get("model_type") or "text_models")
    params = {"name": name, "model_type": section, "tar": 1 if is_dir else 0}
    if entry.get("alias"):
        params["alias"] = entry["alias"]
    if seed:
        params["entry"] = seed
    print(f"[remote-gateway] uploading {name} ({size / 1e9:.1f} GB) to {base} — "
          "this is the cold cost of `source: upload`", flush=True)
    try:
        if is_dir:
            import subprocess
            proc = subprocess.Popen(
                ["tar", "-cf", "-", "-C", os.path.dirname(path), name],
                stdout=subprocess.PIPE)
            resp = pod_http.post(f"{base}/v1/models/upload", params=params,
                                 data=proc.stdout, headers=headers, timeout=None)
            proc.stdout.close()
            proc.wait()
        else:
            with open(path, "rb") as fh:
                resp = pod_http.post(f"{base}/v1/models/upload", params=params,
                                     data=fh, headers=headers, timeout=None)
        resp.raise_for_status()
        try:
            body = resp.json() or {}
        except Exception:
            body = {}
        pod_path = str(body.get("path") or "")
        if seed and body.get("registered") != "entry":
            # A pod image from before the upload carried its entry registers the
            # bare file and ignores `entry`. Its catalogue then treats any later
            # registration at that path as "already known", so this cannot be
            # repaired from here -- say so, rather than leave a 503 that reads
            # like a broken model.
            print(f"[remote-gateway] {base} registered {name} WITHOUT its entry "
                  "(engine, per-engine settings) — its image predates upload "
                  "carrying the entry; an engine model will fail to load there. "
                  "Republish the pod image.", flush=True)
            if pod_path:
                _register_uploaded(base, headers, seed, pod_path)
        _UPLOADED.add((base, name))
        _UPLOADED_PATHS[(base, name)] = pod_path
        print(f"[remote-gateway] uploaded {name} to {base}", flush=True)
        return pod_path or name
    except Exception as exc:
        # Don't cache a failure: the next request retries rather than serving
        # from a pod that has half a model.
        print(f"[remote-gateway] upload of {name} to {base} failed: {exc}", flush=True)
        return ""


#: What a coderai says when a model is not in its catalogue.
_UNKNOWN_MODEL = ("is not available", "not allowed", "unknown model",
                  "model not found")


def _is_unknown_model(status: int, raw: bytes) -> bool:
    """True when the remote refused because it does not know the model."""
    if status not in (400, 404):
        return False
    try:
        text = (raw or b"").decode("utf-8", "replace").lower()
    except Exception:
        return False
    return any(marker in text for marker in _UNKNOWN_MODEL)


async def _error(send, status: int, message: str):
    msg = json.dumps({"error": {"message": message,
                                "type": "remote_gateway_error"}}).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(msg)).encode())]})
    await send({"type": "http.response.body", "body": msg})


async def _drain(receive, cap: int):
    """Buffer the request body so it can be inspected and then replayed.

    Returns ``(body, messages)``; ``body`` is None when the request outgrew the
    cap, in which case the collected messages still replay it faithfully.
    """
    body = bytearray()
    messages = []
    over = False
    while True:
        msg = await receive()
        messages.append(msg)
        if msg["type"] != "http.request":
            break
        if not over:
            body += msg.get("body", b"")
            if len(body) > cap:
                over = True
        if not msg.get("more_body"):
            break
    return (None if over else bytes(body)), messages


def _replayer(messages):
    """A `receive` that hands back the buffered messages, then waits."""
    pending = list(messages)

    async def receive():
        if pending:
            return pending.pop(0)
        return {"type": "http.disconnect"}

    return receive
