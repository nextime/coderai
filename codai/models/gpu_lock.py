"""Cross-engine GPU exclusivity for long in-engine background ops (LoRA training).

The front swap-gate serializes REQUEST-level GPU use, but a LoRA training runs as
an in-engine BACKGROUND job (its POST returns a job_id immediately), so no front
request is in flight to hold the gate for the training's whole duration. This lock
closes that gap: training reserves the GPU here AND on co-located sibling engines
(POST /internal/gpu-reserve), and every ordinary model-load path calls
``wait_until_free()`` first — so neither the same engine (image/video) nor a
sibling (gguf text) loads a model and contends with training's VRAM (the OOM this
prevents). A waiting request isn't dropped: it blocks until training releases, then
loads and serves — the same queue-behind-the-owner behaviour the swap-gate gives
request-level work.

The training thread is exempt from its OWN reservation, so training loading its
base model never deadlocks on the lock it holds.
"""
import os
import threading
import time

_cv = threading.Condition()
_local_reason = None            # this engine holds it (e.g. "lora-training:<name>")
_local_thread = None            # tid that reserved locally — exempt from waiting
_sibling_reasons = {}           # sibling key -> reason (set via internal endpoint)


def reserved() -> bool:
    return _local_reason is not None or bool(_sibling_reasons)


def local_reason():
    """This engine's OWN reservation (not a sibling's), or None. Reported in
    /internal/engine-state so a sibling that starts later -- an on-demand engine
    -- learns of a reservation it was not running to receive."""
    return _local_reason


#: url -> the engine name the sibling at that url reported. A sibling that
#: is no longer running holds nothing, so its entry can be cleared by url.
_url_names = {}

#: How often a load blocked only by SIBLING reservations re-asks those siblings
#: whether they still hold the card. The reserve/release notices are one-shot
#: POSTs; one lost while this engine was not listening (an on-demand engine in
#: its boot window) must not leave a load waiting for the full timeout.
RECHECK_S = 30.0


def _query_sibling(u, timeout):
    """('ok', state) | ('down', None) for a sibling that is not running |
    ('unknown', None) when it did not answer in time (busy) or errored."""
    try:
        import httpx
    except Exception:
        return "unknown", None
    tok = os.environ.get("CODERAI_INTERNAL_TOKEN") or ""
    try:
        r = httpx.get(f"{u}/internal/engine-state",
                      headers={"x-coderai-internal": tok}, timeout=timeout)
    except httpx.ConnectError:
        return "down", None
    except Exception:
        return "unknown", None
    if r.status_code != 200:
        return "unknown", None
    try:
        return "ok", (r.json() or {})
    except Exception:
        return "unknown", None


def refresh_from_siblings(timeout: float = 10.0) -> dict:
    """Make this engine's view of sibling reservations match what the siblings
    report NOW: adopt a reservation a sibling holds (a lost reserve notice), and
    clear one a sibling no longer holds or that belongs to a sibling that is not
    running (a lost release notice). A sibling that does not answer in time is
    left as it was -- busy is not free. Returns {"adopted": n, "cleared": n,
    "unanswered": [urls]}."""
    out = {"adopted": 0, "cleared": 0, "unanswered": []}
    for u in _cosited_urls():
        status, d = _query_sibling(u, timeout)
        if status == "unknown":
            out["unanswered"].append(u)
            continue
        if status == "down":
            name = _url_names.get(u)
            with _cv:
                for key in (name, u):
                    if key and key in _sibling_reasons:
                        _sibling_reasons.pop(key, None)
                        out["cleared"] += 1
                _cv.notify_all()
            continue
        name = str(d.get("engine") or u)
        _url_names[u] = name
        reason = d.get("gpu_reserved")
        with _cv:
            had = _sibling_reasons.get(name)
        if reason and had != reason:
            set_sibling(name, reason)
            out["adopted"] += 1
            print(f"  [gpu-lock] sibling {name} holds the GPU ({reason}) — "
                  f"loads here wait for it", flush=True)
        elif not reason and had:
            set_sibling(name, None)
            out["cleared"] += 1
            print(f"  [gpu-lock] sibling {name} no longer holds the GPU "
                  f"(release notice was missed) — cleared", flush=True)
    return out


def sync_from_siblings(timeout: float = 10.0) -> int:
    """Adopt the reservations co-located siblings hold right now (see
    :func:`refresh_from_siblings`). Returns how many it adopted."""
    if not _cosited_urls():
        return 0
    return refresh_from_siblings(timeout)["adopted"]


def resync_after_bind(port: int, wait_s: float = 900.0, retries: int = 3,
                      retry_s: float = 10.0, _sleep=time.sleep) -> dict:
    """Run once this engine accepts connections on ``port``: from then on the
    siblings' notices reach it, so a sync now closes the boot window in which a
    reserve or release POST found nobody listening. Siblings that were too
    busy to answer are asked again a few times. Meant for a daemon thread."""
    import socket
    deadline = time.time() + max(0.0, wait_s)
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=2.0):
                break
        except OSError:
            _sleep(1.0)
    res = refresh_from_siblings()
    for _ in range(max(0, retries)):
        if not res["unanswered"]:
            break
        _sleep(retry_s)
        nxt = refresh_from_siblings()
        nxt["adopted"] += res["adopted"]
        nxt["cleared"] += res["cleared"]
        res = nxt
    return res


def current_reason() -> str:
    with _cv:
        if _local_reason:
            return _local_reason
        for r in _sibling_reasons.values():
            return r
        return ""


def _set_local(reason) -> None:
    global _local_reason, _local_thread
    with _cv:
        _local_reason = reason
        _local_thread = threading.get_ident() if reason else None
        _cv.notify_all()


def set_sibling(key: str, reason) -> None:
    """Set (reason truthy) or clear (reason falsy) a co-located sibling's reservation."""
    with _cv:
        if reason:
            _sibling_reasons[str(key)] = reason
        else:
            _sibling_reasons.pop(str(key), None)
        _cv.notify_all()


def wait_until_free(timeout: float = 900.0, context: str = "") -> bool:
    """Block until the GPU isn't reserved (by this engine or a sibling). Returns
    True if free, False on timeout (caller proceeds anyway — bounded so a stuck
    reservation can't hang forever). The thread that holds the local reservation
    (the training thread) never waits on itself."""
    if _local_thread is not None and threading.get_ident() == _local_thread:
        return True
    if not reserved():
        return True
    _r = current_reason()
    print(f"  [gpu-lock] {context or 'model load'} waiting — GPU reserved ({_r})",
          flush=True)
    deadline = time.time() + max(0.0, timeout)
    next_check = time.time()          # re-ask siblings at once, then every RECHECK_S
    while True:
        with _cv:
            if not reserved():
                break
            if _local_thread is not None and threading.get_ident() == _local_thread:
                return True
            remaining = deadline - time.time()
            if remaining <= 0:
                print(f"  [gpu-lock] wait timed out after {timeout:.0f}s "
                      f"({_r}) — proceeding", flush=True)
                return False
            sibling_only = _local_reason is None and bool(_sibling_reasons)
            if not (sibling_only and time.time() >= next_check):
                _cv.wait(timeout=min(remaining, 5.0, max(0.1, next_check - time.time()))
                         if sibling_only else min(remaining, 5.0))
                continue
        # Outside the lock: HTTP must not block the notices that would free us.
        next_check = time.time() + RECHECK_S
        try:
            refresh_from_siblings()
        except Exception:
            pass
    print(f"  [gpu-lock] GPU free — {context or 'model load'} proceeding", flush=True)
    return True


def _cosited_urls():
    return [u for u in (os.environ.get("CODERAI_COSITED_URLS") or "").split(",") if u]


def _notify_siblings(reason) -> None:
    urls = _cosited_urls()
    if not urls:
        return
    try:
        import httpx
    except Exception:
        return
    tok = os.environ.get("CODERAI_INTERNAL_TOKEN") or ""
    me = os.environ.get("CODERAI_ENGINE_NAME") or str(os.getpid())
    path = "/internal/gpu-reserve" if reason else "/internal/gpu-release"
    for u in urls:
        try:
            httpx.post(f"{u}{path}", json={"from": me, "reason": reason or ""},
                       headers={"x-coderai-internal": tok}, timeout=15.0)
        except httpx.ConnectError:
            # Not running (an on-demand engine that is stopped): it adopts the
            # reservation from /internal/engine-state when it starts.
            continue
        except Exception as e:
            print(f"  [gpu-lock] sibling {u}{path} failed: {e}", flush=True)


def reserve(reason: str) -> None:
    """Reserve the GPU for an exclusive local op (training): block this engine's
    ordinary loads AND tell co-located siblings to hold theirs."""
    _set_local(reason or "reserved")
    _notify_siblings(reason or "reserved")


def release() -> None:
    """Release the local reservation and clear it on siblings."""
    _set_local(None)
    _notify_siblings(None)
