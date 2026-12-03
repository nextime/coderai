# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""RunPod spend ledger — persistent per-model + global cost accounting.

Records FINAL pod costs (uptime x hourly rate) as they're torn down. Spend for a
period is a trailing rolling window ("$100 per week" = the last 7 days), which
avoids calendar-boundary edge cases. Live in-flight cost (pods still running) is
NOT stored here — it's computed from the pool and added on top for enforcement
and stats, so nothing is double-counted.

A pod's charge is an INTERVAL, not a point. One that ran for eight days is not
$130 spent at the moment it was reaped, and recording it that way put eight
days of cost inside a one-day window: the day a long-lived fleet shrank, the
cap tripped on hours charged a week earlier. So an entry may carry ``start``
alongside its ``ts`` (the end), and a window counts only the OVERLAP. Entries
without ``start`` are still point charges, which is what every entry written
before this looked like.

Enforcement (in the pool) refuses to provision a pod when the model's or the
account's period spend would be exceeded. cost_period "unlimited" (or a
cost_limit of 0) means no cap.
"""

import json
import os
import threading
import time

_lock = threading.RLock()

#: How long a READ-ONLY snapshot waits for `_lock` before answering without it.
#:
#: `totals()` is a monitoring read, and it shared one lock with `record_spend`,
#: which writes the file. During a boot wave the terminations that call
#: record_spend arrive in bursts, and `totals()` was the one part of the
#: /v1/runpod/status snapshot with no bound on how long it would wait -- so the
#: endpoint an operator polls to understand the wave could be held by the wave.
#:
#: Enforcement (`spend_in_period`, `global_spend_in_period`) deliberately does
#: NOT use this: refusing to provision is a decision, and a decision made from
#: data that may be mid-write is worse than one made late.
_SNAPSHOT_LOCK_TIMEOUT_S = 2.0

_PERIOD_SECONDS = {
    "hour": 3600.0,
    "day": 86400.0,
    "week": 7 * 86400.0,
    "month": 30 * 86400.0,
}
_PRUNE_SECONDS = 31 * 86400.0   # keep at most ~1 month of history

_GLOBAL_KEY = "__global__"


def _store_path() -> str:
    p = os.environ.get("CODERAI_RUNPOD_LEDGER")
    if p:
        return p
    for d in ("/config/coderai", os.path.expanduser("~/.coderai")):
        if os.path.isdir(d):
            return os.path.join(d, "runpod_ledger.json")
    return os.path.join(os.path.expanduser("~/.coderai"), "runpod_ledger.json")


def _load() -> dict:
    try:
        with open(_store_path()) as f:
            d = json.load(f)
            return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _save(data: dict) -> None:
    path = _store_path()
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except Exception as exc:
        print(f"[runpod-ledger] save failed: {exc}", flush=True)


def _prune(entries: list, now: float) -> list:
    cutoff = now - _PRUNE_SECONDS
    return [e for e in entries if (e.get("ts") or 0) >= cutoff]


def period_seconds(period: str) -> float:
    """Length of a named period in seconds, 0 for "unlimited"/unknown.

    Exported because the POOL has to clip its live-cost term to the same window
    this module sums over. Enforcement adds the two together, so a trailing
    window on one side and a pod's whole lifetime on the other is not a
    conservative over-estimate -- it is a different quantity, and it refused to
    rent against a figure six times the day's real spend.
    """
    return float(_PERIOD_SECONDS.get((period or "unlimited").lower(), 0.0))


#: What an unrecognised period falls back to. The admin route takes the period
#: as free text, so "daily" or "24h" reaches enforcement as a name this module
#: does not know -- and a cap whose window is unknown must be the SHORTEST
#: sensible one, never none. Caught in review of the window fix: with the live
#: term clipped to a zero-length window, an unknown period made both halves of
#: the sum 0 and a $1 cap passed. That is fail-OPEN on the one mechanism that
#: bounds spending, which is worse than the over-count it replaced.
_PERIOD_FALLBACK = "day"


def resolve_period(period: str) -> str:
    """A period name this module can sum over, never an unknown one.

    Returns "unlimited" unchanged (that means no cap, which is a decision, not
    a gap) and anything else it does not recognise as `_PERIOD_FALLBACK`.
    """
    p = (period or "unlimited").strip().lower()
    if p == "unlimited" or p in _PERIOD_SECONDS:
        return p
    return _PERIOD_FALLBACK


def record_spend(model_key: str, usd: float, meta: dict = None,
                 started_at: float = 0.0) -> None:
    """Append a final spend record for a torn-down pod (and to the global tally).

    ``started_at`` makes the entry an INTERVAL charge: ``usd`` was accrued
    evenly between it and now, so a window that covers part of that interval
    counts only its share. Without it the whole cost lands at ``ts``, which is
    correct for a pod that lived minutes and badly wrong for one that lived
    days. Callers that do not know when the pod started simply omit it and get
    the old behaviour.
    """
    if not usd or usd <= 0:
        return
    now = time.time()
    rec = {"ts": now, "usd": float(usd)}
    try:
        _s = float(started_at or 0.0)
    except (TypeError, ValueError):
        _s = 0.0
    if 0.0 < _s < now:
        rec["start"] = _s
    if meta:
        # A deliberate allow-list, not the whole of ``meta``: the ledger is
        # persisted and pruned, and anything kept here is kept for every pod for
        # as long as the window lasts. It has to include the fields a reader
        # needs to tell one kind of charge from another, though — `reaped` was
        # being passed and silently dropped, so a pod the reaper killed looked
        # in the file exactly like one a pool retired on purpose, and `reason`
        # was not recorded at all. Both answer "why am I being billed for this",
        # which is the question a ledger exists for.
        rec.update({k: meta[k] for k in
                    ("pod_id", "gpu", "is_spot", "reaped", "reason")
                    if k in meta})
    with _lock:
        data = _load()
        for key in (model_key or "?", _GLOBAL_KEY):
            lst = data.get(key) or []
            lst.append(dict(rec))
            data[key] = _prune(lst, now)
        _save(data)


def _entry_in_window(e: dict, cutoff: float, now: float) -> float:
    """The part of one entry's cost that falls inside [cutoff, now].

    A point charge (no ``start``) is in or out. An interval charge is prorated
    over its overlap, because a pod does not spend its whole bill in the
    instant it is torn down.
    """
    try:
        usd = float(e.get("usd") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if usd <= 0:
        return 0.0
    ts = float(e.get("ts") or 0.0)
    start = float(e.get("start") or 0.0)
    if not start or start >= ts:
        return usd if ts >= cutoff else 0.0
    lo, hi = max(start, cutoff), min(ts, now)
    if hi <= lo:
        return 0.0
    return usd * (hi - lo) / (ts - start)


def _sum_in_window(entries: list, seconds: float, now: float) -> float:
    cutoff = now - seconds
    return sum(_entry_in_window(e, cutoff, now) for e in entries
               if isinstance(e, dict))


def spend_in_period(model_key: str, period: str) -> float:
    """Trailing spend for one model over the given rolling period (0 if unlimited).

    The name is RESOLVED here too, not only by the caller that enforces caps:
    an unknown period used to answer 0, which reads as "nothing has been spent"
    and is the most dangerous answer this function can give. The one caller
    today resolves first, so this changes nothing now -- it closes the trap for
    the next one. (Noted by vitruvio reviewing the window fix.)
    """
    secs = period_seconds(resolve_period(period))
    if not secs:
        return 0.0
    now = time.time()
    with _lock:
        return _sum_in_window(_load().get(model_key or "?") or [], secs, now)


def global_spend_in_period(period: str) -> float:
    """Trailing spend across ALL RunPod models over the given rolling period.

    Same resolution as `spend_in_period`, for the same reason: 0 means "nothing
    spent" to every caller, and an unmeasurable period name is not that.
    """
    secs = period_seconds(resolve_period(period))
    if not secs:
        return 0.0
    now = time.time()
    with _lock:
        return _sum_in_window(_load().get(_GLOBAL_KEY) or [], secs, now)


def totals() -> dict:
    """Snapshot for the stats page: trailing spend per model + global, all periods.

    Reads the file without the lock rather than waiting indefinitely for it:
    `_load` already returns {} for anything it cannot parse, so the worst a
    concurrent `_save` can cost is one stale answer -- and `_save` writes to a
    temporary file and renames, so a partial document is never read at all.
    Reported as `degraded` so a number that may be behind is not mistaken for
    one that is current.
    """
    now = time.time()
    out = {"per_model": {}, "global": {}}
    got = _lock.acquire(timeout=_SNAPSHOT_LOCK_TIMEOUT_S)
    try:
        data = _load()
    finally:
        if got:
            _lock.release()
    if not got:
        out["degraded"] = ("the ledger lock was busy; these totals were read "
                           "without it and may be one entry behind")
    for period, secs in _PERIOD_SECONDS.items():
        out["global"][period] = round(_sum_in_window(data.get(_GLOBAL_KEY) or [], secs, now), 4)
    for key, entries in data.items():
        if key == _GLOBAL_KEY:
            continue
        out["per_model"][key] = {
            period: round(_sum_in_window(entries, secs, now), 4)
            for period, secs in _PERIOD_SECONDS.items()
        }
    return out
