"""The budget cap must enforce against a WINDOW, not against pod lifetimes.

Measured on the Digesta orchestrator on 2026-12-03: 22 live pods, the oldest up
8.1 days, with a true fleet rate of $13.83/hr. The `$2000/day` global cap
refused three real model loads with

    RunPod budget cap hit — not provisioning (global spend $2046.60 >= $2000.0 / day)

while the day's actual spend was $332 at most (24 h at the fleet's real rate)
-- over six times. The figure in the refusal was
reproduced to the cent from the pod registry as `sum((now - created) * $/hr)`:
the enforcement path was adding each pod's ENTIRE LIFETIME to a trailing-window
ledger sum, so the two halves of the comparison measured different things.

Three properties are pinned here, because the fix is only correct if all three
hold:

1. the live half is clipped to the same trailing window the ledger sums over;
2. a torn-down pod's cost enters the ledger as an INTERVAL, so the day a
   long-lived fleet shrinks does not dump a week of cost into a one-day window;
3. nothing resets at midnight -- the period is rolling -- so a "clip at
   midnight" implementation is wrong even though it looks like the same fix.
"""

import time

import pytest

from codai.api import runpod_ledger as ledger


# --------------------------------------------------------------------------- #
# the live half: clipped to the window
# --------------------------------------------------------------------------- #

class _Pod:
    def __init__(self, age_h, rate):
        self.started_at = time.time() - age_h * 3600.0
        self.hourly_usd = rate


class _Cv:
    def __enter__(self): return self
    def __exit__(self, *a): return False


class _Pool:
    """Just enough of RunpodPodPool to exercise the cost arithmetic."""
    def __init__(self, pods):
        self.pods = pods
        self._cv = _Cv()

    live_cost_usd = None   # bound below from the real implementation


def _bind_live_cost():
    from codai.api.runpod_worker import RunpodPodPool
    _Pool.live_cost_usd = RunpodPodPool.live_cost_usd


def test_live_cost_counts_only_the_window_not_the_whole_life():
    _bind_live_cost()
    now = time.time()
    # One pod up for eight days at $0.59/hr: $113 of life, $14.16 of it today.
    pool = _Pool([_Pod(age_h=8 * 24, rate=0.59)])

    whole_life = pool.live_cost_usd()
    last_day = pool.live_cost_usd(since=now - 86400.0)

    assert whole_life == pytest.approx(8 * 24 * 0.59, rel=1e-3)
    assert last_day == pytest.approx(24 * 0.59, rel=1e-3)
    # The bug, in one line: the unclipped figure is ~8x the day it was being
    # compared against. (Eight days of life against one day of window.)
    assert whole_life > 7 * last_day


def test_a_pod_younger_than_the_window_is_counted_whole():
    _bind_live_cost()
    now = time.time()
    pool = _Pool([_Pod(age_h=2, rate=0.59)])
    assert pool.live_cost_usd(since=now - 86400.0) == pytest.approx(
        pool.live_cost_usd(), rel=1e-6)


def test_the_fleet_that_refused_to_rent():
    """The real shape: 22 pods, most of them days old, $13.83/hr."""
    _bind_live_cost()
    now = time.time()
    # Ages and rates in the shape the registry actually held: 22 pods summing
    # ~$13.83/hr, mean age ~147 h (= $2036 / $13.83), the oldest 8.1 days.
    pods = ([_Pod(age_h=194.7, rate=0.69)]
            + [_Pod(age_h=159.4, rate=0.65) for _ in range(5)]
            + [_Pod(age_h=145.0, rate=0.62) for _ in range(16)])
    pool = _Pool(pods)
    rate = sum(p.hourly_usd for p in pods)

    unclipped = pool.live_cost_usd()
    clipped = pool.live_cost_usd(since=now - 86400.0)

    # What the cap was being asked to believe, against what a day can hold.
    assert unclipped > 1500.0
    assert clipped <= rate * 24.0 + 1e-6
    assert clipped < 0.25 * unclipped


# --------------------------------------------------------------------------- #
# the ledger half: a pod's charge is an interval
# --------------------------------------------------------------------------- #

def test_period_seconds_is_exported_for_the_pool_to_clip_against():
    assert ledger.period_seconds("day") == 86400.0
    assert ledger.period_seconds("week") == 7 * 86400.0
    assert ledger.period_seconds("unlimited") == 0.0
    assert ledger.period_seconds(None) == 0.0


def test_an_eight_day_pod_does_not_dump_its_whole_cost_into_one_day():
    now = time.time()
    # $113.28 accrued over eight days, torn down now.
    entry = {"ts": now, "usd": 8 * 24 * 0.59, "start": now - 8 * 86400.0}
    in_a_day = ledger._entry_in_window(entry, now - 86400.0, now)
    assert in_a_day == pytest.approx(24 * 0.59, rel=1e-3)
    # A week of it is inside a week.
    in_a_week = ledger._entry_in_window(entry, now - 7 * 86400.0, now)
    assert in_a_week == pytest.approx(7 * 24 * 0.59, rel=1e-3)


def test_an_entry_with_no_start_is_still_a_point_charge():
    """Every entry written before this change has no `start`, and must keep
    behaving exactly as it did."""
    now = time.time()
    inside = {"ts": now - 3600.0, "usd": 5.0}
    outside = {"ts": now - 2 * 86400.0, "usd": 5.0}
    assert ledger._entry_in_window(inside, now - 86400.0, now) == 5.0
    assert ledger._entry_in_window(outside, now - 86400.0, now) == 0.0


def test_an_interval_entirely_outside_the_window_counts_nothing():
    now = time.time()
    old = {"ts": now - 5 * 86400.0, "usd": 20.0, "start": now - 8 * 86400.0}
    assert ledger._entry_in_window(old, now - 86400.0, now) == 0.0


def test_record_spend_stores_the_interval(tmp_path, monkeypatch):
    monkeypatch.setenv("CODERAI_RUNPOD_LEDGER", str(tmp_path / "ledger.json"))
    began = time.time() - 3 * 86400.0
    ledger.record_spend("m", 42.0, {"pod_id": "p1"}, started_at=began)
    data = ledger._load()
    for key in ("m", ledger._GLOBAL_KEY):
        assert data[key][-1]["start"] == pytest.approx(began, abs=1.0)
    # A day of a three-day charge, not all of it.
    assert ledger.spend_in_period("m", "day") == pytest.approx(14.0, rel=1e-2)
    assert ledger.spend_in_period("m", "week") == pytest.approx(42.0, rel=1e-3)


def test_record_spend_without_a_start_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("CODERAI_RUNPOD_LEDGER", str(tmp_path / "ledger.json"))
    ledger.record_spend("m", 7.0, {"pod_id": "p1"})
    assert "start" not in ledger._load()["m"][-1]
    assert ledger.spend_in_period("m", "day") == pytest.approx(7.0)


# --------------------------------------------------------------------------- #
# the shape of the fix itself
# --------------------------------------------------------------------------- #

class _Mcfg:
    def __init__(self, limit=0.0, period="day"):
        self.cost_limit_usd = limit
        self.cost_period = period


class _Acct:
    def __init__(self, g_limit=0.0, g_period="day", g_rate=0.0):
        self.global_max_hourly_usd = g_rate
        self.global_cost_limit_usd = g_limit
        self.global_cost_period = g_period


def _budget_pool(pods, mcfg, acct, monkeypatch, ledger_usd=0.0):
    """The REAL `_budget_blocks` over a pool stubbed down to what it reads."""
    from codai.api.runpod_worker import RunpodPodPool
    import codai.api.runpod_worker as rw

    pool = _Pool(pods)
    pool.model_key, pool.mcfg, pool.account = "m", mcfg, acct
    pool.live_cost_usd = RunpodPodPool.live_cost_usd.__get__(pool)
    monkeypatch.setattr(ledger, "spend_in_period", lambda *a, **k: ledger_usd)
    monkeypatch.setattr(ledger, "global_spend_in_period", lambda *a, **k: ledger_usd)
    monkeypatch.setattr(rw, "_all_pools_hourly_rate", lambda: 0.0)
    monkeypatch.setattr(rw, "_all_pools_live_cost",
                        lambda since=0.0: pool.live_cost_usd(since=since))
    return RunpodPodPool._budget_blocks(pool, 0.59)


def test_the_cap_that_refused_now_passes_and_a_real_one_still_bites(monkeypatch):
    """Behavioural, not a source check: the fleet that was refused, and a cap
    low enough that the day's REAL spend breaches it."""
    pods = ([_Pod(age_h=194.7, rate=0.69)]
            + [_Pod(age_h=159.4, rate=0.65) for _ in range(5)]
            + [_Pod(age_h=145.0, rate=0.62) for _ in range(16)])

    # $2000/day against ~$332 of actual day: no longer refused.
    assert _budget_pool(pods, _Mcfg(), _Acct(g_limit=2000.0), monkeypatch) == ""
    # $300/day against that same ~$332: refused, and says so with the figure.
    blocked = _budget_pool(pods, _Mcfg(), _Acct(g_limit=300.0), monkeypatch)
    assert "global spend" in blocked and "/ day" in blocked
    # The per-model cap is enforced over its own period, independently.
    assert "model spend" in _budget_pool(pods, _Mcfg(limit=10.0),
                                         _Acct(), monkeypatch)


def test_an_unrecognised_period_still_caps(monkeypatch):
    """FAIL CLOSED. The admin route takes the period as free text, so "daily"
    or "24h" reaches enforcement as a name the ledger cannot measure. With a
    zero-length window both halves of the sum are 0 and ANY cap passes -- which
    is fail-open on the one mechanism that bounds spending. Caught in review
    (vitruvio, 2026-12-03) before this shipped."""
    pods = [_Pod(age_h=48, rate=0.59)]
    # An EMPTY period is not in this list: blank has always meant "unlimited"
    # here (`period or "unlimited"`), which is a configured decision rather
    # than a name nothing can measure. These are the latter.
    for bad in ("daily", "24h", "DAY ", "fortnight", "per day"):
        out = _budget_pool(pods, _Mcfg(), _Acct(g_limit=1.0, g_period=bad),
                           monkeypatch)
        assert "global spend" in out, f"{bad!r} fell open"
    # "unlimited" is a DECISION, not an unknown: it still means no cap.
    assert _budget_pool(pods, _Mcfg(), _Acct(g_limit=1.0, g_period="unlimited"),
                        monkeypatch) == ""


def test_resolve_period_keeps_the_known_ones_and_unlimited():
    assert ledger.resolve_period("day") == "day"
    assert ledger.resolve_period("WEEK") == "week"
    assert ledger.resolve_period("unlimited") == "unlimited"
    assert ledger.resolve_period(None) == "unlimited"
    assert ledger.resolve_period("daily") == "day"
    assert ledger.resolve_period("whenever") == "day"


def test_enforcement_clips_both_halves_to_the_same_window():
    """A guard on the one line that made this a bug, alongside the behavioural
    tests above: if the live figure is ever taken unclipped again, the two
    halves measure different things and the cap refuses rentals at a moment
    unrelated to money spent."""
    import inspect
    from codai.api.runpod_worker import RunpodPodPool
    src = inspect.getsource(RunpodPodPool._budget_blocks)
    assert "self.live_cost_usd(since=" in src
    assert "_all_pools_live_cost(since=" in src
    assert "resolve_period" in src
    # The window is trailing, so there is no midnight anywhere in it.
    assert "midnight" not in src.lower()


def test_the_period_is_rolling_not_a_calendar_day():
    """A "day" cap means the last 24 hours. An implementation that clipped at
    local midnight would leave the block in place for most of the day."""
    import inspect
    src = inspect.getsource(ledger._sum_in_window)
    assert "now - seconds" in src


def test_the_ledger_itself_does_not_answer_zero_for_an_unknown_period(
        tmp_path, monkeypatch):
    """0 means "nothing has been spent" to every caller, and that is the most
    dangerous answer available for a period nothing can measure. Enforcement
    resolves the name before asking, so this closes the trap for the NEXT
    caller rather than fixing a live bug. (vitruvio's non-blocking note on
    84422c7.)"""
    monkeypatch.setenv("CODERAI_RUNPOD_LEDGER", str(tmp_path / "ledger.json"))
    ledger.record_spend("m", 9.0, {"pod_id": "p1"})
    assert ledger.spend_in_period("m", "daily") == pytest.approx(9.0)
    assert ledger.global_spend_in_period("24h") == pytest.approx(9.0)
    # Unlimited still means no window, so no figure.
    assert ledger.spend_in_period("m", "unlimited") == 0.0
    assert ledger.global_spend_in_period(None) == 0.0
