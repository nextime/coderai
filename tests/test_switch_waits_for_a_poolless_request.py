"""A model switch waits for a request on a pool-less model (Strata) instead of
evicting it mid-answer.

zeiss, 2026-12-12: a request for another model on the Strata engine (Qwen4)
would have evicted Flash-Next during a coder1 turn: the switch's eviction asks
_is_key_busy, which did not read the count 0.6.120 keeps for pool-less models.
"""
import threading
import time

from codai.models.manager import SERVING_STALE_S, MultiModelManager


# -- a switch waits for a pool-less model's request -----------------------------

class _M:
    _is_key_busy = MultiModelManager._is_key_busy
    _serving_change = MultiModelManager._serving_change
    _is_serving = MultiModelManager._is_serving
    acquire_model_instance = MultiModelManager.acquire_model_instance
    release_model_instance = MultiModelManager.release_model_instance
    _stamp_served = MultiModelManager._stamp_served

    def __init__(self):
        self.models = {}
        self.model_pools = {}
        self._external_busy = {}
        self._external_busy_lock = threading.Lock()
        self._last_used = {}


KEY = "text:flash-next"


def test_a_request_on_a_poolless_model_makes_it_busy_for_eviction():
    m = _M()
    m.models[KEY] = object()
    assert not m._is_key_busy(KEY)
    idx, _ = m.acquire_model_instance(KEY)
    assert m._is_key_busy(KEY)                               # the switch now waits for it
    m.release_model_instance(KEY, idx)
    assert not m._is_key_busy(KEY)


def test_a_count_that_never_released_stops_blocking_after_the_stale_limit():
    m = _M()
    m.models[KEY] = object()
    m.acquire_model_instance(KEY)
    assert m._is_key_busy(KEY)
    m._serving_at[KEY] = time.monotonic() - SERVING_STALE_S - 1
    assert not m._is_key_busy(KEY)                           # a leak cannot hold a switch for ever
