"""The idle-unload clock starts when a request ENDS, not when it began.

zeiss, 2026-12-11: coder1's turn on Qwen3.8-Flash-Next ran 25 minutes (a
395K-token prompt read cold, then the answer). ``_last_used`` was stamped when it
began, so six minutes after it answered the model was "untouched for 30 min"
and the idle unload freed it -- and with it the conversation the next turn needed,
making that turn another 23-minute cold read.
"""

import time

from codai.models.manager import MultiModelManager


class _Pool:
    def __init__(self):
        self.released = []

    def release(self, idx):
        self.released.append(idx)


class _M:
    _stamp_served = MultiModelManager._stamp_served
    release_model_instance = MultiModelManager.release_model_instance
    external_busy = MultiModelManager.external_busy
    unload_idle_models = MultiModelManager.unload_idle_models

    def __init__(self):
        import threading
        self._last_used = {}
        self.model_pools = {}
        self._external_busy = {}
        self._external_busy_lock = threading.Lock()
        self._keep_resident = set()
        self.evicted = []

    def _lru_order(self):
        return list(self._last_used)

    def _is_key_busy(self, key):
        return self._external_busy.get(key, 0) > 0

    def _evict_one(self, key, reason=""):
        self.evicted.append(key)
        self._last_used.pop(key, None)


KEY = "text:flash-next"


def test_a_long_external_request_is_not_idle_time():
    m = _M()
    m._last_used[KEY] = time.monotonic() - 25 * 60      # stamped when it began
    with m.external_busy(KEY):
        pass                                             # ... and ended just now
    assert m.unload_idle_models(30 * 60) == []
    assert m.evicted == []


def test_a_long_pooled_request_is_not_idle_time():
    m = _M()
    m.model_pools[KEY] = _Pool()
    m._last_used[KEY] = time.monotonic() - 25 * 60
    m.release_model_instance(KEY, 0)
    assert m.model_pools[KEY].released == [0]
    assert m.unload_idle_models(30 * 60) == []


def test_still_unloaded_after_the_limit_from_the_end():
    m = _M()
    m._last_used[KEY] = time.monotonic() - 40 * 60
    assert m.unload_idle_models(30 * 60) == [KEY]


def test_a_never_stamped_key_stays_unstamped():
    m = _M()
    with m.external_busy(KEY):
        pass
    assert KEY not in m._last_used
