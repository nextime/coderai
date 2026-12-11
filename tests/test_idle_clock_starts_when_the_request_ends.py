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
    count = 1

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


# zeiss, 2026-12-11 07:09: the 0.6.119 stamp was not enough. A managed engine
# (Strata) is one object in ``models`` with no instance pool, so its requests
# were never counted as busy: the idle unload took Flash-Next 30 minutes into a
# turn and the engine drain cancelled the answer.

class _Serving(_M):
    acquire_model_instance = MultiModelManager.acquire_model_instance
    _serving_change = MultiModelManager._serving_change
    _is_serving = MultiModelManager._is_serving

    def __init__(self):
        super().__init__()
        self.models = {}


def test_a_request_on_a_poolless_model_blocks_the_idle_unload():
    m = _Serving()
    m.models[KEY] = object()
    m._last_used[KEY] = time.monotonic() - 31 * 60       # began 31 min ago
    idx, obj = m.acquire_model_instance(KEY)
    assert obj is m.models[KEY]
    assert m.unload_idle_models(30 * 60) == []           # still answering
    m.release_model_instance(KEY, idx)
    assert not m._is_serving(KEY)
    assert m.unload_idle_models(30 * 60) == []           # clock restarted at the end


def test_the_request_that_loaded_the_model_holds_it(monkeypatch):
    import codai.api.text as text
    m = _Serving()
    obj = m.models[KEY] = object()
    monkeypatch.setattr(text, "multi_model_manager", m)
    idx = text._hold_loaded(KEY, obj)
    assert idx == 0 and m._is_serving(KEY)
    m.release_model_instance(KEY, idx)
    assert not m._is_serving(KEY)


def test_a_different_object_is_not_held(monkeypatch):
    import codai.api.text as text
    m = _Serving()
    m.models[KEY] = object()
    monkeypatch.setattr(text, "multi_model_manager", m)
    assert text._hold_loaded(KEY, object()) is None
    assert not m._is_serving(KEY)
