"""Models that hold VRAM on more than one card.

The case: an RTX 3090 (CUDA; nvidia / llamampere engines) and an RX 580 (the
radeon engine, embedders). A DeepSeek entry on llamAmpere uses the 3090 plus
an expert cache in the RX 580's VRAM. The rules (codai/frontproxy/multicard.py):

1. loading a multi-card model clears every card it borrows;
2. a request for another model that needs one of its cards evicts it -- unless
   the model's ``evicted_by_cards`` leaves that card out, and then the request
   is refused with 429, Retry-After 900;
3. every single-card model behaves as before.

Everything runs against fakes: no GPU, no engine, no subprocess.
"""

import asyncio
import json
import os
import sys
import threading
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codai.frontproxy.app import FrontProxy
from codai.frontproxy.multicard import (BUSY_MESSAGE, RETRY_AFTER_S, Holder,
                                        parse_cards, plan_admission)
from codai.frontproxy.registry import Engine, EngineRegistry
from codai.frontproxy.reqqueue import FrontQueue
from codai.models.manager import EvictionFailed, MultiModelManager

UUID = "GPU-1111-2222"
DS = "deepseek-rx580"
DS_FILE = "ds.gguf"
QWEN = "qwen"
EMB = "qwen3-embed"


# --------------------------------------------------------------------------- #
#  fakes
# --------------------------------------------------------------------------- #

class _Resp:
    def __init__(self, data, status=200):
        self._d = data
        self.status_code = status

    def json(self):
        return self._d


class _Client:
    """Stands in for the front's engine HTTP client; records internal POSTs."""

    def __init__(self, calls, replies):
        self.calls = calls
        self.replies = replies

    async def post(self, url, json=None, headers=None, timeout=None):
        path = "/" + url.split("/", 3)[3]
        self.calls.append((url.split("/")[2], path, json))
        return _Resp(self.replies.get(path, {"ok": True, "evicted": []}))


def _models_json(tmp_path, ds_extra=None, multicard=True):
    ds = {"id": DS, "alias": DS, "path": DS_FILE, "backend": "llamampere",
          "engine": "llamampere"}
    if multicard:
        ds["uses_cards"] = ["radeon"]
        ds.update(ds_extra or {})
    data = {"text_models": [
        ds,
        {"id": QWEN, "alias": QWEN, "path": "qwen.gguf", "backend": "llamampere",
         "engine": "llamampere"},
    ], "embedding_models": [
        {"id": EMB, "alias": EMB, "path": "emb.gguf", "engine": "radeon"},
    ]}
    p = tmp_path / "models.json"
    p.write_text(json.dumps(data))
    return str(p)


def _front(tmp_path, ds_extra=None, multicard=True, replies=None):
    fp = FrontProxy.__new__(FrontProxy)
    fp.config = types.SimpleNamespace(server=types.SimpleNamespace(), ocr=None)
    fp._models_path = _models_json(tmp_path, ds_extra, multicard)
    fp._pins, fp._pins_mtime = {}, None
    fp._swap_gates = {}
    fp.reqqueue = FrontQueue()
    fp.internal_token = "tok"
    fp._mc_claims, fp._mc_lock, fp._mc_uuids = {}, None, [UUID]
    reg = EngineRegistry()
    lamp = Engine(id=0, gpu=None, port=9001, name="llamampere", backend="nvidia",
                  env={"CODERAI_ENGINE_GPUS": UUID}, capabilities={"llamampere"})
    radeon = Engine(id=1, gpu=None, port=9002, name="radeon", backend="vulkan",
                    env={"CODERAI_ENGINE_GPUS": "amd"}, capabilities={"gguf"})
    for e in (lamp, radeon):
        reg.add(e)
    fp.registry = reg
    calls = []
    client = _Client(calls, replies or {})
    fp._lc = lambda engine, path=None: client
    return fp, lamp, radeon, calls


def _admit(fp, engine, model, path="/v1/chat/completions"):
    return asyncio.run(fp._multicard_admit(engine, model, path, "POST"))


# --------------------------------------------------------------------------- #
#  config parsing
# --------------------------------------------------------------------------- #

def test_cards_parse_from_the_page_string_or_a_list():
    assert parse_cards("radeon, nvidia") == ["radeon", "nvidia"]
    assert parse_cards(["amd", "amd", " "]) == ["amd"]
    assert parse_cards("") == [] and parse_cards(None) == []


# --------------------------------------------------------------------------- #
#  rule 1: loading a multi-card model clears both cards
# --------------------------------------------------------------------------- #

def test_loading_the_multicard_model_evicts_what_the_other_card_holds(tmp_path):
    fp, lamp, radeon, calls = _front(tmp_path, replies={
        "/internal/evict-vram": {"ok": True, "evicted": [EMB]}})
    radeon.loaded_models = {EMB}
    lamp.loaded_models = {QWEN}
    assert _admit(fp, lamp, DS) is None
    # The RX 580 is cleared whole; the 3090 is made room on by its own engine
    # (the model's ensure_vram_for / swap gate), as for any model.
    assert calls == [("127.0.0.1:9002", "/internal/evict-vram",
                      {"needed_gb": 1.0e6, "wait": True})]
    assert radeon.loaded_models == set()
    assert DS in fp._mc_claims          # holds the cards before the engine reports it


def test_a_card_that_could_not_be_cleared_refuses_the_load(tmp_path):
    fp, lamp, radeon, calls = _front(tmp_path, replies={
        "/internal/evict-vram": {"ok": True, "evicted": [], "timed_out": [EMB]}})
    radeon.loaded_models = {EMB}
    reason = _admit(fp, lamp, DS)
    assert reason and "radeon" in reason


def test_an_empty_other_card_needs_nothing(tmp_path):
    fp, lamp, radeon, calls = _front(tmp_path)
    assert _admit(fp, lamp, DS) is None and calls == []


# --------------------------------------------------------------------------- #
#  rule 2: requests on its cards evict it, unless the card is protected
# --------------------------------------------------------------------------- #

def test_an_nvidia_request_evicts_the_multicard_model(tmp_path):
    """evicted_by_cards = nvidia: a Qwen request on the 3090 goes through to its
    engine, which evicts DeepSeek as it evicts any model sharing its card."""
    fp, lamp, radeon, calls = _front(tmp_path, {"evicted_by_cards": ["nvidia"]})
    lamp.loaded_models = {DS}
    assert _admit(fp, lamp, QWEN) is None
    assert calls == []                  # the 3090's own eviction does it


def test_a_request_on_a_borrowed_card_evicts_the_model_through_its_engine(tmp_path):
    """No protection: an embedder needing the RX 580 unloads DeepSeek from the
    llamampere engine first (the radeon engine cannot evict it)."""
    fp, lamp, radeon, calls = _front(tmp_path, replies={
        "/internal/evict-model": {"ok": True, "evicted": [DS]}})
    lamp.loaded_models = {DS}
    assert _admit(fp, radeon, EMB, "/v1/embeddings") is None
    assert calls == [("127.0.0.1:9001", "/internal/evict-model",
                      {"model": DS, "reason": calls[0][2]["reason"]})]
    assert lamp.loaded_models == set()


def test_a_protected_card_refuses_with_429_and_retry_after(tmp_path):
    """evicted_by_cards = nvidia: an embedder request on the RX 580 is refused."""
    fp, lamp, radeon, calls = _front(tmp_path, {"evicted_by_cards": ["nvidia"]})
    lamp.loaded_models = {DS}
    reason = _admit(fp, radeon, EMB, "/v1/embeddings")
    assert reason and DS in reason
    assert calls == []                  # nothing evicted, on either card
    resp = fp._mc_busy_response(reason)
    assert resp.status_code == 429
    assert resp.headers["retry-after"] == str(RETRY_AFTER_S) == "900"
    body = json.loads(resp.body)
    assert body["error"] == BUSY_MESSAGE
    assert "queue busy, retry in 15 minutes" in body["error"]


def test_protection_applies_to_the_models_own_card_too(tmp_path):
    fp, lamp, radeon, calls = _front(tmp_path, {"evicted_by_cards": ["radeon"]})
    lamp.loaded_models = {DS}
    assert _admit(fp, lamp, QWEN)                       # its own card is protected
    assert calls == []
    assert _admit(fp, radeon, EMB, "/v1/embeddings") is None
    assert [c[1] for c in calls] == ["/internal/evict-model"]


def test_a_model_already_loaded_on_the_card_is_served(tmp_path):
    fp, lamp, radeon, calls = _front(tmp_path, {"evicted_by_cards": ["nvidia"]})
    lamp.loaded_models = {DS}
    radeon.loaded_models = {EMB}
    assert _admit(fp, radeon, EMB, "/v1/embeddings") is None and calls == []


def test_a_model_admitted_but_not_yet_reported_holds_its_cards(tmp_path):
    fp, lamp, radeon, calls = _front(tmp_path, {"evicted_by_cards": ["nvidia"]})
    assert _admit(fp, lamp, DS) is None
    assert _admit(fp, radeon, EMB, "/v1/embeddings")      # still loading: 429


def test_a_model_answering_cannot_be_evicted_mid_load(tmp_path):
    """Holding its cards while loading (in flight, not yet loaded): a request
    on a card that may evict it waits for no load -- it is refused."""
    fp, lamp, radeon, calls = _front(tmp_path)
    lamp.enter_request({"model": DS, "kind": "text", "path": "/v1/chat/completions"})
    assert _admit(fp, radeon, EMB, "/v1/embeddings")
    assert calls == []


def test_the_multicard_model_itself_is_never_refused(tmp_path):
    fp, lamp, radeon, calls = _front(tmp_path, {"evicted_by_cards": ["nvidia"]})
    lamp.loaded_models = {DS}
    assert _admit(fp, lamp, DS) is None


# --------------------------------------------------------------------------- #
#  rule 3: single-card models are unchanged
# --------------------------------------------------------------------------- #

def test_without_uses_cards_nothing_changes(tmp_path):
    fp, lamp, radeon, calls = _front(tmp_path, multicard=False)
    lamp.loaded_models = {DS}
    radeon.loaded_models = {EMB}
    assert _admit(fp, lamp, DS) is None
    assert _admit(fp, radeon, "other-embed", "/v1/embeddings") is None
    assert _admit(fp, lamp, QWEN) is None
    assert calls == [] and fp._mc_claims == {}
    assert radeon.loaded_models == {EMB} and lamp.loaded_models == {DS}


def test_non_inference_requests_are_never_touched(tmp_path):
    fp, lamp, radeon, calls = _front(tmp_path, {"evicted_by_cards": ["nvidia"]})
    lamp.loaded_models = {DS}
    assert asyncio.run(fp._multicard_admit(radeon, EMB, "/v1/models", "POST")) is None
    assert asyncio.run(fp._multicard_admit(radeon, EMB, "/v1/embeddings", "GET")) is None


def test_the_plan_is_pure_and_generic():
    """Cards are opaque ids: the same rules for any pair of engines."""
    a, b, c = object(), object(), object()
    h = Holder(key="big", engine=a, own_cards=frozenset({"x"}),
               all_cards=frozenset({"x", "y"}), evictable_by=frozenset({"x"}),
               loaded_key="big")
    p = plan_admission(req_key="small", req_engine=b, req_cards=frozenset({"y"}),
                       req_resident=False, req_multicard=None, holders=[h],
                       engines=[(a, frozenset({"x"}), True), (b, frozenset({"y"}), True)])
    assert p.refuse
    p = plan_admission(req_key="small", req_engine=c, req_cards=frozenset({"z"}),
                       req_resident=False, req_multicard=None, holders=[h],
                       engines=[])
    assert not p.refuse and not p.evict_models      # another card entirely


# --------------------------------------------------------------------------- #
#  the engine side: /internal/evict-model
# --------------------------------------------------------------------------- #

def _bare_manager():
    m = MultiModelManager.__new__(MultiModelManager)
    m.models = {}
    m.model_pools = {}
    m.models_in_vram = set()
    m._last_used = {}
    m._external_busy = {}
    m._external_busy_lock = threading.RLock()
    m._active_in_vram = None
    m.current_model_key = None
    m.config = {}
    return m


def test_the_engine_unloads_the_named_model_after_its_answers():
    m = _bare_manager()
    m.models[DS] = object()
    m.models[QWEN] = object()
    busy = {DS}
    seen, evicted = [], []
    m._is_key_busy = lambda k: k in busy

    def _wait(k, timeout=None):
        seen.append((m.is_leaving(k), timeout))
        busy.discard(k)
        return True
    m._wait_until_idle = _wait

    def _evict_one(k, reason=""):
        evicted.append(k)
        m.models.pop(k, None)
    m._evict_one = _evict_one
    res = m.release_model_for_card(DS, wait_timeout=30)
    assert seen == [(True, 30)] and evicted == [DS]
    assert res["evicted"] == [DS] and res["was_loaded"] and QWEN in m.models


def test_the_engine_reports_a_model_still_serving_and_keeps_it():
    m = _bare_manager()
    m.models[DS] = object()
    m._is_key_busy = lambda k: True
    m._wait_until_idle = lambda k, timeout=None: False
    m._evict_one = lambda k, reason="": (_ for _ in ()).throw(AssertionError("evicted"))
    res = m.release_model_for_card(DS, wait_timeout=1)
    assert res["timed_out"] == [DS] and DS in m.models


def test_the_engine_reports_a_server_that_would_not_die():
    m = _bare_manager()
    m.models[DS] = object()
    m._is_key_busy = lambda k: False

    def _evict_one(k, reason=""):
        raise EvictionFailed("still running")
    m._evict_one = _evict_one
    res = m.release_model_for_card(DS, wait_timeout=1)
    assert res["failed"] == [DS]


def test_an_unknown_model_is_not_loaded():
    m = _bare_manager()
    assert m.release_model_for_card("nope")["was_loaded"] is False


def test_a_single_card_twin_on_the_same_file_does_not_hold_the_cards(tmp_path):
    """Two entries serve one file -- one with the extra card, one without. The
    single-card one loaded (reported under its alias, or the shared path) is
    not the multi-card model, and protects nothing."""
    fp, lamp, radeon, calls = _front(tmp_path, {"evicted_by_cards": ["nvidia"]})
    data = json.loads(open(fp._models_path).read())
    data["text_models"].insert(0, {"id": "ds-plain", "alias": "ds-plain",
                                   "path": DS_FILE, "engine": "llamampere"})
    open(fp._models_path, "w").write(json.dumps(data))
    for loaded in ("ds-plain", DS_FILE):
        lamp.loaded_models = {loaded}
        assert _admit(fp, radeon, EMB, "/v1/embeddings") is None, loaded
    assert calls == []
