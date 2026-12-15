"""A named pool follows edits to the entry of the model that created it.

A shared pool (``runpod.pool``) is shaped by the first model that creates it, and
a later joiner must not redefine it. But the shape was frozen for the creator
too: an edit to its own entry -- the cards it may rent, the CUDA versions, the
fallback -- was ignored until the process restarted. On Aruba a fixed entry
kept renting the cards it no longer allowed, and every failed boot was billed.
"""

import pytest

import codai.api.runpod_worker as rw


@pytest.fixture(autouse=True)
def pools(monkeypatch):
    monkeypatch.setattr(rw, "_ensure_scaler", lambda: None, raising=False)
    monkeypatch.setattr(rw, "_pools", {}, raising=False)
    monkeypatch.setattr(rw, "shared_pool_seed_entries", lambda *a, **k: [], raising=False)

    class _Pool:
        def __init__(self, key, account, mcfg, served, entry):
            self.model_key, self.account = key, account
            self.mcfg, self.served, self.entry = mcfg, served, entry
            self.seed_entries = []

    monkeypatch.setattr(rw, "RunpodPodPool", _Pool, raising=False)


def get(entry, mcfg):
    return rw.get_pod_pool("pool:beta", object(), mcfg, entry["id"],
                           shared=True, entry=entry)


def test_the_creators_edit_takes_effect():
    old, new = object(), object()
    p = get({"id": "colloquium", "enabled": True}, old)
    assert get({"id": "colloquium", "enabled": True, "x": 1}, new) is p
    assert p.mcfg is new
    assert p.entry.get("x") == 1


def test_a_joiner_still_does_not_reshape_the_pool():
    own, other = object(), object()
    p = get({"id": "colloquium"}, own)
    get({"id": "another-model"}, other)
    assert p.mcfg is own
    assert p.entry["id"] == "colloquium"


def test_entries_without_a_name_are_never_the_same_model():
    assert not rw._same_model({}, {})
    assert not rw._same_model(None, {"id": ""})
    assert rw._same_model({"alias": "a"}, {"alias": "a"})
