"""A pool re-reads its own entry before it rents, not only when its model loads.

A pod model stays loaded after its last pod is reaped, so the load -- where a
pool picked up its settings -- does not run again: an edit to the entry's
cards, CUDA versions or fallback was ignored by every later rental until the
process restarted (Aruba, 2026-12-15: the narrowed card list was edited, the
next rental was an A40 from the old list).
"""

import codai.api.runpod_worker as rw


class _Pool:
    follow_own_entry = rw.RunpodPodPool.follow_own_entry

    def __init__(self, key, entry, mcfg):
        self.model_key, self.entry, self.mcfg = key, entry, mcfg


OLD = {"id": "beta", "runpod": {"gpu_types": ["NVIDIA A40"], "allow_other_gpus": True}}
NEW = {"id": "beta", "runpod": {"gpu_types": ["NVIDIA RTX PRO 6000 Blackwell Server Edition"],
                                "allow_other_gpus": False}}


def test_an_edited_entry_reaches_the_next_rental(monkeypatch):
    monkeypatch.setattr(rw, "_model_entry", lambda n: dict(NEW) if n == "beta" else {})
    p = _Pool("pool:beta", dict(OLD), rw.parse_model_runpod(OLD["runpod"]))
    assert p.follow_own_entry() is True
    assert p.mcfg.gpu_types == NEW["runpod"]["gpu_types"]
    assert p.mcfg.allow_other_gpus is False
    assert p.follow_own_entry() is False          # unchanged now: nothing to do


def test_another_models_entry_is_never_taken(monkeypatch):
    monkeypatch.setattr(rw, "_model_entry", lambda n: {"id": "someone-else", "runpod": NEW["runpod"]})
    m = rw.parse_model_runpod(OLD["runpod"])
    p = _Pool("pool:beta", dict(OLD), m)
    assert p.follow_own_entry() is False and p.mcfg is m


def test_a_vanished_entry_keeps_the_settings(monkeypatch):
    monkeypatch.setattr(rw, "_model_entry", lambda n: {})
    m = rw.parse_model_runpod(OLD["runpod"])
    p = _Pool("pool:beta", dict(OLD), m)
    assert p.follow_own_entry() is False and p.mcfg is m
