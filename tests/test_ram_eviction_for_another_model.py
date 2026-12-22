# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""Host-RAM admission may unload an idle live model for ANOTHER model's load.

Measured 2026-12-22, one engine, a 58 GB server RAM cap:

    Loading 'B': needs ~50.2 GB host RAM ..., budget is 8.2 GB (12.2 GB left
    under the 58 GB server RAM cap, with the fleet holding 45.8 GB, less 4.0 GB
    kept free ...) -- freeing host RAM before deciding
    ... short by 42.0 GB. Refusing the load

The only resident model, A, was idle and held ~43 GiB. It was also the live
model (active_in_vram / current_model_key), and ``_evict_models_for_ram``
never unloads the live model: that protection stops a request loop on one
model from unloading and reloading it. Here a DIFFERENT model was asking, so
the protection bought nothing and cost the load.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codai.models import host_ram as H
from codai.models import manager as M
from codai.models.manager import MultiModelManager


CAP = 58.0
FLOOR = 4.0


@pytest.fixture(autouse=True)
def _no_real_trim(monkeypatch):
    monkeypatch.setattr(M, "_trim_cpu_ram", lambda: None)


def _manager(resident, *, live=None, busy=(), base_gb=2.8, need_gb=50.2):
    """``resident`` is {key: host GB it holds}, least recently used first.

    The fleet reading is base_gb plus whatever is still resident, so an
    eviction is seen by the next reading exactly as on the real host."""
    m = MultiModelManager.__new__(MultiModelManager)
    m.models = {k: object() for k in resident}
    m.model_pools = {}
    m._keep_resident = set()
    m._last_used = {}
    m._active_in_vram = None
    m.current_model_key = None
    for i, k in enumerate(resident):
        m._last_used[k] = float(i + 1)
    if live:
        m._active_in_vram = live
        m.current_model_key = live
    m.config = {}
    sizes = dict(resident)
    state = {"evicted": [], "waited": []}

    m._get_process_ram_gb = lambda: base_gb + sum(sizes[k] for k in m.models)
    m._is_key_busy = lambda k: k in busy
    m._wait_until_idle = lambda k, timeout=None: (state["waited"].append(k), k not in busy)[1]

    def _evict_one(key, reason=""):
        assert key not in busy, f"evicted busy model {key!r}"
        state["evicted"].append(key)
        m.models.pop(key, None)
        m._last_used.pop(key, None)
    m._evict_one = _evict_one

    # Admission surroundings: a declared need for the model being loaded.
    m._ram_admission_enabled = lambda: True
    m._ram_cap_gb = lambda: CAP
    m._ram_admission_floor_gb = lambda: FLOOR
    m._evict_idle_on_ram_enabled = lambda: True
    m._self_sized_verdict = lambda *a, **k: H.Need(need_gb, "declared", "test need")
    m._host_ram_budget = lambda: H.budget(
        kernel_available_gb=60.0, cap_gb=CAP,
        fleet_held_gb=m._get_process_ram_gb(), floor_gb=FLOOR)
    return m, state


# ---------------------------------------------------------------------------
# the reported case, end to end through the admission
# ---------------------------------------------------------------------------

def test_a_different_model_load_unloads_the_idle_live_model(capsys):
    m, state = _manager({"A": 43.0}, live="A")
    assert m.ensure_host_ram_for("B") is None
    assert state["evicted"] == ["A"]
    assert "A" not in m.models
    assert m.active_in_vram is None and m.current_model_key is None
    out = capsys.readouterr().out
    assert "RAM eviction: unloading idle 'A' for the load of 'B'" in out
    assert "load admitted" in out


def test_other_idle_models_go_first_and_the_live_one_only_if_still_short():
    """LRU order among the non-live models, then the live one -- and only as
    far as the target needs."""
    m, state = _manager({"old": 2.0, "A": 43.0}, live="A", need_gb=8.0)
    # cap - floor - need = 46.0; held 47.8 -> evicting 'old' (2 GB) suffices.
    assert m.ensure_host_ram_for("B") is None
    assert state["evicted"] == ["old"]
    assert "A" in m.models

    m, state = _manager({"old": 2.0, "A": 43.0}, live="A")
    assert m.ensure_host_ram_for("B") is None
    assert state["evicted"] == ["old", "A"]


# ---------------------------------------------------------------------------
# what must not change
# ---------------------------------------------------------------------------

def test_without_a_load_the_live_model_is_still_protected():
    """The RAM watcher and the near-cap sweep pass no for_key: a request loop
    on the live model is never churned by them."""
    m, state = _manager({"A": 43.0}, live="A")
    m._evict_models_for_ram(10.0)
    assert state["evicted"] == []
    assert "A" in m.models


def test_the_live_model_is_not_evicted_for_its_own_load():
    """for_key naming the live model itself: same-model churn stays off."""
    m, state = _manager({"A": 43.0}, live="A")
    m._evict_models_for_ram(10.0, for_key="A")
    assert state["evicted"] == []


def test_a_resident_model_asking_again_evicts_nothing():
    """The admission's own same-model guard: A already loaded -> no check."""
    m, state = _manager({"A": 43.0}, live="A")
    assert m.ensure_host_ram_for("A") is None
    assert state["evicted"] == []


def test_a_busy_live_model_is_never_evicted(capsys):
    m, state = _manager({"A": 43.0}, live="A", busy={"A"})
    with pytest.raises(H.HostRamExhausted):
        m.ensure_host_ram_for("B")
    assert state["evicted"] == []
    assert "A" in m.models
    assert "busy" in capsys.readouterr().out


def test_a_busy_live_model_is_skipped_but_other_idle_ones_still_go():
    m, state = _manager({"old": 2.0, "A": 43.0}, live="A", busy={"A"})
    with pytest.raises(H.HostRamExhausted):
        m.ensure_host_ram_for("B")
    assert state["evicted"] == ["old"]


def test_a_load_the_cap_cannot_house_evicts_nothing(capsys):
    """room <= 0: emptying the fleet would still refuse."""
    m, state = _manager({"A": 43.0}, live="A", need_gb=60.0)
    with pytest.raises(H.HostRamExhausted):
        m.ensure_host_ram_for("B")
    assert state["evicted"] == []
    assert "cannot house" in capsys.readouterr().out
