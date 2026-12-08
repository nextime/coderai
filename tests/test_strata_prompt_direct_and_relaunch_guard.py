"""Strata's file-cache pages and its relaunches, the two things its reserve missed.

zeiss, 2026-12-06..08: every run died at the start of a ~370K-token prompt. The
reserve sized only the page-locked expert copy; the experts outside it were read
through the OS file cache, whose mapped pages outran reclaim. And every relaunch,
sized from the RAM the kill had just freed, pinned more than the run that died
(21.0 -> 25.2 GiB).
"""

import json

import pytest

import codai.api.engines.strata as strata
from codai.api.engines.strata import (RUN_MARK, StrataAdapter, last_resident_gib,
                                      previous_run_died, prompt_direct,
                                      relaunch_keep_gib)
from codai.backends.managed_engine import _FIELDS
from codai.config import StrataConfig


@pytest.fixture(autouse=True)
def _not_a_pod(monkeypatch):
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)


def _log(state, *runs):
    d = state / "state" / "strata" / "launch"
    d.mkdir(parents=True, exist_ok=True)
    text = ""
    for gib in runs:
        text += "[strata] 2026-12-08 07:00:00 engine started: strata --serve\n"
        text += f"FileExpertSource: mapped pinned cache complement ready: resident {gib:.2f} GiB, pinned\n"
    (d / "iq3_s-512k.engine.log").write_text(text)


def _launch(cfg, tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    return StrataAdapter().launch(cfg, tmp_path, model=str(model), host="127.0.0.1",
                                  port=1, key="k", ctx=4096, model_name="m", entry={})


# -- prompt-direct ---------------------------------------------------------

def test_prompt_reads_bypass_the_file_cache_on_a_shared_host(tmp_path):
    assert prompt_direct(StrataConfig(ram_keep_gb="8"))
    assert _launch(StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "d")),
                   tmp_path).env["STRATA_PROMPT_DIRECT"] == "1"


def test_not_where_strata_sizes_alone(tmp_path, monkeypatch):
    assert not prompt_direct(StrataConfig(ram_keep_gb="engine"))
    monkeypatch.setenv("RUNPOD_POD_ID", "pod")
    assert not prompt_direct(StrataConfig())


def test_it_can_be_forced_either_way():
    assert prompt_direct(StrataConfig(ram_keep_gb="engine", prompt_direct="on"))
    assert not prompt_direct(StrataConfig(ram_keep_gb="8", prompt_direct="off"))
    assert "prompt_direct" in _FIELDS
    with pytest.raises(RuntimeError):
        prompt_direct(StrataConfig(prompt_direct="sometimes"))


# -- relaunch guard --------------------------------------------------------

def test_a_launch_is_marked_and_a_stop_clears_it(tmp_path):
    cfg = StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "d"))
    launch = _launch(cfg, tmp_path)
    state = tmp_path / "state" / "m"
    assert previous_run_died(state)           # running, not stopped by coderai
    StrataAdapter().stop_argv(cfg, tmp_path, launch)
    assert not previous_run_died(state)


def test_no_mark_is_no_death(tmp_path):
    assert not previous_run_died(tmp_path)


def test_the_resident_size_is_the_newest_runs(tmp_path):
    _log(tmp_path, 21.04, 25.22)
    assert last_resident_gib(tmp_path) == 25.22


def test_after_a_death_the_copy_is_no_bigger_than_the_dead_runs(tmp_path, monkeypatch):
    _log(tmp_path, 21.04)
    (tmp_path / RUN_MARK).write_text(json.dumps({"stopped": False}))
    monkeypatch.setattr(strata, "_mem_available_gib", lambda: 38.5)
    # Strata pins about avail - keep: 38.5 - 17.46 = 21.04
    assert relaunch_keep_gib(StrataConfig(), tmp_path, 13.0) == 17.46


def test_the_guard_never_lowers_the_reserve(tmp_path, monkeypatch):
    _log(tmp_path, 30.0)
    (tmp_path / RUN_MARK).write_text(json.dumps({"stopped": False}))
    monkeypatch.setattr(strata, "_mem_available_gib", lambda: 38.5)
    assert relaunch_keep_gib(StrataConfig(), tmp_path, 13.0) == 13.0


def test_after_a_clean_stop_strata_sizes_as_usual(tmp_path, monkeypatch):
    _log(tmp_path, 21.04)
    (tmp_path / RUN_MARK).write_text(json.dumps({"stopped": True}))
    monkeypatch.setattr(strata, "_mem_available_gib", lambda: 38.5)
    assert relaunch_keep_gib(StrataConfig(), tmp_path, 13.0) == 13.0


def test_no_guard_where_no_reserve_applies(tmp_path):
    (tmp_path / RUN_MARK).write_text(json.dumps({"stopped": False}))
    assert relaunch_keep_gib(StrataConfig(), tmp_path, None) is None


def test_the_launch_env_carries_the_guarded_figure(tmp_path, monkeypatch):
    state = tmp_path / "state" / "m"
    _log(state, 21.04)
    state.mkdir(parents=True, exist_ok=True)
    (state / RUN_MARK).write_text(json.dumps({"stopped": False}))
    monkeypatch.setattr(strata, "_mem_available_gib", lambda: 38.5)
    env = _launch(StrataConfig(ram_keep_gb="8", data_dir=str(tmp_path / "d")), tmp_path).env
    assert env["STRATA_RAM_KEEP_GIB"] == "17.46"
