"""A model's RAM tier (llamAmpere --moe-ram-mib) is a per-model setting.

The hottest MoE host experts are page-locked in RAM and the rest read with
O_DIRECT, so a MoE whose CPU-side experts exceed its RAM does not thrash the
page cache. It is off unless the model asks, reaches the launch only when the
server build has the flag (an unknown flag makes llama-server exit at once),
and a --moe-ram-mib written by hand in extra_args wins.
"""
import os
import stat

import codai.api.llamasrv_worker as worker
from codai.admin.routes import _apply_ram_tier
from codai.backends.llamasrv import _LLAMASRV_FIELDS
from codai.backends.overrides import apply
from codai.config import LlamAmpereConfig

ALL = set(worker.OPTIONAL_FLAGS)


def _argv(cfg, flags=ALL):
    return worker.build_argv(cfg, "/bin/llama-server", "/m.gguf", 8080, "127.0.0.1", "",
                             ctx=4096, flags=flags)


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def test_off_by_default():
    assert "--moe-ram-mib" not in _argv(LlamAmpereConfig())


def test_auto_and_mib_reach_the_launch():
    assert _flag(_argv(LlamAmpereConfig(ram_tier="auto")), "--moe-ram-mib") == "auto"
    cmd = _argv(LlamAmpereConfig(ram_tier="20480", ram_tier_headroom_mib=2048,
                                 ram_tier_reserve_mib=4096))
    assert _flag(cmd, "--moe-ram-mib") == "20480"
    assert _flag(cmd, "--moe-ram-headroom-mib") == "2048"
    assert _flag(cmd, "--moe-ram-reserve-mib") == "4096"


def test_a_build_without_the_flag_gets_none(capsys):
    for flags in (set(), None):
        assert "--moe-ram-mib" not in _argv(LlamAmpereConfig(ram_tier="auto"), flags)
    assert "no --moe-ram-mib" in capsys.readouterr().out


def test_bad_values_pass_nothing():
    for v in ("off", "0", "-5", "lots"):
        assert "--moe-ram-mib" not in _argv(LlamAmpereConfig(ram_tier=v))


def test_a_hand_written_flag_wins():
    cmd = _argv(LlamAmpereConfig(ram_tier="auto", extra_args="--moe-ram-mib 1024"))
    assert cmd.count("--moe-ram-mib") == 1 and _flag(cmd, "--moe-ram-mib") == "1024"


def test_a_model_block_sets_it():
    cfg = apply(LlamAmpereConfig(), {"ram_tier": "auto", "ram_tier_reserve_mib": 4096},
                _LLAMASRV_FIELDS, "m")
    assert cfg.ram_tier == "auto" and cfg.ram_tier_reserve_mib == 4096


def test_flags_are_read_from_the_binary_help(tmp_path):
    b = tmp_path / "llama-server"
    b.write_text("#!/bin/sh\necho '  --moe-ram-mib N|auto   RAM tier'\n"
                 "echo '  --moe-ram-reserve-mib N'\n")
    b.chmod(b.stat().st_mode | stat.S_IEXEC)
    assert worker.server_flags(str(b)) == {"--moe-ram-mib", "--moe-ram-reserve-mib"}
    assert worker.server_flags(str(tmp_path / "missing")) is None


def test_the_model_page_writes_only_its_keys():
    e = {"llamampere": {"extra_args": "--jinja"}}
    assert _apply_ram_tier(e, {"tier": "auto", "reserve_mib": "4096"}) == ""
    assert e["llamampere"] == {"extra_args": "--jinja", "ram_tier": "auto",
                               "ram_tier_reserve_mib": 4096}
    assert _apply_ram_tier(e, {"tier": "off"}) == ""
    assert e["llamampere"] == {"extra_args": "--jinja"}
    e2 = {"llamampere": {"ram_tier": "auto"}}
    _apply_ram_tier(e2, "off")
    assert "llamampere" not in e2
    assert "MiB" in _apply_ram_tier({}, {"tier": "lots"})
    assert _apply_ram_tier({}, {"tier": "auto", "headroom_mib": -1})
