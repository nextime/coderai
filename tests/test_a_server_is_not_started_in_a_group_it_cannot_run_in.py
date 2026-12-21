"""A MoE server whose experts are pinned in RAM was started in a memory group
barely larger than them (another program held RAM at launch): it hit the limit
761,365 times, answered nothing for 12 minutes and was OOM-killed. It is refused
now, with numbers, before anything starts."""
import pytest

from codai.api import llamasrv_worker as W
from codai.backends import gguf_mtp
from codai.config import LlamAmpereConfig
from codai.models import engine_cgroup as G, llama_ram as R
from codai.models.host_ram import HostRamExhausted

EXPERTS = int(44.62 * R.GiB)
KEY = "llamampere::/m.gguf"            # what ensure_service passes (resolve_service_key)


@pytest.fixture(autouse=True)
def host(monkeypatch, tmp_path):
    monkeypatch.setattr(gguf_mtp, "layout_split", lambda p: (EXPERTS + R.GiB, EXPERTS, 0) if p == "/m.gguf" else (0, 0, 0))
    monkeypatch.setattr(G, "root", lambda: tmp_path)
    monkeypatch.setattr(G, "coderai_anon_gib", lambda: 2.0)
    made = []
    monkeypatch.setattr(G, "prepare", lambda name, limit, **k: made.append(limit) or tmp_path / name)
    return made


def _free(monkeypatch, avail):
    monkeypatch.setattr(G, "meminfo_gib", lambda f: {"MemTotal": 62.71, "MemAvailable": avail}[f])


def _cfg(**k):
    return LlamAmpereConfig(**{"ram_cgroup": "on", "ram_keep_gb": "8",
                               "extra_args": "-cmoe -lm none --moe-ram-mib off", **k})


def test_the_squeezed_launch_is_refused_and_the_healthy_one_starts(monkeypatch, host):
    _free(monkeypatch, 51.85)                    # -> a 49.85 GiB group
    with pytest.raises(HostRamExhausted) as e:
        W._memory_group(_cfg(), KEY)
    assert "experts loaded into RAM" in str(e.value) and "49.85 GiB" in str(e.value)
    assert host == []
    _free(monkeypatch, 55.5)                     # -> 52.71 GiB
    assert W._memory_group(_cfg(), KEY)[0] is not None


def test_settings_decide_what_is_judged(monkeypatch, host):
    _free(monkeypatch, 40)
    for cfg in (_cfg(extra_args="-cmoe"),                  # mapped: reclaimable
                _cfg(extra_args="-lm none"),               # experts on the GPU
                _cfg(ram_cgroup_gb=40),                    # fixed by the admin
                _cfg(ram_cgroup_min_gb=30)):               # own minimum, met
        assert W._memory_group(cfg, KEY)[0] is not None
    with pytest.raises(HostRamExhausted, match="46592 MiB RAM tier"):
        W._memory_group(_cfg(extra_args="-cmoe", ram_tier="46592"), KEY)


@pytest.mark.parametrize("args,tier,want", [
    ("-cmoe --no-mmap", "off", EXPERTS), ("--cpu-moe --load-mode=mlock", "off", EXPERTS),
    ("-cmoe -lm mmap", "off", 0), ("-cmoe -lm none", "auto", 0),
    ("-cmoe -lm none --moe-ram-mib 1024", "off", 1024 * 1048576), ("", "2048", 2048 * 1048576)])
def test_what_a_launch_pins(args, tier, want):
    assert R.pinned_host_bytes("/m.gguf", args, tier)[0] == want


def test_the_minimum_is_a_per_model_setting():
    from codai.backends.llamasrv import _LLAMASRV_FIELDS
    assert "ram_cgroup_min_gb" in _LLAMASRV_FIELDS
