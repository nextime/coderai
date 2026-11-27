"""Deleting one HF cache entry must never delete another that shares its commit.

`models--meituan-longcat--LongCat-Video.on-sdc1` (a copy renamed aside) and the
live `models--meituan-longcat--LongCat-Video` (a symlink to the NVMe copy) hold
the same download, so every commit hash is the same. Deleting the copy through
the hub's delete_revisions() -- which matches hashes across the whole cache --
removed the live entry instead (2026-11-27).
"""
import os
from pathlib import Path

import pytest

from codai.admin import routes


def _repo(root: Path, name: str, commit="abc123def456" * 3 + "abcd"):
    d = root / f"models--{name}"
    (d / "refs").mkdir(parents=True)
    (d / "refs" / "main").write_text(commit)
    blobs = d / "blobs"; blobs.mkdir()
    (blobs / "deadbeef").write_bytes(b"x" * 4096)
    snap = d / "snapshots" / commit; snap.mkdir(parents=True)
    (snap / "config.json").symlink_to("../../blobs/deadbeef")
    return d


@pytest.fixture
def cache(tmp_path, monkeypatch):
    hub = tmp_path / "hub"; hub.mkdir()
    fast = tmp_path / "nvme"; fast.mkdir()
    live_real = _repo(fast, "meituan-longcat--LongCat-Video")
    (hub / "models--meituan-longcat--LongCat-Video").symlink_to(live_real)
    copy = _repo(hub, "meituan-longcat--LongCat-Video.on-sdc1")
    monkeypatch.setattr("codai.models.cache.get_all_cache_dirs", lambda: {"huggingface": str(hub)})
    monkeypatch.setattr(routes, "config_manager", None)
    monkeypatch.setattr("codai.models.weight_stores.purge_external_weights", lambda *a, **k: (0, []))
    return hub, live_real, copy


def test_deleting_the_renamed_copy_leaves_the_live_entry(cache):
    hub, live_real, copy = cache
    out = routes._do_delete_model("meituan-longcat/LongCat-Video.on-sdc1", "hf")
    assert out["success"] and out["freed_bytes"] > 0
    assert not copy.exists()
    live = hub / "models--meituan-longcat--LongCat-Video"
    assert os.path.islink(live) and (live / "snapshots").is_dir()
    assert live_real.is_dir()


def test_deleting_a_symlinked_entry_frees_its_target(cache):
    hub, live_real, copy = cache
    out = routes._do_delete_model("meituan-longcat/LongCat-Video", "hf")
    assert out["success"] and out["freed_bytes"] > 0
    assert not os.path.lexists(hub / "models--meituan-longcat--LongCat-Video")
    assert not live_real.exists()                  # the space is actually freed
    assert copy.is_dir()                           # and the twin is untouched
