"""The guard in _cache_guard.py really stops what it is there to stop."""
import os
import shutil
import threading

import _cache_guard as guard
import pytest


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    repo = root / "hub" / "models--a--b"
    repo.mkdir(parents=True)
    (repo / "m.gguf").write_bytes(b"weights")
    monkeypatch.setattr(guard, "roots", [os.path.realpath(root)])
    yield root
    monkeypatch.undo()
    guard.refused.clear()       # expected here; anywhere else it fails the test


def test_changes_are_refused_and_reads_are_not(cache, tmp_path):
    model = cache / "hub" / "models--a--b" / "m.gguf"
    link = tmp_path / "link"
    link.symlink_to(cache)
    for change in (
            lambda: shutil.rmtree(cache / "hub"),
            lambda: shutil.copy2(model, tmp_path / "copy.gguf"),      # out: fills a disk
            lambda: shutil.copy2(__file__, cache / "x.gguf"),
            lambda: shutil.move(str(model), str(tmp_path / "moved")),
            lambda: os.remove(model),
            lambda: os.rename(model, tmp_path / "renamed"),
            lambda: open(model, "ab"),
            lambda: (link / "through-a-link.gguf").write_bytes(b"x"),
            lambda: (cache / "new").mkdir()):
        guard.refused.clear()
        with pytest.raises(PermissionError):
            change()
        assert guard.refused
    cache.mkdir(exist_ok=True)                   # what get_model_cache_dir does
    assert model.read_bytes() == b"weights"
    assert not (tmp_path / "copy.gguf").exists()


def test_the_startup_migration_cannot_touch_a_guarded_cache(cache, tmp_path, monkeypatch):
    """The real function, on a thread, as main() runs it."""
    import codai.main as main_module
    snap = cache / "hub" / "models--a--b" / "snapshots" / ("0" * 40)
    monkeypatch.setattr(guard, "roots", [])
    snap.mkdir(parents=True)
    (cache / "hub" / "models--a--b" / "refs").mkdir()
    shutil.move(str(cache / "hub" / "models--a--b" / "m.gguf"), str(snap / "m.gguf"))
    monkeypatch.setattr(guard, "roots", [os.path.realpath(cache)])
    out = tmp_path / "gguf"
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(cache / "hub"))
    monkeypatch.setenv("CODERAI_CACHE_DIR", str(out))
    t = threading.Thread(target=main_module._migrate_hf_gguf_to_gguf_cache)
    t.start()
    t.join(30)
    assert guard.refused, "it did try"
    assert (snap / "m.gguf").read_bytes() == b"weights"
    assert not [n for n in os.listdir(out) if n.endswith(".gguf")]


def test_the_users_own_caches_are_protected_whatever_the_environment_says(monkeypatch):
    import pwd
    monkeypatch.setenv("HOME", "/nonexistent")
    monkeypatch.setenv("HF_HOME", "/somewhere/hf")
    home = pwd.getpwuid(os.getuid()).pw_dir
    mine = {os.path.realpath(os.path.join(home, ".cache", "huggingface")),
            os.path.realpath(os.path.join(home, ".cache", "coderai", "models"))}
    monkeypatch.delenv(guard.DISPOSABLE, raising=False)
    assert mine | {"/somewhere/hf"} <= set(guard.real_cache_roots())
    monkeypatch.setenv(guard.DISPOSABLE, "1")
    got = set(guard.real_cache_roots())
    assert mine <= got and "/somewhere/hf" not in got
