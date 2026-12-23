"""Start-up moves GGUFs from the HuggingFace cache to the GGUF cache and deletes
the repos it emptied. It took any file with the right name for a finished copy, so
a copy cut short by a restart got the good original deleted. Whatever happens, one
complete copy of every model must be left."""
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from codai import gguf_migration as G

ROOT = str(Path(__file__).resolve().parents[1])
A, B = b"A" * 4000 + b"end-a", b"B" * 4000 + b"end-b"      # same size, as quants are


class Caches:
    def __init__(self, tmp):
        self.tmp, self.hub, self.gguf = tmp, tmp / "hf" / "hub", tmp / "gguf"
        self.hub.mkdir(parents=True), self.gguf.mkdir()
        self.config, self.models = tmp / "config.json", tmp / "models.json"
        self.config.write_text("{}")
        self.models.write_text('{"text_models": []}')

    def repo(self, repo_id, files, rev="1" * 40):
        d = self.hub / ("models--" + repo_id.replace("/", "--"))
        (d / "blobs").mkdir(parents=True, exist_ok=True)
        (d / "refs").mkdir(exist_ok=True)
        (d / "refs" / "main").write_text(rev)
        for name, data in files.items():
            blob = d / "blobs" / f"{abs(hash((repo_id, name, data))):x}"
            blob.write_bytes(data)
            link = d / "snapshots" / rev / name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(os.path.relpath(blob, link.parent))
        return d

    def run(self):
        G.migrate(str(self.hub), str(self.gguf), [self.config, self.models])

    def left_over(self):
        return [n for n in os.listdir(self.gguf) if n.endswith(G._TMP_SUFFIX)]


@pytest.fixture
def c(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "SPACE_MARGIN", 0)
    return Caches(tmp_path)


def test_a_repo_of_only_ggufs_is_moved(c):
    d = c.repo("o/a", {"m.gguf": A, "sub/n.gguf": B, "README.md": b"x",
                       ".gitattributes": b"y"})
    c.run()
    assert (c.gguf / "m.gguf").read_bytes() == A and (c.gguf / "n.gguf").read_bytes() == B
    assert not d.exists() and not c.left_over()


def test_a_repo_with_anything_else_is_copied_and_kept(c):
    d = c.repo("o/a", {"m.gguf": A, "vae.safetensors": b"v"})
    c.run()
    assert (c.gguf / "m.gguf").read_bytes() == A and (d / "blobs").is_dir()


def test_a_truncated_copy_is_made_again(c):
    d = c.repo("o/a", {"m.gguf": A})
    (c.gguf / "m.gguf").write_bytes(A[:100])
    c.run()
    assert (c.gguf / "m.gguf").read_bytes() == A and not d.exists()


@pytest.mark.parametrize("there", [B, B[:100], A + b"more"])
def test_another_model_of_that_name_is_neither_replaced_nor_believed(c, there):
    """Same size, smaller, larger: all of them somebody else's file."""
    d = c.repo("o/a", {"mmproj-F16.gguf": A})
    (c.gguf / "mmproj-F16.gguf").write_bytes(there)
    c.run()
    assert (c.gguf / "mmproj-F16.gguf").read_bytes() == there
    assert (d / "snapshots" / ("1" * 40) / "mmproj-F16.gguf").read_bytes() == A


@pytest.mark.parametrize("two_repos", [True, False])
def test_two_files_that_share_a_name_both_stay(c, two_repos):
    if two_repos:
        ds = [c.repo("o/a", {"m.gguf": A}), c.repo("o/b", {"m.gguf": B})]
    else:
        ds = [c.repo("o/a", {"dev/m.gguf": A, "distilled/m.gguf": B})]
    c.run()
    assert not (c.gguf / "m.gguf").exists()
    left = {f.read_bytes() for d in ds for f in d.glob("snapshots/*/**/*.gguf")}
    assert left == {A, B}


def test_an_older_revision_that_was_not_copied_keeps_the_repo(c):
    d = c.repo("o/a", {"old.gguf": A}, rev="0" * 40)
    os.utime(next((d / "blobs").iterdir()), (1, 1))
    c.repo("o/a", {"new.gguf": B})
    c.run()
    assert (c.gguf / "new.gguf").read_bytes() == B and not (c.gguf / "old.gguf").exists()
    assert (d / "snapshots" / ("0" * 40) / "old.gguf").read_bytes() == A


def test_too_little_space_skips_with_one_line(c, monkeypatch, capsys):
    d = c.repo("o/a", {"m.gguf": A})
    monkeypatch.setattr(G, "SPACE_MARGIN", 1 << 60)
    c.run()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and "free" in lines[0]
    assert d.is_dir() and not (c.gguf / "m.gguf").exists()


@pytest.mark.parametrize("how", ["path", "argument", "link", "id", "elsewhere"])
def test_a_repo_the_configuration_uses_is_never_deleted(c, how):
    d = c.repo("o/a", {"m.gguf": A})
    snap = d / "snapshots" / ("1" * 40) / "m.gguf"
    (c.tmp / "alias").symlink_to(snap)
    entry = {"path": {"path": str(snap), "argument": "/x/y.gguf", "id": "o/a",
                      "link": str(c.tmp / "alias"), "elsewhere": "/x/y.gguf"}[how]}
    if how == "argument":
        entry["extra_args"] = f"--jinja -md {snap} -ngl 9"
    if how == "elsewhere":
        c.config.write_text(json.dumps({"vision": {"mmproj": str(snap)}}))
    c.models.write_text(json.dumps({"text_models": [entry]}))
    c.run()
    assert snap.read_bytes() == A and (c.gguf / "m.gguf").read_bytes() == A


@pytest.mark.parametrize("config", ["broken", "missing"])
def test_a_configuration_that_cannot_be_read_deletes_nothing(c, config):
    d = c.repo("o/a", {"m.gguf": A})
    if config == "broken":
        c.models.write_text("{")
    else:
        c.models.unlink(), c.config.unlink()
    c.run()
    assert d.is_dir()


def test_a_download_in_progress_keeps_the_repo(c):
    d = c.repo("o/a", {"m.gguf": A})
    (d / "blobs" / "abc.incomplete").write_bytes(b"half")
    c.run()
    assert d.is_dir()


def test_a_repo_that_changes_while_it_is_compared_is_kept(c, monkeypatch):
    d = c.repo("o/a", {"m.gguf": A})
    real = G._starts_with_all_of

    def compare(whole, part):
        c.repo("o/a", {"late.gguf": B})
        return real(whole, part)
    monkeypatch.setattr(G, "_starts_with_all_of", compare)
    c.run()
    assert (d / "snapshots" / ("1" * 40) / "late.gguf").read_bytes() == B


def test_the_only_copy_is_not_a_link_into_the_repo(c):
    d = c.repo("o/a", {"m.gguf": A})
    (c.gguf / "m.gguf").symlink_to(d / "snapshots" / ("1" * 40) / "m.gguf")
    c.run()
    assert (c.gguf / "m.gguf").read_bytes() == A


#: A process that migrates, and stops half way through every copy for `hold` s.
_SLOW = """
    import sys, time, shutil
    sys.path.insert(0, {root!r})
    from codai import gguf_migration as G
    G.SPACE_MARGIN = 0
    def slow(src, dst):
        data = open(src, "rb").read()
        with open(dst, "wb") as fh:
            fh.write(data[:1000]); fh.flush()
            print("half", flush=True)
            time.sleep({hold})
            fh.write(data[1000:])
    G.shutil.copyfile = slow
    G.migrate({hub!r}, {gguf!r}, {cfg!r})
"""


def _slow(c, hold):
    p = subprocess.Popen([sys.executable, "-c", textwrap.dedent(_SLOW).format(
        root=ROOT, hold=hold, hub=str(c.hub), gguf=str(c.gguf),
        cfg=[str(c.config), str(c.models)])], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "half"
    return p


def test_a_copy_killed_half_way_is_never_taken_for_the_model(c):
    d = c.repo("o/a", {"m.gguf": A})
    p = _slow(c, 60)
    p.send_signal(signal.SIGKILL)
    p.wait(10)
    assert not (c.gguf / "m.gguf").exists() and c.left_over() and d.is_dir()
    c.run()                                                 # the next start
    assert (c.gguf / "m.gguf").read_bytes() == A
    assert not c.left_over() and not d.exists()


def test_a_second_process_leaves_the_first_one_alone(c):
    d = c.repo("o/a", {"m.gguf": A})
    p = _slow(c, 2)
    t0 = time.monotonic()
    c.run()
    assert time.monotonic() - t0 < 1.5, "it does not queue up behind a long copy"
    assert c.left_over() and d.is_dir() and not (c.gguf / "m.gguf").exists()
    assert p.wait(20) == 0
    assert (c.gguf / "m.gguf").read_bytes() == A
    assert not c.left_over() and not d.exists()


def test_main_gives_it_the_configuration(c, monkeypatch):
    import codai.main as M
    from codai.config import ConfigManager
    d = c.repo("o/a", {"m.gguf": A})
    c.models.write_text(json.dumps({"text_models": [{"path": "o/a"}]}))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(c.hub))
    monkeypatch.setenv("CODERAI_CACHE_DIR", str(c.gguf))
    M._migrate_hf_gguf_to_gguf_cache(ConfigManager(str(c.tmp)))
    assert d.is_dir() and (c.gguf / "m.gguf").read_bytes() == A
    c.models.write_text("{}")
    M._migrate_hf_gguf_to_gguf_cache(ConfigManager(str(c.tmp)))
    assert not d.exists() and (c.gguf / "m.gguf").read_bytes() == A
