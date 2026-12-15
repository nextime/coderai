"""A model named as a Hub shard set loads on llama-server, not only on Strata.

An entry can name a split GGUF on the Hub as ``org/repo:PATTERN`` (e.g.
``ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S/*``). The managed engines
fetched every shard the pattern matches; llamasrv/llamAmpere handed the spec to
the generic resolver, which read it as a repo id and fetched nothing -- so a
rented pod answered "llamasrv serves a local GGUF and none resolved" and the
model ran on the cards Strata covers and on no other. Its projector, named the
same way (``org/repo:mmproj-....gguf``), was lost with it.
"""

import os

import pytest

from codai.backends.llamasrv import LlamaSrvBackend, _local_or_fetched
from codai.config import LlamAmpereConfig
from codai.models import cache

SPEC = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S/*"
MMPROJ = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:mmproj-Qwen3.8-Flash-Next-BF16.gguf"


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake Hub snapshot: two shards and a projector; records every fetch."""
    root = tmp_path / "snap"
    (root / "IQ3_S").mkdir(parents=True)
    for n in ("Q-IQ3_S-00002-of-00002.gguf", "Q-IQ3_S-00001-of-00002.gguf"):
        (root / "IQ3_S" / n).write_bytes(b"GGUF")
    (root / "mmproj-Qwen3.8-Flash-Next-BF16.gguf").write_bytes(b"GGUF")
    seen = []
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda repo_id, allow_patterns: seen.append((repo_id, allow_patterns))
                        or str(root))
    # The generic resolver must not be what answers (and must not reach the network).
    monkeypatch.setattr(cache, "load_model", lambda *a, **k: None)
    return root, seen


def test_the_whole_shard_set_is_fetched_and_the_first_shard_served(hub, monkeypatch):
    root, seen = hub
    be = LlamaSrvBackend(LlamAmpereConfig())
    monkeypatch.setattr(be, "_entry_for", lambda n: {"alias": "colloquium", "path": SPEC})
    got = be._resolve_gguf("colloquium")
    assert got == str(root / "IQ3_S" / "Q-IQ3_S-00001-of-00002.gguf")
    assert seen == [("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", ["IQ3_S/*"])]


def test_a_projector_named_with_its_repo_is_fetched(hub):
    root, seen = hub
    assert _local_or_fetched(MMPROJ) == str(root / "mmproj-Qwen3.8-Flash-Next-BF16.gguf")
    assert seen[0][1] == ["mmproj-Qwen3.8-Flash-Next-BF16.gguf"]


def test_urls_and_local_paths_are_not_hub_specs():
    for src in ("https://host/models/x.gguf", "http://host:8080/x.gguf",
                "/AI/guffcache/x.gguf", "~/x.gguf", "./x.gguf", "org/repo", ""):
        assert cache.hub_shards(src) is None


def test_the_managed_engines_use_the_same_downloader():
    from codai.backends import managed_engine as me
    assert me._hub_shards is cache.hub_shards
