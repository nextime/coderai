"""A model whose path is a URL is never listed under that URL.

/v1/models goes to every key holder. A pod-served model whose weights come from
a private download URL (a token in the path) was listed under the whole URL, so
the list handed the token to every client. The file name stands for it; the
alias and the file name are still listed.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codai.models.manager import multi_model_manager

SECRET = "https://files.example.test/models/S3CR3T-T0KEN/sub"

CATALOGUE = {
    "text_models": [
        {"id": "beta-a", "alias": "beta-a", "backend": "runpod", "enabled": True,
         "path": f"{SECRET}/Model-A-24GB.gguf"},
        {"id": "beta-b", "backend": "runpod", "enabled": True,
         "path": f"{SECRET}/Model-B.gguf?download=1"},
        {"id": "local", "alias": "local", "enabled": True,
         "path": "/models/Local-Model.gguf"},
    ],
}


@pytest.fixture
def catalogue(monkeypatch):
    from codai.admin import routes as admin_routes

    class _ConfigManager:
        models_data = CATALOGUE
        config = None

    monkeypatch.setattr(admin_routes, "config_manager", _ConfigManager(), raising=False)
    monkeypatch.setattr(multi_model_manager, "_assigned_model_keys", None, raising=False)
    return CATALOGUE


def _ids():
    return {m.id for m in multi_model_manager.list_models(all_engines=True)}


def test_no_listed_id_contains_the_url(catalogue):
    ids = _ids()
    assert not [i for i in ids if "://" in i or "S3CR3T" in i], ids


def test_alias_and_file_name_are_still_listed(catalogue):
    ids = _ids()
    assert {"beta-a", "Model-A-24GB.gguf"} <= ids
    # no alias: the file name (query string dropped) and its stem stand in
    assert {"Model-B.gguf", "Model-B"} <= ids


def test_local_paths_are_listed_as_before(catalogue):
    assert {"local", "/models/Local-Model.gguf", "Local-Model.gguf"} <= _ids()
