"""Every per-model engine setting coderai applies can be edited on the models page.

A model's ``"<engine>"`` block in models.json overrides that engine's install
settings for the one model. The page used to show none of those blocks for the
managed engines (Strata, Magnitude, Maya, ...) and only the RAM tier for
llamAmpere: they were settable only by hand, and a new key (Magnitude's
``drafter``) arrived with no control at all. The page now renders the block from
the backend's own list of what a model may override, so these tests pin that the
list, the page and the save agree.
"""

import json
import pathlib

import pytest

from codai.admin import engine_fields as E

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_every_field_a_backend_applies_is_offered_for_its_engine():
    from codai.backends.llamasrv import _LLAMASRV_FIELDS
    from codai.backends.managed_engine import _FIELDS as MANAGED
    import dataclasses
    for engine, (cls, allowed, _label) in E._engines().items():
        own = {f.name for f in dataclasses.fields(cls)}
        offered = {f["name"] for f in E.fields_for(engine)}
        want = {k for k in allowed if k in own} - set(E.OWN_CONTROLS.get(engine, ()))
        assert offered == want, (engine, sorted(want - offered), sorted(offered - want))
    assert set(_LLAMASRV_FIELDS) and set(MANAGED)


def test_the_magnitude_drafter_and_the_strata_ram_cap_are_on_the_page():
    mag = {f["name"]: f for f in E.fields_for("magnitude")}
    assert mag["drafter"]["default"] == "auto" and "auto" in mag["drafter"]["help"]
    strata = {f["name"]: f for f in E.fields_for("strata")}
    assert strata["ram_cgroup_gb"]["kind"] == "float"
    assert strata["extra_args"]["help"], "every field explains itself"


def test_every_offered_field_says_what_it_does():
    missing = [(e, f["name"]) for e in E.engine_keys() for f in E.fields_for(e) if not f["help"]]
    assert not missing, missing


def test_the_ram_tier_keeps_its_own_control():
    names = {f["name"] for f in E.fields_for("llamampere")}
    assert not names & {"ram_tier", "ram_tier_headroom_mib", "ram_tier_reserve_mib"}


def test_a_save_replaces_the_shown_keys_and_keeps_the_rest():
    prev = {"ram_cgroup_gb": 31, "kv": "q4_0", "hand_written": "kept"}
    out = E.merge_block("strata", prev, {"ram_cgroup_gb": "50", "kv": "", "parallel": "1"})
    assert out == {"ram_cgroup_gb": 50.0, "parallel": 1, "hand_written": "kept"}


def test_a_save_coerces_booleans_and_refuses_nonsense():
    assert E.coerce("bool", "on") is True and E.coerce("bool", "false") is False
    with pytest.raises(ValueError, match="strata.ram_cgroup_gb"):
        E.merge_block("strata", {}, {"ram_cgroup_gb": "lots"})


# ------------------------------------------------------------ the endpoint --

def _admin(monkeypatch, tmp_path, entries):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from codai.admin import routes
    from codai.config import Config, ConfigManager
    cm = ConfigManager(str(tmp_path))
    cm.models_data = {"text_models": list(entries)}
    cm.config = Config()
    monkeypatch.setattr(routes, "config_manager", cm, raising=False)
    import codai.main as cmain
    monkeypatch.setattr(cmain, "apply_model_entry_live", lambda e, t: 0)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.require_admin] = lambda: "admin"
    return cm, TestClient(app)


def test_the_page_reads_the_catalog_and_saves_a_block(monkeypatch, tmp_path):
    p = str(tmp_path / "Flash-Next-00001-of-00002.gguf")
    pathlib.Path(p).write_bytes(b"GGUF")
    cm, client = _admin(monkeypatch, tmp_path, [
        {"path": p, "model_type": "text_models", "backend": "strata", "config_id": "c1",
         "strata": {"ram_cgroup_gb": 31, "custom_label": "x", "hand_written": 1}}])

    cat = client.get("/admin/api/engine-model-fields").json()["engines"]
    assert "drafter" in {f["name"] for f in cat["magnitude"]["fields"]}

    base = {"path": p, "model_type": "text_models", "backend": "strata", "config_id": "c1"}
    r = client.post("/admin/api/model-configure", json={**base, "strata": {
        "ram_cgroup_gb": "50", "extra_args": "--set=--kv-resident=32768"}})
    assert r.status_code == 200, r.text
    blk = cm.models_data["text_models"][0]["strata"]
    assert blk == {"ram_cgroup_gb": 50.0, "extra_args": "--set=--kv-resident=32768",
                   "hand_written": 1}, "custom_label was cleared on the page; the unknown key stays"
    saved = json.loads(pathlib.Path(cm.models_path).read_text())["text_models"][0]["strata"]
    assert saved == blk

    r = client.post("/admin/api/model-configure", json=base)        # a save that sends no block
    assert cm.models_data["text_models"][0]["strata"] == blk, "an unsent block survives"

    r = client.post("/admin/api/model-configure", json={**base, "strata": {"parallel": "two"}})
    assert r.status_code == 400 and "strata.parallel" in r.json()["detail"]


def test_the_models_page_renders_saves_and_fills_the_panel():
    html = (ROOT / "codai" / "admin" / "templates" / "models.html").read_text()
    assert html.count('id="cfg-engfields-row"') == 1 and html.count('id="cfg-engfields"') == 1
    assert "/admin/api/engine-model-fields" in html, "fields come from the backend, not the page"
    assert "Object.assign(data, _collectEngFields());" in html, "not saved"
    assert "_populateEngFields(s);" in html, "not filled from the saved entry"
    assert "_renderEngFields()" in html.split('id="cfg-backend"')[1].split(">")[0], (
        "the panel follows the backend choice")
