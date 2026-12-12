"""One model, one pool, a different engine per rented card (`engine_by_gpu`).

A model can run faster on one card with one engine and on another card with
another -- a fork compiled for Ampere, a MoE engine that wants a big card, the
stock llama.cpp everywhere else. The pool rents whichever card the market has,
so the engine has to be chosen when the card is: per candidate, not once per
pool. These tests pin that choice, the card skipped when no rule takes it, the
engine a pod keeps through a restart, and a pool without rules behaving as it
always has.
"""
import json
import types

import pytest

from codai.api import runpod_worker as rw
from codai.api.runpod_client import RunpodError


RULES = [
    {"gpus": ["NVIDIA A40", "NVIDIA RTX A6000"], "engine": "coderai-llamampere",
     "entry": {"path": "/models/fork.gguf",
               "llamampere": {"extra_args": "--jinja"}},
     "image": "registry.example/ampere:1"},
    {"gpus": ["NVIDIA L40S"], "engine": "coderai-strata",
     "entry": {"path": "/models/strata-dir", "strata": {}},
     "allowed_cuda_versions": ["13.0"]},
    {"gpus": ["*"], "engine": "coderai-llama",
     "entry": {"path": "/models/plain.gguf"}},
]


def _block(rules=RULES, **extra):
    b = {"gpu_types": ["NVIDIA A40", "NVIDIA RTX A6000", "NVIDIA L40S"],
         "allow_other_gpus": True, "api_key": "tok", "engine": "coderai-llama"}
    if rules is not None:
        b["engine_by_gpu"] = rules
    b.update(extra)
    return b


# --------------------------------------------------------------- parsing --

def test_rules_are_parsed_in_order_with_their_overrides():
    cfg = rw.parse_model_runpod(_block())
    assert [r["engine"] for r in cfg.engine_by_gpu] == [
        "coderai-llamampere", "coderai-strata", "coderai-llama"]
    assert cfg.engine_by_gpu[0]["runpod"] == {"image": "registry.example/ampere:1"}
    assert cfg.engine_by_gpu[1]["runpod"] == {"allowed_cuda_versions": ["13.0"]}
    assert cfg.engine_by_gpu_errors == []


def test_absent_rules_parse_to_nothing():
    cfg = rw.parse_model_runpod(_block(rules=None))
    assert cfg.engine_by_gpu == [] and cfg.engine_by_gpu_errors == []


@pytest.mark.parametrize("bad", ["coderai-llama", {"gpus": ["A40"]}, 42])
def test_a_value_that_is_not_a_list_is_refused_not_crashed_on(bad):
    cfg = rw.parse_model_runpod(_block(rules=bad))
    assert cfg.engine_by_gpu == []
    assert cfg.engine_by_gpu_errors and "must be a list" in cfg.engine_by_gpu_errors[0]


def test_bad_rules_are_dropped_one_by_one_and_said():
    cfg = rw.parse_model_runpod(_block(rules=[
        "A40",                                          # not an object
        {"engine": "coderai-strata"},                   # no cards
        {"gpus": ["A40"], "engine": 7},                 # engine not a string
        {"gpus": ["A40"], "entry": "nope"},             # entry not an object
        {"gpus": ["A40"], "engine": "coderai-llamampere",
         "max_pods": 9, "bogus": 1, "entry": {"runpod": {"x": 1}, "path": "p"}},
    ]))
    assert len(cfg.engine_by_gpu) == 1
    kept = cfg.engine_by_gpu[0]
    assert kept["index"] == 4
    # Pool-level keys never ride on a rule, and entry.runpod is stripped.
    assert "max_pods" not in kept["runpod"] and "bogus" not in kept["runpod"]
    assert "runpod" not in kept["entry"]
    text = "\n".join(cfg.engine_by_gpu_errors)
    assert "engine_by_gpu[0]" in text and "engine_by_gpu[1]" in text
    assert "engine_by_gpu[2]" in text and "engine_by_gpu[3]" in text
    assert "pool-level" in text and "not a runpod setting" in text


# -------------------------------------------------------------- matching --

@pytest.mark.parametrize("names,engine", [
    (("NVIDIA A40", "A40"), "coderai-llamampere"),        # id + display name
    (("A40",), "coderai-llamampere"),                     # display name alone
    (("2x A40",), "coderai-llamampere"),                  # multi-card display
    (("RTX A6000",), "coderai-llamampere"),
    (("nvidia l40s",), "coderai-strata"),                 # case
    (("NVIDIA H100 80GB HBM3", "H100 SXM"), "coderai-llama"),   # "*" fallback
])
def test_cards_match_loosely_first_rule_wins(names, engine):
    cfg = rw.parse_model_runpod(_block())
    assert rw.engine_rule_for_card(cfg, *names)["engine"] == engine


def test_no_rule_and_no_star_means_no_engine():
    cfg = rw.parse_model_runpod(_block(rules=RULES[:2]))
    assert rw.engine_rule_for_card(cfg, "NVIDIA H100 80GB HBM3", "H100 SXM") is None


def test_a_rule_view_replaces_entry_keys_and_overrides_only_its_keys():
    cfg = rw.parse_model_runpod(_block(env={"A": "1"}, ctx=8192))
    rule = dict(cfg.engine_by_gpu[0], runpod={"image": "img", "env": {"B": "2"}})
    m = rw.rule_mcfg(cfg, rule)
    assert m.engine == "coderai-llamampere" and m.image == "img"
    assert m.env == {"A": "1", "B": "2"}
    assert m.ctx == 8192                                   # untouched
    assert m.engine_by_gpu == [] and cfg.engine_by_gpu     # no recursion, no mutation
    e = rw.rule_entry({"path": "/base.gguf", "llamampere": {"ctx": 1},
                       "runpod": _block()}, rule)
    assert e["path"] == "/models/fork.gguf"
    assert e["llamampere"] == {"extra_args": "--jinja"}
    assert e["runpod"]["engine"] == "coderai-llamampere"
    assert "engine_by_gpu" not in e["runpod"]
    assert e["runpod"]["env"] == {"B": "2"}


# --------------------------------------------------------------- launching --

def _cand(gid, display, price=0.5):
    return {"gpu_type_id": gid, "display_name": display, "memory_gb": 48,
            "cloud_type": "SECURE", "price": price, "is_spot": False, "bid": 0.0,
            "gpu_count": 1, "preferred": True}


class FakeClient:
    def __init__(self, full=()):
        self.calls = []
        self.full = set(full)

    def create_pod(self, **kw):
        self.calls.append(kw)
        if kw["gpu_type_id"] in self.full:
            raise RunpodError("There are no longer any instances available")
        return f"pod-{len(self.calls)}"


@pytest.fixture
def pool_for(monkeypatch, tmp_path):
    monkeypatch.setattr(rw, "_pod_registry_path",
                        lambda: str(tmp_path / "runpod-pods.json"))
    monkeypatch.setattr(rw, "_is_unavailable", lambda *a, **k: False)
    monkeypatch.setattr(rw, "_mark_unavailable", lambda *a, **k: None)
    monkeypatch.setattr(rw, "_forget_unavailable", lambda *a, **k: None)
    monkeypatch.setattr(rw, "_account_hint", lambda: None)
    monkeypatch.setattr(rw, "engine_config_for_pod", lambda eng: {})
    import codai.api.pod_tls as pod_tls
    monkeypatch.setattr(pod_tls, "pod_env", lambda name: {"CODERAI_TLS_CERT": "c"})

    def make(block):
        entry = {"id": "m", "path": "/models/base.gguf", "weights_gb": 10,
                 "runpod": block}
        acct = types.SimpleNamespace(
            network_volume_id="", network_volumes={}, global_volume_id="",
            volume_mount_path="", registry_auth_id="", deployment_id="t",
            data_center="", data_centers=[], default_gpu_type="")
        mcfg = rw.parse_model_runpod(block)
        pool = rw.RunpodPodPool("m", acct, mcfg, "m", entry=entry)
        pool._budget_blocks = lambda rate: ""
        return pool
    return make


def test_each_card_is_launched_with_its_own_rules_engine(pool_for):
    pool = pool_for(_block())
    client = FakeClient(full={"NVIDIA A40"})
    ranked = [_cand("NVIDIA A40", "A40"), _cand("NVIDIA L40S", "L40S"),
              _cand("NVIDIA H100 80GB HBM3", "H100 SXM")]
    pod_id, sel, nxt = pool._create_with_fallback(client, ranked)
    # A40 had no capacity, so the L40S was taken -- on ITS engine.
    assert pod_id == "pod-2" and nxt == 2
    a40, l40s = client.calls
    assert a40["image"] == "registry.example/ampere:1"
    seed = json.loads(a40["env"]["CODERAI_SEED_MODELS"])[0]
    # The pod is told the RULE's model: its file, its engine, its engine block.
    assert seed["backend"] == "llamampere" and seed["path"] == "fork.gguf"
    assert seed["llamampere"] == {"extra_args": "--jinja"}
    assert json.loads(l40s["env"]["CODERAI_SEED_MODELS"])[0]["path"] == "strata-dir"
    assert a40["env"]["CODERAI_LLAMAMPERE_ENABLED"] == "1"
    assert "strata" in l40s["image"]
    assert l40s["env"]["CODERAI_STRATA_ENABLED"] == "1"
    assert "CODERAI_LLAMAMPERE_ENABLED" not in l40s["env"]
    assert l40s["allowed_cuda_versions"] == ["13.0"]
    assert a40["allowed_cuda_versions"] == []
    assert sel["_engine"] == "coderai-strata" and sel["_rule"] == 1
    assert sel["_image"] == l40s["image"] and sel["_health_path"] == "/healthz"


def test_the_fallback_card_gets_the_star_rule(pool_for):
    pool = pool_for(_block())
    client = FakeClient()
    pod_id, sel, _ = pool._create_with_fallback(
        client, [_cand("NVIDIA H100 80GB HBM3", "H100 SXM")])
    call = client.calls[0]
    assert call["image"].endswith("-llama:" + rw.CAPABILITY_IMAGE_TAG)
    assert sel["_engine"] == "coderai-llama" and sel["_rule"] == 2


def test_a_card_no_rule_takes_is_skipped_not_rented(pool_for, capsys):
    pool = pool_for(_block(rules=RULES[:2]))
    client = FakeClient()
    ranked = [_cand("NVIDIA H100 80GB HBM3", "H100 SXM"),
              _cand("NVIDIA H100 80GB HBM3", "H100 SXM", price=0.9),
              _cand("NVIDIA A40", "A40")]
    pod_id, sel, _ = pool._create_with_fallback(client, ranked)
    assert [c["gpu_type_id"] for c in client.calls] == ["NVIDIA A40"]
    out = capsys.readouterr().out
    assert out.count("no engine_by_gpu rule matches H100 SXM") == 1   # once


def test_only_unruled_cards_is_a_clear_error(pool_for):
    pool = pool_for(_block(rules=RULES[:2]))
    client = FakeClient()
    with pytest.raises(RunpodError, match="no engine_by_gpu rule takes H100 SXM"):
        pool._create_with_fallback(client, [_cand("NVIDIA H100 80GB HBM3", "H100 SXM")])
    assert client.calls == []


def test_a_rule_that_cannot_be_planned_skips_only_its_cards(pool_for, monkeypatch):
    pool = pool_for(_block())
    real = pool._launch_kit

    def broken(rule, env_base):
        if rule and rule["index"] == 0:
            raise RuntimeError("no image")
        return real(rule, env_base)
    pool._launch_kit = broken
    client = FakeClient()
    pod_id, sel, _ = pool._create_with_fallback(
        client, [_cand("NVIDIA A40", "A40"), _cand("NVIDIA L40S", "L40S")])
    assert [c["gpu_type_id"] for c in client.calls] == ["NVIDIA L40S"]


def test_without_rules_one_plan_serves_every_card(pool_for):
    pool = pool_for(_block(rules=None))
    client = FakeClient(full={"NVIDIA A40"})
    pod_id, sel, _ = pool._create_with_fallback(
        client, [_cand("NVIDIA A40", "A40"), _cand("NVIDIA L40S", "L40S")])
    a40, l40s = client.calls
    assert a40["image"] == l40s["image"] == pool._image
    assert a40["env"] == l40s["env"]
    # The candidate comes back exactly as ranked: nothing per-engine on it.
    assert not any(k.startswith("_") for k in sel)
    assert pool.health_path == "/healthz" and pool._direct is True


# -------------------------------------------- the pod keeps its engine --

def test_the_registry_keeps_the_engine_across_reregistration(monkeypatch, tmp_path):
    path = tmp_path / "runpod-pods.json"
    monkeypatch.setattr(rw, "_pod_registry_path", lambda: str(path))
    rw.register_pod("p1", "m", image="img", gpu="A40", engine="coderai-llamampere")
    # An adoption re-registers without knowing the engine: it must survive.
    rw.register_pod("p1", "m", url="https://h/v1", api_key="k", hourly_usd=0.4)
    assert rw.registry_entry("p1")["engine"] == "coderai-llamampere"


def test_a_pool_without_rules_writes_no_engine_field(monkeypatch, tmp_path):
    path = tmp_path / "runpod-pods.json"
    monkeypatch.setattr(rw, "_pod_registry_path", lambda: str(path))
    rw.register_pod("p1", "m", image="img", gpu="A40")
    assert "engine" not in rw.registry_entry("p1")


def test_adoption_checks_each_pod_against_its_own_cards_image(monkeypatch, tmp_path):
    path = tmp_path / "runpod-pods.json"
    path.write_text(json.dumps({
        "a40": {"pool": "m", "proc": "old", "url": "https://a/v1", "key": "k",
                "image": "img-ampere", "gpu": "A40",
                "engine": "coderai-llamampere"},
        "h100": {"pool": "m", "proc": "old", "url": "https://b/v1", "key": "k",
                 "image": "img-ampere", "gpu": "H100 SXM"},
    }))
    monkeypatch.setattr(rw, "_pod_registry_path", lambda: str(path))
    monkeypatch.setattr(rw, "_is_this_process", lambda info: False)
    probed = []
    monkeypatch.setattr(rw, "_pod_health_ok",
                        lambda url, path="", **k: probed.append((url, path)) or True)
    kits = {"A40": {"image": "img-ampere", "health_path": "/healthz",
                    "engine": "coderai-llamampere"},
            "H100 SXM": {"image": "img-llama", "health_path": "/healthz",
                         "engine": "coderai-llama"}}
    # The A40 pod matches its card's image; the H100 pod runs the A40 image,
    # which is not what its own card would get -- refused.
    pid, url, key, _ = rw.find_shared_pod("m", "/v1/models", "", image="",
                                          exclude={"h100"},
                                          kit_for_gpu=kits.get)
    assert pid == "a40" and probed == [("https://a/v1", "/healthz")]
    pid, *_ = rw.find_shared_pod("m", "/v1/models", "", exclude={"a40"},
                                 kit_for_gpu=kits.get)
    assert pid is None
    # A card no rule takes is never adopted.
    pid, *_ = rw.find_shared_pod("m", "/v1/models", "", exclude={"h100"},
                                 kit_for_gpu=lambda card: None)
    assert pid is None


def test_an_adopted_pod_carries_its_engine(pool_for, monkeypatch, tmp_path):
    pool = pool_for(_block())
    rw.register_pod("p9", "m", url="https://h/v1", api_key="tok", image="x",
                    gpu="A40", engine="coderai-llamampere")
    monkeypatch.setattr(rw, "find_shared_pod",
                        lambda *a, **k: ("p9", "https://h/v1", "tok", 0.4))
    monkeypatch.setattr(pool, "_pod_answers_us", lambda url, key: True)
    monkeypatch.setattr(rw, "_adopted_card",
                        lambda acct, pid: {"gpu": "A40", "gpu_count": 1,
                                           "vram_gb": 48.0})
    assert pool._adopt_shared_pod()
    pod = pool.pods[0]
    assert pod.engine == "coderai-llamampere"
    assert rw.registry_entry("p9")["engine"] == "coderai-llamampere"
    # ...and the pod is re-sent ITS rule's entry, not the pool's default.
    with rw._pools_lock:
        rw._pools["m-test"] = pool
    try:
        e = rw.entry_for_pod("https://h/v1/", {"id": "m", "path": "/models/base.gguf",
                                               "runpod": _block()})
        assert e["path"] == "/models/fork.gguf"
        assert e["runpod"]["engine"] == "coderai-llamampere"
        assert rw.entry_for_pod("https://elsewhere/v1", {"path": "x"}) == {"path": "x"}
    finally:
        with rw._pools_lock:
            rw._pools.pop("m-test", None)


def test_status_reports_each_pods_engine():
    import inspect
    src = inspect.getsource(rw.pods_status)
    assert 'getattr(p, "engine", "")' in src


def test_a_shared_pool_refuses_a_single_model_engine_on_any_card():
    cfg = rw.parse_model_runpod(_block(pool="shared", rules=[
        {"gpus": ["A40"], "engine": "coderai-llamampere"},
        {"gpus": ["*"], "engine": "llamacpp"}]))
    with pytest.raises(RuntimeError, match="llamacpp"):
        rw.shared_pool_key(cfg, "m", "/models/base.gguf")


# ------------------------------------------------ review fixes (each one) --

@pytest.mark.parametrize("rule_card,card", [
    ("NVIDIA L40S", "L4"),
    ("NVIDIA L40S", "NVIDIA L4"),
    ("NVIDIA A40", "NVIDIA RTX A4000"),
    ("A40", "RTX A4000"),
    ("L4", "L40S"),
    ("L4", "NVIDIA L40"),
    ("RTX 6000", "RTX 6000 Ada"),
])
def test_a_rule_never_takes_a_different_card_by_substring(rule_card, card):
    cfg = rw.parse_model_runpod(_block(rules=[
        {"gpus": [rule_card], "engine": "coderai-strata"}]))
    assert rw.engine_rule_for_card(cfg, card) is None


@pytest.mark.parametrize("rule_card,names", [
    ("NVIDIA A40", ("A40",)),
    ("A40", ("NVIDIA A40",)),
    ("nvidia  a40", ("2x A40",)),
    ("NVIDIA L4", ("L4",)),
])
def test_one_card_two_spellings_still_match(rule_card, names):
    cfg = rw.parse_model_runpod(_block(rules=[
        {"gpus": [rule_card], "engine": "coderai-strata"}]))
    assert rw.engine_rule_for_card(cfg, *names) is not None


def test_the_catalogue_joins_an_id_to_its_display_name(monkeypatch):
    from codai.api import runpod_client
    monkeypatch.setattr(runpod_client, "_load_saved_catalog_quiet", lambda: [
        {"id": "NVIDIA RTX 6000 Ada Generation", "display_name": "RTX 6000 Ada"}])
    monkeypatch.setattr(rw, "_CARD_ALIASES", [0.0, {}])
    cfg = rw.parse_model_runpod(_block(rules=[
        {"gpus": ["NVIDIA RTX 6000 Ada Generation"], "engine": "coderai-strata"}]))
    assert rw.engine_rule_for_card(cfg, "RTX 6000 Ada") is not None


def _held(pool, pid, gpu, engine, url="https://h/v1"):
    pool.pods.append(rw.PodHandle(pod_id=pid, url=url, hourly_usd=0.4,
                                  started_at=0.0, gpu=gpu, engine=engine))
    with rw._pools_lock:
        rw._pools["m-test"] = pool


def _drop():
    with rw._pools_lock:
        rw._pools.pop("m-test", None)


def test_a_shared_pools_sibling_keeps_its_own_entry(pool_for):
    pool = pool_for(_block())
    _held(pool, "p1", "A40", "coderai-llamampere")
    try:
        sib = {"id": "other", "path": "/models/other.gguf"}
        assert rw.entry_for_pod("https://h/v1", sib) == sib
        # ...while the pool's own model, and an adapter over its base, do.
        assert rw.entry_for_pod("https://h/v1", {"id": "m"})["path"] == "/models/fork.gguf"
        ad = {"id": "m-lora", "path": "/models/base.gguf",
              "loras": [{"path": "sha256:" + "0" * 64, "name": "x"}]}
        assert rw.entry_for_pod("https://h/v1", ad)["path"] == "/models/fork.gguf"
    finally:
        _drop()


def test_a_rule_without_engine_is_not_swapped_for_another_cards_rule(pool_for):
    pool = pool_for(_block(rules=[
        {"gpus": ["NVIDIA A40"], "engine": "coderai-llama",
         "entry": {"path": "/models/a40.gguf"}},
        {"gpus": ["NVIDIA L4"], "entry": {"path": "/models/l4.gguf"}}]))
    # The pool's engine is coderai-llama, so the L4 rule's effective engine is
    # too -- the pod on the L4 matches its OWN rule.
    _held(pool, "p1", "L4", "coderai-llama")
    try:
        assert rw.entry_for_pod("https://h/v1", {"id": "m"})["path"] == "/models/l4.gguf"
    finally:
        _drop()


def test_a_pod_whose_rule_changed_engine_gets_no_other_cards_rule(pool_for):
    pool = pool_for(_block())
    _held(pool, "p1", "L40S", "coderai-llamampere")   # rule now says strata
    try:
        got = rw.entry_for_pod("https://h/v1", {"id": "m", "path": "/models/base.gguf"})
        assert got["path"] == "/models/base.gguf"     # not the A40 rule's fork
    finally:
        _drop()


def test_cards_skipped_by_the_capacity_cache_are_a_capacity_error(pool_for, monkeypatch):
    pool = pool_for(_block())
    monkeypatch.setattr(rw, "_is_unavailable", lambda *a, **k: True)
    with pytest.raises(RunpodError) as got:
        pool._create_with_fallback(FakeClient(), [_cand("NVIDIA A40", "A40")])
    assert "capacity" in str(got.value)
    assert "given an engine" not in str(got.value)


def test_a_pod_with_no_recorded_card_is_adopted_by_a_star_rule(monkeypatch, tmp_path):
    path = tmp_path / "runpod-pods.json"
    path.write_text(json.dumps({
        "p": {"pool": "m", "proc": "old", "url": "https://a/v1", "key": "k",
              "image": "img-llama"}}))
    monkeypatch.setattr(rw, "_pod_registry_path", lambda: str(path))
    monkeypatch.setattr(rw, "_is_this_process", lambda info: False)
    monkeypatch.setattr(rw, "_pod_health_ok", lambda *a, **k: True)
    monkeypatch.setattr(rw, "_adopted_card", lambda acct, pid: {"gpu": ""})
    star = {"image": "img-llama", "health_path": "/healthz", "engine": "coderai-llama"}
    pid, *_ = rw.find_shared_pod("m", "/v1/models", "",
                                 kit_for_gpu=lambda card: star if card == "" else None)
    assert pid == "p"
    # ...and the account's answer is used when it has one.
    monkeypatch.setattr(rw, "_adopted_card", lambda acct, pid: {"gpu": "H100 SXM"})
    seen = []
    rw.find_shared_pod("m", "/v1/models", "",
                       kit_for_gpu=lambda card: seen.append(card) or star)
    assert seen == ["H100 SXM"]


def _parked(tmp_path, monkeypatch, gpu, engine=""):
    path = tmp_path / "runpod-pods.json"
    info = {"pool": rw.PARKED_POOL, "proc": "x", "url": "", "key": "k",
            "gpu": gpu, "parked": {"from": "m-test"}}
    if engine:
        info["engine"] = engine
    path.write_text(json.dumps({"pp": info}))
    monkeypatch.setattr(rw, "_pod_registry_path", lambda: str(path))
    monkeypatch.setattr(rw, "_recover_pod_url", lambda pid, info: "https://x/v1")
    probed = []
    monkeypatch.setattr(rw, "_pod_health_ok",
                        lambda url, path="", **k: probed.append(path) or True)
    return probed


def test_unpark_refuses_a_card_no_rule_takes(pool_for, monkeypatch, tmp_path):
    pool = pool_for(_block(rules=RULES[:2]))
    with rw._pools_lock:
        rw._pools["m-test"] = pool
    try:
        probed = _parked(tmp_path, monkeypatch, "H100 SXM")
        out = rw.unpark_pod("pp", wait_s=1)
        assert out["adopted"] is False and out["still_parked"] is True
        assert probed == [] and pool.pods == []
    finally:
        _drop()


def test_unpark_probes_and_records_one_consistent_engine(pool_for, monkeypatch, tmp_path):
    pool = pool_for(_block())
    with rw._pools_lock:
        rw._pools["m-test"] = pool
    try:
        probed = _parked(tmp_path, monkeypatch, "L40S", engine="coderai-llamampere")
        out = rw.unpark_pod("pp", wait_s=1)
        # Recorded as llamampere, but the pool's rule for an L40S is strata:
        # neither half is trusted over the other, so it stays parked.
        assert out["adopted"] is False and out["still_parked"] is True
        probed = _parked(tmp_path, monkeypatch, "L40S", engine="coderai-strata")
        out = rw.unpark_pod("pp", wait_s=1)
        assert out["adopted"] is True
        assert probed == ["/healthz"] and pool.pods[0].engine == "coderai-strata"
    finally:
        _drop()


def test_a_handle_has_no_unused_per_pod_probe_field():
    assert "health_path" not in rw.PodHandle.__dataclass_fields__
