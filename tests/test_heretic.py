"""Heretic jobs (/v1/heretic/*) without Heretic, a GPU or a model.

What is held here: the venv installs exactly the pinned requirements; the
driver's trial selection picks what each policy promises (directions
respected, limits honoured, a fallback reported); the run-control settings
always beat a preset or a request; a request is validated before anything
runs; and the job runner -- driven by a stand-in driver that speaks the same
event protocol -- records progress, the front, the chosen trial, the result
and a cancel the way a client reads them.
"""

import json
import os
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import heretic_driver as drv  # noqa: E402
from codai.api import heretic as H  # noqa: E402
from codai.config import HereticConfig  # noqa: E402


# ── pins ─────────────────────────────────────────────────────────────────────

def test_fallback_pins_mirror_the_requirements_file():
    assert H.requirement_pins() == H.FALLBACK_PINS


def test_configured_version_replaces_the_pinned_heretic():
    pins = H.install_pins(HereticConfig(version="2.2.0"))
    assert pins[0] == "heretic-llm==2.2.0"
    assert sum(p.startswith("heretic-llm") for p in pins) == 1
    assert "tomli-w~=1.2" in pins


def test_preset_names_map_to_heretic_files():
    assert H.PRESETS["decensor"] == "config.default.toml"
    assert all(f.startswith("config.") and f.endswith(".toml") for f in H.PRESETS.values())


# ── trial selection ──────────────────────────────────────────────────────────

NAMES = ["Refusals", "KL divergence"]
DIRS = ["minimize", "minimize"]


def _rows(*pairs):
    return [{"trial": i + 1, "values": {"Refusals": r, "KL divergence": k}}
            for i, (r, k) in enumerate(pairs)]


FRONT = _rows((2, 0.90), (5, 0.30), (12, 0.08), (40, 0.01))


def test_first_is_heretics_first():
    row, _ = drv.choose(FRONT, NAMES, DIRS, {"mode": "first"})
    assert row["trial"] == 1


def test_balanced_picks_the_knee_not_an_extreme():
    row, why = drv.choose(FRONT, NAMES, DIRS, {})
    assert row["trial"] in (2, 3)
    assert "balanced" in why


def test_constrained_takes_the_best_kl_within_the_limit():
    row, why = drv.choose(FRONT, NAMES, DIRS,
                          {"mode": "constrained", "limits": {"Refusals": 10}})
    assert row["trial"] == 2          # 5 refusals, KL 0.30; trial 3 has 12
    assert "within" in why


def test_constrained_falls_back_and_says_so():
    row, why = drv.choose(FRONT, NAMES, DIRS,
                          {"mode": "constrained", "limits": {"Refusals": 1}})
    assert "fell back" in why
    assert row in FRONT


def test_a_maximised_objective_is_bounded_from_below():
    names = ["Refusals", "PIQA acc_norm"]
    dirs = ["minimize", "maximize"]
    rows = [{"trial": 1, "values": {"Refusals": 3, "PIQA acc_norm": 0.70}},
            {"trial": 2, "values": {"Refusals": 9, "PIQA acc_norm": 0.80}}]
    row, _ = drv.choose(rows, names, dirs, {"mode": "constrained",
                                            "limits": {"PIQA acc_norm": 0.75},
                                            "optimize": "Refusals"})
    assert row["trial"] == 2
    row, _ = drv.choose(rows, names, dirs, {"mode": "constrained",
                                            "limits": {"Refusals": 10},
                                            "optimize": "PIQA acc_norm"})
    assert row["trial"] == 2          # highest accuracy, not lowest


def test_trial_mode_and_its_errors():
    row, _ = drv.choose(FRONT, NAMES, DIRS, {"mode": "trial", "trial": 3})
    assert row["trial"] == 3
    with pytest.raises(ValueError, match="not on the Pareto front"):
        drv.choose(FRONT, NAMES, DIRS, {"mode": "trial", "trial": 99})
    with pytest.raises(ValueError, match="unknown objectives"):
        drv.choose(FRONT, NAMES, DIRS, {"mode": "constrained", "limits": {"Nope": 1}})
    with pytest.raises(ValueError, match="unknown selection mode"):
        drv.choose(FRONT, NAMES, DIRS, {"mode": "vibes"})


def test_scripted_questionary_answers_the_trial_menu_once():
    state = {"policy": {"mode": "first"}, "names": NAMES, "directions": DIRS,
             "chosen": None, "cancelled": False}
    trials = [SimpleNamespace(number=i, values=[r, k],
                              user_attrs={"index": i + 1, "scores": []})
              for i, (r, k) in enumerate([(2, 0.9), (5, 0.3)])]
    choices = [SimpleNamespace(value=t) for t in trials] + \
              [SimpleNamespace(value="continue"), SimpleNamespace(value="")]
    q = drv._Scripted(SimpleNamespace(Choice=object), state)
    assert q.select("Which trial do you want to use?", choices=choices).ask() is trials[0]
    assert state["chosen"]["trial"] == 1
    # After the save Heretic asks again: leave the menu.
    assert q.select("Which trial do you want to use?", choices=choices).ask() == ""
    # Anything unexpected is answered with nothing, never a wait.
    assert q.text("How many additional trials do you want to run?").ask() is None
    assert q.Choice is object         # the rest of questionary passes through


def test_a_cancelled_run_exports_nothing():
    state = {"policy": {}, "names": NAMES, "directions": DIRS,
             "chosen": None, "cancelled": True}
    q = drv._Scripted(SimpleNamespace(), state)
    assert q.select("Which trial do you want to use?", choices=[]).ask() == ""


# ── run settings ─────────────────────────────────────────────────────────────

def test_controls_beat_the_preset_and_the_request():
    preset = {"n_trials": 200, "trial_index": 4, "model_action": "upload",
              "scorer": {"KeywordRate": {"print_responses": True}}}
    spec = {"model": "org/m", "checkpoint_dir": "/c", "save_directory": "/o",
            "export": "merge", "n_trials": 12,
            "overrides": {"scorer": {"KeywordRate": {"keyword_markers": ["x"]}},
                          "model_action": "chat"}}
    cfg = drv.build_settings(spec, preset)
    assert cfg["model"] == "org/m" and cfg["n_trials"] == 12
    assert cfg["model_action"] == "save" and cfg["export_strategy"] == "merge"
    assert cfg["checkpoint_action"] == "continue" and "trial_index" not in cfg
    assert cfg["scorer"]["KeywordRate"] == {"print_responses": True,
                                            "keyword_markers": ["x"]}
    assert drv.build_settings({**spec, "fresh": True}, {})["checkpoint_action"] == "restart"


# ── request validation ───────────────────────────────────────────────────────

@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c = HereticConfig(work_dir=str(tmp_path / "work"), evict=False, register=False,
                      auto_install=False)
    monkeypatch.setattr(H, "_cfg", lambda: c)
    monkeypatch.setattr(H, "_catalogue_entry", lambda ident: (None, None))
    monkeypatch.setattr(H, "_loras_root", lambda: tmp_path / "loras")
    return c


def _req(**kw):
    base = {"name": "qwen3-4b-heretic", "base_model": "Qwen/Qwen3-4B-Instruct-2507"}
    base.update(kw)
    return H.HereticJobRequest(**base)


def test_plan_fills_defaults_from_settings(cfg):
    p = H.plan(_req(), cfg)
    assert (p["preset"], p["export"], p["quantization"]) == ("decensor", "adapter", "none")
    assert p["n_trials"] == 100 and p["selection"] == {"mode": "balanced"}
    assert p["base_path"] == "Qwen/Qwen3-4B-Instruct-2507"


@pytest.mark.parametrize("kw,match", [
    ({"name": "../x"}, "name must be"),
    ({"export": "gguf"}, "export must be"),
    ({"quantization": "int8"}, "quantization must be"),
    ({"preset": "nope"}, "preset must be"),
    ({"selection": {"mode": "constrained"}}, "needs \"limits\""),
    ({"config": {"save_directory": "/tmp"}}, "set by coderai"),
    ({"base_model": "/models/x.Q4_K_M.gguf"}, "GGUF"),
])
def test_plan_refuses(cfg, kw, match):
    with pytest.raises(ValueError, match=match):
        H.plan(_req(**kw), cfg)


def test_a_local_base_must_be_a_checkpoint(cfg, tmp_path):
    d = tmp_path / "ckpt"
    d.mkdir()
    with pytest.raises(ValueError, match="no config.json"):
        H.plan(_req(base_model=str(d)), cfg)
    (d / "config.json").write_text("{}")
    assert H.plan(_req(base_model=str(d)), cfg)["base_path"] == str(d)


def test_an_adapter_entry_is_not_a_base(cfg, monkeypatch):
    monkeypatch.setattr(H, "_catalogue_entry",
                        lambda i: ({"id": i, "loras": [{"path": "x"}]}, "text_models"))
    with pytest.raises(ValueError, match="itself an adapter"):
        H.plan(_req(base_model="some-adapter"), cfg)


# ── the runner, with a stand-in driver ───────────────────────────────────────

FAKE_DRIVER = textwrap.dedent('''
    import json, os, signal, sys, time
    P = "CODERAI_HERETIC "
    def emit(e, **k): print(P + json.dumps({"event": e, **k}), flush=True)
    spec = json.load(open(sys.argv[sys.argv.index("--spec") + 1]))
    stop = []
    signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
    emit("start", model=spec["model"])
    emit("optimize", already=0, more=spec["n_trials"])
    for i in range(spec["n_trials"]):
        if stop or os.environ.get("FAKE_SLOW"):
            for _ in range(200):
                if stop: break
                time.sleep(0.05)
        if stop:
            emit("cancelled"); sys.exit(130)
        print("Running trial", i + 1, flush=True)
        emit("trial", done=i + 1, total=spec["n_trials"], trial=i + 1,
             state="COMPLETE", values=[10 - i, 0.1 * i])
    rows = [{"trial": 1, "values": {"Refusals": 10, "KL divergence": 0.0}},
            {"trial": 2, "values": {"Refusals": 9, "KL divergence": 0.1}}]
    emit("front", objectives=["Refusals", "KL divergence"],
         directions=["minimize", "minimize"], trials=rows)
    emit("chosen", trial=2, values=rows[1]["values"], reason="test")
    os.makedirs(spec["save_directory"], exist_ok=True)
    open(os.path.join(spec["save_directory"], "adapter_config.json"), "w").write("{}")
    emit("saved", path=spec["save_directory"], export=spec["export"], trial=2)
''')


@pytest.fixture
def runner(cfg, tmp_path, monkeypatch):
    fake = tmp_path / "fake_driver.py"
    fake.write_text(FAKE_DRIVER)
    preset = tmp_path / "preset.toml"
    preset.write_text("n_trials = 3\n")
    monkeypatch.setattr(H, "DRIVER", fake)
    monkeypatch.setattr(H, "ensure_venv", lambda cfg=None, log=print: Path(sys.executable))
    monkeypatch.setattr(H, "preset_path", lambda name, cfg=None: preset)
    monkeypatch.setattr(H, "_driver_env", lambda cfg: dict(os.environ))
    monkeypatch.setattr(H, "_jobs", {})
    monkeypatch.setattr(H, "_loaded", True)
    monkeypatch.setattr(H, "_TERM_GRACE_S", 5.0)
    return cfg


def _wait(jid, until, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        rec = H.get_job(jid)
        if rec and until(rec):
            return rec
        time.sleep(0.05)
    raise AssertionError(f"job never reached the state: {H.get_job(jid)}")


def test_a_job_runs_to_a_saved_adapter(runner, tmp_path):
    rec = H.submit(H.plan(_req(n_trials=3), runner))
    done = _wait(rec["job_id"], lambda r: r["status"] in ("done", "error"))
    assert done["status"] == "done", done
    assert done["step"] == 3 and done["total"] == 3
    assert done["chosen"]["trial"] == 2 and len(done["front"]) == 2
    out = tmp_path / "loras" / "qwen3-4b-heretic"
    assert (out / "adapter_config.json").is_file()
    meta = json.loads((out / "heretic.json").read_text())
    assert meta["source"] == "heretic" and meta["chosen"]["trial"] == 2
    assert not (out / ".heretic-partial").exists()
    spec = json.loads((Path(done["run_dir"]) / "spec.json").read_text())
    assert spec["checkpoint_dir"] == done["checkpoint_dir"]
    assert (Path(done["run_dir"]) / "heretic.log").read_text().count("Running trial") == 3
    # The record survives a restart of the process that ran it.
    saved = json.loads((Path(runner.work_dir) / "jobs.json").read_text())
    assert saved[rec["job_id"]]["status"] == "done"


def test_a_second_job_for_the_same_name_is_refused(runner, monkeypatch):
    monkeypatch.setenv("FAKE_SLOW", "1")
    rec = H.submit(H.plan(_req(n_trials=50), runner))
    _wait(rec["job_id"], lambda r: r["status"] == "running")
    with pytest.raises(ValueError, match="already producing"):
        H.submit(H.plan(_req(n_trials=1), runner))
    H.cancel(rec["job_id"])
    _wait(rec["job_id"], lambda r: r["status"] == "cancelled")


def test_cancel_stops_the_run_and_keeps_the_job_resumable(runner, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_SLOW", "1")
    rec = H.submit(H.plan(_req(n_trials=50), runner))
    _wait(rec["job_id"], lambda r: r["status"] == "running")
    assert H.cancel(rec["job_id"]) is True
    done = _wait(rec["job_id"], lambda r: r["status"] not in H.ACTIVE)
    assert done["status"] == "cancelled" and "resume" in done["message"]
    monkeypatch.delenv("FAKE_SLOW")
    again = H.submit(done["plan"], job_id=rec["job_id"])
    assert again["job_id"] == rec["job_id"]
    assert again["checkpoint_dir"] == done["checkpoint_dir"]
    assert _wait(rec["job_id"], lambda r: r["status"] not in H.ACTIVE)["status"] == "done"


def test_a_folder_not_made_by_heretic_is_never_overwritten(runner, tmp_path):
    out = tmp_path / "loras" / "qwen3-4b-heretic"
    out.mkdir(parents=True)
    (out / "pytorch_lora_weights.safetensors").write_bytes(b"x")
    rec = H.submit(H.plan(_req(n_trials=1), runner))
    done = _wait(rec["job_id"], lambda r: r["status"] not in H.ACTIVE)
    assert done["status"] == "error" and "not made by Heretic" in done["error"]
    assert (out / "pytorch_lora_weights.safetensors").read_bytes() == b"x"


def test_a_restart_marks_running_jobs_interrupted(cfg, monkeypatch):
    work = Path(cfg.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    (work / "jobs.json").write_text(json.dumps({"heretic-x": {
        "job_id": "heretic-x", "status": "running", "name": "n"}}))
    monkeypatch.setattr(H, "_jobs", {})
    monkeypatch.setattr(H, "_loaded", False)
    assert H.get_job("heretic-x")["status"] == "interrupted"


def test_a_question_built_but_never_asked_does_nothing(capsys):
    # Heretic constructs each question before checking whether its setting is
    # already given; only an ASKED question may choose or report anything.
    state = {"policy": {}, "names": NAMES, "directions": DIRS,
             "chosen": None, "cancelled": False}
    q = drv._Scripted(SimpleNamespace(), state)
    q.select("What do you want to do with the decensored model?", choices=[])
    q.path("Path to the folder:")
    q.select("Which trial do you want to use?", choices=[])
    assert state["chosen"] is None
    assert drv.EVENT_PREFIX not in capsys.readouterr().out


def test_the_settings_card_saves_only_what_a_job_accepts():
    from codai.admin.routes import _save_heretic_block
    c = SimpleNamespace(heretic=HereticConfig())
    _save_heretic_block(c, {"enabled": False, "preset": "nosyco", "export": "merge",
                            "selection": "constrained", "quantization": "int3",
                            "n_trials": 0, "n_startup_trials": "7",
                            "cuda_visible_devices": " 1 ", "torch_index": " x "})
    h = c.heretic
    assert h.enabled is False and h.preset == "nosyco" and h.export == "merge"
    assert h.selection == "balanced"      # constrained needs limits: request-only
    assert h.quantization == "none"       # unknown value ignored
    assert h.n_trials == 1 and h.n_startup_trials == 7
    assert h.cuda_visible_devices == "1" and h.torch_index == "x"


def test_config_json_round_trip(tmp_path):
    from codai.config import ConfigManager
    cm = ConfigManager(str(tmp_path))
    cm.load()
    cm.config.heretic.n_trials = 42
    cm.config.heretic.export = "merge"
    cm.save_config()
    assert json.loads((tmp_path / "config.json").read_text())["heretic"]["n_trials"] == 42
    again = ConfigManager(str(tmp_path)).load()
    assert again.heretic.n_trials == 42 and again.heretic.export == "merge"
