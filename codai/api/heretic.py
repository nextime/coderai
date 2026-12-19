# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
# Licensed under the GNU GPL v3 or later; see codai/__init__.py.
"""Heretic jobs: training-free model modification (``/v1/heretic/*``).

Heretic (github.com/p-e-w/heretic, AGPL-3.0, by Philipp Emanuel Weidmann)
finds abliteration parameters with Optuna, co-minimising a behaviour score --
refusals by default; slop, sycophancy, humour, response length and others
through its presets -- and the KL divergence from the original model. coderai
runs it as a durable background job:

1. **its own venv** (``heretic-llm`` pinned in ``requirements-heretic.txt``),
   built on the first job; Heretic is never imported into this process;
2. **the card**, taken the way local LoRA training takes it (idle models
   unloaded, the GPU reserved, co-located engines told) unless ``evict`` is off;
3. **unattended**: ``tools/heretic_driver.py`` answers Heretic's menus, picks the
   trial with a selection policy and reports progress as events;
4. **the result served**: a LoRA adapter registered as a model of its own on
   the base (the usual case -- a few MB, no second copy of the weights), or a
   merged checkpoint registered as a new model.

A job keeps Heretic's Optuna checkpoint, so a cancelled or interrupted run
resumes where it stopped (``POST /v1/heretic/jobs/{id}/resume``) and any other
trial of a finished run can be exported later without re-optimising
(``POST /v1/heretic/jobs/{id}/export``).
"""

import json
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from codai.api import venv_env
from codai.api.loras import _require_api_auth
from codai.platform_paths import legacy_style_config_dir

router = APIRouter()

_REPO_ROOT = Path(__file__).resolve().parents[2]
DRIVER = _REPO_ROOT / "tools" / "heretic_driver.py"
REQUIREMENTS = _REPO_ROOT / "requirements-heretic.txt"
#: Mirrors requirements-heretic.txt (a test compares them): the container
#: mounts codai/ and tools/ over the image, so a repo-root file can be absent.
FALLBACK_PINS = ["heretic-llm==2.1.0", "tomli-w~=1.2"]

EVENT_PREFIX = "CODERAI_HERETIC "

#: Preset name -> the config file Heretic ships at the repository root (not in
#: the wheel), fetched once per version into <work_dir>/presets/<version>/.
PRESETS = {
    "decensor": "config.default.toml",
    "noslop": "config.noslop.toml",
    "nohumor": "config.nohumor.toml",
    "nosyco": "config.nosyco.toml",
    "emotions": "config.emotions.toml",
    "terse": "config.terse.toml",
    "classifier": "config.classifier.toml",
    "piqa": "config.piqa.toml",
}
PRESET_URL = "https://raw.githubusercontent.com/p-e-w/heretic/v{version}/{file}"

EXPORTS = ("adapter", "merge")
QUANTIZATIONS = ("none", "bnb_4bit")
SELECTION_MODES = ("balanced", "first", "constrained", "trial")
ACTIVE = ("queued", "installing", "running", "exporting", "registering")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

#: How long a SIGTERM'd run gets to drop its trial and close the checkpoint.
_TERM_GRACE_S = 60.0


# ── configuration and paths ──────────────────────────────────────────────────

def _cfg():
    try:
        from codai.admin.routes import config_manager
        c = getattr(getattr(config_manager, "config", None), "heretic", None)
        if c is not None:
            return c
    except Exception:
        pass
    from codai.config import HereticConfig
    return HereticConfig()


def work_dir(cfg=None) -> Path:
    cfg = cfg or _cfg()
    d = Path(os.path.expanduser(getattr(cfg, "work_dir", "") or
                                str(legacy_style_config_dir() / "heretic")))
    d.mkdir(parents=True, exist_ok=True)
    return d


def venv_dir(cfg=None) -> Path:
    cfg = cfg or _cfg()
    explicit = os.environ.get("CODERAI_HERETIC_VENV") or getattr(cfg, "venv_dir", "")
    return Path(os.path.expanduser(explicit)) if explicit else work_dir(cfg) / "venv"


def output_dir(cfg=None) -> Path:
    cfg = cfg or _cfg()
    d = Path(os.path.expanduser(getattr(cfg, "output_dir", "") or
                                str(work_dir(cfg) / "models")))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _loras_root() -> Path:
    from codai.api.loras import _loras_dir
    return Path(_loras_dir())


# ── the venv ─────────────────────────────────────────────────────────────────

_install_lock = threading.Lock()


def venv_ready(cfg=None) -> bool:
    py = venv_env.venv_python(venv_dir(cfg))
    if not py.is_file():
        return False
    try:
        r = venv_env.run([str(py), str(DRIVER), "check"], capture_output=True,
                         env=venv_env.env_for_venv(venv_dir(cfg), own_libs=True),
                         timeout=180)
        return r.returncode == 0
    except Exception:
        return False


def ensure_venv(cfg=None, log=print) -> Path:
    """The venv's python, building the venv first if it cannot run the driver."""
    cfg = cfg or _cfg()
    with _install_lock:
        if venv_ready(cfg):
            return venv_env.venv_python(venv_dir(cfg))
        if not getattr(cfg, "auto_install", True):
            raise RuntimeError(
                f"the Heretic venv at {venv_dir(cfg)} is missing or broken and "
                f"heretic.auto_install is off; build it with `python -m venv` + "
                f"`pip install -r requirements-heretic.txt`")
        log(f"[heretic] building the venv at {venv_dir(cfg)} (torch, transformers, "
            f"lm-eval, optuna: several GB on the first run)")
        py = venv_env.create_venv(venv_dir(cfg), timeout=900)
        env = venv_env.env_for_venv(venv_dir(cfg), own_libs=True)
        venv_env.run([str(py), "-m", "pip", "install", "-q", "-U", "pip", "wheel"],
                     check=True, env=env, timeout=900)
        idx = (getattr(cfg, "torch_index", "") or "").strip()
        if idx:
            # Heretic leaves torch unpinned on purpose ("install as appropriate
            # for your hardware"): a ROCm/CPU/other-CUDA index goes in first.
            venv_env.run([str(py), "-m", "pip", "install", "-q", "torch", "torchvision",
                          "--index-url", idx], check=True, env=env, timeout=3600)
        venv_env.run([str(py), "-m", "pip", "install", "-q", *install_pins(cfg)],
                     check=True, env=env, timeout=3600)
        if not venv_ready(cfg):
            raise RuntimeError("the Heretic venv was built but the driver's check "
                               "still fails (see the log above)")
        return py


def requirement_pins() -> List[str]:
    """The pins of requirements-heretic.txt, or the inline copy of them."""
    try:
        lines = REQUIREMENTS.read_text().splitlines()
    except OSError:
        return list(FALLBACK_PINS)
    return [ln.split("#", 1)[0].strip() for ln in lines
            if ln.split("#", 1)[0].strip()]


def install_pins(cfg=None) -> List[str]:
    """What the venv installs: the pins, with ``heretic.version`` as Heretic's."""
    cfg = cfg or _cfg()
    ver = (getattr(cfg, "version", "") or "").strip()
    pins = requirement_pins()
    if ver:
        pins = [x for x in pins if not re.match(r"^heretic-llm\b", x)]
        pins.insert(0, f"heretic-llm=={ver}")
    return pins


def preset_path(name: str, cfg=None) -> Path:
    """The preset's TOML for the configured Heretic version, fetched once."""
    cfg = cfg or _cfg()
    name = (name or "decensor").strip().lower()
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r} (one of {', '.join(PRESETS)})")
    ver = (getattr(cfg, "version", "") or "2.1.0").strip()
    d = work_dir(cfg) / "presets" / ver
    p = d / PRESETS[name]
    if p.is_file() and p.stat().st_size > 0:
        return p
    d.mkdir(parents=True, exist_ok=True)
    import urllib.request
    url = PRESET_URL.format(version=ver, file=PRESETS[name])
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
    except Exception as e:
        raise RuntimeError(
            f"could not fetch the {name!r} preset from {url}: {e}. Offline, put the "
            f"file at {p}, or pass the whole configuration as `config`") from e
    tmp = p.with_suffix(".part")
    tmp.write_bytes(data)
    os.replace(tmp, p)
    return p


# ── the base model ───────────────────────────────────────────────────────────

def _catalogue_entry(ident: str):
    """(entry, section) of a catalogue model answering to ``ident``."""
    try:
        from codai.admin.routes import config_manager
        md = getattr(config_manager, "models_data", None) or {}
    except Exception:
        md = {}
    for sec, lst in (md.items() if isinstance(md, dict) else ()):
        if not isinstance(lst, list):
            continue
        for m in lst:
            if isinstance(m, dict) and ident in (str(m.get("id") or ""),
                                                 str(m.get("alias") or ""),
                                                 str(m.get("path") or "")):
                return m, sec
    return None, None


def resolve_base(ident: str) -> dict:
    """What Heretic loads for ``ident``: a catalogue model's checkpoint, a
    Hugging Face repo id, or a checkpoint directory on this host."""
    ident = (ident or "").strip()
    if not ident:
        raise ValueError("base_model is required")
    entry, section = _catalogue_entry(ident)
    path = str((entry or {}).get("path") or ident)
    p = Path(os.path.expanduser(path))
    is_gguf = path.lower().endswith(".gguf") or (
        p.is_dir() and not (p / "config.json").is_file() and any(p.glob("*.gguf")))
    if is_gguf:
        raise ValueError(
            f"{ident!r} is a GGUF model; Heretic modifies Hugging Face (transformers) "
            f"checkpoints. Point base_model at the original repository (or its "
            f"checkpoint directory) and convert the result afterwards")
    if entry and entry.get("loras"):
        raise ValueError(f"{ident!r} is itself an adapter; use its base model")
    if p.is_absolute() or path.startswith((".", "~")):
        if not (p / "config.json").is_file():
            raise ValueError(f"{p} is not a Hugging Face checkpoint directory "
                             f"(no config.json)")
        path = str(p)
    return {"path": path, "entry": entry, "section": section,
            "catalogued": entry is not None}


# ── jobs ─────────────────────────────────────────────────────────────────────

_jobs: Dict[str, dict] = {}
_jobs_lock = threading.RLock()
_loaded = False
_procs: Dict[str, subprocess.Popen] = {}
_cancel: set = set()
#: One Heretic run at a time on an engine: each takes the whole card.
_run_lock = threading.Lock()


def _jobs_path() -> Path:
    return work_dir() / "jobs.json"


def _load_jobs() -> None:
    global _loaded
    with _jobs_lock:
        if _loaded:
            return
        _loaded = True
        try:
            data = json.loads(_jobs_path().read_text())
        except Exception:
            data = {}
        for jid, rec in (data.items() if isinstance(data, dict) else ()):
            if isinstance(rec, dict):
                if rec.get("status") in ACTIVE:
                    # This process did not start it: it died with the last one.
                    rec["status"] = "interrupted"
                    rec["message"] = "interrupted by a restart; resume to continue"
                _jobs[jid] = rec


def _persist() -> None:
    with _jobs_lock:
        tmp = _jobs_path().with_suffix(".tmp")
        tmp.write_text(json.dumps(_jobs, indent=1, default=str))
        os.replace(tmp, _jobs_path())


def _update(jid: str, **fields) -> dict:
    with _jobs_lock:
        rec = _jobs.setdefault(jid, {"job_id": jid})
        rec.update(fields)
        rec["updated_at"] = time.time()
        _persist()
        out = dict(rec)
    try:
        from codai.tasks import task_registry
        kw = {k: fields[k] for k in ("message", "step", "total") if k in fields}
        if kw:
            task_registry.update(jid, **kw)
    except Exception:
        pass
    return out


def get_job(jid: str) -> Optional[dict]:
    _load_jobs()
    with _jobs_lock:
        rec = _jobs.get(jid)
        return json.loads(json.dumps(rec, default=str)) if rec else None


def list_jobs() -> List[dict]:
    _load_jobs()
    with _jobs_lock:
        return sorted((dict(r) for r in _jobs.values()),
                      key=lambda r: r.get("created_at", 0), reverse=True)


# ── request ──────────────────────────────────────────────────────────────────

class HereticJobRequest(BaseModel):
    name: str = Field(..., description="The served name of the result (and its folder).")
    base_model: str = Field(..., description="A catalogue model, a Hugging Face repo id, "
                                             "or a checkpoint directory on the server.")
    preset: Optional[str] = Field(None, description="decensor (default), noslop, nohumor, "
                                                    "nosyco, emotions, terse, classifier, piqa.")
    config: Optional[Dict[str, Any]] = Field(
        None, description="Heretic settings merged over the preset (the keys of its "
                          "config.default.toml, tables as objects).")
    n_trials: Optional[int] = Field(None, ge=1, le=100000)
    n_startup_trials: Optional[int] = Field(None, ge=0, le=100000)
    quantization: Optional[str] = Field(None, description="none | bnb_4bit")
    export: Optional[str] = Field(None, description="adapter | merge")
    selection: Optional[Union[str, Dict[str, Any]]] = Field(
        None, description='"balanced" | "first" | {"mode": "constrained", "limits": '
                          '{"Refusals": 5}, "optimize": "KL divergence"} | '
                          '{"mode": "trial", "trial": 42}')
    serve: Optional[bool] = Field(None, description="Serve the result under `name` "
                                                   "(default: heretic.register).")
    seed: Optional[int] = None
    fresh: bool = Field(False, description="Discard an existing checkpoint for this job.")
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


def _selection(sel, cfg) -> dict:
    if sel is None:
        sel = getattr(cfg, "selection", "balanced") or "balanced"
    if isinstance(sel, str):
        sel = {"mode": sel}
    sel = dict(sel)
    mode = str(sel.get("mode") or "balanced").lower()
    if mode not in SELECTION_MODES:
        raise ValueError(f"selection mode must be one of {', '.join(SELECTION_MODES)}")
    if mode == "constrained" and not isinstance(sel.get("limits"), dict):
        raise ValueError('a constrained selection needs "limits": {objective: bound}')
    if mode == "trial" and sel.get("trial") is None:
        raise ValueError('a trial selection needs "trial": <number>')
    sel["mode"] = mode
    return sel


def plan(req: HereticJobRequest, cfg=None) -> dict:
    """Validate a request into the job's fixed plan (no I/O beyond path checks)."""
    cfg = cfg or _cfg()
    name = (req.name or "").strip()
    if not _NAME_RE.match(name):
        raise ValueError("name must be 1-128 of letters, digits, '.', '_' or '-', "
                         "starting with a letter or digit")
    export = (req.export or getattr(cfg, "export", "adapter") or "adapter").lower()
    if export not in EXPORTS:
        raise ValueError(f"export must be one of {', '.join(EXPORTS)}")
    quant = (req.quantization or getattr(cfg, "quantization", "none") or "none").lower()
    if quant not in QUANTIZATIONS:
        raise ValueError(f"quantization must be one of {', '.join(QUANTIZATIONS)}")
    preset = (req.preset or getattr(cfg, "preset", "decensor") or "decensor").lower()
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {', '.join(PRESETS)}")
    base = resolve_base(req.base_model)
    register = getattr(cfg, "register", True) if req.serve is None else bool(req.serve)
    for k in ("model", "study_checkpoint_dir", "save_directory", "model_action",
              "checkpoint_action", "trial_index", "export_strategy", "enable_shell"):
        if k in (req.config or {}):
            raise ValueError(f"config.{k} is set by coderai, not by the request")
    return {
        "name": name, "base_model": req.base_model, "base_path": base["path"],
        "base_catalogued": base["catalogued"], "base_section": base["section"],
        "preset": preset, "config": dict(req.config or {}),
        "n_trials": req.n_trials or int(getattr(cfg, "n_trials", 100) or 100),
        "n_startup_trials": (req.n_startup_trials if req.n_startup_trials is not None
                             else int(getattr(cfg, "n_startup_trials", 30) or 0)),
        "quantization": quant, "export": export,
        "selection": _selection(req.selection, cfg), "register": register,
        "seed": req.seed,
    }


def _active_for(name: str, exclude: str = "") -> Optional[str]:
    with _jobs_lock:
        for jid, r in _jobs.items():
            if jid != exclude and r.get("name") == name and r.get("status") in ACTIVE:
                return jid
    return None


def _result_dir(p: dict) -> Path:
    if p["export"] == "adapter":
        return _loras_root() / p["name"]
    return output_dir() / p["name"]


def submit(p: dict, *, job_id: Optional[str] = None, fresh: bool = False,
           checkpoint_dir: Optional[str] = None, parent: Optional[str] = None) -> dict:
    """Record the job and start its thread."""
    _load_jobs()
    other = _active_for(p["name"], exclude=job_id or "")
    if other:
        raise ValueError(f"job {other} is already producing {p['name']!r}")
    jid = job_id or f"heretic-{uuid.uuid4().hex[:12]}"
    run_dir = work_dir() / "runs" / jid
    run_dir.mkdir(parents=True, exist_ok=True)
    rec = get_job(jid) or {}
    _update(jid, kind="heretic", plan=p, name=p["name"], base_model=p["base_model"],
            status="queued", message="queued", step=0, total=p["n_trials"],
            created_at=rec.get("created_at") or time.time(), started_at=None,
            run_dir=str(run_dir), parent=parent or rec.get("parent"),
            checkpoint_dir=checkpoint_dir or rec.get("checkpoint_dir")
            or str(run_dir / "checkpoints"),
            result_path=str(_result_dir(p)), error=None)
    _cancel.discard(jid)
    try:
        from codai.tasks import task_registry
        task_registry.register("heretic", title=p["name"], model=p["base_model"],
                               total=p["n_trials"], job_id=jid, task_id=jid,
                               status="queued", pausable=False, restartable=False)
    except Exception:
        pass
    threading.Thread(target=_run_job, args=(jid, fresh), name=f"heretic-{jid}",
                     daemon=True).start()
    return get_job(jid)


def cancel(jid: str) -> bool:
    rec = get_job(jid)
    if not rec or rec.get("status") not in ACTIVE:
        return False
    _cancel.add(jid)
    proc = _procs.get(jid)
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            proc.terminate()
    _update(jid, message="cancelling: closing the running trial")
    return True


def _cancelled(jid: str) -> bool:
    if jid in _cancel:
        return True
    try:
        from codai.tasks import task_registry
        if task_registry.is_cancelled(jid):
            _cancel.add(jid)
            return True
    except Exception:
        pass
    return False


# ── the run ──────────────────────────────────────────────────────────────────

def _take_gpu(jid: str, cfg) -> bool:
    if not getattr(cfg, "evict", True):
        return False
    try:
        from codai.models.manager import multi_model_manager
        multi_model_manager.unload_all_models()
        freed = multi_model_manager.evict_cosited_siblings()
        if freed:
            print(f"[heretic] {jid}: freed {freed:.1f} GB from co-located engine(s)",
                  flush=True)
    except Exception as e:
        if type(e).__name__ in ("VramSwapTimeout", "EvictionFailed"):
            raise       # a co-located model still holds the card: don't start on top
        print(f"[heretic] {jid}: could not unload models first: {e}", flush=True)
    try:
        from codai.models import gpu_lock
        gpu_lock.reserve(f"heretic:{jid}")
        return True
    except Exception as e:
        print(f"[heretic] {jid}: could not reserve the GPU: {e}", flush=True)
        return False


def _release_gpu() -> None:
    try:
        from codai.models import gpu_lock
        gpu_lock.release()
    except Exception:
        pass


def handle_event(jid: str, ev: dict) -> None:
    """Fold one driver event into the job record."""
    kind = ev.get("event")
    if kind == "start":
        _update(jid, status="running", message="loading the model")
    elif kind == "optimize":
        _update(jid, status="running", message="optimising")
    elif kind == "trial":
        fields = {"step": int(ev.get("done") or 0)}
        if int(ev.get("total") or 0) > 0:
            fields["total"] = int(ev["total"])
        _update(jid, **fields, message=f"trial {ev.get('done')}/{ev.get('total')}")
    elif kind == "front":
        _update(jid, objectives=ev.get("objectives"), directions=ev.get("directions"),
                front=ev.get("trials"))
    elif kind == "chosen":
        _update(jid, status="exporting", chosen={k: ev.get(k) for k in
                                                 ("trial", "values", "reason")},
                message=f"exporting trial {ev.get('trial')} ({ev.get('reason')})")
    elif kind == "prompt":
        with _jobs_lock:
            notes = list((_jobs.get(jid) or {}).get("notes") or [])
        notes.append(f"unanswered {ev.get('kind')}: {ev.get('message')}")
        _update(jid, notes=notes[-20:])
    elif kind == "error":
        _update(jid, error=ev.get("message"))


def _driver_env(cfg) -> dict:
    extra = {"PYTHONUNBUFFERED": "1", "NO_COLOR": "1", "TERM": "dumb"}
    devs = (getattr(cfg, "cuda_visible_devices", "") or "").strip()
    if devs:
        extra["CUDA_VISIBLE_DEVICES"] = devs
    return venv_env.env_for_venv(venv_dir(cfg), extra=extra, own_libs=True)


def _spawn(jid: str, py: Path, spec_path: Path, cfg) -> int:
    rec = get_job(jid)
    log_path = Path(rec["run_dir"]) / "heretic.log"
    tail: List[str] = []
    with open(log_path, "a", buffering=1) as log:
        proc = subprocess.Popen(
            [str(py), str(DRIVER), "run", "--spec", str(spec_path)],
            cwd=rec["run_dir"], env=_driver_env(cfg), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        _procs[jid] = proc
        try:
            for line in iter(proc.stdout.readline, ""):
                log.write(line)
                s = line.rstrip("\n")
                if s.startswith(EVENT_PREFIX):
                    try:
                        handle_event(jid, json.loads(s[len(EVENT_PREFIX):]))
                    except Exception:
                        pass
                elif s.strip():
                    tail = (tail + [s])[-40:]
            rc = proc.wait()
        finally:
            _procs.pop(jid, None)
    if rc not in (0, 130):
        _update(jid, log_tail=tail[-20:])
    return rc


def _watch_cancel(jid: str, stop: threading.Event) -> None:
    """A quiet driver (a long trial prints nothing) still sees a cancel."""
    term_at = None
    while not stop.wait(1.0):
        if not _cancelled(jid):
            continue
        proc = _procs.get(jid)
        if proc is None or proc.poll() is not None:
            continue
        try:
            if term_at is None:
                term_at = time.time()
                os.killpg(proc.pid, signal.SIGTERM)
            elif time.time() - term_at > _TERM_GRACE_S:
                os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def _run_job(jid: str, fresh: bool) -> None:
    cfg = _cfg()
    rec = get_job(jid)
    p = rec["plan"]
    # Serialise with other Heretic runs AND with LoRA training: both take the card.
    from codai.api import loras as _loras
    locks = []
    try:
        for lk, what in ((_run_lock, "another Heretic run"),
                         (_loras._train_lock, "a LoRA training")):
            while not lk.acquire(timeout=5.0):
                _update(jid, message=f"queued behind {what}")
                if _cancelled(jid):
                    raise _Cancelled()
            locks.append(lk)
        if _cancelled(jid):
            raise _Cancelled()
        _update(jid, status="installing", message="preparing the Heretic venv",
                started_at=time.time())
        try:
            from codai.tasks import task_registry
            task_registry.start(jid)
        except Exception:
            pass
        py = ensure_venv(cfg, log=lambda m: (print(m, flush=True),
                                             _update(jid, message=m[:200])))
        preset = preset_path(p["preset"], cfg)
        out = Path(rec["result_path"])
        if out.exists() and any(out.iterdir()) and not (out / ".heretic-partial").exists():
            if not (out / "heretic.json").is_file():
                raise RuntimeError(f"{out} already exists and was not made by Heretic; "
                                   f"pick another name")
        out.mkdir(parents=True, exist_ok=True)
        (out / ".heretic-partial").write_text(jid)
        spec = {
            "model": p["base_path"], "preset_path": str(preset),
            "overrides": p["config"], "n_trials": p["n_trials"],
            "n_startup_trials": p["n_startup_trials"],
            "quantization": p["quantization"], "seed": p.get("seed"),
            "checkpoint_dir": rec["checkpoint_dir"], "save_directory": str(out),
            "export": p["export"], "selection": p["selection"], "fresh": bool(fresh),
            "result_path": str(Path(rec["run_dir"]) / "result.json"),
        }
        spec_path = Path(rec["run_dir"]) / "spec.json"
        spec_path.write_text(json.dumps(spec, indent=1))
        reserved = _take_gpu(jid, cfg)
        stop = threading.Event()
        threading.Thread(target=_watch_cancel, args=(jid, stop), daemon=True).start()
        try:
            _update(jid, status="running", message="starting Heretic")
            rc = _spawn(jid, py, spec_path, cfg)
        finally:
            stop.set()
            if reserved:
                _release_gpu()
        if rc == 130 or _cancelled(jid):
            raise _Cancelled()
        if rc != 0:
            err = (get_job(jid) or {}).get("error") or f"Heretic exited with status {rc}"
            raise RuntimeError(err)
        _finish(jid, out)
    except _Cancelled:
        _update(jid, status="cancelled", message="cancelled; the checkpoint is kept "
                                                 "(resume to continue)")
        _task_done(jid, "cancelled")
    except Exception as e:
        print(f"[heretic] {jid}: FAILED: {type(e).__name__}: {e}", flush=True)
        _update(jid, status="error", error=str(e)[:2000], message=f"failed: {e}"[:300])
        _task_done(jid, "error", str(e)[:200])
    finally:
        for lk in reversed(locks):
            lk.release()


class _Cancelled(Exception):
    pass


def _task_done(jid: str, status: str, message: str = "") -> None:
    try:
        from codai.tasks import task_registry
        task_registry.finish(jid, status, message)
    except Exception:
        pass


def _finish(jid: str, out: Path) -> None:
    rec = get_job(jid)
    p = rec["plan"]
    meta = {"source": "heretic", "job_id": jid, "base_model": p["base_model"],
            "base_path": p["base_path"], "preset": p["preset"], "export": p["export"],
            "chosen": rec.get("chosen"), "objectives": rec.get("objectives"),
            "heretic_version": getattr(_cfg(), "version", ""), "created_at": time.time()}
    (out / "heretic.json").write_text(json.dumps(meta, indent=1, default=str))
    try:
        (out / ".heretic-partial").unlink()
    except FileNotFoundError:
        pass
    served = None
    if p["register"]:
        _update(jid, status="registering", message="registering the result")
        served = register_result(p, out)
    _update(jid, status="done", served=served,
            message=f"saved to {out}" + (f"; served as {served}" if served else ""))
    _task_done(jid, "done")


def register_result(p: dict, out: Path) -> Optional[str]:
    """Make the result a model this install serves under ``p['name']``."""
    from codai.admin.routes import config_manager
    md = getattr(config_manager, "models_data", None)
    if not isinstance(md, dict):
        return None
    base_entry, section = _catalogue_entry(p["base_model"])
    if p["export"] == "adapter":
        if base_entry is None:
            # An adapter is served ON a base; with no catalogued base there is
            # nothing to attach it to. The files are kept.
            print(f"[heretic] {p['name']}: base {p['base_model']!r} is not in the "
                  f"catalogue; the adapter is saved at {out} but not served", flush=True)
            return None
        import asyncio
        from fastapi import HTTPException as _HE
        from codai.api.loras import LoraRegisterRequest, register_lora
        try:
            asyncio.run(register_lora(LoraRegisterRequest(
                name=p["name"], base=p["base_model"], adapter=str(out))))
        except _HE as e:
            raise RuntimeError(f"the adapter is saved at {out} but could not be "
                               f"served as {p['name']!r}: {e.detail}") from None
        return p["name"]
    section = section or "text_models"
    entry = {k: v for k, v in (base_entry or {}).items()
             if k not in ("id", "alias", "path", "loras", "runpod", "name")}
    entry.update({"id": p["name"], "path": str(out), "enabled": True})
    lst = md.setdefault(section, [])
    clash = next((m for m in lst if isinstance(m, dict)
                  and p["name"] in (str(m.get("id") or ""), str(m.get("alias") or ""))), None)
    if clash is not None and str(clash.get("path") or "") != str(out):
        raise RuntimeError(f"{p['name']!r} is already a different model in the catalogue")
    if clash is None:
        lst.append(entry)
        config_manager.save_models()
    from codai.api.models_transfer import register_model_runtime
    register_model_runtime(entry, section)
    return p["name"]


# ── endpoints ────────────────────────────────────────────────────────────────

def _enabled():
    if not getattr(_cfg(), "enabled", True):
        raise HTTPException(status_code=403, detail="Heretic jobs are disabled "
                                                    "(heretic.enabled = false)")


@router.get("/v1/heretic/presets", summary="Heretic presets")
async def heretic_presets(_auth=Depends(_require_api_auth)):
    cfg = _cfg()
    return {"presets": list(PRESETS), "default": getattr(cfg, "preset", "decensor"),
            "version": getattr(cfg, "version", ""), "venv_ready": venv_ready(cfg),
            "exports": list(EXPORTS), "quantizations": list(QUANTIZATIONS),
            "selection_modes": list(SELECTION_MODES)}


@router.post("/v1/heretic/jobs", summary="Start a Heretic job")
async def heretic_create(req: HereticJobRequest, _auth=Depends(_require_api_auth)):
    """Modify ``base_model`` with Heretic and serve the result as ``name``.

    Returns at once with the job; poll ``GET /v1/heretic/jobs/{id}``. The
    record carries the progress (trials done/total), the Pareto front once the
    optimisation ends, the chosen trial and why, and where the result is.
    """
    _enabled()
    try:
        p = plan(req)
        return submit(p, fresh=req.fresh)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/v1/heretic/jobs", summary="List Heretic jobs")
async def heretic_list(_auth=Depends(_require_api_auth)):
    return {"jobs": [{k: v for k, v in j.items() if k not in ("front",)}
                     for j in list_jobs()]}


@router.get("/v1/heretic/jobs/{job_id}", summary="A Heretic job")
async def heretic_get(job_id: str, _auth=Depends(_require_api_auth)):
    rec = get_job(job_id)
    if not rec:
        raise HTTPException(status_code=404, detail="no such job")
    return rec


@router.post("/v1/heretic/jobs/{job_id}/cancel", summary="Cancel a Heretic job")
async def heretic_cancel(job_id: str, _auth=Depends(_require_api_auth)):
    if not get_job(job_id):
        raise HTTPException(status_code=404, detail="no such job")
    return {"ok": cancel(job_id), "job_id": job_id}


@router.post("/v1/heretic/jobs/{job_id}/resume", summary="Resume a Heretic job")
async def heretic_resume(job_id: str, _auth=Depends(_require_api_auth)):
    """Continue a cancelled, failed or interrupted job from its checkpoint."""
    _enabled()
    rec = get_job(job_id)
    if not rec:
        raise HTTPException(status_code=404, detail="no such job")
    if rec.get("status") in ACTIVE:
        raise HTTPException(status_code=409, detail="the job is still running")
    try:
        return submit(rec["plan"], job_id=job_id)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


class HereticExportRequest(BaseModel):
    trial: int = Field(..., description="A trial number from the job's `front`.")
    name: Optional[str] = Field(None, description="Served name (default <name>-t<trial>).")
    export: Optional[str] = Field(None, description="adapter | merge (default: the job's).")
    serve: Optional[bool] = None
    model_config = ConfigDict(extra="forbid")


@router.post("/v1/heretic/jobs/{job_id}/export", summary="Export another trial")
async def heretic_export(job_id: str, body: HereticExportRequest,
                         _auth=Depends(_require_api_auth)):
    """Export another trial of a finished job's front, from its checkpoint
    (the model is loaded again; nothing is re-optimised)."""
    _enabled()
    rec = get_job(job_id)
    if not rec:
        raise HTTPException(status_code=404, detail="no such job")
    front = rec.get("front") or []
    if not any(str(t.get("trial")) == str(body.trial) for t in front):
        raise HTTPException(status_code=400,
                            detail=f"trial {body.trial} is not on this job's front "
                                   f"({[t.get('trial') for t in front]})")
    p = dict(rec["plan"])
    p["name"] = (body.name or f"{p['name']}-t{body.trial}").strip()
    if not _NAME_RE.match(p["name"]):
        raise HTTPException(status_code=400, detail="invalid name")
    if body.export:
        if body.export not in EXPORTS:
            raise HTTPException(status_code=400, detail="export must be adapter or merge")
        p["export"] = body.export
    if body.serve is not None:
        p["register"] = bool(body.serve)
    p["selection"] = {"mode": "trial", "trial": body.trial}
    try:
        return submit(p, checkpoint_dir=rec["checkpoint_dir"], parent=job_id)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
