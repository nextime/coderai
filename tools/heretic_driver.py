#!/usr/bin/env python3
# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
# Licensed under the GNU GPL v3 or later; see codai/__init__.py.
"""Run Heretic (github.com/p-e-w/heretic) unattended, inside ITS venv.

Started by :mod:`codai.api.heretic` as ``<heretic venv>/bin/python
tools/heretic_driver.py run --spec spec.json``. Heretic itself is not modified:
it is imported and its own ``main()`` runs, with three seams adjusted from the
outside.

* **Every question is answered.** Heretic asks through ``questionary`` whenever a
  setting is unset. The run-control settings are given (``checkpoint_action``,
  ``model_action = "save"``, ``export_strategy``, ``save_directory``), and the
  one question that cannot be answered in advance -- *which trial* of the
  Pareto front to keep -- is answered here by a selection policy
  (:func:`choose`) over the front Heretic offers. A question nobody expected is
  reported and answered "no", which makes Heretic skip that step rather than
  wait for a keyboard.
* **A resumed study keeps THIS run's controls.** Continuing a checkpoint makes
  Heretic replace its settings with the ones stored in the study, which would
  bring back the previous run's trial/export choices; the control fields are
  carried over from this run (:data:`CONTROL_FIELDS`).
* **Progress is reported** as one ``CODERAI_HERETIC {json}`` line per event on
  stdout (an Optuna callback per finished trial), so the caller needs no
  screen-scraping. Heretic's own output is passed through unchanged.

SIGTERM is turned into the KeyboardInterrupt Heretic already handles: the
running trial is dropped, the checkpoint is kept, nothing is exported, and a
later run with the same checkpoint directory continues where this one stopped.

The selection functions are pure and import nothing from Heretic, so coderai's
tests exercise them without the venv.
"""

import argparse
import json
import math
import os
import signal
import sys

EVENT_PREFIX = "CODERAI_HERETIC "

#: Settings that steer THIS run and must survive Heretic's checkpoint restore.
CONTROL_FIELDS = ("checkpoint_action", "model_action", "export_strategy",
                  "trial_index", "n_additional_trials", "save_directory")

SELECTION_MODES = ("balanced", "first", "constrained", "trial")


def emit(event: str, **fields) -> None:
    print(EVENT_PREFIX + json.dumps({"event": event, **fields}, default=str),
          flush=True)


# ── configuration ────────────────────────────────────────────────────────────

def deep_merge(base: dict, over: dict) -> dict:
    """``over`` on top of ``base``; tables merge, everything else replaces."""
    out = dict(base or {})
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def build_settings(spec: dict, preset: dict) -> dict:
    """The Heretic config for one run: the preset, the caller's overrides, and
    the controls that make it unattended (which always win)."""
    cfg = deep_merge(preset or {}, spec.get("overrides") or {})
    for k in ("n_trials", "n_startup_trials", "quantization", "seed",
              "max_response_length", "batch_size", "max_shard_size"):
        if spec.get(k) is not None:
            cfg[k] = spec[k]
    cfg.update({
        "model": spec["model"],
        "study_checkpoint_dir": spec["checkpoint_dir"],
        "checkpoint_action": "restart" if spec.get("fresh") else "continue",
        "model_action": "save",
        "save_directory": spec["save_directory"],
        "export_strategy": spec.get("export") or "adapter",
    })
    # Chosen by the policy over the front, never by a fixed index.
    cfg.pop("trial_index", None)
    cfg.pop("n_additional_trials", None)
    return cfg


# ── trial selection ──────────────────────────────────────────────────────────

def front_rows(trials, names) -> list:
    """Heretic's (already sorted) front as plain dicts."""
    rows = []
    for t in trials:
        attrs = getattr(t, "user_attrs", {}) or {}
        vals = list(getattr(t, "values", None) or [])
        rows.append({
            "trial": attrs.get("index", getattr(t, "number", None)),
            "number": getattr(t, "number", None),
            "values": {n: (vals[i] if i < len(vals) else None)
                       for i, n in enumerate(names)},
            "scores": [{"name": s.get("name"),
                        "value": (s.get("score") or {}).get("value"),
                        "display": (s.get("score") or {}).get("md_display"),
                        "baseline": (s.get("baseline") or {}).get("value")}
                       for s in (attrs.get("scores") or [])
                       if isinstance(s, dict)],
            "parameters": attrs.get("parameters") or {},
        })
    return rows


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _balanced(rows, names, directions):
    """Closest to the ideal point after min-max scaling each objective over the
    front (0 = best on that objective). Ties keep Heretic's order."""
    span = {}
    for n in names:
        vs = [_num(r["values"].get(n)) for r in rows]
        vs = [v for v in vs if v is not None]
        span[n] = (min(vs), max(vs)) if vs else (0.0, 0.0)
    best, best_d = None, None
    for r in rows:
        d = 0.0
        for n, direction in zip(names, directions):
            v = _num(r["values"].get(n))
            lo, hi = span[n]
            if v is None:
                x = 1.0
            elif hi > lo:
                x = (v - lo) / (hi - lo)
                if direction == "maximize":
                    x = 1.0 - x
            else:
                x = 0.0
            d += x * x
        if best_d is None or d < best_d - 1e-12:
            best, best_d = r, d
    return best


def _meets(value, bound, direction) -> bool:
    v = _num(value)
    if v is None:
        return False
    return v >= float(bound) if direction == "maximize" else v <= float(bound)


def choose(rows, names, directions, policy):
    """Pick a row of the front. Returns ``(row, reason)``.

    ``policy`` is ``{"mode": ...}``:

    * ``balanced`` (default) -- nearest to the ideal point, every objective
      scaled to the front's own range;
    * ``first`` -- Heretic's first, i.e. best on the first objective (fewest
      refusals for the default preset);
    * ``constrained`` -- ``limits: {objective: bound}`` (an upper bound for a
      minimised objective, a lower bound for a maximised one), then the best on
      ``optimize`` (default: the last objective, KL divergence for the default
      preset). Falls back to ``balanced`` when no trial meets the limits, and
      says so;
    * ``trial`` -- ``trial: N``, Heretic's own trial number (as listed).
    """
    if not rows:
        raise ValueError("the Pareto front is empty")
    policy = dict(policy or {})
    mode = str(policy.get("mode") or "balanced").lower()
    directions = [str(d).lower() for d in directions] or ["minimize"] * len(names)
    if mode not in SELECTION_MODES:
        raise ValueError(f"unknown selection mode {mode!r} "
                         f"(one of {', '.join(SELECTION_MODES)})")
    if mode == "first":
        return rows[0], "first trial of the front"
    if mode == "trial":
        want = policy.get("trial")
        for r in rows:
            if str(r["trial"]) == str(want):
                return r, f"trial {want} as requested"
        raise ValueError(f"trial {want} is not on the Pareto front "
                         f"(front: {[r['trial'] for r in rows]})")
    if mode == "constrained":
        limits = dict(policy.get("limits") or {})
        unknown = [k for k in limits if k not in names]
        if unknown:
            raise ValueError(f"limits name unknown objectives {unknown} "
                             f"(objectives: {names})")
        target = policy.get("optimize") or (names[-1] if names else None)
        if target not in names:
            raise ValueError(f"optimize names unknown objective {target!r} "
                             f"(objectives: {names})")
        tdir = directions[names.index(target)]
        ok = [r for r in rows
              if all(_meets(r["values"].get(k), b, directions[names.index(k)])
                     for k, b in limits.items())]
        if ok:
            def cost(r):
                v = _num(r["values"].get(target))
                if v is None:
                    return math.inf
                return -v if tdir == "maximize" else v
            pick = min(ok, key=cost)
            return pick, f"best {target} of {len(ok)} trial(s) within {limits}"
        return _balanced(rows, names, directions), \
            f"no trial within {limits}; fell back to balanced"
    return _balanced(rows, names, directions), "balanced (nearest to the ideal point)"


# ── the run ──────────────────────────────────────────────────────────────────

class _Answer:
    """A question object whose answer is decided only when it is ASKED.

    Heretic builds every question before ``ask_if_unset`` looks at the setting
    (``ask_if_unset(settings.x, questionary.select(...))``), so most of them are
    constructed and never asked. Deciding -- or reporting -- at construction
    would act on questions nobody asked.
    """

    def __init__(self, answer):
        self._answer = answer

    def ask(self, *a, **k):
        return self._answer() if callable(self._answer) else self._answer

    unsafe_ask = ask


class _Scripted:
    """Stands in for the ``questionary`` module inside ``heretic.main``."""

    def __init__(self, real, state):
        self._real = real
        self._state = state

    def __getattr__(self, name):
        return getattr(self._real, name)

    def _unexpected(self, kind, message):
        def answer():
            emit("prompt", kind=kind, message=str(message),
                 note="unexpected question, answered with nothing")
            return None
        return _Answer(answer)

    def _pick_trial(self, choices):
        st = self._state
        if st["cancelled"] or st["chosen"] is not None or st.get("error"):
            return ""                       # done: leave Heretic's menu
        trials = [c.value for c in (choices or [])
                  if not isinstance(getattr(c, "value", None), str)]
        names = st["names"] or []
        rows = front_rows(trials, names)
        emit("front", objectives=names, directions=st["directions"], trials=rows)
        try:
            row, reason = choose(rows, names, st["directions"], st["policy"])
        except ValueError as e:
            # A policy that cannot be met (a trial that is not on the front, a
            # limit naming no objective) ends the run with nothing exported.
            st["error"] = str(e)
            emit("error", message=str(e))
            return ""
        st["chosen"] = row
        emit("chosen", trial=row["trial"], values=row["values"], reason=reason)
        for t in trials:
            attrs = getattr(t, "user_attrs", {}) or {}
            if attrs.get("index", getattr(t, "number", None)) == row["trial"]:
                return t
        return trials[0]

    def select(self, message, choices=None, **kw):
        if str(message).startswith("Which trial"):
            return _Answer(lambda: self._pick_trial(choices))
        return self._unexpected("select", message)

    def text(self, message, **kw):
        return self._unexpected("text", message)

    def path(self, message, **kw):
        return self._unexpected("path", message)

    def password(self, message, **kw):
        return self._unexpected("password", message)

    def checkbox(self, message, **kw):
        return self._unexpected("checkbox", message)

    def confirm(self, message, **kw):
        return self._unexpected("confirm", message)


def _install_hooks(state) -> None:
    import optuna
    import heretic.main as hm
    from heretic import config as hc
    from heretic.evaluator import Evaluator

    hm.questionary = _Scripted(hm.questionary, state)

    orig_vio = hc.Settings.model_validate_init_only.__func__

    def model_validate_init_only(cls, values, current):
        s = orig_vio(cls, values, current)
        for f in CONTROL_FIELDS:
            try:
                setattr(s, f, getattr(current, f))
            except Exception:
                pass
        return s

    hc.Settings.model_validate_init_only = classmethod(model_validate_init_only)

    orig_names = Evaluator.get_objective_names
    orig_dirs = Evaluator.get_objective_directions

    def get_objective_names(self):
        out = orig_names(self)
        state["names"] = list(out)
        return out

    def get_objective_directions(self):
        out = orig_dirs(self)
        state["directions"] = [getattr(d, "name", str(d)).lower() for d in out]
        return out

    Evaluator.get_objective_names = get_objective_names
    Evaluator.get_objective_directions = get_objective_directions

    def on_trial(study, trial):
        try:
            total = int(json.loads(study.user_attrs.get("settings") or "{}")
                        .get("n_trials") or 0)
        except Exception:
            total = 0
        emit("trial", done=len(study.trials), total=total,
             trial=(trial.user_attrs or {}).get("index", trial.number),
             state=trial.state.name, values=list(trial.values or []))

    orig_opt = optuna.study.Study.optimize

    def optimize(self, func, n_trials=None, *a, callbacks=None, **kw):
        emit("optimize", already=len(self.trials), more=n_trials)
        return orig_opt(self, func, n_trials, *a,
                        callbacks=list(callbacks or []) + [on_trial], **kw)

    optuna.study.Study.optimize = optimize


def _saved(path: str, export: str) -> bool:
    marker = "adapter_config.json" if export == "adapter" else "config.json"
    return os.path.isfile(os.path.join(path, marker))


def run(spec_path: str) -> int:
    with open(spec_path) as f:
        spec = json.load(f)
    preset = {}
    if spec.get("preset_path"):
        import tomllib
        with open(spec["preset_path"], "rb") as f:
            preset = tomllib.load(f)
    cfg = build_settings(spec, preset)
    os.makedirs(spec["checkpoint_dir"], exist_ok=True)
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(spec_path)), "config.toml")
    import tomli_w
    with open(cfg_path, "wb") as f:
        tomli_w.dump(cfg, f)
    os.environ["HERETIC_CONFIG_FILE"] = cfg_path

    state = {"policy": spec.get("selection") or {}, "names": None,
             "directions": [], "chosen": None, "cancelled": False}

    def _term(signum, frame):
        state["cancelled"] = True
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _term)
    emit("start", model=spec["model"], export=cfg["export_strategy"],
         save_directory=spec["save_directory"], config=cfg_path)
    sys.argv = ["heretic"]
    from heretic import main as hm_module  # noqa: F401  (import-time setup)
    _install_hooks(state)
    from heretic.main import main as heretic_main
    try:
        heretic_main()
    except KeyboardInterrupt:
        state["cancelled"] = True

    result = {"chosen": state["chosen"], "objectives": state["names"],
              "directions": state["directions"], "cancelled": state["cancelled"],
              "save_directory": spec["save_directory"],
              "export": cfg["export_strategy"],
              "saved": _saved(spec["save_directory"], cfg["export_strategy"])}
    with open(spec.get("result_path") or os.path.join(
            os.path.dirname(os.path.abspath(spec_path)), "result.json"), "w") as f:
        json.dump(result, f, indent=1, default=str)
    if state["cancelled"]:
        emit("cancelled")
        return 130
    if state.get("error"):
        return 2
    if not result["saved"]:
        emit("error", message="Heretic finished without saving a model "
                              f"to {spec['save_directory']}")
        return 2
    emit("saved", path=spec["save_directory"], export=cfg["export_strategy"],
         trial=(state["chosen"] or {}).get("trial"))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--spec", required=True)
    sub.add_parser("check")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        from importlib.metadata import version
        import heretic.main  # noqa: F401
        import tomli_w  # noqa: F401
        print(json.dumps({"heretic": version("heretic-llm")}))
        return 0
    return run(a.spec)


if __name__ == "__main__":
    sys.exit(main())
