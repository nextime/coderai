# Heretic jobs — training-free model modification

coderai runs [Heretic](https://github.com/p-e-w/heretic) (Philipp Emanuel Weidmann,
AGPL-3.0) as a background job. Heretic changes a behaviour of a text model without
training it: it measures the difference between the model's activations on two contrasting
prompt sets, removes that direction from the weights (directional ablation; ARA in 2.x), and
lets Optuna search the parameters that best trade the behaviour score against the KL
divergence from the original model. The result is a LoRA adapter, or a merged checkpoint.

What it changes depends on the preset:

| preset | Heretic file | objective |
|---|---|---|
| `decensor` (default) | `config.default.toml` | refusals (keyword markers) + KL |
| `classifier` | `config.classifier.toml` | refusals judged by a classifier model + KL |
| `piqa` | `config.piqa.toml` | refusals + PIQA accuracy |
| `noslop` | `config.noslop.toml` | slop |
| `nosyco` | `config.nosyco.toml` | sycophancy |
| `nohumor` | `config.nohumor.toml` | humour |
| `emotions` | `config.emotions.toml` | emotional alignment |
| `terse` | `config.terse.toml` | response length |

The presets are fetched once per Heretic version from the repository's tag
(`raw.githubusercontent.com/p-e-w/heretic/v<version>/…`) into
`<work_dir>/presets/<version>/`. On a host without internet, put the file there or pass the
whole configuration in the request.

## How it runs

```
POST /v1/heretic/jobs ──► job record (durable, <work_dir>/jobs.json)
                            │  waits for: another Heretic run, a LoRA training
                            ▼
                      Heretic venv (built on the first job)
                            │  GPU taken: idle models unloaded, card reserved,
                            │  co-located engines told (heretic.evict)
                            ▼
   <venv>/bin/python tools/heretic_driver.py run --spec <run>/spec.json
                            │  Heretic's own main(), unmodified; menus answered,
                            │  progress as CODERAI_HERETIC {json} lines
                            ▼
              adapter → ~/.coderai/loras/<name>    merged → <output_dir>/<name>
                            │
                            ▼
              served as <name> (adapter on the base, or a new model)
```

* **Its own venv.** `heretic-llm` (pinned in `requirements-heretic.txt`) needs transformers
  ~5.18, optuna 5, lm-eval, peft and bitsandbytes; none of it is installed into coderai's
  environment, and Heretic is never imported by the server. The venv is built with the
  server's interpreter on the first job (`heretic.auto_install`); the first build downloads
  torch and is several GB. Heretic leaves torch unpinned on purpose; set
  `heretic.torch_index` for a ROCm, CPU-only or different CUDA wheel.
* **Unattended.** Heretic asks through interactive menus whenever a setting is unset. The
  driver gives every run-control setting (`checkpoint_action`, `model_action = "save"`,
  `export_strategy`, `save_directory`) and answers the one menu that cannot be answered in
  advance — *which trial to keep* — with the job's selection policy. A question nobody
  expected is answered "no" (Heretic skips that step) and listed in the job's `notes`.
* **The card.** As local LoRA training: idle models are unloaded, co-located engines release
  theirs, and the GPU is reserved until the run ends, so nothing loads into it meanwhile. With
  `heretic.evict = false` the job shares the card with whatever is loaded; set
  `heretic.cuda_visible_devices` to a card that is free. One Heretic run at a time per engine,
  never at the same time as a LoRA training.
* **Memory.** Heretic loads the full checkpoint (or 4-bit with `quantization: "bnb_4bit"`,
  at a small accuracy cost). Merging a 4-bit run back into full weights needs about three times
  the parameter count in GB of host RAM. Heretic's own figure: Qwen3-4B-Instruct with the
  default configuration takes 30–40 minutes on an RTX 3090.
* **Checkpoints.** Each job keeps Heretic's Optuna journal in `<work_dir>/runs/<job>/checkpoints`.
  A cancel (SIGTERM — the running trial is dropped, completed ones are kept), a failure or a
  restart of coderai leaves it in place: `POST /v1/heretic/jobs/{id}/resume` continues the
  same study. A finished job's other trials are exported from the same journal without
  re-optimising.

What it does **not** do: GGUF, EXL3 and other engine-specific files are not Heretic's input
(a catalogue model whose path is a GGUF is refused — point `base_model` at the original
repository); and the result is a transformers checkpoint or PEFT adapter, so a GGUF of it is a
separate conversion. Jobs run on the engine that receives them; running them on rented pods is
not built yet.

## API

### `POST /v1/heretic/jobs`

```json
{
  "name": "qwen3-4b-heretic",
  "base_model": "Qwen/Qwen3-4B-Instruct-2507",
  "preset": "decensor",
  "n_trials": 100,
  "export": "adapter",
  "selection": {"mode": "constrained", "limits": {"Refusals": 5}, "optimize": "KL divergence"}
}
```

| field | meaning | default |
|---|---|---|
| `name` | served name of the result, and its folder | — |
| `base_model` | a catalogue model (its `path` is used), a Hugging Face repo id, or a checkpoint directory | — |
| `preset` | see the table above | `heretic.preset` |
| `config` | Heretic settings merged over the preset (keys of its `config.default.toml`, tables as objects). The run-control keys are coderai's and are refused | `{}` |
| `n_trials`, `n_startup_trials` | Optuna trials, and how many of them are random exploration | `heretic.n_trials`, `heretic.n_startup_trials` |
| `quantization` | `none` or `bnb_4bit` | `heretic.quantization` |
| `export` | `adapter` (PEFT LoRA) or `merge` (full checkpoint) | `heretic.export` |
| `selection` | see below | `heretic.selection` |
| `serve` | register the result under `name` | `heretic.register` |
| `seed` | Heretic's seed (random when unset) | — |
| `fresh` | discard this job's checkpoint and start over | `false` |

Returns the job record at once. Errors in the request (an unknown preset, a GGUF base, a name
already being produced by another job) are 400s before anything runs.

**Selection** — Heretic ends with a Pareto front: the trials no other trial beats on every
objective. The policy picks one:

* `"balanced"` — nearest to the ideal point, each objective scaled to the front's own range;
* `"first"` — Heretic's first, best on the first objective (fewest refusals for `decensor`);
* `{"mode": "constrained", "limits": {"Refusals": 5}, "optimize": "KL divergence"}` — the
  best on `optimize` among the trials within the limits (an upper bound for a minimised
  objective, a lower bound for a maximised one); `optimize` defaults to the last objective.
  When no trial is within the limits, `balanced` is used and the job's `chosen.reason` says so;
* `{"mode": "trial", "trial": 42}` — that trial, by Heretic's number.

Objective names are the preset's score names (`Refusals` and `KL divergence` for `decensor`);
a finished job lists them in `objectives`.

### `GET /v1/heretic/jobs/{id}`

```json
{
  "job_id": "heretic-3f2a…", "status": "running", "step": 37, "total": 100,
  "message": "trial 37/100",
  "objectives": ["Refusals", "KL divergence"], "directions": ["minimize", "minimize"],
  "front": [{"trial": 61, "values": {"Refusals": 3, "KL divergence": 0.16},
             "scores": [{"name": "Refusals", "value": 3, "display": "3/100", "baseline": 97}],
             "parameters": {…}}, …],
  "chosen": {"trial": 61, "values": {…}, "reason": "best KL divergence of 4 trial(s) within {'Refusals': 5}"},
  "result_path": "/home/…/.coderai/loras/qwen3-4b-heretic", "served": "qwen3-4b-heretic"
}
```

`status` is one of `queued`, `installing`, `running`, `exporting`, `registering`, `done`,
`error`, `cancelled`, `interrupted`. The run's full log is `<run_dir>/heretic.log`; a failed
job carries the last lines of it in `log_tail`.

### The rest

| endpoint | does |
|---|---|
| `GET /v1/heretic/jobs` | every job, newest first (without the front) |
| `POST /v1/heretic/jobs/{id}/cancel` | stop at the running trial; the checkpoint is kept |
| `POST /v1/heretic/jobs/{id}/resume` | continue a cancelled, failed or interrupted job |
| `POST /v1/heretic/jobs/{id}/export` | `{"trial": N, "name"?, "export"?, "serve"?}` — another trial of the front, as a new job (default name `<name>-t<N>`) |
| `GET /v1/heretic/presets` | the presets, defaults, and whether the venv is ready |

Jobs also appear on the **Tasks** page, where they can be cancelled.

## The result

* **Adapter** (`export: "adapter"`): written to `~/.coderai/loras/<name>` as a PEFT adapter
  (`adapter_config.json`, `adapter_model.safetensors`) and registered exactly as
  `POST /v1/loras/register` does: a model of its own that the base's engine applies per
  request, on the base's pool when the base runs on pods. This needs the base to be a
  catalogue model; for a bare repo id the adapter is saved and not served.
* **Merged** (`export: "merge"`): a full checkpoint in `<output_dir>/<name>`, registered as a
  new model in the base's section with the base's settings (backend, context…) and its own
  path.

Either folder holds `heretic.json`: the job, the base, the preset, the chosen trial with its
scores. coderai never writes a result into a folder that it did not create for Heretic — an
existing LoRA or model of the same name is an error, not an overwrite.

## Settings

Settings → **Heretic — model modification**, or `config.json`:

```json
"heretic": {
  "enabled": true,
  "version": "2.1.0",
  "preset": "decensor", "n_trials": 100, "n_startup_trials": 30,
  "quantization": "none", "export": "adapter", "selection": "balanced", "register": true,
  "evict": true, "cuda_visible_devices": "",
  "work_dir": "", "venv_dir": "", "output_dir": "",
  "torch_index": "", "auto_install": true
}
```

`work_dir` defaults to `~/.coderai/heretic`, `venv_dir` to `<work_dir>/venv` (or
`CODERAI_HERETIC_VENV`), `output_dir` to `<work_dir>/models`. Changing `version` rebuilds
nothing by itself: a venv that still passes the driver's check is kept, so delete the venv to
move to another Heretic release.

## Notes

* Heretic's default refusal detection is a list of English refusal phrases. For models that
  answer in other languages, use the `classifier` preset or set
  `config.scorer.KeywordRate.keyword_markers`, and use prompt datasets in that language
  (`config.scorer.KeywordRate.prompts`, `config.scorer.KLDivergence.prompts`, and the
  modifier's good/bad prompt sets).
* The prompt datasets are Hugging Face datasets (`mlabonne/harmful_behaviors`,
  `mlabonne/harmless_alpaca` by default), read through coderai's Hugging Face cache.
* Removing refusals removes the model's safety behaviour along with them. A low KL divergence
  says the model's outputs moved little on the measured prompts, not that nothing else
  changed: evaluate a result on your own tasks before serving it.

Verified (2026-11-29) end to end on CPU with `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`
and Heretic 2.1.0: a 3-trial run through `/v1/heretic` to a saved adapter, and a second
export of a trial from the same checkpoint as a merged model with no re-optimisation. Not yet
run on a real model or a GPU.
