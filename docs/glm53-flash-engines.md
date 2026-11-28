# Project Maya and glm-flash-lite

Two more managed engines (see [managed-moe-engines.md](managed-moe-engines.md) for what a
managed engine is), both for **GLM-5.3-Flash**: zai-org's 321B mixture-of-experts model,
18B active, MIT licensed. Like Strata, each keeps the shared layers on the GPU and tiers
the routed experts over VRAM, RAM and NVMe. Both run locally and on RunPod, each from an
image of its own.

| engine key | Engine | Weights | Concurrency | Source, pinned |
|---|---|---|---|---|
| `maya` | [Project Maya](https://github.com/mw00/project-maya) (MIT), C++/CUDA + its Python server | Maya's own GGUF quants: Maya-XS 73.4 GB, Maya-S 96.5 GB ([peasantsmith/GLM-5.3-Flash-Maya-GGUF](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF)) | up to 8 slots | commit `MayaConfig.git_ref`, llama.cpp `MayaConfig.llama_cpp_commit` |
| `glmflashlite` | [glm-flash-lite](https://github.com/sybil-solutions/glm-flash-lite) (MIT), on ExLlamaV3 | EXL3 3.05 bpw checkpoint, 125 GB ([turboderp/GLM-5.3-Flash-exl3](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3), rev `332ab457`) **plus** a 117 GB packed expert store | batched (`--max-batch-size`, 8) | commit `GlmFlashLiteConfig.git_ref`, ExLlamaV3 `GlmFlashLiteConfig.exllamav3_ref` |

`project-maya` and `glm-flash-lite` are also accepted as keys. Neither engine downloads a
model: the weights are wherever the model's `path` says.

## Pin-only

```json
{ "alias": "glm-5.3-flash", "path": "/AI/models/GLM-5.3-Flash/Maya-XS",
  "backend": "maya",
  "maya": { "ctx": 131072, "parallel": 4 } }
```

```json
{ "alias": "glm-5.3-flash-exl3", "path": "/AI/models/GLM-5.3-Flash-exl3",
  "backend": "glmflashlite",
  "glmflashlite": { "mode": "nvme", "store_path": "/nvme/glm53/glm53_flash_exl3_3.05bpw_experts.bin" } }
```

Enable the engine in `config.json`: `"maya": {"enabled": true}` or `"glmflashlite": {"enabled": true}`.

Per-model fields:

- **Maya:** `ctx`, `parallel` (1-8), `kv` (`fp16|int8|q4_0|k8v4`; blank = int8),
  `expert_cache` (`auto` or a number of experts), `expert_profile`, `dflash`, `ram_headroom_gb`.
- **glm-flash-lite:** `ctx`, `parallel`, `mode`, `store_path`, `ram_gb`, `ec_max_slots`, `kv`.

## How each one runs

- **Maya** runs `serve/server.py --engine maya --config <run config>`.
  - coderai writes the run config that Maya's interactive setup (`maya.py`) would write for
    GLM-5.3-Flash, instead of running the setup, which would also download a model:
    `--glm-pack`, `--max-context`, `--expert-cache auto`, `--prefill auto`,
    `--kv-streaming on`, `--parallel`, the KV format and the shipped expert profile.
  - The bearer goes in `MAYA_API_KEY`. The server listens only after the engine has loaded.
  - The experts that VRAM and RAM do not hold are read from the GGUF files in place, so the
    shards belong on NVMe.
  - On first launch coderai writes Maya's ~1 GB **pack** (tensor index, dense weights,
    tokenizer) with `tools/iq_pack.py --compat-bf16`, CPU only, in a few minutes. It goes
    next to the shards, because the engine finds the GGUFs at `<pack>/..`, so that folder
    must be writable. Later launches reuse it.
  - The engine pins all free RAM except 6 GB. On a host that serves other models, raise
    `ram_headroom_gb`.
  - Drafting: MTP from the pack by default. `dflash` names a DFlash2 drafter GGUF
    (Anbeeld/GLM-5.3-Flash-DFlash2-GGUF, which is **CC BY-NC-ND 4.0, non-commercial**).
- **glm-flash-lite** runs its own `docker/entrypoint.sh`, outside Docker. That script
  maps `mode` to the engine's tuning variables, checks the card (at least 23 GB),
  AVX2/FMA/F16C, the store and `O_DIRECT`, derives the thread layout, then runs
  `glm53/serve.py`. coderai corrects what assumes a container:
  - **Address:** it binds 0.0.0.0 with no API key, so coderai passes a later `--host`
    (argparse keeps the last), and it listens on loopback only.
  - **Downloads:** it would download 125 GB when the checkpoint is missing. coderai sets
    `GLM53_MODEL_DOWNLOAD=0`.
  - **RAM tier:** `GLM53_NV_RAM_GB=auto` sizes the RAM tier from the cgroup memory cap and
    exits when there is none. With no cap, coderai gives `ram_gb`, or MemAvailable less 8 GB.
  - **Modes:** `nvme` (the CPU lane, near-exact, 19.5 tok/s on a 3090 under a 55 GiB cap),
    `nvme-exact` (bit-exact, slower), `fast` (every expert in about 238 GB of RAM, no store).
  - **Store:** build it once from the checkpoint, CPU only, 117 GB, on xfs or ext4:
    `<install>/venv/bin/python <install>/src/scripts/pack_glm53_store.py pack --model <exl3 dir> --out-dir <dir>`.
    It is a byte repack and not GPU-specific, so it can live on a volume.
  - The measured thread layout assumes 40 threads. On fewer, the engine derives one, which
    is slower and was not measured.

## Building

- **`packaging/engines/maya.sh`** follows Maya's own `docker/Dockerfile`:
  - llama.cpp at the commit Maya pins;
  - `cmake -DMAYA_ENABLE_CUDA=ON -DMAYA_NATIVE_EXPERTS=ON`, target `maya`, for the listed
    archs, `MAYA_PORTABLE=ON` (an AVX2 CPU baseline) by default;
  - a venv with the server's packages.
  - Needs nvcc (CUDA 12.x or 13), g++, and 2-4 GB of RAM per compile job.
- **`packaging/engines/glmflashlite.sh`** builds a venv with:
  - torch 2.13.0+cu130 (the stack the engine was measured on; override with
    `GLMFLASHLITE_TORCH_VERSION` / `_INDEX`);
  - ExLlamaV3 v1.5.1 from source;
  - the engine's seven torch extensions (its `scripts/install.sh`), so a start compiles none.
  - Needs nvcc 13.

**A local engine must be built where coderai runs it.** On a host whose coderai runs in a
container, a build made on the host does not run in the container if the two have a
different glibc. Build it inside the container, or copy `/opt/coderai/<engine>` out of the
pod image, as was done for Strata.

## On RunPod

```json
"backend": "runpod",
"runpod": { "engine": "coderai-maya", "volume_path": "/workspace/models/GLM-5.3-Flash/Maya-XS" }
```

`coderai-maya` and `coderai-glmflashlite` select the images of the same names. Both are
built against **CUDA 13**, so restrict placement with
`"allowed_cuda_versions": ["13.0", "13.1", "13.2"]`.

- For glm-flash-lite, the volume holds both the checkpoint and the store.
- For Maya, the volume holds the shards, and the folder must be writable for the first
  pack.

Build an image with `packaging/runpod/build_capability_image.sh maya` (or `glmflashlite`).
