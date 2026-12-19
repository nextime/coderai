# Strata, lean-qwenflash and Magnitude

Three external engines for large mixture-of-experts models that do not fit in VRAM. Each
keeps the model's shared layers on the GPU and streams the routed experts from host RAM
and NVMe. coderai runs each one as a **managed engine**: it builds or installs it, starts it
on a loopback port behind a per-launch bearer, waits until it can serve, proxies the OpenAI
API to it, and stops it on eviction. All three run locally and on RunPod, each from an
image of its own.

The first model they target is **Qwen3.8-Flash-Next**, with 512 experts and top-10 routing.

| engine key | Engine | What it serves | Concurrency | Source, pinned |
|---|---|---|---|---|
| `strata` | [Strata](https://github.com/Niko1221/Strata) (MIT), C++/CUDA + Python front end | GGUF (ISTA-DASLab, Unsloth, NVFP4 packs) | up to 16 slots for Qwen on NVIDIA | commit `StrataConfig.git_ref` |
| `qwenflash` | [lean-qwenflash](https://github.com/MaxDevv/lean-qwenflash), on ExLlamaV3 | EXL3 checkpoint + packed expert store | **one request at a time** | commit `QwenFlashConfig.git_ref` |
| `magnitude` | [Magnitude](https://github.com/magnitudedev/magnitude) (Apache-2.0), Rust | GGUF | continuous batching | release `MagnitudeConfig.git_ref`, sha256 checked |

`lean-qwenflash` is also accepted as the key.

The `strata` engine is Niko1221's Strata, not the unrelated `ro99/strata`.

## Pin-only

A model reaches one of these engines only through its `backend` pin:

```json
{ "alias": "qwen3.8-flash-next", "path": "/AI/models/Qwen3.8-Flash-Next/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
  "backend": "strata",
  "strata": { "ctx": 65536, "parallel": 8 } }
```

None of them claims a model by its name. The same GGUF also serves on llama.cpp, so which
engine runs it is the operator's choice. Enable the engine in `config.json`, for example
`"strata": {"enabled": true}`.

The per-model block, which goes under the engine's key, may set the following fields:

- **All three engines:** `ctx`, `parallel`, `extra_args`, `extra_env`, `ready_timeout_s`.
- **Strata:** `drafting`, `data_dir`, `kv`, `ram_keep_gb`.
- **qwenflash:** `store_path`, `ram_gb`, `chunk`, `vram_limit_gb`, `ram_limit_gb`.
- **Magnitude:** `model_store`, `cache_root`, `drafter`, `ram_max_gb`, `ram_reserve_gb`.

The source revision, the release and the CUDA archs are install-level, and a model cannot
change them.

Every key a model's block may set is editable on the models page, in the **<engine> settings**
panel shown when the model's backend is one of these engines (llamAmpere and llama-server
too). The panel's fields come from `/admin/api/engine-model-fields`, which reads them from the
same per-model field lists the backends apply (`codai/admin/engine_fields.py`), with each
setting's default and explanation taken from the engine's config. A field left empty is
removed from the block; keys the page does not show are kept as they were.

### Strata and the other engines' RAM

Strata sizes its RAM expert tier when it starts, from the RAM available at that moment,
minus a headroom of its own (4 GiB). That headroom is the same as the floor coderai holds
back from every model load, so a host running Strata used to leave the other engines no
host-RAM budget at all: on a 54 GB host the radeon engine's 2 GB embedding loads were refused
on every request for hours, while the card itself sat idle with 8.6 GB of VRAM free.

`ram_keep_gb` (default `"auto"`) is what Strata leaves free (`STRATA_RAM_KEEP_GIB`):

| value | Strata leaves free |
|---|---|
| `"auto"` | coderai's floor + one load's staging + 1 GB = 7 GiB (about 3 GiB of experts fewer than Strata alone); on a RunPod pod, where Strata runs alone, Strata's own sizing |
| a number | that many GiB (never less than Strata's own 4) |
| `"engine"` | Strata's own sizing |

Strata's process is also left out of the fleet total the host-RAM cap enforces
(`CODERAI_RAM_SELF_SIZED` in its environment, `codai/models/proc_mem.py`). While it loads it
is still a child of coderai, and counting its expert arena made the RAM watcher unload the
other engines' idle models for memory those evictions could never free. The kernel's
`MemAvailable`, which every load is admitted against, still includes it.

`ram_keep_gb` is what stays free **while Strata runs**. Strata takes its headroom off the free
RAM once, to size the page-locked expert copy, and then allocates its own buffers and
parked conversations out of that same headroom. Told only the reserve, Strata left it free
for a moment and about 5 GiB less once it served. On a 54 GB host the kernel's OOM
killer then took it mid-answer. So coderai passes two things:

- **The engine headroom:** `ram_keep_gb` + `ram_self_gb`, where `ram_self_gb` (default 5) is Strata's own RAM beside the experts, measured on Qwen3.8-Flash-Next IQ3_S at 512k.
- **The parking floor:** `--conversation-cache-min-free-mib` and `--session-min-free-mib` set to the reserve, so parking stops when only the reserve is left. The defaults are 2.5 and 4 GiB.

Two things the reserve cannot reach are handled on their own:

- **Prompt reads skip the file cache.** The experts outside the RAM copy are read from the model files. Through the OS file cache, a long prompt's reads fill RAM with mapped pages that no reserve bounds, faster than the kernel reclaims them. `prompt_direct` (default `"auto"`: on wherever a reserve applies) sets `STRATA_PROMPT_DIRECT=1`, so the prompt path reads them unbuffered; decode keeps the cache. `"on"` / `"off"` force it.
- **A relaunch after a death is no bigger.** Strata sizes its copy from the RAM free at launch, and right after the OOM killer took it, that is the RAM the dead run held. coderai marks each launch and clears the mark when it stops the engine itself. A launch that finds the mark still set raises the headroom until the copy is no bigger than the dead run's (read from its engine log). It never lowers the reserve, and the next launch after a clean stop sizes as usual.

Neither holds on its own on a host where the file cache misleads the free-RAM figure every
reserve is computed from. On a 54 GB host the kernel's OOM killer took Strata (and other
processes with it) while `MemAvailable` still read 17 GB and 18 GB of file cache sat on the
books. So Strata can run in a **memory cgroup of its own**:

- At each launch its group's `memory.max` is the RAM available then minus `ram_keep_gb`, `memory.high` half a GiB below, and `memory.swap.max` 0.
- Its file cache is charged to the group, so the kernel reclaims Strata's own pages, or kills Strata alone, before the host runs dry.
- Strata sizes its expert copy inside the limit (it reads its group's `memory.max`), keeping `ram_self_gb` of it for its own working set. The relaunch guard still applies.

This needs a cgroup v2 directory delegated to the user the container runs as. Run
`packaging/linux/coderai-engine-cgroup /sys/fs/cgroup/coderai USER` as root at every boot,
for example from the init script, then start the container with
`run_oci.sh --engine-cgroup /sys/fs/cgroup/coderai`. That option needs Docker with the
cgroupfs driver. The container then runs in the host's cgroup namespace under that
directory. `ram_cgroup` (default `"auto"`) uses the cgroup whenever one is there, `"on"`
refuses to launch without one, and `"off"` never uses it.

The amount is read when Strata starts, so a change applies at its next launch.

## Building

One script per engine, in `packaging/engines/`. A host runs it on first use, and the pod
image runs the same script at build time:

- **`strata.sh`**
  - Runs Strata's own release script (`tools/packaging/build_cuda_linux.sh`) twice from one checkout: the Strata engine, and the **q4_lite shape engine** (`SHAPE=q4_lite`) that runs Qwen4-35B-A3B. The shape engine is a component of its own under `components/shapes/q4_lite/`.
  - Compiles each engine for the listed archs as a fat binary, plus PTX for the last arch. The CUDA variant follows `nvcc` (CUDA 13 → `cuda13`).
  - Links with `$ORIGIN` as the library path: Strata's packager refuses a program that looks for libraries in the build machine's CUDA folder.
  - Builds the Terminal (the launcher) from the same checkout.
- **`qwenflash.sh`**
  - Creates a venv with torch, the vendored ExLlamaV3 and the three offload extensions.
  - Compiles the extensions into the place the server's own `QWEN_PREBUILT_EXT=1` loads them from, so the runtime needs no compiler.
  - torch's CUDA major must match the `nvcc` that compiles the extensions. Use `QWENFLASH_TORCH_INDEX=.../cu130` (and a matching `QWENFLASH_TORCH_VERSION`) on a CUDA 13 host; the pod uses cu128.
- **`magnitude.sh`**
  - Downloads the release archive and checks its sha256.
  - Writes the `installation.json` that Magnitude's own CLI would write, refusing a binary whose native build is not the one the release manifest names.

The pod images build for `80;86;89;90` (A100, Ampere workstation cards, Ada, Hopper).

## How each one runs

- **Strata** runs through its own headless path, `strata launch --no-tui`.
  - The launcher prepares the model (packs, tokenizer, run config), starts the server in the background and returns. coderai stops it with `strata launch --stop`.
  - Every launch is **offline** (`STRATA_OFFLINE=1`) unless a drafter is configured. Otherwise Strata would fetch a signed engine, the model and a drafter by itself.
  - A split GGUF is named by its first shard; Strata is given the folder.
- **Qwen4-35B-A3B on Strata** (any GGUF whose `general.architecture` is `qwen4exp`) takes another path, because `strata launch --model-path` refuses every Qwen4 quant Strata has not fingerprinted (a Q4_K_M, a fine-tune, an abliterated build).
  - The first launch runs `strata install --family qwen4-35b-a3b --model UD-Q4_K_XL` with the model's files named by role (`--gguf-file shard1=…`, `shard2=…`: shard 2 holds the PLE n-gram table; a single file is both) and `--prepared-beside-files`. That is Strata's own "use my files" path. It writes a run config, a pack (under `data_dir`) and the 40-block trunk view, **about 23 GB, next to the model's files**: plan the disk for it.
  - The server (`terminal/serve/server.py --config <run config>`) then runs in the foreground. It ties its engine to itself, so stopping it stops the engine. Later launches skip the set-up unless the context changed.
  - The model folder should hold that one model: give each model its own folder (hardlinks to shared files are fine).
  - Drafting and pictures are off. Measured on a 3090 with 54 GB RAM (Q4_K_M): about 7 minutes to start, 23.5 GB of VRAM, decode 63 tok/s once the expert cache is warm (the first requests are much slower).
- **lean-qwenflash** runs `qwen_server.py`. Three of its defaults are corrected through the variables it already reads:
  - **Memory guards:** its guards kill it past 16 GB of VRAM (counting the whole card) and 16 GB of cgroup memory (page cache included). The limits are set from the card and the host, or from `vram_limit_gb` / `ram_limit_gb`.
  - **Reader threads:** they are pinned to CPUs 2-11 by default, and are fitted to the CPUs the process is actually given.
  - **Arch list:** set to match what was compiled.
  - **Store path:** the packed store must exist and sit on a filesystem that accepts `O_DIRECT` reads; overlayfs may not. Build it once with `src/qwen38-flash-offload/scripts/pack_qwen38_store.py pack --model <exl3 dir> --out-dir <dir> --name qwen`. It is not GPU-specific, so it can live on a network volume.
- **Magnitude** runs `magnitude-inference serve`.
  - The model folder is offered as a local root.
  - Its `/health` answers before any model is loaded, so coderai loads the model (`POST /api/v1/instances`) before calling it ready, and sends requests under Magnitude's own model id.
  - A model's first load tunes kernels for the card. The results live under `cache_root`, so keep that on a volume to spare a pod retuning on every boot.
  - `drafter` picks the draft model for speculative decoding, per model:
    - `auto` (the default) leaves the choice to Magnitude: a drafter file in the model's folder, a curated one, or the model's own MTP heads.
    - `none` turns drafting off.
    - A file path, absolute or relative to the model's folder (for example `DeepSeek-V4.1-Flash-1214-DSpark.gguf`). A path that does not exist refuses the load rather than loading without a drafter.
    - `hf:<owner>/<repo>/<file>@<commit>` names a file on the Hub, pinned to a full 40-character commit.
  - Magnitude names a local model by a digest of its files, so coderai attaches the drafter after the folder scan has named the model and before it loads it (`PUT /api/v1/local-models/configuration`).
  - The context window is not a launch flag (0.3.40 has none). coderai attaches it to the model in the same configuration, as a fixed window of the model's `ctx` (or `n_ctx`), before the load.
  - `ram_max_gb` caps the host RAM Magnitude uses for the model's tiers (experts, tables, KV); `ram_reserve_gb` is RAM it must leave to the rest of the machine. Both are in GiB; 0 lets Magnitude decide. They go to `--memory-limits-config`.
  - Pictures are let through when an `mmproj*.gguf` sits in the model's folder: Magnitude binds that projector by itself.
  - Measured on a 3090 with 62 GiB RAM (DDR4-2133) and a PCIe 3 NVMe: DeepSeek V4.1 Flash 1214 IQ2_XXS-Engram-Q3_K with DSpark at a 1M window loads in 13 minutes the first time (kernel tuning), uses 23.4 GB of VRAM and the 54 GiB RAM cap, and decodes at 2-4 tok/s: the rest of the 232 GB is read from the NVMe on every token.

## On RunPod

A RunPod-only model names the engine on its `runpod` block:

```json
"backend": "runpod",
"runpod": { "engine": "coderai-strata", "volume_path": "/workspace/models/Qwen3.8-Flash-Next/IQ3_S" }
```

`coderai-strata`, `coderai-qwenflash` and `coderai-magnitude` select the images of the same
names. The **Strata image is built against CUDA 13**, so its pods need a host driver of 580 or newer.
Strata's packager reserves its CUDA 12 engine for Pascal and Volta cards. Restrict
placement with `allowed_cuda_versions`, which is sent to RunPod as `allowedCudaVersions`:

```json
"runpod": { "engine": "coderai-strata", "allowed_cuda_versions": ["13.0", "13.1", "13.2"] }
```

Without it, a pod can land on an older host, fail at boot and bill for the boot. The field
works on any model's RunPod block. The lean-qwenflash and Magnitude images need no
filter: the first is CUDA 12.8, and Magnitude loads the driver at run. The pod gets the engine switched on, plus this install's *run* settings for it. It
never gets the build settings, because the image carries its own build and no compiler.

The weights are 40-130 GB. Put them on a network volume, or every cold pod downloads them.

Build an image with `packaging/runpod/build_capability_image.sh strata` (or `qwenflash`,
`magnitude`).
