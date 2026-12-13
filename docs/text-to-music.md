# Text to music: ACE-Step

`POST /v1/audio/generate` with an ACE-Step model writes a song — a style prompt,
optional sung lyrics, a length in seconds. It joins MusicGen, AudioGen,
AudioLDM2 and Stable Audio on the same endpoint; the model's name selects the
branch, so nothing about the request shape is ACE-Step-specific.

```bash
curl -s http://localhost:8000/v1/audio/generate \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"ACE-Step",
       "prompt":"slow synthwave, warm analog pads, 90 bpm",
       "lyrics":"[verse]\nthe tide goes out\n[chorus]\nand takes the light",
       "duration":60, "steps":60, "seed":42}'
```

| field | ACE-Step default | notes |
|---|---|---|
| `prompt` | — | the *style*, not the words: genre, instruments, tempo, mood |
| `lyrics` | `[instrumental]` | supports its `[verse]` / `[chorus]` tags; send words to get vocals |
| `duration` | 60 s | the whole track is generated at once, not stitched |
| `steps` | 60 | diffusion steps |
| `cfg_coef` | 15.0 | guidance; ACE-Step wants far more of it than MusicGen |
| `seed` | random | reproducible with everything else held equal |

Output is 48 kHz stereo WAV.

`duration` and `cfg_coef` are shared across every model on this endpoint and
their field defaults are MusicGen's (10 s, 3.0). An ACE-Step call that leaves
them out gets **ACE-Step's** defaults instead, because a 10-second song at a
guidance it was not tuned for is not a useful reading of "unspecified". A value
you actually send is always used, including `duration: 10`.

## No lyrics means instrumental, and it has to be said

ACE-Step is a *song* model: the prompt carries the style and the lyrics carry
the words. Leaving `lyrics` empty does **not** ask for an instrumental — the
pipeline then conditions on a single padding token (`lyric_token_idx = [0]`,
`lyric_mask = [0]`) and the model still tries to sing, which comes out as
babbling over an otherwise reasonable backing track. ACE-Step's own interface
says how to ask: *"Use `[instrumental]` or `[inst]` to generate instrumental
music"*, and every genre preset it ships ends in either `male vocals, raw
vocals` or `instrumental`.

So a request with no `lyrics` is sent as `[instrumental]`, and `instrumental`
is appended to the style prompt when it is not already there. Background music
for a video — the common case, where the caller has a mood to describe and no
words — therefore comes out instrumental by default. To get vocals, send
lyrics.

## Why it runs in its own interpreter

ACE-Step ships its own `acestep` package, which pins `transformers==4.50` and
`spacy==3.8.4`. The server runs transformers 5.x, and spacy 3.8.4 publishes no
cp313 wheel at all — so this is not merely a dependency the server would rather
not hold, it is one that **cannot be installed on the server's interpreter**.

So it runs the way CrisperWhisper, Canary, pyannote and MeloTTS do: a python
**3.12** venv of its own, with `tools/acestep_service.py` inside it speaking
HTTP on a local port, driven by `codai/api/acestep_worker.py`.

- The venv is built on the **first request** to an ACE-Step model and reused
  afterwards. A model that is configured but never called costs nothing.
- `python3.12 -m venv` is tried first; on hosts that have `/usr/bin/python3.12`
  without the `python3.12-venv` package (common on Debian) it falls back to
  `uv venv --python 3.12`, which will also fetch a 3.12 if the host has none.
- `CODERAI_ACESTEP_VENV` overrides the location; `service_url` (or
  `CODERAI_ACESTEP_SERVICE_URL`) points at a worker running elsewhere instead,
  and then nothing is built, spawned or downloaded locally.

The weights come from whatever the model's `path` resolves to. An HF snapshot of
`ACE-Step/ACE-Step-v1-3.5B` already has the four subdirectories the pipeline
expects (`ace_step_transformer`, `music_dcae_f8c8`, `music_vocoder`,
`umt5-base`), so the worker points the pipeline straight at the snapshot
coderai already has rather than letting it fetch a second copy.

### The environment the worker is spawned into

The container's **per-engine launchers export `PYTHONHOME=/opt/coderai/python`**
(the standalone 3.13), while PID 1 and an interactive `docker exec` do not. A
3.12 interpreter that inherits it aborts at startup before running any code, so
the worker's "can this venv import what I need?" probe failed in milliseconds
and the caller reported a missing requirements file instead — while the exact
same command, run by hand in the same container, worked perfectly.

Every spawn of the venv's python therefore goes through
`codai/api/venv_env.clean_py_env()`, which strips `PYTHONHOME`, `PYTHONPATH`,
`VIRTUAL_ENV` and friends. LongCat had this fix first for its 3.10 venv; it is
shared now, because any worker on an interpreter that is not the server's hits
it.

### It evicts like any other model

The handle cached in the model manager exposes `cleanup()`, which is what the
manager calls when it evicts a model to make room for the next one — and here
that stops the worker process, which is the only thing that frees its VRAM.

The service also loads the checkpoints **before** it answers its health check.
That is not tidiness: coderai measures a model's footprint as the device-wide
free-VRAM delta across the load, and that window closes when the worker reports
healthy. Constructing `ACEStepPipeline` loads nothing — upstream reads the
checkpoints on the first `__call__` — so a lazy load would measure ~0 GB and
eviction would treat a resident 3.5B model as free. Measured on a 3090:
**~8.5 GB** at bf16.

### Precision and quantization

`precision` is honoured exactly. Upstream resolves its own `dtype` argument as
`torch.bfloat16 if dtype == "bfloat16" else torch.float32`, so asking it for
float16 silently yields float32 — twice the VRAM, no error. The worker sets
`ACE_PIPELINE_DTYPE`, which is read after that switch, instead.

The quantization switches (`load_in_8bit` / `load_in_4bit`) ask upstream for
`quantized=True`, which does **not** quantize anything: it loads ACE-Step's
separate int4wo export (`*_int4wo.bin`) from the same directory layout. If those
files are not in the checkpoint directory the worker says so at load time,
naming the missing file, rather than failing with `FileNotFoundError` minutes
in. Point the model's path at the quantized checkpoint, or leave the switches
off.

## The two image variants

The venv is ~6.4 GB, so the **default image does not carry it** — it builds on
first use, like every other isolated worker. A second variant bakes it in, for
installs that would rather pay the size than the first-call wait:

```bash
packaging/linux/build_oci_image.sh                  # default: no ACE-Step venv
packaging/linux/build_oci_image.sh --with-acestep   # venv pre-built, baked in
```

Or bake the venv onto an image that is already built, which is how the two
published variants are made:

```bash
packaging/linux/bake_acestep_venv.sh coderai:full_all_0.5.10
# -> coderai:full_all_0.5.10-acestep
```

That takes one layer and a couple of minutes instead of a second full build,
and it makes the relationship literal: the baked image **is** the slim image
plus this venv, so the two cannot drift apart between builds.

`--with-acestep` **copies the development venv** when there is one
(`$CODERAI_ACESTEP_VENV`, else `~/.coderai/acestep_venv`) — it is already built
and already the thing that was tested. Only when there is none does it build one
with `uv`. `--acestep-venv PATH` bundles a specific venv and implies
`--with-acestep`.

The interpreter usually comes from the image itself: `versions.env` pins
**Ubuntu 24.04**, whose system python *is* 3.12, so a venv built against
`/usr/bin/python3.12` runs inside the image unchanged and its `pyvenv.cfg` is
left alone. (Verified in the running container: `/usr/bin/python3.12` is
3.12.3, and the bundled venv imports `acestep` and sees CUDA.)

A venv built on a **relocatable** interpreter instead — one `uv` fetched for
itself — travels with that interpreter, which is bundled as `/opt/coderai/py312`
and re-pointed during the build, the same arrangement the 3.10 lip-sync and
LongCat venvs use. On a base older than 24.04 that is the only way it can work,
and the build says so.

Both variants resolve the venv the same way at runtime, so neither needs an
environment variable: the worker uses `/opt/coderai/acestep_venv` (local image)
or `/opt/coderai/venvs/acestep` (pod images) when one is there, and
`~/.coderai/acestep_venv` otherwise.

---

# Text to music: ACE Music V1 Flash

[ACE Music](https://acemusic.ai) V1 Flash (`ACE-Music/ACE-Music-V1-Flash`) writes
whole songs, up to 10 minutes of 48 kHz stereo, sung in about 30 languages or
instrumental. A looped language model writes a **plan** (tempo, key, metre,
length, language), an optional **ABC score**, then music tokens; a DiT and an
audio decoder render them. It sits beside ACE-Step on the same endpoint and
does not replace it.

It is selected by a model name containing `ace-music` / `acemusic`, or by
`"backend": "acemusic"` on the entry (needed when the path is a local
directory or the name says nothing):

```json
{
  "path": "ACE-Music/ACE-Music-V1-Flash",
  "alias": "ACE-Music",
  "backend": "acemusic",
  "model_type": "audio_gen_models",
  "capabilities": ["audio_generation", "music"],
  "load_mode": "on-request",
  "enabled": true
}
```

```bash
curl -s http://localhost:8000/v1/audio/generate \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"ACE-Music",
       "prompt":"Synth pop, bright female vocal, 118 BPM",
       "lyrics":"[Verse]\nNeon on the water\n\n[Chorus]\nStay a little longer",
       "duration":60, "seed":42}'
```

| field | ACE-Music | notes |
|---|---|---|
| `prompt` | required | the description: genre, instruments, voice, mood, tempo |
| `lyrics` | empty = instrumental | section tags (`[Verse]`, `[Chorus]`); upstream turns empty or tag-only lyrics into `[Instrumental]` itself |
| `duration` | the model decides | seconds, 0.08–600; without it the plan fits the length to the lyrics |
| `seed` | random | same seed = same song only with the same weights, precision and backend |
| `steps` | 15 (AB3) | DiT steps, 1–100 |
| `cfg_coef` | 1.0 | DiT guidance, 1–20 (sent as upstream's `cfg_scale`) |
| `abc` | true | write an ABC score before the music |
| `score` | — | an ABC score to follow (a cover); needs `K:` and one complete bar |
| `bpm`, `keyscale`, `timesignature` | from the plan | override the plan's tempo, key (`"A minor"`) and beats per bar |

As with ACE-Step, `duration` and `cfg_coef` are forwarded only when the client
sends them; the endpoint's shared defaults are MusicGen's. There is **no
language field**: upstream has no such control, the model detects the language
from the lyrics and writes it into the plan. Output is a WAV, 48 kHz stereo,
loudness-matched to −16 LUFS by upstream. Progress is reported in seconds of
audio rendered against the planned length, and a cancelled request stops the
song upstream.

## How it runs

Upstream ships two parts: a native program, `acemusic serve` (HTTP, queue, and
the launch plan chosen for the GPU), and a Python model executor it starts from
the interpreter named by `ACEMUSIC_PYTHON`. `codai/api/acemusic_worker.py`
drives that service over its **documented HTTP API** (upstream `docs/API.md`)
instead of wrapping the Python package in a service script: the HTTP API is
what upstream's own page, app and CLI use, the executor's stdin/stdout
protocol is internal, and the per-GPU plan (language-model precision, vLLM's
KV cache and memory share, staged or streamed) lives in the native service.

Installed on the first request, never into the server's venv:

- a **python 3.13** venv at `~/.coderai/acemusic_venv` (`CODERAI_ACEMUSIC_VENV`
  overrides; `/opt/coderai/acemusic_venv` or `/opt/coderai/venvs/acemusic` is
  used when an image bakes one) from `requirements-acemusic.txt`: the
  `acemusic` package at the commit of release v0.1.1 with its `pytorch` and
  `vllm` extras, pinned to the versions upstream's `uv.lock` resolves;
- the release's `acemusic` program for Linux x86-64, checked against a pinned
  SHA-256 and placed in that venv's `bin/` (`CODERAI_ACEMUSIC_BIN` names
  another copy). Program and package move together: they speak one protocol.

The service runs with `XDG_CONFIG_HOME`/`XDG_DATA_HOME` under
`~/.coderai/acemusic` (`CODERAI_ACEMUSIC_HOME`), so its settings and its song
library (`songs/`) stay out of the user's `~/.config`; its output goes to the
coderai log, prefixed `[acemusic]`; its update check at start is turned off; each song is deleted from
its library once coderai has the WAV.

Weights come through the HF cache. Only the language model that will load is
fetched (plus `dit/` and `decoder/`, not the drafter or the MLX folders), so
the program is asked first (`acemusic hardware --json`) which precision it
recommends for this GPU, and that precision is then passed as `--precision`.
The model page's switches override it: `load_in_8bit` → `int8`, `load_in_4bit`
→ `int4`; an entry `precision` of `bf16`, `int8`, `int4`, `fp8` or `mxfp8` is
honoured too. An offload strategy (`cpu`, `sequential`, `model`, `disk`) starts
it `--staged`: the language model finishes and leaves the GPU before the audio
models load. `args` on the entry is appended to `acemusic serve` as is, e.g.
`["--gpu-memory-utilization", "0.5"]` on a shared card. `service_url` (or
`CODERAI_ACEMUSIC_SERVICE_URL`) points at an `acemusic serve` running
elsewhere, reached through a tunnel since upstream binds loopback only.

The handle returns from loading only once `/api/info` reports `ready`, so the
VRAM measured across the load (recorded like any other model's) is the real
footprint; eviction calls `cleanup()`, which posts `/api/shutdown`, then
SIGTERM, then SIGKILL to the service process.

Lifetime and concurrency:

- The service runs in the **engine's own process group**, so when the front
  idle-stops or kills an engine its group signal reaches the service too; the
  service's model executor watches its parent and follows it down. A running
  service is counted in the engine's `services`, so the front does not
  idle-stop an engine that holds one. On the engine's own exit the services
  are stopped in parallel within ~22 s, inside the front's 30 s grace.
- A handle whose service is gone is not restarted behind the manager's back:
  the request is failed, or — when the audio-gen path notices first — the
  model is loaded again through the normal, measured route.
- A second request arriving while the first load is still warming waits for
  it. A port taken between choosing it and the service binding it is retried
  on a new port (three attempts).
- Installs take a file lock beside the venv (`.acemusic_venv.lock`), so two
  engines never pip-install or download into the same place at once. The
  venv and the binary record what they were built from in
  `.coderai-acemusic.json`: a change of `_PINS` or `RELEASE` reinstalls them,
  and a binary whose bytes no longer match its recorded hash is replaced.

## Licence

The weights are under the **ACE Music v1 Flash Community License** (TimeDomain,
Inc.); upstream's code is Apache-2.0. coderai downloads the weights at run time
and does not redistribute them, but whoever *serves* the model is the licensee
and should read the licence. In short:

- **Attribution**: a product or service that uses the model and is available to
  anyone beyond you and your employees must show "ACE Music" linked to
  https://acemusic.ai (in an API without its own interface: in its help or
  version output and its documentation, and on its project page).
- **Commercial use** is allowed below USD 500,000 annual revenue (of you and
  your affiliates, and of a business you host it for).
- **A music-generation service** — offering the model to others as an API,
  SDK, hosting service or site whose main purpose is generating music — needs
  a separate written licence from the licensor, whatever the revenue. Not
  needed for music generated inside a product whose main purpose is something
  else, for a production service where you direct each generation and deliver
  only finished outputs, or for a free non-monetised research or demo service.
- Anyone you let use it must be bound to terms at least as protective as the
  licence's restrictions and its Acceptable Use Policy (no imitating a real
  singer without consent, no training other models on its outputs, …), and a
  hosted service must offer a way to report infringing or abusive outputs.
