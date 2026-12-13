# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""ACE-Music V1 Flash worker: upstream's own service, in an isolated venv.

ACE Music V1 Flash (https://acemusic.ai) is a text-to-song model: a looped
language model writes a plan, an optional ABC score and music tokens, and a
DiT plus an audio decoder render them as 48 kHz stereo. Its weights are under
the ACE Music v1 Flash Community License; see docs/text-to-music.md.

Upstream ships it as two parts: a native program, ``acemusic serve`` (Rust:
HTTP, queue, song state, and the launch configuration chosen for the GPU),
and a Python model executor it starts from the interpreter named by
``ACEMUSIC_PYTHON``. This module drives that service over its documented HTTP
API (upstream docs/API.md) rather than wrapping the Python package in a
service script of its own, because:

* the HTTP API is upstream's public interface -- their page, desktop app and
  CLI all use it -- while the executor's stdin/stdout protocol is internal and
  ``python -m acemusic.generate`` is documented as a development tool that
  loads the models for every song;
* the per-GPU launch plan (language-model precision, vLLM's KV cache and
  memory share, staged or streamed) lives in the Rust service. A script of our
  own would have to restate that table and keep it in step with upstream.

So two artifacts are installed on first use, never into the server's venv:

* a python 3.13 venv holding the ``acemusic`` package, vLLM and its torch
  (requirements-acemusic.txt), and
* the released ``acemusic`` binary for Linux x86-64, checked against a pinned
  SHA-256 and placed in that venv's ``bin/``.

``AceMusic`` is the handle the audio-gen path caches as a 'model'; its
``cleanup()`` shuts the service down, which is what frees its VRAM when the
manager evicts it.
"""

import collections
import contextlib
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import tarfile
import tempfile
import threading
import time
from pathlib import Path

from codai.api.venv_env import clean_py_env

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REQUIREMENTS = _REPO_ROOT / "requirements-acemusic.txt"

#: Mirrors requirements-acemusic.txt for an install that does not carry the
#: file (the container mounts only codai/, tools/ and third_party/ over the
#: image). tests/test_acemusic_worker.py checks that the two agree.
_PINS = (
    "torch==2.14.0",
    "vllm==0.34.0",
    "transformers==5.20.2",
    "flash-linear-attention==0.6.0",
    "compressed-tensors==0.17.0",
    "acemusic[pytorch,vllm] @ https://github.com/ACE-Music/ACE-Music-V1-Flash/"
    "archive/bcd16f844619e1e64dbceabc0e8018a17cb61d8d.tar.gz",
)

#: The release whose binary is installed. It must match the package commit
#: pinned above: the two speak one engine protocol.
RELEASE = "v0.1.1"
_BINARY_URL = ("https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/download/"
               f"{RELEASE}/acemusic-linux-x86_64.tar.gz")
#: SHA-256 of that archive, as the release publishes it (acemusic-linux-x86_64
#: .tar.gz.sha256). Pinned here rather than fetched beside the archive, so a
#: replaced release asset is refused instead of trusted.
_BINARY_SHA256 = "9527e3f9fb7be101be0388cdec2b683f138517a66b14c2bb3eb0b5647df1cad0"

HF_REPO = "ACE-Music/ACE-Music-V1-Flash"
#: The credit the model's licence asks an API without its own interface to
#: show in its output and documentation (section 3, "Attribution link").
ATTRIBUTION = "ACE Music - https://acemusic.ai"

#: Upstream's language-model precisions and the model folder each one loads.
PRECISION_DIRS = {"bf16": "lm", "int8": "lm-int8", "int4": "lm-int4",
                  "fp8": "lm-fp8", "mxfp8": "lm-mxfp8"}
SAMPLE_RATE = 48000

_BAKED_VENVS = (Path("/opt/coderai/acemusic_venv"),
                Path("/opt/coderai/venvs/acemusic"))
_PY_VERSION = "3.13"
_POLL_SECONDS = 1.0

_lock = threading.RLock()
_services: dict = {}   # model_name -> {"proc", "port", "url"}
_bootstrapped = False


def _log(msg: str) -> None:
    print(f"[acemusic] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #

def _cfg(config, key, default=None):
    """A model-entry value, from the runtime kwargs or the raw entry under it.

    The audio-gen path hands over the runtime kwargs: the quantization switches
    and offload strategy are top level, everything else in the entry only under
    ``_raw_cfg``.
    """
    if not isinstance(config, dict):
        return default
    if config.get(key) is not None:
        return config[key]
    raw = config.get("_raw_cfg")
    if isinstance(raw, dict) and raw.get(key) is not None:
        return raw[key]
    return default


def lm_precision(config) -> str | None:
    """The language-model precision this entry asks for, or None for upstream's.

    The quantization switches every model page has come first, so ACE-Music is
    driven like any other model; an explicit ``precision`` naming one of
    upstream's (bf16, int8, int4, fp8, mxfp8) is honoured next. Anything else
    -- "auto", or a dtype such as "f16" meant for another kind of model --
    leaves the choice to upstream's plan for the GPU.
    """
    if _cfg(config, "load_in_4bit"):
        return "int4"
    if _cfg(config, "load_in_8bit"):
        return "int8"
    p = str(_cfg(config, "precision") or "").strip().lower()
    return p if p in PRECISION_DIRS else None


def resolve_venv_dir() -> Path:
    explicit = os.environ.get("CODERAI_ACEMUSIC_VENV")
    if explicit:
        return Path(explicit)
    for baked in _BAKED_VENVS:
        if (baked / "bin").exists():
            return baked
    return Path(os.path.expanduser("~/.coderai/acemusic_venv"))


def state_dir() -> Path:
    """Where the service keeps its settings, log and songs: never ~/.config."""
    explicit = os.environ.get("CODERAI_ACEMUSIC_HOME")
    return Path(explicit) if explicit else Path(
        os.path.expanduser("~/.coderai/acemusic"))


def _venv_python(venv: Path) -> Path:
    return venv / "bin" / "python"


# --------------------------------------------------------------------------- #
# the venv
# --------------------------------------------------------------------------- #

def _pip_ok(py: Path) -> bool:
    """Does the venv import what the model executor needs?

    clean_py_env() for the same reason as every foreign interpreter here: an
    inherited PYTHONHOME kills it before a byte runs, which reads exactly like
    missing packages.
    """
    try:
        r = subprocess.run(
            [str(py), "-c", "import acemusic.engine, torch, vllm, soundfile"],
            capture_output=True, env=clean_py_env())
        if r.returncode != 0:
            why = (r.stderr or r.stdout or b"").decode(errors="replace").strip()
            _log(f"venv at {py} is not usable: {why[-400:]}")
        return r.returncode == 0
    except Exception as exc:
        _log(f"could not probe the venv at {py}: {exc}")
        return False


def _uv() -> str | None:
    return shutil.which("uv") or next(
        (p for p in (os.path.expanduser("~/.local/bin/uv"), "/usr/local/bin/uv")
         if os.path.isfile(p)), None)


def _create_venv(venv: Path) -> None:
    venv.parent.mkdir(parents=True, exist_ok=True)
    base = shutil.which(f"python{_PY_VERSION}")
    errors = []
    if base:
        r = subprocess.run([base, "-m", "venv", str(venv)],
                           capture_output=True, text=True, env=clean_py_env())
        if r.returncode == 0:
            return
        errors.append(f"python{_PY_VERSION} -m venv: "
                      f"{(r.stderr or r.stdout).strip()[:300]}")
    else:
        errors.append(f"no python{_PY_VERSION} on PATH")
    uv = _uv()
    if uv:
        r = subprocess.run([uv, "venv", "--python", _PY_VERSION, str(venv)],
                           capture_output=True, text=True, env=clean_py_env())
        if r.returncode == 0:
            return
        errors.append(f"uv venv: {(r.stderr or r.stdout).strip()[:300]}")
    else:
        errors.append("uv not found")
    raise RuntimeError(f"could not create a python {_PY_VERSION} venv at {venv}: "
                       + "; ".join(errors))


def install_command(py: Path, uv: str | None) -> list:
    """The install command for the venv: uv when there is one, else pip."""
    from codai.api.venv_env import pip_install_args
    args = pip_install_args(_REQUIREMENTS, _PINS)
    if uv:
        return [uv, "pip", "install", "--python", str(py),
                "--index-strategy", "unsafe-best-match"] + args
    return [str(py), "-m", "pip", "install"] + args


def _install(py: Path) -> None:
    _log("installing ACE-Music into its isolated venv "
         "(first run downloads several GB: torch, vLLM) ...")
    uv = _uv()
    if uv:
        r = subprocess.run(install_command(py, uv), capture_output=True,
                           text=True, env=clean_py_env())
        if r.returncode == 0:
            return
        _log(f"uv pip install failed, falling back to pip: "
             f"{(r.stderr or r.stdout).strip()[-600:]}")
    env = clean_py_env()
    subprocess.run([str(py), "-m", "pip", "install", "-U", "pip"], check=True, env=env)
    subprocess.run(install_command(py, None), check=True, env=env)


def pins_digest() -> str:
    """Identifies what the venv was built from: a change of pins means rebuild."""
    return hashlib.sha256("\n".join(_PINS).encode()).hexdigest()


def _stamp_path(venv: Path) -> Path:
    return Path(venv) / ".coderai-acemusic.json"


def read_stamp(venv: Path) -> dict:
    try:
        return json.loads(_stamp_path(venv).read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def write_stamp(venv: Path, **fields) -> None:
    """Merge ``fields`` into the stamp, atomically (a temp file, then rename)."""
    data = read_stamp(venv)
    data.update(fields)
    path = _stamp_path(venv)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".stamp.", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def install_lock(venv: Path):
    """An exclusive file lock across PROCESSES for installing into ``venv``.

    Several engines can reach a first ACE-Music request at once; without it
    two pip runs share one site-packages and two downloads race to one
    binary. Taken beside the venv (``.<name>.lock``) so it exists before the
    venv does. Where that directory cannot be written (a baked, read-only
    image) nothing is installed anyway, so the lock is skipped.
    """
    import fcntl
    venv = Path(venv)
    path = venv.parent / f".{venv.name}.lock"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(path, "a+")
    except OSError as exc:
        _log(f"no install lock at {path} ({exc}); continuing without it")
        yield
        return
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def venv_is_current(venv: Path) -> bool:
    """Was this venv built from today's pins?

    A venv without a stamp predates stamping: stale when it can be rebuilt,
    accepted as it is when it cannot (a baked, read-only image -- which should
    bake the stamp with it).
    """
    stamp = read_stamp(venv)
    if "pins" in stamp:
        return stamp["pins"] == pins_digest()
    return not os.access(str(venv), os.W_OK)


def _bootstrap_venv() -> Path:
    global _bootstrapped
    venv = resolve_venv_dir()
    py = _venv_python(venv)
    if _bootstrapped and py.exists() and venv_is_current(venv):
        return py
    with install_lock(venv):
        # Re-checked under the lock: another process may have just built it.
        current = py.exists() and venv_is_current(venv)
        if current and _pip_ok(py):
            _bootstrapped = True
            return py
        if not py.exists():
            _log(f"creating isolated python {_PY_VERSION} venv at {venv} ...")
            _create_venv(venv)
        elif not current:
            _log(f"venv at {venv} was built from other pins (release {RELEASE} "
                 f"needs these); reinstalling")
        _install(py)
        if not _pip_ok(py):
            raise RuntimeError("ACE-Music venv install did not yield importable deps "
                               "(acemusic.engine, torch, vllm, soundfile)")
        write_stamp(venv, pins=pins_digest(), release=RELEASE)
    _bootstrapped = True
    return py


# --------------------------------------------------------------------------- #
# the binary
# --------------------------------------------------------------------------- #

def binary_path(venv: Path) -> Path:
    explicit = os.environ.get("CODERAI_ACEMUSIC_BIN")
    return Path(explicit) if explicit else venv / "bin" / "acemusic"


def install_binary(dest: Path, url: str = _BINARY_URL,
                   sha256: str = _BINARY_SHA256, fetch=None) -> Path:
    """Download the release archive, check its SHA-256, extract ``acemusic``.

    ``fetch(url, path)`` writes the archive to ``path`` (injectable for tests).
    Only the one regular file named ``acemusic`` is taken from the archive,
    whatever else it holds and however its members are named. The program is
    written to a temp file of this process's own (mkstemp) beside ``dest``
    and renamed over it, so a reader never sees half a binary; callers hold
    :func:`install_lock` so two installers never interleave.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if fetch is None:
        def fetch(u, p):
            import urllib.request
            with urllib.request.urlopen(u, timeout=120) as r, open(p, "wb") as f:
                shutil.copyfileobj(r, f)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "acemusic.tar.gz"
        _log(f"downloading the acemusic {RELEASE} program from {url}")
        fetch(url, str(archive))
        digest = file_sha256(archive)
        if digest != sha256:
            raise RuntimeError(f"acemusic archive checksum mismatch: got {digest}, "
                               f"expected {sha256} ({url})")
        with tarfile.open(archive, "r:gz") as tar:
            member = next((m for m in tar.getmembers()
                           if m.isfile() and Path(m.name).name == "acemusic"), None)
            if member is None:
                raise RuntimeError(f"no 'acemusic' program in {url}")
            src = tar.extractfile(member)
            fd, part = tempfile.mkstemp(dir=str(dest.parent),
                                        prefix=f".{dest.name}.", suffix=".part")
            try:
                with os.fdopen(fd, "wb") as out:
                    shutil.copyfileobj(src, out)
                os.chmod(part, 0o755)
                os.replace(part, dest)
            except BaseException:
                try:
                    os.unlink(part)
                except OSError:
                    pass
                raise
    return dest


def binary_is_current(venv: Path, path: Path) -> bool:
    """The installed program is this RELEASE's, byte for byte as installed."""
    if not (path.is_file() and os.access(path, os.X_OK)):
        return False
    stamp = read_stamp(venv)
    if "binary_sha256" not in stamp:
        # Predates stamping: reinstall when we can, accept when we cannot.
        return not os.access(str(path.parent), os.W_OK)
    return (stamp.get("binary_release") == RELEASE
            and stamp.get("archive_sha256") == _BINARY_SHA256
            and stamp["binary_sha256"] == file_sha256(path))


def _ensure_binary(venv: Path) -> Path:
    path = binary_path(venv)
    if os.environ.get("CODERAI_ACEMUSIC_BIN"):
        if path.is_file() and os.access(path, os.X_OK):
            return path
        raise RuntimeError(f"CODERAI_ACEMUSIC_BIN={path} is not an executable file")
    if binary_is_current(venv, path):
        return path
    with install_lock(venv):
        if binary_is_current(venv, path):
            return path
        if path.exists():
            _log(f"{path} is not the {RELEASE} program; reinstalling")
        install_binary(path)
        write_stamp(venv, binary_release=RELEASE, archive_sha256=_BINARY_SHA256,
                    binary_sha256=file_sha256(path))
    return path


# --------------------------------------------------------------------------- #
# the service
# --------------------------------------------------------------------------- #

def service_env(py: Path, state: Path, config=None, base=None) -> dict:
    """The environment ``acemusic`` runs in.

    ACEMUSIC_PYTHON names the executor interpreter and stops upstream's own
    ``setup`` from preparing a managed environment of its own. XDG_CONFIG_HOME
    and XDG_DATA_HOME keep its settings, log and data under coderai's state
    directory instead of the user's ~/.config.
    """
    env = clean_py_env(base)
    try:
        from codai.hf_cache import child_env as _hf_child_env
        env = _hf_child_env(env)
    except Exception:
        pass
    env["ACEMUSIC_PYTHON"] = str(py)
    env["XDG_CONFIG_HOME"] = str(state / "config")
    env["XDG_DATA_HOME"] = str(state / "data")
    gpu = _cfg(config, "gpu_device")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


def write_settings(state: Path) -> Path:
    """Turn the service's update check at start off, keeping other settings.

    A server should not reach the network on its own to ask whether a newer
    release exists; ``check_updates: false`` is upstream's switch for that.
    """
    path = state / "config" / "acemusic" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8")) or {}
        except Exception:
            data = {}
    if data.get("check_updates") is not False:
        data["check_updates"] = False
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def recommended_precision(binary: Path, env: dict) -> str | None:
    """Upstream's precision for this GPU (``acemusic hardware --json``), or None.

    Asked so that the download and the launch agree: only the language model
    the service will load is fetched, and it is then passed as --precision.
    """
    try:
        r = subprocess.run([str(binary), "hardware", "--json"], capture_output=True,
                           text=True, env=env, timeout=60)
        p = str(((json.loads(r.stdout or "{}").get("recommended") or {})
                 .get("precision") or "")).lower()
        return p if p in PRECISION_DIRS else None
    except Exception as exc:
        _log(f"could not read the recommended precision: {exc}")
        return None


def allow_patterns(precision: str | None) -> list:
    """The files of the HF repo the service needs for this precision.

    Not the drafter (vLLM runs without it by default) nor the MLX folders.
    With no precision known, the three an NVIDIA card can fall back through.
    """
    dirs = ([PRECISION_DIRS[precision]] if precision in PRECISION_DIRS
            else ["lm", "lm-int8", "lm-int4"])
    return ["config.json", "LICENSE", "dit/*", "decoder/*"] + [f"{d}/*" for d in dirs]


def _has_weights(root: Path, precision: str | None) -> bool:
    need = [root / "dit" / "weights.safetensors",
            root / "decoder" / "weights.safetensors"]
    if precision in PRECISION_DIRS:
        need.append(root / PRECISION_DIRS[precision] / "model.safetensors")
    else:
        if not any((root / d / "model.safetensors").exists()
                   for d in ("lm", "lm-int8", "lm-int4")):
            return False
    return all(p.exists() for p in need)


def models_dir(model_name: str, config, precision: str | None) -> str:
    """A local folder holding lm*/, dit/ and decoder/, downloading what is missing.

    A configured local directory is used as it is. Otherwise the repo id (the
    entry's path, else the model name, else upstream's repo) is resolved
    through the HF cache, so the weights live where every other model's do.
    """
    for key in ("models_dir", "checkpoint_dir", "path", "model_path"):
        v = _cfg(config, key)
        if v and os.path.isdir(str(v)):
            return str(v)
    repo = next((str(v) for v in (_cfg(config, "path"), model_name)
                 if v and "/" in str(v) and not str(v).startswith(("/", "."))),
                HF_REPO)
    from huggingface_hub import snapshot_download
    patterns = allow_patterns(precision)
    try:
        local = snapshot_download(repo, allow_patterns=patterns, local_files_only=True)
        if _has_weights(Path(local), precision):
            return local
    except Exception:
        pass
    _log(f"downloading {repo} ({', '.join(patterns)})")
    return snapshot_download(repo, allow_patterns=patterns)


def serve_command(binary: Path, models: str, out: Path, port: int,
                  precision: str | None = None, staged: bool = False,
                  extra=None) -> list:
    cmd = [str(binary), "serve", "--port", str(port),
           "--models", str(models), "--out", str(out)]
    if precision:
        cmd += ["--precision", precision]
    if staged:
        cmd.append("--staged")
    cmd += [str(a) for a in (extra or [])]
    return cmd


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _pump_logs(proc, tail):
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            tail.append(line)
            _log(line)


def _readiness(url: str) -> str | None:
    """``readiness`` from /api/info: warming, ready, failed, cold; None if no answer."""
    import requests
    try:
        r = requests.get(url + "/api/info", timeout=3)
        return str(r.json().get("readiness") or "") or None
    except Exception:
        return None


def _is_acemusic(url: str) -> bool:
    import requests
    try:
        r = requests.get(url + "/api/identity", timeout=3)
        return r.ok and r.json().get("service") == "acemusic"
    except Exception:
        return False


def ensure_service(model_name: str, config: dict = None,
                   ready_timeout: float = 3600.0) -> str:
    config = config or {}
    # `service_url`: an `acemusic serve` running elsewhere (reached through a
    # tunnel: upstream binds loopback only). Nothing is installed or spawned.
    remote = str(_cfg(config, "service_url")
                 or os.environ.get("CODERAI_ACEMUSIC_SERVICE_URL") or "").strip()
    if remote:
        remote = remote.rstrip("/")
        if not _is_acemusic(remote):
            raise RuntimeError(f"configured service_url {remote} is not an acemusic service")
        _log(f"using the configured remote service at {remote}")
        return remote

    with _lock:
        svc = _services.get(model_name)
        if svc and svc["proc"].poll() is None:
            if _readiness(svc["url"]) == "ready":
                return svc["url"]
            # Alive but not ready: another caller's first load, still warming.
            # Wait for it -- killing it would throw away its load and start a
            # second one that then races the first for the same VRAM.
        else:
            if svc:
                _services.pop(model_name, None)
            py = _bootstrap_venv()
            binary = _ensure_binary(resolve_venv_dir())
            state = state_dir()
            write_settings(state)
            env = service_env(py, state, config)
            precision = lm_precision(config) or recommended_precision(binary, env)
            models = models_dir(model_name, config, precision)
            out = state / "songs"
            out.mkdir(parents=True, exist_ok=True)
            staged = str(_cfg(config, "offload_strategy") or "") in (
                "cpu", "sequential", "model", "disk")
            launch = {"binary": binary, "models": models, "out": out,
                      "precision": precision, "staged": staged,
                      "extra": _cfg(config, "args"), "env": env, "cwd": str(state)}
            svc = _spawn(model_name, launch)
    return _wait_ready(model_name, svc, ready_timeout)


#: How many times a service that lost its port to another program (between
#: _free_port() closing the probe socket and the service binding) is started
#: again on a fresh port before the failure is reported.
_PORT_ATTEMPTS = 3
_PORT_IN_USE = ("address already in use", "addrinuse", "port in use",
                "is in use", "os error 98")


def _lost_port(tail) -> bool:
    text = " ".join(tail).lower()
    return any(k in text for k in _PORT_IN_USE)


def _spawn(model_name: str, launch: dict, attempt: int = 1) -> dict:
    """Start ``acemusic serve`` on a fresh port and register it. Call under _lock.

    The service stays in THIS process's process group (no new session), as
    the other isolated workers do: when the front stops an idle engine it
    signals the engine's whole group, and that reaches the service too. The
    service's own model executor sits in a group of its own and watches its
    parent, so it follows the service down even when the service is killed.
    """
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    cmd = serve_command(launch["binary"], launch["models"], launch["out"], port,
                        launch["precision"], launch["staged"], launch["extra"])
    _log(f"starting {ATTRIBUTION}: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=launch["env"],
                            cwd=launch["cwd"])
    tail = collections.deque(maxlen=15)
    threading.Thread(target=_pump_logs, args=(proc, tail), daemon=True).start()
    svc = {"proc": proc, "port": port, "url": url, "tail": tail,
           "launch": launch, "attempt": attempt}
    _services[model_name] = svc
    return svc


def _wait_ready(model_name: str, svc: dict, ready_timeout: float) -> str:
    """Return once the service reports ``ready``: models loaded and warmed.

    coderai measures a model's VRAM across the load, and that window closes
    here. Several callers may wait on one service; each follows the entry in
    _services, so a respawn on a new port is picked up by all of them.
    """
    def _tail_msg(s):
        joined = " | ".join(l.strip()[:300] for l in list(s.get("tail") or ()) if l.strip())
        return f". Last output: {joined}" if joined else ""

    deadline = time.time() + ready_timeout
    while time.time() < deadline:
        with _lock:
            cur = _services.get(model_name)
            if cur is not None and cur is not svc:
                svc = cur                 # replaced (respawned) by another waiter
            proc = svc["proc"]
            if proc.poll() is not None:
                time.sleep(0.2)           # let the log pump catch the last lines
                if (svc.get("launch") and svc.get("attempt", 1) < _PORT_ATTEMPTS
                        and _lost_port(svc.get("tail") or ())):
                    _log(f"port {svc['port']} was taken before the service bound "
                         f"it; starting again on another")
                    svc = _spawn(model_name, svc["launch"], svc.get("attempt", 1) + 1)
                    continue
                if _services.get(model_name) is svc:
                    _services.pop(model_name, None)
                raise RuntimeError(f"ACE-Music service exited (code {proc.returncode}) "
                                   f"before ready" + _tail_msg(svc))
        state_now = _readiness(svc["url"])
        if state_now == "ready":
            _log(f"service ready for {model_name} at {svc['url']}")
            return svc["url"]
        if state_now == "failed":
            msg = _tail_msg(svc)
            stop_service(model_name)
            out = (svc.get("launch") or {}).get("out", "the songs folder")
            raise RuntimeError("ACE-Music service failed to load its models "
                               "(its output is in this log, prefixed [acemusic]; "
                               f"model-process logs under {out})" + msg)
        time.sleep(2)
    msg = _tail_msg(svc)
    stop_service(model_name)
    raise RuntimeError(f"ACE-Music service for {model_name} did not become ready" + msg)


#: Waits for a stop: (after /api/shutdown, after SIGTERM, after SIGKILL).
#: Eviction can afford upstream's own 30 s save-and-exit; an engine that is
#: itself being stopped has 30 s in all before the front SIGKILLs its group,
#: so stop_all() fits inside that.
_STOP_WAITS = (35.0, 15.0, 5.0)
_STOP_ALL_WAITS = (12.0, 8.0, 2.0)


def stop_service(model_name: str, waits=None) -> None:
    """Shut the service down and free its VRAM.

    POST /api/shutdown first: the service then saves, ends its model processes
    and exits. SIGTERM is its other graceful path; SIGKILL the last resort.
    Signals go to the service process only: it shares the ENGINE's process
    group, so a group signal here would hit the engine itself.
    """
    waits = waits or _STOP_WAITS
    with _lock:
        svc = _services.pop(model_name, None)
    if not svc:
        return
    proc = svc["proc"]
    if proc.poll() is None:
        try:
            import requests
            requests.post(svc["url"] + "/api/shutdown", json={},
                          timeout=min(5.0, waits[0]))
        except Exception:
            pass
        try:
            proc.wait(timeout=waits[0])
        except Exception:
            pass
    for sig, wait in ((signal.SIGTERM, waits[1]), (signal.SIGKILL, waits[2])):
        if proc.poll() is not None:
            break
        try:
            proc.send_signal(sig)
        except Exception:
            pass
        try:
            proc.wait(timeout=wait)
        except Exception:
            pass
    _log(f"service for {model_name} stopped")


def stop_all() -> None:
    """Stop every service at once, so the total stays within one service's waits."""
    threads = [threading.Thread(target=stop_service, args=(name, _STOP_ALL_WAITS),
                                daemon=True)
               for name in list(_services.keys())]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=sum(_STOP_ALL_WAITS) + 2)


# --------------------------------------------------------------------------- #
# a song
# --------------------------------------------------------------------------- #

def session_body(*, prompt: str, lyrics: str = "", duration=None, seed=None,
                 steps=None, cfg_scale=None, abc=None, score=None, bpm=None,
                 keyscale=None, timesignature=None) -> dict:
    """The POST /api/sessions body. Only what was given: upstream's defaults
    are its evaluated recipe, and a field left out keeps them.

    ``streaming`` is off: coderai returns a finished file, so rendering once at
    the end costs nothing and skips the window seams.
    """
    caption = (prompt or "").strip()
    if not caption:
        raise ValueError("ACE-Music needs a prompt (the song's description)")
    body = {"caption": caption, "lyrics": (lyrics or "").strip(), "streaming": False}
    if duration is not None:
        body["duration"] = float(duration)
    if seed is not None:
        body["seed"] = int(seed)
    if steps is not None:
        body["steps"] = int(steps)
    if cfg_scale is not None:
        body["cfg_scale"] = float(cfg_scale)
    if score:
        body["score"] = str(score)
    if abc is not None:
        body["abc"] = bool(abc)
    if bpm is not None:
        body["bpm"] = float(bpm)
    if keyscale:
        body["keyscale"] = str(keyscale)
    if timesignature not in (None, ""):
        body["timesignature"] = timesignature
    return body


def _error_text(resp) -> str:
    try:
        return str(resp.json().get("error") or resp.text)[:300]
    except Exception:
        return (getattr(resp, "text", "") or "")[:300]


class AceMusic:
    """The ACE-Music handle the audio-gen path caches as a 'model'.

    ``generate`` returns finished WAV bytes (48 kHz stereo, loudness-matched to
    -16 LUFS by upstream). ``cleanup()`` is what the manager calls on eviction.
    """

    def __init__(self, model_name: str, config: dict = None, http=None):
        self.model_name = model_name
        self.config = config or {}
        self._http = http
        self.url = ensure_service(model_name, self.config)

    @property
    def http(self):
        if self._http is None:
            import requests
            self._http = requests
        return self._http

    def _start(self, body):
        try:
            return self.http.post(self.url + "/api/sessions", json=body, timeout=60)
        except Exception as exc:
            if not _is_connection_error(exc):
                raise
            # The service is gone -- evicted, or crashed. It is NOT started
            # again from here: that would load the models behind the manager's
            # back, after it freed their VRAM for something else. The handle
            # is stale; the manager loads a fresh one on the next request.
            raise RuntimeError(
                f"the ACE-Music service at {self.url} is not running (it was "
                f"stopped or evicted); load the model again") from exc

    def generate(self, *, prompt: str, lyrics: str = "", duration=None, seed=None,
                 steps=None, cfg_scale=None, abc=None, score=None, bpm=None,
                 keyscale=None, timesignature=None, on_progress=None,
                 check_cancelled=None, timeout: float = 3600.0) -> bytes:
        body = session_body(prompt=prompt, lyrics=lyrics, duration=duration,
                            seed=seed, steps=steps, cfg_scale=cfg_scale, abc=abc,
                            score=score, bpm=bpm, keyscale=keyscale,
                            timesignature=timesignature)
        resp = self._start(body)
        if resp.status_code not in (200, 201, 202):
            raise RuntimeError(f"ACE-Music rejected the request "
                               f"({resp.status_code}): {_error_text(resp)}")
        sid = resp.json().get("id")
        if not sid:
            raise RuntimeError(f"ACE-Music answered without a song id: {resp.text[:300]}")
        base = f"{self.url}/api/sessions/{sid}"
        try:
            self._wait(base, on_progress, check_cancelled, timeout)
            audio = self.http.get(base + "/wav", timeout=300)
            if audio.status_code != 200:
                raise RuntimeError(f"ACE-Music could not export the song "
                                   f"({audio.status_code}): {_error_text(audio)}")
            if not audio.content:
                raise RuntimeError("ACE-Music returned an empty audio file")
            return audio.content
        finally:
            self._forget(sid)

    def _wait(self, base, on_progress, check_cancelled, timeout):
        seen, total, done, last_error = 0, None, 0.0, ""
        deadline = time.time() + timeout
        while True:
            if check_cancelled is not None:
                try:
                    check_cancelled()
                except BaseException:
                    self._stop(base)
                    raise
            if time.time() > deadline:
                self._stop(base)
                raise RuntimeError(f"ACE-Music song did not finish in {timeout:.0f} s")
            r = self.http.get(f"{base}/events?since={seen}", timeout=30)
            if r.status_code != 200:
                # Stop the song first: left running it would go on holding
                # the service's queue and GPU for a result nobody collects.
                self._stop(base)
                raise RuntimeError(f"ACE-Music events failed ({r.status_code}): "
                                   f"{_error_text(r)}")
            page = r.json()
            for ev in page.get("events") or []:
                seen = max(seen, int(ev.get("seq") or 0))
                kind = ev.get("event")
                if kind == "metadata":
                    d = (ev.get("metadata") or {}).get("duration")
                    total = float(d) if d else total
                elif kind == "audio":
                    rate = float(ev.get("sample_rate") or SAMPLE_RATE)
                    done = float(ev.get("end") or 0) / rate
                elif kind == "error":
                    last_error = str(ev.get("message") or last_error)
            if on_progress is not None:
                try:
                    on_progress(done, total)
                except Exception:
                    pass
            status = page.get("status")
            if status == "complete":
                return
            if status in ("failed", "stopped", "paused"):
                raise RuntimeError(f"ACE-Music song {status}: "
                                   f"{last_error or 'no error was reported'}")
            time.sleep(_POLL_SECONDS)

    def _stop(self, base):
        try:
            self.http.post(base + "/stop", json={}, timeout=10)
        except Exception:
            pass

    def _forget(self, sid):
        """Delete the song from the service's library: coderai keeps its own copy."""
        try:
            self.http.post(self.url + "/api/library",
                           json={"action": "delete_song", "id": sid}, timeout=10)
        except Exception:
            pass

    def alive(self) -> bool:
        """Is the service this handle talks to still there?

        A handle outlives its service when the service crashes or is stopped
        from elsewhere; the audio-gen path then loads a new one through its
        normal, VRAM-measured route instead of using this one.
        """
        with _lock:
            svc = _services.get(self.model_name)
        if svc is None:
            # A remote service_url has no local entry.
            return not self.url.startswith("http://127.0.0.1:")
        return svc["proc"].poll() is None and svc["url"] == self.url

    def cleanup(self):
        try:
            stop_service(self.model_name)
        except Exception:
            pass


def _is_connection_error(exc) -> bool:
    try:
        import requests
        return isinstance(exc, (requests.ConnectionError, requests.Timeout))
    except Exception:
        return False


import atexit as _atexit
_atexit.register(stop_all)
