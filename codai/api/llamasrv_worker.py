# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""Fully-managed ``llama-server`` worker -- llama.cpp's own HTTP server, as a
subprocess, alongside the in-process llama-cpp-python path rather than instead
of it.

Why both. coderai serves GGUF through llama-cpp-python: ``libllama`` in-process,
which is the right default -- no second process, no port, no copy of the weights
in another address space. What it cannot reach is anything llama.cpp implements
*outside* the library. Speculative decoding is the one that matters: the
draft-and-verify loop lives in ``common/speculative.cpp``, and ``common`` is a
static library linked by the CLI tools, not part of ``libllama``. So a tree whose
headline feature is drafting can be driven only by running its server. The second
thing the server has is real slots (``-np``) with continuous batching, where the
in-process path serialises on a per-instance generation lock.

Lifecycle, mirroring :mod:`codai.api.ds4_worker`:

* :func:`ensure_built` materialises the chosen llama.cpp source tree and cmake-builds
  the ``llama-server`` target (idempotent -- it returns at once once the binary is there).
* :func:`ensure_service` launches it on a free loopback port with a per-launch bearer,
  waits for ``/health``, and returns the base URL.
* :func:`stop_service` is called from ``LlamaSrvBackend.cleanup()``, so the model
  manager's normal eviction tears the process down.

Which llama.cpp gets built is :attr:`LlamaSrvConfig.tree`:

``bindings``
    The tree vendored inside the installed llama-cpp-python sdist -- byte-identical
    to what the in-process path runs. This is deliberately the default: the server
    and the bindings are then one engine with two front ends, a GGUF behaves the
    same through either, and the only difference is batching. It is also what
    ``packaging/build-rpc-server.sh`` does, for the same no-version-skew reason.
``repo``
    ``repo_url`` at ``git_ref`` -- a fork. Tuned forks exist (and are the reason this
    backend has a ``tree`` knob at all), but they carry two hazards this module
    refuses to paper over: an undocumented upstream base, and a tuning target that
    is one GPU architecture. Hence the pinned ref and the architecture gate below.

Deliberately NOT done here: this binary is never registered as a ggml RPC peer.
The RPC protocol is versioned and a client and server from different llama.cpp
commits refuse each other, so :mod:`codai.backends.ggml_rpc` must keep talking to
the ``rpc-server`` built from the bindings' own tree -- see the header of
``packaging/build-rpc-server.sh``. A fork's tree is a different tree.
"""

import collections
import os
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

_lock = threading.RLock()
#: svc_key -> {"proc", "port", "url", "key"}. Keyed by the GGUF being served, so
#: two models pinned here each get their own server rather than fighting over one.
_services: dict = {}

#: The cmake target and the binary it produces.
_TARGET = "llama-server"


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------

def default_install_dir() -> Path:
    return Path(os.environ.get("CODERAI_LLAMASRV_DIR")
                or os.path.expanduser("~/.coderai/llamasrv"))


def _install_dir(cfg) -> Path:
    """Where this tree's source and build live.

    Per-tree, so switching ``tree`` (or bumping ``git_ref``) builds beside the old
    one instead of over it: a half-overwritten build directory is the kind of
    breakage that looks like a broken fork rather than a dirty tree.
    """
    base = (Path(cfg.install_dir).expanduser() if getattr(cfg, "install_dir", None)
            else default_install_dir())
    return base / _tree_slug(cfg)


def _tree_slug(cfg) -> str:
    tree = (getattr(cfg, "tree", "bindings") or "bindings").strip().lower()
    if tree != "repo":
        return "bindings"
    ref = (getattr(cfg, "git_ref", "") or "").strip() or "unpinned"
    url = (getattr(cfg, "repo_url", "") or "").strip()
    name = url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git") or "repo"
    safe = "".join(c if (c.isalnum() or c in "-._") else "-" for c in f"{name}-{ref}")
    return safe[:80]


def bin_env_var(cfg) -> str:
    """The env var naming a PREBUILT binary for this engine.

    Per engine: an image bakes stock llama.cpp and a fork as two binaries, and
    one variable for both would silently serve whichever was baked last to
    every pinned model, defeating the split."""
    return f"CODERAI_{engine_key(cfg).upper()}_BIN"


def bin_env_vars(cfg) -> tuple:
    """Every env var that may name this engine's prebuilt binary, best first.

    An engine that was renamed keeps answering to its old variable: the name is
    derived from the engine key, so a rename silently stops an IMAGE from being
    found -- the pod would try to build the fork from source at runtime, in a
    runtime image with no CUDA toolchain, and fail long after the rename looked
    successful everywhere else.
    """
    names = [bin_env_var(cfg)]
    for old in getattr(cfg, "LEGACY_ENGINE_KEYS", ()) or ():
        names.append(f"CODERAI_{str(old).upper()}_BIN")
    return tuple(names)


def _env_bin_for(cfg) -> str:
    """The prebuilt binary this engine was given, from any of its env vars."""
    if cfg is None:
        return ""
    for var in bin_env_vars(cfg):
        val = (os.environ.get(var) or "").strip()
        if val:
            return val
    return ""


def _server_bin(install_dir: Path, cfg=None) -> Path:
    """Where the binary is.

    ``CODERAI_LLAMASRV_BIN`` wins: a capability image compiles ``llama-server``
    at image build time (with the CUDA toolchain, which the runtime image does
    not carry), so a pod must be told where it landed rather than deriving a
    path from a tree slug the image's build args chose. With it set, nothing is
    ever fetched or built on the pod.
    """
    env = _env_bin_for(cfg)
    if not env:
        # Back-compat: the single-engine variable, which named the stock server.
        env = (os.environ.get("CODERAI_LLAMASRV_BIN") or "").strip() \
            if (cfg is None or engine_key(cfg) == "llamasrv") else ""
    if env:
        return Path(env).expanduser()
    return install_dir / "build" / "bin" / _TARGET


# ---------------------------------------------------------------------------
# CUDA architecture
# ---------------------------------------------------------------------------

def resolve_architectures(cfg) -> Tuple[str, List[str]]:
    """``(cmake_arch_string, host_capabilities)`` for this build.

    Blank ``cuda_architectures`` means "whatever this box has", which is what you
    want on a workstation and on a rented pod alike. An explicit value is honoured
    as given -- and then checked against the host, because a tree tuned for one
    architecture aimed at a card it was never tested on does not fail cleanly: it
    builds, it loads, and it answers. ``require_matching_arch`` is on by default
    for exactly that reason.

    Returns ``("", caps)`` when there is no CUDA at all, which the caller turns
    into a CPU build rather than an error.
    """
    from codai.backends import gpu_probe
    caps = gpu_probe.compute_capabilities()
    want = (getattr(cfg, "cuda_architectures", "") or "").strip()

    if not want:
        if not caps:
            return "", caps
        # Collapse duplicates, keep order: two 3090s are one SASS target.
        seen, uniq = set(), []
        for c in caps:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        return ";".join(uniq), caps

    asked = [a.strip() for a in want.replace(",", ";").split(";") if a.strip()]
    if getattr(cfg, "require_matching_arch", True):
        if not caps:
            raise RuntimeError(
                f"llamasrv.cuda_architectures is {want!r} but no CUDA card could be "
                "probed on this host, so the build cannot be checked against one. "
                "Install/repair the driver, or set require_matching_arch false to "
                "build anyway.")
        if not (set(asked) & set(caps)):
            raise RuntimeError(
                f"llamasrv.cuda_architectures is {want!r} but this host's cards are "
                f"{', '.join('sm_' + c for c in caps)}. A tree tuned for another "
                "architecture can load and answer with degraded or wrong output "
                "rather than failing, so this is refused. Set the right "
                "architecture, or require_matching_arch false to override.")
    return ";".join(asked), caps


# ---------------------------------------------------------------------------
# source trees
# ---------------------------------------------------------------------------

def _run_logged(cmd, cwd, label, tail, env=None):
    """Run a subprocess, streaming its output with a ``[llamasrv]`` prefix into ``tail``."""
    print(f"[llamasrv] $ {' '.join(str(c) for c in cmd)}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            tail.append(line)
            print(f"[llamasrv] {line}", flush=True)
    proc.wait()
    if proc.returncode != 0:
        joined = " | ".join(l.strip()[:300] for l in list(tail) if l.strip())
        raise RuntimeError(f"{label} failed (exit {proc.returncode}). {joined}")


def _bindings_version() -> str:
    from importlib.metadata import version
    return version("llama-cpp-python")


def _fetch_bindings_tree(dest: Path, tail) -> Path:
    """Extract the llama.cpp vendored in the installed llama-cpp-python's sdist.

    The wheel ships only the compiled library, so the C++ sources come from the
    sdist of the *same version*. That version pin is the whole point: the server
    built here then matches the library the in-process path already loaded.
    """
    ver = _bindings_version()
    print(f"[llamasrv] fetching the llama.cpp vendored in llama-cpp-python {ver} …",
          flush=True)
    with tempfile.TemporaryDirectory() as work:
        base = [sys.executable, "-m", "pip", "download", "--no-deps"]
        try:
            _run_logged(base + ["--no-binary", ":all:", "--no-build-isolation",
                                f"llama-cpp-python=={ver}", "-d", work],
                        cwd=work, label="pip download (sdist)", tail=tail)
        except RuntimeError:
            # --no-build-isolation fails on hosts without the build deps present;
            # the sdist itself is all we need, so retry without it.
            _run_logged(base + ["--no-binary", ":all:",
                                f"llama-cpp-python=={ver}", "-d", work],
                        cwd=work, label="pip download (sdist)", tail=tail)
        sdists = sorted(Path(work).glob("llama_cpp_python-*.tar.gz"))
        if not sdists:
            raise RuntimeError(
                f"no llama-cpp-python sdist downloaded for {ver}; cannot get the "
                "vendored llama.cpp. Set llamasrv.tree=repo to build from a clone "
                "instead.")
        with tarfile.open(sdists[0]) as tf:
            # Python 3.12+ warns without a filter; 'data' refuses paths that
            # escape the destination, which is what we want for a downloaded
            # archive regardless.
            try:
                tf.extractall(work, filter="data")
            except TypeError:        # Python < 3.12
                tf.extractall(work)
        found = sorted(Path(work).glob("llama_cpp_python-*/vendor/llama.cpp"))
        if not found or not (found[0] / "CMakeLists.txt").is_file():
            raise RuntimeError(
                f"the llama-cpp-python {ver} sdist has no vendor/llama.cpp tree to "
                "build (an sdist built without its submodules). Set "
                "llamasrv.tree=repo to build from a clone instead.")
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(found[0]), str(dest))
    return dest


def _fetch_repo_tree(cfg, dest: Path, tail) -> Path:
    url = (getattr(cfg, "repo_url", "") or "").strip()
    ref = (getattr(cfg, "git_ref", "") or "").strip()
    if not url:
        raise RuntimeError("llamasrv.tree is 'repo' but llamasrv.repo_url is empty.")
    if not ref:
        # Not fatal -- but say so loudly, because the build that comes out is not
        # reproducible and the next one may differ with no config change.
        print("[llamasrv] WARNING: llamasrv.git_ref is empty, so this builds "
              f"{url}'s default branch as it is right now. Pin a tag or a SHA: a "
              "fork's branch moves, and the build that breaks later will look like "
              "a broken fork rather than a moved ref.", flush=True)
    if not (dest / ".git").exists():
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # No --depth: a pinned SHA may not be the tip, and a shallow clone cannot
        # check it out. A tag-only pin would allow --branch, but one code path is
        # worth more here than one saved gigabyte.
        _run_logged(["git", "clone", url, str(dest)],
                    cwd=dest.parent, label="git clone", tail=tail)
    if ref:
        _run_logged(["git", "fetch", "--tags", "origin"], cwd=dest,
                    label="git fetch", tail=tail)
        _run_logged(["git", "checkout", "--detach", ref], cwd=dest,
                    label=f"git checkout {ref}", tail=tail)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(dest),
                          capture_output=True, text=True)
    if head.returncode == 0:
        print(f"[llamasrv] {url} at {head.stdout.strip()[:12]}"
              f"{f' ({ref})' if ref else ''}", flush=True)
    return dest


#: coderai's carried llamAmpere patches (DeepSeek V4.1 layer-major prefill, the Mistral 5
#: Nano port, the Glimmer 1.5 projector, ...) and the script that applies them -- the same series the OCI image and the
#: pod image apply to their clones, so a binary built here is the binary they bake.
_LLAMAMPERE_PATCHER = (Path(__file__).resolve().parents[2]
                       / "packaging" / "runpod" / "apply_llamampere_patches.sh")


def apply_carried_patches(cfg, src: Path, tail=None) -> bool:
    """Apply the carried llamAmpere series to a fetched tree before it is built.

    Only for the ``llamampere`` engine building the fork at the release the series is
    written for (``LlamAmpereConfig``'s defaults): another ref or repo gets a warning,
    because the series would not apply to it and a build refused for that would hide
    the ref change. The script is idempotent -- a tree that already carries the whole
    series is left alone -- and refuses the build when a patch does not apply, since a
    binary silently missing them serves the same models with fewer features (no RAM
    tier, a projector it calls unknown). Returns whether the series is in the tree."""
    if engine_key(cfg) != "llamampere":
        return False
    if (getattr(cfg, "tree", "") or "").strip().lower() != "repo":
        return False
    from codai.config import LlamAmpereConfig
    pinned = LlamAmpereConfig()
    ref = (getattr(cfg, "git_ref", "") or "").strip()
    url = (getattr(cfg, "repo_url", "") or "").strip().rstrip("/")
    if ref != pinned.git_ref or url.removesuffix(".git") != pinned.repo_url.rstrip("/"):
        print(f"[llamampere] WARNING: {url or '?'} at {ref or '(no ref)'} is not the release "
              f"coderai's carried patches are written for ({pinned.git_ref}), so they are "
              "NOT applied: this build has none of the carried changes (DeepSeek V4.1 "
              "layer-major prefill, the Mistral 5 Nano port, the Glimmer 1.5 projector) (packaging/runpod/llamampere-patches).", flush=True)
        return False
    if not _LLAMAMPERE_PATCHER.is_file():
        raise RuntimeError(
            f"the carried llamAmpere patches are missing ({_LLAMAMPERE_PATCHER}); building "
            f"{src} without them would produce a server without coderai's changes.")
    tail = tail if tail is not None else collections.deque(maxlen=40)
    _run_logged(["bash", str(_LLAMAMPERE_PATCHER), str(src)], cwd=src,
                label="llamAmpere carried patches", tail=tail)
    return True


def ensure_source(cfg, tail=None) -> Path:
    tail = tail if tail is not None else collections.deque(maxlen=40)
    src = _install_dir(cfg) / "src"
    tree = (getattr(cfg, "tree", "bindings") or "bindings").strip().lower()
    if tree == "repo":
        return _fetch_repo_tree(cfg, src, tail)
    if (src / "CMakeLists.txt").is_file():
        return src
    return _fetch_bindings_tree(src, tail)


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

_PREBUILT_LOGGED = set()


def _log_prebuilt_tree(binary: Path, cfg=None) -> None:
    """Say which llama.cpp a PREBUILT binary came from, once per path.

    When ``CODERAI_LLAMASRV_BIN`` is set, the ``tree``/``repo_url``/``git_ref``
    config describes a build that did not happen here: the binary was compiled
    into an image and nothing checks that it is the tree the config names. That
    gap is invisible at runtime -- a stock llama.cpp and an Ampere fork both
    answer, one of them without the speculative decoding the pin was for -- so
    the marker written beside the binary at image build time is logged instead
    of being left for someone to go and read.
    """
    var = bin_env_var(cfg) if cfg is not None else "CODERAI_LLAMASRV_BIN"
    if not ((os.environ.get(var) or "").strip()
            or (os.environ.get("CODERAI_LLAMASRV_BIN") or "").strip()):
        return
    key = str(binary)
    if key in _PREBUILT_LOGGED:
        return
    _PREBUILT_LOGGED.add(key)
    info = binary.parent.parent / "BUILD_INFO"
    try:
        detail = " ".join(info.read_text().split())
    except Exception:
        detail = "no BUILD_INFO beside it — which tree this is cannot be confirmed"
    print(f"[{engine_key(cfg) if cfg is not None else 'llamasrv'}] using the prebuilt "
          f"{_TARGET} at {binary} ({detail}); the tree/git_ref config is NOT what "
          "is serving", flush=True)


def ensure_built(cfg) -> Path:
    """cmake-build ``llama-server`` if it is missing. Returns the binary's path."""
    install_dir = _install_dir(cfg)
    binary = _server_bin(install_dir, cfg)
    if binary.is_file():
        _log_prebuilt_tree(binary, cfg)
        return binary
    env_bin = _env_bin_for(cfg) or (
        (os.environ.get("CODERAI_LLAMASRV_BIN") or "").strip()
        if engine_key(cfg) == "llamasrv" else "")
    if env_bin:
        # A prebuilt binary was promised and is not there. Building one here
        # would need a CUDA toolchain the runtime image does not carry, so say
        # what is actually wrong instead of failing later inside cmake.
        raise RuntimeError(
            f"CODERAI_LLAMASRV_BIN points at {env_bin}, which does not exist. "
            "This image is built with llama-server compiled in; if the path "
            "moved, fix the variable rather than building on the pod.")
    if not bool(getattr(cfg, "auto_build", True)):
        raise RuntimeError(
            f"{_TARGET} not found at {binary} and llamasrv.auto_build is disabled. "
            f"Build it by hand (cmake -S <llama.cpp> -B {install_dir / 'build'} "
            f"--target {_TARGET}) or enable auto_build.")
    if not shutil.which("cmake"):
        raise RuntimeError("llamasrv needs cmake to build llama-server, and cmake is "
                           "not on PATH.")

    # Resolve the architecture BEFORE fetching a tree: when the gate refuses, it
    # should refuse in a second rather than after a clone and a download.
    arch, caps = resolve_architectures(cfg)
    tail = collections.deque(maxlen=60)
    src = ensure_source(cfg, tail)
    apply_carried_patches(cfg, src, tail)
    build = install_dir / "build"

    cm = ["cmake", "-S", str(src), "-B", str(build),
          "-DCMAKE_BUILD_TYPE=Release",
          f"-DLLAMA_BUILD_SERVER=ON",
          "-DLLAMA_BUILD_TESTS=OFF",
          "-DLLAMA_BUILD_EXAMPLES=OFF",
          # GGML_NATIVE bakes in the build host's -march. On a workstation that is
          # free speed; in an image it is a binary that SIGILLs on an older CPU.
          "-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON"]
    if arch:
        cm += ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]
        print(f"[llamasrv] building {_TARGET} with CUDA for sm_{arch.replace(';', ', sm_')}"
              f" (host: {', '.join('sm_' + c for c in caps) or 'no card probed'})",
              flush=True)
    else:
        print(f"[llamasrv] no CUDA card probed — building a CPU-only {_TARGET}. "
              "Generation will be slow; this is a fallback, not a configuration.",
              flush=True)
    extra = (getattr(cfg, "extra_cmake_args", "") or "").strip()
    if extra:
        cm += shlex.split(extra)

    _run_logged(cm, cwd=install_dir, label="cmake configure", tail=tail)
    jobs = str(max(1, (os.cpu_count() or 4) - 1))
    _run_logged(["cmake", "--build", str(build), "-j", jobs, "--target", _TARGET],
                cwd=install_dir, label="cmake build", tail=tail)

    if not binary.is_file():
        # Some trees put tools elsewhere; look before giving up.
        for cand in build.rglob(_TARGET):
            if cand.is_file() and os.access(cand, os.X_OK):
                print(f"[llamasrv] built {cand}", flush=True)
                return cand
        raise RuntimeError(
            f"the build finished but {binary} is missing. Last output: "
            + " | ".join(l.strip()[:300] for l in list(tail) if l.strip()))
    print(f"[llamasrv] built {binary}", flush=True)
    return binary


# ---------------------------------------------------------------------------
# service
# ---------------------------------------------------------------------------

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
            print(f"[llamasrv] {line}", flush=True)


def _health_ok(url: str, key: str = "") -> bool:
    import requests
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        r = requests.get(url + "/health", headers=headers, timeout=3)
        # llama-server answers 503 with {"status":"loading model"} while it loads:
        # reachable but not ready, which is not the same as not there.
        return r.status_code == 200
    except Exception:
        return False


def engine_key(cfg) -> str:
    """Which llama-server engine this config object configures.

    ``llamasrv`` (stock llama.cpp) and ``llamampere`` are separate engines
    sharing this worker, so everything keyed per running server has to be keyed
    per engine as well."""
    return getattr(cfg, "ENGINE_KEY", "llamasrv") or "llamasrv"


def resolve_service_key(cfg, model_file: Optional[str] = None):
    """``(gguf_path, svc_key)`` -- which GGUF to serve and what to cache it under.

    The key carries the ENGINE, not just the file. The whole point of a second
    engine is serving one GGUF on stock llama.cpp and the same GGUF on a fork at
    the same time; keyed by path alone the second request would be handed the
    first engine's running server, and a comparison between them would silently
    be a comparison of one with itself."""
    resolved = ""
    cand = os.path.expanduser((model_file or "").strip())
    if cand and os.path.isfile(cand):
        resolved = cand
    base = resolved or (getattr(cfg, "model_id", "") or "llamasrv")
    return resolved, f"{engine_key(cfg)}::{base}"


def service_exit_code(svc_key: str) -> Optional[int]:
    """The exit code of this key's server if it has died, else None (running, or
    never started here). A process check only: no HTTP, cheap enough per request."""
    with _lock:
        svc = _services.get(svc_key)
    if not svc:
        return None
    return svc["proc"].poll()


def _memory_group(cfg, svc_key: str):
    """``(group, reason)`` for a launch: the memory cgroup the server starts in, or
    ``(None, "")`` when ``ram_cgroup`` is off. One group per model, named for the
    engine and the model file, so a relaunch of the same model reuses it."""
    from codai.models import engine_cgroup
    engine = engine_key(cfg)
    base = os.path.basename(str(svc_key or "model"))
    slug = "".join(c if c.isalnum() or c in "._-" else "-" for c in base)[:80].strip("-") or "model"
    least, why = _least_ram_gib(cfg, svc_key)
    return engine_cgroup.for_launch(cfg, engine, f"{engine}-{slug}",
                                    min_gib=least, min_why=why)


def _least_ram_gib(cfg, svc_key: str):
    """``(GiB, why)``: the smallest memory group the server can run in, from
    ``ram_cgroup_min_gb`` or what it pins plus its overhead; 0 = no minimum."""
    from codai.models import engine_cgroup, llama_ram
    own = engine_cgroup._gib_setting(cfg, "ram_cgroup_min_gb", 0.0, engine_key(cfg))
    if own:
        return own, f"ram_cgroup_min_gb is {own:g} GiB"
    # The key is "<engine>::<model file>" (resolve_service_key).
    pinned, what = llama_ram.pinned_host_bytes(
        str(svc_key).split("::", 1)[-1], getattr(cfg, "extra_args", ""), getattr(cfg, "ram_tier", "off"))
    if not pinned:
        return 0.0, ""
    return (round(pinned / llama_ram.GiB + llama_ram.OVERHEAD_GIB, 2),
            f"{what} + {llama_ram.OVERHEAD_GIB:g} GiB to run in")


#: A cache or speculative type of "auto": pass no flag, let the engine decide.
AUTO = "auto"


def native_context_length(model_file: str) -> int:
    """The context window a GGUF was trained for (``<arch>.context_length``), or 0.

    Read from the header only; 0 when the file can't be read, so a caller that
    can't tell leaves the launch alone instead of stretching on a guess."""
    try:
        from codai.backends.vulkan import _gguf_kv_geometry
        return int((_gguf_kv_geometry(model_file) or {}).get("context_length") or 0)
    except Exception:
        return 0


#: ``(path, mtime) -> flags`` read from a server binary's --help, so a launch
#: does not run the binary twice for the same build.
_help_flags: dict = {}

#: Optional flags a model setting maps to. A build that lacks one would exit at
#: once on an unknown flag, so each is passed only when the binary lists it.
#: How long stop_service waits for a server to exit after SIGTERM before it
#: kills it: a llama-server writes its prompt cache to disk on the way out.
STOP_WAIT_S = 20

OPTIONAL_FLAGS = ("--moe-ram-mib", "--moe-ram-headroom-mib", "--moe-ram-reserve-mib")


def server_env(base: Optional[dict] = None) -> dict:
    """The environment llama-server runs in: the fork's CUDA runtime/cublas/NCCL
    libs (the pip CUDA 12 stack) are scoped to THIS subprocess, not the whole
    container: the pod image exports their dirs as CODERAI_LLAMAMPERE_LD_PATH
    rather than putting them on a container-wide LD_LIBRARY_PATH, because loading
    that pip CUDA stack into coderai's own Python at boot crashed startup on a real
    pod GPU (EXITED at uptime 0s). Prepended for every run of the binary -- the
    launch AND the --help probe."""
    env = dict(os.environ if base is None else base)
    _ld_extra = os.environ.get("CODERAI_LLAMAMPERE_LD_PATH", "").strip()
    if _ld_extra:
        _cur_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = _ld_extra + (":" + _cur_ld if _cur_ld else "")
    return env


def server_flags(binary) -> Optional[set]:
    """Which of OPTIONAL_FLAGS this llama-server build takes, from its --help.

    Asked in the environment the server is launched in (server_env): on a pod the
    binary cannot even load libcudart without it, so the probe printed nothing,
    every optional flag was dropped and a model configured with a RAM tier ran
    without one. None when the binary can't be asked (missing, hung, or it does
    not start, so its help names no option at all): callers then leave the
    optional flags out rather than guess, and that is not cached, so the next
    launch asks again."""
    try:
        st = os.stat(str(binary))
    except OSError:
        return None
    k = (str(binary), st.st_mtime_ns)
    if k in _help_flags:
        return _help_flags[k]
    try:
        r = subprocess.run([str(binary), "--help"], capture_output=True, text=True,
                           timeout=30, env=server_env())
        text = (r.stdout or "") + (r.stderr or "")
    except Exception:
        return None
    if "--" not in text:
        print(f"[llamasrv] could not read {os.path.basename(str(binary))} --help "
              f"(exit {r.returncode}): {text.strip()[:200]!r}; optional flags left out",
              flush=True)
        return None
    flags = {f for f in OPTIONAL_FLAGS if f in text}
    _help_flags[k] = flags
    return flags


def ram_tier_argv(cfg, flags: Optional[set]) -> List[str]:
    """The MoE hot-expert RAM tier flags for this model (``ram_tier``).

    ``ram_tier``: "off" (default), "auto" (the engine sizes it from the RAM it
    may use) or a number of MiB. ``ram_tier_headroom_mib`` and
    ``ram_tier_reserve_mib`` (0 = the engine's default) tune the budget. Nothing
    is passed when the build has no RAM tier: a model asking for it is then
    served without one, and the launch log says so."""
    tier = str(getattr(cfg, "ram_tier", "") or "off").strip().lower()
    if tier in ("", "off", "0", "none", "false"):
        return []
    if tier != AUTO:
        try:
            mib = int(float(tier))
        except ValueError:
            print(f"[llamasrv] ram_tier={tier!r} is not off, auto or a number of MiB; "
                  f"no RAM tier", flush=True)
            return []
        if mib <= 0:
            return []
        tier = str(mib)
    if not flags or "--moe-ram-mib" not in flags:
        print("[llamasrv] ram_tier is set but this llama-server build has no "
              "--moe-ram-mib; served without a RAM tier", flush=True)
        return []
    out = ["--moe-ram-mib", tier]
    for attr, flag in (("ram_tier_headroom_mib", "--moe-ram-headroom-mib"),
                       ("ram_tier_reserve_mib", "--moe-ram-reserve-mib")):
        try:
            v = int(getattr(cfg, attr, 0) or 0)
        except (TypeError, ValueError):
            v = 0
        if v > 0 and flag in flags:
            out += [flag, str(v)]
    return out


def build_argv(cfg, binary, model_file: str, port: int, host: str, key: str,
               ctx: Optional[int] = None, mmproj: Optional[str] = None,
               flags: Optional[set] = None) -> List[str]:
    """The ``llama-server`` command line. Split out so a test can read it without
    building or launching anything. ``flags``: the optional flags the build takes
    (server_flags); None passes none of them."""
    cmd = [str(binary), "--host", host, "--port", str(port), "-m", model_file]
    if key:
        cmd += ["--api-key", key]

    try:
        ctx_val = int(ctx) if ctx else 0
    except (TypeError, ValueError):
        ctx_val = 0
    if ctx_val <= 0:
        ctx_val = int(getattr(cfg, "ctx", 0) or 0)
    par = int(getattr(cfg, "parallel", 0) or 0)
    # `ctx` is the window of ONE answer, as it is for Strata and as the model
    # page and /v1/models report it. llama-server's -c is the total its slots
    # share (each gets -c / -np), so 512K with parallel 2 was two 256K answers;
    # it is asked for ctx x parallel, so every concurrent answer keeps the
    # window the entry promises. parallel 0 (the server's auto) is left as is.
    if ctx_val > 0:
        cmd += ["-c", str(ctx_val * par if par > 1 else ctx_val)]

    ngl = int(getattr(cfg, "n_gpu_layers", -1) or -1)
    cmd += ["-ngl", "999" if ngl < 0 else str(ngl)]

    if par > 0:
        cmd += ["-np", str(par)]

    fa = (getattr(cfg, "flash_attn", "on") or "").strip().lower()
    if fa in ("on", "off", "auto"):
        cmd += ["-fa", fa]

    # "auto" leaves a flag out, so the engine's own choice for the model applies.
    # The fork picks per architecture (e.g. a 4-bit KV cache and its built-in
    # drafter for some families); a global value here would override that for
    # every model, and a per-model block could only swap it for another value.
    # llama-server has no "auto" for these flags, so no value changes meaning.
    for flag, attr in (("-ctk", "cache_type_k"), ("-ctv", "cache_type_v")):
        val = (getattr(cfg, attr, "") or "").strip()
        if val and val.lower() != AUTO:
            cmd += [flag, val]

    spec = (getattr(cfg, "spec_type", "") or "").strip()
    if spec and spec.lower() != AUTO:
        cmd += ["--spec-type", spec]
    n_max = int(getattr(cfg, "spec_draft_n_max", 0) or 0)
    if n_max > 0:
        cmd += ["--spec-draft-n-max", str(n_max)]

    extra = (getattr(cfg, "extra_args", "") or "").strip()
    extra_argv = shlex.split(extra) if extra else []

    # A window longer than the one the model was trained for is stretched with
    # YaRN, and only then: at or below the GGUF's own context_length nothing is
    # added, so short-context quality is untouched. "" / "auto" / "yarn" do this;
    # "none" (or "off") never stretches. A --rope-scaling in extra_args wins.
    rope = (getattr(cfg, "rope_scaling", "") or "").strip().lower()
    if (rope in ("", AUTO, "yarn") and ctx_val > 0
            and "--rope-scaling" not in extra_argv):
        native = native_context_length(model_file)
        if native and ctx_val > native:
            cmd += ["--rope-scaling", "yarn", "--rope-scale", f"{ctx_val / native:g}",
                    "--yarn-orig-ctx", str(native)]

    # The vision projector. A multimodal GGUF without it is a text model that
    # accepts an image and describes nothing: the tower is a separate file, and
    # llama-server loads it only when told. The model entry already names the
    # file for the in-process path, so the same entry drives both and a model
    # does not lose the ability to see by being pinned to this engine.
    #
    # Skipped when extra_args already names one, so an operator pointing at a
    # different projector is not handed the flag twice -- llama-server takes the
    # last one, which would silently beat the explicit override.
    mm = (mmproj or "").strip()
    if mm and not any(t in ("--mmproj", "-mm") for t in extra_argv):
        cmd += ["--mmproj", mm]

    # A --moe-ram-mib written in extra_args by hand wins.
    if "--moe-ram-mib" not in extra_argv:
        cmd += ram_tier_argv(cfg, flags)

    # Threads: llama-server counts the host's cores, not the CPUs this process
    # may use. A rented pod sees every core of a big host (48) behind a quota of
    # a few vCPUs, and 48 threads on ~9 CPUs thrash exactly where a host-offloaded
    # MoE spends its time. Asked for the CPUs it really has, unless extra_args
    # names threads itself.
    if not any(t in ("-t", "--threads", "-tb", "--threads-batch") for t in extra_argv):
        n = usable_cpus()
        if n and n < (os.cpu_count() or n):
            cmd += ["-t", str(n), "-tb", str(n)]

    if extra_argv:
        cmd += extra_argv
    return cmd


def usable_cpus(cgroup_root: str = "/sys/fs/cgroup") -> int:
    """CPUs this process may really use: the tighter of its affinity mask and its
    cgroup v2 CPU quota (cpu.max, rounded up), 0 when neither can be read."""
    n = 0
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 0
    try:
        quota, period = open(os.path.join(cgroup_root, "cpu.max")).read().split()[:2]
        if quota != "max" and int(period) > 0:
            q = -(-int(quota) // int(period))
            n = min(n, q) if n else q
    except (OSError, ValueError):
        pass
    return max(0, n)


def launch_signature(launch_env: Optional[dict]) -> str:
    """A stable string for a model's launch environment ('' = none)."""
    if not launch_env:
        return ""
    return "\n".join(f"{k}={launch_env[k]}" for k in sorted(launch_env))


def service_bearer(svc_key: str) -> str:
    """The bearer the running server for ``svc_key`` requires, or ''."""
    with _lock:
        svc = _services.get(svc_key)
        return (svc or {}).get("key", "")


def ensure_service(cfg, model_file: Optional[str] = None,
                   ctx: Optional[int] = None,
                   model_name: Optional[str] = None,
                   ready_timeout: Optional[float] = None,
                   mmproj: Optional[str] = None,
                   launch_env: Optional[dict] = None) -> Tuple[str, str]:
    """Build as needed, then start (or reuse) ``llama-server`` for this GGUF.

    Returns ``(base_url, bearer)``. The bearer is minted per launch unless one is
    configured: the port is loopback, but a port is not an authorisation, and
    another local process should not be able to drive the model by finding it.

    ``launch_env`` is environment the MODEL's own settings require (looping:
    ``LLAMA_LOOP_*``, see codai/models/looping.py). It is laid over the engine's
    ``extra_env``, and it is part of what a running server is reused for: a
    server started with a different one is stopped and relaunched, because the
    engine reads it once, at load, and a reuse would keep serving the old setting.
    """
    remote = (str(getattr(cfg, "service_url", "") or "")
              or os.environ.get("CODERAI_LLAMASRV_SERVICE_URL") or "").strip()
    if remote:
        if launch_env:
            # The environment is read by the engine at ITS launch, which happens
            # somewhere else: dropping it would serve the model unlooped.
            raise RuntimeError(
                "this model's settings need launch environment "
                f"({', '.join(sorted(launch_env))}), but the engine is a remote "
                f"server ({remote}) that coderai does not start. Set them on that "
                "server, or clear the engine's service_url.")
        remote = remote.rstrip("/")
        key = (getattr(cfg, "api_key", "") or "").strip()
        if not _health_ok(remote, key):
            raise RuntimeError(
                f"llamasrv.service_url {remote} is not answering /health")
        print(f"[llamasrv] using the configured remote server at {remote}", flush=True)
        return remote, key

    resolved, svc_key = resolve_service_key(cfg, model_file)
    if not resolved:
        raise RuntimeError(
            "llamasrv serves a local GGUF and none resolved for this request. "
            "Point the model's path at a .gguf file. Unlike the in-process path "
            "this backend does not download weights.")

    timeout = float(ready_timeout if ready_timeout is not None
                    else (getattr(cfg, "ready_timeout_s", 1800) or 1800))
    launch_env = {str(k): str(v) for k, v in (launch_env or {}).items()}
    sig = launch_signature(launch_env)
    with _lock:
        svc = _services.get(svc_key)
        if svc and svc.get("sig", "") != sig:
            print(f"[llamasrv] {os.path.basename(svc_key)}: launch settings changed "
                  "since this server started; restarting it", flush=True)
            stop_service(svc_key)
            svc = None
        if svc and svc["proc"].poll() is None and _health_ok(svc["url"], svc["key"]):
            return svc["url"], svc["key"]
        if svc and svc["proc"].poll() is not None:
            _services.pop(svc_key, None)      # died — relaunch below

        binary = ensure_built(cfg)
        host = (getattr(cfg, "host", "127.0.0.1") or "127.0.0.1").strip()
        port = int(getattr(cfg, "port", 0) or 0) or _free_port()
        connect_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
        url = f"http://{connect_host}:{port}"
        key = (getattr(cfg, "api_key", "") or "").strip() or secrets.token_urlsafe(24)

        cmd = build_argv(cfg, binary, resolved, port, host, key, ctx, mmproj,
                         flags=server_flags(binary))
        env = server_env()
        applied = {}
        extra_env = (getattr(cfg, "extra_env", "") or "").strip()
        if extra_env:
            for tok in shlex.split(extra_env):
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k.strip():
                        env[k.strip()] = v
                        applied[k.strip()] = v
        for k, v in launch_env.items():
            if k in applied and applied[k] != v:
                print(f"[llamasrv] {k}: the model's own setting ({v}) replaces the "
                      f"engine's extra_env ({applied[k]})", flush=True)
            env[k] = v
            applied[k] = v
        note = ("  (" + " ".join(f"{k}={v}" for k, v in applied.items()) + ")"
                if applied else "")
        # The bearer is redacted: this line goes to the engine log, which is
        # tailed on the Tasks page and shipped in support bundles.
        shown = " ".join("***" if i and cmd[i - 1] == "--api-key" else c
                         for i, c in enumerate(cmd))
        print(f"[llamasrv] launching: {shown}{note}", flush=True)
        # PR_SET_PDEATHSIG: the kernel kills this server if the engine that owns
        # it dies. VRAM eviction works through the owning engine -- it stops the
        # service and the subprocess frees the card -- so an engine that is
        # SIGKILLed (OOM killer, crash, `pkill`) would otherwise leave a
        # llama-server holding the whole model's VRAM with nothing left that
        # knows how to evict it, and the next load OOMs against a ghost.
        # atexit covers a clean exit; only this covers the unclean one.
        def _die_with_parent():
            try:
                import ctypes
                ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, 9)  # PR_SET_PDEATHSIG, SIGKILL
            except Exception:
                pass

        # The working directory must EXIST. `_install_dir` is the source/build
        # tree, which is absent in a capability image: the binary was compiled in
        # at build time and no tree was ever cloned, so cwd'ing there is a fatal
        # FileNotFoundError ("No such file or directory: .../llamAmpere-v0.9.1.2").
        # When the binary came from the env (baked), run from its own directory,
        # which always exists; fall back to the tree only when it is really there.
        _tree_dir = _install_dir(cfg)
        _svc_cwd = (os.path.dirname(binary) if (_env_bin_for(cfg) or not _tree_dir.is_dir())
                    else str(_tree_dir)) or "/"
        # A memory cgroup of the server's own when configured (ram_cgroup): the
        # child joins it before it execs, so the server and its file cache are
        # charged to the group from the first page.
        _join = None
        _grp, _why = _memory_group(cfg, svc_key)
        if _grp is not None:
            from codai.models import engine_cgroup
            _join = engine_cgroup.joiner(_grp)
            print(f"[llamasrv] {_why}", flush=True)

        # A process group of its own: a stop signalled to the engine's group
        # (the front stops engines with killpg) must not reach the server too.
        # The engine then stops it with ONE SIGTERM (stop_service): llama.cpp
        # exits at once on a second one, and a SIGTERM straight from the group
        # followed by stop_service's cut short its shutdown, where it writes
        # the prompt cache to disk (--cache-disk-path). The parent-death signal
        # above still ends it if the engine dies uncleanly.
        def _preexec():
            _die_with_parent()
            try:
                os.setpgid(0, 0)
            except Exception:
                pass
            if _join is not None:
                _join()

        proc = subprocess.Popen(cmd, cwd=_svc_cwd,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, env=env,
                                preexec_fn=_preexec)
        tail = collections.deque(maxlen=20)
        threading.Thread(target=_pump_logs, args=(proc, tail), daemon=True).start()
        _services[svc_key] = {"proc": proc, "port": port, "url": url, "key": key,
                              "sig": sig, "cgroup": _grp}

    def _tail_msg():
        joined = " | ".join(l.strip()[:300] for l in list(tail) if l.strip()).strip()
        return f". Last output: {joined}" if joined else ""

    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            _services.pop(svc_key, None)
            raise RuntimeError(
                f"{_TARGET} exited (code {proc.returncode}) before becoming ready"
                + _tail_msg())
        if _health_ok(url, key):
            print(f"[llamasrv] ready for {os.path.basename(svc_key)} at {url}",
                  flush=True)
            return url, key
        time.sleep(2)
    stop_service(svc_key)
    raise RuntimeError(f"{_TARGET} for {svc_key} did not become ready within "
                       f"{timeout:.0f}s" + _tail_msg())


def stop_service(svc_key: str) -> bool:
    """Stop the server for ``svc_key``; True if one was running.

    This is the VRAM eviction path. The manager evicts a llamasrv-served model
    by dropping the backend and calling its ``cleanup()``, which lands here, and
    the card is only free once this process is GONE -- not once it has been
    signalled. So the wait after kill is not a courtesy: eviction measures what
    it freed and the next load starts immediately after, and both would race a
    process that is still dying with the weights still mapped.
    """
    with _lock:
        svc = _services.pop(svc_key, None)
    if not svc:
        # Not nothing-to-do: the caller believes it evicted a model. A key that
        # matches no service means the VRAM is still held by a server nobody is
        # now tracking, which is worth a line in the log rather than silence.
        if _services:
            print(f"[llamasrv] stop_service({svc_key!r}) matched no running server; "
                  f"running: {sorted(_services)}", flush=True)
        return False
    proc = svc["proc"]
    if proc.poll() is None:
        try:
            proc.terminate()
            # It writes its RAM prompt cache to the disk tier before it exits
            # (--cache-disk-path): ~100 MB per 12K-token conversation, up to
            # --cache-ram, at NVMe speed.
            proc.wait(timeout=STOP_WAIT_S)
        except Exception:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
            # Wait for the kill, too. Returning here with the process still
            # dying is what makes an eviction look like it freed nothing.
            proc.wait(timeout=10)
        except Exception:
            pass
    group = svc.get("cgroup")
    if proc.poll() is None or _group_busy(group):
        # Escalate: the whole process tree, then its memory cgroup.
        print(f"[llamasrv] server for {os.path.basename(svc_key)} survived terminate "
              f"and kill; killing its process tree"
              + (" and cgroup" if group is not None else ""), flush=True)
        try:
            from codai.models import spawned
            spawned.hard_kill(proc.pid if proc.poll() is None else None, group)
        except Exception as exc:
            print(f"[llamasrv] hard kill failed: {exc}", flush=True)
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    if proc.poll() is None or _group_busy(group):
        # Still alive: keep TRACKING it. Forgetting it here is how a server
        # nobody accounts for ends up holding the card; kept, the next
        # eviction tries again and is_running() tells the backend the truth.
        with _lock:
            _services.setdefault(svc_key, svc)
        print(f"[llamasrv] ERROR: server for {os.path.basename(svc_key)} did not exit "
              "even after a hard kill; its VRAM is still held", flush=True)
        return False
    print(f"[llamasrv] server for {os.path.basename(svc_key)} stopped", flush=True)
    return True


def _group_busy(group) -> bool:
    if group is None:
        return False
    try:
        from codai.models import spawned
        return bool(spawned.cgroup_procs(group))
    except Exception:
        return False


def is_running(svc_key: str) -> bool:
    """Whether a server is still tracked and alive under ``svc_key`` -- after a
    stop_service that returned False, the difference between "there was
    nothing to stop" and "it would not die"."""
    with _lock:
        svc = _services.get(svc_key)
    if not svc:
        return False
    try:
        return svc["proc"].poll() is None or _group_busy(svc.get("cgroup"))
    except Exception:
        return False


def stop_all() -> None:
    for key in list(_services.keys()):
        stop_service(key)


import atexit as _atexit
_atexit.register(stop_all)
