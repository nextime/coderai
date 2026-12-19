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

"""The lifecycle of an external engine that serves its own OpenAI HTTP API.

One worker for every :class:`codai.config.ManagedEngineConfig` engine --
``strata``, ``qwenflash``, ``magnitude`` -- because what coderai does around
them is the same and was written once already for ``llama-server``: build on
first use, launch on a free loopback port behind a per-launch bearer, wait for
the engine to say it is ready, hand the URL to the proxy, and on eviction stop
it and wait until it is GONE (the card is only free once the process is).

What differs per engine is in :mod:`codai.api.engines`: how it is built, the
command that starts it, how readiness is read, and the warm-up some need before
the first real request (an engine that loads its model lazily answers health
long before it can serve). See :class:`codai.api.engines.base.EngineAdapter`.

Two launch shapes exist and both are supported:

* **foreground** -- the command IS the server (qwenflash, magnitude). It runs
  as our child with ``PR_SET_PDEATHSIG``, so an engine that coderai loses
  track of dies with it instead of holding a 100 GB model's VRAM.
* **detached** -- the command starts the server and returns (Strata's own
  launcher, which is how its supported headless path works). The adapter then
  supplies the stop command, and stopping waits for the port to close.
"""

import collections
import os
import secrets
import shlex
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

_lock = threading.RLock()
#: svc_key -> {"proc", "url", "key", "adapter", "cfg", "detached", "launch"}
_services: dict = {}


def engine_key(cfg) -> str:
    return (getattr(type(cfg), "ENGINE_KEY", "") or "engine").lower()


def engine_label(cfg) -> str:
    return getattr(type(cfg), "ENGINE_LABEL", "") or engine_key(cfg)


def default_install_dir(cfg) -> Path:
    """``CODERAI_<KEY>_DIR`` (set by the pod image, where the build is baked), else ~/.coderai/<key>."""
    key = engine_key(cfg)
    env = os.environ.get(f"CODERAI_{key.upper()}_DIR", "").strip()
    return Path(env) if env else Path(os.path.expanduser(f"~/.coderai/{key}"))


def install_dir(cfg) -> Path:
    d = getattr(cfg, "install_dir", None)
    return Path(d).expanduser() if d else default_install_dir(cfg)


def adapter_for(cfg):
    from codai.api.engines import adapter_for as _a
    return _a(engine_key(cfg))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def _die_with_parent():
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, 9)  # PR_SET_PDEATHSIG, SIGKILL
    except Exception:
        pass


def _preexec(launch):
    """The child's set-up before it execs: its cgroup, and dying with us unless detached."""
    steps = []
    if launch.cgroup is not None:
        from codai.models.engine_cgroup import joiner
        steps.append(joiner(launch.cgroup))
    if not launch.detached:
        steps.append(_die_with_parent)
    if not steps:
        return None

    def _run():
        for step in steps:
            step()
    return _run


def _pump_logs(proc, tail, label):
    try:
        for line in proc.stdout:
            tail.append(line)
            print(f"[{label}] {line.rstrip()}", flush=True)
    except Exception:
        pass


def parse_env(text: str) -> dict:
    out = {}
    for tok in shlex.split(text or ""):
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k.strip():
                out[k.strip()] = v
    return out


def service_key(cfg, model: str) -> str:
    return f"{engine_key(cfg)}::{os.path.abspath(os.path.expanduser(model)) if model else getattr(cfg, 'model_id', '')}"


def ensure_built(cfg) -> Path:
    """Build (or find the baked build of) this engine; returns its install dir."""
    adapter = adapter_for(cfg)
    root = install_dir(cfg)
    if adapter.built(cfg, root):
        return root
    if not getattr(cfg, "auto_build", True):
        raise RuntimeError(
            f"{engine_label(cfg)} is not built in {root} and auto_build is off")
    print(f"[{engine_key(cfg)}] building {engine_label(cfg)} in {root} "
          f"({getattr(cfg, 'repo_url', '')} @ {getattr(cfg, 'git_ref', '')})", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    adapter.build(cfg, root)
    if not adapter.built(cfg, root):
        raise RuntimeError(f"{engine_label(cfg)} build finished without a usable engine in {root}")
    return root


def ensure_service(cfg, model: str, ctx: Optional[int] = None,
                   model_name: str = "", entry: Optional[dict] = None) -> Tuple[str, str]:
    """Start (or reuse) the engine serving ``model``; returns ``(base_url, bearer)``."""
    label = engine_key(cfg)
    remote = (getattr(cfg, "service_url", "") or "").strip()
    if remote:
        remote = remote.rstrip("/")
        key = (getattr(cfg, "api_key", "") or "").strip()
        if not adapter_for(cfg).healthy(remote, key):
            raise RuntimeError(f"{label}.service_url {remote} is not answering")
        return remote, key

    svc_key = service_key(cfg, model)
    adapter = adapter_for(cfg)
    timeout = float(getattr(cfg, "ready_timeout_s", 3600) or 3600)
    with _lock:
        svc = _services.get(svc_key)
        if svc and _alive(svc) and adapter.healthy(svc["url"], svc["key"]):
            return svc["url"], svc["key"]
        if svc:
            _services.pop(svc_key, None)
        if getattr(adapter, "exclusive", False):
            for other in [k for k, s in _services.items()
                          if k != svc_key and engine_key(s["cfg"]) == label]:
                print(f"[{label}] stopping {other.split('::', 1)[-1]} to make room", flush=True)
                stop_service(other)

        root = ensure_built(cfg)
        host = (getattr(cfg, "host", "127.0.0.1") or "127.0.0.1").strip()
        port = int(getattr(cfg, "port", 0) or 0) or _free_port()
        connect = "127.0.0.1" if host in ("0.0.0.0", "::") else host
        url = f"http://{connect}:{port}"
        key = (getattr(cfg, "api_key", "") or "").strip() or secrets.token_urlsafe(24)

        launch = adapter.launch(cfg, root, model=model, host=host, port=port, key=key,
                                ctx=ctx, model_name=model_name, entry=entry or {})
        env = os.environ.copy()
        env.update(launch.env)
        env.update(parse_env(getattr(cfg, "extra_env", "") or ""))
        argv = list(launch.argv) + shlex.split(getattr(cfg, "extra_args", "") or "")
        shown = " ".join("***" if key and a == key else a for a in argv)
        print(f"[{label}] launching: {shown}", flush=True)
        proc = subprocess.Popen(argv, cwd=str(launch.cwd or root),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, env=env,
                                preexec_fn=_preexec(launch))
        tail = collections.deque(maxlen=30)
        threading.Thread(target=_pump_logs, args=(proc, tail, label), daemon=True).start()
        svc = {"proc": proc, "url": url, "key": key, "adapter": adapter, "cfg": cfg,
               "detached": launch.detached, "launch": launch, "host": connect,
               "port": port, "root": root}
        _services[svc_key] = svc
        _record_spawned(svc_key, svc)

    def _tail():
        joined = " | ".join(l.strip()[:300] for l in list(tail) if l.strip())
        return f". Last output: {joined}" if joined else ""

    deadline = time.time() + timeout
    while time.time() < deadline:
        # A detached launcher exits by design once the server is up; only a
        # foreground server exiting is a failure.
        if not launch.detached and proc.poll() is not None:
            _services.pop(svc_key, None)
            raise RuntimeError(f"{engine_label(cfg)} exited (code {proc.returncode}) "
                               "before becoming ready" + _tail())
        if launch.detached and proc.poll() not in (None, 0):
            _services.pop(svc_key, None)
            raise RuntimeError(f"{engine_label(cfg)} launcher failed (code {proc.returncode})"
                               + _tail())
        if adapter.healthy(url, key):
            try:
                served = adapter.warmup(cfg, url, key, model=model, model_name=model_name, ctx=ctx)
                with _lock:
                    if svc_key in _services:
                        _services[svc_key]["served"] = served or ""
            except Exception as exc:
                stop_service(svc_key)
                raise RuntimeError(f"{engine_label(cfg)} is up but could not load the "
                                   f"model: {exc}") from exc
            print(f"[{label}] ready for {os.path.basename(model or model_name)} at {url}",
                  flush=True)
            return url, key
        time.sleep(2)
    stop_service(svc_key)
    raise RuntimeError(f"{engine_label(cfg)} did not become ready within {timeout:.0f}s"
                       + _tail())


def served_name(svc_key: str) -> str:
    """The model id the engine wants in requests, when it chose its own (Magnitude)."""
    with _lock:
        return ((_services.get(svc_key) or {}).get("served") or "")


def _alive(svc) -> bool:
    if svc["detached"]:
        return _port_open(svc["host"], svc["port"])
    return svc["proc"].poll() is None


def _record_spawned(svc_key: str, svc: dict) -> None:
    """Put a started server in this process's ledger (codai.models.spawned), so
    it is stopped even if this process forgets it or dies first. Only what a
    stop needs: never the bearer."""
    from codai.models import spawned
    # A first start in this process: whatever a previous incarnation of this
    # engine left running is nobody's now.
    global _reaped
    if not _reaped:
        _reaped = True
        try:
            spawned.reap(keep=set(_services))
        except Exception as exc:
            print(f"[spawned] reaping leftovers failed: {exc}", flush=True)
    launch = svc["launch"]
    try:
        stop = svc["adapter"].stop_argv(svc["cfg"], svc["root"], launch) if svc["detached"] else None
    except Exception:
        stop = None
    env = {k: v for k, v in (launch.env or {}).items()
           if "KEY" not in k.upper() and "TOKEN" not in k.upper()}
    spawned.record(svc_key, {
        "host": svc["host"], "port": svc["port"],
        "cgroup": str(launch.cgroup) if launch.cgroup is not None else None,
        "detached": bool(svc["detached"]),
        "child_pid": svc["proc"].pid,
        "stop_argv": stop, "stop_cwd": str(launch.cwd or svc["root"]), "stop_env": env,
    })


_reaped = False


def stop_service(svc_key: str) -> bool:
    """Stop the engine for ``svc_key`` and wait until it is gone (the VRAM eviction path)."""
    with _lock:
        svc = _services.pop(svc_key, None)
    if not svc:
        return False
    label = engine_key(svc["cfg"])
    if svc["detached"]:
        stop = svc["adapter"].stop_argv(svc["cfg"], svc["root"], svc["launch"])
        if stop:
            try:
                env = os.environ.copy()
                env.update(svc["launch"].env)
                subprocess.run(stop, cwd=str(svc["launch"].cwd or svc["root"]), env=env,
                               timeout=120, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            except Exception as exc:
                print(f"[{label}] stop command failed: {exc}", flush=True)
        deadline = time.time() + 60
        while time.time() < deadline and _port_open(svc["host"], svc["port"]):
            time.sleep(1)
        gone = not _port_open(svc["host"], svc["port"])
    else:
        proc = svc["proc"]
        for sig in ("terminate", "kill"):
            if proc.poll() is None:
                try:
                    getattr(proc, sig)()
                    proc.wait(timeout=20)
                except Exception:
                    pass
        if proc.poll() is None:
            # Escalate to the whole process tree (the cgroup follows below).
            print(f"[{label}] server survived terminate and kill; killing its "
                  f"process tree", flush=True)
            try:
                from codai.models import spawned
                spawned.hard_kill(proc.pid, None)
                proc.wait(timeout=5)
            except Exception:
                pass
        gone = proc.poll() is not None
    # Whatever is still in its memory cgroup (a server the stop command did not
    # end, a helper it started) goes with it.
    group = getattr(svc["launch"], "cgroup", None)
    if group is not None:
        from codai.models import spawned
        if spawned.cgroup_procs(group):
            print(f"[{label}] processes left in {group} after the stop; killing the group",
                  flush=True)
            emptied = spawned.kill_cgroup(group)
            gone = emptied and (not _port_open(svc["host"], svc["port"]) if svc["detached"]
                                else svc["proc"].poll() is not None)
    if gone:
        from codai.models import spawned
        spawned.forget(svc_key)
    else:
        # Keep tracking it: the next eviction tries again, and is_running()
        # tells the backend its VRAM is still held.
        with _lock:
            _services.setdefault(svc_key, svc)
    print(f"[{label}] server for {svc_key.split('::', 1)[-1]} "
          + ("stopped" if gone else "did NOT exit even after a hard kill; its VRAM "
                                    "is still held"), flush=True)
    return gone


def is_running(svc_key: str) -> bool:
    """Whether a server is still tracked under ``svc_key`` and not gone -- after
    a stop_service that returned False, "nothing to stop" vs "would not die"."""
    with _lock:
        svc = _services.get(svc_key)
    if not svc:
        return False
    try:
        if svc.get("detached"):
            return _port_open(svc["host"], svc["port"])
        return svc["proc"].poll() is None
    except Exception:
        return False


def stop_all() -> None:
    for k in list(_services.keys()):
        stop_service(k)


import atexit as _atexit
_atexit.register(stop_all)
