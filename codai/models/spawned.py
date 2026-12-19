"""Engine servers a coderai engine process started, so none outlives it unseen.

A detached engine (Strata: its launcher starts the server and exits) is not a
child that dies with the coderai engine process, and coderai only knows it
through an in-memory table. When that table forgets it -- the model was
disabled or removed, the engine process was stopped or killed before its atexit
hook finished -- the server keeps its VRAM with nothing left to stop it (zeiss,
2026-12-13: a Strata holding 23.2 GB after its entry was disabled starved the
quantizer into CUDA OOM).

So every such server is written to a small ledger per engine process name, and
removed when it is stopped. Whatever finds a ledger entry its owner no longer
tracks -- the engine process starting again, or the front after stopping it --
stops that server: its own stop command, then the kernel's ``cgroup.kill`` on
its memory cgroup, which takes every process born inside it.
"""
import json
import os
import signal
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

_lock = threading.Lock()


def ledger_dir() -> Path:
    return Path(os.environ.get("CODERAI_SPAWNED_DIR")
                or os.path.join(tempfile.gettempdir(), "coderai-spawned"))


def owner() -> str:
    """This process's engine name (what the front calls it)."""
    return (os.environ.get("CODERAI_ENGINE_NAME") or os.environ.get("CODERAI_ENGINE_BACKEND")
            or "main")


def _path(who: str) -> Path:
    slug = "".join(c if c.isalnum() or c in "._-" else "-" for c in who)[:80] or "main"
    return ledger_dir() / f"{slug}.json"


def _read(who: str) -> dict:
    try:
        data = json.loads(_path(who).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(who: str, data: dict) -> None:
    p = _path(who)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, p)
    except OSError as exc:
        print(f"[spawned] cannot write {p}: {exc}", flush=True)


def record(key: str, info: dict, who: Optional[str] = None) -> None:
    """Remember a server this process started (info: host, port, cgroup, stop
    argv/cwd/env -- never a bearer)."""
    who = who or owner()
    with _lock:
        data = _read(who)
        data[key] = dict(info, recorded=time.time(), pid=os.getpid())
        _write(who, data)


def forget(key: str, who: Optional[str] = None) -> None:
    who = who or owner()
    with _lock:
        data = _read(who)
        if data.pop(key, None) is not None:
            _write(who, data)


def entries(who: Optional[str] = None) -> dict:
    return _read(who or owner())


def _port_open(host: str, port) -> bool:
    try:
        with socket.create_connection((host or "127.0.0.1", int(port)), timeout=1):
            return True
    except Exception:
        return False


def cgroup_procs(group) -> list:
    try:
        return [int(x) for x in (Path(group) / "cgroup.procs").read_text().split()]
    except (OSError, ValueError, TypeError):
        return []


def kill_cgroup(group, wait_s: float = 15.0) -> bool:
    """Kill every process in ``group``; True when it is empty afterwards."""
    if not group or not Path(group).is_dir():
        return True
    if not cgroup_procs(group):
        return True
    kill = Path(group) / "cgroup.kill"
    try:
        if kill.exists():
            kill.write_text("1")
        else:
            raise OSError("no cgroup.kill")
    except OSError:
        for pid in cgroup_procs(group):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    deadline = time.time() + wait_s
    while time.time() < deadline and cgroup_procs(group):
        time.sleep(0.2)
    return not cgroup_procs(group)


def hard_kill(pid=None, group=None, wait_s: float = 10.0) -> bool:
    """The last step of a stop that did not take: SIGKILL ``pid`` and every
    descendant of it, then everything left in its memory cgroup ``group``.
    True when neither the process nor anything in the group is left.

    A server that ignored terminate and kill on its own pid can still be held
    up by a child (a helper it forked, a process stuck in the driver), and
    only the whole tree going away gives the card back."""
    victims = []
    if pid:
        try:
            import psutil
            root = psutil.Process(int(pid))
            victims = root.children(recursive=True) + [root]
        except Exception:
            victims = []
        for v in victims:
            try:
                v.kill()
            except Exception:
                pass
    emptied = kill_cgroup(group, wait_s=wait_s) if group else True
    deadline = time.time() + wait_s
    alive = []
    while True:
        alive = []
        for v in victims:
            try:
                if v.is_running() and v.status() != "zombie":
                    alive.append(v)
            except Exception:
                pass
        if not alive or time.time() >= deadline:
            break
        time.sleep(0.2)
    return not alive and emptied


def stop_entry(info: dict, label: str = "") -> bool:
    """Stop one recorded server: its stop command while its port answers, then
    its cgroup. True when nothing of it is left that can be seen."""
    host, port, group = info.get("host"), info.get("port"), info.get("cgroup")
    stop = info.get("stop_argv")
    if stop and port and _port_open(host, port):
        try:
            env = os.environ.copy()
            env.update(info.get("stop_env") or {})
            subprocess.run(stop, cwd=info.get("stop_cwd") or None, env=env, timeout=120,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            print(f"[spawned] {label}: stop command failed: {exc}", flush=True)
        deadline = time.time() + 30
        while time.time() < deadline and _port_open(host, port):
            time.sleep(1)
    gone = kill_cgroup(group)
    if port and _port_open(host, port) and not group:
        gone = False
    return gone


def reap(who: Optional[str] = None, *, keep=None) -> list:
    """Stop every server in ``who``'s ledger except the keys in ``keep`` (those
    its owner still tracks). Returns the keys stopped."""
    who = who or owner()
    keep = set(keep or ())
    with _lock:
        data = _read(who)
    done = []
    for key, info in list(data.items()):
        if key in keep:
            continue
        label = f"{who}:{key.split('::', 1)[-1]}"
        ok = stop_entry(info, label)
        print(f"[spawned] {label}: an engine server nobody tracks any more "
              + ("was stopped" if ok else "could NOT be stopped; its VRAM may still be held"),
              flush=True)
        if ok:
            done.append(key)
    if done:
        with _lock:
            data = _read(who)
            for k in done:
                data.pop(k, None)
            _write(who, data)
    return done
