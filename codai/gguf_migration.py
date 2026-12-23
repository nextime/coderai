# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Moving GGUFs out of the HuggingFace cache into the flat GGUF cache.

Every engine does this at start-up, on a daemon thread that dies with the
process. It used to copy straight onto the final name, take any file already
there for a finished copy, and then delete the repo -- so a copy cut short by a
restart became "migrated" on the next start, and the good original was deleted
for it. Truncated copies made that way were found on a real install.

What decides here is therefore the BYTES. A copy only gets its final name when
it is complete, and a repo is only deleted when the whole content of every GGUF
of every revision has been found in the destination, nothing in the
configuration points at it, and nothing about it changed meanwhile. In every
doubtful case the repo stays: that costs disk space, the other mistake costs the
model.
"""

import contextlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Iterable, Iterator, List, Optional

#: Left free on the destination disk after a copy: a full disk stops everything
#: else on the machine, a GGUF left in the HF cache stops nothing.
SPACE_MARGIN = 10 * 1024 ** 3

#: Files that may be deleted along with the GGUFs they describe.
_TRIVIAL_EXTS = {".json", ".txt", ".md", ".py", ".gitattributes", ".model",
                 ".tiktoken", ".vocab"}

_LOCK = ".gguf-migration.lock"
_TMP_SUFFIX = ".migrating"
_CHUNK = 8 * 1024 * 1024


def _say(msg: str) -> None:
    print(f"[gguf-migration] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _only_one(gguf_cache: str) -> Iterator[bool]:
    """Yield True in the one process that may migrate into ``gguf_cache`` now.

    An advisory lock on a file, so a killed process releases it by dying. Several
    engines start together and each of them comes through here.
    """
    try:
        import fcntl
    except ImportError:                     # no flock (Windows): do not migrate
        yield False
        return
    with open(os.path.join(gguf_cache, _LOCK), "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        yield True


def _remove_stale_temporaries(gguf_cache: str) -> None:
    """Only while holding the lock: nobody can still be writing one then."""
    for name in os.listdir(gguf_cache):
        if name.startswith(".") and name.endswith(_TMP_SUFFIX):
            with contextlib.suppress(OSError):
                os.unlink(os.path.join(gguf_cache, name))


def _starts_with_all_of(whole: str, part: str) -> bool:
    """Whether the bytes of ``part`` are exactly how ``whole`` begins."""
    with open(whole, "rb") as a, open(part, "rb") as b:
        while True:
            want = b.read(_CHUNK)
            if not want:
                return True
            if a.read(len(want)) != want:
                return False


def _copy(src: str, dest: str) -> None:
    """Copy so that ``dest`` never exists incomplete, whenever this is killed."""
    size = os.path.getsize(src)
    tmp = os.path.join(os.path.dirname(dest),
                       f".{os.path.basename(dest)}.{os.getpid()}{_TMP_SUFFIX}")
    try:
        shutil.copyfile(src, tmp)
        with open(tmp, "rb+") as fh:
            os.fsync(fh.fileno())
        got = os.path.getsize(tmp)
        if got != size or os.path.getsize(src) != size:
            raise OSError(f"copied {got} of {size} bytes")
        shutil.copystat(src, tmp)
        os.replace(tmp, dest)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    # The name too must survive a power cut before anybody deletes the source.
    fd = os.open(os.path.dirname(dest), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _put(src: str, dest: str) -> Optional[bool]:
    """Bring ``src`` to ``dest`` if that is safe. True: copied. None: a file of
    the right size is there already. False: left alone (and said why)."""
    size = os.path.getsize(src)
    if os.path.lexists(dest):
        have = os.path.getsize(dest) if os.path.isfile(dest) else -1
        if have == size:
            return None
        # Shorter, and exactly how the source begins: a copy that was cut off.
        # Anything else under this name is another model (`mmproj-F16.gguf` is
        # in many repos) and is not ours to replace.
        if os.path.islink(dest) or not (0 <= have < size) \
                or not _starts_with_all_of(src, dest):
            _say(f"{os.path.basename(dest)}: a different file has this name in "
                 f"{os.path.dirname(dest)}; not migrated")
            return False
        _say(f"{os.path.basename(dest)}: {have} of {size} bytes, a copy that was "
             f"cut off; copying it again")
    free = shutil.disk_usage(os.path.dirname(dest)).free
    if free - size < SPACE_MARGIN:
        _say(f"{os.path.basename(dest)}: needs {size / 1e9:.1f} GB and only "
             f"{free / 1e9:.1f} GB is free in {os.path.dirname(dest)} (keeping "
             f"{SPACE_MARGIN / 1e9:.0f} GB); not migrated")
        return False
    _copy(src, dest)
    return True


# --------------------------------------------------------------------------- #
# may a repo go?
# --------------------------------------------------------------------------- #
def _strings(value) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


def _configured_strings(config_files: Iterable) -> Optional[List[str]]:
    """Every string in the configuration, or None when it cannot be known."""
    out, seen = [], False
    for path in config_files:
        try:
            with open(path) as fh:
                out.extend(_strings(json.load(fh)))
            seen = True
        except FileNotFoundError:
            continue
        except Exception:
            return None
    return out if seen else None


def _referenced(repo_dir: str, repo_id: str, strings: List[str]) -> bool:
    """Whether the configuration names this repo: by a path into it, by a path
    that leads into it through a link, or by its id."""
    real = os.path.realpath(repo_dir)
    folder = os.path.basename(real).lower()
    for s in strings:
        low = s.lower()
        if folder in low or repo_id.lower() in low:
            return True
        # Also inside a longer string: launch arguments carry paths (`-md <file>`).
        for token in {s, *re.split(r"[\s=,'\"]+", s)}:
            if token.startswith(("/", "~")):
                p = os.path.realpath(os.path.expanduser(token))
                if p == real or p.startswith(real + os.sep):
                    return True
    return False


def _contents(repo_dir: str) -> Optional[dict]:
    """``{path: (size, mtime_ns)}`` of the repo's snapshot files, or None when it
    is not a finished set: a download is running, a link leads nowhere, or there
    is a blob no revision explains."""
    files, blobs = {}, set()
    for base, _dirs, names in os.walk(os.path.join(repo_dir, "snapshots")):
        for name in names:
            path = os.path.join(base, name)
            try:
                st = os.stat(path)
            except OSError:
                return None
            files[path] = (st.st_size, st.st_mtime_ns)
            blobs.add(os.path.realpath(path))
    blob_dir = os.path.join(os.path.realpath(repo_dir), "blobs")
    if os.path.isdir(blob_dir):
        for name in os.listdir(blob_dir):       # `<sha>.incomplete` included
            if os.path.join(blob_dir, name) not in blobs:
                return None
    return files


def _deletable(repo_dir: str, repo_id: str, gguf_cache: str, clashing: set,
               config_files: list) -> bool:
    """Whether everything worth keeping in this repo is safe in ``gguf_cache``."""
    before = _contents(repo_dir)
    if not before:
        return False
    ggufs = [p for p in before if p.endswith(".gguf")]
    others = [p for p in before if not p.endswith(".gguf")]
    if not ggufs or any(os.path.splitext(p)[1].lower() not in _TRIVIAL_EXTS
                        and os.path.basename(p) not in _TRIVIAL_EXTS for p in others):
        return False
    # Before the comparison below: it reads every byte twice.
    strings = _configured_strings(config_files)
    if strings is None or _referenced(repo_dir, repo_id, strings):
        return False
    inside = os.path.realpath(repo_dir) + os.sep
    for path in ggufs:
        dest = os.path.join(gguf_cache, os.path.basename(path))
        if (os.path.basename(path) in clashing or not os.path.isfile(dest)
                or os.path.realpath(dest).startswith(inside)
                or os.path.getsize(dest) != before[path][0]
                # Two quantisations of one architecture have the same size.
                or not _starts_with_all_of(path, dest)):
            return False
    # That took minutes. Nothing may have changed under it.
    strings = _configured_strings(config_files)
    return (_contents(repo_dir) == before and strings is not None
            and not _referenced(repo_dir, repo_id, strings))


# --------------------------------------------------------------------------- #
def migrate(hf_dir: str, gguf_cache: str, config_files: Iterable = ()) -> None:
    """Copy the GGUFs of ``hf_dir`` into ``gguf_cache``; delete the repos that
    held nothing else. ``config_files`` are the JSON files whose references keep
    a repo; without a readable one, nothing is deleted."""
    if not os.path.isdir(hf_dir):
        return
    config_files = [Path(p) for p in config_files]
    with _only_one(gguf_cache) as mine:
        if not mine:
            return
        _remove_stale_temporaries(gguf_cache)
        from huggingface_hub import scan_cache_dir
        repos = [r for r in scan_cache_dir(hf_dir).repos
                 if r.repo_type == "model" and any(
                     f.file_name.endswith(".gguf")
                     for rev in r.revisions for f in rev.files)]

        # The destination is flat, so names from different places can meet there.
        by_name: dict = {}
        latest = {}
        for r in repos:
            latest[r.repo_id] = max(r.revisions, key=lambda v: v.last_modified)
            for rev in r.revisions:
                for f in rev.files:
                    if f.file_name.endswith(".gguf"):
                        by_name.setdefault(os.path.basename(f.file_name), set()).add(
                            os.path.realpath(str(f.file_path)))
        clashing = {name for name, blobs in by_name.items() if len(blobs) > 1}
        for name in sorted(clashing):
            _say(f"{name}: {len(by_name[name])} different files in the HuggingFace "
                 f"cache have this name; not migrated")

        copied = 0
        for r in repos:
            for f in latest[r.repo_id].files:
                name = os.path.basename(f.file_name)
                if not name.endswith(".gguf") or name in clashing:
                    continue
                try:
                    if _put(os.path.realpath(str(f.file_path)),
                            os.path.join(gguf_cache, name)):
                        copied += 1
                except OSError as exc:
                    _say(f"{name}: could not be migrated: {exc}")

        deleted = 0
        for r in repos:
            try:
                if _deletable(str(r.repo_path), r.repo_id, gguf_cache, clashing,
                              config_files):
                    shutil.rmtree(r.repo_path)
                    deleted += 1
                    _say(f"{r.repo_id}: migrated; its HuggingFace cache entry is removed")
            except OSError as exc:
                _say(f"{r.repo_id}: kept: {exc}")
        if copied or deleted:
            _say(f"{copied} file(s) copied to {gguf_cache}, {deleted} "
                 f"HuggingFace cache entries removed")
