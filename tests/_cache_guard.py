"""No test may change a REAL model cache, whatever HOME or HF_HOME say.

On 2026-12-21 a test that runs ``main()`` started the start-up migration that
moves GGUFs out of the HuggingFace cache. HOME pointed at an empty directory and
HF_HOME still at the real cache, so it copied 9 GB onto the system disk until
that was full. Left to finish, it would have DELETED the repos it had copied.
Another test had been leaving a one-byte "model" in the real cache on every run.

Redirecting variables is not enough: the paths come from several of them, from
the configuration, and from the password database, and a test may set its own. So
the operations themselves are refused, through an audit hook: opening for
writing, removing, renaming, creating -- and copying OUT, which is how the disk
filled up. Reading is allowed.

A refusal raises PermissionError and is also recorded, because the code under
test may well swallow it: conftest.py fails the test that caused it. The hook
sees this process only, not one a test starts.
"""

import json
import os
import pwd
import sys

_WRITE = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

#: Set by a runner that already points the cache variables at a scratch
#: directory: those are then not protected. The user's own caches always are.
DISPOSABLE = "CODERAI_TEST_CACHES_ARE_DISPOSABLE"


def real_cache_roots() -> list:
    home = pwd.getpwuid(os.getuid()).pw_dir
    found = [os.path.join(home, ".cache", "huggingface"),
             os.path.join(home, ".cache", "coderai", "models")]
    for cfg in (os.path.join(home, ".coderai", "config.json"),
                os.path.join(home, ".config", "coderai", "config.json")):
        try:
            with open(cfg) as fh:
                models = json.load(fh).get("models") or {}
        except Exception:
            continue
        found += [models.get(k) for k in (
            "hf_cache_dir", "gguf_cache_dir", "civitai_cache_dir")]
    if not os.environ.get(DISPOSABLE):
        found += [os.environ.get(k) for k in (
            "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
            "TRANSFORMERS_CACHE", "CODERAI_CACHE_DIR")]
    return sorted({os.path.realpath(os.path.expanduser(str(p))) for p in found if p})


roots: list = []            # what is protected now
refused: list = []          # what was refused since it was last cleared


def _inside(path) -> bool:
    try:
        path = os.path.abspath(os.fsdecode(path))
    except (TypeError, ValueError):
        return False                        # a file descriptor
    # Where it leads, and where it is: removing a link inside the cache changes
    # the cache even when the link points out of it.
    for real in (os.path.realpath(path),
                 os.path.join(os.path.realpath(os.path.dirname(path)),
                              os.path.basename(path))):
        for root in roots:
            if real == root or real.startswith(root + os.sep):
                return True
    return False


#: event -> which of its arguments are paths that must not be in a real cache
_PATHS = {"os.remove": (0,), "os.rmdir": (0,), "os.mkdir": (0,), "os.truncate": (0,),
          "os.rename": (0, 1), "os.link": (1,), "os.symlink": (1,),
          "shutil.rmtree": (0,), "shutil.move": (0, 1),
          "shutil.copyfile": (0, 1), "shutil.copytree": (0, 1)}


def _hook(event, args):
    if event == "open":
        if not (isinstance(args[2], int) and args[2] & _WRITE):
            return
        which = (0,)
    else:
        which = _PATHS.get(event)
        if which is None:
            return
    if not roots:
        return
    for i in which:
        if _inside(args[i]):
            if event == "os.mkdir" and os.path.isdir(args[i]):
                raise FileExistsError(17, "File exists", os.fsdecode(args[i]))
            what = f"{event} {os.fsdecode(args[i])}"
            refused.append(what)
            raise PermissionError(f"a test may not change a real model cache: {what}")


def install() -> None:
    roots[:] = real_cache_roots()
    sys.addaudithook(_hook)
