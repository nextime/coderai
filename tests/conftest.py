import pytest
"""Guards so a runaway test cannot take the host down with it.

On 2026-10-10 a full `pytest tests/` run grew to 46 GB RSS plus 20 GB of swap on a
54 GB machine: a broker test mocked the reconnect delay to zero and the loop it was
driving swallowed the cancellation meant to stop it, so it spun at full speed
allocating ~78 MB/s (AsyncMock records every call it receives). Swap filled, the OOM
killer took the coderai server — which was serving at the time — and the box needed a
hard reset. The kernel log for the final forty minutes was lost with it.

The leak itself is fixed (codai/broker/client.py) and that test now brakes itself. But
"a test can consume the machine" is a property of the test RUN, not of one test, and
the next one will be written by someone who has never heard of this incident. So:

  RSS ceiling   — a watchdog thread samples this process's own RSS and, above the
                  ceiling, dumps every thread's stack and exits 97. A test that wants
                  several GB is a bug; dying with a traceback that names it beats an
                  OOM kill that names whatever happened to be fattest.
  stall ceiling — a hung test is how a slow leak gets the time to become a big one,
                  and it blocks every test behind it. faulthandler records where it
                  is stuck and ends the run rather than waiting forever.

Both write their report to a FILE as well as to stderr, because the process exits
hard: pytest captures stderr per test and discards the buffer when the process does
not unwind. The path is printed on the way out and defaults to
``$TMPDIR/coderai-test-abort-<pid>.log``.

Both are on by default and tunable from the environment:

  CODERAI_TEST_RSS_LIMIT_MB    ceiling in MB (default 6144; 0 disables)
  CODERAI_TEST_STALL_SECONDS   per-test stall limit (default 180; 0 disables)
  CODERAI_TEST_ABORT_LOG       where to write the report

A test that legitimately needs more should raise its own ceiling explicitly rather
than lift the whole suite's.
"""

import faulthandler
import os
import sys
import tempfile
import threading

# Before anything a test imports: see the module for what it is there to prevent.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_guard  # noqa: E402

_cache_guard.install()

_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096

RSS_LIMIT_MB = int(os.environ.get("CODERAI_TEST_RSS_LIMIT_MB") or 6144)
STALL_SECONDS = int(os.environ.get("CODERAI_TEST_STALL_SECONDS") or 180)
ABORT_LOG = os.environ.get("CODERAI_TEST_ABORT_LOG") or os.path.join(
    tempfile.gettempdir(), f"coderai-test-abort-{os.getpid()}.log")

# Sampled often enough that the ceiling is overshot by little: the incident ran at
# 78 MB/s, and even a pathological allocator only gets a fraction of a second.
_SAMPLE_SECONDS = 0.25

_current_test = ["(collection)"]
_log_handle = None


def _rss_mb():
    """This process's resident size in MB, or None where /proc is unavailable."""
    try:
        with open("/proc/self/statm") as handle:
            return int(handle.read().split()[1]) * _PAGE / 1048576
    except Exception:
        return None


def _open_log():
    """The report file, kept open: a watchdog must not need to allocate much to report.

    Opened once up front for the same reason — by the time the ceiling is hit, opening
    a file may itself be what fails.
    """
    global _log_handle
    if _log_handle is None:
        try:
            _log_handle = open(ABORT_LOG, "w", buffering=1)
        except Exception:
            _log_handle = sys.__stderr__
    return _log_handle


def _shout(message):
    """Say it everywhere it might survive the process exiting hard."""
    for stream in (_open_log(), sys.__stderr__):
        try:
            stream.write(message)
            stream.flush()
        except Exception:
            pass
    try:
        os.write(2, message.encode())
    except Exception:
        pass


def _watch_rss(limit_mb):
    while True:
        rss = _rss_mb()
        if rss is None:
            return          # not Linux: nothing to watch with
        if rss > limit_mb:
            _shout(
                f"\n\n*** test run aborted: {rss:.0f} MB resident, over the "
                f"{limit_mb} MB ceiling, during {_current_test[0]}\n"
                f"*** a test allocating this much is a leak, not a workload — the "
                f"stacks in {ABORT_LOG} say where.\n"
                f"*** raise CODERAI_TEST_RSS_LIMIT_MB if this one genuinely needs "
                f"the memory. Exit code 97.\n\n")
            try:
                faulthandler.dump_traceback(file=_open_log(), all_threads=True)
                _open_log().flush()
            except Exception:
                pass
            os._exit(97)
        threading.Event().wait(_SAMPLE_SECONDS)


def pytest_configure(config):
    if RSS_LIMIT_MB > 0 and _rss_mb() is not None:
        threading.Thread(target=_watch_rss, args=(RSS_LIMIT_MB,),
                         name="rss-watchdog", daemon=True).start()


def pytest_runtest_logstart(nodeid, location):
    _current_test[0] = nodeid
    if STALL_SECONDS > 0:
        # exit=True: the stack is written and the run ends. A hung test cannot be
        # waited out — it blocks every test after it, and in CI it blocks forever.
        faulthandler.dump_traceback_later(STALL_SECONDS, exit=True,
                                          file=_open_log())


def pytest_runtest_logfinish(nodeid, location):
    if STALL_SECONDS > 0:
        faulthandler.cancel_dump_traceback_later()


def pytest_sessionfinish(session, exitstatus):
    """Nothing went wrong: drop the empty report rather than leave litter behind."""
    global _log_handle
    if STALL_SECONDS > 0:
        faulthandler.cancel_dump_traceback_later()
    handle, _log_handle = _log_handle, None
    if handle is None or handle is sys.__stderr__:
        return
    try:
        empty = handle.tell() == 0
        handle.close()
        if empty:
            os.unlink(ABORT_LOG)
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _no_test_changes_a_real_model_cache():
    """The guard refuses the operation; this makes sure somebody hears of it when
    the code under test swallowed the error. A background thread may be caught in
    the test after the one that started it."""
    _cache_guard.refused.clear()
    yield
    refused = list(_cache_guard.refused)
    _cache_guard.refused.clear()
    assert not refused, f"tried to change a real model cache: {refused[:3]}"


@pytest.fixture(autouse=True)
def _no_runpod_rate_limit_carryover():
    """A test that receives a RunPod 429 sets the process-wide GraphQL backoff;
    without this, every later test that calls _gql is refused by it."""
    try:
        from codai.api import runpod_client as _rc
    except Exception:
        yield
        return
    _rc._GQL_BACKOFF_UNTIL[0] = 0.0
    _rc._GQL_RECENT = None
    yield
    _rc._GQL_BACKOFF_UNTIL[0] = 0.0
    _rc._GQL_RECENT = None


@pytest.fixture(autouse=True)
def _no_chat_template_carryover():
    """Chat templates are cached per model path (a model's template cannot
    change under us). A test that stubs the fetch would otherwise leave its
    answer visible to every later test asking about the same path."""
    try:
        from codai.models import chat_style as _cs
    except Exception:
        yield
        return
    _cs.forget()
    yield
    _cs.forget()


@pytest.fixture(autouse=True)
def _no_call_sink_carryover():
    """The per-call store for a backend's structured channels (usage, logprobs,
    tool calls, reasoning) lives in a context variable, because a request is an
    asyncio task and `to_thread` copies its context -- see
    codai/backends/base.py.

    Tests share ONE context, so a store opened by one test is still set in the
    next, and a test that pokes `backend._last_logprobs` directly would read the
    earlier test's value instead of the attribute it just set. Request-scoped
    state has to be reset between tests, like the template cache above.
    """
    try:
        from codai.backends import base as _base
    except Exception:
        yield
        return
    _base._CALL_SINK.set(None)
    yield
    _base._CALL_SINK.set(None)


@pytest.fixture(autouse=True)
def _no_test_writes_the_real_runpod_registry(monkeypatch, tmp_path):
    """Pin the RunPod pod registry into tmp_path for EVERY test.

    The registry is a real file in the developer's config dir, and it persists
    between runs. When `TrainerFleet._rent_one` started registering its pods,
    two existing test files began writing fake trainer pods into it -- six
    entries -- which then made an unrelated test
    (test_a_truly_empty_fleet_is_still_empty) fail in a way that survived the
    run and looked like a product bug.

    Per-file fixtures were not enough: any test that rents a pod through the
    normal path writes there, and the next one to do so will be a file nobody
    thought to guard. So it is done once, here, for all of them.
    """
    # The ENVIRONMENT, not a stub of `_pod_registry_path`. Replacing that
    # function broke the tests that are ABOUT it -- the resolver's own
    # behaviour (XDG awareness, the logged path, the config-dir fallback) is
    # something the suite checks, and a blanket patch tests the stub instead.
    # Pointing the environment at tmp_path lets the real resolver run and
    # still land inside the test's own directory.
    monkeypatch.setenv("CODERAI_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    # NOT HOME. Moving HOME for the whole suite broke tests that resolve real
    # paths under it (a portrait lookup, a config load) -- a guard against one
    # side effect must not introduce a wider one.
