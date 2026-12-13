"""A non-streaming inference request waits for a cold model like a streaming one.

The streaming path retries the engine's not-ready answers behind keepalives; the
non-streaming path forwarded once and returned the first 503 -- so a cold model
answered stream:true and 503'd stream:false (zeiss, 2026-11-27).
"""
import inspect

from codai.frontproxy import app as F


def test_only_declined_before_work_statuses_are_retried():
    # 500/502/504 can follow work that already started; those must not be re-sent.
    assert F._NONSTREAM_RETRY_STATUS == {425, 429, 503}


def test_the_wait_matches_the_streaming_paths_budget():
    assert F._NONSTREAM_RETRIES * F._NONSTREAM_RETRY_S >= 25.0


def test_the_non_streaming_forward_retries_not_ready_answers():
    src = inspect.getsource(F.FrontProxy.proxy)
    i = src.index("rp_resp = await self._lc(engine, path).send(rp_req, stream=True)")
    tail = src[i:i + 2500]
    assert "_NONSTREAM_RETRY_STATUS" in tail and "_NONSTREAM_RETRIES" in tail
    assert "is_inference_path(path)" in tail            # only inference, never admin/data
    assert "build_request(" in tail                     # a fresh request per attempt


def test_no_retry_once_the_client_has_left():
    # Each retry asks the engine for the model again: retrying for a client that
    # left re-ran a failed load for nobody (zeiss, 2026-12-12: ~15 reloads).
    src = inspect.getsource(F.FrontProxy.proxy)
    i = src.index("for _try in range(_NONSTREAM_RETRIES):")
    loop = src[i:i + 2500]
    assert loop.count("_client_gone(request)") == 2    # before the wait and after it


def test_client_gone_reads_the_disconnect_and_never_raises():
    import asyncio

    class R:
        def __init__(self, v):
            self.v = v

        async def is_disconnected(self):
            if isinstance(self.v, Exception):
                raise self.v
            return self.v

    run = asyncio.run
    assert run(F._client_gone(R(True))) is True
    assert run(F._client_gone(R(False))) is False
    assert run(F._client_gone(R(RuntimeError("x")))) is False
