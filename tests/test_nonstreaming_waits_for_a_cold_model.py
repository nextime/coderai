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
