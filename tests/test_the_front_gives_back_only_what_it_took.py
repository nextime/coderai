"""The front's queue slots, swap turns and rate locks: each given back once, and
only by a request that held it."""
import asyncio

import pytest

from codai.config import Config
from codai.frontproxy.app import FrontProxy
from codai.frontproxy.registry import Engine


@pytest.fixture
def front(monkeypatch):
    f = FrontProxy(Config())
    engine = Engine(id=0, gpu=None, port=1, name="e", capabilities={"transformers"},
                    env={"CODERAI_COSITED_URLS": "http://x", "CODERAI_GPU_GROUP": "g"})
    engine.healthy = True
    f.registry.add(engine)
    monkeypatch.setattr(f, "_model_capacity", lambda m: 1)
    return f


class Req:
    headers, query_params = {}, {}


def _chat(front):
    return front._stream_with_keepalive(
        Req(), front.registry.get(0), "/v1/chat/completions", b"{}", "m", "silent", False)


def test_a_refused_queue_slot_is_not_released(front, monkeypatch):
    """`queue full` never held a slot; releasing one let a waiter run beside the
    request that did."""
    monkeypatch.setattr(front, "_queue_max_waiting", lambda: 0)

    async def main():
        key = front._queue_key("m")
        await front.reqqueue.acquire(key, 1, 0)
        out = b"".join([c async for c in (await _chat(front)).body_iterator])
        assert b"queue is full" in out
        assert front.reqqueue._active == {key: 1}
    asyncio.run(main())


def test_a_swap_turn_granted_as_the_client_leaves_is_given_back(front):
    async def main():
        gate = front._swap_gate_for(front.registry.get(0))
        real, granted = gate.acquire, asyncio.Event()

        async def acquire(key, resident=False):
            await real(key, resident=resident)
            granted.set()
        gate.acquire = acquire
        task = asyncio.create_task(anext((await _chat(front)).body_iterator))
        await granted.wait()                # taken, and not yet seen by the request
        task.cancel()
        await asyncio.wait({task})
        assert gate._running == 0, "the next model would wait for ever"
    asyncio.run(main())


@pytest.mark.parametrize("stream", [False, True])
def test_a_brokered_request_cancelled_while_queued_frees_the_card(front, stream):
    async def main():
        gate = front._swap_gate_for(front.registry.get(0))
        key = front._queue_key("m")
        await front.reqqueue.acquire(key, 1, 9)
        call = dict(method="POST", path="/v1/chat/completions", headers={}, query={},
                    body=b'{"model": "m"}')

        async def ask():
            if not stream:
                return await front.broker_execute(**call)
            async for _ in front.broker_execute_stream(**call):
                pass
        task = asyncio.create_task(ask())
        while not front.reqqueue.snapshot():
            assert not task.done(), task.result()
            await asyncio.sleep(0.01)
        assert gate._running == 1
        task.cancel()
        await asyncio.wait({task})
        assert gate._running == 0
        assert front.reqqueue._active == {key: 1} and not front.reqqueue.snapshot()
    asyncio.run(main())
