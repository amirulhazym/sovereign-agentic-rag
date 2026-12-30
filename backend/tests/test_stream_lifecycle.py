import asyncio

import pytest

from app.api.v1.routers.chat import _heartbeat


@pytest.mark.asyncio
async def test_cancel_during_tool_wait_closes_generator():
    stopped = asyncio.Event()

    async def events():
        try:
            await asyncio.Event().wait()
            yield "never"
        finally:
            stopped.set()

    stream = _heartbeat(events(), interval=0.01)
    assert (await anext(stream)).startswith(":")
    await stream.aclose()
    assert stopped.is_set()
