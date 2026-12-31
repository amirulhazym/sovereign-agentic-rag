import json

import httpx
import pytest

from app.providers.base import ChatMessage
from app.providers.local_onprem import LocalOnPremLLMAdapter


@pytest.mark.asyncio
async def test_local_native_tools():
    requests = []

    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["tools"]})
        requests.append(json.loads(request.content))
        call = {"function": {"name": "search", "arguments": {"q": "policy"}}}
        msg = (
            {"tool_calls": [call], "thinking": "hidden"}
            if len(requests) == 1
            else {"content": "ok"}
        )
        return httpx.Response(200, json={"message": msg, "done": True, "load_duration": 500000000})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://localhost:11434"
    ) as client:
        provider = LocalOnPremLLMAdapter(client=client)
        tools = [{"type": "function", "function": {"name": "search"}}]
        msgs = [ChatMessage(role="user", content="policy")]
        chunks = [c async for c in provider.stream_answer(msgs, tools=tools)]
        assert chunks[-1].local_timings_ms["model_load_ms"] == 500
        assert "hidden" not in str(chunks)
        call = next(c.tool_calls[0] for c in chunks if c.tool_calls)
        msgs.extend(
            [
                ChatMessage(role="assistant", content="", tool_calls=[call]),
                ChatMessage(role="tool", name="search", tool_call_id=call.id, content="yes"),
            ]
        )
        _ = [c async for c in provider.stream_answer(msgs, tools=tools)]
        assert requests[0]["tools"] == tools
        assert requests[1]["messages"][-1]["tool_name"] == "search"
        assert (
            requests[1]["messages"][-2]["tool_calls"][0]["function"]["arguments"]["q"] == "policy"
        )
