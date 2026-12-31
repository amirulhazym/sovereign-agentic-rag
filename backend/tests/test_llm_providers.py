"""Tests for Dual-Mode LLMProvider seam, native Ollama `/api/chat`, and dual prompt profiles."""

import json

import httpx
from pydantic import BaseModel

from app.providers.base import ChatMessage, StreamChunk, extract_json_object
from app.providers.cloud_deepseek import CloudDeepSeekLLMAdapter
from app.providers.local_onprem import (
    LocalOnPremLLMAdapter,
    StreamingThinkFilter,
    resolve_ollama_native_url,
    strip_thinking_blocks,
)
from app.providers.prompts import (
    COMPACT_LOCAL_SYSTEM_PROMPT,
    STATIC_GROUNDED_SYSTEM_PROMPT,
    build_grounded_messages,
)
from app.schemas.workspace import ParentChunkRecord


class _RouterDecision(BaseModel):
    route: str
    language: str


def _sample_parent(doc_id: str, page: int, content: str) -> ParentChunkRecord:
    return ParentChunkRecord(
        parent_id=f"{doc_id}_p{page}_s0",
        doc_id=doc_id,
        collection_id="malaysian_enterprise_policy",
        filename=f"{doc_id}.pdf",
        page_number=page,
        section_header="Policy",
        breadcrumb=f"{doc_id}.pdf | Page {page} > Policy",
        content=content,
        token_count=20,
    )


def test_build_grounded_messages_enforces_dual_profiles_and_alias_ordering() -> None:
    """Verify CLOUD >=1024-tok prefix, compact LOCAL prompt, no OT collision, and [1]/[2] order."""
    # DeepSeek 1,024-token prefix caching threshold met AND colliding Example 2 removed
    assert len(STATIC_GROUNDED_SYSTEM_PROMPT.split()) >= 750
    assert "[hr_policy_my:p12]" not in STATIC_GROUNDED_SYSTEM_PROMPT
    assert len(COMPACT_LOCAL_SYSTEM_PROMPT.split()) <= 200

    p_late = _sample_parent("hr_my", 12, "Klausa 4.2 OT 2x")
    p_early = _sample_parent("hr_my", 3, "Waktu kerja 9am-6pm")

    cloud_messages = build_grounded_messages(
        collection_id="malaysian_enterprise_policy",
        collection_description="Malaysian HR & PDPA compliance documents",
        history=[
            ChatMessage(role="user", content="Hi"),
            ChatMessage(role="assistant", content="Hello, how can I help?"),
        ],
        parents=[p_late, p_early],
        question="Apa prosedur tuntutan OT?",
        inference_mode="CLOUD_API",
    )

    assert cloud_messages[0].role == "system"
    assert cloud_messages[0].content == STATIC_GROUNDED_SYSTEM_PROMPT
    assert cloud_messages[1].role == "system"
    assert "malaysian_enterprise_policy" in cloud_messages[1].content
    assert [m.role for m in cloud_messages[2:4]] == ["user", "assistant"]

    user_prompt = cloud_messages[-1].content
    assert "<<<SOURCE [1]>>>\nDocument: hr_my.pdf (Page 3)" in user_prompt
    assert "<<<SOURCE [2]>>>\nDocument: hr_my.pdf (Page 12)" in user_prompt
    # Page 3 must precede page 12 deterministically regardless of input order
    assert user_prompt.index("Page 3") < user_prompt.index("Page 12")
    assert user_prompt.endswith("Apa prosedur tuntutan OT?")

    local_messages = build_grounded_messages(
        collection_id="malaysian_enterprise_policy",
        collection_description="Malaysian HR & PDPA compliance documents",
        history=[],
        parents=[p_late, p_early],
        question="Apa prosedur tuntutan OT?",
        inference_mode="LOCAL_ONPREM",
    )
    assert local_messages[0].content == COMPACT_LOCAL_SYSTEM_PROMPT


def test_qwen3_8_think_block_stripping_handles_chunk_boundaries() -> None:
    """Verify <think>...</think> reasoning spans are stripped even across split SSE chunks."""
    raw = "<think>\nLet me analyze step by step.\n</think>\nMenurut polisi [1], bayaran 2x."
    assert strip_thinking_blocks(raw) == "Menurut polisi [1], bayaran 2x."

    filt = StreamingThinkFilter()
    split_tokens = [
        "<thi",
        "nk>internal ",
        "reasoning</th",
        "ink>\n\n",
        "Bayaran ",
        "2x [1].",
    ]
    emitted = "".join(filt.feed(tok) for tok in split_tokens) + filt.flush()
    assert emitted == "Bayaran 2x [1]."


async def test_local_onprem_adapter_uses_native_api_chat_with_think_false() -> None:
    """Verify LocalOnPremLLMAdapter calls native `/api/chat` with `think: false` and NDJSON."""
    assert resolve_ollama_native_url("http://127.0.0.1:11434/v1", "/api/chat") == (
        "http://127.0.0.1:11434/api/chat"
    )
    assert resolve_ollama_native_url("http://127.0.0.1:11434", "/api/tags") == (
        "http://127.0.0.1:11434/api/tags"
    )

    captured_requests: list[tuple[str, dict]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((request.url.path, body))
        if not body.get("stream"):
            msg_json = '{"route": "single_collection", "language": "ms"}'
            return httpx.Response(
                200,
                json={
                    "message": {"role": "assistant", "content": f"<think>quick</think>{msg_json}"},
                    "done": True,
                    "prompt_eval_count": 120,
                    "eval_count": 18,
                },
            )
        ndjson_body = (
            '{"message":{"role":"assistant","content":"<think>plan</think>Menurut "},'
            '"done":false}\n'
            '{"message":{"role":"assistant","content":"[1]."},"done":false}\n'
            '{"message":{"role":"assistant","content":""},"done":true,'
            '"prompt_eval_count":340,"eval_count":14}\n'
        )
        return httpx.Response(200, content=ndjson_body.encode("utf-8"))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="http://mock-ollama/v1") as client:
        adapter = LocalOnPremLLMAdapter(
            client=client,
            model="hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M",
        )
        assert await adapter.ping() is True

        decision = await adapter.generate_structured(
            [ChatMessage(role="user", content="Apa prosedur OT?")],
            _RouterDecision,
        )
        assert decision.route == "single_collection"
        assert decision.language == "ms"
        path0, body0 = captured_requests[0]
        assert path0 == "/api/chat"
        assert body0["think"] is False
        assert body0["format"] == _RouterDecision.model_json_schema()
        assert body0["options"]["temperature"] == 0.0
        assert body0["options"]["num_ctx"] == 8192
        assert "/no_think" in body0["messages"][-1]["content"]

        stream_chunks: list[StreamChunk] = []
        async for chunk in adapter.stream_answer(
            [
                ChatMessage(role="system", content="Compact local instructions"),
                ChatMessage(role="system", content="Active Collection descriptor"),
                ChatMessage(role="user", content="Apa prosedur OT?"),
            ]
        ):
            stream_chunks.append(chunk)

        text = "".join(c.delta for c in stream_chunks if c.delta)
        assert text == "Menurut [1]."
        final_chunk = stream_chunks[-1]
        assert final_chunk.is_final is True
        assert final_chunk.prompt_tokens == 340
        assert final_chunk.completion_tokens == 14

        path1, body1 = captured_requests[1]
        assert path1 == "/api/chat"
        assert body1["think"] is False
        assert body1["stream"] is True
        assert body1["options"]["temperature"] == 0.15
        assert body1["options"]["num_ctx"] == 8192
        # Qwen3.8 Jinja template rejects system messages after index 0
        sent_roles = [m["role"] for m in body1["messages"]]
        assert sent_roles == ["system", "user"]
        assert "Compact local instructions" in body1["messages"][0]["content"]
        assert "Active Collection descriptor" in body1["messages"][0]["content"]


async def test_cloud_deepseek_adapter_extracts_prefix_cache_hits() -> None:
    """Verify CloudDeepSeekLLMAdapter enforces JSON mode and reads usage + cache hits."""
    captured_payloads: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if not body.get("stream"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": '{"route": "direct", "language": "en"}'}}
                    ]
                },
            )
        usage_json = (
            '{"choices":[],"usage":{"prompt_tokens":1400,'
            '"completion_tokens":12,"prompt_cache_hit_tokens":1280}}'
        )
        sse_body = (
            'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
            f"data: {usage_json}\n\n"
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=sse_body.encode("utf-8"))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        transport=transport, base_url="https://mock-deepseek.local"
    ) as client:
        adapter = CloudDeepSeekLLMAdapter(
            client=client,
            api_key="sk-test",
            model="deepseek-flash",
        )
        decision = await adapter.generate_structured(
            [ChatMessage(role="user", content="Hello")],
            _RouterDecision,
        )
        assert decision.route == "direct"
        assert captured_payloads[0]["response_format"] == {"type": "json_object"}
        assert captured_payloads[0]["temperature"] == 0.0

        chunks: list[StreamChunk] = []
        async for chunk in adapter.stream_answer([ChatMessage(role="user", content="Hello")]):
            chunks.append(chunk)

        assert "".join(c.delta for c in chunks if c.delta) == "Hello world"
        assert chunks[-1].cache_hit_tokens == 1280
        assert chunks[-1].prompt_tokens == 1400
        assert chunks[-1].completion_tokens == 12


def test_extract_json_object_recovers_truncated_control_payloads() -> None:
    """Verify truncated Grader/Rewriter JSON from small local 4B models recovers cleanly."""
    truncated_grader = (
        '{"is_sufficient": true, "approved_parent_ids": ["hr_p2_s0"], '
        '"reason": "Passage explicitly confirms 2.0x public holiday overtime'
    )
    recovered = extract_json_object(truncated_grader)
    assert recovered["is_sufficient"] is True
    assert recovered["approved_parent_ids"] == ["hr_p2_s0"]

    truncated_rewriter = '{"queries": ["kerja lebih masa OT", "overtime"], "reasoning": "bridg'
    recovered_rw = extract_json_object(truncated_rewriter)
    assert recovered_rw["queries"] == ["kerja lebih masa OT", "overtime"]
