"""F04 TDD regression test: explicit JSON schema in semantic prompt & Ollama format grammar."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.agents.routing.semantic_interpreter import (
    _INTERPRETER_SYSTEM_PROMPT,
    SemanticInterpretationResult,
)
from app.providers.base import ChatMessage
from app.providers.local_onprem import LocalOnPremLLMAdapter


def test_semantic_interpreter_prompt_explicitly_declares_all_strict_schema_fields() -> None:
    """Every field in SemanticInterpretationResult must be explicitly named in the system prompt."""
    for field_name in SemanticInterpretationResult.model_fields:
        assert field_name in _INTERPRETER_SYSTEM_PROMPT, (
            f"System prompt omits strict schema key {field_name!r}."
        )


@pytest.mark.asyncio
async def test_local_ollama_generate_structured_passes_json_schema_format() -> None:
    """Ollama /api/chat must receive schema.model_json_schema() for grammar-constrained JSON."""
    captured: list[dict[str, Any]] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "intent": "workspace_lookup",
                            "language": "ms",
                            "has_greeting": True,
                            "topic": "overtime public holiday",
                            "supported_subquery": "overtime public holiday",
                            "unsupported_category": "",
                            "refers_to_turn": None,
                            "needs_current_information": False,
                            "uncertainty": 0.1,
                        }
                    ),
                }
            },
        )

    client = httpx.AsyncClient(
        base_url="http://localhost:11434/v1",
        transport=httpx.MockTransport(_handler),
    )
    adapter = LocalOnPremLLMAdapter(client=client, model="qwen-test", api_key="ollama")
    try:
        res = await adapter.generate_structured(
            [ChatMessage(role="user", content="test")],
            SemanticInterpretationResult,
        )
    finally:
        await client.aclose()

    assert res.intent == "workspace_lookup"
    assert len(captured) == 1
    assert isinstance(captured[0]["format"], dict)
    assert "properties" in captured[0]["format"]
    assert "intent" in captured[0]["format"]["properties"]
