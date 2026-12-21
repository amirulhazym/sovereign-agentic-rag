"""Native Anthropic Messages API adapter supporting structured JSON, SSE streaming, and tools."""

import json
from collections.abc import AsyncIterator
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from app.core.exceptions import ProviderError
from app.providers.base import (
    ChatMessage,
    ProviderProbeResult,
    StreamChunk,
    ToolCallChunk,
    classify_probe_response,
    estimate_llm_cost_usd,
    extract_json_object,
    request_with_retry,
)

TModel = TypeVar("TModel", bound=BaseModel)

_ANTHROPIC_VERSION = "2023-06-01"


def _split_anthropic_messages(
    messages: list[ChatMessage],
) -> tuple[str, list[dict[str, Any]]]:
    """Extract concatenated system instructions and build alternating user/assistant turns."""
    system_parts: list[str] = []
    chat_turns: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            if msg.content.strip():
                system_parts.append(msg.content.strip())
        elif msg.role == "tool":
            chat_turns.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": msg.tool_call_id or "tool_call",
                            "content": msg.content,
                        }
                    ],
                }
            )
        elif msg.role == "assistant" and msg.tool_calls:
            blocks: list[dict[str, Any]] = []
            if msg.content:
                blocks.append({"type": "text", "text": msg.content})
            for tc in msg.tool_calls:
                try:
                    parsed_in = json.loads(tc.arguments_json) if tc.arguments_json.strip() else {}
                except ValueError:
                    parsed_in = {}
                if not isinstance(parsed_in, dict):
                    parsed_in = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": parsed_in,
                    }
                )
            chat_turns.append({"role": "assistant", "content": blocks})
        else:
            chat_turns.append({"role": msg.role, "content": msg.content})
    if not chat_turns:
        chat_turns.append({"role": "user", "content": "Hello"})
    return "\n\n".join(system_parts), chat_turns


def _convert_tools_to_anthropic(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for item in tools:
        fn = item.get("function", item)
        converted.append(
            {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return converted


class AnthropicLLMAdapter:
    """Native Anthropic `/v1/messages` adapter implementing the uniform LLMProvider seam."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        api_key: str,
        model: str = "claude-3-5-haiku-latest",
        max_tokens: int = 1024,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.25,
        temperature: float = 0.2,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._model = model
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay_seconds
        self._temperature = temperature

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

    def _ensure_api_key(self) -> None:
        if not self._api_key.strip():
            raise ProviderError(
                code="ANTHROPIC_API_KEY_MISSING",
                message="Anthropic API key is required for Anthropic provider.",
                provider_type="anthropic",
                model=self._model,
            )

    def _raise_http_error(self, exc: httpx.HTTPError, action: str) -> None:
        upstream_status = (
            exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        )
        raise ProviderError(
            code="ANTHROPIC_UNAVAILABLE",
            message=f"Anthropic {action} failed: {exc}",
            provider_type="anthropic",
            model=self._model,
            upstream_status=upstream_status,
        ) from exc

    async def probe(self) -> ProviderProbeResult:
        if not self._api_key.strip():
            return ProviderProbeResult(
                ok=False,
                status_category="missing_key",
                upstream_status=None,
                detail="Anthropic API key is missing.",
            )
        try:
            resp = await self._client.get("/v1/models", headers=self._headers())
            return classify_probe_response(resp, model=self._model)
        except httpx.HTTPError as exc:
            return ProviderProbeResult(
                ok=False,
                status_category="unreachable",
                upstream_status=None,
                detail=f"Anthropic endpoint unreachable: {type(exc).__name__}.",
            )

    async def ping(self) -> bool:
        return (await self.probe()).ok

    async def generate_structured(
        self,
        messages: list[ChatMessage],
        schema: type[TModel],
    ) -> TModel:
        """Run temperature=0.0 JSON extraction via native Anthropic `/v1/messages`."""
        self._ensure_api_key()
        system_prompt, turns = _split_anthropic_messages(messages)
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": min(self._max_tokens, 512),
            "temperature": 0.0,
            "messages": turns,
            "stream": False,
        }
        if system_prompt:
            payload["system"] = system_prompt

        try:
            resp = await request_with_retry(
                lambda: self._client.post(
                    "/v1/messages",
                    headers=self._headers(),
                    json=payload,
                ),
                max_retries=self._max_retries,
                base_delay_seconds=self._retry_base_delay,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            self._raise_http_error(exc, "structured request")

        blocks = resp.json().get("content", [])
        text_parts = [
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        return schema.model_validate(extract_json_object("\n".join(text_parts)))

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream Anthropic SSE deltas, tool_use blocks, and prompt cache telemetry."""
        self._ensure_api_key()
        system_prompt, turns = _split_anthropic_messages(messages)
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            "messages": turns,
            "stream": True,
        }
        if system_prompt:
            payload["system"] = system_prompt
        if tools:
            payload["tools"] = _convert_tools_to_anthropic(tools)

        prompt_tokens = 0
        completion_tokens = 0
        cache_hit_tokens = 0
        active_tools: dict[int, dict[str, str]] = {}

        try:
            async with self._client.stream(
                "POST",
                "/v1/messages",
                headers=self._headers(),
                json=payload,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    stripped = line.strip()
                    if not stripped.startswith("data:"):
                        continue
                    raw = stripped.removeprefix("data:").strip()
                    if not raw:
                        continue
                    event = json.loads(raw)
                    ev_type = event.get("type", "")

                    if ev_type == "message_start":
                        usage = (event.get("message") or {}).get("usage") or {}
                        prompt_tokens = int(usage.get("input_tokens", 0) or 0)
                        cache_hit_tokens = int(usage.get("cache_read_input_tokens", 0) or 0)
                    elif ev_type == "content_block_start":
                        idx = int(event.get("index", 0))
                        block = event.get("content_block") or {}
                        if block.get("type") == "tool_use":
                            active_tools[idx] = {
                                "id": str(block.get("id", "")),
                                "name": str(block.get("name", "")),
                                "args": "",
                            }
                    elif ev_type == "content_block_delta":
                        idx = int(event.get("index", 0))
                        delta = event.get("delta") or {}
                        d_type = delta.get("type", "")
                        if d_type == "text_delta":
                            text = str(delta.get("text", ""))
                            if text:
                                yield StreamChunk(
                                    delta=text,
                                    provider="anthropic",
                                    model=self._model,
                                )
                        elif d_type == "input_json_delta" and idx in active_tools:
                            active_tools[idx]["args"] += str(delta.get("partial_json", ""))
                    elif ev_type == "message_delta":
                        usage = event.get("usage") or {}
                        completion_tokens = int(
                            usage.get("output_tokens", completion_tokens) or completion_tokens
                        )
        except httpx.HTTPError as exc:
            self._raise_http_error(exc, "streaming")

        completed_tools = [
            ToolCallChunk(id=t["id"], name=t["name"], arguments_json=t["args"])
            for _, t in sorted(active_tools.items())
            if t["name"]
        ]
        if completed_tools:
            yield StreamChunk(
                delta="",
                tool_calls=completed_tools,
                provider="anthropic",
                model=self._model,
            )

        yield StreamChunk(
            delta="",
            is_final=True,
            cache_hit_tokens=cache_hit_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=estimate_llm_cost_usd(
                model=self._model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cache_hit_tokens=cache_hit_tokens,
                provider_type="anthropic",
            ),
            provider="anthropic",
            model=self._model,
        )
