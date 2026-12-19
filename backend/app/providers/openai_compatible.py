"""Unified OpenAI-compatible LLM adapter (DeepSeek, OpenAI, OpenRouter, Groq, Together, vLLM)."""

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
    iter_openai_sse_events,
    request_with_retry,
)

TModel = TypeVar("TModel", bound=BaseModel)


def _serialize_openai_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for msg in messages:
        entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.tool_call_id:
            entry["tool_call_id"] = msg.tool_call_id
        if msg.name:
            entry["name"] = msg.name
        serialized.append(entry)
    return serialized


class OpenAICompatibleLLMAdapter:
    """Adapter supporting any OpenAI-compatible chat completions endpoint with retries."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        api_key: str,
        model: str,
        provider_id: str = "openai_compatible",
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.25,
        temperature: float = 0.2,
        extra_headers: dict[str, str] | None = None,
        missing_key_code: str = "PROVIDER_API_KEY_MISSING",
        unavailable_code: str = "PROVIDER_UNAVAILABLE",
        require_api_key: bool = True,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._model = model
        self._provider_id = provider_id
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay_seconds
        self._temperature = temperature
        self._extra_headers = dict(extra_headers or {})
        self._missing_key_code = missing_key_code
        self._unavailable_code = unavailable_code
        self._require_api_key = require_api_key

    def _headers(self) -> dict[str, str]:
        headers = dict(self._extra_headers)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _ensure_api_key(self) -> None:
        if self._require_api_key and not self._api_key.strip():
            raise ProviderError(
                code=self._missing_key_code,
                message=f"API key is required for provider '{self._provider_id}'.",
                provider_type=self._provider_id,
                model=self._model,
            )

    def _raise_http_error(self, exc: httpx.HTTPError, action: str) -> None:
        upstream_status: int | None = None
        if isinstance(exc, httpx.HTTPStatusError):
            upstream_status = exc.response.status_code
        raise ProviderError(
            code=self._unavailable_code,
            message=f"{self._provider_id} {action} failed: {exc}",
            provider_type=self._provider_id,
            model=self._model,
            upstream_status=upstream_status,
        ) from exc

    async def probe(self) -> ProviderProbeResult:
        if self._require_api_key and not self._api_key.strip():
            return ProviderProbeResult(
                ok=False,
                status_category="missing_key",
                upstream_status=None,
                detail="API key is required for this provider.",
            )
        try:
            resp = await self._client.get("/models", headers=self._headers())
            return classify_probe_response(resp, model=self._model)
        except httpx.HTTPError as exc:
            return ProviderProbeResult(
                ok=False,
                status_category="unreachable",
                upstream_status=None,
                detail=f"Endpoint unreachable: {type(exc).__name__}.",
            )

    async def ping(self) -> bool:
        return (await self.probe()).ok

    async def generate_structured(
        self,
        messages: list[ChatMessage],
        schema: type[TModel],
    ) -> TModel:
        """Run temperature=0.0 JSON-mode control decision with standardized retry policy."""
        self._ensure_api_key()
        payload = {
            "model": self._model,
            "messages": _serialize_openai_messages(messages),
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        try:
            resp = await request_with_retry(
                lambda: self._client.post(
                    "/chat/completions",
                    headers=self._headers(),
                    json=payload,
                ),
                max_retries=self._max_retries,
                base_delay_seconds=self._retry_base_delay,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            self._raise_http_error(exc, "structured request")

        content = resp.json()["choices"][0]["message"]["content"]
        return schema.model_validate(extract_json_object(str(content)))

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream completion deltas, tool calls, prefix-cache hits, and estimated USD cost."""
        self._ensure_api_key()
        cache_hit_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": _serialize_openai_messages(messages),
            "temperature": self._temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools

        try:
            async with self._client.stream(
                "POST",
                "/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                resp.raise_for_status()
                async for event in iter_openai_sse_events(resp):
                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or 0)
                        completion_tokens = int(
                            usage.get("completion_tokens", completion_tokens) or 0
                        )
                        details = usage.get("prompt_tokens_details") or {}
                        hit_val = (
                            usage.get("prompt_cache_hit_tokens")
                            or (details.get("cached_tokens") if isinstance(details, dict) else 0)
                            or 0
                        )
                        cache_hit_tokens = int(hit_val)

                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta_obj = choices[0].get("delta") or {}
                    text_delta = str(delta_obj.get("content") or "")
                    raw_tool_calls = delta_obj.get("tool_calls") or []
                    parsed_tools: list[ToolCallChunk] = []
                    for tc in raw_tool_calls:
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") or {}
                        parsed_tools.append(
                            ToolCallChunk(
                                id=str(tc.get("id") or ""),
                                name=str(fn.get("name") or ""),
                                arguments_json=str(fn.get("arguments") or ""),
                            )
                        )
                    if text_delta or parsed_tools:
                        yield StreamChunk(
                            delta=text_delta,
                            tool_calls=parsed_tools,
                            provider=self._provider_id,
                            model=self._model,
                        )
        except httpx.HTTPError as exc:
            self._raise_http_error(exc, "streaming")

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
                provider_type=self._provider_id,
            ),
            provider=self._provider_id,
            model=self._model,
        )
