"""Native Google Gemini v1beta REST adapter with header auth, SSE streaming, and tool calls."""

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


def _split_gemini_messages(
    messages: list[ChatMessage],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Map ChatMessage list into Gemini `systemInstruction` and `contents` payloads."""
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            if msg.content.strip():
                system_parts.append(msg.content.strip())
        elif msg.role == "assistant":
            contents.append({"role": "model", "parts": [{"text": msg.content}]})
        else:
            contents.append({"role": "user", "parts": [{"text": msg.content}]})
    if not contents:
        contents.append({"role": "user", "parts": [{"text": "Hello"}]})
    system_instruction = (
        {"parts": [{"text": "\n\n".join(system_parts)}]} if system_parts else None
    )
    return system_instruction, contents


def _convert_tools_to_gemini(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    declarations: list[dict[str, Any]] = []
    for item in tools:
        fn = item.get("function", item)
        declarations.append(
            {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return [{"functionDeclarations": declarations}]


class GeminiLLMAdapter:
    """Native Google Gemini `v1beta` adapter passing keys strictly via `x-goog-api-key` header."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        api_key: str,
        model: str = "gemini-2.5-flash",
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.25,
        temperature: float = 0.2,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._model = model
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay_seconds
        self._temperature = temperature

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self._api_key,
            "content-type": "application/json",
        }

    def _ensure_api_key(self) -> None:
        if not self._api_key.strip():
            raise ProviderError(
                code="GEMINI_API_KEY_MISSING",
                message="Google Gemini API key is required for Gemini provider.",
                provider_type="gemini",
                model=self._model,
            )

    def _raise_http_error(self, exc: httpx.HTTPError, action: str) -> None:
        upstream_status = (
            exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        )
        raise ProviderError(
            code="GEMINI_UNAVAILABLE",
            message=f"Gemini {action} failed: {exc}",
            provider_type="gemini",
            model=self._model,
            upstream_status=upstream_status,
        ) from exc

    async def probe(self) -> ProviderProbeResult:
        if not self._api_key.strip():
            return ProviderProbeResult(
                ok=False,
                status_category="missing_key",
                upstream_status=None,
                detail="Gemini API key is missing.",
            )
        try:
            resp = await self._client.get(
                f"/v1beta/models/{self._model}",
                headers=self._headers(),
            )
            return classify_probe_response(resp, model=self._model)
        except httpx.HTTPError as exc:
            return ProviderProbeResult(
                ok=False,
                status_category="unreachable",
                upstream_status=None,
                detail=f"Gemini endpoint unreachable: {type(exc).__name__}.",
            )

    async def ping(self) -> bool:
        return (await self.probe()).ok

    async def generate_structured(
        self,
        messages: list[ChatMessage],
        schema: type[TModel],
    ) -> TModel:
        """Run temperature=0.0 JSON generation via Gemini `generateContent`."""
        self._ensure_api_key()
        system_instruction, contents = _split_gemini_messages(messages)
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        if system_instruction is not None:
            payload["systemInstruction"] = system_instruction

        try:
            resp = await request_with_retry(
                lambda: self._client.post(
                    f"/v1beta/models/{self._model}:generateContent",
                    headers=self._headers(),
                    json=payload,
                ),
                max_retries=self._max_retries,
                base_delay_seconds=self._retry_base_delay,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            self._raise_http_error(exc, "structured request")

        candidates = resp.json().get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        raw_text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        return schema.model_validate(extract_json_object(raw_text))

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream Gemini SSE parts, functionCall blocks, and usageMetadata telemetry."""
        self._ensure_api_key()
        system_instruction, contents = _split_gemini_messages(messages)
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": self._temperature},
        }
        if system_instruction is not None:
            payload["systemInstruction"] = system_instruction
        if tools:
            payload["tools"] = _convert_tools_to_gemini(tools)

        prompt_tokens = 0
        completion_tokens = 0
        cache_hit_tokens = 0

        try:
            async with self._client.stream(
                "POST",
                f"/v1beta/models/{self._model}:streamGenerateContent?alt=sse",
                headers=self._headers(),
                json=payload,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    stripped = line.strip()
                    if not stripped.startswith("data:"):
                        continue
                    raw = stripped.removeprefix("data:").strip()
                    if not raw or raw == "[DONE]":
                        continue
                    event = json.loads(raw)
                    usage = event.get("usageMetadata") or {}
                    if isinstance(usage, dict) and usage:
                        prompt_tokens = int(
                            usage.get("promptTokenCount", prompt_tokens) or prompt_tokens
                        )
                        completion_tokens = int(
                            usage.get("candidatesTokenCount", completion_tokens)
                            or completion_tokens
                        )
                        cache_hit_tokens = int(
                            usage.get("cachedContentTokenCount", cache_hit_tokens)
                            or cache_hit_tokens
                        )

                    candidates = event.get("candidates") or []
                    if not candidates:
                        continue
                    parts = (candidates[0].get("content") or {}).get("parts") or []
                    text_pieces: list[str] = []
                    tool_calls: list[ToolCallChunk] = []
                    for idx, part in enumerate(parts):
                        if not isinstance(part, dict):
                            continue
                        if part.get("text"):
                            text_pieces.append(str(part["text"]))
                        if isinstance(part.get("functionCall"), dict):
                            fc = part["functionCall"]
                            tool_calls.append(
                                ToolCallChunk(
                                    id=f"gemini_call_{idx}",
                                    name=str(fc.get("name", "")),
                                    arguments_json=json.dumps(fc.get("args", {})),
                                )
                            )
                    if text_pieces or tool_calls:
                        yield StreamChunk(
                            delta="".join(text_pieces),
                            tool_calls=tool_calls,
                            provider="gemini",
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
                provider_type="gemini",
            ),
            provider="gemini",
            model=self._model,
        )
