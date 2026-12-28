"""Unified OpenAI-compatible LLM adapter (DeepSeek, OpenAI, OpenRouter, Groq, Together, vLLM)."""

import json
from collections.abc import AsyncIterator
from typing import Any, Literal, TypeVar
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

from app.core.exceptions import ProviderError
from app.core.security import redact_sensitive_text
from app.providers.base import (
    ChatMessage,
    ProviderProbeResult,
    StreamChunk,
    ToolCallStreamAccumulator,
    classify_probe_response,
    estimate_llm_cost_usd,
    extract_json_object,
    request_with_retry,
    validate_tool_message_sequence,
)
from app.providers.reasoning_policy import EffortLevel, build_deepseek_reasoning_params

TModel = TypeVar("TModel", bound=BaseModel)

_VALID_TOOL_FINISH_REASONS = frozenset({"tool_calls", "stop", "function_call"})
_TRUNCATED_FINISH_REASONS = frozenset({"length", "content_filter"})


def _is_deepseek_target(provider_id: str, base_url: httpx.URL | str) -> bool:
    """Return True strictly for official DeepSeek API targets (never unrelated BYOK hosts)."""
    if provider_id.strip().lower() == "deepseek":
        return True
    host = (urlparse(str(base_url)).hostname or "").strip().lower()
    return host == "api.deepseek.com"


def _has_tool_history(messages: list[ChatMessage]) -> bool:
    return any(msg.role == "tool" or bool(msg.tool_calls) for msg in messages)


def _extract_bounded_error_info(raw_body: bytes) -> tuple[str, str]:
    """Extract bounded redacted (upstream_code, message) from an HTTP >=400 error body."""
    if not raw_body:
        return "", ""
    snippet = raw_body[:1024].decode("utf-8", errors="replace").strip()
    if not snippet:
        return "", ""
    code = ""
    msg = snippet
    try:
        parsed = json.loads(snippet)
        if isinstance(parsed, dict):
            err_obj = parsed.get("error")
            if isinstance(err_obj, dict):
                code = str(err_obj.get("code") or err_obj.get("type") or "").strip()[:64]
                msg = str(err_obj.get("message") or "").strip()
            elif err_obj is not None:
                msg = str(err_obj).strip()
    except ValueError:
        pass
    msg = redact_sensitive_text(msg.replace("\n", " ").replace("\r", " "))[:240]
    code = redact_sensitive_text(code)[:64]
    return code, msg


def _classify_error_category(
    upstream_status: int | None, err_msg: str, exc: httpx.HTTPError
) -> str:
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if upstream_status == 400:
        lowered = err_msg.lower()
        tool_markers = ("unsupported tool", "tools is not supported", "function calling")
        if any(tok in lowered for tok in tool_markers):
            return "unsupported_tool_call"
        return "bad_request"
    if upstream_status == 401:
        return "auth_failed"
    if upstream_status == 403:
        return "forbidden"
    if upstream_status == 404:
        return "model_not_found"
    if upstream_status == 429:
        return "rate_limited"
    if upstream_status is not None and upstream_status >= 500:
        return "server_error"
    return "upstream_error"


def _serialize_openai_messages(
    messages: list[ChatMessage],
    *,
    include_reasoning_content: bool = False,
) -> list[dict[str, Any]]:
    validate_tool_message_sequence(messages)
    serialized: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "assistant" and msg.tool_calls:
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content if msg.content else None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": tc.type or "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments_json,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
            if include_reasoning_content and msg.reasoning_content is not None:
                entry["reasoning_content"] = msg.reasoning_content
        elif msg.role == "tool":
            entry = {
                "role": "tool",
                "tool_call_id": msg.tool_call_id,
                "content": msg.content,
            }
            if msg.name:
                entry["name"] = msg.name
        else:
            entry = {"role": msg.role, "content": msg.content}
            if msg.name:
                entry["name"] = msg.name
            if (
                include_reasoning_content
                and msg.role == "assistant"
                and msg.reasoning_content is not None
            ):
                entry["reasoning_content"] = msg.reasoning_content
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
        deepseek_thinking: Literal["auto", "disabled", "enabled"] = "auto",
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
        self._deepseek_thinking = deepseek_thinking

    def _is_deepseek(self) -> bool:
        return _is_deepseek_target(self._provider_id, self._client.base_url)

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

    def _raise_http_error(
        self,
        exc: httpx.HTTPError,
        action: str,
        *,
        raw_error_body: bytes = b"",
    ) -> None:
        upstream_status: int | None = None
        if isinstance(exc, httpx.HTTPStatusError):
            upstream_status = exc.response.status_code
        err_code, err_msg = _extract_bounded_error_info(raw_error_body)
        category = _classify_error_category(upstream_status, err_msg, exc)
        detail_suffix = f" ({err_msg})" if err_msg else f" ({type(exc).__name__})"
        provider_err = ProviderError(
            code=self._unavailable_code,
            message=redact_sensitive_text(
                f"{self._provider_id} {action} failed [{category}, HTTP {upstream_status or 'N/A'}]"
                f"{detail_suffix}"
            ),
            provider_type=self._provider_id,
            model=self._model,
            upstream_status=upstream_status,
        )
        if isinstance(provider_err.detail, dict):
            provider_err.detail["error_category"] = category
            if err_code:
                provider_err.detail["upstream_error_code"] = err_code
        raise provider_err from exc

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
        is_ds = self._is_deepseek()
        payload = {
            "model": self._model,
            "messages": _serialize_openai_messages(messages, include_reasoning_content=is_ds),
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        raw_err = b""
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
            if resp.status_code >= 400:
                raw_err = await resp.aread()
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            self._raise_http_error(exc, "structured request", raw_error_body=raw_err)

        content = resp.json()["choices"][0]["message"]["content"]
        return schema.model_validate(extract_json_object(str(content)))

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        reasoning_mode: Literal["auto", "disabled", "enabled"] | None = None,
        reasoning_effort: EffortLevel | None = None,
        max_output_tokens: int | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream completion deltas, tool calls, prefix-cache hits, and estimated USD cost."""
        self._ensure_api_key()
        is_ds = self._is_deepseek()
        cache_hit_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": _serialize_openai_messages(messages, include_reasoning_content=is_ds),
            "temperature": self._temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if max_output_tokens is not None and max_output_tokens > 0:
            payload["max_tokens"] = int(max_output_tokens)
        if tools:
            payload["tools"] = tools
        effective_mode_applied: str | None = None
        effective_effort_applied: str | None = None
        downgrade_reason_applied: str | None = None
        if is_ds:
            prior_missing_rc = any(
                m.role == "assistant" and m.reasoning_content is None for m in messages
            )
            if reasoning_mode is None and self._deepseek_thinking == "auto" and (
                tools or _has_tool_history(messages)
            ):
                # Preserve v3.2.3 conservative default when callers do not opt in explicitly.
                effective_mode: Literal["auto", "disabled", "enabled"] = "disabled"
                effective_effort: EffortLevel = "none"
            else:
                effective_mode = reasoning_mode or self._deepseek_thinking
                effective_effort = reasoning_effort or (
                    "none" if effective_mode == "disabled" else "low"
                )
            ds_params = build_deepseek_reasoning_params(
                mode=effective_mode,
                effort=effective_effort,
                has_tools=bool(tools),
                has_tool_history=_has_tool_history(messages),
                prior_plain_assistant_missing_reasoning=prior_missing_rc,
            )
            payload.update(ds_params)
            applied_type = (ds_params.get("thinking") or {}).get("type", "disabled")
            effective_mode_applied = applied_type
            effective_effort_applied = (
                str(ds_params.get("reasoning_effort")) if applied_type == "enabled" else "none"
            )
            if (
                effective_mode == "enabled"
                and applied_type == "disabled"
                and bool(tools)
                and prior_missing_rc
            ):
                downgrade_reason_applied = "prior_assistant_missing_reasoning_content"

        accumulator = ToolCallStreamAccumulator()
        reasoning_parts: list[str] = []
        finish_reason: str | None = None
        saw_done = False
        raw_err = b""

        try:
            async with self._client.stream(
                "POST",
                "/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                if resp.status_code >= 400:
                    raw_err = await resp.aread()
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    stripped = line.strip()
                    if not stripped or not stripped.startswith("data:"):
                        continue
                    raw_data = stripped.removeprefix("data:").strip()
                    if raw_data == "[DONE]":
                        saw_done = True
                        break
                    try:
                        event = dict(json.loads(raw_data))
                    except ValueError as exc:
                        raise ProviderError(
                            code="INVALID_TOOL_CALL_STREAM",
                            message="Provider returned malformed SSE JSON frame.",
                            provider_type=self._provider_id,
                            model=self._model,
                            status_code=502,
                        ) from exc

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
                    first_choice = choices[0]
                    if not isinstance(first_choice, dict):
                        continue
                    choice_idx = int(first_choice.get("index", 0) or 0)
                    fr = first_choice.get("finish_reason")
                    if isinstance(fr, str) and fr.strip():
                        finish_reason = fr.strip()
                    delta_obj = first_choice.get("delta") or {}
                    if not isinstance(delta_obj, dict):
                        continue

                    if is_ds:
                        rc_delta = delta_obj.get("reasoning_content")
                        if isinstance(rc_delta, str) and rc_delta:
                            reasoning_parts.append(rc_delta)

                    raw_tool_calls = delta_obj.get("tool_calls") or []
                    if raw_tool_calls:
                        accumulator.add_delta(choice_idx, list(raw_tool_calls))

                    text_delta = str(delta_obj.get("content") or "")
                    if text_delta:
                        yield StreamChunk(
                            delta=text_delta,
                            provider=self._provider_id,
                            model=self._model,
                        )
        except httpx.HTTPError as exc:
            self._raise_http_error(exc, "streaming", raw_error_body=raw_err)

        if accumulator.has_calls:
            if finish_reason in _TRUNCATED_FINISH_REASONS or (
                not saw_done and finish_reason not in _VALID_TOOL_FINISH_REASONS
            ):
                raise ProviderError(
                    code="PROVIDER_STREAM_INTERRUPTED",
                    message=(
                        "Provider stream ended before tool calls completed; "
                        "no partial tool invocation was executed."
                    ),
                    provider_type=self._provider_id,
                    model=self._model,
                    status_code=502,
                )
            completed_tools = accumulator.finalize()
            yield StreamChunk(
                delta="",
                tool_calls=completed_tools,
                reasoning_content="".join(reasoning_parts) if is_ds else "",
                provider=self._provider_id,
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
                provider_type=self._provider_id,
            ),
            provider=self._provider_id,
            model=self._model,
            finish_reason=finish_reason,
            truncated=(finish_reason == "length"),
            effective_reasoning_mode=effective_mode_applied,
            effective_reasoning_effort=effective_effort_applied,
            reasoning_downgrade_reason=downgrade_reason_applied,
            usage_reported=(prompt_tokens > 0 or completion_tokens > 0),
        )
