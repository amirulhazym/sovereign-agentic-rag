"""Local on-premises LLM adapter targeting native Ollama `/api/chat` (Qwen3.8-Distill series).

Uses Ollama's native `/api/chat` endpoint with explicit `"think": false` to eliminate
CPU-bound hidden `<think>` generation latency, while keeping `StreamingThinkFilter`
as a defensive safety net across arbitrary streaming chunk boundaries.
"""

import json
import os
import re
import time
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
    extract_json_object,
)

TModel = TypeVar("TModel", bound=BaseModel)

_OPEN_THINK = "<think>"
_CLOSE_THINK = "</think>"


def strip_thinking_blocks(text: str) -> str:
    """Remove complete <think>...</think> spans and leading whitespace from model output."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return cleaned.lstrip()


def resolve_ollama_native_url(base_url: httpx.URL | str, endpoint: str) -> str:
    """Normalize either `http://host:11434` or `http://host:11434/v1` to Ollama native paths."""
    raw = str(base_url).rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3]
    clean_ep = endpoint if endpoint.startswith("/") else f"/{endpoint}"
    return f"{raw}{clean_ep}"


class StreamingThinkFilter:
    """Stateful filter stripping <think>...</think> spans even across arbitrary token splits."""

    def __init__(self) -> None:
        self._in_think = False
        self._buffer = ""
        self._emitted_any = False

    def feed(self, token: str) -> str:
        """Consume a raw stream delta and return only safe non-thinking text."""
        self._buffer += token
        output_parts: list[str] = []

        while self._buffer:
            if self._in_think:
                end_idx = self._buffer.find(_CLOSE_THINK)
                if end_idx == -1:
                    keep_tail = len(_CLOSE_THINK) - 1
                    if len(self._buffer) > keep_tail:
                        self._buffer = self._buffer[-keep_tail:]
                    break
                self._buffer = self._buffer[end_idx + len(_CLOSE_THINK) :]
                self._in_think = False
                if not self._emitted_any:
                    self._buffer = self._buffer.lstrip()
                continue

            start_idx = self._buffer.find(_OPEN_THINK)
            if start_idx != -1:
                prefix = self._buffer[:start_idx]
                if prefix:
                    self._emitted_any = True
                    output_parts.append(prefix)
                self._buffer = self._buffer[start_idx + len(_OPEN_THINK) :]
                self._in_think = True
                continue

            hold_len = 0
            max_check = min(len(self._buffer), len(_OPEN_THINK) - 1)
            for suffix_len in range(max_check, 0, -1):
                if _OPEN_THINK.startswith(self._buffer[-suffix_len:]):
                    hold_len = suffix_len
                    break

            emit_end = len(self._buffer) - hold_len
            if emit_end > 0:
                chunk = self._buffer[:emit_end]
                if not self._emitted_any:
                    chunk = chunk.lstrip()
                if chunk:
                    self._emitted_any = True
                    output_parts.append(chunk)
                self._buffer = self._buffer[emit_end:]
            break

        return "".join(output_parts)

    def flush(self) -> str:
        """Flush any buffered non-thinking text when the stream finishes."""
        if self._in_think or not self._buffer:
            self._buffer = ""
            return ""
        tail = self._buffer if self._emitted_any else self._buffer.lstrip()
        self._buffer = ""
        return tail


def _normalize_messages_for_qwen_template(
    messages: list[ChatMessage],
) -> list[dict[str, object]]:
    """Merge system prompts into index 0 for Qwen3.8 Jinja template compatibility."""
    system_parts: list[str] = []
    non_system: list[dict[str, object]] = []
    for msg in messages:
        if msg.role == "system":
            system_parts.append(msg.content)
        else:
            entry = msg.model_dump(exclude_none=True, exclude={"reasoning_content"})
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {"function": {"name": c.name, "arguments": json.loads(c.arguments_json)}}
                    for c in msg.tool_calls
                ]
            if msg.role == "tool":
                entry = {"role": "tool", "tool_name": msg.name, "content": msg.content}
            non_system.append(entry)
    normalized: list[dict[str, object]] = []
    if system_parts:
        normalized.append({"role": "system", "content": "\n\n".join(system_parts)})
    normalized.extend(non_system)
    return normalized


class LocalOnPremLLMAdapter:
    """Adapter calling Ollama native `/api/chat` with explicit `think: false` for fast CPU runs."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        model: str = "hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M",
        api_key: str = "ollama",
        num_ctx: int = 8192,
    ) -> None:
        self._client = client
        self._model = model
        self._caps_until = 0.0
        self._caps: set[str] = set()
        self._api_key = api_key
        self._num_ctx = num_ctx

    def _endpoint(self, path: str) -> str:
        return resolve_ollama_native_url(self._client.base_url, path)

    async def probe(self) -> ProviderProbeResult:
        try:
            resp = await self._client.get(self._endpoint("/api/tags"))
            result = classify_probe_response(resp, model=self._model)
            if not result.ok:
                return result
            try:
                data = resp.json()
            except ValueError:
                return result
            models_raw = data.get("models") if isinstance(data, dict) else None
            if isinstance(models_raw, list) and models_raw:
                names = {
                    str(item.get("name") or item.get("model") or "").strip()
                    for item in models_raw
                    if isinstance(item, dict)
                }
                base_target = self._model.split(":", 1)[0]
                matched = any(
                    n == self._model or n.split(":", 1)[0] == base_target for n in names if n
                )
                if not matched:
                    return ProviderProbeResult(
                        ok=False,
                        status_category="model_not_found",
                        upstream_status=resp.status_code,
                        detail=(
                            f"Ollama endpoint reachable, but model '{self._model}' "
                            "is not present in /api/tags."
                        ),
                    )
            return ProviderProbeResult(
                ok=True,
                status_category="ok",
                upstream_status=resp.status_code,
                detail=(
                    "Ollama endpoint reachable. Streaming, JSON mode, and tool-calling "
                    "compatibility are unverified by probe."
                    if isinstance(models_raw, list) and models_raw
                    else "Ollama endpoint reachable; model availability unverified by /api/tags."
                ),
                compatibility_verified=False,
            )
        except httpx.HTTPError as exc:
            return ProviderProbeResult(
                ok=False,
                status_category="unreachable",
                upstream_status=None,
                detail=f"Ollama endpoint unreachable: {type(exc).__name__}.",
            )

    async def ping(self) -> bool:
        return (await self.probe()).ok

    async def generate_structured(
        self,
        messages: list[ChatMessage],
        schema: type[TModel],
    ) -> TModel:
        """Run deterministic temperature=0.0 JSON control decision via native `/api/chat`."""
        payload_messages = _normalize_messages_for_qwen_template(messages)
        if payload_messages:
            payload_messages[-1] = {
                "role": payload_messages[-1]["role"],
                "content": f"{payload_messages[-1]['content']}\n/no_think",
            }
        try:
            resp = await self._client.post(
                self._endpoint("/api/chat"),
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self._model,
                    "messages": payload_messages,
                    "stream": False,
                    "think": False,
                    "format": schema.model_json_schema(),
                    "options": {
                        "temperature": 0.0,
                        "num_ctx": self._num_ctx,
                        "num_predict": 256,
                    },
                },
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            upstream_status = (
                exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            )
            raise ProviderError(
                code="OLLAMA_UNAVAILABLE",
                message=f"Local Ollama inference error: {exc}",
                provider_type="ollama",
                model=self._model,
                upstream_status=upstream_status,
            ) from exc

        data = resp.json()
        if "message" in data and isinstance(data["message"], dict):
            raw_content = str(data["message"].get("content", ""))
        else:
            raw_content = str(data["choices"][0]["message"]["content"])
        cleaned = strip_thinking_blocks(raw_content)
        return schema.model_validate(extract_json_object(cleaned))

    async def model_capabilities(self) -> set[str]:
        if time.monotonic() >= self._caps_until:
            response = await self._client.post(
                self._endpoint("/api/show"),
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self._model},
                timeout=5,
            )
            response.raise_for_status()
            self._caps = set(response.json().get("capabilities") or [])
            self._caps_until = time.monotonic() + 60
        return self._caps.copy()

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        max_output_tokens: int = 320,
    ) -> AsyncIterator[StreamChunk]:
        """Stream answer tokens via native `/api/chat` NDJSON with `think: false`."""
        think_filter = StreamingThinkFilter()
        prompt_tokens = 0
        completion_tokens = 0
        timings = {}
        started = time.perf_counter()
        calls = []
        finished = False
        try:
            caps = await self.model_capabilities() if tools else set()
            if tools and "tools" not in caps:
                raise ProviderError(
                    code="CAPABILITY_UNSUPPORTED",
                    provider_type="ollama",
                    model=self._model,
                    status_code=422,
                    message="Tools unavailable. / Alat tidak tersedia. Pilih Fast RAG.",
                )
            mode = os.getenv(
                "OLLAMA_AGENTIC_THINKING" if tools else "OLLAMA_FAST_THINKING",
                "auto" if tools else "disabled",
            )
            think = mode == "enabled" or (
                mode == "auto" and "thinking" in caps and max_output_tokens >= 768
            )
            async with self._client.stream(
                "POST",
                self._endpoint("/api/chat"),
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self._model,
                    "messages": _normalize_messages_for_qwen_template(messages),
                    "stream": True,
                    "think": think,
                    **({"tools": tools} if tools else {}),
                    "options": {
                        "temperature": 0.15,
                        "num_ctx": self._num_ctx,
                        "num_predict": min(max_output_tokens, 1536 if tools else 320),
                        "repeat_penalty": 1.08,
                    },
                },
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if stripped.startswith("data:"):
                        stripped = stripped.removeprefix("data:").strip()
                        if stripped == "[DONE]":
                            break
                    event = json.loads(stripped)
                    for raw in (event.get("message") or {}).get("tool_calls") or []:
                        fn = raw.get("function") or {}
                        args = fn.get("arguments", {})
                        if (
                            not tools
                            or not isinstance(args, dict)
                            or not fn.get("name")
                            or len(calls) >= 8
                        ):
                            raise ProviderError(
                                code="INVALID_TOOL_CALL",
                                provider_type="ollama",
                                message="Invalid local tool call",
                            )
                        calls.append(
                            ToolCallChunk(
                                id=raw.get("id") or f"local_{len(messages)}_{len(calls)}",
                                index=len(calls),
                                name=fn["name"],
                                arguments_json=json.dumps(args),
                            )
                        )
                    delta = ""
                    if isinstance(event.get("message"), dict):
                        delta = str(event["message"].get("content", ""))
                    elif event.get("choices"):
                        delta = str(event["choices"][0].get("delta", {}).get("content", ""))

                    if delta:
                        safe_text = think_filter.feed(delta)
                        if safe_text:
                            yield StreamChunk(delta=safe_text)

                    if delta or calls:
                        timings.setdefault("ttft_ms", (time.perf_counter() - started) * 1000)
                    if event.get("done") is True:
                        for key, label in (
                            ("load_duration", "model_load_ms"),
                            ("prompt_eval_duration", "prompt_eval_ms"),
                            ("eval_duration", "generation_ms"),
                            ("total_duration", "total_ms"),
                        ):
                            if isinstance(event.get(key), (float, int)):
                                timings[label] = event[key] / 1_000_000
                        finished = event.get("done_reason") != "length"
                        prompt_tokens = int(event.get("prompt_eval_count", 0) or 0)
                        completion_tokens = int(event.get("eval_count", 0) or 0)
        except httpx.HTTPError as exc:
            upstream_status = (
                exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            )
            raise ProviderError(
                code="OLLAMA_UNAVAILABLE",
                message=f"Local Ollama streaming error: {exc}",
                provider_type="ollama",
                model=self._model,
                upstream_status=upstream_status,
            ) from exc

        if tools and not finished:
            raise ProviderError(
                code="INCOMPLETE_TOOL_STREAM",
                provider_type="ollama",
                message="Incomplete local tool stream",
            )
        if calls:
            yield StreamChunk(tool_calls=calls)
        tail = think_filter.flush()
        if tail:
            yield StreamChunk(delta=tail, provider="ollama", model=self._model)
        yield StreamChunk(
            delta="",
            is_final=True,
            local_timings_ms=timings,
            cache_hit_tokens=0,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=0.0,
            provider="ollama",
            model=self._model,
        )


def local_receipt(
    timings: dict[str, float],
    *,
    retrieval_ms: float,
    rerank_ms: float,
    cold_start: bool,
    elapsed_ms: float,
) -> dict[str, float | bool | None]:
    """Combine final local chunk with measured turn stages and known pre-run residency."""
    return {
        **{
            k: timings.get(k)
            for k in ("model_load_ms", "prompt_eval_ms", "ttft_ms", "generation_ms")
        },
        "provider_total_ms": timings.get("total_ms"),
        "retrieval_ms": retrieval_ms,
        "rerank_ms": rerank_ms,
        "cold_start": cold_start,
        "total_ms": elapsed_ms,
    }
