"""Provider-agnostic LLMProvider seam, retry policy, cost estimator, and deterministic fake."""

import asyncio
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, Field

TModel = TypeVar("TModel", bound=BaseModel)

LLMProviderType = Literal["openai_compatible", "anthropic", "gemini", "ollama"]
ProbeStatusCategory = Literal[
    "ok",
    "missing_key",
    "auth_failed",
    "forbidden",
    "model_not_found",
    "rate_limited",
    "server_error",
    "unreachable",
]


class ProviderProbeResult(BaseModel):
    """Typed diagnostic outcome from probing an LLM endpoint (never implies full chat parity)."""

    model_config = ConfigDict(frozen=True)

    ok: bool
    status_category: ProbeStatusCategory
    upstream_status: int | None = None
    detail: str
    supports_streaming: bool = True
    supports_structured_json: bool = True
    supports_tool_calling: bool = True
    compatibility_verified: bool = False


def classify_probe_response(
    response: httpx.Response,
    *,
    model: str = "",
) -> ProviderProbeResult:
    """Classify an HTTP probe status accurately instead of treating all `< 500` as healthy."""
    code = response.status_code
    if 200 <= code < 300:
        return ProviderProbeResult(
            ok=True,
            status_category="ok",
            upstream_status=code,
            detail=(
                "Endpoint reachable and credentials accepted. "
                "Streaming, JSON mode, and tool-calling compatibility are unverified by probe."
            ),
            compatibility_verified=False,
        )
    if code == 401:
        return ProviderProbeResult(
            ok=False,
            status_category="auth_failed",
            upstream_status=code,
            detail="Authentication failed (HTTP 401). Check your API key.",
        )
    if code == 403:
        return ProviderProbeResult(
            ok=False,
            status_category="forbidden",
            upstream_status=code,
            detail=(
                "Access denied (HTTP 403). Your key lacks permission "
                "for this endpoint or model."
            ),
        )
    if code == 404:
        model_label = f" '{model}'" if model else ""
        return ProviderProbeResult(
            ok=False,
            status_category="model_not_found",
            upstream_status=code,
            detail=f"Endpoint or model{model_label} not found (HTTP 404).",
        )
    if code == 429:
        return ProviderProbeResult(
            ok=False,
            status_category="rate_limited",
            upstream_status=code,
            detail="Upstream provider rate limited the probe request (HTTP 429).",
        )
    if code >= 500:
        return ProviderProbeResult(
            ok=False,
            status_category="server_error",
            upstream_status=code,
            detail=f"Upstream provider returned server error (HTTP {code}).",
        )
    return ProviderProbeResult(
        ok=False,
        status_category="unreachable",
        upstream_status=code,
        detail=f"Unexpected HTTP {code} from provider endpoint.",
    )

_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})

# Indicative 2026 per-1M token pricing (input_uncached, input_cached, output) in USD
_MODEL_PRICING_PER_1M: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("deepseek-flash", (0.14, 0.014, 0.28)),
    ("deepseek-chat", (0.27, 0.027, 1.10)),
    ("deepseek-reasoner", (0.55, 0.14, 2.19)),
    ("gpt-4o-mini", (0.15, 0.075, 0.60)),
    ("gpt-4o", (2.50, 1.25, 10.00)),
    ("gpt-4.1-mini", (0.40, 0.10, 1.60)),
    ("claude-3-5-haiku", (0.80, 0.08, 4.00)),
    ("claude-3-5-sonnet", (3.00, 0.30, 15.00)),
    ("claude-sonnet-4", (3.00, 0.30, 15.00)),
    ("gemini-2.5-flash", (0.15, 0.0375, 0.60)),
    ("gemini-2.0-flash", (0.10, 0.025, 0.40)),
    ("llama-3.3-70b", (0.59, 0.59, 0.79)),
)


def estimate_llm_cost_usd(
    *,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cache_hit_tokens: int = 0,
    provider_type: str = "",
) -> float:
    """Estimate USD inference cost from normalized token usage (returns 0.0 for local models)."""
    if provider_type == "ollama" or prompt_tokens <= 0 and completion_tokens <= 0:
        return 0.0
    lowered = model.lower()
    for prefix, (in_rate, cached_rate, out_rate) in _MODEL_PRICING_PER_1M:
        if prefix in lowered:
            cached = min(max(cache_hit_tokens, 0), max(prompt_tokens, 0))
            uncached = max(prompt_tokens - cached, 0)
            cost = (
                (uncached / 1_000_000.0) * in_rate
                + (cached / 1_000_000.0) * cached_rate
                + (max(completion_tokens, 0) / 1_000_000.0) * out_rate
            )
            return round(cost, 8)
    return 0.0


class LLMProviderConfig(BaseModel):
    """Typed configuration for constructing any pluggable LLM adapter."""

    model_config = ConfigDict(frozen=True)

    provider_type: LLMProviderType
    provider_id: str = ""
    base_url: str
    model: str
    api_key: str = Field(default="", repr=False)
    timeout_seconds: float = 120.0
    max_retries: int = 2
    temperature: float = 0.2
    extra_headers: dict[str, str] = Field(default_factory=dict)


class ToolCallChunk(BaseModel):
    """Uniform tool invocation descriptor yielded across OpenAI, Anthropic, and Gemini."""

    model_config = ConfigDict(frozen=True)

    id: str = ""
    name: str = ""
    arguments_json: str = ""
    index: int = 0
    choice_index: int = 0
    type: str = "function"


class ChatMessage(BaseModel):
    """Single prompt message ordered static-to-dynamic for prefix caching."""

    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_call_id: str | None = None
    name: str | None = None
    tool_calls: list[ToolCallChunk] | None = None
    # Transient provider continuation metadata (never persisted or emitted to UI/logs).
    reasoning_content: str | None = Field(default=None, repr=False)


class ToolCallStreamAccumulator:
    """Reconstructs fragmented OpenAI-compatible delta.tool_calls once per stream."""

    def __init__(self) -> None:
        self._slots: dict[tuple[int, int], dict[str, str]] = {}

    @property
    def has_calls(self) -> bool:
        return bool(self._slots)

    def add_delta(self, choice_index: int, raw_tool_calls: list[Any]) -> None:
        from app.core.exceptions import ProviderError

        for item in raw_tool_calls:
            if not isinstance(item, dict):
                raise ProviderError(
                    code="INVALID_TOOL_CALL_STREAM",
                    message="Provider emitted a malformed tool_call delta object.",
                    provider_type="openai_compatible",
                    status_code=502,
                )
            raw_idx = item.get("index", 0)
            tc_index = int(raw_idx) if isinstance(raw_idx, int) else 0
            key = (choice_index, tc_index)
            slot = self._slots.setdefault(
                key,
                {"id": "", "type": "", "name": "", "arguments": ""},
            )

            incoming_id = item.get("id")
            if incoming_id is not None:
                id_str = str(incoming_id).strip()
                if id_str:
                    if slot["id"] and slot["id"] != id_str:
                        raise ProviderError(
                            code="INVALID_TOOL_CALL_STREAM",
                            message=(
                                "Provider emitted conflicting tool_call IDs "
                                "for the same stream index."
                            ),
                            provider_type="openai_compatible",
                            status_code=502,
                        )
                    slot["id"] = id_str

            incoming_type = item.get("type")
            if incoming_type is not None:
                type_str = str(incoming_type).strip()
                if type_str:
                    if type_str != "function":
                        raise ProviderError(
                            code="INVALID_TOOL_CALL_STREAM",
                            message=f"Unsupported tool_call type '{type_str}'.",
                            provider_type="openai_compatible",
                            status_code=502,
                        )
                    slot["type"] = type_str

            fn = item.get("function")
            if isinstance(fn, dict):
                incoming_name = fn.get("name")
                if incoming_name is not None:
                    name_str = str(incoming_name).strip()
                    if name_str:
                        if slot["name"] and slot["name"] != name_str:
                            raise ProviderError(
                                code="INVALID_TOOL_CALL_STREAM",
                                message=(
                                    "Provider emitted conflicting function names "
                                    "for the same tool_call index."
                                ),
                                provider_type="openai_compatible",
                                status_code=502,
                            )
                        slot["name"] = name_str
                incoming_args = fn.get("arguments")
                if incoming_args is not None:
                    slot["arguments"] += str(incoming_args)

    def finalize(self) -> list[ToolCallChunk]:
        from app.core.exceptions import ProviderError

        completed: list[ToolCallChunk] = []
        seen_ids: set[str] = set()
        for (choice_index, tc_index), slot in sorted(self._slots.items()):
            call_id = slot["id"].strip()
            name = slot["name"].strip()
            if not call_id or not name:
                raise ProviderError(
                    code="INVALID_TOOL_CALL_STREAM",
                    message=(
                        "Provider stream ended with an incomplete tool call "
                        "(missing id or function name)."
                    ),
                    provider_type="openai_compatible",
                    status_code=502,
                )
            if call_id in seen_ids:
                raise ProviderError(
                    code="INVALID_TOOL_CALL_STREAM",
                    message=(
                        "Provider stream emitted duplicate tool_call IDs "
                        "across distinct tool indexes."
                    ),
                    provider_type="openai_compatible",
                    status_code=502,
                )
            seen_ids.add(call_id)
            args_raw = slot["arguments"]
            completed.append(
                ToolCallChunk(
                    id=call_id,
                    name=name,
                    arguments_json=args_raw if args_raw.strip() else "{}",
                    index=tc_index,
                    choice_index=choice_index,
                    type=slot["type"] or "function",
                )
            )
        return completed


def validate_tool_message_sequence(messages: list[ChatMessage]) -> None:
    """Verify assistant tool_calls and role=tool responses are strictly paired before send."""
    from app.core.exceptions import ProviderError

    pending_ids: list[str] = []
    seen_ids: set[str] = set()
    for msg in messages:
        if msg.role == "tool":
            tcid = (msg.tool_call_id or "").strip()
            if not tcid or tcid not in pending_ids:
                raise ProviderError(
                    code="INVALID_TOOL_PROTOCOL",
                    message="Tool response message has no matching pending assistant tool_call.",
                    provider_type="openai_compatible",
                    status_code=400,
                )
            if tcid in seen_ids:
                raise ProviderError(
                    code="INVALID_TOOL_PROTOCOL",
                    message="Duplicate tool response message for the same tool_call_id.",
                    provider_type="openai_compatible",
                    status_code=400,
                )
            seen_ids.add(tcid)
            continue

        if pending_ids:
            if seen_ids != set(pending_ids):
                raise ProviderError(
                    code="INVALID_TOOL_PROTOCOL",
                    message="Assistant tool_calls turn is missing one or more tool responses.",
                    provider_type="openai_compatible",
                    status_code=400,
                )
            pending_ids = []
            seen_ids = set()

        if msg.role == "assistant" and msg.tool_calls:
            turn_ids: list[str] = []
            for tc in msg.tool_calls:
                cid = tc.id.strip()
                cname = tc.name.strip()
                if not cid or not cname:
                    raise ProviderError(
                        code="INVALID_TOOL_PROTOCOL",
                        message="Assistant tool_call is missing id or function name.",
                        provider_type="openai_compatible",
                        status_code=400,
                    )
                if cid in turn_ids:
                    raise ProviderError(
                        code="INVALID_TOOL_PROTOCOL",
                        message="Assistant message contains duplicate tool_call IDs.",
                        provider_type="openai_compatible",
                        status_code=400,
                    )
                turn_ids.append(cid)
            pending_ids = turn_ids
            seen_ids = set()

    if pending_ids and seen_ids != set(pending_ids):
        raise ProviderError(
            code="INVALID_TOOL_PROTOCOL",
            message="Conversation ends with unanswered assistant tool_calls.",
            provider_type="openai_compatible",
            status_code=400,
        )


class StreamChunk(BaseModel):
    """Incremental text/tool delta or final usage telemetry yielded by LLMProvider."""

    model_config = ConfigDict(frozen=True)

    local_timings_ms: dict[str, float] = Field(default_factory=dict)
    delta: str = ""
    tool_calls: list[ToolCallChunk] = Field(default_factory=list)
    # Transient provider continuation metadata (never exposed to SSE, UI, or SQLite).
    reasoning_content: str = Field(default="", repr=False)
    is_final: bool = False
    cache_hit_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    provider: str = ""
    model: str = ""
    finish_reason: str | None = None
    truncated: bool = False
    effective_reasoning_mode: str | None = None
    effective_reasoning_effort: str | None = None
    reasoning_downgrade_reason: str | None = None
    usage_reported: bool = False


class LLMProvider(Protocol):
    """Provider-agnostic seam swapping Ollama, OpenAI-compatible, Anthropic, and Gemini."""

    async def ping(self) -> bool: ...

    async def generate_structured(
        self,
        messages: list[ChatMessage],
        schema: type[TModel],
    ) -> TModel: ...

    def stream_answer(
        self,
        messages: list[ChatMessage],
    ) -> AsyncIterator[StreamChunk]: ...


async def request_with_retry(
    send: Callable[[], Awaitable[httpx.Response]],
    *,
    max_retries: int = 2,
    base_delay_seconds: float = 0.25,
) -> httpx.Response:
    """Execute an httpx request with bounded exponential backoff on transient network/5xx errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = await send()
            if response.status_code in _TRANSIENT_HTTP_STATUSES and attempt < max_retries:
                if base_delay_seconds > 0:
                    await asyncio.sleep(base_delay_seconds * (2**attempt))
                continue
            return response
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            if base_delay_seconds > 0:
                await asyncio.sleep(base_delay_seconds * (2**attempt))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("request_with_retry exited unexpectedly")


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON from model output, tolerating markdown fences and truncated tail strings."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
        elif "{" in cleaned:
            cleaned = cleaned[cleaned.find("{") :]
    try:
        return dict(json.loads(cleaned))
    except json.JSONDecodeError:
        # Recover structured control payloads if a small local model hits token budget mid-string
        recovered: dict[str, Any] = {}
        bool_match = re.search(r'"is_sufficient"\s*:\s*(true|false)', cleaned, flags=re.IGNORECASE)
        if bool_match:
            recovered["is_sufficient"] = bool_match.group(1).lower() == "true"
            ids_match = re.search(r'"approved_parent_ids"\s*:\s*\[([^\]]*)\]', cleaned)
            if ids_match:
                recovered["approved_parent_ids"] = re.findall(r'"([^"]+)"', ids_match.group(1))
            else:
                recovered["approved_parent_ids"] = []
            reason_match = re.search(r'"reason"\s*:\s*"([^"]*)', cleaned)
            recovered["reason"] = reason_match.group(1).strip() if reason_match else ""
            return recovered

        queries_match = re.search(r'"queries"\s*:\s*\[([^\]]*)\]', cleaned)
        if queries_match:
            recovered["queries"] = re.findall(r'"([^"]+)"', queries_match.group(1))
            recovered["reasoning"] = ""
            return recovered
        raise


async def iter_openai_sse_events(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    """Yield decoded JSON objects from an OpenAI-compatible SSE chat completion stream."""
    async for line in response.aiter_lines():
        stripped = line.strip()
        if not stripped or not stripped.startswith("data:"):
            continue
        payload = stripped.removeprefix("data:").strip()
        if payload == "[DONE]":
            break
        yield dict(json.loads(payload))


class FakeLLMProvider:
    """In-memory deterministic LLMProvider used by LangGraph and SSE unit tests."""

    def __init__(
        self,
        structured_responses: list[BaseModel] | None = None,
        stream_tokens: list[str] | None = None,
        cache_hit_tokens: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        self._structured_queue = list(structured_responses or [])
        self._stream_tokens = list(stream_tokens or ["Sample answer."])
        self._cache_hit_tokens = cache_hit_tokens
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self.calls: list[list[ChatMessage]] = []

    async def ping(self) -> bool:
        return True

    async def probe(self) -> ProviderProbeResult:
        return ProviderProbeResult(
            ok=True,
            status_category="ok",
            upstream_status=200,
            detail="Deterministic test provider ready.",
            compatibility_verified=False,
        )

    async def generate_structured(
        self,
        messages: list[ChatMessage],
        schema: type[TModel],
    ) -> TModel:
        self.calls.append(messages)
        if not self._structured_queue:
            raise RuntimeError("FakeLLMProvider structured_responses queue exhausted.")
        item = self._structured_queue.pop(0)
        return schema.model_validate(item.model_dump())

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        self.calls.append(messages)
        for token in self._stream_tokens:
            yield StreamChunk(delta=token)
        yield StreamChunk(
            delta="",
            is_final=True,
            cache_hit_tokens=self._cache_hit_tokens,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            provider="fake",
            model="fake",
        )
