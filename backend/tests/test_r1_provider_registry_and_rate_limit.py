"""Deterministic TDD tests for Workstream R1: LLMProviderRegistry, adapters, rate limits & BYOK."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.core.config import Settings
from app.core.exceptions import ProviderError
from app.core.rate_limiter import InMemoryIPRateLimiter
from app.main import create_app
from app.providers.anthropic_adapter import AnthropicLLMAdapter
from app.providers.base import ChatMessage, FakeLLMProvider, LLMProviderConfig
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider
from app.providers.gemini_adapter import GeminiLLMAdapter
from app.providers.openai_compatible import OpenAICompatibleLLMAdapter
from app.providers.registry import LLMProviderRegistry
from app.repositories.qdrant_repo import InMemoryVectorRepository


class _SampleJSON(BaseModel):
    ok: bool
    answer: str


async def test_openai_compatible_adapter_retries_503_and_streams_tokens_and_tool_calls() -> None:
    """Verify standardized retry on 503, streaming text + tool_calls, usage, and cost telemetry."""
    attempts = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            if not body.get("stream"):
                if attempts["count"] == 1:
                    return httpx.Response(503, json={"error": "temporary overload"})
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"message": {"content": '{"ok": true, "answer": "verified"}'}}
                        ]
                    },
                )
            sse_lines = [
                'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n',
                (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1",'
                    '"function":{"name":"hybrid_search","arguments":"{\\"query\\":\\"RPO\\"}"}}]}}]}\n\n'
                ),
                (
                    'data: {"choices":[],"usage":{"prompt_tokens":1200,'
                    '"completion_tokens":40,"prompt_cache_hit_tokens":1000}}\n\n'
                ),
                "data: [DONE]\n\n",
            ]
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="".join(sse_lines).encode("utf-8"),
            )
        return httpx.Response(200, json={"data": []})

    async with httpx.AsyncClient(
        base_url="https://api.example.test/v1",
        transport=httpx.MockTransport(_handler),
    ) as client:
        adapter = OpenAICompatibleLLMAdapter(
            client=client,
            api_key="sk-test",
            model="gpt-4o-mini",
            provider_id="openai",
            max_retries=2,
            retry_base_delay_seconds=0.0,
        )
        structured = await adapter.generate_structured(
            [ChatMessage(role="user", content="check")],
            _SampleJSON,
        )
        assert structured.ok is True
        assert structured.answer == "verified"
        assert attempts["count"] == 2

        chunks = [
            chunk
            async for chunk in adapter.stream_answer(
                [ChatMessage(role="user", content="hi")]
            )
        ]
        deltas = "".join(c.delta for c in chunks)
        assert deltas == "Hello "
        tool_chunks = [tc for c in chunks for tc in c.tool_calls]
        assert len(tool_chunks) == 1
        assert tool_chunks[0].name == "hybrid_search"
        final_chunk = chunks[-1]
        assert final_chunk.is_final is True
        assert final_chunk.prompt_tokens == 1200
        assert final_chunk.completion_tokens == 40
        assert final_chunk.cache_hit_tokens == 1000
        assert final_chunk.estimated_cost_usd > 0.0
        assert final_chunk.provider == "openai"


async def test_anthropic_adapter_streams_text_tool_use_and_structured_json() -> None:
    """Verify native Anthropic Messages API headers, system separation, SSE, and JSON extraction."""
    captured_headers: dict[str, str] = {}
    captured_payload: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        payload = json.loads(request.content.decode("utf-8"))
        captured_payload.clear()
        captured_payload.update(payload)

        if not payload.get("stream"):
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": '{"ok": true, "answer": "claude"}'}]
                },
            )
        sse_body = (
            "event: message_start\n"
            'data: {"type":"message_start","message":{"usage":'
            '{"input_tokens":500,"cache_read_input_tokens":200}}}\n\n'
            "event: content_block_delta\n"
            'data: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"text_delta","text":"Anthropic reply"}}\n\n'
            "event: content_block_start\n"
            'data: {"type":"content_block_start","index":1,"content_block":'
            '{"type":"tool_use","id":"toolu_1","name":"list_kb_documents","input":{}}}\n\n'
            "event: content_block_delta\n"
            'data: {"type":"content_block_delta","index":1,"delta":'
            '{"type":"input_json_delta","partial_json":"{\\"collection_id\\":\\"it\\"}"}}\n\n'
            "event: message_delta\n"
            'data: {"type":"message_delta","usage":{"output_tokens":32}}\n\n'
            "event: message_stop\n"
            'data: {"type":"message_stop"}\n\n'
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    async with httpx.AsyncClient(
        base_url="https://api.anthropic.com",
        transport=httpx.MockTransport(_handler),
    ) as client:
        adapter = AnthropicLLMAdapter(
            client=client,
            api_key="sk-ant-test",
            model="claude-3-5-haiku-latest",
            retry_base_delay_seconds=0.0,
        )
        res = await adapter.generate_structured(
            [
                ChatMessage(role="system", content="Return JSON."),
                ChatMessage(role="user", content="Ping"),
            ],
            _SampleJSON,
        )
        assert res.answer == "claude"
        assert captured_headers.get("x-api-key") == "sk-ant-test"
        assert captured_payload.get("system") == "Return JSON."

        chunks = [
            c
            async for c in adapter.stream_answer(
                [
                    ChatMessage(role="system", content="Sys"),
                    ChatMessage(role="user", content="Hi"),
                ]
            )
        ]
        assert "".join(c.delta for c in chunks) == "Anthropic reply"
        tool_calls = [tc for c in chunks for tc in c.tool_calls]
        assert len(tool_calls) == 1
        assert tool_calls[0].name == "list_kb_documents"
        assert chunks[-1].prompt_tokens == 500
        assert chunks[-1].cache_hit_tokens == 200
        assert chunks[-1].completion_tokens == 32


async def test_gemini_adapter_streams_sse_parts_function_calls_and_structured_json() -> None:
    """Verify native Gemini v1beta header auth (never query-string key), JSON, and SSE streaming."""
    seen_urls: list[str] = []
    seen_key_header: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_key_header.append(request.headers.get("x-goog-api-key", ""))
        if "streamGenerateContent" in request.url.path:
            sse_body = (
                'data: {"candidates":[{"content":{"parts":[{"text":"Gemini answer"}]}}]}\n\n'
                'data: {"candidates":[{"content":{"parts":[{"functionCall":'
                '{"name":"read_document_section","args":{"doc_id":"d1","page_number":2}}}]}}],'
                '"usageMetadata":{"promptTokenCount":410,'
                '"candidatesTokenCount":25,"cachedContentTokenCount":120}}\n\n'
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_body.encode("utf-8"),
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": '{"ok": true, "answer": "gemini_json"}'}]
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(
        base_url="https://generativelanguage.googleapis.com",
        transport=httpx.MockTransport(_handler),
    ) as client:
        adapter = GeminiLLMAdapter(
            client=client,
            api_key="gem-secret-123",
            model="gemini-2.5-flash",
            retry_base_delay_seconds=0.0,
        )
        parsed = await adapter.generate_structured(
            [ChatMessage(role="user", content="json")],
            _SampleJSON,
        )
        assert parsed.answer == "gemini_json"

        chunks = [
            c
            async for c in adapter.stream_answer(
                [
                    ChatMessage(role="system", content="Be grounded."),
                    ChatMessage(role="user", content="Check doc"),
                ]
            )
        ]
        assert "".join(c.delta for c in chunks) == "Gemini answer"
        tools = [tc for c in chunks for tc in c.tool_calls]
        assert len(tools) == 1
        assert tools[0].name == "read_document_section"
        assert chunks[-1].prompt_tokens == 410
        assert chunks[-1].completion_tokens == 25
        assert chunks[-1].cache_hit_tokens == 120
        # Secret key MUST travel in header, never in URL query string
        assert all("gem-secret-123" not in u for u in seen_urls)
        assert all(k == "gem-secret-123" for k in seen_key_header)


async def test_provider_error_envelope_carries_provider_model_and_upstream_status() -> None:
    """Verify 401/403 upstream failures raise structured ProviderError without retrying."""
    calls = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    async with httpx.AsyncClient(
        base_url="https://api.openai.com/v1",
        transport=httpx.MockTransport(_handler),
    ) as client:
        adapter = OpenAICompatibleLLMAdapter(
            client=client,
            api_key="bad-key",
            model="gpt-4o-mini",
            provider_id="openai",
            max_retries=2,
            retry_base_delay_seconds=0.0,
        )
        with pytest.raises(ProviderError) as exc_info:
            await adapter.generate_structured(
                [ChatMessage(role="user", content="hi")],
                _SampleJSON,
            )
        assert calls["count"] == 1  # Never retry deterministic 401 auth errors
        assert exc_info.value.provider_type == "openai"
        assert exc_info.value.model == "gpt-4o-mini"
        assert exc_info.value.upstream_status == 401
        assert exc_info.value.detail["upstream_status"] == 401


def test_registry_builds_all_four_provider_types_and_exposes_presets() -> None:
    """Verify LLMProviderRegistry instantiates openai_compatible, anthropic, gemini, and ollama."""
    registry = LLMProviderRegistry(default_providers={"LOCAL_ONPREM": FakeLLMProvider()})
    presets = {p.id: p for p in registry.list_presets()}
    for expected in ("deepseek", "openai", "openrouter", "anthropic", "gemini", "groq", "ollama"):
        assert expected in presets

    for ptype, base_url, model in (
        ("openai_compatible", "https://openrouter.ai/api/v1", "deepseek/deepseek-chat"),
        ("anthropic", "https://api.anthropic.com", "claude-3-5-haiku-latest"),
        ("gemini", "https://generativelanguage.googleapis.com", "gemini-2.5-flash"),
        ("ollama", "http://localhost:11434/v1", "qwen3"),
    ):
        adapter, temp_client = registry.build_ephemeral_adapter(
            LLMProviderConfig(
                provider_type=ptype,  # type: ignore[arg-type]
                provider_id=ptype,
                base_url=base_url,
                model=model,
                api_key="ephemeral-key",
            )
        )
        assert adapter is not None
        assert temp_client is not None


def test_rate_limiter_enforces_10_hourly_and_25_daily_windows() -> None:
    """Verify sliding-window rate limiter enforces both 10/hr and 25/day caps accurately."""
    now = {"t": 1_000_000.0}
    limiter = InMemoryIPRateLimiter(
        hourly_limit=10,
        daily_limit=25,
        clock=lambda: now["t"],
    )

    # First 10 queries in hour 1 succeed
    for idx in range(10):
        status = limiter.consume("203.0.113.10", has_byok_key=False)
        assert status.hourly_remaining == 10 - (idx + 1)
        assert status.daily_remaining == 25 - (idx + 1)

    # 11th query in hour 1 is blocked (hourly cap = 10)
    with pytest.raises(Exception) as exc1:
        limiter.consume("203.0.113.10", has_byok_key=False)
    assert getattr(exc1.value, "code", "") == "RATE_LIMIT_EXCEEDED"

    # BYOK key bypasses rate limit without mutating hosted quota
    byok_status = limiter.consume("203.0.113.10", has_byok_key=True)
    assert byok_status.bypassed_byok is True

    # Advance 1 hour + 1s -> next 10 succeed (daily total = 20)
    now["t"] += 3601.0
    for _ in range(10):
        limiter.consume("203.0.113.10", has_byok_key=False)

    # Advance another hour + 1s -> only 5 more succeed before hitting 25/day daily cap
    now["t"] += 3601.0
    for _ in range(5):
        limiter.consume("203.0.113.10", has_byok_key=False)

    with pytest.raises(Exception) as exc2:
        limiter.consume("203.0.113.10", has_byok_key=False)
    assert getattr(exc2.value, "code", "") == "RATE_LIMIT_EXCEEDED"


def test_global_rate_limit_applies_to_cloud_exempts_local_and_enforces_global_spend_and_abuse(
    tmp_path: Path,
) -> None:
    """Verify paid cloud quota (10/hr), local Ollama exemption, global spend cap, and anti-abuse."""
    db_file = tmp_path / "r1_rate_limit.db"
    fake_llm = FakeLLMProvider(stream_tokens=["Salam!"], prompt_tokens=20, completion_tokens=5)
    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        rate_limit_queries_per_hour=2,
        rate_limit_queries_per_day=5,
        rate_limit_exempt_local_mode=True,
        abuse_rate_limit_per_hour=5,
        global_daily_hosted_queries=10,
        global_daily_spend_cap_usd=0.70,
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(dense_dim=16),
        reranker_provider=FakeRerankerProvider(),
        llm_providers={"LOCAL_ONPREM": fake_llm, "CLOUD_API": fake_llm},
    )

    with TestClient(app) as client:
        client.post("/api/v1/collections", json={"id": "col_r1", "name": "R1 Test"})

        # Presets and quota endpoints respond cleanly
        presets_res = client.get("/api/v1/providers/presets")
        assert presets_res.status_code == 200
        assert any(p["id"] == "anthropic" for p in presets_res.json()["presets"])

        quota0 = client.get("/api/v1/providers/quota")
        assert quota0.status_code == 200
        assert quota0.json()["hourly_limit"] == 2
        assert quota0.json()["hourly_remaining"] == 2

        # Local Ollama (LOCAL_ONPREM) in local dev does NOT burn paid cloud quota
        r_local = client.post(
            "/api/v1/chat/stream",
            json={"collection_id": "col_r1", "question": "Hello", "inference_mode": "LOCAL_ONPREM"},
        )
        assert r_local.status_code == 200
        assert r_local.headers["x-ratelimit-remaining-hour"] == "2"

        # Cloud queries (CLOUD_API) consume the owner-funded hosted quota (2/hr in this test)
        r1 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "col_r1",
                "question": "What is our overtime policy?",
                "inference_mode": "CLOUD_API",
            },
        )
        assert r1.status_code == 200
        assert r1.headers["x-ratelimit-remaining-hour"] == "1"

        r2 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "col_r1",
                "question": "What is our leave policy?",
                "inference_mode": "CLOUD_API",
            },
        )
        assert r2.status_code == 200
        assert r2.headers["x-ratelimit-remaining-hour"] == "0"

        # 3rd cloud query without BYOK key is rejected with 429 RATE_LIMIT_EXCEEDED
        r3 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "col_r1",
                "question": "What is our travel policy?",
                "inference_mode": "CLOUD_API",
            },
        )
        assert r3.status_code == 429
        assert r3.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
        assert "Provider Settings (BYOK)" in r3.json()["error"]["message"]

        # Supplying session-only BYOK key bypasses owner-funded cloud quota cleanly
        byok_secret = "sk-byok-super-secret-999"
        app.state.llm_registry.build_ephemeral_adapter = lambda cfg: (fake_llm, None)
        r4 = client.post(
            "/api/v1/chat/stream",
            headers={
                "X-LLM-API-Key": byok_secret,
                "X-LLM-Provider": "openai",
                "X-LLM-Base-URL": "https://api.openai.com/v1",
                "X-LLM-Model": "gpt-4o-mini",
            },
            json={
                "collection_id": "col_r1",
                "question": "What is our claim policy?",
                "inference_mode": "CLOUD_API",
            },
        )
        assert r4.status_code == 200

        # Security invariant: BYOK API key MUST NEVER be persisted anywhere in SQLite
        db_bytes = db_file.read_bytes()
        assert byok_secret.encode("utf-8") not in db_bytes

    # Unit-verify separate anti-abuse guard and global daily spend cap across distinct IPs
    limiter = InMemoryIPRateLimiter(
        hourly_limit=10,
        daily_limit=25,
        abuse_hourly_limit=2,
        global_daily_limit=100,
        global_daily_spend_cap_usd=0.70,
    )
    limiter.consume("198.51.100.1", has_byok_key=True)
    limiter.consume("198.51.100.1", has_byok_key=True)
    with pytest.raises(Exception) as abuse_exc:
        limiter.consume("198.51.100.1", has_byok_key=True)
    assert getattr(abuse_exc.value, "code", "") == "ABUSE_RATE_LIMIT_EXCEEDED"
    assert "abuse limit" in str(abuse_exc.value)

    limiter.record_hosted_spend(0.75)
    assert limiter.inspect_global_daily_spend_usd() >= 0.75
    with pytest.raises(Exception) as budget_exc:
        limiter.consume("198.51.100.2", has_byok_key=False)
    assert getattr(budget_exc.value, "code", "") == "RATE_LIMIT_EXCEEDED"
    assert "budget" in str(budget_exc.value).lower()
    # BYOK still works for another IP even when shared demo budget cap is reached
    byok_ok = limiter.consume("198.51.100.3", has_byok_key=True)
    assert byok_ok.bypassed_byok is True


def test_settings_default_fastembed_cache_is_portable_without_hardcoded_f_drive() -> None:
    """Ensure source defaults never hardcode owner-specific Windows F: paths."""
    clean_settings = Settings(_env_file=None)
    assert not clean_settings.fastembed_cache_dir.upper().startswith("F:")
