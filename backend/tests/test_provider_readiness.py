"""Regression tests for accurate provider probe() diagnostics and /ready reporting."""

from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app
from app.providers.anthropic_adapter import AnthropicLLMAdapter
from app.providers.gemini_adapter import GeminiLLMAdapter
from app.providers.local_onprem import LocalOnPremLLMAdapter
from app.providers.openai_compatible import OpenAICompatibleLLMAdapter
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository


def _mock_client(base_url: str, status_code: int, payload: dict | None = None) -> httpx.AsyncClient:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=payload if payload is not None else {})

    return httpx.AsyncClient(base_url=base_url, transport=httpx.MockTransport(handler))


def _failing_client(base_url: str) -> httpx.AsyncClient:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    return httpx.AsyncClient(base_url=base_url, transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "expected_ok", "expected_category"),
    [
        (200, True, "ok"),
        (401, False, "auth_failed"),
        (403, False, "forbidden"),
        (404, False, "model_not_found"),
        (429, False, "rate_limited"),
        (500, False, "server_error"),
    ],
)
async def test_all_adapters_classify_http_probe_accurately(
    status_code: int, expected_ok: bool, expected_category: str
) -> None:
    """HTTP 401/403/404/429 must NOT be treated as healthy by any provider adapter."""
    openai_client = _mock_client("https://api.deepseek.com/v1", status_code)
    anthropic_client = _mock_client("https://api.anthropic.com", status_code)
    gemini_client = _mock_client("https://generativelanguage.googleapis.com", status_code)
    ollama_client = _mock_client(
        "http://127.0.0.1:11434",
        status_code,
        {"models": [{"name": "qwen3.5:4b"}]} if status_code == 200 else {},
    )
    try:
        adapters = [
            OpenAICompatibleLLMAdapter(
                client=openai_client, api_key="sk-test", model="deepseek-flash"
            ),
            AnthropicLLMAdapter(
                client=anthropic_client, api_key="sk-ant-test", model="claude-3-5-haiku-latest"
            ),
            GeminiLLMAdapter(
                client=gemini_client, api_key="AIza-test", model="gemini-2.5-flash"
            ),
            LocalOnPremLLMAdapter(client=ollama_client, model="qwen3.5:4b"),
        ]
        for adapter in adapters:
            result = await adapter.probe()
            assert result.ok is expected_ok
            assert result.status_category == expected_category
            assert result.upstream_status == status_code
            assert result.compatibility_verified is False
            assert await adapter.ping() is expected_ok
    finally:
        await openai_client.aclose()
        await anthropic_client.aclose()
        await gemini_client.aclose()
        await ollama_client.aclose()


@pytest.mark.asyncio
async def test_missing_key_network_error_and_ollama_missing_model() -> None:
    """Missing keys, ConnectError, and unpulled Ollama models return clear failures."""
    dead_client = _failing_client("https://api.deepseek.com/v1")
    tags_client = _mock_client(
        "http://127.0.0.1:11434",
        200,
        {"models": [{"name": "other-model:7b"}]},
    )
    try:
        missing = OpenAICompatibleLLMAdapter(
            client=dead_client, api_key="", model="deepseek-flash"
        )
        res_missing = await missing.probe()
        assert not res_missing.ok
        assert res_missing.status_category == "missing_key"

        unreachable = OpenAICompatibleLLMAdapter(
            client=dead_client, api_key="sk-test", model="deepseek-flash"
        )
        res_down = await unreachable.probe()
        assert not res_down.ok
        assert res_down.status_category == "unreachable"

        ollama = LocalOnPremLLMAdapter(client=tags_client, model="qwen3.5:4b")
        res_missing_model = await ollama.probe()
        assert not res_missing_model.ok
        assert res_missing_model.status_category == "model_not_found"
    finally:
        await dead_client.aclose()
        await tags_client.aclose()


@pytest.mark.asyncio
async def test_ready_returns_503_when_active_cloud_provider_returns_401(tmp_path: Path) -> None:
    """GET /ready must report degraded (503) if the configured cloud key is rejected with 401."""
    bad_client = _mock_client("https://api.deepseek.com/v1", 401)
    db_path = tmp_path / "ready_401.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await sqlite_repo.init_schema()
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=False,
    )
    app = create_app(
        settings,
        sqlite_repo=sqlite_repo,
        vector_repo=InMemoryVectorRepository(),
        llm_providers={
            "CLOUD_API": OpenAICompatibleLLMAdapter(
                client=bad_client, api_key="sk-bad", model="deepseek-flash"
            )
        },
    )
    try:
        async with app.router.lifespan_context(app):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                resp = await client.get("/ready")
                assert resp.status_code == 503
                body = resp.json()
                assert body["status"] == "degraded"
                assert body["checks"]["llm"] == "unavailable"
    finally:
        await bad_client.aclose()
