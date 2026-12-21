"""Phase 2A backend regression tests for U2 (collection scope isolation) and R1 (BYOK vs mode)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from app.core.config import Settings
from app.main import create_app
from app.providers.base import ChatMessage, LLMProvider, LLMProviderConfig, StreamChunk
from app.providers.embeddings import ScoredParent
from app.providers.registry import LLMProviderRegistry
from app.repositories.qdrant_repo import InMemoryVectorRepository, SparseVectorData
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import CollectionCreate, ParentChunkRecord


class _TrackingEmbedder:
    async def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [[0.5, 0.5, 0.0, 0.0] for _ in texts]

    async def embed_sparse(self, texts: list[str]) -> list[SparseVectorData]:
        return [SparseVectorData(indices=[1], values=[1.0]) for _ in texts]


class _TrackingReranker:
    async def rerank(
        self, query: str, parents: list[ParentChunkRecord], top_k: int = 5
    ) -> list[ScoredParent]:
        return [ScoredParent(parent=p, score=0.92) for p in parents[:top_k]]


class _NamedStubLLM:
    """Test double that records which exact adapter handled each call."""

    def __init__(self, adapter_label: str) -> None:
        self.adapter_label = adapter_label
        self.calls: list[str] = []

    async def ping(self) -> bool:
        return True

    async def generate_structured(
        self,
        messages: list[ChatMessage],
        schema: type[BaseModel],
    ) -> Any:
        self.calls.append(f"structured:{schema.__name__}")
        if schema.__name__ == "RewriterOutput":
            return schema.model_validate({"queries": ["enterprise policy"], "reasoning": "stub"})
        if schema.__name__ == "GraderOutput":
            return schema.model_validate(
                {"is_sufficient": True, "approved_parent_ids": [], "reason": "stub"}
            )
        return schema.model_validate({"route": "direct", "reason": "greeting"})

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        self.calls.append("stream_answer")
        yield StreamChunk(delta=f"Answered by {self.adapter_label}")
        yield StreamChunk(
            delta="",
            is_final=True,
            prompt_tokens=10,
            completion_tokens=8,
            provider=self.adapter_label,
            model=self.adapter_label,
        )


class _SpyProviderRegistry(LLMProviderRegistry):
    """Tracks ephemeral BYOK adapter instantiations without real network calls."""

    def __init__(self, *, default_providers: dict[str, LLMProvider]) -> None:
        super().__init__(default_providers=default_providers)
        self.built_configs: list[LLMProviderConfig] = []
        self.ephemeral_adapters: list[_NamedStubLLM] = []

    def build_ephemeral_adapter(
        self, config: LLMProviderConfig
    ) -> tuple[LLMProvider, httpx.AsyncClient | None]:
        self.built_configs.append(config)
        stub = _NamedStubLLM(f"ephemeral:{config.provider_id or config.provider_type}")
        self.ephemeral_adapters.append(stub)
        return stub, None  # type: ignore[return-value]


async def _build_test_app(tmp_path: Path):
    db_path = tmp_path / "phase2a.db"
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        rate_limit_enabled=False,
        default_inference_mode="LOCAL_ONPREM",
    )
    sqlite_repo = SQLiteRepository(settings.sqlite_url)
    await sqlite_repo.init_schema()
    await sqlite_repo.create_collection(
        CollectionCreate(id="col_a", name="Collection A", description="HR policy")
    )
    await sqlite_repo.create_collection(
        CollectionCreate(id="col_b", name="Collection B", description="IT SOPs")
    )

    local_llm = _NamedStubLLM("server_local")
    cloud_llm = _NamedStubLLM("server_cloud")
    spy_registry = _SpyProviderRegistry(
        default_providers={"LOCAL_ONPREM": local_llm, "CLOUD_API": cloud_llm}  # type: ignore[dict-item]
    )

    app = create_app(
        settings=settings,
        sqlite_repo=sqlite_repo,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=_TrackingEmbedder(),
        reranker_provider=_TrackingReranker(),
        llm_providers={"LOCAL_ONPREM": local_llm, "CLOUD_API": cloud_llm},  # type: ignore[dict-item]
    )
    return app, sqlite_repo, local_llm, cloud_llm, spy_registry


def _extract_done_session_id(sse_text: str) -> str:
    blocks = [b.strip() for b in sse_text.split("\n\n") if b.strip()]
    for block in blocks:
        if "event: done" in block:
            for line in block.splitlines():
                if line.startswith("data: "):
                    return str(json.loads(line[6:])["session_id"])
    raise AssertionError(f"No done event found in SSE output:\n{sse_text}")


@pytest.mark.asyncio
async def test_u2_explicit_collection_switch_isolates_session_and_preserves_original(
    tmp_path: Path,
) -> None:
    app, sqlite_repo, _, _, _ = await _build_test_app(tmp_path)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Start session in Collection A
            resp_a = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "col_a",
                    "question": "Hello from A",
                    "inference_mode": "LOCAL_ONPREM",
                },
            )
            assert resp_a.status_code == 200
            sess_a = _extract_done_session_id(resp_a.text)

            # 2. Same collection follow-up preserves session A
            resp_a2 = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "col_a",
                    "session_id": sess_a,
                    "question": "Hi again in A",
                    "inference_mode": "LOCAL_ONPREM",
                },
            )
            assert resp_a2.status_code == 200
            assert _extract_done_session_id(resp_a2.text) == sess_a

            # 3. Explicit Collection B switch with stale sess_a isolates into a new session
            resp_b = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "col_b",
                    "session_id": sess_a,
                    "question": "Hello from B",
                    "inference_mode": "LOCAL_ONPREM",
                },
            )
            assert resp_b.status_code == 200
            sess_b = _extract_done_session_id(resp_b.text)
            assert sess_b != sess_a

            # Verify session A still exists intact with only Collection A messages
            msgs_a = await sqlite_repo.list_session_messages(sess_a)
            msgs_b = await sqlite_repo.list_session_messages(sess_b)
            assert all("Hello from B" not in m.content for m in msgs_a)
            assert any("Hello from B" in m.content for m in msgs_b)
            assert all("Hello from A" not in m.content for m in msgs_b)


@pytest.mark.asyncio
async def test_r1_byok_mode_consistency_and_adapter_selection(tmp_path: Path) -> None:
    app, _, local_llm, cloud_llm, spy_registry = await _build_test_app(tmp_path)
    async with app.router.lifespan_context(app):
        app.state.llm_registry = spy_registry
        app.state.chat_service._llm_registry = spy_registry
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Server LOCAL_ONPREM selects server_local adapter
            r1 = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "col_a",
                    "question": "What is the policy?",
                    "inference_mode": "LOCAL_ONPREM",
                },
            )
            assert r1.status_code == 200
            assert len(local_llm.calls) > 0
            assert len(cloud_llm.calls) == 0
            assert len(spy_registry.built_configs) == 0

            # 2. Server CLOUD_API selects server_cloud adapter
            r2 = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "col_a",
                    "question": "What is the policy?",
                    "inference_mode": "CLOUD_API",
                },
            )
            assert r2.status_code == 200
            assert len(cloud_llm.calls) > 0

            # 3. Remote BYOK under LOCAL_ONPREM MUST fail closed with 409 PROVIDER_MODE_CONFLICT
            r3 = await client.post(
                "/api/v1/chat/stream",
                headers={
                    "X-LLM-Provider": "openai",
                    "X-LLM-Base-URL": "https://api.openai.com/v1",
                    "X-LLM-Model": "gpt-4o-mini",
                    "X-LLM-API-Key": "sk-test-secret",
                },
                json={
                    "collection_id": "col_a",
                    "question": "What is the policy?",
                    "inference_mode": "LOCAL_ONPREM",
                },
            )
            assert r3.status_code == 409
            assert r3.json()["error"]["code"] == "PROVIDER_MODE_CONFLICT"
            assert len(spy_registry.built_configs) == 0

            # 4. Anthropic BYOK under LOCAL_ONPREM also rejected fail-closed
            r4 = await client.post(
                "/api/v1/chat/stream",
                headers={
                    "X-LLM-Provider": "anthropic",
                    "X-LLM-Base-URL": "https://api.anthropic.com",
                    "X-LLM-Model": "claude-3-5-haiku-latest",
                    "X-LLM-API-Key": "sk-ant-test",
                },
                json={
                    "collection_id": "col_a",
                    "question": "What is the policy?",
                    "inference_mode": "LOCAL_ONPREM",
                },
            )
            assert r4.status_code == 409
            assert r4.json()["error"]["code"] == "PROVIDER_MODE_CONFLICT"

            # 5. Local loopback BYOK under CLOUD_API rejected fail-closed
            r5 = await client.post(
                "/api/v1/chat/stream",
                headers={
                    "X-LLM-Provider": "ollama",
                    "X-LLM-Base-URL": "http://localhost:11434/v1",
                    "X-LLM-Model": "qwen3.8:4b",
                },
                json={
                    "collection_id": "col_a",
                    "question": "What is the policy?",
                    "inference_mode": "CLOUD_API",
                },
            )
            assert r5.status_code == 409
            assert r5.json()["error"]["code"] == "PROVIDER_MODE_CONFLICT"

            # 6. Remote BYOK under CLOUD_API succeeds and builds ephemeral remote adapter
            r6 = await client.post(
                "/api/v1/chat/stream",
                headers={
                    "X-LLM-Provider": "openai",
                    "X-LLM-Base-URL": "https://api.openai.com/v1",
                    "X-LLM-Model": "gpt-4o-mini",
                    "X-LLM-API-Key": "sk-test-secret",
                },
                json={
                    "collection_id": "col_a",
                    "question": "What is the policy?",
                    "inference_mode": "CLOUD_API",
                },
            )
            assert r6.status_code == 200
            assert len(spy_registry.built_configs) == 1
            assert spy_registry.built_configs[0].provider_id == "openai"

            # 7. Local loopback BYOK under LOCAL_ONPREM succeeds and builds ephemeral local adapter
            r7 = await client.post(
                "/api/v1/chat/stream",
                headers={
                    "X-LLM-Provider": "ollama",
                    "X-LLM-Base-URL": "http://localhost:11434/v1",
                    "X-LLM-Model": "qwen3.8:4b",
                },
                json={
                    "collection_id": "col_a",
                    "question": "What is the policy?",
                    "inference_mode": "LOCAL_ONPREM",
                },
            )
            assert r7.status_code == 200
            assert len(spy_registry.built_configs) == 2
            assert spy_registry.built_configs[1].provider_type == "ollama"
