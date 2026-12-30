"""F03 TDD integration tests: live API runtime wiring for ingestion jobs, Redis quota & GraphRAG."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.redis_rate_limiter import RedisDistributedQuotaStore
from app.main import create_app
from app.providers.base import FakeLLMProvider, StreamChunk
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider, ScoredParent
from app.repositories.neo4j_graph_repo import (
    GraphEdge,
    GraphEdgeProvenance,
    GraphEntity,
    InMemoryGraphRepository,
)
from app.repositories.qdrant_repo import InMemoryVectorRepository, VectorChunkUpsert
from app.schemas.workspace import (
    ChildChunkRecord,
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)
from app.workers.redis_queue import InMemoryRedisBackend


class _SimpleFakeLLM(FakeLLMProvider):
    async def stream_answer(self, messages, **kwargs):
        _ = (messages, kwargs)
        yield StreamChunk(delta="Grounded answer [1].")
        yield StreamChunk(delta="", is_final=True, prompt_tokens=40, completion_tokens=10)


class _HighRerank(FakeRerankerProvider):
    async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
        _ = query
        return [ScoredParent(parent=p, score=0.92) for p in parents[:top_k]]


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for blk in raw.strip().split("\n\n"):
        name, data = "", ""
        for ln in blk.splitlines():
            if ln.startswith("event:"):
                name = ln.removeprefix("event:").strip()
            elif ln.startswith("data:"):
                data = ln.removeprefix("data:").strip()
        if name and data:
            out.append((name, json.loads(data)))
    return out


def test_f03_upload_endpoint_uses_durable_ingestion_executor_and_records_job(
    tmp_path: Path,
) -> None:
    """POST /collections/{id}/documents must persist a durable ingestion_jobs row."""
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'f03_ingest.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=False,
        semantic_routing_mode="deterministic",
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=_HighRerank(),
        llm_providers={"CLOUD_API": _SimpleFakeLLM()},
    )
    with TestClient(app) as client:
        assert hasattr(app.state, "ingestion_executor")
        r_col = client.post(
            "/api/v1/collections",
            json={"id": "ops_docs", "name": "Ops Docs", "description": "Ops"},
        )
        assert r_col.status_code == 201
        r_up = client.post(
            "/api/v1/collections/ops_docs/documents",
            files={"file": ("runbook.md", b"# Runbook\nTier-1 RTO is 15 min.\n", "text/markdown")},
        )
        assert r_up.status_code == 202
        doc_id = r_up.json()["document"]["doc_id"]

        async def _check_job() -> list[Any]:
            return await app.state.sqlite_repo.list_ingestion_jobs(doc_id=doc_id)

        jobs = asyncio.run(_check_job())
        assert len(jobs) == 1
        assert jobs[0].doc_id == doc_id
        assert jobs[0].status == "completed"


def test_f03_redis_quota_runtime_wiring_no_double_count_and_fail_closed_503(
    tmp_path: Path,
) -> None:
    """When REDIS_ENABLED=true, /chat/stream uses Redis as single quota authority and fails 503."""
    redis_backend = InMemoryRedisBackend()
    redis_quota = RedisDistributedQuotaStore(
        redis_client=redis_backend,
        daily_spend_cap_usd=0.50,
        queries_per_hour=5,
        namespace="f03_test",
    )
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'f03_redis.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="994411",
        semantic_routing_mode="deterministic",
        redis_enabled=True,
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=_HighRerank(),
        llm_providers={"CLOUD_API": _SimpleFakeLLM()},
        redis_quota_store=redis_quota,
    )
    with TestClient(app) as client:
        async def _seed() -> None:
            repo = app.state.sqlite_repo
            vec = app.state.vector_repo
            emb = app.state.embedding_provider
            await repo.create_collection(
                CollectionCreate(id="hr_docs", name="HR", description="HR")
            )
            await repo.create_document(
                DocumentCreate(
                    doc_id="doc_hr",
                    collection_id="hr_docs",
                    filename="hr.md",
                    doc_type="md",
                    language="en",
                    content_hash="h_hr",
                )
            )
            content = "Public holiday overtime is 2.0x."
            await repo.upsert_parent_chunks(
                [
                    ParentChunkRecord(
                        parent_id="p_hr",
                        doc_id="doc_hr",
                        collection_id="hr_docs",
                        filename="hr.md",
                        page_number=1,
                        section_header="OT",
                        breadcrumb="HR | OT",
                        content=content,
                        token_count=8,
                    )
                ]
            )
            await vec.upsert_chunks(
                [
                    VectorChunkUpsert(
                        chunk=ChildChunkRecord(
                            child_id="c_hr",
                            parent_id="p_hr",
                            doc_id="doc_hr",
                            collection_id="hr_docs",
                            filename="hr.md",
                            page_number=1,
                            language="en",
                            doc_type="md",
                            breadcrumb="HR | OT",
                            content=content,
                            token_count=8,
                        ),
                        dense_vector=(await emb.embed_dense([content]))[0],
                        sparse_vector=(await emb.embed_sparse([content]))[0],
                    )
                ]
            )
            await repo.update_document_status(
                "doc_hr", DocumentStatus.READY, page_count=1, chunk_count=1
            )

        asyncio.run(_seed())
        _, vtok = app.state.security_manager.issue_visitor_token()
        hdrs = {"X-Visitor-Token": vtok}

        # 1. Paid request reserves in Redis ONLY (SQLite hosted_query events must stay 0!)
        r_ok = client.post(
            "/api/v1/chat/stream",
            headers=hdrs,
            json={
                "collection_id": "hr_docs",
                "question": "What is the public holiday overtime rate?",
                "inference_mode": "CLOUD_API",
                "rag_mode": "fast",
            },
        )
        assert r_ok.status_code == 200
        inspected = client.get("/api/v1/providers/quota", headers=hdrs).json()
        assert inspected["hourly_used"] == inspected["daily_used"] == 1
        assert asyncio.run(redis_backend.get("f03_test:quota:daily_spend_usd")) is not None

        # Verify zero double-counting in SQLite spend ledger
        async def _sqlite_hosted_count() -> int:
            from sqlalchemy import text

            async with app.state.sqlite_repo._engine.connect() as conn:
                res = await conn.execute(
                    text("SELECT COUNT(*) FROM rate_limit_events WHERE event_type = 'hosted_query'")
                )
                return int(res.scalar() or 0)

        assert asyncio.run(_sqlite_hosted_count()) == 0

        # 2. Redis outage MUST fail closed (HTTP 503) on paid routes — never fall back to SQLite!
        redis_backend.set_unavailable(True)
        r_outage = client.post(
            "/api/v1/chat/stream",
            headers=hdrs,
            json={
                "collection_id": "hr_docs",
                "question": "What is the public holiday overtime rate?",
                "inference_mode": "CLOUD_API",
                "rag_mode": "fast",
            },
        )
        assert r_outage.status_code == 503
        assert r_outage.json()["error"]["code"] == "QUOTA_STORE_UNAVAILABLE"


def test_f03_graph_rag_runtime_wiring_enabled_and_outage_fallback(tmp_path: Path) -> None:
    """When GRAPH_RAG_ENABLED=true, relationship queries invoke GraphAugmentationService."""
    graph_repo = InMemoryGraphRepository()
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'f03_graph.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="994411",
        semantic_routing_mode="deterministic",
        graph_rag_enabled=True,
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=_HighRerank(),
        llm_providers={"CLOUD_API": _SimpleFakeLLM()},
        graph_repo=graph_repo,
    )
    with TestClient(app) as client:
        assert app.state.graph_augmentation_service is not None

        async def _seed() -> None:
            repo = app.state.sqlite_repo
            vec = app.state.vector_repo
            emb = app.state.embedding_provider
            await repo.create_collection(
                CollectionCreate(id="it_ops", name="IT Ops", description="IT Ops")
            )
            await repo.create_document(
                DocumentCreate(
                    doc_id="doc_cmdb",
                    collection_id="it_ops",
                    filename="cmdb.md",
                    doc_type="md",
                    language="en",
                    content_hash="rev_cmdb_1",
                )
            )
            content = "prod-db-01 is managed by Platform Ops and escalates to VP Infrastructure."
            await repo.upsert_parent_chunks(
                [
                    ParentChunkRecord(
                        parent_id="p_cmdb_1",
                        doc_id="doc_cmdb",
                        collection_id="it_ops",
                        filename="cmdb.md",
                        page_number=1,
                        section_header="CMDB",
                        breadcrumb="IT Ops | CMDB",
                        content=content,
                        token_count=15,
                    )
                ]
            )
            await vec.upsert_chunks(
                [
                    VectorChunkUpsert(
                        chunk=ChildChunkRecord(
                            child_id="c_cmdb_1",
                            parent_id="p_cmdb_1",
                            doc_id="doc_cmdb",
                            collection_id="it_ops",
                            filename="cmdb.md",
                            page_number=1,
                            language="en",
                            doc_type="md",
                            breadcrumb="IT Ops | CMDB",
                            content=content,
                            token_count=15,
                        ),
                        dense_vector=(await emb.embed_dense([content]))[0],
                        sparse_vector=(await emb.embed_sparse([content]))[0],
                    )
                ]
            )
            await repo.update_document_status(
                "doc_cmdb", DocumentStatus.READY, page_count=1, chunk_count=1
            )
            await graph_repo.upsert_entity(
                GraphEntity(
                    entity_id="srv_1",
                    name="prod-db-01",
                    entity_type="Server",
                    tenant_id="default",
                    collection_id="it_ops",
                )
            )
            await graph_repo.upsert_entity(
                GraphEntity(
                    entity_id="vp_1",
                    name="VP Infrastructure",
                    entity_type="Authority",
                    tenant_id="default",
                    collection_id="it_ops",
                )
            )
            await graph_repo.upsert_edge(
                GraphEdge(
                    edge_id="e_esc",
                    source_id="srv_1",
                    target_id="vp_1",
                    relation_type="ESCALATES_TO",
                    provenance=GraphEdgeProvenance(
                        tenant_id="default",
                        collection_id="it_ops",
                        doc_id="doc_cmdb",
                        revision="rev_cmdb_1",
                        page_number=1,
                        chunk_id="p_cmdb_1",
                    ),
                )
            )

        asyncio.run(_seed())
        _, vtok = app.state.security_manager.issue_visitor_token()
        hdrs = {"X-Visitor-Token": vtok}

        # 1. Relationship query succeeds and invokes graph augmentation cleanly
        r1 = client.post(
            "/api/v1/chat/stream",
            headers=hdrs,
            json={
                "collection_id": "it_ops",
                "question": "Who escalates incidents for prod-db-01?",
                "inference_mode": "CLOUD_API",
                "rag_mode": "fast",
            },
        )
        assert r1.status_code == 200
        evs1 = _parse_sse(r1.text)
        assert any(n == "done" for n, _ in evs1)
        g_ev1 = [
            d for n, d in evs1 if n == "node_status" and d.get("node") == "GraphAugmentation"
        ]
        assert len(g_ev1) == 1
        assert g_ev1[0]["status"] == "completed"
        assert g_ev1[0]["metadata"]["verified_paths"] >= 1

        # 2. Graph outage degrades gracefully to text-only evidence without crashing!
        graph_repo.set_unavailable(True)
        r2 = client.post(
            "/api/v1/chat/stream",
            headers=hdrs,
            json={
                "collection_id": "it_ops",
                "question": "Who escalates incidents for prod-db-01?",
                "inference_mode": "CLOUD_API",
                "rag_mode": "fast",
            },
        )
        assert r2.status_code == 200
        evs2 = _parse_sse(r2.text)
        assert any(n == "done" for n, _ in evs2)
        g_ev2 = [
            d for n, d in evs2 if n == "node_status" and d.get("node") == "GraphAugmentation"
        ]
        assert len(g_ev2) == 1
        assert g_ev2[0]["status"] == "degraded"
        assert g_ev2[0]["metadata"]["incomplete_coverage"] is True
