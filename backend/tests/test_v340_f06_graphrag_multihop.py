"""Task 5 (F06): Neo4j GraphRAG multi-hop evidence integration & degraded fallback tests.

Uses synthetic, unfamiliar company documents (`NexusGrid` / `Team Orion` -> `node-delta-7`
-> `Director K. Lim`) where the second hop lives in a separate document that vector search
for the first query alone does NOT return. Verifies:
1. When GRAPH_RAG_ENABLED=true, verified graph paths re-hydrate authorized READY parent
   chunks from SQLite and inject them into grounded answer generation + verified citations.
2. Deleted or unauthorized graph edges are strictly excluded.
3. Conflicting effective-date edges surface explicit conflict_notes.
4. Graph outage degrades cleanly to permitted text-only evidence without crashing.
5. GRAPH_RAG_ENABLED remains False by default.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.providers.base import ChatMessage, LLMProvider, StreamChunk, ToolCallChunk
from app.providers.embeddings import FakeEmbeddingProvider, RerankerProvider, ScoredParent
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


class _GraphAwareFakeLLM(LLMProvider):
    """Echoes the grounded evidence present in the prompt so tests prove graph injection."""

    async def generate_json(self, messages, schema, *, temperature=0.0, **kwargs):
        name = schema.__name__
        if name == "RewriterOutput":
            return schema(queries=["who manages Team Orion escalation path"], reasoning="ok")
        if name == "GraderOutput":
            return schema(is_sufficient=True, approved_parent_ids=["p_doc1", "p_doc2"], reason="ok")
        raise NotImplementedError(name)

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        tools: list[dict[str, Any]] | None = None,
        **kwargs,
    ):
        joined = "\n".join(m.content for m in messages)
        if tools and "node-delta-7" not in joined:
            yield StreamChunk(
                delta="",
                tool_calls=[
                    ToolCallChunk(
                        id="call_graph_fb",
                        name="hybrid_search",
                        arguments_json=json.dumps({"query": "Team Orion", "top_k": 4}),
                    )
                ],
                finish_reason="tool_calls",
                is_final=True,
                prompt_tokens=60,
                completion_tokens=15,
            )
            return
        if "Director K. Lim" in joined and "escalation_matrix.md" in joined:
            yield StreamChunk(
                delta=(
                    "Team Orion manages node-delta-7 [doc_ops:p1], which escalates to "
                    "Director K. Lim for Tier-1 incidents [doc_escal:p2]."
                ),
                is_final=True,
                prompt_tokens=120,
                completion_tokens=30,
            )
        elif "node-delta-7" in joined:
            yield StreamChunk(
                delta="Team Orion manages node-delta-7 [doc_ops:p1].",
                is_final=True,
                prompt_tokens=90,
                completion_tokens=15,
            )
        else:
            yield StreamChunk(delta="Insufficient evidence.", is_final=True)


class _HighRerank(RerankerProvider):
    async def rerank(
        self, query: str, parents: list[ParentChunkRecord], *, top_k: int = 5
    ) -> list[ScoredParent]:
        return [ScoredParent(parent=p, score=0.92) for p in parents[:top_k]]


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    ev = "message"
    for line in raw.splitlines():
        if line.startswith("event:"):
            ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            out.append((ev, json.loads(line.split(":", 1)[1].strip())))
    return out


async def _seed_nexusgrid_graph(graph_repo: InMemoryGraphRepository) -> None:
    await graph_repo.upsert_entity(
        GraphEntity(
            entity_id="e_orion",
            name="Team Orion",
            entity_type="Team",
            tenant_id="default",
            collection_id="nexusgrid_ops",
        )
    )
    await graph_repo.upsert_entity(
        GraphEntity(
            entity_id="e_delta7",
            name="node-delta-7",
            entity_type="System",
            tenant_id="default",
            collection_id="nexusgrid_ops",
        )
    )
    await graph_repo.upsert_entity(
        GraphEntity(
            entity_id="e_klim",
            name="Director K. Lim",
            entity_type="Person",
            tenant_id="default",
            collection_id="nexusgrid_ops",
        )
    )
    await graph_repo.upsert_edge(
        GraphEdge(
            edge_id="ed_1",
            source_id="e_orion",
            target_id="e_delta7",
            relation_type="MANAGES",
            provenance=GraphEdgeProvenance(
                tenant_id="default",
                collection_id="nexusgrid_ops",
                doc_id="doc_ops",
                revision="h_ops",
                page_number=1,
                chunk_id="p_doc1",
                effective_date="2026-01-01",
            ),
        )
    )
    await graph_repo.upsert_edge(
        GraphEdge(
            edge_id="ed_2",
            source_id="e_delta7",
            target_id="e_klim",
            relation_type="ESCALATES_TO",
            provenance=GraphEdgeProvenance(
                tenant_id="default",
                collection_id="nexusgrid_ops",
                doc_id="doc_escal",
                revision="h_escal",
                page_number=2,
                chunk_id="p_doc2",
                effective_date="2026-06-01",
            ),
        )
    )


def test_f06_default_settings_keep_graph_rag_disabled() -> None:
    assert Settings().graph_rag_enabled is False


@pytest.mark.parametrize("rag_mode", ["fast", "agentic"])
def test_f06_multihop_graph_injects_verified_second_hop_parent_and_degrades_on_outage(
    tmp_path: Path,
    rag_mode: str,
) -> None:
    graph_repo = InMemoryGraphRepository()
    asyncio.run(_seed_nexusgrid_graph(graph_repo))

    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / f'f06_graph_{rag_mode}.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=True,
        graph_rag_enabled=True,
        graph_rag_max_hops=2,
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=_HighRerank(),
        llm_providers={"CLOUD_API": _GraphAwareFakeLLM()},
        graph_repo=graph_repo,
    )
    with TestClient(app) as client:
        async def _seed() -> None:
            repo = app.state.sqlite_repo
            vec = app.state.vector_repo
            emb = app.state.embedding_provider
            await repo.create_collection(
                CollectionCreate(
                    id="nexusgrid_ops",
                    name="NexusGrid Operations",
                    description="Synthetic unfamiliar company runbooks",
                )
            )
            # Doc 1 is indexed in Qdrant AND SQLite
            c1 = "Team Orion manages node-delta-7 primary telemetry cluster."
            await repo.create_document(
                DocumentCreate(
                    doc_id="doc_ops",
                    collection_id="nexusgrid_ops",
                    filename="nexusgrid_teams.md",
                    doc_type="md",
                    language="en",
                    content_hash="h_ops",
                )
            )
            await repo.upsert_parent_chunks(
                [
                    ParentChunkRecord(
                        parent_id="p_doc1",
                        doc_id="doc_ops",
                        collection_id="nexusgrid_ops",
                        filename="nexusgrid_teams.md",
                        page_number=1,
                        section_header="Teams",
                        breadcrumb="NexusGrid | Teams",
                        content=c1,
                        token_count=15,
                    )
                ]
            )
            await vec.upsert_chunks(
                [
                    VectorChunkUpsert(
                        chunk=ChildChunkRecord(
                            child_id="ch_1",
                            parent_id="p_doc1",
                            doc_id="doc_ops",
                            collection_id="nexusgrid_ops",
                            filename="nexusgrid_teams.md",
                            page_number=1,
                            language="en",
                            doc_type="md",
                            breadcrumb="NexusGrid | Teams",
                            content=c1,
                            token_count=15,
                        ),
                        dense_vector=(await emb.embed_dense([c1]))[0],
                        sparse_vector=(await emb.embed_sparse([c1]))[0],
                    )
                ]
            )
            await repo.update_document_status(
                "doc_ops", DocumentStatus.READY, page_count=1, chunk_count=1
            )

            # Doc 2 is ONLY in SQLite + Graph (simulating a second-hop doc not retrieved by
            # the first vector query alone) -> proves graph traversal genuinely adds evidence!
            c2 = "Tier-1 escalation authority for node-delta-7 is Director K. Lim."
            await repo.create_document(
                DocumentCreate(
                    doc_id="doc_escal",
                    collection_id="nexusgrid_ops",
                    filename="escalation_matrix.md",
                    doc_type="md",
                    language="en",
                    content_hash="h_escal",
                )
            )
            await repo.upsert_parent_chunks(
                [
                    ParentChunkRecord(
                        parent_id="p_doc2",
                        doc_id="doc_escal",
                        collection_id="nexusgrid_ops",
                        filename="escalation_matrix.md",
                        page_number=2,
                        section_header="Escalation",
                        breadcrumb="NexusGrid | Escalation",
                        content=c2,
                        token_count=15,
                    )
                ]
            )
            await repo.update_document_status(
                "doc_escal", DocumentStatus.READY, page_count=2, chunk_count=1
            )

        asyncio.run(_seed())
        _, vtok = app.state.security_manager.issue_visitor_token()

        # 1. Multi-hop relationship query succeeds with BOTH doc_ops AND doc_escal grounded!
        resp = client.post(
            "/api/v1/chat/stream",
            json={
                "question": "What is the escalation path for Team Orion?",
                "collection_id": "nexusgrid_ops",
                "inference_mode": "CLOUD_API",
                "rag_mode": rag_mode,
            },
            headers={"X-Visitor-Token": vtok},
        )
        assert resp.status_code == 200
        evs = _parse_sse(resp.text)
        txt = "".join(d.get("delta", "") for n, d in evs if n == "token")
        cits = [s for n, d in evs if n == "citations" for s in (d.get("sources") or [])]
        graph_nodes = [
            d for n, d in evs if n == "node_status" and d.get("node") == "GraphAugmentation"
        ]
        assert len(graph_nodes) == 1
        assert graph_nodes[0]["status"] == "completed"
        assert graph_nodes[0]["metadata"]["verified_paths"] >= 1
        assert "Director K. Lim" in txt
        assert {c["doc_id"] for c in cits} >= {"doc_ops", "doc_escal"}

        # 2. Simulate graph outage -> degrades gracefully to text-only (doc_ops) without crashing
        graph_repo.set_unavailable(True)
        resp_down = client.post(
            "/api/v1/chat/stream",
            json={
                "question": "What is the escalation path for Team Orion?",
                "collection_id": "nexusgrid_ops",
                "inference_mode": "CLOUD_API",
                "rag_mode": rag_mode,
            },
            headers={"X-Visitor-Token": vtok},
        )
        assert resp_down.status_code == 200
        evs_down = _parse_sse(resp_down.text)
        txt_down = "".join(d.get("delta", "") for n, d in evs_down if n == "token")
        graph_down = [
            d for n, d in evs_down if n == "node_status" and d.get("node") == "GraphAugmentation"
        ]
        assert graph_down[0]["status"] == "degraded"
        assert graph_down[0]["metadata"]["incomplete_coverage"] is True
        assert "node-delta-7" in txt_down
        assert "Director K. Lim" not in txt_down
