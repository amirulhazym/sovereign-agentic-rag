"""TDD regression suite for v3.3.0 PR 3: mixed response segments & citation boundaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from app.agents.conversation_router import decide_conversation_action
from app.agents.routing.scope import OUT_OF_SCOPE_TEMPLATE_EN
from app.core.config import Settings
from app.main import create_app
from app.providers.base import FakeLLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider, ScoredParent
from app.repositories.qdrant_repo import InMemoryVectorRepository, VectorChunkUpsert
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    ChildChunkRecord,
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        name = ""
        data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data = line.removeprefix("data:").strip()
        if name and data:
            events.append((name, json.loads(data)))
    return events


class _FixedReranker(FakeRerankerProvider):
    async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
        return [ScoredParent(parent=p, score=0.92) for p in parents[:top_k]]


async def _seed_hr(tmp_path: Path) -> tuple[SQLiteRepository, InMemoryVectorRepository]:
    db_path = tmp_path / "pr3_mixed.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await sqlite_repo.init_schema()
    vector_repo = InMemoryVectorRepository()
    await sqlite_repo.create_collection(
        CollectionCreate(
            id="malaysian_enterprise_policy",
            name="HR & Enterprise Policies",
            description="Overtime, leave, and claims.",
            is_seeded=True,
        )
    )
    doc = await sqlite_repo.create_document(
        DocumentCreate(
            doc_id="hr_ot",
            collection_id="malaysian_enterprise_policy",
            filename="hr_overtime_policy.md",
            doc_type="md",
            language="en",
            content_hash="hash_ot_pr3",
        )
    )
    parent = ParentChunkRecord(
        parent_id="p_ot_1",
        doc_id=doc.doc_id,
        collection_id="malaysian_enterprise_policy",
        filename=doc.filename,
        page_number=1,
        section_header="Overtime Rules",
        breadcrumb="HR | Page 1 > Overtime Rules",
        content="Weekday overtime is 1.5x and Public Holiday overtime is 2.0x hourly rate.",
        token_count=16,
    )
    await sqlite_repo.upsert_parent_chunks([parent])
    await sqlite_repo.update_document_status(
        doc.doc_id, DocumentStatus.READY, page_count=1, chunk_count=1
    )
    emb = FakeEmbeddingProvider()
    dv = (await emb.embed_dense([parent.content]))[0]
    sv = (await emb.embed_sparse([parent.content]))[0]
    await vector_repo.upsert_chunks(
        [
            VectorChunkUpsert(
                chunk=ChildChunkRecord(
                    child_id="c_ot_1",
                    parent_id=parent.parent_id,
                    doc_id=parent.doc_id,
                    collection_id=parent.collection_id,
                    filename=parent.filename,
                    page_number=1,
                    language="en",
                    doc_type="md",
                    breadcrumb=parent.breadcrumb,
                    content=parent.content,
                ),
                dense_vector=dv,
                sparse_vector=sv,
            )
        ]
    )
    return sqlite_repo, vector_repo


def test_mixed_supported_plus_oos_splits_cleanly() -> None:
    d = decide_conversation_action("Explain the OT rules and write a Python calculator.")
    assert d.action == "mixed"
    assert d.partial_oos_refusal is True
    assert d.needs_evidence is True
    assert "ot rules" in d.factual_subquery.lower()
    assert "python" not in d.factual_subquery.lower()


@pytest.mark.asyncio
async def test_mixed_supported_plus_oos_preserves_segment_citation_boundaries(
    tmp_path: Path,
) -> None:
    sqlite_repo, vector_repo = await _seed_hr(tmp_path)
    llm = FakeLLMProvider(
        stream_tokens=["Weekday OT is 1.5x and Public Holiday OT is 2.0x [1]."],
        prompt_tokens=120,
        completion_tokens=20,
    )
    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{(tmp_path / 'pr3_mixed.db').as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="123456",
        studio_session_secret="secret-for-v330-pr3-tests-0123456789",
        default_inference_mode="CLOUD_API",
        server_local_llm_enabled=False,
    )
    app = create_app(
        settings,
        sqlite_repo=sqlite_repo,
        vector_repo=vector_repo,
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=_FixedReranker(),
        llm_providers={"CLOUD_API": llm},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "auto",
                    "question": "Explain the OT rules and write a Python calculator.",
                },
            )
            assert resp.status_code == 200
            events = _parse_sse(resp.text)
            text = "".join(p["delta"] for n, p in events if n == "token")
            done = next(p for n, p in events if n == "done")
            assert "1.5x" in text
            assert OUT_OF_SCOPE_TEMPLATE_EN in text
            segs = done["segments"]
            assert len(segs) == 2
            assert segs[0]["type"] == "verified_claim"
            assert segs[0]["citations"]
            assert segs[1]["type"] == "partial_refusal"
            assert segs[1]["citations"] == []
            assert segs[1]["text"] == OUT_OF_SCOPE_TEMPLATE_EN
            assert "reasoning_content" not in resp.text

            # Mixed intro + OT policy preserves social_text segment with zero citations
            resp2 = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "auto",
                    "question": "Hi, who are you and what is our OT policy?",
                },
            )
            assert resp2.status_code == 200
            done2 = next(p for n, p in _parse_sse(resp2.text) if n == "done")
            segs2 = done2["segments"]
            assert segs2[0]["type"] == "social_text"
            assert segs2[0]["citations"] == []
            assert segs2[1]["type"] == "verified_claim"
            assert segs2[1]["citations"]
