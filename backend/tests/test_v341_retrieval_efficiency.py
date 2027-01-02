"""Focused v3.4.1 retrieval efficiency and recall-preservation tests (Section 5)."""
from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from app.agents.graph import AgenticRAGWorkflow
from app.providers.base import StreamChunk
from app.providers.embeddings import FakeEmbeddingProvider, ScoredParent
from app.repositories.qdrant_repo import InMemoryVectorRepository, VectorChunkUpsert
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    ChildChunkRecord,
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)


class _CountingEmbeddingProvider(FakeEmbeddingProvider):
    def __init__(self) -> None:
        super().__init__(dense_dim=16)
        self.dense_queries: list[str] = []
        self.sparse_queries: list[str] = []

    async def embed_dense(self, texts: list[str]) -> list[list[float]]:
        self.dense_queries.extend(texts)
        return await super().embed_dense(texts)

    async def embed_sparse(self, texts: list[str]) -> list[Any]:
        self.sparse_queries.extend(texts)
        return await super().embed_sparse(texts)


class _DynamicReranker:
    """Reranker that scores based on query text so rewrite recovery can be tested."""

    def __init__(self, scorer: Any) -> None:
        self._scorer = scorer
        self.calls: list[tuple[str, list[str]]] = []

    async def rerank(
        self, query: str, parents: list[ParentChunkRecord], top_k: int = 5
    ) -> list[ScoredParent]:
        self.calls.append((query, [p.parent_id for p in parents]))
        scored = [
            ScoredParent(parent=p, score=float(self._scorer(query, p)))
            for p in parents
        ]
        scored.sort(key=lambda sp: sp.score, reverse=True)
        return scored[:top_k]


async def _seed_two_collections(
    tmp_path: Path,
) -> tuple[SQLiteRepository, InMemoryVectorRepository, _CountingEmbeddingProvider]:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'perf.db').as_posix()}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = _CountingEmbeddingProvider()

    await repo.create_collection(CollectionCreate(id="col_hr", name="HR", description="HR"))
    await repo.create_collection(CollectionCreate(id="col_ops", name="Ops", description="Ops"))
    for col_id, doc_id, pid, content in [
        ("col_hr", "hr_policy", "p_hr", "Public holiday overtime rate is 2.0x hourly wage."),
        ("col_ops", "zqx_ops", "p_ops", "ZQX-900 thermal cutoff triggers at 85C via switch S4."),
    ]:
        await repo.create_document(
            DocumentCreate(
                doc_id=doc_id,
                collection_id=col_id,
                filename=f"{doc_id}.md",
                doc_type="md",
                content_hash=f"h_{doc_id}".ljust(64, "0"),
            )
        )
        p = ParentChunkRecord(
            parent_id=pid,
            doc_id=doc_id,
            collection_id=col_id,
            filename=f"{doc_id}.md",
            page_number=1,
            section_header="Main",
            breadcrumb=f"{doc_id}.md > p1",
            content=content,
            token_count=20,
        )
        await repo.upsert_parent_chunks([p])
        await repo.update_document_status(doc_id, DocumentStatus.READY, page_count=1, chunk_count=1)
        await vec.upsert_chunks(
            [
                VectorChunkUpsert(
                    chunk=ChildChunkRecord(
                        child_id=f"c_{pid}",
                        parent_id=pid,
                        doc_id=doc_id,
                        collection_id=col_id,
                        filename=f"{doc_id}.md",
                        page_number=1,
                        language="en",
                        doc_type="md",
                        breadcrumb=p.breadcrumb,
                        content=content,
                        token_count=20,
                    ),
                    dense_vector=(await emb.embed_dense([content]))[0],
                    sparse_vector=(await emb.embed_sparse([content]))[0],
                )
            ]
        )
    emb.dense_queries.clear()
    emb.sparse_queries.clear()
    return repo, vec, emb


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["", " on ZX-123"])
async def test_turn_scoped_embedding_reuse_across_collection_fallback(
    tmp_path: Path, suffix: str
) -> None:
    """Identical query is embedded ONCE across Attempt 0 and Retry 1 fallback collection."""
    repo, vec, emb = await _seed_two_collections(tmp_path)
    try:
        reranker = _DynamicReranker(lambda q, p: 0.02)

        class _NoopLLM:
            async def generate_structured(self, *a: Any, **kw: Any) -> Any:
                raise AssertionError("QueryRewriter should not run on exhausted near-zero search")

            async def stream_answer(self, *a: Any, **kw: Any) -> AsyncIterator[StreamChunk]:
                yield StreamChunk(delta="", is_final=True)

        wf = AgenticRAGWorkflow(
            sqlite_repo=repo,
            vector_repo=vec,
            embedding_provider=emb,
            reranker_provider=reranker,
            llm_provider=_NoopLLM(),
            max_retries=2,
            exhausted_score_threshold=0.08,
        )
        refused = False
        async for ev in wf.astream_run(
            question=f"Official reimbursement limit for lunar tourism{suffix}?",
            collection_id="col_hr",
            requested_scope="auto",
        ):
            if ev.event_type == "done":
                refused = ev.refusal_triggered

        assert refused is True
        assert len(reranker.calls) == 2
        # Query embedded for retrieval ONCE (plus auto-select collection call), never duplicated
        retrieval_embeds = [
            q for q in emb.dense_queries if "lunar tourism" in q.lower()
        ]
        assert len(retrieval_embeds) <= 2  # 1 in auto_select + 1 cached across both retries
    finally:
        await repo.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("question", "initial"), [
    ("Suhu pemotongan haba ZQX-900?", 0.14),
    ("Bila suis S4 putuskan bekalan?", 0.0169),
])
async def test_borderline_cross_lingual_query_still_recovers_via_rewrite(
    tmp_path: Path, question: str, initial: float
) -> None:
    """Recover borderline questions and exact technical IDs despite low raw scores."""
    repo, vec, emb = await _seed_two_collections(tmp_path)
    try:
        def _scorer(query: str, parent: ParentChunkRecord) -> float:
            if "thermal cutoff" in query.lower() and parent.parent_id == "p_ops":
                return 0.88
            return initial

        reranker = _DynamicReranker(_scorer)

        class _RewriteAndAnswerLLM:
            async def generate_structured(self, messages: Any, schema: Any, **kw: Any) -> Any:
                return schema(queries=["ZQX-900 thermal cutoff temperature"], reasoning="BM->EN")

            async def stream_answer(self, *a: Any, **kw: Any) -> AsyncIterator[StreamChunk]:
                yield StreamChunk(delta="Had pemotongan haba ZQX-900 ialah 85C [1].")
                yield StreamChunk(delta="", is_final=True, prompt_tokens=50, completion_tokens=15)

        wf = AgenticRAGWorkflow(
            sqlite_repo=repo,
            vector_repo=vec,
            embedding_provider=emb,
            reranker_provider=reranker,
            llm_provider=_RewriteAndAnswerLLM(),
            max_retries=2,
            exhausted_score_threshold=0.08,
        )
        answer = ""
        cites: list[Any] = []
        refused = True
        async for ev in wf.astream_run(
            question=question,
            collection_id="col_hr",
            requested_scope="auto",
        ):
            if ev.event_type == "done":
                answer = ev.answer
                cites = list(ev.citations)
                refused = ev.refusal_triggered

        assert refused is False
        assert "85C" in answer
        assert any(c.doc_id == "zqx_ops" for c in cites)
    finally:
        await repo.close()
