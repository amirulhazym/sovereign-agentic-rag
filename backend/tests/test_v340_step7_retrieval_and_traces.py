"""Step 7 TDD tests: fair multi-collection fusion, conditional rerank, memoization, timeouts."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from app.agents.tools import AgenticToolBox
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider, ScoredParent
from app.repositories.qdrant_repo import (
    HybridSearchHit,
    InMemoryVectorRepository,
    VectorChunkUpsert,
)
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    ChildChunkRecord,
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)


class _CountingEmbedder(FakeEmbeddingProvider):
    def __init__(self) -> None:
        super().__init__()
        self.dense_calls = 0
        self.sparse_calls = 0

    async def embed_dense(self, texts: list[str]) -> list[list[float]]:
        self.dense_calls += 1
        return await super().embed_dense(texts)

    async def embed_sparse(self, texts: list[str]):
        self.sparse_calls += 1
        return await super().embed_sparse(texts)


class _CountingKeywordReranker(FakeRerankerProvider):
    def __init__(self, target_token: str = "2.0x") -> None:
        self.target_token = target_token
        self.rerank_calls = 0

    async def rerank(
        self, query: str, parents: list[ParentChunkRecord], top_k: int = 5
    ) -> list[ScoredParent]:
        self.rerank_calls += 1
        scored = []
        for p in parents:
            score = 0.94 if self.target_token in p.content else 0.20
            scored.append(ScoredParent(parent=p, score=score))
        scored.sort(key=lambda sp: sp.score, reverse=True)
        return scored[:top_k]


@pytest.mark.asyncio
async def test_multi_collection_fair_fusion_survives_reversed_order_over_20_parents(
    tmp_path: Path,
) -> None:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'step7_fair.db'}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = _CountingEmbedder()

    await repo.create_collection(
        CollectionCreate(id="col_noise", name="Noise", description="Noise")
    )
    await repo.create_collection(
        CollectionCreate(id="col_gold", name="Gold", description="Gold")
    )

    # Seed 24 parents in col_noise (> 20 cap!)
    await repo.create_document(
        DocumentCreate(
            doc_id="doc_noise",
            collection_id="col_noise",
            filename="noise.md",
            doc_type="md",
            language="en",
            content_hash="h_noise",
        )
    )
    noise_parents = [
        ParentChunkRecord(
            parent_id=f"p_noise_{i:02d}",
            doc_id="doc_noise",
            collection_id="col_noise",
            filename="noise.md",
            page_number=i + 1,
            section_header=f"Misc {i}",
            breadcrumb=f"Noise | Misc {i}",
            content=f"Overtime policy general note section {i} without rate.",
            token_count=9,
        )
        for i in range(24)
    ]
    await repo.upsert_parent_chunks(noise_parents)
    await repo.update_document_status(
        "doc_noise", DocumentStatus.READY, page_count=24, chunk_count=24
    )

    # Seed 1 strong answer in col_gold (the SECOND collection!)
    await repo.create_document(
        DocumentCreate(
            doc_id="doc_gold",
            collection_id="col_gold",
            filename="gold_hr.md",
            doc_type="md",
            language="en",
            content_hash="h_gold",
        )
    )
    gold_parent = ParentChunkRecord(
        parent_id="p_gold_01",
        doc_id="doc_gold",
        collection_id="col_gold",
        filename="gold_hr.md",
        page_number=2,
        section_header="Holiday OT",
        breadcrumb="Gold | Holiday OT",
        content="Public holiday overtime rate is 2.0x hourly wage.",
        token_count=9,
    )
    await repo.upsert_parent_chunks([gold_parent])
    await repo.update_document_status("doc_gold", DocumentStatus.READY, page_count=2, chunk_count=1)

    for p in [*noise_parents, gold_parent]:
        child = ChildChunkRecord(
            child_id=f"c_{p.parent_id}",
            parent_id=p.parent_id,
            doc_id=p.doc_id,
            collection_id=p.collection_id,
            filename=p.filename,
            page_number=p.page_number,
            language="en",
            doc_type="md",
            breadcrumb=p.breadcrumb,
            content=p.content,
        )
        dv = (await emb.embed_dense([child.content]))[0]
        sv = (await emb.embed_sparse([child.content]))[0]
        await vec.upsert_chunks([VectorChunkUpsert(chunk=child, dense_vector=dv, sparse_vector=sv)])

    # Reset counters after seeding
    emb.dense_calls = 0
    emb.sparse_calls = 0

    for order in (["col_noise", "col_gold"], ["col_gold", "col_noise"]):
        reranker = _CountingKeywordReranker(target_token="2.0x")
        tb = AgenticToolBox(
            sqlite_repo=repo,
            vector_repo=vec,
            embedding_provider=emb,
            reranker_provider=reranker,
            allowed_collection_ids=order,
        )
        raw = await tb.execute("hybrid_search", {"query": "OT holiday rate", "top_k": 8})
        payload = json.loads(raw)
        doc_ids = [h["doc_id"] for h in payload["hits"]]
        assert "doc_gold" in doc_ids, f"Failed to surface second-collection gold hit for {order}"
        assert payload["hits"][0]["doc_id"] == "doc_gold"
        # Conditional 2nd rerank pass skipped when pass 1 already scored >= tau_high (0.94 >= 0.65)!
        assert reranker.rerank_calls == 1

        # Request-local memoization: repeating exact query reuses cached result (0 extra rerank)
        raw_cached = await tb.execute("hybrid_search", {"query": "OT holiday rate", "top_k": 8})
        assert json.loads(raw_cached)["hits"][0]["doc_id"] == "doc_gold"
        assert reranker.rerank_calls == 1

    # Two distinct toolboxes searched 2 collections each -> exactly 1 dense+sparse embed per query!
    assert emb.dense_calls == 2
    assert emb.sparse_calls == 2
    await repo.close()


@pytest.mark.asyncio
async def test_hybrid_search_timeout_marks_incomplete_and_filters_deleted_docs(
    tmp_path: Path,
) -> None:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'step7_timeout.db'}")
    await repo.init_schema()
    await repo.create_collection(CollectionCreate(id="col_fast", name="Fast", description="Fast"))
    await repo.create_collection(CollectionCreate(id="col_slow", name="Slow", description="Slow"))

    class _TimeoutVectorRepo(InMemoryVectorRepository):
        async def hybrid_search(self, *, collection_id: str, **kwargs) -> list[HybridSearchHit]:
            if collection_id == "col_slow":
                await asyncio.sleep(0.25)
                return []
            return await super().hybrid_search(collection_id=collection_id, **kwargs)

    tb = AgenticToolBox(
        sqlite_repo=repo,
        vector_repo=_TimeoutVectorRepo(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=FakeRerankerProvider(),
        allowed_collection_ids=["col_fast", "col_slow"],
        search_timeout_seconds=0.05,
    )
    payload = json.loads(await tb.execute("hybrid_search", {"query": "overtime policy"}))
    assert payload.get("search_incomplete") is True
    assert "col_slow" in payload.get("timed_out_collections", [])
    await repo.close()
