"""R4 F01 regression tests: bounded natural social dialogue with zero inference/probe/quota."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from app.agents.conversation_router import (
    AccessibleCollectionSummary,
    RuntimeCapabilities,
    build_deterministic_reply,
    decide_conversation_action,
)
from app.core.config import Settings
from app.main import create_app
from app.providers.base import ChatMessage, StreamChunk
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


def _caps() -> RuntimeCapabilities:
    return RuntimeCapabilities(
        app_version="3.3.0-rc1",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        can_upload_documents=False,
        can_manage_kb=False,
        studio_requires_auth=True,
        studio_authorized=False,
        server_local_configured=False,
        server_cloud_configured=True,
        default_inference_mode="CLOUD_API",
        accessible_collections=[
            AccessibleCollectionSummary(id="hr_col", name="HR Policies", document_count=1),
        ],
    )


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        name = ""
        data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data = line.removeprefix("data:").strip()
        if name and data:
            out.append((name, json.loads(data)))
    return out


class _SpyLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def ping(self) -> bool:
        return True

    async def generate_structured(self, messages: Any, schema: Any) -> Any:
        raise NotImplementedError

    async def stream_answer(self, messages: list[ChatMessage], **kwargs: Any):
        self.calls += 1
        yield StreamChunk(delta="OT rate is 1.5x [1].")
        yield StreamChunk(delta="", is_final=True, prompt_tokens=100, completion_tokens=10)


class _SpyEmbedder(FakeEmbeddingProvider):
    def __init__(self) -> None:
        super().__init__()
        self.dense_calls = 0

    async def embed_dense(self, texts: list[str]):
        self.dense_calls += 1
        return await super().embed_dense(texts)


class _SpyReranker(FakeRerankerProvider):
    def __init__(self) -> None:
        self.calls = 0

    async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
        self.calls += 1
        return [ScoredParent(parent=p, score=0.91) for p in parents[:top_k]]


@pytest.mark.parametrize(
    ("query", "expected_action"),
    [
        ("Hi Rara, apa khabar hari ni?", "social"),
        ("Apa khabar hari ni?", "social"),
        ("Hai Rara, apa khabar hari ini?", "social"),
        ("How are you doing today?", "social"),
        ("How're you doing today, Rara??", "social"),
        ("Salam perkenalan, aku Amirul", "social"),
        ("Hi, good afternoon...", "social"),
        ("Oh okay, takpe. Thanks Rara.", "social"),
        ("Assalamualaikum", "social"),
        ("Hai   rara ,   apa khabar harini?!", "social"),
        ("Apa khabar, boleh jelaskan polisi OT?", "retrieve"),
        ("Apa fungsi kamu sebenarnya?", "product_help"),
        ("Who are you and what is the dress code?", "mixed"),
    ],
)
def test_f01_social_and_counterexamples(query: str, expected_action: str) -> None:
    dec = decide_conversation_action(query)
    assert dec.action == expected_action, f"{query!r} -> {dec}"
    if expected_action == "social":
        assert dec.needs_evidence is False
        assert dec.needs_workspace_probe is False
        reply1 = build_deterministic_reply(dec, _caps())
        reply2 = build_deterministic_reply(dec, _caps())
        assert reply1.strip()
        assert reply1 == reply2  # stable on replay
    if expected_action == "mixed":
        assert "dress code" in dec.factual_subquery.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("rag_mode", ["fast", "agentic"])
async def test_f01_social_zero_probe_embed_rerank_llm_quota_both_modes(
    tmp_path: Path, rag_mode: str
) -> None:
    db_path = tmp_path / f"f01_{rag_mode}.db"
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = _SpyEmbedder()
    rr = _SpyReranker()
    llm = _SpyLLM()
    await repo.create_collection(
        CollectionCreate(id="hr_col", name="HR Policies", description="OT", is_seeded=True)
    )
    await repo.create_document(
        DocumentCreate(
            doc_id="hr_ot",
            collection_id="hr_col",
            filename="ot.md",
            doc_type="md",
            language="en",
            content_hash=f"h_{rag_mode}",
        )
    )
    p = ParentChunkRecord(
        parent_id="p1",
        doc_id="hr_ot",
        collection_id="hr_col",
        filename="ot.md",
        page_number=1,
        section_header="OT",
        breadcrumb="OT | p1",
        content="Overtime rate is 1.5x.",
        token_count=6,
    )
    await repo.upsert_parent_chunks([p])
    await repo.update_document_status("hr_ot", DocumentStatus.READY, page_count=1, chunk_count=1)
    dv = (await emb.embed_dense([p.content]))[0]
    sv = (await emb.embed_sparse([p.content]))[0]
    await vec.upsert_chunks(
        [
            VectorChunkUpsert(
                chunk=ChildChunkRecord(
                    child_id="c1",
                    parent_id="p1",
                    doc_id="hr_ot",
                    collection_id="hr_col",
                    filename="ot.md",
                    page_number=1,
                    language="en",
                    doc_type="md",
                    breadcrumb="OT",
                    content=p.content,
                ),
                dense_vector=dv,
                sparse_vector=sv,
            )
        ]
    )
    emb.dense_calls = 0

    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="123456",
        studio_session_secret="secret-for-v330-r4-f01-0123456789",
        default_inference_mode="CLOUD_API",
        server_local_llm_enabled=False,
    )
    app = create_app(
        settings,
        sqlite_repo=repo,
        vector_repo=vec,
        embedding_provider=emb,
        reranker_provider=rr,
        llm_providers={"CLOUD_API": llm},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            q_before = (await client.get("/api/v1/providers/quota")).json()
            for q in (
                "Hi Rara, apa khabar hari ni?",
                "Apa khabar hari ni?",
                "How are you doing today?",
            ):
                res = await client.post(
                    "/api/v1/chat/stream",
                    json={"collection_id": "auto", "rag_mode": rag_mode, "question": q},
                )
                assert res.status_code == 200
                ev = _parse_sse(res.text)
                done = next(p_ev for n, p_ev in ev if n == "done")
                txt = "".join(p_ev["delta"] for n, p_ev in ev if n == "token")
                assert done["conversation_action"] == "social"
                assert done["telemetry"]["workspace_probe_ms"] is None
                assert done["telemetry"]["provider_call_count"] == 0
                assert done["telemetry"]["input_tokens"] == 0
                assert done["telemetry"]["quota_consumed"] is False
                assert "clarify" not in txt.lower()
            q_after = (await client.get("/api/v1/providers/quota")).json()
            assert q_after == q_before
            assert emb.dense_calls == 0
            assert rr.calls == 0
            assert llm.calls == 0
