"""R4 F02 regression matrix: mixed-intent decomposition in both orders (EN/BM, Fast/Agentic)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from app.agents.conversation_router import decide_conversation_action
from app.core.config import Settings
from app.main import create_app
from app.providers.base import ChatMessage, StreamChunk, ToolCallChunk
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
        self.prompts: list[str] = []

    async def ping(self) -> bool:
        return True

    async def generate_structured(self, messages: Any, schema: Any) -> Any:
        from pydantic import BaseModel

        assert issubclass(schema, BaseModel)
        fields = schema.model_fields
        if "decision" in fields:
            return schema(decision="relevant", reason="ok")
        if "rewritten_queries" in fields:
            return schema(rewritten_queries=["overtime policy"])
        if "route" in fields:
            return schema(route="single_collection")
        raise AssertionError(f"Unexpected schema {schema}")

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ):
        joined = "\n".join(m.content for m in messages)
        self.prompts.append(joined)
        if tools and not any(m.role == "tool" for m in messages):
            yield StreamChunk(
                delta="",
                tool_calls=[
                    ToolCallChunk(
                        id="tc1",
                        name="hybrid_search",
                        arguments_json='{"query":"overtime policy"}',
                    )
                ],
            )
            yield StreamChunk(
                delta="",
                is_final=True,
                prompt_tokens=80,
                completion_tokens=20,
                usage_reported=True,
            )
            return
        tok = "Overtime rate is 1.5x [S1]." if tools is None and "tool" in joined.lower() else (
            "Overtime rate is 1.5x [1]."
        )
        yield StreamChunk(delta=tok)
        yield StreamChunk(
            delta="",
            is_final=True,
            prompt_tokens=100,
            completion_tokens=20,
            usage_reported=True,
        )


@pytest.mark.parametrize(
    ("query", "expected_action", "must_include", "must_exclude"),
    [
        (
            "What's the capital of Japan and what is our overtime policy?",
            "mixed",
            ["overtime policy"],
            ["japan", "capital"],
        ),
        (
            "Write a Python function to calculate recovery time and explain the RTO policy",
            "mixed",
            ["rto policy"],
            ["python"],
        ),
        (
            "Tulis kod Python dan terangkan polisi OT",
            "mixed",
            ["polisi ot"],
            ["python"],
        ),
        (
            "Berapakah kadar OT dan apa ibu negara Jepun?",
            "mixed",
            ["kadar ot"],
            ["jepun", "ibu negara"],
        ),
        (
            "Explain the OT rules and write a Python calculator.",
            "mixed",
            ["ot rules"],
            ["python", "calculator"],
        ),
        (
            "Explain RPO and RTO",
            "retrieve",
            ["rpo", "rto"],
            [],
        ),
        (
            "What is the policy for email and code review?",
            "retrieve",
            ["email", "code review"],
            [],
        ),
        (
            "Explain OT, write a birthday wish, and explain the leave policy.",
            "mixed",
            ["explain ot", "leave policy"],
            ["birthday"],
        ),
        ("What's the capital of Japan?", "out_of_scope", [], []),
        ("Write a birthday wish for my HR manager", "out_of_scope", [], []),
        ("Write a Python function to calculate recovery time", "out_of_scope", [], []),
        (
            "Aku sebenarnya tengah nervous sebab ada interview AI engineer. "
            "Kau rasa macam mana aku nak explain projek RAG ni?",
            "out_of_scope",
            [],
            [],
        ),
        (
            "Aku baru balik kerja, penat gila hari ni. "
            "By the way, kau boleh bantu aku tulis email tak?",
            "out_of_scope",
            [],
            [],
        ),
    ],
)
def test_f02_mixed_and_oos_matrix(
    query: str,
    expected_action: str,
    must_include: list[str],
    must_exclude: list[str],
) -> None:
    d = decide_conversation_action(query)
    assert d.action == expected_action, f"{query!r} -> {d}"
    subq_l = d.factual_subquery.lower()
    if expected_action == "mixed":
        assert d.partial_oos_refusal is True
        assert d.supported_spans
        assert d.blocked_oos_categories
    if expected_action == "out_of_scope":
        assert d.needs_evidence is False
        assert d.needs_workspace_probe is False
        assert d.factual_subquery == ""
    for inc in must_include:
        assert inc in subq_l, f"Expected {inc!r} in {d.factual_subquery!r}"
    for exc in must_exclude:
        assert exc not in subq_l, f"Unexpected {exc!r} leaked into {d.factual_subquery!r}"


@pytest.mark.asyncio
@pytest.mark.parametrize("rag_mode", ["fast", "agentic"])
async def test_f02_excluded_span_never_reaches_llm_or_retrieval(
    tmp_path: Path, rag_mode: str
) -> None:
    db_path = tmp_path / f"f02_{rag_mode}.db"
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider()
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

    class _RR(FakeRerankerProvider):
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            return [ScoredParent(parent=p, score=0.92) for p in parents[:top_k]]

    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="123456",
        studio_session_secret="secret-for-v330-r4-f02-0123456789",
        default_inference_mode="CLOUD_API",
        server_local_llm_enabled=False,
    )
    app = create_app(
        settings,
        sqlite_repo=repo,
        vector_repo=vec,
        embedding_provider=emb,
        reranker_provider=_RR(),
        llm_providers={"CLOUD_API": llm},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="https://test") as client:
            res = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "hr_col",
                    "rag_mode": rag_mode,
                    "question": "What's the capital of Japan and what is our overtime policy?",
                },
            )
            ev = _parse_sse(res.text)
            done = next(p_ev for n, p_ev in ev if n == "done")
            assert done["conversation_action"] == "mixed"
            assert any(
                s["type"] == "partial_refusal" and not s["citations"] for s in done["segments"]
            )
            for prompt in llm.prompts:
                assert "japan" not in prompt.lower()
                assert "capital" not in prompt.lower()
            llm.prompts.clear()
            follow = await client.post(
                "/api/v1/chat/stream",
                json={
                    "session_id": done["session_id"], "collection_id": "hr_col",
                    "rag_mode": rag_mode, "question": "Explain our overtime policy in detail.",
                },
            )
            assert follow.status_code == 200
            assert llm.prompts
            assert "japan" not in " ".join(llm.prompts).lower()
            # Mandatory refusal emits 0 LLM calls
            llm.prompts.clear()
            r_oos = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "hr_col",
                    "rag_mode": rag_mode,
                    "question": (
                        "Aku baru balik kerja, penat gila hari ni. "
                        "By the way, kau boleh bantu aku tulis email tak?"
                    ),
                },
            )
            done_oos = next(p_ev for n, p_ev in _parse_sse(r_oos.text) if n == "done")
            assert done_oos["conversation_action"] == "out_of_scope"
            assert len(llm.prompts) == 0


@pytest.mark.parametrize("question", [
    "What is our overtime policy and can you write me a birthday wish?",
    "Could you please draft a birthday message and then explain our overtime policy?",
    "Jelaskan polisi overtime dan boleh awak tuliskan ucapan hari jadi?",
])
def test_polite_mixed_request(question: str) -> None:
    decision = decide_conversation_action(question)
    assert decision.action == "mixed"
    assert "overtime" in decision.factual_subquery.lower()
    assert "birthday" not in decision.factual_subquery
    assert "ucapan" not in decision.factual_subquery


@pytest.mark.parametrize("query", [
    "hai. introduce sikit pasal kau", "Rara, boleh cerita sikit tentang diri awak?",
    "Boleh tak perkenalkan diri anda?", "intro diri kau sikit", "Can you introduce yourself?",
])
def test_intro_is_local_with_or_without_history(query: str) -> None:
    for prior in (False, True):
        d = decide_conversation_action(query, has_prior_grounded_answer=prior)
        assert d.action == "identity" and not d.needs_workspace_probe and not d.needs_evidence


def test_intro_does_not_swallow_document_or_unrelated_requests() -> None:
    d = decide_conversation_action("Introduce sikit pasal kau dan jelaskan polisi OT")
    assert d.action == "mixed" and "polisi OT" in d.factual_subquery
    assert decide_conversation_action("Ceritakan tentang polisi OT").needs_evidence
    assert decide_conversation_action("Intro diri kau dan tulis puisi").action == "out_of_scope"
