"""TDD regression suite for Agentic RAG v3.2.2 conversational reliability, routing, and demo UX.

Uses explicit spies on embedding, vector search, reranking, LLM generation, and rate-limit
charging so assertions prove work and charges were actually skipped or executed as required.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from app.agents.nodes import classify_query_intent
from app.core.config import Settings
from app.main import create_app
from app.providers.base import ChatMessage, FakeLLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider, ScoredParent
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import CollectionCreate, DocumentCreate, ParentChunkRecord


class SpyEmbeddingProvider(FakeEmbeddingProvider):
    """Records dense and sparse embedding calls."""

    def __init__(self) -> None:
        super().__init__()
        self.dense_calls: list[list[str]] = []
        self.sparse_calls: list[list[str]] = []

    async def embed_dense(self, texts: list[str]) -> list[list[float]]:
        self.dense_calls.append(list(texts))
        return await super().embed_dense(texts)

    async def embed_sparse(self, texts: list[str]):
        self.sparse_calls.append(list(texts))
        return await super().embed_sparse(texts)


class SpyVectorRepository(InMemoryVectorRepository):
    """Records hybrid_search invocations and scopes."""

    def __init__(self) -> None:
        super().__init__()
        self.search_calls: list[dict[str, Any]] = []

    async def hybrid_search(self, **kwargs: Any):
        self.search_calls.append(
            {
                "collection_id": kwargs.get("collection_id"),
                "top_k": kwargs.get("top_k"),
            }
        )
        return await super().hybrid_search(**kwargs)


class SpyRerankerProvider(FakeRerankerProvider):
    """Records rerank queries and returns deterministic scores."""

    def __init__(self, fixed_score: float = 0.85) -> None:
        super().__init__()
        self.fixed_score = fixed_score
        self.rerank_calls: list[tuple[str, int]] = []

    async def rerank(
        self, query: str, parents: list[ParentChunkRecord], top_k: int = 5
    ) -> list[ScoredParent]:
        self.rerank_calls.append((query, len(parents)))
        scored = [ScoredParent(parent=p, score=self.fixed_score) for p in parents]
        return scored[:top_k]


class SpyLLMProvider(FakeLLMProvider):
    """Records structured and streaming calls."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.structured_call_count = 0
        self.stream_call_count = 0

    async def generate_structured(self, messages: list[ChatMessage], schema: Any) -> Any:
        self.structured_call_count += 1
        return await super().generate_structured(messages, schema)

    async def stream_answer(self, messages: list[ChatMessage], *, tools: Any = None):
        self.stream_call_count += 1
        async for chunk in super().stream_answer(messages, tools=tools):
            yield chunk


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    event_name = ""
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            event_name = line.removeprefix("event:").strip()
        elif line.startswith("data:") and event_name:
            payload = json.loads(line.removeprefix("data:").strip())
            events.append((event_name, payload))
            event_name = ""
    return events


async def _seed_minimal_workspace(
    sqlite_repo: SQLiteRepository,
    vector_repo: SpyVectorRepository,
    embedder: SpyEmbeddingProvider,
) -> None:
    await sqlite_repo.create_collection(
        CollectionCreate(
            id="it_infra_sops",
            name="IT Infrastructure SOPs",
            description="Disaster Recovery RPO RTO and NVMe SOPs",
            is_seeded=True,
        )
    )
    await sqlite_repo.create_collection(
        CollectionCreate(
            id="malaysian_enterprise_policy",
            name="HR & Enterprise Policies",
            description="Malaysian HR overtime leave claims and PDPA policy",
            is_seeded=True,
        )
    )
    it_doc = await sqlite_repo.create_document(
        DocumentCreate(
            doc_id="dr_runbook",
            collection_id="it_infra_sops",
            filename="disaster_recovery_failover_runbook.md",
            doc_type="md",
            language="en",
            content_hash="hash_dr_1",
            page_count=2,
        )
    )
    hr_doc = await sqlite_repo.create_document(
        DocumentCreate(
            doc_id="hr_policy_my",
            collection_id="malaysian_enterprise_policy",
            filename="hr_employment_and_overtime_policy_my.md",
            doc_type="md",
            language="mixed",
            content_hash="hash_hr_1",
            page_count=3,
        )
    )
    dr_parent = ParentChunkRecord(
        parent_id="dr_p1",
        doc_id=it_doc.doc_id,
        collection_id="it_infra_sops",
        filename=it_doc.filename,
        page_number=1,
        section_header="Tiered RPO and RTO Service Level Matrix",
        breadcrumb="[disaster_recovery_failover_runbook.md | Page 1 > Tiered RPO and RTO]",
        content=(
            "Tier-1 Critical: RPO <= 5 minutes, RTO <= 15 minutes.\n"
            "Tier-2 Standard: RPO 24 hours, RTO 4 hours.\n"
            "Tier-3 Cold Archive: RPO 7 days, RTO 24 hours."
        ),
        token_count=45,
    )
    hr_parent = ParentChunkRecord(
        parent_id="hr_p2",
        doc_id=hr_doc.doc_id,
        collection_id="malaysian_enterprise_policy",
        filename=hr_doc.filename,
        page_number=2,
        section_header="Klausa 4.2 Overtime OT",
        breadcrumb="[hr_employment_and_overtime_policy_my.md | Page 2 > Overtime]",
        content=(
            "Weekday overtime is paid at 1.5x hourly rate. Rest day and Public Holiday "
            "overtime is paid at 2.0x hourly rate or replacement leave."
        ),
        token_count=35,
    )
    from app.repositories.qdrant_repo import VectorChunkUpsert
    from app.schemas.workspace import ChildChunkRecord, DocumentStatus

    await sqlite_repo.upsert_parent_chunks([dr_parent, hr_parent])
    await sqlite_repo.update_document_status(
        it_doc.doc_id, DocumentStatus.READY, page_count=2, chunk_count=1
    )
    await sqlite_repo.update_document_status(
        hr_doc.doc_id, DocumentStatus.READY, page_count=3, chunk_count=1
    )
    # Seed vector chunks without polluting spy counters
    for p in (dr_parent, hr_parent):
        d = (await FakeEmbeddingProvider().embed_dense([p.content]))[0]
        s = (await FakeEmbeddingProvider().embed_sparse([p.content]))[0]
        await vector_repo.upsert_chunks(
            [
                VectorChunkUpsert(
                    chunk=ChildChunkRecord(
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
                    ),
                    dense_vector=d,
                    sparse_vector=s,
                )
            ]
        )


PAIRED_SHORT_PROMPTS = [
    ("What is overtime?", "Hi, What is overtime?"),
    ("What is DR?", "Hi, What is DR?"),
    ("What is RTO?", "Hi, What is RTO?"),
    ("How do I claim travel?", "Hi, How do I claim travel?"),
    ("What is the retention period?", "Hi, What is the retention period?"),
    ("Berapa kadar OT?", "Hi, Berapa kadar OT?"),
    ("Boleh claim parking?", "Hi, Boleh claim parking?"),
    ("What is SOCSO?", "Hi, What is SOCSO?"),
    ("What is backup retention?", "Hi, What is backup retention?"),
    ("What is the leave entitlement?", "Hi, What is the leave entitlement?"),
    ("What is the holiday rate?", "Hi, What is the holiday rate?"),
    ("How to request leave?", "Hi, How to request leave?"),
]


@pytest.mark.parametrize(("plain", "with_hi"), PAIRED_SHORT_PROMPTS)
def test_paired_short_prompts_preserve_factual_intent_after_greeting_prefix(
    plain: str, with_hi: str
) -> None:
    """Adding a greeting wrapper like 'Hi, ' must never flip a factual question to 'direct'."""
    plain_route, _ = classify_query_intent(plain)
    hi_route, _ = classify_query_intent(with_hi)
    assert plain_route != "direct"
    assert hi_route != "direct", f"'{with_hi}' wrongly routed to direct instead of factual"
    assert hi_route == plain_route


def test_whole_word_matching_prevents_ot_matching_bot() -> None:
    """'Hello bot' must be classified as direct social greeting, not triggered by 'ot' in 'bot'."""
    route, _ = classify_query_intent("Hello bot")
    assert route == "direct"


@pytest.mark.asyncio
@pytest.mark.parametrize("rag_mode", ["fast", "agentic"])
@pytest.mark.parametrize(
    "prompt",
    [
        "Hi, can you tell me about you, and what can you do?",
        "What can you do?",
        "Hi, what can you do?",
        "Apa yang awak boleh buat?",
        "Hello bot",
        "Who are you?",
        "Terima kasih",
        "hai. introduce sikit pasal kau",
    ],
)
async def test_social_identity_and_help_skip_model_search_and_charge_in_both_modes(
    tmp_path: Path, rag_mode: str, prompt: str
) -> None:
    """R001-R007: Both modes answer deterministically with 0 LLM/search calls and 0 USD charge."""
    db_path = tmp_path / f"social_{rag_mode}.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await sqlite_repo.init_schema()
    embedder = SpyEmbeddingProvider()
    vector_repo = SpyVectorRepository()
    reranker = SpyRerankerProvider()
    llm = SpyLLMProvider(prompt_tokens=500, completion_tokens=50)
    await _seed_minimal_workspace(sqlite_repo, vector_repo, embedder)

    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="998877",
        studio_session_secret="secret-for-v322-tests-0123456789abcdef",
        default_inference_mode="CLOUD_API",
        server_local_llm_enabled=False,
    )
    app = create_app(
        settings,
        sqlite_repo=sqlite_repo,
        vector_repo=vector_repo,
        embedding_provider=embedder,
        reranker_provider=reranker,
        llm_providers={"CLOUD_API": llm},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "auto",
                    "question": prompt,
                    "inference_mode": "CLOUD_API",
                    "rag_mode": rag_mode,
                },
            )
            assert resp.status_code == 200
            events = _parse_sse(resp.text)
            tokens = "".join(p["delta"] for name, p in events if name == "token")
            done = [p for name, p in events if name == "done"]
            cites = [p for name, p in events if name == "citations"]
            nodes = [p for name, p in events if name == "node_status"]

            assert tokens.strip()
            assert len(done) == 1
            assert done[0]["refusal_triggered"] is False
            assert cites and cites[-1]["sources"] == []
            if prompt == "hai. introduce sikit pasal kau":
                assert done[0]["conversation_action"] == "identity"
                assert "Saya" in tokens and "Rara" in tokens and len(tokens) < 240
            # Zero model calls, zero embeddings, zero vector searches, zero reranks, zero spend!
            assert llm.stream_call_count == 0
            assert llm.structured_call_count == 0
            assert len(embedder.dense_calls) == 0
            assert len(vector_repo.search_calls) == 0
            assert len(reranker.rerank_calls) == 0
            assert await app.state.rate_limiter.ainspect_global_daily_spend_usd() == 0.0
            # No fake search steps
            assert not any(
                n["node"] in {"HybridRetriever", "CrossEncoderReranker", "AgentPlanner"}
                for n in nodes
            )
            # Public read-only demo must NOT advise visitors to upload files
            assert "please upload" not in tokens.lower()
            assert "muat naik dokumen" not in tokens.lower()


@pytest.mark.asyncio
async def test_empty_workspace_identity_and_capabilities_endpoint(tmp_path: Path) -> None:
    """R032 & Capabilities: empty workspace answers 'Who are you?' without 404 or fake DB rows."""
    db_path = tmp_path / "empty_ws.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await sqlite_repo.init_schema()
    llm = SpyLLMProvider()

    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="998877",
        studio_session_secret="secret-for-v322-tests-0123456789abcdef",
        default_inference_mode="CLOUD_API",
        server_local_llm_enabled=False,
    )
    app = create_app(
        settings,
        sqlite_repo=sqlite_repo,
        vector_repo=SpyVectorRepository(),
        embedding_provider=SpyEmbeddingProvider(),
        reranker_provider=SpyRerankerProvider(),
        llm_providers={"CLOUD_API": llm},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            cap_resp = await client.get("/api/v1/capabilities")
            assert cap_resp.status_code == 200
            caps = cap_resp.json()
            assert caps["app_version"] == "3.4.1"
            assert caps["public_demo_mode"] is True
            assert caps["can_upload_documents"] is False
            assert caps["server_local_configured"] is False
            assert "998877" not in cap_resp.text
            assert "secret-for-v322" not in cap_resp.text

            resp = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "auto",
                    "question": "Who are you?",
                    "inference_mode": "CLOUD_API",
                    "rag_mode": "fast",
                },
            )
            assert resp.status_code == 200
            assert llm.stream_call_count == 0
            # Never fabricate a collection in SQLite
            assert await sqlite_repo.list_collections() == []


@pytest.mark.asyncio
async def test_metadata_query_reads_authorized_docs_without_vector_search(tmp_path: Path) -> None:
    """R035: 'What documents are available?' lists authorized docs with 0 vector & 0 LLM calls."""
    db_path = tmp_path / "metadata_q.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await sqlite_repo.init_schema()
    embedder = SpyEmbeddingProvider()
    vector_repo = SpyVectorRepository()
    llm = SpyLLMProvider()
    await _seed_minimal_workspace(sqlite_repo, vector_repo, embedder)

    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="998877",
        studio_session_secret="secret-for-v322-tests-0123456789abcdef",
        default_inference_mode="CLOUD_API",
    )
    app = create_app(
        settings,
        sqlite_repo=sqlite_repo,
        vector_repo=vector_repo,
        embedding_provider=embedder,
        reranker_provider=SpyRerankerProvider(),
        llm_providers={"CLOUD_API": llm},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "auto",
                    "question": "What documents are available?",
                    "inference_mode": "CLOUD_API",
                    "rag_mode": "fast",
                },
            )
            assert resp.status_code == 200
            events = _parse_sse(resp.text)
            text = "".join(p["delta"] for name, p in events if name == "token")
            assert "disaster_recovery_failover_runbook.md" in text
            assert "hr_employment_and_overtime_policy_my.md" in text
            assert len(vector_repo.search_calls) == 0
            assert llm.stream_call_count == 0


@pytest.mark.asyncio
async def test_abuse_limit_returns_distinct_code_without_byok_suggestion(tmp_path: Path) -> None:
    """R049: Exhausted abuse limit blocks even 'Hi' and never suggests BYOK."""
    db_path = tmp_path / "abuse_429.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await sqlite_repo.init_schema()
    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="998877",
        studio_session_secret="secret-for-v322-tests-0123456789abcdef",
        default_inference_mode="CLOUD_API",
        abuse_rate_limit_per_hour=1,
    )
    app = create_app(
        settings,
        sqlite_repo=sqlite_repo,
        vector_repo=SpyVectorRepository(),
        embedding_provider=SpyEmbeddingProvider(),
        reranker_provider=SpyRerankerProvider(),
        llm_providers={"CLOUD_API": SpyLLMProvider()},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r1 = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "Hi", "inference_mode": "CLOUD_API"},
            )
            assert r1.status_code == 200
            r2 = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "Hi", "inference_mode": "CLOUD_API"},
            )
            assert r2.status_code == 429
            body = r2.json()
            assert body["error"]["code"] == "ABUSE_RATE_LIMIT_EXCEEDED"
            assert body["error"]["detail"]["byok_bypassable"] is False
            assert "byok" not in body["error"]["message"].lower()


@pytest.mark.asyncio
async def test_upload_qwen_mixed_ambiguity_scope_and_quota_scenarios(tmp_path: Path) -> None:
    """Covers R033, R034, R036, R037, R042, R043, R044, R045, R047, R048 end-to-end."""
    db_path = tmp_path / "full_scenarios.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await sqlite_repo.init_schema()
    embedder = SpyEmbeddingProvider()
    vector_repo = SpyVectorRepository()
    reranker = SpyRerankerProvider(fixed_score=0.85)
    from app.agents.state import RewriterOutput

    llm = SpyLLMProvider(
        structured_responses=[
            RewriterOutput(queries=["public holiday overtime rate"], reasoning="retry 1"),
            RewriterOutput(queries=["kadar kerja lebih masa kelepasan am"], reasoning="retry 2"),
        ],
        stream_tokens=["Weekday OT is 1.5x and Public Holiday OT is 2.0x [1]."],
        prompt_tokens=600,
        completion_tokens=30,
    )
    await _seed_minimal_workspace(sqlite_repo, vector_repo, embedder)

    pub_settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="998877",
        studio_session_secret="secret-for-v322-tests-0123456789abcdef",
        default_inference_mode="CLOUD_API",
        server_local_llm_enabled=False,
        rate_limit_queries_per_hour=2,
        rate_limit_queries_per_day=5,
        abuse_rate_limit_per_hour=50,
    )
    app = create_app(
        pub_settings,
        sqlite_repo=sqlite_repo,
        vector_repo=vector_repo,
        embedding_provider=embedder,
        reranker_provider=reranker,
        llm_providers={"CLOUD_API": llm},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # R033: Public read-only upload question -> explains read-only, 0 LLM calls
            r033 = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "Can I upload files?"},
            )
            assert r033.status_code == 200
            t033 = "".join(p["delta"] for n, p in _parse_sse(r033.text) if n == "token")
            assert "read-only" in t033.lower()
            assert llm.stream_call_count == 0

            # R036: Option B public Qwen availability -> accurate no-local message, 0 LLM calls
            r036 = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "Are you running Qwen here?"},
            )
            assert r036.status_code == 200
            t036 = "".join(p["delta"] for n, p in _parse_sse(r036.text) if n == "token")
            assert "not hosted" in t036.lower()
            assert llm.stream_call_count == 0

            # R044: Ambiguous claim without context -> clarifies expense category, 0 LLM calls
            r044 = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "How much can I claim?"},
            )
            assert r044.status_code == 200
            t044 = "".join(p["delta"] for n, p in _parse_sse(r044.text) if n == "token")
            assert "which type of claim" in t044.lower()
            assert llm.stream_call_count == 0

            # R045: Out-of-scope weather -> v3.3.0 standard refusal template, 0 LLM/search calls
            r045 = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "What is the weather today?"},
            )
            assert r045.status_code == 200
            t045 = "".join(p["delta"] for n, p in _parse_sse(r045.text) if n == "token")
            assert "outside my scope" in t045.lower()
            assert llm.stream_call_count == 0
            assert len(vector_repo.search_calls) == 0

            # R042: Greeting only -> followed by "Explain that" -> asks clarification, 0 LLM calls
            r_hi = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "Hi"},
            )
            assert r_hi.status_code == 200
            v_token = r_hi.headers["X-Visitor-Token"]
            hi_done = [p for n, p in _parse_sse(r_hi.text) if n == "done"][0]
            r042 = await client.post(
                "/api/v1/chat/stream",
                headers={"X-Visitor-Token": v_token},
                json={
                    "collection_id": "auto",
                    "session_id": hi_done["session_id"],
                    "question": "Explain that",
                },
            )
            assert r042.status_code == 200
            t042 = "".join(p["delta"] for n, p in _parse_sse(r042.text) if n == "token")
            assert "no prior grounded" in t042.lower()
            assert llm.stream_call_count == 0

            # R037: Mixed prompt -> intro + grounded factual retrieval with citations!
            r037 = await client.post(
                "/api/v1/chat/stream",
                headers={"X-Visitor-Token": v_token},
                json={
                    "collection_id": "malaysian_enterprise_policy",
                    "question": "Hi, who are you and what is the OT rate?",
                },
            )
            assert r037.status_code == 200
            ev037 = _parse_sse(r037.text)
            t037 = "".join(p["delta"] for n, p in ev037 if n == "token")
            c037 = [p for n, p in ev037 if n == "citations"][-1]["sources"]
            d037 = [p for n, p in ev037 if n == "done"][0]
            assert "Rara" in t037
            assert "Agentic RAG" in t037
            assert "1.5x" in t037
            assert len(c037) >= 1
            assert d037["conversation_action"] == "mixed"
            assert llm.stream_call_count == 1

            # R047: Visitor B attempts Visitor A's session -> 403, 0 extra LLM calls!
            r047 = await client.post(
                "/api/v1/chat/stream",
                headers={"X-Visitor-Token": "invalid-or-other-visitor"},
                json={
                    "collection_id": "auto",
                    "session_id": d037["session_id"],
                    "question": "Continue this chat",
                },
            )
            # Invalid token mints new visitor B -> rejected with 403 SESSION_ACCESS_DENIED
            assert r047.status_code == 403
            assert llm.stream_call_count == 1

            # R043: Explicit IT scope + HR question -> stays strictly inside it_infra_sops,
            # low rerank -> read-only refusal with ZERO upload CTA!
            reranker.fixed_score = 0.05
            vector_repo.search_calls.clear()
            r043 = await client.post(
                "/api/v1/chat/stream",
                headers={"X-Visitor-Token": v_token},
                json={
                    "collection_id": "it_infra_sops",
                    "question": "What is the public holiday OT rate?",
                },
            )
            assert r043.status_code == 200
            ev043 = _parse_sse(r043.text)
            t043 = "".join(p["delta"] for n, p in ev043 if n == "token")
            d043 = [p for n, p in ev043 if n == "done"][0]
            assert d043["refusal_triggered"] is True
            assert d043["refusal_reason"] in {"low_confidence", "no_evidence"}
            assert all(sc["collection_id"] == "it_infra_sops" for sc in vector_repo.search_calls)
            assert "upload" not in t043.lower()

            # R048: Hosted hourly quota now exhausted (2 hosted factual turns used: R037 + R043)
            # -> 429 RATE_LIMIT_EXCEEDED with byok_bypassable=True, 0 extra model calls!
            prev_llm_calls = llm.stream_call_count
            r048 = await client.post(
                "/api/v1/chat/stream",
                headers={"X-Visitor-Token": v_token},
                json={
                    "collection_id": "it_infra_sops",
                    "question": "What is the Tier-1 RPO?",
                },
            )
            assert r048.status_code == 429
            b048 = r048.json()
            assert b048["error"]["code"] == "RATE_LIMIT_EXCEEDED"
            assert b048["error"]["detail"]["byok_bypassable"] is True
            assert llm.stream_call_count == prev_llm_calls


@pytest.mark.asyncio
async def test_dr_query_expansion_and_reranker_rewritten_query_scoring(tmp_path: Path) -> None:
    """Verify DR abbreviation expansion feeds both hybrid retrieval and cross-encoder reranker."""
    from app.agents.retrieval_query import expand_retrieval_query

    expanded = expand_retrieval_query("What is the DR failover target?")
    assert "Disaster Recovery" in expanded
    assert "RPO" in expanded and "RTO" in expanded
    # Unchanged when no expansion applies (suppresses duplicate scoring work)
    assert expand_retrieval_query("What is the weather?") == "What is the weather?"

    db_path = tmp_path / "dr_rerank.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await sqlite_repo.init_schema()
    embedder = SpyEmbeddingProvider()
    vector_repo = SpyVectorRepository()
    await _seed_minimal_workspace(sqlite_repo, vector_repo, embedder)

    class AcronymSensitiveReranker(FakeRerankerProvider):
        """Mimics real bge-reranker-v2-m3: low on bare 'DR', high when expanded."""

        def __init__(self) -> None:
            super().__init__()
            self.queries_seen: list[str] = []

        async def rerank(
            self, query: str, parents: list[ParentChunkRecord], top_k: int = 5
        ) -> list[ScoredParent]:
            self.queries_seen.append(query)
            score = 0.72 if "Disaster Recovery" in query else 0.05
            return [ScoredParent(parent=p, score=score) for p in parents][:top_k]

    reranker = AcronymSensitiveReranker()
    llm = SpyLLMProvider(
        stream_tokens=["Tier-1 Critical: RPO <= 5 minutes, RTO <= 15 minutes [1]."],
        prompt_tokens=400,
        completion_tokens=20,
    )
    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=False,
    )
    app = create_app(
        settings,
        sqlite_repo=sqlite_repo,
        vector_repo=vector_repo,
        embedding_provider=embedder,
        reranker_provider=reranker,
        llm_providers={"CLOUD_API": llm},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "it_infra_sops",
                    "question": "What is the DR failover target?",
                    "inference_mode": "CLOUD_API",
                },
            )
            assert resp.status_code == 200
            events = _parse_sse(resp.text)
            done = [p for n, p in events if n == "done"][0]
            assert done["refusal_triggered"] is False
            assert any("Disaster Recovery" in q for q in reranker.queries_seen)
            assert llm.stream_call_count == 1


@pytest.mark.asyncio
async def test_local_admin_upload_help_and_local_qwen_differ_from_public_readonly(
    tmp_path: Path,
) -> None:
    """R034 & local mode: authorized local/admin session gets actual upload & local guidance."""
    db_path = tmp_path / "local_admin.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await sqlite_repo.init_schema()
    llm = SpyLLMProvider()

    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=False,
        public_demo_readonly_kb=False,
        default_inference_mode="LOCAL_ONPREM",
        server_local_llm_enabled=True,
    )
    app = create_app(
        settings,
        sqlite_repo=sqlite_repo,
        vector_repo=SpyVectorRepository(),
        embedding_provider=SpyEmbeddingProvider(),
        reranker_provider=SpyRerankerProvider(),
        llm_providers={"LOCAL_ONPREM": llm, "CLOUD_API": llm},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            caps = (await client.get("/api/v1/capabilities")).json()
            assert caps["can_upload_documents"] is True
            assert caps["server_local_configured"] is True

            r034 = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "Can I upload files?"},
            )
            assert r034.status_code == 200
            t034 = "".join(p["delta"] for n, p in _parse_sse(r034.text) if n == "token")
            assert "paperclip" in t034.lower() or "enabled" in t034.lower()
            assert "read-only" not in t034.lower()
            assert llm.stream_call_count == 0

            r_local = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "Are you running Qwen here?"},
            )
            assert r_local.status_code == 200
            t_local = "".join(p["delta"] for n, p in _parse_sse(r_local.text) if n == "token")
            assert "configured on this server" in t_local.lower()
            assert llm.stream_call_count == 0


@pytest.mark.asyncio
async def test_multiturn_ui_prompt_tier1_tier3_bm_translation_history_reload_and_parallel(
    tmp_path: Path,
) -> None:
    """R001 -> R039 -> R040 -> R041 multi-turn thread, DB history reload, and parallel visitors."""
    import asyncio

    db_path = tmp_path / "multiturn.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await sqlite_repo.init_schema()
    embedder = SpyEmbeddingProvider()
    vector_repo = SpyVectorRepository()
    reranker = SpyRerankerProvider(fixed_score=0.88)
    await _seed_minimal_workspace(sqlite_repo, vector_repo, embedder)

    class SequenceStreamLLM(SpyLLMProvider):
        def __init__(self) -> None:
            from app.agents.state import RewriterOutput

            super().__init__(
                structured_responses=[
                    RewriterOutput(
                        queries=["Tier-3 Cold Archive RPO and RTO targets"],
                        reasoning="Expand follow-up with prior Disaster Recovery Tier-1 context.",
                    ),
                ],
                prompt_tokens=300,
                completion_tokens=40,
            )
            self.replies = [
                "Tier-1 Critical workloads require RPO <= 5 minutes and RTO <= 15 minutes [1].",
                "Tier-3 Cold Archive workloads target RPO 7 days and RTO 24 hours [1].",
                "Untuk Tier-3 Cold Archive, sasaran ialah RPO 7 hari dan RTO 24 jam [1].",
                "Weekday OT is 1.5x and Public Holiday OT is 2.0x [1].",
            ]
            self._idx = 0

        async def stream_answer(self, messages: list[ChatMessage], *, tools: Any = None):
            self.stream_call_count += 1
            text = self.replies[min(self._idx, len(self.replies) - 1)]
            self._idx += 1
            from app.providers.base import StreamChunk

            yield StreamChunk(delta=text)
            yield StreamChunk(
                delta="",
                is_final=True,
                prompt_tokens=300,
                completion_tokens=40,
            )

    llm = SequenceStreamLLM()
    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="998877",
        studio_session_secret="secret-for-v322-tests-0123456789abcdef",
        default_inference_mode="CLOUD_API",
        server_local_llm_enabled=False,
    )
    app = create_app(
        settings,
        sqlite_repo=sqlite_repo,
        vector_repo=vector_repo,
        embedding_provider=embedder,
        reranker_provider=reranker,
        llm_providers={"CLOUD_API": llm},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # Turn 1 (R001): UI screenshot prompt -> deterministic, 0 LLM calls
            t1 = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "it_infra_sops",
                    "question": "Hi, can you tell me about you, and what can you do?",
                },
            )
            assert t1.status_code == 200
            v_token = t1.headers["X-Visitor-Token"]
            d1 = [p for n, p in _parse_sse(t1.text) if n == "done"][0]
            sid = d1["session_id"]
            assert llm.stream_call_count == 0

            # Turn 2 (R039): Tier-1 RPO & RTO -> grounded with citations
            t2 = await client.post(
                "/api/v1/chat/stream",
                headers={"X-Visitor-Token": v_token},
                json={
                    "collection_id": "it_infra_sops",
                    "session_id": sid,
                    "question": "What are the RPO and RTO targets for Tier-1 Critical workloads?",
                },
            )
            assert t2.status_code == 200
            ev2 = _parse_sse(t2.text)
            txt2 = "".join(p["delta"] for n, p in ev2 if n == "token")
            cites2 = [p for n, p in ev2 if n == "citations"][-1]["sources"]
            assert "<= 5 minutes" in txt2 and "<= 15 minutes" in txt2
            assert len(cites2) >= 1 and cites2[0]["filename"] == (
                "disaster_recovery_failover_runbook.md"
            )

            # Turn 3 (R040): Follow-up "What about Tier-3?" with auto scope sticks to IT runbook!
            t3 = await client.post(
                "/api/v1/chat/stream",
                headers={"X-Visitor-Token": v_token},
                json={
                    "collection_id": "auto",
                    "session_id": sid,
                    "question": "What about Tier-3?",
                },
            )
            assert t3.status_code == 200
            ev3 = _parse_sse(t3.text)
            txt3 = "".join(p["delta"] for n, p in ev3 if n == "token")
            d3 = [p for n, p in ev3 if n == "done"][0]
            assert "7 days" in txt3 and "24 hours" in txt3
            assert d3["routed_collection_id"] == "it_infra_sops"
            assert d3["conversation_action"] == "followup"

            # Turn 4 (R041): "Terangkan dalam BM" preserves sources & stays in IT scope!
            t4 = await client.post(
                "/api/v1/chat/stream",
                headers={"X-Visitor-Token": v_token},
                json={
                    "collection_id": "auto",
                    "session_id": sid,
                    "question": "Terangkan dalam BM",
                },
            )
            assert t4.status_code == 200
            ev4 = _parse_sse(t4.text)
            txt4 = "".join(p["delta"] for n, p in ev4 if n == "token")
            cites4 = [p for n, p in ev4 if n == "citations"][-1]["sources"]
            d4 = [p for n, p in ev4 if n == "done"][0]
            assert "7 hari" in txt4 and "24 jam" in txt4
            assert len(cites4) >= 1
            assert d4["conversation_action"] == "explain_previous"

            # History reload check: browser sees all 8 persisted messages (4 user + 4 assistant)
            hist_resp = await client.get(
                f"/api/v1/sessions/{sid}/messages",
                headers={"X-Visitor-Token": v_token},
            )
            assert hist_resp.status_code == 200
            hist_msgs = hist_resp.json()
            assert len(hist_msgs) == 8
            assert hist_msgs[1]["citations"] == []  # Greeting turn has no false citations
            assert len(hist_msgs[3]["citations"]) >= 1  # Tier-1 citations persisted

            # Parallel requests from two independent visitors do not cross-contaminate
            r_a, r_b = await asyncio.gather(
                client.post(
                    "/api/v1/chat/stream",
                    json={"collection_id": "auto", "question": "What can you do?"},
                ),
                client.post(
                    "/api/v1/chat/stream",
                    json={
                        "collection_id": "malaysian_enterprise_policy",
                        "question": "What is overtime?",
                    },
                ),
            )
            assert r_a.status_code == 200 and r_b.status_code == 200
            assert r_a.headers["X-Visitor-Token"] != r_b.headers["X-Visitor-Token"]


@pytest.mark.asyncio
async def test_provider_unavailable_distinguishes_outage_from_missing_evidence(
    tmp_path: Path,
) -> None:
    """R046: Missing/down cloud provider returns PROVIDER_NOT_CONFIGURED, never false refusal."""
    db_path = tmp_path / "provider_down.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await sqlite_repo.init_schema()
    embedder = SpyEmbeddingProvider()
    vector_repo = SpyVectorRepository()
    await _seed_minimal_workspace(sqlite_repo, vector_repo, embedder)

    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="998877",
        studio_session_secret="secret-for-v322-tests-0123456789abcdef",
        default_inference_mode="CLOUD_API",
        server_local_llm_enabled=False,
    )
    app = create_app(
        settings,
        sqlite_repo=sqlite_repo,
        vector_repo=vector_repo,
        embedding_provider=embedder,
        reranker_provider=SpyRerankerProvider(),
        llm_providers={},  # Cloud provider absent / outage
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "it_infra_sops", "question": "What is the Tier-1 RPO?"},
            )
            assert resp.status_code == 503
            body = resp.json()
            assert body["error"]["code"] == "PROVIDER_NOT_CONFIGURED"
            # Deterministic help still works even when cloud LLM is unavailable!
            help_resp = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "What can you do?"},
            )
            assert help_resp.status_code == 200


