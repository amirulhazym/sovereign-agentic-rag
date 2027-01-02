"""Deterministic v3.1.1 regression tests for multi-turn intent, fallback, and history hygiene."""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.agents.graph import AgenticRAGWorkflow, WorkflowEvent
from app.agents.nodes import classify_query_intent, detect_query_language
from app.agents.state import RewriterOutput
from app.agents.validators import build_graceful_refusal
from app.core.config import Settings
from app.core.exceptions import ProviderUnavailableError
from app.main import create_app
from app.providers.base import ChatMessage, FakeLLMProvider, StreamChunk
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider, ScoredParent
from app.providers.prompts import build_explain_previous_messages
from app.repositories.qdrant_repo import InMemoryVectorRepository, VectorChunkUpsert
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    ChildChunkRecord,
    CollectionCreate,
    DocumentCreate,
    ParentChunkRecord,
)
from app.services.chat_service import sanitize_chat_history


def _parse_sse(raw_body: str) -> dict[str, list[dict[str, Any]]]:
    events: dict[str, list[dict[str, Any]]] = {}
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        data: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data = json.loads(line.removeprefix("data:").strip())
        if ev_name:
            events.setdefault(ev_name, []).append(data)
    return events


async def _seed_two_collections(
    sqlite_repo: SQLiteRepository,
    vector_repo: InMemoryVectorRepository,
    embedder: FakeEmbeddingProvider,
) -> None:
    """Seed one HR collection and one IT DR collection for cross-collection fallback tests."""
    await sqlite_repo.create_collection(
        CollectionCreate(
            id="malaysian_enterprise_policy",
            name="Malaysian Enterprise Policy",
            description="HR overtime, leave, travel allowances, and PDPA policies",
        )
    )
    await sqlite_repo.create_collection(
        CollectionCreate(
            id="it_infra_sops",
            name="IT Infrastructure SOPs",
            description="Server NVMe maintenance, RAID, failover, RPO, and RTO disaster recovery",
        )
    )

    docs = [
        (
            "hr_policy_my",
            "malaysian_enterprise_policy",
            "hr_policy_my.md",
            2,
            "Klausa 4.2 Overtime",
            (
                "Klausa 4.2: Kerja pada hari kelepasan am (public holiday) layak menerima "
                "bayaran 2.0x gaji sejam. Cuti sakit berbayar ialah 14 hari setahun bagi "
                "pekerja dengan perkhidmatan bawah 2 tahun."
            ),
        ),
        (
            "disaster_recovery_failover_runbook",
            "it_infra_sops",
            "disaster_recovery_failover_runbook.md",
            1,
            "1.1 SLA Matrix",
            (
                "| Service Tier | RPO | RTO |\n"
                "| Tier-1 Critical | <= 5 minutes | <= 15 minutes |\n"
                "| Tier-2 Standard | <= 30 minutes | <= 2 hours |"
            ),
        ),
    ]
    for idx, (doc_id, col_id, filename, page, header, content) in enumerate(docs):
        await sqlite_repo.create_document(
            DocumentCreate(
                doc_id=doc_id,
                collection_id=col_id,
                filename=filename,
                doc_type="md",
                language="mixed",
                content_hash=f"hash_v311_{idx}",
            )
        )
        breadcrumb = f"{filename} | Page {page} > {header}"
        parent = ParentChunkRecord(
            parent_id=f"{doc_id}_p{page}_s0",
            doc_id=doc_id,
            collection_id=col_id,
            filename=filename,
            page_number=page,
            section_header=header,
            breadcrumb=breadcrumb,
            content=content,
            token_count=len(content.split()),
        )
        await sqlite_repo.upsert_parent_chunks([parent])
        child_text = f"[{breadcrumb}]\n{content}"
        child = ChildChunkRecord(
            child_id=f"{parent.parent_id}_c0",
            parent_id=parent.parent_id,
            doc_id=doc_id,
            collection_id=col_id,
            filename=filename,
            page_number=page,
            language="mixed",
            doc_type="md",
            breadcrumb=breadcrumb,
            content=child_text,
        )
        dense = (await embedder.embed_dense([child_text]))[0]
        sparse = (await embedder.embed_sparse([child_text]))[0]
        await vector_repo.upsert_chunks(
            [VectorChunkUpsert(chunk=child, dense_vector=dense, sparse_vector=sparse)]
        )


def test_classify_intent_routes_all_five_categories_with_history() -> None:
    """Verify deterministic history-aware intent routing without hijacking standalone questions."""
    grounded_history = [
        ChatMessage(
            role="user",
            content="What are the RPO and RTO targets for Tier-1 Critical workloads?",
        ),
        ChatMessage(
            role="assistant",
            content="Tier-1 Critical targets are RPO <= 5 minutes and RTO <= 15 minutes [dr:p1].",
        ),
    ]

    route_greet, _ = classify_query_intent("Hai, apa khabar?", chat_history=grounded_history)
    assert route_greet == "direct"

    route_explain, lang_explain = classify_query_intent(
        "Tak faham, what does it mean? Can you simply explain?",
        chat_history=grounded_history,
        has_prior_grounded_answer=True,
    )
    assert route_explain == "explain_previous"
    assert lang_explain == "mixed"

    # Without prior grounded answer, explain cue routes to direct clarification, not hallucination
    route_no_hist, _ = classify_query_intent(
        "Tak faham, what does it mean? Can you simply explain?",
        chat_history=[],
        has_prior_grounded_answer=False,
    )
    assert route_no_hist == "direct"

    # Standalone technical question starting with "Explain" must NOT hijack into explain_previous
    route_standalone, _ = classify_query_intent(
        "Explain STONITH quorum fencing and post-failover /ready verification steps.",
        chat_history=grounded_history,
        has_prior_grounded_answer=True,
    )
    assert route_standalone == "single_collection"

    # Retry cue after failure/refusal resolves to retry_previous
    route_retry, _ = classify_query_intent(
        "please give me damn response, semula.",
        chat_history=grounded_history,
        prior_turn_failed_or_refused=True,
    )
    assert route_retry == "retry_previous"

    # Elliptical follow-up referencing prior topic triggers followup_lookup
    route_followup, _ = classify_query_intent(
        "What about Tier-2?",
        chat_history=grounded_history,
        has_prior_grounded_answer=True,
    )
    assert route_followup == "followup_lookup"

    route_bm_followup, _ = classify_query_intent(
        "Kalau cuti sakit pula?",
        chat_history=grounded_history,
        has_prior_grounded_answer=True,
    )
    assert route_bm_followup == "followup_lookup"

    route_compare, _ = classify_query_intent(
        "Compare Tier-1 versus Tier-2 recovery targets",
        chat_history=grounded_history,
        has_prior_grounded_answer=True,
    )
    assert route_compare == "multi_doc_compare"


def test_build_explain_previous_messages_enforces_two_tier_grounding_contract() -> None:
    """Verify Two-Tier explanation prompt separates workspace facts from general concept meaning."""
    parent = ParentChunkRecord(
        parent_id="dr_p1_s0",
        doc_id="disaster_recovery_failover_runbook",
        collection_id="it_infra_sops",
        filename="disaster_recovery_failover_runbook.md",
        page_number=1,
        section_header="SLA Matrix",
        breadcrumb="DR Runbook | Page 1 > SLA Matrix",
        content="Tier-1 Critical: RPO <= 5 minutes, RTO <= 15 minutes.",
        token_count=12,
    )
    for mode in ("LOCAL_ONPREM", "CLOUD_API"):
        msgs = build_explain_previous_messages(
            prior_answer="Tier-1 Critical has RPO <= 5 minutes and RTO <= 15 minutes [dr:p1].",
            parents=[parent],
            question="Tak faham, what does it mean? Can you simply explain?",
            detected_language="mixed",
            inference_mode=mode,
        )
        full_text = "\n".join(m.content for m in msgs)
        assert "Based on Your Workspace Document" in full_text
        assert "Plain-Language Meaning" in full_text
        assert "<<<SOURCE [1]>>>" in full_text
        assert "RPO <= 5 minutes" in full_text


def test_turn1_rpo_rto_then_turn2_tak_faham_routes_explain_previous_with_grounded_citations(
    tmp_path: Path,
) -> None:
    """Exact live-bug repro: Turn 1 RPO/RTO -> Turn 2 'Tak faham...' explains cleanly with cite."""
    db_file = tmp_path / "v311_multiturn.db"

    class _DRHighReranker:
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            scored: list[ScoredParent] = []
            for p in parents:
                score = 0.94 if p.doc_id == "disaster_recovery_failover_runbook" else 0.12
                scored.append(ScoredParent(parent=p, score=score))
            scored.sort(key=lambda item: item.score, reverse=True)
            return scored[:top_k]

    class _TurnAwareLLM(FakeLLMProvider):
        def __init__(self) -> None:
            super().__init__()
            self.turn_num = 0

        async def stream_answer(
            self, messages: list[ChatMessage]
        ) -> AsyncIterator[StreamChunk]:
            self.calls.append(messages)
            self.turn_num += 1
            if self.turn_num == 1:
                text = (
                    "For Tier-1 Critical workloads, the target RPO is **<= 5 minutes** "
                    "and RTO is **<= 15 minutes** [1]."
                )
            else:
                text = (
                    "**Based on Your Workspace Document:** Tier-1 Critical workloads require "
                    "RPO **<= 5 minutes** and RTO **<= 15 minutes** [1].\n\n"
                    "**Plain-Language Meaning (General Concept):** RPO is the maximum amount of "
                    "data loss allowed, while RTO is the maximum downtime allowed to recover."
                )
            yield StreamChunk(delta=text)
            yield StreamChunk(delta="", is_final=True, prompt_tokens=200, completion_tokens=45)

    llm = _TurnAwareLLM()
    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(dense_dim=16),
        reranker_provider=_DRHighReranker(),
        llm_providers={"LOCAL_ONPREM": llm, "CLOUD_API": llm},
    )

    with TestClient(app) as client:
        assert client.post("/api/v1/collections/seed").status_code == 202

        # Turn 1: RPO/RTO lookup in Auto mode
        r1 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "auto",
                "question": "What are the RPO and RTO targets for Tier-1 Critical workloads?",
                "inference_mode": "CLOUD_API",
            },
        )
        assert r1.status_code == 200
        ev1 = _parse_sse(r1.text)
        done1 = ev1["done"][0]
        assert done1["refusal_triggered"] is False
        assert done1["routed_collection_id"] == "it_infra_sops"
        session_id = done1["session_id"]
        assert len(ev1["citations"][0]["sources"]) >= 1

        # Turn 2: BM-EN confusion follow-up
        r2 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "auto",
                "session_id": session_id,
                "question": "Tak faham, what does it mean? Can you simply explain?",
                "inference_mode": "CLOUD_API",
            },
        )
        assert r2.status_code == 200
        ev2 = _parse_sse(r2.text)
        node_names_t2 = [n["node"] for n in ev2.get("node_status", [])]
        assert "QueryRouter" in node_names_t2
        assert "GroundedGenerator" in node_names_t2
        assert "HybridRetriever" not in node_names_t2  # Skipped fresh Qdrant search!
        assert "GracefulRefusal" not in node_names_t2

        done2 = ev2["done"][0]
        assert done2["refusal_triggered"] is False
        assert done2["intent_route"] == "explain_previous"
        cites2 = ev2["citations"][0]["sources"]
        assert len(cites2) >= 1
        assert cites2[0]["doc_id"] == "disaster_recovery_failover_runbook"

        answer2 = "".join(t["delta"] for t in ev2.get("token", []))
        assert "<= 5 minutes" in answer2
        assert "<= 15 minutes" in answer2
        assert "[disaster_recovery_failover_runbook:p1]" in answer2

        # Verify Two-Tier prompt actually received prior grounded answer & source block
        turn2_prompt = "\n".join(m.content for m in llm.calls[-1])
        assert "Based on Your Workspace Document" in turn2_prompt
        assert "Plain-Language Meaning" in turn2_prompt
        assert "disaster_recovery_failover_runbook" in turn2_prompt


def test_explain_previous_recovers_prior_grounded_turn_even_after_intervening_refusal(
    tmp_path: Path,
) -> None:
    """Turn 1 grounded -> Turn 2 refusal -> Turn 3 explain still anchors on Turn 1 facts."""
    db_file = tmp_path / "v311_after_refusal.db"

    class _SelectiveReranker:
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            if "ceo" in query.lower() or "mobile" in query.lower():
                return [ScoredParent(parent=p, score=0.05) for p in parents[:top_k]]
            return [
                ScoredParent(
                    parent=p,
                    score=0.92 if p.doc_id == "disaster_recovery_failover_runbook" else 0.1,
                )
                for p in parents[:top_k]
            ]

    llm = FakeLLMProvider(
        structured_responses=[
            RewriterOutput(queries=["ceo mobile phone"], reasoning="retry 1"),
            RewriterOutput(queries=["nombor telefon ceo"], reasoning="retry 2"),
        ],
        stream_tokens=["RPO <= 5 minutes and RTO <= 15 minutes [1]."],
    )
    settings = Settings(_env_file=None, sqlite_url=f"sqlite+aiosqlite:///{db_file.as_posix()}")
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(dense_dim=16),
        reranker_provider=_SelectiveReranker(),
        llm_providers={"LOCAL_ONPREM": llm, "CLOUD_API": llm},
    )

    with TestClient(app) as client:
        assert client.post("/api/v1/collections/seed").status_code == 202
        r1 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "it_infra_sops",
                "question": "What are the RPO and RTO targets for Tier-1 Critical workloads?",
                "inference_mode": "CLOUD_API",
            },
        )
        session_id = _parse_sse(r1.text)["done"][0]["session_id"]

        # Turn 2 triggers refusal
        r2 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "it_infra_sops",
                "session_id": session_id,
                "question": "What is the CEO's personal mobile number?",
                "inference_mode": "CLOUD_API",
            },
        )
        assert _parse_sse(r2.text)["done"][0]["refusal_triggered"] is True

        # Turn 3 asks to simply explain -> finds Turn 1 grounded answer + citations!
        r3 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "it_infra_sops",
                "session_id": session_id,
                "question": "Tak faham, explain simply please?",
                "inference_mode": "CLOUD_API",
            },
        )
        ev3 = _parse_sse(r3.text)
        assert ev3["done"][0]["refusal_triggered"] is False
        assert ev3["done"][0]["intent_route"] == "explain_previous"
        assert len(ev3["citations"][0]["sources"]) >= 1


def test_retry_previous_resolves_back_to_prior_substantive_question(tmp_path: Path) -> None:
    """Retry cue ('please give me response, semula') re-runs retrieval on last substantive turn."""
    db_file = tmp_path / "v311_retry.db"
    rerank_queries: list[str] = []

    class _TrackingReranker:
        def __init__(self) -> None:
            self.fail_first_turn = True

        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            rerank_queries.append(query)
            if self.fail_first_turn:
                return [ScoredParent(parent=p, score=0.05) for p in parents[:top_k]]
            return [
                ScoredParent(
                    parent=p,
                    score=0.93 if p.doc_id == "disaster_recovery_failover_runbook" else 0.1,
                )
                for p in parents[:top_k]
            ]

    reranker = _TrackingReranker()
    llm = FakeLLMProvider(
        structured_responses=[
            RewriterOutput(queries=["RPO RTO Tier-1"], reasoning="retry 1"),
            RewriterOutput(queries=["disaster recovery SLA"], reasoning="retry 2"),
        ],
        stream_tokens=["Tier-1 RPO is <= 5 minutes and RTO is <= 15 minutes [1]."],
    )
    settings = Settings(_env_file=None, sqlite_url=f"sqlite+aiosqlite:///{db_file.as_posix()}")
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(dense_dim=16),
        reranker_provider=reranker,
        llm_providers={"LOCAL_ONPREM": llm, "CLOUD_API": llm},
    )

    with TestClient(app) as client:
        assert client.post("/api/v1/collections/seed").status_code == 202
        r1 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "it_infra_sops",
                "question": "What are the RPO and RTO targets for Tier-1 Critical workloads?",
                "inference_mode": "CLOUD_API",
            },
        )
        ev1 = _parse_sse(r1.text)
        assert ev1["done"][0]["refusal_triggered"] is True
        session_id = ev1["done"][0]["session_id"]

        # Now reranker succeeds when user retries with "please give me response, semula"
        reranker.fail_first_turn = False
        rerank_queries.clear()
        r2 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "it_infra_sops",
                "session_id": session_id,
                "question": "please give me response, semula",
                "inference_mode": "CLOUD_API",
            },
        )
        ev2 = _parse_sse(r2.text)
        assert ev2["done"][0]["refusal_triggered"] is False
        assert ev2["done"][0]["intent_route"] == "retry_previous"
        assert any("RPO and RTO targets for Tier-1" in q for q in rerank_queries)
        assert len(ev2["citations"][0]["sources"]) >= 1


async def test_followup_lookup_contextualizes_query_before_attempt0_retrieval(
    tmp_path: Path,
) -> None:
    """Turn 2 'What about Tier-2?' runs history-aware contextual rewrite BEFORE Attempt-0 search."""
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'wf_fu.db').as_posix()}")
    await sqlite_repo.init_schema()
    vector_repo = InMemoryVectorRepository()
    embedder = FakeEmbeddingProvider(dense_dim=16)
    await _seed_two_collections(sqlite_repo, vector_repo, embedder)

    seen_rerank_queries: list[str] = []

    class _RecordingReranker:
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            seen_rerank_queries.append(query)
            return [ScoredParent(parent=p, score=0.92) for p in parents[:top_k]]

    try:
        llm = FakeLLMProvider(
            structured_responses=[
                RewriterOutput(
                    queries=["What are the RPO and RTO targets for Tier-2 workloads?"],
                    reasoning="Resolved Tier-2 from prior RPO/RTO context",
                )
            ],
            stream_tokens=["Tier-2 Standard targets are RPO <= 30 minutes and RTO <= 2 hours [1]."],
        )
        workflow = AgenticRAGWorkflow(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=_RecordingReranker(),
            llm_provider=llm,
            max_retries=2,
        )
        events: list[WorkflowEvent] = []
        async for evt in workflow.astream_run(
            question="What about Tier-2?",
            collection_id="auto",
            chat_history=[
                ChatMessage(
                    role="user",
                    content="What are the RPO and RTO targets for Tier-1 Critical workloads?",
                ),
                ChatMessage(
                    role="assistant",
                    content="Tier-1 Critical targets are RPO <= 5 min and RTO <= 15 min [1].",
                ),
            ],
            inference_mode="CLOUD_API",
        ):
            events.append(evt)

        done = next(e for e in events if e.event_type == "done")
        assert done.refusal_triggered is False
        assert done.intent_route == "followup_lookup"
        assert done.retries_used == 0
        # Contextual rewrite happened BEFORE Attempt-0 retrieval & reranking!
        assert seen_rerank_queries == ["What are the RPO and RTO targets for Tier-2 workloads?"]
        assert done.routed_collection_id == "it_infra_sops"
    finally:
        await sqlite_repo.close()


async def test_followup_lookup_bm_en_contextualizes_hr_sick_leave_topic(
    tmp_path: Path,
) -> None:
    """Turn 2 'Kalau cuti sakit pula?' triggers contextual query rewrite on prior HR context."""
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'wf_fu_bm.db').as_posix()}")
    await sqlite_repo.init_schema()
    vector_repo = InMemoryVectorRepository()
    embedder = FakeEmbeddingProvider(dense_dim=16)
    await _seed_two_collections(sqlite_repo, vector_repo, embedder)

    seen_rerank_queries: list[str] = []

    class _RecordingReranker:
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            seen_rerank_queries.append(query)
            return [ScoredParent(parent=p, score=0.91) for p in parents[:top_k]]

    try:
        llm = FakeLLMProvider(
            structured_responses=[
                RewriterOutput(
                    queries=[
                        "Berapa hari kelayakan cuti sakit berbayar pekerja mengikut polisi HR?"
                    ],
                    reasoning="Contextualized sick leave follow-up under HR policy",
                )
            ],
            stream_tokens=["Kelayakan cuti sakit berbayar ialah 14 hari setahun [1]."],
        )
        workflow = AgenticRAGWorkflow(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=_RecordingReranker(),
            llm_provider=llm,
            max_retries=2,
        )
        events: list[WorkflowEvent] = []
        async for evt in workflow.astream_run(
            question="Kalau cuti sakit pula, berapa hari?",
            collection_id="auto",
            chat_history=[
                ChatMessage(
                    role="user",
                    content="Apa prosedur tuntutan OT kalau kerja public holiday?",
                ),
                ChatMessage(
                    role="assistant",
                    content="Layak bayaran 2.0x gaji sejam [1].",
                ),
            ],
            inference_mode="CLOUD_API",
        ):
            events.append(evt)

        done = next(e for e in events if e.event_type == "done")
        assert done.refusal_triggered is False
        assert done.intent_route == "followup_lookup"
        assert done.retries_used == 0
        assert "cuti sakit" in seen_rerank_queries[0].lower()
        assert done.routed_collection_id == "malaysian_enterprise_policy"
    finally:
        await sqlite_repo.close()


async def test_auto_mode_cross_collection_fallback_broadens_when_initial_collection_misses(
    tmp_path: Path,
) -> None:
    """When Auto misses Collection A (< tau_low), Retry 1 checks remaining collections."""
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'wf_fb.db').as_posix()}")
    await sqlite_repo.init_schema()
    vector_repo = InMemoryVectorRepository()
    embedder = FakeEmbeddingProvider(dense_dim=16)
    await _seed_two_collections(sqlite_repo, vector_repo, embedder)

    class _CollectionSensitiveReranker:
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            # IT DR doc scores high; HR doc scores below tau_low!
            scored = [
                ScoredParent(
                    parent=p,
                    score=0.94 if p.collection_id == "it_infra_sops" else 0.08,
                )
                for p in parents
            ]
            scored.sort(key=lambda s: s.score, reverse=True)
            return scored[:top_k]

    try:
        llm = FakeLLMProvider(
            structured_responses=[],  # Retry 1 fallback doesn't even need an extra LLM call!
            stream_tokens=["Tier-1 RPO is <= 5 minutes and RTO is <= 15 minutes [1]."],
        )
        workflow = AgenticRAGWorkflow(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=_CollectionSensitiveReranker(),
            llm_provider=llm,
            max_retries=2,
        )
        # Question intentionally contains HR words ("policy compliance") so Attempt 0 routes to HR
        # first, misses (< tau_low), and Retry 1 falls back to it_infra_sops!
        events: list[WorkflowEvent] = []
        async for evt in workflow.astream_run(
            question="What does our enterprise policy compliance say about continuity targets?",
            collection_id="auto",
            chat_history=[],
            inference_mode="CLOUD_API",
        ):
            events.append(evt)

        done = next(e for e in events if e.event_type == "done")
        assert done.refusal_triggered is False
        assert done.fallback_applied is True
        assert done.retries_used == 1
        assert "malaysian_enterprise_policy" in done.searched_collections
        assert "it_infra_sops" in done.searched_collections
        assert done.routed_collection_id == "it_infra_sops"
        assert len(done.citations) == 1
        assert done.citations[0].doc_id == "disaster_recovery_failover_runbook"
    finally:
        await sqlite_repo.close()


async def test_auto_mode_unanswerable_trap_checks_all_collections_and_still_refuses_honestly(
    tmp_path: Path,
) -> None:
    """Unanswerable question in Auto mode checks ALL collections and emits honest EN refusal."""
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'wf_trap.db').as_posix()}")
    await sqlite_repo.init_schema()
    vector_repo = InMemoryVectorRepository()
    embedder = FakeEmbeddingProvider(dense_dim=16)
    await _seed_two_collections(sqlite_repo, vector_repo, embedder)

    try:
        llm = FakeLLMProvider(
            structured_responses=[
                RewriterOutput(queries=["CEO personal mobile phone number"], reasoning="retry 2"),
            ],
            stream_tokens=["MUST NOT HALLUCINATE"],
        )
        workflow = AgenticRAGWorkflow(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=FakeRerankerProvider(),
            llm_provider=llm,
            max_retries=2,
        )
        events: list[WorkflowEvent] = []
        async for evt in workflow.astream_run(
            question="What is the CEO's personal mobile number?",
            collection_id="auto",
            chat_history=[],
            inference_mode="CLOUD_API",
        ):
            events.append(evt)

        done = next(e for e in events if e.event_type == "done")
        assert done.refusal_triggered is True
        assert done.citations == []
        # v3.4.1 P1: early-stops at retries_used == 1 once all collections are exhausted
        assert 1 <= done.retries_used <= 2
        assert done.detected_language == "en"
        assert set(done.searched_collections) == {"malaysian_enterprise_policy", "it_infra_sops"}
        assert "IT Infrastructure SOPs" in done.answer
        assert (
            "HR & Enterprise Policies" in done.answer
            or "Malaysian Enterprise Policy" in done.answer
        )
        assert "maaf" not in done.answer.lower()
        assert "MUST NOT HALLUCINATE" not in done.answer
    finally:
        await sqlite_repo.close()


async def test_explicit_collection_scope_never_falls_back_to_other_collections(
    tmp_path: Path,
) -> None:
    """Explicit single-collection scope preserves strict tenant isolation and honest scope copy."""
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'wf_iso.db').as_posix()}")
    await sqlite_repo.init_schema()
    vector_repo = InMemoryVectorRepository()
    embedder = FakeEmbeddingProvider(dense_dim=16)
    await _seed_two_collections(sqlite_repo, vector_repo, embedder)

    try:
        llm = FakeLLMProvider(
            structured_responses=[
                RewriterOutput(queries=["RPO RTO targets"], reasoning="retry 1"),
                RewriterOutput(queries=["disaster recovery"], reasoning="retry 2"),
            ],
            stream_tokens=["SHOULD NOT LEAK"],
        )
        workflow = AgenticRAGWorkflow(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=FakeRerankerProvider(),
            llm_provider=llm,
            max_retries=2,
        )
        events: list[WorkflowEvent] = []
        async for evt in workflow.astream_run(
            question="What are the RPO and RTO targets for Tier-1 Critical workloads?",
            collection_id="malaysian_enterprise_policy",
            collection_name="HR & Enterprise Policies",
            chat_history=[],
            inference_mode="CLOUD_API",
        ):
            events.append(evt)

        done = next(e for e in events if e.event_type == "done")
        assert done.refusal_triggered is True
        assert done.fallback_applied is False
        assert done.searched_collections == ["malaysian_enterprise_policy"]
        assert "HR & Enterprise Policies" in done.answer
        assert "IT Infrastructure SOPs" not in done.answer
    finally:
        await sqlite_repo.close()


def test_bilingual_refusal_copy_and_language_detection_consistency() -> None:
    """EN query -> EN refusal; BM query -> BM refusal; Mixed query -> clean bilingual refusal."""
    assert detect_query_language("What is the CEO's personal mobile number?") == "en"
    assert detect_query_language("Apakah nombor telefon bimbit peribadi CEO?") == "ms"
    assert detect_query_language("Tak faham, what does it mean? Can you simply explain?") == "mixed"

    en_auto = build_graceful_refusal(
        "en",
        requested_scope="auto",
        searched_collection_names=["IT Infrastructure SOPs", "HR & Enterprise Policies"],
    )
    assert "IT Infrastructure SOPs" in en_auto
    assert "HR & Enterprise Policies" in en_auto
    assert "0 verified matches" in en_auto
    assert "maaf" not in en_auto.lower()

    ms_auto = build_graceful_refusal(
        "ms",
        requested_scope="auto",
        searched_collection_names=["IT Infrastructure SOPs", "HR & Enterprise Policies"],
    )
    assert ms_auto.startswith("Maaf")
    assert "IT Infrastructure SOPs" in ms_auto
    assert "HR & Enterprise Policies" in ms_auto

    en_scoped = build_graceful_refusal(
        "en",
        requested_scope="malaysian_enterprise_policy",
        searched_collection_names=["HR & Enterprise Policies"],
    )
    assert "HR & Enterprise Policies" in en_scoped
    assert "active collection" not in en_scoped.lower()


def test_sanitize_chat_history_enforces_strict_user_assistant_alternation() -> None:
    """Orphaned unanswered user turns and empty assistant replies are stripped before LLM calls."""
    corrupted = [
        ChatMessage(role="user", content="Orphan 0"),
        ChatMessage(role="user", content="Valid Q1"),
        ChatMessage(role="assistant", content="Valid A1"),
        ChatMessage(role="user", content="Orphan Q2 dropped"),
        ChatMessage(role="user", content="Valid Q3"),
        ChatMessage(role="assistant", content="   "),
        ChatMessage(role="user", content="Trailing unanswered user"),
    ]
    cleaned = sanitize_chat_history(corrupted)
    assert [(m.role, m.content) for m in cleaned] == [
        ("user", "Valid Q1"),
        ("assistant", "Valid A1"),
    ]


def test_orphaned_failed_turn_does_not_corrupt_subsequent_llm_history_roles(
    tmp_path: Path,
) -> None:
    """When Turn 2 fails mid-stream, Turn 3 still sends strict user->assistant->user to the LLM."""
    db_file = tmp_path / "v311_orphan.db"

    class _FlakySecondTurnLLM(FakeLLMProvider):
        def __init__(self) -> None:
            super().__init__()
            self.stream_calls = 0

        async def stream_answer(
            self, messages: list[ChatMessage]
        ) -> AsyncIterator[StreamChunk]:
            self.calls.append(messages)
            self.stream_calls += 1
            if self.stream_calls == 2:
                raise ProviderUnavailableError("OLLAMA_TIMEOUT", "Local model timed out")
            yield StreamChunk(delta="Tier-1 RPO <= 5 minutes [1].")
            yield StreamChunk(delta="", is_final=True)

    class _HighReranker:
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            return [ScoredParent(parent=p, score=0.92) for p in parents[:top_k]]

    llm = _FlakySecondTurnLLM()
    settings = Settings(_env_file=None, sqlite_url=f"sqlite+aiosqlite:///{db_file.as_posix()}")
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(dense_dim=16),
        reranker_provider=_HighReranker(),
        llm_providers={"LOCAL_ONPREM": llm, "CLOUD_API": llm},
    )

    with TestClient(app) as client:
        assert client.post("/api/v1/collections/seed").status_code == 202

        # Turn 1 succeeds
        r1 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "it_infra_sops",
                "question": "What are the RPO targets for Tier-1?",
                "inference_mode": "LOCAL_ONPREM",
            },
        )
        session_id = _parse_sse(r1.text)["done"][0]["session_id"]

        # Turn 2 fails mid-stream -> error event emitted
        r2 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "it_infra_sops",
                "session_id": session_id,
                "question": "What is the NVMe thermal limit?",
                "inference_mode": "LOCAL_ONPREM",
            },
        )
        assert "error" in _parse_sse(r2.text)

        # Turn 3 succeeds -> verify non-system roles strictly alternate user, assistant, user
        r3 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "it_infra_sops",
                "session_id": session_id,
                "question": "What is the RTO target for Tier-1?",
                "inference_mode": "LOCAL_ONPREM",
            },
        )
        assert _parse_sse(r3.text)["done"][0]["refusal_triggered"] is False
        non_sys_roles = [m.role for m in llm.calls[-1] if m.role != "system"]
        assert non_sys_roles == ["user", "assistant", "user"]


def test_studio_trace_endpoint_exposes_searched_collections_and_deep_link_lookup(
    tmp_path: Path,
) -> None:
    """Verify GET /api/v1/studio/traces and /traces/{trace_id} expose v3.1.1 fallback telemetry."""
    db_file = tmp_path / "v311_traces.db"

    class _FallbackReranker:
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            scored = [
                ScoredParent(
                    parent=p,
                    score=0.93 if p.collection_id == "it_infra_sops" else 0.09,
                )
                for p in parents
            ]
            scored.sort(key=lambda s: s.score, reverse=True)
            return scored[:top_k]

    llm = FakeLLMProvider(
        stream_tokens=["Tier-1 RPO is <= 5 minutes [1]."],
        prompt_tokens=240,
        completion_tokens=15,
    )
    settings = Settings(_env_file=None, sqlite_url=f"sqlite+aiosqlite:///{db_file.as_posix()}")
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(dense_dim=16),
        reranker_provider=_FallbackReranker(),
        llm_providers={"LOCAL_ONPREM": llm, "CLOUD_API": llm},
    )

    with TestClient(app) as client:
        assert client.post("/api/v1/collections/seed").status_code == 202
        res = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "auto",
                "question": "What does company policy compliance require for continuity recovery?",
                "inference_mode": "CLOUD_API",
            },
        )
        done = _parse_sse(res.text)["done"][0]
        trace_id = done["trace_id"]
        assert done["fallback_applied"] is True
        assert len(done["searched_collections"]) == 2

        traces_list = client.get("/api/v1/studio/traces").json()
        assert traces_list[0]["trace_id"] == trace_id
        assert traces_list[0]["fallback_applied"] is True
        assert set(traces_list[0]["searched_collections"]) == {
            "malaysian_enterprise_policy",
            "it_infra_sops",
        }

        single_trace = client.get(f"/api/v1/studio/traces/{trace_id}")
        assert single_trace.status_code == 200
        assert single_trace.json()["trace_id"] == trace_id
        assert single_trace.json()["intent_route"] == "single_collection"
