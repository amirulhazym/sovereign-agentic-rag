"""Tests for the adaptive confidence-gated LangGraph Agentic RAG state machine (max_retries=2)."""

from pathlib import Path

from app.agents.graph import AgenticRAGWorkflow, WorkflowEvent
from app.agents.state import GraderOutput, RewriterOutput
from app.providers.base import FakeLLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider, ScoredParent
from app.repositories.qdrant_repo import (
    InMemoryVectorRepository,
    VectorChunkUpsert,
)
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    ChildChunkRecord,
    CollectionCreate,
    DocumentCreate,
    ParentChunkRecord,
)


async def _seed_policy_doc(
    sqlite_repo: SQLiteRepository,
    vector_repo: InMemoryVectorRepository,
    embedder: FakeEmbeddingProvider,
    *,
    collection_id: str = "malaysian_enterprise_policy",
) -> None:
    await sqlite_repo.create_collection(
        CollectionCreate(
            id=collection_id,
            name="Malaysian Enterprise Policy",
            description="HR overtime and compliance policies",
        )
    )
    await sqlite_repo.create_document(
        DocumentCreate(
            doc_id="hr_policy_my",
            collection_id=collection_id,
            filename="hr_policy_my.md",
            doc_type="md",
            language="mixed",
            content_hash="hash_hr_12",
        )
    )
    parent = ParentChunkRecord(
        parent_id="hr_policy_my_p12_s0",
        doc_id="hr_policy_my",
        collection_id=collection_id,
        filename="hr_policy_my.md",
        page_number=12,
        section_header="Klausa 4.2 Overtime",
        breadcrumb="hr_policy_my.md | Page 12 > Klausa 4.2 Overtime",
        content=(
            "Klausa 4.2: Kerja pada hari kelepasan am (public holiday) layak menerima "
            "bayaran 2.0x gaji sejam atau cuti gantian dengan kelulusan pengurus dalam "
            "tempoh 7 hari bekerja."
        ),
        token_count=26,
    )
    await sqlite_repo.upsert_parent_chunks([parent])

    child_text = (
        "[hr_policy_my.md | Page 12 > Klausa 4.2 Overtime]\n"
        "Klausa 4.2 kerja lebih masa overtime public holiday hari kelepasan am bayaran 2.0x."
    )
    child = ChildChunkRecord(
        child_id="hr_policy_my_p12_s0_c0",
        parent_id=parent.parent_id,
        doc_id="hr_policy_my",
        collection_id=collection_id,
        filename="hr_policy_my.md",
        page_number=12,
        language="mixed",
        doc_type="md",
        breadcrumb=parent.breadcrumb,
        content=child_text,
    )
    dense = (await embedder.embed_dense([child_text]))[0]
    sparse = (await embedder.embed_sparse([child_text]))[0]
    await vector_repo.upsert_chunks(
        [VectorChunkUpsert(chunk=child, dense_vector=dense, sparse_vector=sparse)]
    )


async def _collect_events(
    workflow: AgenticRAGWorkflow,
    *,
    question: str,
    collection_id: str,
) -> list[WorkflowEvent]:
    events: list[WorkflowEvent] = []
    async for event in workflow.astream_run(
        question=question,
        collection_id=collection_id,
        collection_description="Malaysian Enterprise Policy",
        chat_history=[],
        inference_mode="CLOUD_API",
    ):
        events.append(event)
    return events


async def test_workflow_direct_route_bypasses_retrieval_with_zero_control_llm_calls(
    tmp_path: Path,
) -> None:
    """Verify deterministic QueryRouter routes greetings as direct with 0 control LLM calls."""
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'wf1.db').as_posix()}")
    await sqlite_repo.init_schema()
    try:
        llm = FakeLLMProvider(
            structured_responses=[],  # Zero control-node LLM calls needed!
            stream_tokens=["Salam! ", "Ada apa yang boleh saya bantu?"],
        )
        workflow = AgenticRAGWorkflow(
            sqlite_repo=sqlite_repo,
            vector_repo=InMemoryVectorRepository(),
            embedding_provider=FakeEmbeddingProvider(dense_dim=16),
            reranker_provider=FakeRerankerProvider(),
            llm_provider=llm,
            max_retries=2,
        )

        events = await _collect_events(
            workflow, question="Hai, apa khabar?", collection_id="malaysian_enterprise_policy"
        )
        node_names = [e.node for e in events if e.event_type == "node_status"]
        assert "QueryRouter" in node_names
        assert "GroundedGenerator" in node_names
        assert "HybridRetriever" not in node_names
        assert len(llm.calls) == 1  # Only streaming generator was invoked

        done = next(e for e in events if e.event_type == "done")
        assert done.retries_used == 0
        assert done.refusal_triggered is False
        assert done.answer == "Salam! Ada apa yang boleh saya bantu?"
    finally:
        await sqlite_repo.close()


async def test_workflow_high_confidence_reranker_bypasses_rewriter_and_grader(
    tmp_path: Path,
) -> None:
    """Verify Attempt-0 fast-path + tau_high confidence gate runs only 1 LLM call (Generator)."""
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'wf_fast.db').as_posix()}")
    await sqlite_repo.init_schema()
    vector_repo = InMemoryVectorRepository()
    embedder = FakeEmbeddingProvider(dense_dim=16)
    await _seed_policy_doc(sqlite_repo, vector_repo, embedder)

    class _HighConfidenceReranker:
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            return [ScoredParent(parent=p, score=0.92) for p in parents[:top_k]]

    try:
        llm = FakeLLMProvider(
            structured_responses=[],  # Neither Router, Rewriter, nor Grader calls LLM!
            stream_tokens=["Pekerja layak menuntut bayaran 2.0x gaji sejam ", "[1]."],
            cache_hit_tokens=1024,
        )
        workflow = AgenticRAGWorkflow(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=_HighConfidenceReranker(),
            llm_provider=llm,
            max_retries=2,
            reranker_tau_high=0.65,
            reranker_tau_low=0.25,
        )

        events = await _collect_events(
            workflow,
            question="Apa prosedur tuntutan OT kalau kerja public holiday?",
            collection_id="malaysian_enterprise_policy",
        )
        node_names = [e.node for e in events if e.event_type == "node_status"]
        assert "QueryRewriter" not in node_names
        assert len(llm.calls) == 1  # Single LLM call total!

        # Verify pre-emit StreamingCitationGuard converted [1] -> [hr_policy_my:p12] in live tokens!
        streamed = "".join(e.delta for e in events if e.event_type == "token")
        assert "[hr_policy_my:p12]" in streamed
        assert "[1]" not in streamed

        citations_event = next(e for e in events if e.event_type == "citations")
        assert [c.citation_key for c in citations_event.citations] == ["[hr_policy_my:p12]"]
        assert citations_event.citation_mode == "inline"

        done = next(e for e in events if e.event_type == "done")
        assert done.retries_used == 0
        assert done.attempt_traces[0].grader_bypassed is True
        assert done.attempt_traces[0].grader_decision == "approved_fast_gate"
    finally:
        await sqlite_repo.close()


async def test_workflow_retries_once_in_mid_band_then_succeeds_with_validated_citations(
    tmp_path: Path,
) -> None:
    """Verify mid-band reranker invokes Grader, retries via QueryRewriter, and cleans cites."""
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'wf2.db').as_posix()}")
    await sqlite_repo.init_schema()
    vector_repo = InMemoryVectorRepository()
    embedder = FakeEmbeddingProvider(dense_dim=16)
    await _seed_policy_doc(sqlite_repo, vector_repo, embedder)

    class _MidBandReranker:
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            return [ScoredParent(parent=p, score=0.45) for p in parents[:top_k]]

    try:
        llm = FakeLLMProvider(
            structured_responses=[
                # Attempt 0: mid-band score -> Grader rejects
                GraderOutput(
                    is_sufficient=False,
                    approved_parent_ids=[],
                    reason="Need BM holiday terminology",
                ),
                # Attempt 1: QueryRewriter expands -> Grader approves
                RewriterOutput(
                    queries=["kerja lebih masa overtime public holiday hari kelepasan am"],
                    reasoning="expanded BM terms",
                ),
                GraderOutput(
                    is_sufficient=True,
                    approved_parent_ids=["hr_policy_my_p12_s0"],
                    reason="Matched Klausa 4.2",
                ),
            ],
            stream_tokens=[
                "Pekerja layak menuntut bayaran 2.0x ",
                "[hr_policy_my, page 12] ",
                "[phantom_doc:p99].",
            ],
            cache_hit_tokens=1024,
        )
        workflow = AgenticRAGWorkflow(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=_MidBandReranker(),
            llm_provider=llm,
            max_retries=2,
        )

        events = await _collect_events(
            workflow,
            question="Apa prosedur tuntutan OT kalau kerja public holiday?",
            collection_id="malaysian_enterprise_policy",
        )

        rewriter_events = [
            e
            for e in events
            if (
                e.event_type == "node_status"
                and e.node == "QueryRewriter"
                and e.status == "completed"
            )
        ]
        # Skipped on Attempt 0, ran once on Retry 1
        assert len(rewriter_events) == 1

        # Pre-emit guard must strip [phantom_doc:p99] before it ever emits as a token!
        streamed = "".join(e.delta for e in events if e.event_type == "token")
        assert "[phantom_doc:p99]" not in streamed
        assert "[hr_policy_my:p12]" in streamed

        citations_event = next(e for e in events if e.event_type == "citations")
        assert [c.citation_key for c in citations_event.citations] == ["[hr_policy_my:p12]"]

        done = next(e for e in events if e.event_type == "done")
        assert done.retries_used == 1
        assert len(done.attempt_traces) == 2  # Attempt 0 and Attempt 1 preserved!
        assert done.attempt_traces[0].attempt == 0
        assert done.attempt_traces[1].attempt == 1
        assert done.cache_hit_tokens == 1024
        assert done.refusal_triggered is False
        assert "[hr_policy_my:p12]" in done.answer
        assert "[phantom_doc:p99]" not in done.answer
    finally:
        await sqlite_repo.close()


async def test_workflow_caps_at_max_retries_2_and_emits_graceful_refusal(
    tmp_path: Path,
) -> None:
    """Verify bounded max_retries=2 halts looping and emits deterministic GracefulRefusal."""
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'wf3.db').as_posix()}")
    await sqlite_repo.init_schema()
    vector_repo = InMemoryVectorRepository()
    embedder = FakeEmbeddingProvider(dense_dim=16)
    await _seed_policy_doc(sqlite_repo, vector_repo, embedder)

    try:
        llm = FakeLLMProvider(
            structured_responses=[
                # Attempt 0 low score (< tau_low) -> Retry 1 rewrite -> Retry 2 rewrite -> Refusal
                RewriterOutput(queries=["password guest wifi"], reasoning="retry 1"),
                RewriterOutput(queries=["akses rangkaian tetamu"], reasoning="retry 2"),
            ],
            stream_tokens=["MUST NOT BE CALLED"],
        )
        workflow = AgenticRAGWorkflow(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=FakeRerankerProvider(),
            llm_provider=llm,
            max_retries=2,
        )

        events = await _collect_events(
            workflow,
            question="Apakah kata laluan Wi-Fi tetamu?",
            collection_id="malaysian_enterprise_policy",
        )

        retriever_completed = [
            e
            for e in events
            if (
                e.event_type == "node_status"
                and e.node == "HybridRetriever"
                and e.status == "completed"
            )
        ]
        # Exactly 3 retrieval cycles (attempt 0, retry 1, retry 2)
        assert len(retriever_completed) == 3

        citations_event = next(e for e in events if e.event_type == "citations")
        assert citations_event.citations == []

        done = next(e for e in events if e.event_type == "done")
        assert done.retries_used == 2
        assert len(done.attempt_traces) == 3
        assert done.refusal_triggered is True
        assert "maaf" in done.answer.lower()
        assert "MUST NOT BE CALLED" not in done.answer
    finally:
        await sqlite_repo.close()


async def test_workflow_enforces_strict_collection_isolation(tmp_path: Path) -> None:
    """Verify documents in Collection A never leak into queries targeting Collection B."""
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'wf4.db').as_posix()}")
    await sqlite_repo.init_schema()
    vector_repo = InMemoryVectorRepository()
    embedder = FakeEmbeddingProvider(dense_dim=16)
    await _seed_policy_doc(sqlite_repo, vector_repo, embedder, collection_id="col_a")
    await sqlite_repo.create_collection(
        CollectionCreate(id="col_b", name="Empty Tenant", description="Empty")
    )

    try:
        llm = FakeLLMProvider(
            structured_responses=[
                RewriterOutput(queries=["public holiday claim"], reasoning="retry 1"),
                RewriterOutput(queries=["Klausa 4.2"], reasoning="retry 2"),
            ]
        )
        workflow = AgenticRAGWorkflow(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=FakeRerankerProvider(),
            llm_provider=llm,
            max_retries=2,
        )

        events = await _collect_events(
            workflow,
            question="What is the overtime policy?",
            collection_id="col_b",
        )

        done = next(e for e in events if e.event_type == "done")
        assert done.refusal_triggered is True
        assert done.retries_used == 2
        assert "2.0x" not in done.answer
    finally:
        await sqlite_repo.close()
