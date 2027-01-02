"""Portable strengthened regression suite for Sovereign Agentic RAG v3.4.1.

Covers:
- V341-F01 Cases A-M (3-tool agentic sequence, reversed ordering, post-alias reordering,
  numeric vs canonical, same-doc multi-page, multi-collection similar terminology,
  cross-doc comparison, SQLite persistence + reload + thanks + provenance, streaming vs
  final expected identity, unfamiliar manufacturing doc, unknown/malformed aliases,
  separate Case L wrong-doc and Case M wrong-page claim-support validation).
- V341-F02 Sanitized acceptance failure reproduction (no hardcoded OS paths or private IDs).
- V341-F03 Unsupported-query CRAG retry & rerank amplification.
- V341-F04 Deterministic mid-tool cancellation with synchronization barrier.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from app.agents.agentic_runner import AgenticToolRunner
from app.agents.graph import AgenticRAGWorkflow
from app.agents.tools import AgenticToolBox
from app.agents.validators import (
    StreamingCitationGuard,
    validate_and_normalize_citations,
)
from app.providers.base import ChatMessage, StreamChunk, ToolCallChunk
from app.providers.embeddings import FakeEmbeddingProvider, ScoredParent
from app.repositories.qdrant_repo import InMemoryVectorRepository, VectorChunkUpsert
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.chat import ChatStreamRequest
from app.schemas.workspace import (
    ChildChunkRecord,
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)
from app.services.chat_service import ChatService


def _make_parent(
    *,
    parent_id: str,
    doc_id: str,
    collection_id: str,
    filename: str,
    page: int,
    content: str,
) -> ParentChunkRecord:
    return ParentChunkRecord(
        parent_id=parent_id,
        doc_id=doc_id,
        collection_id=collection_id,
        filename=filename,
        page_number=page,
        section_header=f"Section p{page}",
        breadcrumb=f"{filename} > p{page}",
        content=content,
        token_count=max(len(content.split()), 1),
    )


class _ScriptedReranker:
    """Deterministic reranker scoring by explicit parent_id -> score map."""

    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    async def rerank(
        self, query: str, parents: list[ParentChunkRecord], top_k: int = 5
    ) -> list[ScoredParent]:
        self.calls.append((query, [p.parent_id for p in parents]))
        scored = [
            ScoredParent(parent=p, score=float(self._scores.get(p.parent_id, 0.05)))
            for p in parents
        ]
        scored.sort(key=lambda sp: sp.score, reverse=True)
        return scored[:top_k]


class _ScriptedAgentLLM:
    """Deterministic LLM emitting scripted tool calls then a scripted final answer."""

    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self._steps = list(steps)
        self._idx = 0

    async def generate_structured(self, messages: Any, schema: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        reasoning_mode: str = "off",
        reasoning_effort: str = "low",
        max_output_tokens: int = 512,
    ) -> AsyncIterator[StreamChunk]:
        step = self._steps[min(self._idx, len(self._steps) - 1)]
        self._idx += 1
        if "tool_calls" in step:
            tcs = [
                ToolCallChunk(
                    id=f"call_{self._idx}_{i}",
                    index=i,
                    name=tc["name"],
                    arguments_json=json.dumps(tc["args"]),
                )
                for i, tc in enumerate(step["tool_calls"])
            ]
            yield StreamChunk(tool_calls=tcs)
            yield StreamChunk(delta="", is_final=True, prompt_tokens=100, completion_tokens=20)
        else:
            yield StreamChunk(delta=step["answer"])
            yield StreamChunk(delta="", is_final=True, prompt_tokens=150, completion_tokens=40)


async def _seed_hr_and_dr(
    tmp_path: Path,
) -> tuple[SQLiteRepository, InMemoryVectorRepository, FakeEmbeddingProvider]:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'v341.db').as_posix()}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider(dense_dim=16)

    await repo.create_collection(
        CollectionCreate(id="it_infra_sops", name="IT SOPs", description="IT")
    )
    await repo.create_collection(
        CollectionCreate(id="malaysian_enterprise_policy", name="HR Policies", description="HR")
    )

    docs_and_parents = [
        (
            "disaster_recovery_failover_runbook",
            "it_infra_sops",
            "disaster_recovery_failover_runbook.md",
            [
                _make_parent(
                    parent_id="p_dr_1",
                    doc_id="disaster_recovery_failover_runbook",
                    collection_id="it_infra_sops",
                    filename="disaster_recovery_failover_runbook.md",
                    page=1,
                    content="Tier-1 Critical workloads require "
                    "RPO <= 5 minutes and RTO <= 15 minutes.",
                ),
                _make_parent(
                    parent_id="p_dr_2",
                    doc_id="disaster_recovery_failover_runbook",
                    collection_id="it_infra_sops",
                    filename="disaster_recovery_failover_runbook.md",
                    page=2,
                    content="Tier-2 Standard workloads require RPO 24 hours and RTO 4 hours.",
                ),
            ],
        ),
        (
            "hr_employment_and_overtime_policy_my",
            "malaysian_enterprise_policy",
            "hr_employment_and_overtime_policy_my.md",
            [
                _make_parent(
                    parent_id="p_hr_1",
                    doc_id="hr_employment_and_overtime_policy_my",
                    collection_id="malaysian_enterprise_policy",
                    filename="hr_employment_and_overtime_policy_my.md",
                    page=1,
                    content="Standard office hours are 9:00 AM to 6:00 PM Monday to Friday.",
                ),
                _make_parent(
                    parent_id="p_hr_2",
                    doc_id="hr_employment_and_overtime_policy_my",
                    collection_id="malaysian_enterprise_policy",
                    filename="hr_employment_and_overtime_policy_my.md",
                    page=2,
                    content=(
                        "Klausa 4.2: Public holiday overtime is paid at 2.0x hourly rate or "
                        "replacement leave with written manager "
                        "approval within 7 working days via HRIS."
                    ),
                ),
            ],
        ),
    ]

    for doc_id, col_id, fn, parents in docs_and_parents:
        await repo.create_document(
            DocumentCreate(
                doc_id=doc_id,
                collection_id=col_id,
                filename=fn,
                doc_type="md",
                content_hash=f"hash_{doc_id}".ljust(64, "0"),
            )
        )
        await repo.upsert_parent_chunks(parents)
        await repo.update_document_status(
            doc_id, DocumentStatus.READY, page_count=len(parents), chunk_count=len(parents)
        )
        upserts = []
        for p in parents:
            upserts.append(
                VectorChunkUpsert(
                    chunk=ChildChunkRecord(
                        child_id=f"c_{p.parent_id}",
                        parent_id=p.parent_id,
                        doc_id=doc_id,
                        collection_id=col_id,
                        filename=fn,
                        page_number=p.page_number,
                        language="mixed",
                        doc_type="md",
                        breadcrumb=p.breadcrumb,
                        content=p.content,
                        token_count=40,
                    ),
                    dense_vector=(await emb.embed_dense([p.content]))[0],
                    sparse_vector=(await emb.embed_sparse([p.content]))[0],
                )
            )
        await vec.upsert_chunks(upserts)

    return repo, vec, emb


async def _run_agentic(
    repo: SQLiteRepository,
    vec: InMemoryVectorRepository,
    emb: FakeEmbeddingProvider,
    reranker: _ScriptedReranker,
    llm: _ScriptedAgentLLM,
    question: str,
) -> tuple[str, list[Any]]:
    runner = AgenticToolRunner(
        sqlite_repo=repo,
        vector_repo=vec,
        embedding_provider=emb,
        reranker_provider=reranker,
        llm_provider=llm,
        max_steps=5,
    )
    text_parts: list[str] = []
    cites: list[Any] = []
    async for ev in runner.astream_run(
        question=question,
        collection_id="auto",
        requested_scope="auto",
    ):
        if ev.event_type == "token":
            text_parts.append(ev.delta)
        elif ev.event_type == "citations":
            cites = list(ev.citations)
    return "".join(text_parts), cites


# ============================================================================
# V341-F01 STRENGTHENED PORTABLE CASES A-M
# ============================================================================


@pytest.mark.asyncio
async def test_case_A_three_tool_sequence_hr_overtime_with_dr_in_pool(tmp_path: Path) -> None:
    """Case A: Exact 3-tool sequence (list_kb_documents -> hybrid_search ->
    read_document_section)."""
    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        reranker = _ScriptedReranker(
            {"p_hr_2": 0.95, "p_dr_1": 0.40, "p_hr_1": 0.20, "p_dr_2": 0.10}
        )
        llm = _ScriptedAgentLLM(
            [
                {"tool_calls": [{"name": "list_kb_documents", "args": {}}]},
                {
                    "tool_calls": [
                        {"name": "hybrid_search", "args": {"query": "overtime public holiday"}}
                    ]
                },
                {
                    "tool_calls": [
                        {
                            "name": "read_document_section",
                            "args": {
                                "doc_id": "hr_employment_and_overtime_policy_my",
                                "page_number": 2,
                                "max_pages": 1,
                            },
                        }
                    ]
                },
                {"answer": "Kadar OT cuti umum ialah 2.0x gaji sejam mengikut Klausa 4.2 [S1]."},
            ]
        )
        answer, cites = await _run_agentic(
            repo, vec, emb, reranker, llm, "Berapa kadar OT cuti umum?"
        )
        assert "[hr_employment_and_overtime_policy_my:p2]" in answer
        assert "[disaster_recovery_failover_runbook:p1]" not in answer
        assert len(cites) == 1
        assert cites[0].doc_id == "hr_employment_and_overtime_policy_my"
        assert cites[0].page == 2
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_case_B_reversed_insertion_and_ranking_order(tmp_path: Path) -> None:
    """Case B: DR p1 ranks #1 ([S1]), HR p2 ranks #2 ([S2]); LLM cites [S2]."""
    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        reranker = _ScriptedReranker(
            {"p_dr_1": 0.85, "p_hr_2": 0.70, "p_dr_2": 0.30, "p_hr_1": 0.10}
        )
        llm = _ScriptedAgentLLM(
            [
                {
                    "tool_calls": [
                        {"name": "hybrid_search", "args": {"query": "overtime public holiday"}}
                    ]
                },
                {"answer": "Public holiday OT is 2.0x hourly rate [S2]."},
            ]
        )
        answer, cites = await _run_agentic(repo, vec, emb, reranker, llm, "Public holiday OT rate?")
        assert "[hr_employment_and_overtime_policy_my:p2]" in answer
        assert len(cites) == 1
        assert cites[0].doc_id == "hr_employment_and_overtime_policy_my"
        assert cites[0].page == 2
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_case_C_post_alias_reordering_preserves_exposed_alias(tmp_path: Path) -> None:
    """Case C: Round 1 exposes HR p2 as [S1]; Round 2 pulls DR p1 (alphabetically earlier) as [S2];
    [S1] MUST remain bound to HR p2 even after DR p1 is added later!
    """
    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        reranker = _ScriptedReranker(
            {"p_hr_2": 0.80, "p_dr_1": 0.99, "p_hr_1": 0.10, "p_dr_2": 0.10}
        )
        llm = _ScriptedAgentLLM(
            [
                {
                    "tool_calls": [
                        {
                            "name": "read_document_section",
                            "args": {
                                "doc_id": "hr_employment_and_overtime_policy_my",
                                "page_number": 2,
                                "max_pages": 1,
                            },
                        }
                    ]
                },
                {
                    "tool_calls": [
                        {
                            "name": "hybrid_search",
                            "args": {"query": "Tier-1 failover", "collection_id": "it_infra_sops"},
                        }
                    ]
                },
                {"answer": "Public holiday OT is 2.0x hourly rate [S1]."},
            ]
        )
        answer, cites = await _run_agentic(repo, vec, emb, reranker, llm, "Public holiday OT rate?")
        assert "[hr_employment_and_overtime_policy_my:p2]" in answer
        assert "[disaster_recovery_failover_runbook:p1]" not in answer
        assert len(cites) == 1
        assert cites[0].doc_id == "hr_employment_and_overtime_policy_my"
        assert cites[0].page == 2
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_case_D_and_E_numeric_alias_vs_canonical_and_same_doc_multipage(
    tmp_path: Path,
) -> None:
    """Cases D & E: Same document HR has p2 as [S1] and p1 as [S2]; [S1] must stay p2, not
    shift to p1."""
    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        reranker = _ScriptedReranker({"p_hr_2": 0.95, "p_hr_1": 0.50})
        llm = _ScriptedAgentLLM(
            [
                {
                    "tool_calls": [
                        {
                            "name": "hybrid_search",
                            "args": {
                                "query": "overtime",
                                "collection_id": "malaysian_enterprise_policy",
                            },
                        }
                    ]
                },
                {
                    "answer": "OT rate is 2.0x [S1], while "
                    "office hours are 9:00 AM to 6:00 PM [hr_employment_and_overtime_policy_my:p1]."
                },
            ]
        )
        answer, cites = await _run_agentic(
            repo, vec, emb, reranker, llm, "OT rate and office hours?"
        )
        assert "2.0x [hr_employment_and_overtime_policy_my:p2]" in answer
        assert "9:00 AM to 6:00 PM [hr_employment_and_overtime_policy_my:p1]" in answer
        assert {(c.doc_id, c.page) for c in cites} == {
            ("hr_employment_and_overtime_policy_my", 2),
            ("hr_employment_and_overtime_policy_my", 1),
        }
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_case_F_multiple_collections_similar_terminology(tmp_path: Path) -> None:
    """Case F: Two collections share SLA/overtime terminology; [S1] stays bound to top-ranked
    doc."""
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'multi_col.db').as_posix()}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider(dense_dim=16)
    try:
        await repo.create_collection(
            CollectionCreate(id="col_alpha_ops", name="Alpha Ops", description="Alpha")
        )
        await repo.create_collection(
            CollectionCreate(id="col_zeta_hr", name="Zeta HR", description="Zeta")
        )
        for col_id, doc_id, fn, pid, txt in [
            (
                "col_alpha_ops",
                "alpha_sla_guide",
                "alpha_sla_guide.md",
                "p_a1",
                "Alpha on-call SLA escalation window is 30 minutes.",
            ),
            (
                "col_zeta_hr",
                "zeta_sla_policy",
                "zeta_sla_policy.md",
                "p_z1",
                "Zeta HR payroll SLA overtime approval window is 7 working days.",
            ),
        ]:
            await repo.create_document(
                DocumentCreate(
                    doc_id=doc_id,
                    collection_id=col_id,
                    filename=fn,
                    doc_type="md",
                    content_hash=f"h_{doc_id}".ljust(64, "0"),
                )
            )
            p = _make_parent(
                parent_id=pid, doc_id=doc_id, collection_id=col_id, filename=fn, page=1, content=txt
            )
            await repo.upsert_parent_chunks([p])
            await repo.update_document_status(
                doc_id, DocumentStatus.READY, page_count=1, chunk_count=1
            )
            await vec.upsert_chunks(
                [
                    VectorChunkUpsert(
                        chunk=ChildChunkRecord(
                            child_id=f"c_{pid}",
                            parent_id=pid,
                            doc_id=doc_id,
                            collection_id=col_id,
                            filename=fn,
                            page_number=1,
                            language="en",
                            doc_type="md",
                            breadcrumb=fn,
                            content=txt,
                            token_count=20,
                        ),
                        dense_vector=(await emb.embed_dense([txt]))[0],
                        sparse_vector=(await emb.embed_sparse([txt]))[0],
                    )
                ]
            )
        reranker = _ScriptedReranker({"p_z1": 0.94, "p_a1": 0.35})
        llm = _ScriptedAgentLLM(
            [
                {
                    "tool_calls": [
                        {
                            "name": "hybrid_search",
                            "args": {"query": "payroll SLA overtime approval window"},
                        }
                    ]
                },
                {"answer": "Payroll SLA overtime approval window is 7 working days [S1]."},
            ]
        )
        answer, cites = await _run_agentic(
            repo, vec, emb, reranker, llm, "What is the payroll SLA overtime approval window?"
        )
        assert "[zeta_sla_policy:p1]" in answer
        assert "[alpha_sla_guide:p1]" not in answer
        assert len(cites) == 1 and cites[0].doc_id == "zeta_sla_policy"
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_case_G_cross_document_comparison_cites_both_correctly(tmp_path: Path) -> None:
    """Case G: Cross-document comparison citing [S1] (HR p2) and [S2] (DR p1)."""
    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        reranker = _ScriptedReranker(
            {"p_hr_2": 0.92, "p_dr_1": 0.88, "p_hr_1": 0.10, "p_dr_2": 0.10}
        )
        llm = _ScriptedAgentLLM(
            [
                {"tool_calls": [{"name": "hybrid_search", "args": {"query": "overtime and RTO"}}]},
                {"answer": "OT is 2.0x [S1], and Tier-1 RTO is <= 15 minutes [S2]."},
            ]
        )
        answer, cites = await _run_agentic(
            repo, vec, emb, reranker, llm, "Compare OT and Tier-1 RTO"
        )
        assert "2.0x [hr_employment_and_overtime_policy_my:p2]" in answer
        assert "<= 15 minutes [disaster_recovery_failover_runbook:p1]" in answer
        assert {(c.doc_id, c.page) for c in cites} == {
            ("hr_employment_and_overtime_policy_my", 2),
            ("disaster_recovery_failover_runbook", 1),
        }
    finally:
        await repo.close()


def test_sse_receipt_rejects_wrong_wire_key() -> None:
    from app.services.acceptance import citation_sources_from_sse

    with pytest.raises(ValueError, match="sources"):
        citation_sources_from_sse({"citations": []})


@pytest.mark.parametrize("mode", ["agentic", "fast"])
@pytest.mark.asyncio
async def test_case_H_sqlite_persistence_reload_thanks_and_provenance(
    tmp_path: Path, mode: str
) -> None:
    """Case H: Real ChatService grounded turn persisted to SQLite -> reload -> 'Thanks Rara' ->
    'Sumber jawapan tadi dari mana?'"""
    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        reranker = _ScriptedReranker(
            {"p_hr_2": 0.95, "p_dr_1": 0.40, "p_hr_1": 0.20, "p_dr_2": 0.10}
        )
        llm = _ScriptedAgentLLM(
            [
                {
                    "tool_calls": [
                        {"name": "hybrid_search", "args": {"query": "overtime public holiday"}}
                    ]
                },
                {"answer": "Kadar OT cuti umum ialah 2.0x gaji sejam [S1]."},
            ]
            if mode == "agentic"
            else [
                {
                    "answer": "Kadar OT cuti umum ialah 2.0x gaji sejam "
                    "[hr_employment_and_overtime_policy_my:p2]."
                }
            ]
        )
        svc = ChatService(
            sqlite_repo=repo,
            vector_repo=vec,
            embedding_provider=emb,
            reranker_provider=reranker,
            llm_providers={"LOCAL_ONPREM": llm},
            default_inference_mode="LOCAL_ONPREM",
            semantic_routing_mode="deterministic",
        )

        from app.services.acceptance import citation_sources_from_sse

        tokens = []
        events = []
        req1 = ChatStreamRequest(
            collection_id="auto",
            question="Hai, berapa kadar OT pada cuti umum mengikut polisi?",
            rag_mode=mode,
            inference_mode="LOCAL_ONPREM",
        )
        prep1 = await svc.prepare_turn(req1, visitor_id="vis_h", persist_user_message=True)
        async for frame in svc.stream_events(
            request=req1,
            collection=prep1.collection,
            session_id=prep1.session_id,
            chat_history=prep1.chat_history,
            mode=prep1.mode,
            prior_ctx=prep1.prior_ctx,
            visitor_id="vis_h",
            decision=prep1.decision,
            policy=prep1.policy,
        ):
            if frame.startswith("event: token\n"):
                tokens.append(json.loads(frame.split("data: ", 1)[1])["delta"])
            if frame.startswith("event: citations\n"):
                events.append(citation_sources_from_sse(json.loads(frame.split("data: ", 1)[1])))
        assert len(events) == 1
        sources = events[0]
        saved = (await repo.list_session_messages(prep1.session_id, visitor_id="vis_h"))[-1]
        assert saved.role == "assistant"
        assert saved.content == "".join(tokens)
        assert "[hr_employment_and_overtime_policy_my:p2]" in saved.content
        assert "disaster_recovery_failover_runbook" not in saved.content
        assert sources == saved.citations
        assert [(c["doc_id"], c["page"]) for c in sources] == [
            ("hr_employment_and_overtime_policy_my", 2)
        ]

        # Turn 2: Brief gratitude interruption
        req2 = ChatStreamRequest(
            collection_id="auto",
            session_id=prep1.session_id,
            question="Thanks Rara!",
            rag_mode="fast",
            inference_mode="LOCAL_ONPREM",
        )
        prep2 = await svc.prepare_turn(req2, visitor_id="vis_h", persist_user_message=True)
        async for _ in svc.stream_events(
            request=req2,
            collection=prep2.collection,
            session_id=prep2.session_id,
            chat_history=prep2.chat_history,
            mode=prep2.mode,
            prior_ctx=prep2.prior_ctx,
            visitor_id="vis_h",
            decision=prep2.decision,
            policy=prep2.policy,
        ):
            pass

        # Turn 3: Reload from SQLite and ask provenance
        req3 = ChatStreamRequest(
            collection_id="auto",
            session_id=prep1.session_id,
            question="Sumber jawapan tadi dari mana?",
            rag_mode="fast",
            inference_mode="LOCAL_ONPREM",
        )
        prep3 = await svc.prepare_turn(req3, visitor_id="vis_h", persist_user_message=True)
        tokens3: list[str] = []
        async for frame in svc.stream_events(
            request=req3,
            collection=prep3.collection,
            session_id=prep3.session_id,
            chat_history=prep3.chat_history,
            mode=prep3.mode,
            prior_ctx=prep3.prior_ctx,
            visitor_id="vis_h",
            decision=prep3.decision,
            policy=prep3.policy,
        ):
            if frame.startswith("event: token\n"):
                payload = json.loads(frame.split("data: ", 1)[1])
                tokens3.append(payload["delta"])
        prov_reply = "".join(tokens3)
        assert "hr_employment_and_overtime_policy_my.md" in prov_reply
        assert "Page 2" in prov_reply
        assert "disaster_recovery_failover_runbook" not in prov_reply
    finally:
        await repo.close()


def test_case_I_streaming_and_final_resolve_expected_evidence_identity() -> None:
    """Case I: Explicitly assert expected evidence identity via turn-scoped EvidenceSnapshot."""
    from app.agents.evidence_registry import EvidenceRegistry

    p_hr = _make_parent(
        parent_id="p_hr_2",
        doc_id="hr_policy",
        collection_id="hr",
        filename="hr.md",
        page=2,
        content="Public holiday overtime is 2.0x hourly rate.",
    )
    p_dr = _make_parent(
        parent_id="p_dr_1",
        doc_id="dr_runbook",
        collection_id="it",
        filename="dr.md",
        page=1,
        content="Tier-1 RTO is 15 minutes.",
    )
    # Caller exposed p_hr first ([1]), then p_dr ([2]); both MUST resolve [1] -> hr_policy:p2
    ordered_parents = [ScoredParent(parent=p_hr, score=0.95), ScoredParent(parent=p_dr, score=0.40)]
    snap = EvidenceRegistry.from_allowed_parents(ordered_parents, prefix="", preserve_order=True)
    guard = StreamingCitationGuard(ordered_parents, evidence_snapshot=snap)
    streamed = guard.feed("OT is 2.0x [1].") + guard.flush()
    finalized, cites = validate_and_normalize_citations(
        "OT is 2.0x [1].", ordered_parents, evidence_snapshot=snap
    )
    assert streamed.strip() == finalized
    assert "[hr_policy:p2]" in streamed
    assert "[dr_runbook:p1]" not in streamed
    assert len(cites) == 1 and cites[0].doc_id == "hr_policy" and cites[0].page == 2


@pytest.mark.asyncio
async def test_case_J_unfamiliar_manufacturing_document_alias_integrity(tmp_path: Path) -> None:
    """Case J: Unfamiliar manufacturing docs ('zqx900_manual' vs 'alpha_safety_guide')."""
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'unfam.db').as_posix()}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider(dense_dim=16)
    try:
        await repo.create_collection(
            CollectionCreate(id="plant_ops", name="Plant Ops", description="Plant")
        )
        for doc_id, fn, pid, txt in [
            ("alpha_safety_guide", "alpha_safety_guide.md", "p_a1", "Wear hard hat in Zone A."),
            (
                "zqx900_manual",
                "zqx900_manual.md",
                "p_z1",
                "ZQX-900 thermal cutoff triggers at 85C via switch S4.",
            ),
        ]:
            await repo.create_document(
                DocumentCreate(
                    doc_id=doc_id,
                    collection_id="plant_ops",
                    filename=fn,
                    doc_type="md",
                    content_hash=f"h_{doc_id}".ljust(64, "0"),
                )
            )
            p = _make_parent(
                parent_id=pid,
                doc_id=doc_id,
                collection_id="plant_ops",
                filename=fn,
                page=1,
                content=txt,
            )
            await repo.upsert_parent_chunks([p])
            await repo.update_document_status(
                doc_id, DocumentStatus.READY, page_count=1, chunk_count=1
            )
            await vec.upsert_chunks(
                [
                    VectorChunkUpsert(
                        chunk=ChildChunkRecord(
                            child_id=f"c_{pid}",
                            parent_id=pid,
                            doc_id=doc_id,
                            collection_id="plant_ops",
                            filename=fn,
                            page_number=1,
                            language="en",
                            doc_type="md",
                            breadcrumb=fn,
                            content=txt,
                            token_count=20,
                        ),
                        dense_vector=(await emb.embed_dense([txt]))[0],
                        sparse_vector=(await emb.embed_sparse([txt]))[0],
                    )
                ]
            )
        reranker = _ScriptedReranker({"p_z1": 0.96, "p_a1": 0.20})
        llm = _ScriptedAgentLLM(
            [
                {"tool_calls": [{"name": "hybrid_search", "args": {"query": "ZQX-900 cutoff"}}]},
                {"answer": "The ZQX-900 thermal cutoff triggers at 85C [S1]."},
            ]
        )
        answer, cites = await _run_agentic(repo, vec, emb, reranker, llm, "ZQX-900 thermal cutoff?")
        assert "[zqx900_manual:p1]" in answer
        assert "[alpha_safety_guide:p1]" not in answer
        assert len(cites) == 1 and cites[0].doc_id == "zqx900_manual"
    finally:
        await repo.close()


def test_case_K_unknown_missing_and_malformed_aliases_fail_safely() -> None:
    """Case K: Unknown [S99], [99], unauthorized [deleted_doc:p1], malformed [S0] must never
    map to first doc."""
    p_hr2 = _make_parent(
        parent_id="p_hr_2",
        doc_id="hr_employment_and_overtime_policy_my",
        collection_id="malaysian_enterprise_policy",
        filename="hr_employment_and_overtime_policy_my.md",
        page=2,
        content="Klausa 4.2: Public holiday overtime is paid at 2.0x hourly rate.",
    )
    cleaned, cites = validate_and_normalize_citations(
        "OT is 2.0x [hr_employment_and_overtime_policy_my:p2]. "
        "Bonus is 10x [S99] [99] [S0] [deleted_doc:p1].",
        [ScoredParent(parent=p_hr2, score=0.95)],
    )
    assert "[S99]" not in cleaned
    assert "[99]" not in cleaned
    assert "[S0]" not in cleaned
    assert "[deleted_doc:p1]" not in cleaned
    assert [c.doc_id for c in cites] == ["hr_employment_and_overtime_policy_my"]


def test_case_L_explicit_wrong_document_citation_rejected() -> None:
    """Case L (separate): Correct HR 2.0x OT fact paired with explicit wrong authorized doc
    (DR p1)."""
    p_dr = _make_parent(
        parent_id="p_dr_1",
        doc_id="disaster_recovery_failover_runbook",
        collection_id="it",
        filename="dr.md",
        page=1,
        content="Tier-1 Critical workloads require RPO <= 5 minutes and RTO <= 15 minutes.",
    )
    cleaned, cites = validate_and_normalize_citations(
        "Public holiday overtime is 2.0x hourly rate [disaster_recovery_failover_runbook:p1].",
        [ScoredParent(parent=p_dr, score=0.50)],
    )
    assert cites == [], f"Expected wrong-doc citation to be rejected, got {cites} in {cleaned}"
    assert "[disaster_recovery_failover_runbook:p1]" not in cleaned


def test_case_M_explicit_wrong_page_citation_rejected() -> None:
    """Case M (separate): Correct HR 2.0x OT fact paired with wrong page of same doc (HR p1
    office hours)."""
    p_hr1 = _make_parent(
        parent_id="p_hr_1",
        doc_id="hr_employment_and_overtime_policy_my",
        collection_id="hr",
        filename="hr.md",
        page=1,
        content="Standard office hours are 9:00 AM to 6:00 PM Monday to Friday.",
    )
    cleaned, cites = validate_and_normalize_citations(
        "Public holiday overtime is 2.0x hourly rate [hr_employment_and_overtime_policy_my:p1].",
        [ScoredParent(parent=p_hr1, score=0.50)],
    )
    assert cites == [], f"Expected wrong-page citation to be rejected, got {cites} in {cleaned}"
    assert "[hr_employment_and_overtime_policy_my:p1]" not in cleaned


# ============================================================================
# V341-F03: UNSUPPORTED QUESTION CRAG RETRY & RERANK AMPLIFICATION
# ============================================================================


@pytest.mark.asyncio
async def test_v341_f03_unsupported_query_bounded_exhausted_search(tmp_path: Path) -> None:
    """Unsupported query on 2-collection workspace must not run redundant all-collections +
    double-rerank."""
    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        reranker = _ScriptedReranker(
            {"p_dr_1": 0.02, "p_dr_2": 0.01, "p_hr_1": 0.03, "p_hr_2": 0.02}
        )

        class _FakeRewriterLLM:
            async def generate_structured(self, messages: Any, schema: Any, **kwargs: Any) -> Any:
                return schema(
                    queries=[
                        "space tourism travel reimbursement limit",
                        "official space travel expense",
                    ],
                    reasoning="broaden",
                )

            async def stream_answer(self, *a: Any, **kw: Any) -> AsyncIterator[StreamChunk]:
                yield StreamChunk(delta="", is_final=True)

        wf = AgenticRAGWorkflow(
            sqlite_repo=repo,
            vector_repo=vec,
            embedding_provider=emb,
            reranker_provider=reranker,
            llm_provider=_FakeRewriterLLM(),
            max_retries=2,
        )
        attempts = 0
        refused = False
        async for ev in wf.astream_run(
            question="What is the company's official reimbursement limit for space tourism travel?",
            collection_id="malaysian_enterprise_policy",
            requested_scope="auto",
        ):
            if (
                ev.event_type == "node_status"
                and ev.node == "CrossEncoderReranker"
                and ev.status == "completed"
            ):
                attempts += 1
            elif ev.event_type == "done":
                refused = ev.refusal_triggered

        assert refused is True
        assert attempts <= 2 and len(reranker.calls) <= 2, (
            f"V341-F03 amplification: {attempts} CRAG attempts, "
            f"{len(reranker.calls)} reranker calls: "
            f"{[(q[:35], len(pids)) for q, pids in reranker.calls]}"
        )
    finally:
        await repo.close()


# ============================================================================
# V341-F04: DETERMINISTIC MID-TOOL CANCELLATION WITH BARRIER
# ============================================================================


@pytest.mark.asyncio
async def test_v341_f04_deterministic_mid_tool_cancellation_stops_further_execution(
    tmp_path: Path,
) -> None:
    """Cancellation DURING an actively executing delayed tool propagates CancelledError and
    halts queued tool."""
    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        tool_started = asyncio.Event()
        tool_cancelled = asyncio.Event()
        second_tool_called = False
        orig_execute = AgenticToolBox.execute

        async def _delayed_execute(
            self: AgenticToolBox, tool_name: str, arguments: dict[str, Any]
        ) -> str:
            nonlocal second_tool_called
            if tool_name == "hybrid_search":
                tool_started.set()
                try:
                    await asyncio.sleep(30.0)
                except asyncio.CancelledError:
                    tool_cancelled.set()
                    raise
            if tool_name == "read_document_section":
                second_tool_called = True
            return await orig_execute(self, tool_name, arguments)

        AgenticToolBox.execute = _delayed_execute  # type: ignore[method-assign]
        try:
            reranker = _ScriptedReranker({"p_hr_2": 0.95})
            llm = _ScriptedAgentLLM(
                [
                    {
                        "tool_calls": [
                            {"name": "hybrid_search", "args": {"query": "overtime"}},
                            {
                                "name": "read_document_section",
                                "args": {
                                    "doc_id": "hr_employment_and_overtime_policy_my",
                                    "page_number": 2,
                                },
                            },
                        ]
                    },
                    {"answer": "Should never be reached."},
                ]
            )
            runner = AgenticToolRunner(
                sqlite_repo=repo,
                vector_repo=vec,
                embedding_provider=emb,
                reranker_provider=reranker,
                llm_provider=llm,
                max_steps=3,
            )
            gen = runner.astream_run(
                question="Overtime?", collection_id="auto", requested_scope="auto"
            )

            async def _consume() -> None:
                async for _ in gen:
                    pass

            task = asyncio.create_task(_consume())
            await asyncio.wait_for(tool_started.wait(), timeout=5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await gen.aclose()

            assert tool_cancelled.is_set()
            assert not second_tool_called
        finally:
            AgenticToolBox.execute = orig_execute  # type: ignore[method-assign]
    finally:
        await repo.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("thanks", [False, True])
@pytest.mark.parametrize(
    "source_query",
    [
        "Where did you get that?",
        "Sumber jawapan tadi dari mana?",
        "What is the source of the previous answer?",
    ],
)
@pytest.mark.parametrize("mode", ["fast", "agentic"])
async def test_opr_after_dr_does_not_inherit_source(
    tmp_path: Path, thanks: bool, source_query: str, mode: str
) -> None:
    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        dr = "disaster_recovery_failover_runbook"
        steps = []
        if mode == "agentic":
            steps.append(
                {"tool_calls": [{"name": "hybrid_search", "args": {"query": "Tier-1 RPO"}}]}
            )
        steps.append({"answer": f"RPO <= 5 minutes [{dr}:p1]."})
        llm = _ScriptedAgentLLM(steps)
        svc = ChatService(
            sqlite_repo=repo,
            vector_repo=vec,
            embedding_provider=emb,
            reranker_provider=_ScriptedReranker({"p_dr_1": 0.99}),
            llm_providers={"LOCAL_ONPREM": llm},
            default_inference_mode="LOCAL_ONPREM",
            semantic_routing_mode="hybrid",
        )
        sid = None
        questions = [
            "What is the Tier-1 disaster recovery RPO?",
            "hai boleh bagitau pasal opr semasa tak?",
            "berkenaan dengan opr. tahu kan opr?",
            *(["Thanks Rara!"] if thanks else []),
            source_query,
        ]
        for i, question in enumerate(questions):
            req = ChatStreamRequest(
                collection_id="auto", session_id=sid, question=question, rag_mode=mode
            )
            prep = await svc.prepare_turn(req, visitor_id="vis_opr", persist_user_message=True)
            sid = prep.session_id
            frames = [
                f
                async for f in svc.stream_events(
                    request=req,
                    collection=prep.collection,
                    session_id=sid,
                    chat_history=prep.chat_history,
                    mode=prep.mode,
                    prior_ctx=prep.prior_ctx,
                    visitor_id="vis_opr",
                    decision=prep.decision,
                    policy=prep.policy,
                )
            ]
            msg = (await repo.list_session_messages(sid, visitor_id="vis_opr"))[-1]
            if not i:
                assert msg.citations and msg.citations[0]["doc_id"] == dr
                calls = llm._idx
                continue
            assert llm._idx == calls
            assert dr not in "".join(frames)
            assert not msg.citations and dr not in msg.content
            assert msg.source_message_id is None
            if question == source_query:
                done = next(
                    json.loads(f.split("data: ", 1)[1])
                    for f in frames
                    if f.startswith("event: done")
                )
                assert done["telemetry"]["evidence_source"] == "none"
            if i == 2:
                assert "overnight policy rate" in msg.content.lower()
    finally:
        await repo.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    "Ya, OPR ialah Over Time Payment [S1].",
    "Ya, polisi ini menyebut Overnight Policy Rate (OPR).",
    "2.0x gaji sejam",
])
async def test_agentic_unsupported_or_untagged_claim(tmp_path, answer):
    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        llm = _ScriptedAgentLLM([
            {"tool_calls": [
                {"name": "hybrid_search", "args": {"query": "overtime public holiday"}}
            ]},
            {"answer": answer},
        ])
        question = ("Polisi HR kita ada sebut OPR tak?" if "OPR" in answer
                    else "Berapa kadar OT pada cuti umum?")
        text, cites = await _run_agentic(
            repo, vec, emb, _ScriptedReranker({"p_hr_2": .99}), llm, question
        )
        assert text.strip() and not cites
        assert not any(s in text for s in ("Over Time Payment", "Overnight Policy Rate", "2.0x"))
    finally:
        await repo.close()


@pytest.mark.parametrize(("answer", "valid"), [
    ("OPR ialah Over Time Payment [S1].", False),
    ("The policy mentions XYZ [S1].", False),
    ("XYZ is mentioned [S1].", False),
    ("OPR ialah over time payment [S1].", False),
    ("OPR (Over Time Payment) [S1].", False),
    ("Over Time Payment (OPR) [S1].", False),
    ("OPR stands for Other Policy Rates [S1].", False),
    ("Ya, polisi menyebut Overnight Policy Rate (OPR).", False),
    ("2.0x gaji sejam", False),
    ("Ya, polisi menyebut Overnight Policy Rate (OPR) [S1].", True),
    ("OPR stands for Overnight Policy Rate [S1].", True),
    ("Overtime pays 2.0x the hourly rate.", True),
])
def test_grounding_before_stream_and_reload(answer, valid):
    from app.agents.validators import StreamingCitationGuard, validate_and_normalize_citations

    p = _make_parent(parent_id="x", doc_id="doc", collection_id="test",
                     filename="doc.md", page=1,
                     content="Overnight Policy Rate (OPR). Overtime pays 2.0x the hourly rate.")
    answer = answer.replace("[S1]", "[1]")
    guard = StreamingCitationGuard([p])
    streamed = "".join(guard.feed(ch) for ch in answer) + guard.flush()
    final, items = validate_and_normalize_citations(answer, [p])
    assert streamed.strip() == final
    assert bool(final) == valid
    assert bool(items) == (valid and "[1]" in answer)


def test_hedged_speculative_acronym_expansion_blocked_generically() -> None:
    """Counterexample #1 (generic): hedged speculative acronym expansions must not leak."""
    from app.agents.validators import StreamingCitationGuard, validate_and_normalize_citations

    p_hr = _make_parent(
        parent_id="p_hr",
        doc_id="policy_doc",
        collection_id="col_a",
        filename="policy_doc.md",
        page=2,
        content="Overtime on public holidays is paid at 2.0x hourly wage.",
    )
    hedged_bm = (
        'Tidak ada sebutan khusus "OPR" dalam dokumen ini.\n'
        'Walau bagaimanapun, istilah "OPR" mungkin merujuk kepada konsep lain '
        "seperti *Overpayment Remuneration* atau akronim dalaman."
    )
    guard = StreamingCitationGuard([p_hr])
    streamed = "".join(guard.feed(ch) for ch in hedged_bm) + guard.flush()
    final, _ = validate_and_normalize_citations(hedged_bm, [p_hr])
    assert streamed.strip() == final
    assert "Overpayment Remuneration" not in final
    assert 'Tidak ada sebutan khusus "OPR"' in final

    hedged_unfamiliar = (
        'The manual does not mention "ZQX".\n'
        'However, "ZQX" might refer to *Zero Quota Xray* in other teams.'
    )
    final_u, _ = validate_and_normalize_citations(hedged_unfamiliar, [p_hr])
    assert "Zero Quota Xray" not in final_u
    assert 'does not mention "ZQX"' in final_u


def test_malformed_filename_only_bracket_rejected_as_proof() -> None:
    """Counterexample #2: [filename.md] without :pN must be stripped, never kept as proof."""
    from app.agents.validators import validate_and_normalize_citations

    p_tr = _make_parent(
        parent_id="p_tr",
        doc_id="treasury_opr_policy",
        collection_id="treasury",
        filename="treasury_opr_policy.md",
        page=2,
        content=(
            "Treasury reviews internal staff loan reference spreads whenever the "
            "Overnight Policy Rate (OPR) changes, applying a 15-day notice window."
        ),
    )
    raw = (
        "Menurut dokumen [treasury_opr_policy.md] yang tersedia:\n"
        "- Treasury menyemak kadar pinjaman rujukan staf setiap kali OPR berubah."
    )
    final, cites = validate_and_normalize_citations(raw, [p_tr])
    assert "[treasury_opr_policy.md]" not in final
    assert not cites


@pytest.mark.asyncio
async def test_agentic_bounded_citation_repair_succeeds_and_falls_back_safely(
    tmp_path: Path,
) -> None:
    """Agentic runner permits 1 bounded repair on uncited factual answers, else honest refusal."""
    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        # Case A: First synthesis omits inline alias, 1 bounded repair call adds [S1] -> PASS
        llm_repair_ok = _ScriptedAgentLLM(
            [
                {
                    "tool_calls": [
                        {"name": "hybrid_search", "args": {"query": "overtime public holiday"}}
                    ]
                },
                {
                    "answer": (
                        "Menurut dokumen [hr_employment_and_overtime_policy_my.md], "
                        "kadar OT ialah 2.0x."
                    )
                },
                {"answer": "Kadar OT pada cuti umum ialah 2.0x gaji sejam [S1]."},
            ]
        )
        text_ok, cites_ok = await _run_agentic(
            repo, vec, emb, _ScriptedReranker({"p_hr_2": 0.99}), llm_repair_ok,
            "Berapa kadar OT pada cuti umum?",
        )
        assert "[hr_employment_and_overtime_policy_my:p2]" in text_ok
        assert [c.doc_id for c in cites_ok] == ["hr_employment_and_overtime_policy_my"]

        # Case B: Repair still omits valid inline citation -> honest graceful refusal
        llm_repair_fail = _ScriptedAgentLLM(
            [
                {
                    "tool_calls": [
                        {"name": "hybrid_search", "args": {"query": "overtime public holiday"}}
                    ]
                },
                {
                    "answer": (
                        "Menurut dokumen [hr_employment_and_overtime_policy_my.md], "
                        "kadar OT berlaku."
                    )
                },
                {"answer": "Kadar OT berlaku untuk pekerja."},
            ]
        )
        text_fail, cites_fail = await _run_agentic(
            repo, vec, emb, _ScriptedReranker({"p_hr_2": 0.99}), llm_repair_fail,
            "Berapa kadar OT pada cuti umum?",
        )
        assert not cites_fail
        assert "Kadar OT berlaku untuk pekerja" not in text_fail
    finally:
        await repo.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("draft", "truncated", "keep"), [
    ("The policy guarantees free housing.", True, False),
    ("I cannot verify transport. The policy guarantees free housing.", False, False),
    ("Public holiday overtime is 2.0x [S1]. The policy guarantees free housing.", False, True),
    ('Public holiday overtime is 2.0x [S1]. Istilah "OPR" mungkin merujuk kepada '
     '*overpayment remuneration*.', False, True),
    ("Public holiday overtime is 2.0x [S1]. Free housing is guaranteed", True, True),
])
async def test_claim_boundaries_in_tool_synthesis(tmp_path, draft, truncated, keep):
    class Model(_ScriptedAgentLLM):
        async def stream_answer(self, messages, **kwargs):
            async for chunk in super().stream_answer(messages, **kwargs):
                if truncated and chunk.is_final and self._idx == 2:
                    chunk = chunk.model_copy(update={"truncated": True})
                yield chunk

    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        model = Model([
            {"tool_calls": [{"name": "hybrid_search", "args": {"query": "holiday overtime"}}]},
            {"answer": draft},
        ])
        text, cites = await _run_agentic(
            repo, vec, emb, _ScriptedReranker({"p_hr_2": .99}), model,
            "What benefits does the policy provide?",
        )
        assert text and "housing" not in text and "overpayment" not in text
        assert bool(cites) == keep == ("2.0x" in text)
        if truncated:
            assert model._idx == 2 and "output token limit" in text
    finally:
        await repo.close()


@pytest.mark.parametrize("extra", [
    " Free parking is guaranteed.",
    " Semua pelawat mendapat kupon makan.",
    " dan pengunjung boleh masuk percuma.",
    " — the building is open on Sundays.",
    ' Istilah "LPR" mungkin merujuk kepada *lunar pulse relay*.',
])
def test_stream_claim_isolation_on_unfamiliar_domain(extra):
    from app.agents.validators import StreamingCitationGuard, validate_and_normalize_citations

    p = _make_parent(parent_id="m", doc_id="marina", collection_id="fleet", filename="berth.md",
                     page=3, content="The marina accepts bookings throughout the year.")
    claim = "Tempahan marina dibuka sepanjang tahun [1]"
    raw = claim + extra
    expected = "Tempahan marina dibuka sepanjang tahun [marina:p3]"
    guard = StreamingCitationGuard([p])
    streamed = "".join(guard.feed(c) for c in raw) + guard.flush()
    text, refs = validate_and_normalize_citations(raw, [p])
    assert streamed == text
    assert text.rstrip(". ") == expected and len(refs) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_repair_settles_once_even_on_stop(tmp_path, cancel):
    from app.agents.token_budget import TokenBudgetLedger

    entered = asyncio.Event()
    ledger = TokenBudgetLedger(request_budget=32000)

    class RepairModel(_ScriptedAgentLLM):
        async def stream_answer(self, messages, **kwargs):
            if self._idx == 2:
                entered.set()
                if cancel:
                    await asyncio.Event().wait()
                yield StreamChunk(delta="OT is 2.0x [S1].", is_final=True, prompt_tokens=40,
                                  completion_tokens=10, cache_hit_tokens=12)
                return
            async for chunk in super().stream_answer(messages, **kwargs):
                yield chunk

    repo, vec, emb = await _seed_hr_and_dr(tmp_path)
    try:
        model = RepairModel([
            {"tool_calls": [{"name": "hybrid_search", "args": {"query": "holiday overtime"}}]},
            {"answer": "No alias here."},
        ])
        runner = AgenticToolRunner(
            sqlite_repo=repo, vector_repo=vec, embedding_provider=emb,
            reranker_provider=_ScriptedReranker({"p_hr_2": .99}), llm_provider=model,
        )

        async def collect():
            return [event async for event in runner.astream_run(
                question="What is the overtime rate?", collection_id="auto",
                requested_scope="auto", budget_ledger=ledger,
            )]

        task = asyncio.create_task(collect())
        await asyncio.wait_for(entered.wait(), timeout=10)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert any("2.0x" in (ev.delta or "") for ev in await task if ev.event_type == "token")
        assert ledger.unresolved_reservations == 0
        repair, = [e for e in ledger.entries if e.stage == "citation_repair"]
        assert repair.outcome == ("interrupted" if cancel else "completed")
        assert repair.cached_input_tokens == (0 if cancel else 12)
        assert repair.settled_tokens == (repair.reserved_tokens if cancel else 50)
    finally:
        await repo.close()


@pytest.mark.parametrize("phrase", ["lunar pulse relay", "Lunar Pulse Relay"])
def test_alias_does_not_license_invented_expansion(phrase):
    p = _make_parent(parent_id="r", doc_id="marine", collection_id="instruments",
                     filename="marine.md", page=4,
                     content="LPR is the label printed on the receiver.")
    claim = f'Istilah "LPR" mungkin merujuk kepada *{phrase}* [1].'
    assert validate_and_normalize_citations(claim, [p]) == ("", [])
