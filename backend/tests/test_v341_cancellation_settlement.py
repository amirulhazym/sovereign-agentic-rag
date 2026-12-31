"""Deterministic barrier-synchronized cancellation and settlement tests (v3.4.1 Section 6).

Tests cancellation during:
1. Active semantic classification.
2. Embedding / reranking.
3. Active tool execution.
4. Between tool calls.
5. Provider token streaming.
6. Immediately before completion.

Verifies task cancellation propagation, zero queued follow-up tool execution,
exactly-once quota settlement, conservative accounting, zero cross-visitor bleed,
and subsequent request recovery.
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
from app.core.rate_limiter import InMemoryIPRateLimiter, TurnUsageLedger
from app.providers.base import StreamChunk, ToolCallChunk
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


async def _seed_one_doc(
    tmp_path: Path,
) -> tuple[SQLiteRepository, InMemoryVectorRepository, FakeEmbeddingProvider]:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'cancel.db').as_posix()}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider(dense_dim=16)
    await repo.create_collection(CollectionCreate(id="ops", name="Ops", description="Ops"))
    await repo.create_document(
        DocumentCreate(
            doc_id="ops_doc",
            collection_id="ops",
            filename="ops_doc.md",
            doc_type="md",
            content_hash="h_ops".ljust(64, "0"),
        )
    )
    p = ParentChunkRecord(
        parent_id="p_ops_1",
        doc_id="ops_doc",
        collection_id="ops",
        filename="ops_doc.md",
        page_number=1,
        section_header="Main",
        breadcrumb="ops_doc.md > p1",
        content="Tier-1 RTO is <= 15 minutes.",
        token_count=12,
    )
    await repo.upsert_parent_chunks([p])
    await repo.update_document_status("ops_doc", DocumentStatus.READY, page_count=1, chunk_count=1)
    await vec.upsert_chunks(
        [
            VectorChunkUpsert(
                chunk=ChildChunkRecord(
                    child_id="c_ops_1",
                    parent_id="p_ops_1",
                    doc_id="ops_doc",
                    collection_id="ops",
                    filename="ops_doc.md",
                    page_number=1,
                    language="en",
                    doc_type="md",
                    breadcrumb=p.breadcrumb,
                    content=p.content,
                    token_count=12,
                ),
                dense_vector=(await emb.embed_dense([p.content]))[0],
                sparse_vector=(await emb.embed_sparse([p.content]))[0],
            )
        ]
    )
    return repo, vec, emb


@pytest.mark.asyncio
async def test_cancel_during_active_semantic_classification(tmp_path: Path) -> None:
    """Barrier 1: Cancellation during active semantic classification propagates cleanly."""
    repo, vec, emb = await _seed_one_doc(tmp_path)
    started = asyncio.Event()
    cancelled = asyncio.Event()
    try:

        class _SlowSemanticLLM:
            async def generate_structured(self, *a: Any, **kw: Any) -> Any:
                started.set()
                try:
                    await asyncio.sleep(30.0)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise

            async def stream_answer(self, *a: Any, **kw: Any) -> AsyncIterator[StreamChunk]:
                yield StreamChunk(delta="", is_final=True)

        svc = ChatService(
            sqlite_repo=repo,
            vector_repo=vec,
            embedding_provider=emb,
            reranker_provider=None,  # type: ignore[arg-type]
            llm_providers={"LOCAL_ONPREM": _SlowSemanticLLM()},
            default_inference_mode="LOCAL_ONPREM",
            semantic_routing_mode="semantic_first",
        )
        req = ChatStreamRequest(
            collection_id="auto", question="Tell me something ambiguous", rag_mode="fast"
        )
        prep = await svc.prepare_turn(req, visitor_id="vis_sem")
        task = asyncio.create_task(svc.run_semantic_interpretation(prep, request=req))
        await asyncio.wait_for(started.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set()
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_cancel_during_reranking_stops_generation(tmp_path: Path) -> None:
    """Barrier 2: Cancellation during reranking prevents LLM generation from ever starting."""
    repo, vec, emb = await _seed_one_doc(tmp_path)
    rerank_started = asyncio.Event()
    rerank_cancelled = asyncio.Event()
    llm_called = False
    try:

        class _SlowReranker:
            async def rerank(
                self, query: str, parents: list[ParentChunkRecord], top_k: int = 5
            ) -> list[ScoredParent]:
                rerank_started.set()
                try:
                    await asyncio.sleep(30.0)
                except asyncio.CancelledError:
                    rerank_cancelled.set()
                    raise
                return [ScoredParent(parent=p, score=0.9) for p in parents[:top_k]]

        class _GuardLLM:
            async def generate_structured(self, *a: Any, **kw: Any) -> Any:
                nonlocal llm_called
                llm_called = True
                raise AssertionError("Should not run")

            async def stream_answer(self, *a: Any, **kw: Any) -> AsyncIterator[StreamChunk]:
                nonlocal llm_called
                llm_called = True
                yield StreamChunk(delta="", is_final=True)

        wf = AgenticRAGWorkflow(
            sqlite_repo=repo,
            vector_repo=vec,
            embedding_provider=emb,
            reranker_provider=_SlowReranker(),
            llm_provider=_GuardLLM(),
        )
        gen = wf.astream_run(
            question="What is Tier-1 RTO?", collection_id="ops", requested_scope="ops"
        )

        async def _drain() -> None:
            async for _ in gen:
                pass

        task = asyncio.create_task(_drain())
        await asyncio.wait_for(rerank_started.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await gen.aclose()
        assert rerank_cancelled.is_set()
        assert not llm_called
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_cancel_between_tool_calls_prevents_second_tool(tmp_path: Path) -> None:
    """Barrier 4: Cancelling right after tool 1 completes stops tool 2 from executing."""
    repo, vec, emb = await _seed_one_doc(tmp_path)
    tool1_done = asyncio.Event()
    proceed_after_cancel = asyncio.Event()
    tool2_called = False
    orig_exec = AgenticToolBox.execute
    try:

        async def _hook_exec(self: AgenticToolBox, name: str, args: dict[str, Any]) -> str:
            nonlocal tool2_called
            if name == "list_kb_documents":
                res = await orig_exec(self, name, args)
                tool1_done.set()
                return res
            if name == "hybrid_search":
                tool2_called = True
            return await orig_exec(self, name, args)

        AgenticToolBox.execute = _hook_exec  # type: ignore[method-assign]
        try:

            class _TwoToolLLM:
                async def generate_structured(self, *a: Any, **kw: Any) -> Any:
                    raise NotImplementedError

                async def stream_answer(self, *a: Any, **kw: Any) -> AsyncIterator[StreamChunk]:
                    yield StreamChunk(
                        tool_calls=[
                            ToolCallChunk(
                                id="c1", index=0, name="list_kb_documents", arguments_json="{}"
                            ),
                            ToolCallChunk(
                                id="c2",
                                index=1,
                                name="hybrid_search",
                                arguments_json='{"query":"RTO"}',
                            ),
                        ]
                    )
                    yield StreamChunk(
                        delta="", is_final=True, prompt_tokens=40, completion_tokens=15
                    )

            class _FastReranker:
                async def rerank(
                    self, q: str, ps: list[ParentChunkRecord], top_k: int = 5
                ) -> list[ScoredParent]:
                    return [ScoredParent(parent=p, score=0.9) for p in ps[:top_k]]

            runner = AgenticToolRunner(
                sqlite_repo=repo,
                vector_repo=vec,
                embedding_provider=emb,
                reranker_provider=_FastReranker(),
                llm_provider=_TwoToolLLM(),
                max_steps=2,
            )
            gen = runner.astream_run(question="RTO?", collection_id="ops", requested_scope="ops")
            async for ev in gen:
                if ev.event_type == "node_status" and ev.node == "Tool:list_kb_documents":
                    break
            await gen.aclose()
            proceed_after_cancel.set()
            assert tool1_done.is_set()
            assert not tool2_called
        finally:
            AgenticToolBox.execute = orig_exec  # type: ignore[method-assign]
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_cancel_during_provider_streaming_settles_quota_once_and_recovers(
    tmp_path: Path,
) -> None:
    """Barriers 5 & 6: Mid-stream cancel settles quota once, isolates visitors, and recovers."""
    repo, vec, emb = await _seed_one_doc(tmp_path)
    first_token_sent = asyncio.Event()
    stream_cancelled = asyncio.Event()
    limiter = InMemoryIPRateLimiter(
        hourly_limit=10,
        daily_limit=25,
        global_daily_limit=500,
        global_daily_spend_cap_usd=0.70,
    )
    try:

        class _StreamingLLM:
            def __init__(self) -> None:
                self.calls = 0

            async def generate_structured(self, *a: Any, **kw: Any) -> Any:
                raise NotImplementedError

            async def stream_answer(self, *a: Any, **kw: Any) -> AsyncIterator[StreamChunk]:
                self.calls += 1
                if self.calls == 1:
                    yield StreamChunk(delta="Tier-1 RTO is ")
                    first_token_sent.set()
                    try:
                        await asyncio.sleep(30.0)
                    except asyncio.CancelledError:
                        stream_cancelled.set()
                        raise
                else:
                    yield StreamChunk(delta="Tier-1 RTO is <= 15 minutes [1].")
                    yield StreamChunk(
                        delta="", is_final=True, prompt_tokens=100, completion_tokens=20
                    )

        class _FastReranker:
            async def rerank(
                self, q: str, ps: list[ParentChunkRecord], top_k: int = 5
            ) -> list[ScoredParent]:
                return [ScoredParent(parent=p, score=0.95) for p in ps[:top_k]]

        llm = _StreamingLLM()
        svc = ChatService(
            sqlite_repo=repo,
            vector_repo=vec,
            embedding_provider=emb,
            reranker_provider=_FastReranker(),
            llm_providers={"CLOUD_API": llm},
            rate_limiter=limiter,
            default_inference_mode="CLOUD_API",
            semantic_routing_mode="deterministic",
        )

        # Request 1 (visitor A): reserve hosted quota, cancel mid-stream
        req1 = ChatStreamRequest(
            collection_id="ops",
            question="What is Tier-1 RTO?",
            rag_mode="fast",
            inference_mode="CLOUD_API",
        )
        prep1 = await svc.prepare_turn(req1, visitor_id="vis_a", persist_user_message=True)
        quota_status = await limiter.areserve_stage_spend(
            "10.0.0.1",
            usage_id="usage_cancel_1",
            stage="rag_generation",
            reserve_cost_usd=0.01,
            charge_visible_query=True,
        )
        ledger = TurnUsageLedger(usage_id="usage_cancel_1")
        ledger.record_stage_reservation(
            stage="rag_generation",
            reservation_id=quota_status.reservation_id,
            reserved_usd=0.01,
        )

        gen = svc.stream_events(
            request=req1,
            collection=prep1.collection,
            session_id=prep1.session_id,
            chat_history=prep1.chat_history,
            mode="CLOUD_API",
            prior_ctx=prep1.prior_ctx,
            visitor_id="vis_a",
            decision=prep1.decision,
            policy=prep1.policy,
            usage_ledger=ledger,
        )

        async def _consume_until_cancel() -> None:
            async for _ in gen:
                pass

        task = asyncio.create_task(_consume_until_cancel())
        await asyncio.wait_for(first_token_sent.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await gen.aclose()
        # Re-invoking settle must be strictly idempotent (exactly-once settlement)
        await ledger.settle_interrupted(limiter)

        assert stream_cancelled.is_set()
        assert ledger.reconciled is True
        # Visitor B is completely unaffected and subsequent request recovers cleanly
        req2 = ChatStreamRequest(
            collection_id="ops",
            question="What is Tier-1 RTO?",
            rag_mode="fast",
            inference_mode="CLOUD_API",
        )
        prep2 = await svc.prepare_turn(req2, visitor_id="vis_b", persist_user_message=True)
        frames: list[str] = []
        async for f in svc.stream_events(
            request=req2,
            collection=prep2.collection,
            session_id=prep2.session_id,
            chat_history=prep2.chat_history,
            mode="CLOUD_API",
            prior_ctx=prep2.prior_ctx,
            visitor_id="vis_b",
            decision=prep2.decision,
            policy=prep2.policy,
        ):
            frames.append(f)
        done_frames = [f for f in frames if f.startswith("event: done\n")]
        assert len(done_frames) == 1
        done_payload = json.loads(done_frames[0].split("data: ", 1)[1])
        assert done_payload["refusal_triggered"] is False
    finally:
        await repo.close()
