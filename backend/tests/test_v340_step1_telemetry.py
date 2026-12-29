"""Step 1 TDD tests: monotonic stage spans, concurrency math, sanitization, and SSE cancellation."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from app.agents.routing.decision_contract import build_policy_decision
from app.core.rate_limiter import InMemoryIPRateLimiter
from app.providers.base import ChatMessage, FakeLLMProvider, StreamChunk
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.chat import ChatStreamRequest
from app.schemas.telemetry import (
    StageSpan,
    StageTelemetry,
    TelemetryRecorder,
    compute_non_overlapping_wall_ms,
)
from app.schemas.workspace import CollectionCreate
from app.services.chat_service import ChatService


class FakeClock:
    """Deterministic monotonic clock returning seconds."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += ms / 1000.0


def test_stage_span_recorder_tracks_hierarchy_and_non_overlapping_wall_time() -> None:
    clock = FakeClock(start=10.0)
    recorder = TelemetryRecorder(request_id="req_step1_001", clock=clock, enabled=True)

    with recorder.span("routing"):
        clock.advance_ms(12)

    # Simulate two overlapping concurrent collection searches: [12, 42] and [17, 57]
    # Sum of durations = 30 + 40 = 70ms, but non-overlapping union wall time = 45ms!
    recorder.record_manual_span(
        stage="collection_search",
        parent_stage="retrieval",
        start_ms=12,
        end_ms=42,
        candidate_count=8,
        cache_hit=False,
        cold_start=True,
    )
    recorder.record_manual_span(
        stage="collection_search",
        parent_stage="retrieval",
        start_ms=17,
        end_ms=57,
        candidate_count=6,
        cache_hit=True,
        cold_start=False,
    )

    spans = recorder.spans
    assert len(spans) == 3
    assert spans[0].stage == "routing"
    assert spans[0].request_id == "req_step1_001"
    assert spans[0].duration_ms == 12
    assert spans[1].parent_stage == "retrieval"
    assert spans[1].candidate_count == 8
    assert spans[1].cold_start is True
    assert spans[2].cache_hit is True

    search_spans = [s for s in spans if s.stage == "collection_search"]
    assert compute_non_overlapping_wall_ms(search_spans) == 45
    assert sum(s.duration_ms for s in search_spans) == 70


def test_stage_span_recorder_sanitizes_secrets_and_is_switchable() -> None:
    clock = FakeClock(start=50.0)
    disabled = TelemetryRecorder(request_id="req_off", clock=clock, enabled=False)
    with disabled.span("routing", fallback_reason="sk-secret-token-1234567890"):
        clock.advance_ms(5)
    assert disabled.spans == []

    enabled = TelemetryRecorder(request_id="req_on", clock=clock, enabled=True)
    with enabled.span(
        "provider_call",
        fallback_reason="Bearer sk-live-secret-9999999999999999 timeout",
        retry_count=1,
    ):
        clock.advance_ms(20)
    assert len(enabled.spans) == 1
    assert "sk-live-secret" not in (enabled.spans[0].fallback_reason or "")
    assert enabled.spans[0].retry_count == 1

    telemetry = StageTelemetry(
        request_id="req_on",
        spans=enabled.spans,
        estimated_cost_usd=0.00042,
        cost_source="provider_reported",
        total_latency_ms=20,
    )
    dumped = telemetry.model_dump_json()
    assert "sk-live-secret" not in dumped
    assert telemetry.estimated_cost_usd == 0.00042
    assert len(telemetry.spans) == 1


@pytest.mark.asyncio
async def test_chat_service_emits_monotonic_spans_single_terminal_sse_and_disconnect_settlement(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "step1.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path}")
    await sqlite_repo.init_schema()
    await sqlite_repo.create_collection(
        CollectionCreate(id="hr_docs", name="HR Policies", description="HR")
    )

    clock = FakeClock(start=1000.0)

    class SlowDisconnectLLM(FakeLLMProvider):
        async def stream_answer(
            self,
            messages: list[ChatMessage],
            *,
            tools=None,
            reasoning_mode=None,
            reasoning_effort=None,
            max_output_tokens=None,
        ) -> AsyncIterator[StreamChunk]:
            clock.advance_ms(25)
            yield StreamChunk(delta="First ")
            clock.advance_ms(30)
            yield StreamChunk(delta="second ")
            yield StreamChunk(delta="", is_final=True, prompt_tokens=100, completion_tokens=20)

    settled_calls: list[tuple[str, float]] = []

    class TrackingLimiter(InMemoryIPRateLimiter):
        async def asettle_spend(self, reservation_id: str, actual_cost_usd: float) -> None:
            settled_calls.append((reservation_id, actual_cost_usd))

    svc = ChatService(
        sqlite_repo=sqlite_repo,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=FakeRerankerProvider(),
        llm_providers={"CLOUD_API": SlowDisconnectLLM()},
        rate_limiter=TrackingLimiter(),
        default_inference_mode="CLOUD_API",
        monotonic_clock=clock,
        telemetry_spans_enabled=True,
    )

    # 1. Deterministic social turn emits spans with request_id and exactly ONE terminal `done`
    req_social = ChatStreamRequest(collection_id="auto", question="Hi Rara!")
    prepared = await svc.prepare_turn(req_social, persist_user_message=False)
    await svc.commit_user_turn(prepared, question=req_social.question)
    frames: list[tuple[str, dict]] = []
    async for raw in svc.stream_events(
        request=req_social,
        collection=prepared.collection,
        session_id=prepared.session_id,
        chat_history=prepared.chat_history,
        mode="CLOUD_API",
        prior_ctx=prepared.prior_ctx,
        decision=prepared.decision,
        policy=prepared.policy,
        request_id="req_social_001",
    ):
        event_line = [ln for ln in raw.splitlines() if ln.startswith("event:")][0]
        data_line = [ln for ln in raw.splitlines() if ln.startswith("data:")][0]
        frames.append((event_line.split(":", 1)[1].strip(), json.loads(data_line[5:].strip())))

    terminal_events = [e for e, _ in frames if e in {"done", "error"}]
    assert terminal_events == ["done"]
    done_payload = [p for e, p in frames if e == "done"][0]
    tel = done_payload["telemetry"]
    assert tel["request_id"] == "req_social_001"
    assert isinstance(tel["spans"], list) and len(tel["spans"]) >= 1
    assert all(isinstance(StageSpan.model_validate(s), StageSpan) for s in tel["spans"])

    # 2. Client disconnect during RAG stream cancels cleanly and settles reservation ONCE
    checks = iter([False, True, True])

    async def is_disconnected() -> bool:
        return next(checks, True)

    req_rag = ChatStreamRequest(collection_id="hr_docs", question="What is the OT policy?")
    col = await sqlite_repo.get_collection("hr_docs")
    await sqlite_repo.ensure_chat_session(
        session_id="sess_disc", collection_id="hr_docs", title="disc"
    )
    policy = build_policy_decision(
        action="retrieve",
        intent_route="single_collection",
        language="en",
        reason_code="factual_retrieval",
        needs_evidence=True,
        rag_mode="fast",
        inference_mode="CLOUD_API",
    )
    disc_frames: list[str] = []
    async for raw in svc.stream_events(
        request=req_rag,
        collection=col,
        session_id="sess_disc",
        chat_history=[],
        mode="CLOUD_API",
        is_disconnected=is_disconnected,
        spend_reservation_id="rsv_disc_001",
        policy=policy,
        request_id="req_disc_001",
    ):
        disc_frames.append(raw)

    assert len(settled_calls) == 1
    assert settled_calls[0][0] == "rsv_disc_001"
    # No duplicate terminal frames emitted after disconnect
    terminal_count = sum(
        1 for f in disc_frames if f.startswith(("event: done", "event: error"))
    )
    assert terminal_count <= 1

    # 3. Task cancellation (CancelledError) settles reservation once cleanly
    settled_calls.clear()

    async def _consume_and_cancel() -> None:
        stream = svc.stream_events(
            request=req_rag,
            collection=col,
            session_id="sess_disc",
            chat_history=[],
            mode="CLOUD_API",
            spend_reservation_id="rsv_cancel_001",
            policy=policy,
            request_id="req_cancel_001",
        )
        async with contextlib.aclosing(stream):
            async for _ in stream:
                raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await _consume_and_cancel()
    assert len(settled_calls) == 1
    assert settled_calls[0][0] == "rsv_cancel_001"
    await sqlite_repo.close()
