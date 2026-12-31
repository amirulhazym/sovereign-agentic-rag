"""Step 2 TDD tests: authorization, spend reservations, concurrency caps, and idempotent replays."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agents.routing.decision_contract import (
    ConversationPolicyDecision,
    ReasoningPolicySpec,
    build_policy_decision,
)
from app.core.config import Settings
from app.core.exceptions import RateLimitExceededError
from app.core.rate_limiter import (
    DEFAULT_SEMANTIC_CLASSIFIER_RESERVE_USD,
    SQLiteRateLimiter,
    TurnUsageLedger,
)
from app.main import create_app
from app.providers.base import FakeLLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import CollectionCreate


def test_paid_semantic_classifier_never_receives_zero_deterministic_exemption() -> None:
    with pytest.raises(ValueError, match="zero_deterministic"):
        ConversationPolicyDecision(
            action="clarification",
            task_type="clarification",
            scope_decision="ambiguous",
            evidence_requirement="none",
            context_requirement="none",
            inference_requirement="none",
            allowed_tools=(),
            effective_route="deterministic",
            response_budget=128,
            reasoning_policy=ReasoningPolicySpec(mode="none", effort="none"),
            language="en",
            reason_code="semantic_unclear",
            billing_responsibility="zero_deterministic",
            semantic_classifier_used=True,
        )

    pol = build_policy_decision(
        action="clarification",
        intent_route="direct",
        language="en",
        reason_code="semantic_unclear",
        needs_evidence=False,
        inference_mode="CLOUD_API",
        has_byok_key=False,
        semantic_classifier_used=True,
    )
    assert pol.semantic_classifier_used is True
    assert pol.billing_responsibility == "hosted_quota"


@pytest.mark.asyncio
async def test_concurrent_stage_reservations_respect_cap_and_single_visible_query(
    tmp_path: Path,
) -> None:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'step2_cap.db'}")
    await repo.init_schema()
    limiter = SQLiteRateLimiter(
        sqlite_repo=repo,
        hourly_limit=10,
        daily_limit=25,
        abuse_hourly_limit=60,
        global_daily_limit=100,
        global_daily_spend_cap_usd=0.0010,
    )

    # 5 concurrent reservations of $0.0004 against a $0.0010 cap -> at most 2 may succeed!
    async def _try_reserve(idx: int) -> bool:
        try:
            await limiter.areserve_stage_spend(
                "10.0.0.1",
                usage_id=f"turn_conc_{idx}",
                stage="semantic_classifier",
                reserve_cost_usd=0.0004,
                charge_visible_query=True,
            )
            return True
        except RateLimitExceededError:
            return False

    results = await asyncio.gather(*(_try_reserve(i) for i in range(5)))
    assert sum(1 for ok in results if ok) == 2
    spent = await limiter.ainspect_global_daily_spend_usd()
    assert spent <= 0.0010 + 1e-9

    # Single logical turn with 2 stages (classifier + generation) charges AT MOST 1 visible query
    repo2 = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'step2_single_q.db'}")
    await repo2.init_schema()
    limiter2 = SQLiteRateLimiter(
        sqlite_repo=repo2,
        hourly_limit=10,
        daily_limit=25,
        global_daily_spend_cap_usd=0.50,
    )
    ledger = TurnUsageLedger(usage_id="turn_multi_stage_1")
    r1 = await limiter2.areserve_stage_spend(
        "10.0.0.2",
        usage_id=ledger.usage_id,
        stage="semantic_classifier",
        reserve_cost_usd=DEFAULT_SEMANTIC_CLASSIFIER_RESERVE_USD,
        charge_visible_query=True,
    )
    ledger.record_stage_reservation(
        stage="semantic_classifier",
        reservation_id=r1.reservation_id,
        reserved_usd=DEFAULT_SEMANTIC_CLASSIFIER_RESERVE_USD,
    )
    r2 = await limiter2.areserve_stage_spend(
        "10.0.0.2",
        usage_id=ledger.usage_id,
        stage="generation",
        reserve_cost_usd=0.0005,
        charge_visible_query=True,
    )
    ledger.record_stage_reservation(
        stage="generation",
        reservation_id=r2.reservation_id,
        reserved_usd=0.0005,
    )

    # Duplicate replay of the SAME (usage_id, stage) must be idempotent (zero extra charge!)
    r2_replay = await limiter2.areserve_stage_spend(
        "10.0.0.2",
        usage_id=ledger.usage_id,
        stage="generation",
        reserve_cost_usd=0.0005,
        charge_visible_query=True,
    )
    assert r2_replay.reservation_id == r2.reservation_id

    quota = await limiter2.ainspect("10.0.0.2")
    assert quota.hourly_used == 1
    assert quota.daily_used == 1

    # Idempotent settlement: unknown usage (0.0) retains conservative reservation;
    # second settlement is a no-op.
    await ledger.reconcile_once(limiter2, stage_actual_costs={"semantic_classifier": 0.0001})
    spend_after_first = await limiter2.ainspect_global_daily_spend_usd()
    assert abs(spend_after_first - (0.0001 + 0.0005)) < 1e-6
    await ledger.reconcile_once(limiter2, stage_actual_costs={"semantic_classifier": 0.05})
    spend_after_second = await limiter2.ainspect_global_daily_spend_usd()
    assert abs(spend_after_second - spend_after_first) < 1e-9

    await repo.close()
    await repo2.close()


def test_http_zero_budget_invalid_byok_and_foreign_session_make_zero_outbound_calls(
    tmp_path: Path,
) -> None:
    fake_llm = FakeLLMProvider(stream_tokens=["Should never run."])
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'step2_http.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=True,
        rate_limit_enabled=True,
        rate_limit_queries_per_hour=10,
        rate_limit_queries_per_day=25,
        global_daily_spend_cap_usd=0.0001,  # Smaller than minimum Fast RAG reservation
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=FakeRerankerProvider(),
        llm_providers={"CLOUD_API": fake_llm},
    )
    with TestClient(app) as client:
        asyncio.run(
            app.state.sqlite_repo.create_collection(
                CollectionCreate(id="hr_docs", name="HR", description="HR")
            )
        )
        # 1. Zero available spend budget -> HTTP 429 and ZERO outbound LLM calls
        resp_cap = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "hr_docs",
                "question": "What is the overtime rate on public holidays?",
                "inference_mode": "CLOUD_API",
            },
        )
        assert resp_cap.status_code == 429
        assert len(fake_llm.calls) == 0

        # 2. Invalid BYOK host (SSRF attempt) -> HTTP 403 and ZERO outbound calls
        resp_ssrf = client.post(
            "/api/v1/chat/stream",
            headers={
                "X-LLM-Provider": "openai_compatible",
                "X-LLM-Base-URL": "http://169.254.169.254/latest/meta-data",
                "X-LLM-API-Key": "sk-test-fake",
                "X-LLM-Model": "gpt-4o-mini",
            },
            json={
                "collection_id": "hr_docs",
                "question": "What is the overtime rate?",
                "inference_mode": "CLOUD_API",
            },
        )
        assert resp_ssrf.status_code == 403
        assert len(fake_llm.calls) == 0

        # 3. Foreign visitor session -> HTTP 403 SESSION_ACCESS_DENIED, ZERO outbound calls
        s1 = client.post(
            "/api/v1/chat/stream",
            json={"collection_id": "auto", "question": "Hi Rara"},
        )
        assert s1.status_code == 200
        # Parse session_id from done event
        done_lines = [
            ln[5:].strip()
            for ln in s1.text.splitlines()
            if ln.startswith("data:") and '"session_id"' in ln
        ]
        assert done_lines
        import json

        session_id = json.loads(done_lines[-1])["session_id"]

        # New clean client (different visitor token) attempts to hijack session_id
        with TestClient(app) as intruder:
            resp_foreign = intruder.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "auto",
                    "session_id": session_id,
                    "question": "What is the overtime rate?",
                },
            )
            assert resp_foreign.status_code == 403
            assert len(fake_llm.calls) == 0
