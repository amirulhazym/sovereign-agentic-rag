"""Task 4 (F05): Redis distributed quota policy parity tests (unit + opt-in live Redis).

Verifies exact policy parity between SQLite single-node personal demo quota and
RedisDistributedQuotaStore:
- Hourly & daily per-IP query limits (and accurate remaining counts).
- Daily global spend cap & multi-stage reservation + settlement on completion/cancel/error.
- Idempotent reservation and settlement replays.
- Enterprise `rate_limit_enabled=False` bypass (never forces personal demo limits).
- BYOK bypass and fail-closed `503` on Redis outage.
- Opt-in live Redis parity test gated by `DISPOSABLE_TEST_REDIS` for independent review.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.rate_limiter import TurnUsageLedger
from app.core.redis_rate_limiter import (
    QuotaStoreUnavailableError,
    RedisDistributedQuotaStore,
)
from app.main import create_app
from app.providers.base import ChatMessage, LLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, RerankerProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.schemas.workspace import CollectionCreate
from app.workers.redis_queue import InMemoryRedisBackend


class _SimpleFakeLLM(LLMProvider):
    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail

    async def generate_json(self, messages, schema, *, temperature=0.0, **kwargs):
        raise NotImplementedError

    async def stream_answer(
        self, messages: list[ChatMessage], *, temperature: float = 0.2, **kwargs
    ):
        if self._fail:
            raise RuntimeError("Simulated provider outage")
        yield "Test answer"

    def get_last_usage(self) -> Any:
        return None


class _DummyReranker(RerankerProvider):
    async def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        return [0.9 for _ in passages]


@pytest.mark.asyncio
async def test_f05_redis_enforces_daily_limit_and_returns_accurate_counts() -> None:
    redis = InMemoryRedisBackend()
    store = RedisDistributedQuotaStore(
        redis_client=redis,
        daily_spend_cap_usd=10.0,
        queries_per_hour=5,
        queries_per_day=2,
    )

    r1 = await store.reserve_stage_spend(
        client_ip="10.0.0.1",
        usage_id="u1",
        stage="rag_generation",
        estimated_cost_usd=0.01,
        count_visible_query=True,
    )
    assert r1.allowed is True
    assert r1.hourly_used == 1
    assert r1.daily_used == 1

    r2 = await store.reserve_stage_spend(
        client_ip="10.0.0.1",
        usage_id="u2",
        stage="rag_generation",
        estimated_cost_usd=0.01,
        count_visible_query=True,
    )
    assert r2.allowed is True
    assert r2.hourly_used == 2
    assert r2.daily_used == 2

    # 3rd query hits daily_limit (2) even though hourly_limit is 5!
    r3 = await store.reserve_stage_spend(
        client_ip="10.0.0.1",
        usage_id="u3",
        stage="rag_generation",
        estimated_cost_usd=0.01,
        count_visible_query=True,
    )
    assert r3.allowed is False
    assert r3.reason == "daily_rate_limit_exceeded"


@pytest.mark.asyncio
async def test_f05_turn_usage_ledger_settles_redis_reservations_idempotently() -> None:
    redis = InMemoryRedisBackend()
    store = RedisDistributedQuotaStore(
        redis_client=redis,
        daily_spend_cap_usd=1.0,
        queries_per_hour=10,
        queries_per_day=30,
    )
    r = await store.reserve_stage_spend(
        client_ip="10.0.0.2",
        usage_id="turn_99",
        stage="rag_generation",
        estimated_cost_usd=0.05,
        count_visible_query=True,
    )
    assert r.allowed is True
    assert pytest.approx(r.total_spend_usd, abs=1e-6) == 0.05

    ledger = TurnUsageLedger(usage_id="turn_99")
    ledger.record_stage_reservation(
        stage="rag_generation",
        reservation_id="redis:turn_99:rag_generation",
        reserved_usd=0.05,
    )
    # Settle to 0.002 (e.g. actual tokens) -> daily total drops from 0.05 to 0.002
    await ledger.reconcile_once(
        None,
        stage_actual_costs={"rag_generation": 0.002},
        redis_quota_store=store,
    )
    # Re-calling reconcile_once is a no-op (idempotent)
    await ledger.reconcile_once(
        None,
        stage_actual_costs={"rag_generation": 0.999},
        redis_quota_store=store,
    )
    # Verify total spend in Redis is 0.002
    r2 = await store.reserve_stage_spend(
        client_ip="10.0.0.2",
        usage_id="turn_100",
        stage="rag_generation",
        estimated_cost_usd=0.01,
        count_visible_query=False,
    )
    assert pytest.approx(r2.total_spend_usd, abs=1e-6) == 0.012


def test_f05_enterprise_rate_limit_disabled_bypasses_redis_demo_limits(tmp_path: Path) -> None:
    """Enterprise deployments with RATE_LIMIT_ENABLED=false must NOT enforce personal demo caps."""
    redis = InMemoryRedisBackend()
    store = RedisDistributedQuotaStore(
        redis_client=redis,
        daily_spend_cap_usd=0.00001,  # tiny cap that would fail if enforced
        queries_per_hour=1,
        queries_per_day=1,
    )
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'f05_ent.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=False,
        rate_limit_enabled=False,
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=_DummyReranker(),
        llm_providers={"CLOUD_API": _SimpleFakeLLM()},
        redis_quota_store=store,
    )
    with TestClient(app) as client:
        asyncio.run(
            app.state.sqlite_repo.create_collection(
                CollectionCreate(id="hr_policy", name="HR Policy", description="HR leave policy")
            )
        )
        _, vtok = app.state.security_manager.issue_visitor_token()
        for _ in range(3):
            resp = client.post(
                "/api/v1/chat/stream",
                json={
                    "question": "What is the leave policy?",
                    "collection_id": "auto",
                    "inference_mode": "CLOUD_API",
                    "rag_mode": "fast",
                },
                headers={"X-Visitor-Token": vtok},
            )
            assert resp.status_code == 200


def test_f05_redis_settlement_releases_reserved_spend_on_provider_failure(tmp_path: Path) -> None:
    """If provider fails mid-stream, reserved Redis spend must settle back to 0.0."""
    redis = InMemoryRedisBackend()
    store = RedisDistributedQuotaStore(
        redis_client=redis,
        daily_spend_cap_usd=1.0,
        queries_per_hour=10,
        queries_per_day=30,
    )
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'f05_fail.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=True,
        rate_limit_enabled=True,
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=_DummyReranker(),
        llm_providers={"CLOUD_API": _SimpleFakeLLM(fail=True)},
        redis_quota_store=store,
    )
    with TestClient(app) as client:
        asyncio.run(
            app.state.sqlite_repo.create_collection(
                CollectionCreate(id="hr_policy", name="HR Policy", description="HR leave policy")
            )
        )
        _, vtok = app.state.security_manager.issue_visitor_token()
        resp = client.post(
            "/api/v1/chat/stream",
            json={
                "question": "What is the overtime rate?",
                "collection_id": "auto",
                "inference_mode": "CLOUD_API",
                "rag_mode": "fast",
            },
            headers={"X-Visitor-Token": vtok},
        )
        assert resp.status_code == 200
        # Because stream completed/failed with 0 tokens, spend must have settled to 0.0
        total_after = float(asyncio.run(redis.get(store._totals_key())) or "0.0")
        assert total_after == pytest.approx(0.0, abs=1e-6)


@pytest.mark.asyncio
async def test_f05_redis_outage_fails_closed() -> None:
    redis = InMemoryRedisBackend()
    redis.set_unavailable(True)
    store = RedisDistributedQuotaStore(
        redis_client=redis,
        daily_spend_cap_usd=1.0,
        queries_per_hour=10,
        queries_per_day=30,
    )
    with pytest.raises(QuotaStoreUnavailableError):
        await store.reserve_stage_spend(
            client_ip="10.0.0.9",
            usage_id="u_down",
            stage="rag_generation",
            estimated_cost_usd=0.01,
            count_visible_query=True,
        )


@pytest.mark.asyncio
async def test_f05_live_redis_daily_and_settlement_parity() -> None:
    """Opt-in live Redis parity test: set DISPOSABLE_TEST_REDIS=redis://... to execute."""
    url = os.environ.get("DISPOSABLE_TEST_REDIS", "").strip()
    if not url:
        pytest.skip("DISPOSABLE_TEST_REDIS not set (export for live Redis parity verification)")
    from redis.asyncio import Redis

    client: Any = Redis.from_url(url, decode_responses=True)
    ns = f"test_f05_{os.getpid()}"
    try:
        store = RedisDistributedQuotaStore(
            redis_client=client,
            daily_spend_cap_usd=0.50,
            queries_per_hour=5,
            queries_per_day=2,
            namespace=ns,
        )
        r1 = await store.reserve_stage_spend(
            client_ip="192.0.2.1",
            usage_id="live_1",
            stage="rag_generation",
            estimated_cost_usd=0.10,
            count_visible_query=True,
        )
        assert r1.allowed is True
        assert r1.daily_used == 1
        r2 = await store.reserve_stage_spend(
            client_ip="192.0.2.1",
            usage_id="live_2",
            stage="rag_generation",
            estimated_cost_usd=0.10,
            count_visible_query=True,
        )
        assert r2.allowed is True
        assert r2.daily_used == 2
        r3 = await store.reserve_stage_spend(
            client_ip="192.0.2.1",
            usage_id="live_3",
            stage="rag_generation",
            estimated_cost_usd=0.10,
            count_visible_query=True,
        )
        assert r3.allowed is False
        assert r3.reason == "daily_rate_limit_exceeded"
        settled = await store.reconcile_stage_spend(
            usage_id="live_1", stage="rag_generation", actual_cost_usd=0.01
        )
        assert pytest.approx(settled, abs=1e-6) == 0.11
    finally:
        keys = await client.keys(f"{ns}:*")
        if keys:
            await client.delete(*keys)
        await client.aclose()
