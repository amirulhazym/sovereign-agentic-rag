"""Opt-in isolated Redis contract. Uses unique expiring keys, never flushes the server."""

import asyncio
import os
from uuid import uuid4

import pytest

from app.core.redis_rate_limiter import RedisDistributedQuotaStore


@pytest.mark.asyncio
async def test_two_replicas_share_one_budget_and_one_settlement():
    url = os.getenv("DISPOSABLE_TEST_REDIS")
    if not url:
        pytest.skip("requires disposable Redis")
    redis = pytest.importorskip("redis.asyncio")
    ns = f"test:{uuid4().hex}"
    clients = [redis.from_url(url, decode_responses=True) for _ in range(2)]
    stores = [
        RedisDistributedQuotaStore(redis_client=c, namespace=ns, daily_spend_cap_usd=0.10)
        for c in clients
    ]

    async def reserve(i):
        return await stores[i % 2].reserve_stage_spend(
            client_ip="test",
            usage_id=str(i),
            stage="answer",
            estimated_cost_usd=0.06,
            count_visible_query=True,
        )

    try:
        outcomes = await asyncio.gather(*(reserve(i) for i in range(12)))
        winners = [i for i, o in enumerate(outcomes) if o.allowed]
        assert len(winners) == 1
        winner = winners[0]
        assert (await reserve(winner)).idempotent_replay
        settled = await asyncio.gather(
            *(
                store.reconcile_stage_spend(
                    usage_id=str(winner),
                    stage="answer",
                    actual_cost_usd=0.04,
                )
                for store in stores
            )
        )
        assert settled == pytest.approx([0.04, 0.04])
        assert (await reserve(20)).allowed
        assert not (await reserve(21)).allowed
    finally:
        for client in clients:
            await client.aclose()


@pytest.mark.asyncio
async def test_one_visible_query_across_classifier_and_answer():
    url = os.getenv("DISPOSABLE_TEST_REDIS")
    if not url:
        pytest.skip("requires disposable Redis")
    redis = pytest.importorskip("redis.asyncio")
    async with redis.from_url(url, decode_responses=True) as client:
        store = RedisDistributedQuotaStore(
            redis_client=client, namespace=uuid4().hex, queries_per_hour=1, queries_per_day=1
        )
        for stage in ("semantic_classifier", "rag_generation"):
            res = await store.reserve_stage_spend(
                client_ip="local",
                usage_id="one",
                stage=stage,
                estimated_cost_usd=0.01,
                count_visible_query=True,
            )
            assert res.allowed
            assert res.hourly_used == res.daily_used == 1
        assert res.total_spend_usd == pytest.approx(0.02)
        for _ in range(2):
            status = await store.inspect_quota("local")
            assert status.hourly_used == status.daily_used == 1
