"""Step 9 TDD tests: optional Redis worker queue & authoritative distributed quota (default OFF)."""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.core.redis_rate_limiter import (
    QuotaStoreUnavailableError,
    RedisDistributedQuotaStore,
)
from app.workers.redis_queue import (
    InMemoryRedisBackend,
    RedisJobQueue,
    RedisUnavailableError,
    redact_redis_url,
)


def test_redis_is_disabled_by_default_and_url_redacts_credentials() -> None:
    cfg = Settings()
    assert cfg.redis_enabled is False
    redacted = redact_redis_url("rediss://default:super-secret-pass@redis.example.com:6380/0")
    assert "super-secret-pass" not in redacted
    assert "redis.example.com:6380/0" in redacted


@pytest.mark.asyncio
async def test_redis_queue_deduplicates_recovers_expired_lease_and_cancels() -> None:
    now = [1000.0]
    backend = InMemoryRedisBackend(clock=lambda: now[0])
    queue = RedisJobQueue(redis_client=backend, namespace="test_rag", lease_seconds=10.0)

    # 1. Enqueue + duplicate delivery returns identical idempotency job_id
    j1 = await queue.enqueue_job(
        tenant_id="org_a",
        collection_id="hr_docs",
        doc_id="doc_1",
        revision="rev_1",
        stage="core_index",
    )
    j1_dup = await queue.enqueue_job(
        tenant_id="org_a",
        collection_id="hr_docs",
        doc_id="doc_1",
        revision="rev_1",
        stage="core_index",
    )
    assert j1.job_id == j1_dup.job_id

    # 2. Worker 1 claims job and crashes before ack; second worker gets nothing while lease active
    claimed = await queue.claim_next_job(worker_id="worker_1", now_epoch=now[0], lease_seconds=10.0)
    assert claimed is not None and claimed.job_id == j1.job_id
    assert await queue.claim_next_job(worker_id="worker_2", now_epoch=now[0] + 5.0) is None

    # 3. After lease TTL expires, stranded recovery requeues it and worker 2 completes it
    now[0] = 1015.0
    recovered = await queue.recover_stranded_jobs(now_epoch=now[0])
    assert recovered == 1
    claimed2 = await queue.claim_next_job(
        worker_id="worker_2", now_epoch=now[0], lease_seconds=10.0
    )
    assert claimed2 is not None and claimed2.attempt == 2
    await queue.ack_job(claimed2.job_id)
    assert await queue.claim_next_job(worker_id="worker_2", now_epoch=now[0] + 1.0) is None

    # 4. Cancellation prevents execution
    j2 = await queue.enqueue_job(
        tenant_id="org_a",
        collection_id="hr_docs",
        doc_id="doc_2",
        revision="rev_1",
    )
    assert await queue.cancel_job(j2.job_id) is True
    assert await queue.claim_next_job(worker_id="worker_2", now_epoch=now[0] + 2.0) is None

    # 5. Redis outage raises explicit error (never silently drops work)
    backend.set_unavailable(True)
    with pytest.raises(RedisUnavailableError):
        await queue.enqueue_job(
            tenant_id="org_a",
            collection_id="hr_docs",
            doc_id="doc_3",
            revision="rev_1",
        )


@pytest.mark.asyncio
async def test_redis_distributed_quota_is_authoritative_atomic_and_fails_closed_on_outage() -> None:
    now = [2000.0]
    backend = InMemoryRedisBackend(clock=lambda: now[0])
    store = RedisDistributedQuotaStore(
        redis_client=backend,
        daily_spend_cap_usd=0.10,
        queries_per_hour=2,
        namespace="test_quota",
    )

    # Replica A and Replica B share ONE authoritative atomic ledger (no double counting)
    r1 = await store.reserve_stage_spend(
        client_ip="203.0.113.10",
        usage_id="u1",
        stage="semantic_classifier",
        estimated_cost_usd=0.04,
        count_visible_query=True,
    )
    assert r1.allowed is True
    # Idempotent replay of same (usage_id, stage) does NOT double-charge
    r1_dup = await store.reserve_stage_spend(
        client_ip="203.0.113.10",
        usage_id="u1",
        stage="semantic_classifier",
        estimated_cost_usd=0.04,
        count_visible_query=True,
    )
    assert r1_dup.allowed is True
    assert r1_dup.idempotent_replay is True

    # Second turn consumes remaining cap -> 0.04 + 0.05 = 0.09 <= 0.10
    r2 = await store.reserve_stage_spend(
        client_ip="203.0.113.10",
        usage_id="u2",
        stage="generation",
        estimated_cost_usd=0.05,
        count_visible_query=True,
    )
    assert r2.allowed is True

    # Third turn from a different IP breaches global daily spend cap (0.09 + 0.05 > 0.10)
    r3 = await store.reserve_stage_spend(
        client_ip="203.0.113.11",
        usage_id="u3",
        stage="generation",
        estimated_cost_usd=0.05,
        count_visible_query=True,
    )
    assert r3.allowed is False
    assert r3.reason == "global_daily_spend_cap_exceeded"

    # Reconcile lowers actual spend from 0.05 -> 0.01 so settled total is 0.05
    settled = await store.reconcile_stage_spend(
        usage_id="u2",
        stage="generation",
        actual_cost_usd=0.01,
    )
    assert settled == pytest.approx(0.05, abs=1e-6)

    # First IP already used 2/2 hourly queries -> refused by hourly limit even with budget left
    r_hourly = await store.reserve_stage_spend(
        client_ip="203.0.113.10",
        usage_id="u3_hourly",
        stage="generation",
        estimated_cost_usd=0.01,
        count_visible_query=True,
    )
    assert r_hourly.allowed is False
    assert r_hourly.reason == "hourly_rate_limit_exceeded"

    # Redis outage MUST fail closed for paid execution (never silently downgrade to local limits!)
    backend.set_unavailable(True)
    with pytest.raises(QuotaStoreUnavailableError):
        await store.reserve_stage_spend(
            client_ip="203.0.113.10",
            usage_id="u4",
            stage="generation",
            estimated_cost_usd=0.01,
            count_visible_query=True,
        )
