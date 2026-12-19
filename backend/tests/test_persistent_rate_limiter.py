"""Regression tests for persistent SQLite-backed rate, abuse, and spend limits."""

import asyncio
from pathlib import Path

import pytest

from app.core.exceptions import RateLimitExceededError
from app.core.rate_limiter import (
    DEFAULT_AGENTIC_RESERVE_USD,
    DEFAULT_FAST_RAG_RESERVE_USD,
    SQLiteRateLimiter,
)
from app.repositories.sqlite_repo import SQLiteRepository


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def _make_repo(db_path: Path) -> SQLiteRepository:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await repo.init_schema()
    return repo


@pytest.mark.asyncio
async def test_sqlite_rate_limiter_persists_across_restarts(tmp_path: Path) -> None:
    """Counters and spend ledger must survive closing and recreating the limiter/repo."""
    db_path = tmp_path / "limiter_restart.db"
    clock = _FakeClock()

    repo1 = await _make_repo(db_path)
    limiter1 = SQLiteRateLimiter(
        repo1,
        hourly_limit=2,
        daily_limit=3,
        abuse_hourly_limit=10,
        global_daily_limit=20,
        global_daily_spend_cap_usd=0.05,
        clock=clock,
    )
    q1 = await limiter1.aconsume("1.2.3.4", reserve_cost_usd=DEFAULT_FAST_RAG_RESERVE_USD)
    assert q1.hourly_used == 1
    assert q1.hourly_remaining == 1
    await limiter1.asettle_spend(q1.reservation_id, 0.0012)
    await repo1.close()

    # Simulate container/process restart with brand-new repo and limiter instance
    repo2 = await _make_repo(db_path)
    limiter2 = SQLiteRateLimiter(
        repo2,
        hourly_limit=2,
        daily_limit=3,
        abuse_hourly_limit=10,
        global_daily_limit=20,
        global_daily_spend_cap_usd=0.05,
        clock=clock,
    )
    status = await limiter2.ainspect("1.2.3.4")
    assert status.hourly_used == 1
    assert status.daily_used == 1
    assert await limiter2.ainspect_global_daily_spend_usd() == pytest.approx(0.0012, rel=1e-4)

    q2 = await limiter2.aconsume("1.2.3.4", reserve_cost_usd=DEFAULT_AGENTIC_RESERVE_USD)
    assert q2.hourly_used == 2
    # Missing usage / interrupted stream keeps conservative reservation intact
    await limiter2.asettle_spend(q2.reservation_id, 0.0)
    assert await limiter2.ainspect_global_daily_spend_usd() == pytest.approx(
        0.0012 + DEFAULT_AGENTIC_RESERVE_USD, rel=1e-4
    )

    with pytest.raises(RateLimitExceededError, match="Hourly free demo quota"):
        await limiter2.aconsume("1.2.3.4")

    # Advancing > 1 hour renews hourly slot while preserving daily count
    clock.advance(3601.0)
    q3 = await limiter2.aconsume("1.2.3.4")
    assert q3.hourly_used == 1
    assert q3.daily_used == 3

    clock.advance(3601.0)
    with pytest.raises(RateLimitExceededError, match="Daily free demo quota"):
        await limiter2.aconsume("1.2.3.4")

    # Advancing > 24 hours expires rolling window
    clock.advance(86401.0)
    q4 = await limiter2.aconsume("1.2.3.4")
    assert q4.hourly_used == 1
    assert q4.daily_used == 1
    await repo2.close()


@pytest.mark.asyncio
async def test_sqlite_rate_limiter_concurrent_admissions_and_global_caps(tmp_path: Path) -> None:
    """Concurrent requests must not exceed per-IP or global caps."""
    db_path = tmp_path / "limiter_concurrent.db"
    clock = _FakeClock()
    repo = await _make_repo(db_path)
    limiter = SQLiteRateLimiter(
        repo,
        hourly_limit=3,
        daily_limit=10,
        abuse_hourly_limit=20,
        global_daily_limit=5,
        global_daily_spend_cap_usd=0.004,
        clock=clock,
    )

    results = await asyncio.gather(
        *[
            limiter.aconsume("9.9.9.9", reserve_cost_usd=0.0005)
            for _ in range(8)
        ],
        return_exceptions=True,
    )
    allowed = [r for r in results if not isinstance(r, BaseException)]
    rejected = [r for r in results if isinstance(r, RateLimitExceededError)]
    assert len(allowed) == 3
    assert len(rejected) == 5

    # Distinct IPs can spend until global spend cap (0.004) blocks further hosted queries
    other_results = await asyncio.gather(
        *[
            limiter.aconsume(f"10.0.0.{i}", reserve_cost_usd=0.001)
            for i in range(6)
        ],
        return_exceptions=True,
    )
    other_allowed = [r for r in other_results if not isinstance(r, BaseException)]
    other_rejected = [r for r in other_results if isinstance(r, RateLimitExceededError)]
    # 0.0015 already reserved by 9.9.9.9; remaining budget = 0.0025 -> allows 2 of 0.001 (0.0035)
    # Wait: 3rd reservation sees 0.0035 < 0.004 so allows 0.0045, 4th sees >= 0.004 and rejects
    # Global daily query limit is 5 (3 already used -> at most 2 more allowed)
    assert len(other_allowed) == 2
    assert len(other_rejected) == 4

    # Global spend cap blocks a new IP when spend >= cap
    await limiter.arecord_hosted_spend(0.01)
    with pytest.raises(RateLimitExceededError, match="Daily shared demo inference budget"):
        await limiter.aconsume("10.0.1.1")

    # BYOK and local mode remain exempt from hosted spend/query caps
    byok_status = await limiter.aconsume("10.0.1.1", has_byok_key=True)
    assert byok_status.bypassed_byok is True
    local_status = await limiter.aconsume("10.0.1.1", is_local_mode=True)
    assert local_status.bypassed_byok is False

    await repo.close()


@pytest.mark.asyncio
async def test_sqlite_rate_limiter_abuse_guard_applies_to_byok_and_local(tmp_path: Path) -> None:
    """Anti-abuse hourly guard applies even when caller supplies BYOK or uses local mode."""
    db_path = tmp_path / "limiter_abuse.db"
    clock = _FakeClock()
    repo = await _make_repo(db_path)
    limiter = SQLiteRateLimiter(
        repo,
        hourly_limit=10,
        daily_limit=25,
        abuse_hourly_limit=2,
        global_daily_limit=500,
        global_daily_spend_cap_usd=0.70,
        clock=clock,
    )
    await limiter.aconsume("5.5.5.5", has_byok_key=True)
    await limiter.aconsume_abuse_guard("5.5.5.5")
    with pytest.raises(RateLimitExceededError, match="platform abuse limit"):
        await limiter.aconsume("5.5.5.5", is_local_mode=True)
    await repo.close()
