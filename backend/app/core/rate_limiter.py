"""Provider-agnostic per-IP quota, general anti-abuse guard, and global spend safeguard."""

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field

from app.core.exceptions import RateLimitExceededError

if TYPE_CHECKING:
    from app.repositories.sqlite_repo import SQLiteRepository

_HOUR_SECONDS = 3600.0
_DAY_SECONDS = 86400.0

DEFAULT_SEMANTIC_CLASSIFIER_RESERVE_USD = 0.00015
DEFAULT_FAST_RAG_RESERVE_USD = 0.0005
DEFAULT_AGENTIC_RESERVE_USD = 0.0015


class TurnUsageAttempt(BaseModel):
    """Single metered stage attempt under a logical turn usage_id."""

    model_config = ConfigDict(frozen=True)

    stage: str
    reservation_id: str
    reserved_usd: float = 0.0


class TurnUsageLedger:
    """Tracks one logical turn usage_id across stages with single idempotent reconciliation."""

    def __init__(self, *, usage_id: str) -> None:
        self.usage_id = usage_id
        self._attempts: list[TurnUsageAttempt] = []
        self._reconciled = False
        self._settlement_lock = asyncio.Lock()

    @property
    def attempts(self) -> list[TurnUsageAttempt]:
        return list(self._attempts)

    @property
    def reconciled(self) -> bool:
        return self._reconciled

    def record_stage_reservation(
        self,
        *,
        stage: str,
        reservation_id: str,
        reserved_usd: float,
    ) -> None:
        if not reservation_id:
            return
        if any(a.reservation_id == reservation_id for a in self._attempts):
            return
        self._attempts.append(
            TurnUsageAttempt(
                stage=stage,
                reservation_id=reservation_id,
                reserved_usd=max(float(reserved_usd), 0.0),
            )
        )

    async def reconcile_once(
        self,
        rate_limiter: "InMemoryIPRateLimiter | None",
        *,
        stage_actual_costs: dict[str, float] | None = None,
        release_unused: bool = False,
        redis_quota_store: Any | None = None,
    ) -> None:
        """Settle every recorded stage reservation exactly once across SQLite or Redis."""
        async with self._settlement_lock:
            if self._reconciled:
                return
            actuals = stage_actual_costs or {}
            for att in self._attempts:
                # Structured classification currently has no provider usage receipt.
                fallback = att.reserved_usd if att.stage == "semantic_classifier" else 0.0
                actual = max(float(actuals.get(att.stage, fallback)), 0.0)
                if att.reservation_id.startswith("redis:") and redis_quota_store is not None:
                    await redis_quota_store.reconcile_stage_spend(
                        usage_id=self.usage_id,
                        stage=att.stage,
                        actual_cost_usd=actual,
                    )
                elif rate_limiter is not None:
                    if release_unused and actual == 0 and att.stage != "semantic_classifier":
                        await rate_limiter.asettle_spend(
                            att.reservation_id, 0.0, release_unused=True
                        )
                    else:
                        await rate_limiter.asettle_spend(att.reservation_id, actual)
            self._reconciled = True

    async def settle_interrupted(self, rate_limiter, *, redis_quota_store=None):
        """Conservatively retain reservations if an interrupted provider gave no receipt."""
        await asyncio.shield(
            self.reconcile_once(
                rate_limiter,
                redis_quota_store=redis_quota_store,
                stage_actual_costs={a.stage: a.reserved_usd for a in self._attempts},
            )
        )


class RateLimitQuotaStatus(BaseModel):
    """Current quota telemetry exposed via HTTP headers and GET /api/v1/providers/quota."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    hourly_limit: int
    daily_limit: int
    hourly_used: int
    daily_used: int
    hourly_remaining: int
    daily_remaining: int
    bypassed_byok: bool = False
    retry_after_seconds: int = 0
    reservation_id: str = Field(default="", exclude=True)


def extract_client_ip(
    request: Request,
    *,
    trust_proxy_headers: bool = False,
    trusted_proxy_hops: int = 1,
) -> str:
    """Resolve client IP without trusting spoofable forwarding headers unless explicitly enabled."""
    if trust_proxy_headers:
        forwarded = request.headers.get("X-Forwarded-For", "").strip()
        if forwarded:
            hops = [h.strip() for h in forwarded.split(",") if h.strip()]
            if hops:
                idx = max(len(hops) - max(int(trusted_proxy_hops), 1), 0)
                return hops[idx]
        real_ip = request.headers.get("X-Real-IP", "").strip()
        if real_ip:
            return real_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class InMemoryIPRateLimiter:
    """Thread-safe limiter separating anti-abuse, owner-funded cloud quota, and global spend caps.

    - General anti-abuse guard (`abuse_hourly_limit`, default 60/hr per IP) protects server
      compute across ALL requests (including BYOK and local mode).
    - Owner-funded hosted cloud quota (`hourly_limit=10`, `daily_limit=25` per IP) plus global
      daily hosted query & estimated USD spend caps protect server-managed paid APIs (e.g.
      DeepSeek), while exempting caller-supplied BYOK keys and local Ollama development mode.
    """

    def __init__(
        self,
        *,
        hourly_limit: int = 10,
        daily_limit: int = 25,
        abuse_hourly_limit: int = 60,
        global_daily_limit: int = 500,
        global_daily_spend_cap_usd: float = 0.70,
        enabled: bool = True,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._hourly_limit = max(hourly_limit, 1)
        self._daily_limit = max(daily_limit, 1)
        self._abuse_hourly_limit = max(abuse_hourly_limit, 1)
        self._global_daily_limit = max(global_daily_limit, 0)
        self._global_daily_spend_cap_usd = max(float(global_daily_spend_cap_usd), 0.0)
        self._enabled = enabled
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}
        self._abuse_buckets: dict[str, deque[float]] = {}
        self._global_daily_bucket: deque[float] = deque()
        self._global_spend_ledger: deque[tuple[float, float]] = deque()
        self._stage_reservations: dict[str, tuple[float, float, bool]] = {}
        self._charged_usage_ids: set[str] = set()

    def _prune_day(self, bucket: deque[float], now: float) -> None:
        cutoff = now - _DAY_SECONDS
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def _prune_hour(self, bucket: deque[float], now: float) -> None:
        cutoff = now - _HOUR_SECONDS
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def _prune_spend(self, now: float) -> None:
        cutoff = now - _DAY_SECONDS
        while self._global_spend_ledger and self._global_spend_ledger[0][0] <= cutoff:
            self._global_spend_ledger.popleft()

    def _counts(self, bucket: deque[float], now: float) -> tuple[int, int]:
        hour_cutoff = now - _HOUR_SECONDS
        hourly_used = sum(1 for ts in bucket if ts > hour_cutoff)
        daily_used = len(bucket)
        return hourly_used, daily_used

    def _check_and_record_abuse_locked(self, client_ip: str, now: float) -> None:
        abuse_bucket = self._abuse_buckets.setdefault(client_ip, deque())
        self._prune_hour(abuse_bucket, now)
        if len(abuse_bucket) >= self._abuse_hourly_limit:
            oldest = abuse_bucket[0] if abuse_bucket else now
            retry_after = max(int((oldest + _HOUR_SECONDS) - now) + 1, 1)
            raise RateLimitExceededError(
                message=(
                    f"Too many requests from this IP ({self._abuse_hourly_limit} requests/hour "
                    "platform abuse limit). Please wait briefly before trying again."
                ),
                hourly_limit=self._abuse_hourly_limit,
                daily_limit=self._daily_limit,
                hourly_remaining=0,
                daily_remaining=0,
                retry_after_seconds=retry_after,
                code="ABUSE_RATE_LIMIT_EXCEEDED",
                byok_bypassable=False,
            )
        abuse_bucket.append(now)

    def consume_abuse_guard(self, client_ip: str) -> None:
        """Apply platform anti-abuse throttling without deducting owner-funded chat quota."""
        if not self._enabled:
            return
        now = self._clock()
        with self._lock:
            self._check_and_record_abuse_locked(client_ip, now)

    def record_hosted_spend(self, estimated_cost_usd: float) -> None:
        """Accumulate estimated server-funded cloud spend inside the rolling 24h window."""
        if estimated_cost_usd <= 0.0:
            return
        now = self._clock()
        with self._lock:
            self._prune_spend(now)
            self._global_spend_ledger.append((now, float(estimated_cost_usd)))

    def inspect_global_daily_spend_usd(self) -> float:
        """Return rolling 24-hour estimated server-funded cloud spend in USD."""
        now = self._clock()
        with self._lock:
            self._prune_spend(now)
            direct_spend = sum(cost for _, cost in self._global_spend_ledger)
            stage_spend = sum(
                cost for ts, cost, _ in self._stage_reservations.values() if ts > now - _DAY_SECONDS
            )
            return round(direct_spend + stage_spend, 6)

    def inspect(self, client_ip: str, *, has_byok_key: bool = False) -> RateLimitQuotaStatus:
        """Read remaining owner-funded cloud quota without consuming a request slot."""
        now = self._clock()
        with self._lock:
            bucket = self._buckets.get(client_ip)
            if bucket is not None:
                self._prune_day(bucket, now)
                hourly_used, daily_used = self._counts(bucket, now)
            else:
                hourly_used, daily_used = 0, 0

        return RateLimitQuotaStatus(
            enabled=self._enabled,
            hourly_limit=self._hourly_limit,
            daily_limit=self._daily_limit,
            hourly_used=hourly_used,
            daily_used=daily_used,
            hourly_remaining=max(self._hourly_limit - hourly_used, 0),
            daily_remaining=max(self._daily_limit - daily_used, 0),
            bypassed_byok=has_byok_key,
            retry_after_seconds=0,
        )

    def consume(
        self,
        client_ip: str,
        *,
        has_byok_key: bool = False,
        is_local_mode: bool = False,
    ) -> RateLimitQuotaStatus:
        """Enforce anti-abuse guard and owner-funded cloud quota (exempting BYOK & local mode)."""
        if not self._enabled:
            return self.inspect(client_ip, has_byok_key=has_byok_key)

        now = self._clock()
        with self._lock:
            # Always enforce general anti-abuse guard (even for BYOK & local Ollama)
            self._check_and_record_abuse_locked(client_ip, now)

            if has_byok_key or is_local_mode:
                bucket = self._buckets.get(client_ip)
                if bucket is not None:
                    self._prune_day(bucket, now)
                    hourly_used, daily_used = self._counts(bucket, now)
                else:
                    hourly_used, daily_used = 0, 0
                return RateLimitQuotaStatus(
                    enabled=True,
                    hourly_limit=self._hourly_limit,
                    daily_limit=self._daily_limit,
                    hourly_used=hourly_used,
                    daily_used=daily_used,
                    hourly_remaining=max(self._hourly_limit - hourly_used, 0),
                    daily_remaining=max(self._daily_limit - daily_used, 0),
                    bypassed_byok=has_byok_key,
                    retry_after_seconds=0,
                )

            # Global daily hosted spend & query safeguards across all visitors combined
            self._prune_day(self._global_daily_bucket, now)
            self._prune_spend(now)
            if self._global_daily_spend_cap_usd > 0.0:
                current_spend = sum(cost for _, cost in self._global_spend_ledger)
                if current_spend >= self._global_daily_spend_cap_usd:
                    oldest_spend = (
                        self._global_spend_ledger[0][0] if self._global_spend_ledger else now
                    )
                    retry_after = max(int((oldest_spend + _DAY_SECONDS) - now) + 1, 60)
                    raise RateLimitExceededError(
                        message=(
                            "Daily shared demo inference budget has been reached for today. "
                            "Wait for the daily reset or add your own API key in Provider "
                            "Settings (BYOK) to continue immediately."
                        ),
                        hourly_limit=self._hourly_limit,
                        daily_limit=self._daily_limit,
                        hourly_remaining=0,
                        daily_remaining=0,
                        retry_after_seconds=retry_after,
                    )

            if self._global_daily_limit > 0 and len(self._global_daily_bucket) >= (
                self._global_daily_limit
            ):
                oldest_global = self._global_daily_bucket[0]
                retry_after = max(int((oldest_global + _DAY_SECONDS) - now) + 1, 60)
                raise RateLimitExceededError(
                    message=(
                        "Daily shared hosted demo capacity has been reached for today. "
                        "Wait for the daily reset or add your own API key in Provider "
                        "Settings (BYOK) to continue immediately."
                    ),
                    hourly_limit=self._hourly_limit,
                    daily_limit=self._daily_limit,
                    hourly_remaining=0,
                    daily_remaining=0,
                    retry_after_seconds=retry_after,
                )

            # Per-IP owner-funded cloud quota (10/hr, 25/day)
            bucket = self._buckets.setdefault(client_ip, deque())
            self._prune_day(bucket, now)
            hourly_used, daily_used = self._counts(bucket, now)

            if hourly_used >= self._hourly_limit:
                hour_cutoff = now - _HOUR_SECONDS
                oldest_in_hour = next((ts for ts in bucket if ts > hour_cutoff), now)
                retry_after = max(int((oldest_in_hour + _HOUR_SECONDS) - now) + 1, 1)
                raise RateLimitExceededError(
                    message=(
                        f"Hourly free demo quota reached ({self._hourly_limit} queries/hour). "
                        "Wait for renewal or add your own session API key in Provider Settings "
                        "(BYOK) to continue right away."
                    ),
                    hourly_limit=self._hourly_limit,
                    daily_limit=self._daily_limit,
                    hourly_remaining=0,
                    daily_remaining=max(self._daily_limit - daily_used, 0),
                    retry_after_seconds=retry_after,
                )

            if daily_used >= self._daily_limit:
                oldest_in_day = bucket[0] if bucket else now
                retry_after = max(int((oldest_in_day + _DAY_SECONDS) - now) + 1, 1)
                raise RateLimitExceededError(
                    message=(
                        f"Daily free demo quota reached ({self._daily_limit} queries/day). "
                        "Wait for renewal or add your own session API key in Provider Settings "
                        "(BYOK) to continue right away."
                    ),
                    hourly_limit=self._hourly_limit,
                    daily_limit=self._daily_limit,
                    hourly_remaining=max(self._hourly_limit - hourly_used, 0),
                    daily_remaining=0,
                    retry_after_seconds=retry_after,
                )

            bucket.append(now)
            self._global_daily_bucket.append(now)
            hourly_used += 1
            daily_used += 1

        return RateLimitQuotaStatus(
            enabled=True,
            hourly_limit=self._hourly_limit,
            daily_limit=self._daily_limit,
            hourly_used=hourly_used,
            daily_used=daily_used,
            hourly_remaining=max(self._hourly_limit - hourly_used, 0),
            daily_remaining=max(self._daily_limit - daily_used, 0),
            bypassed_byok=False,
            retry_after_seconds=0,
        )

    async def aconsume_abuse_guard(self, client_ip: str) -> None:
        self.consume_abuse_guard(client_ip)

    async def ainspect(self, client_ip: str, *, has_byok_key: bool = False) -> RateLimitQuotaStatus:
        return self.inspect(client_ip, has_byok_key=has_byok_key)

    async def ainspect_global_daily_spend_usd(self) -> float:
        return self.inspect_global_daily_spend_usd()

    async def arecord_hosted_spend(self, estimated_cost_usd: float) -> None:
        self.record_hosted_spend(estimated_cost_usd)

    async def asettle_spend(
        self, reservation_id: str, actual_cost_usd: float, *, release_unused: bool = False
    ) -> None:
        with self._lock:
            if reservation_id and reservation_id in self._stage_reservations:
                ts, reserved, settled = self._stage_reservations[reservation_id]
                if settled:
                    return
                final_cost = max(float(actual_cost_usd), 0.0)
                if not final_cost and not release_unused:
                    final_cost = reserved
                self._stage_reservations[reservation_id] = (ts, round(final_cost, 8), True)
                return
        if actual_cost_usd > 0.0:
            self.record_hosted_spend(actual_cost_usd)

    async def areserve_stage_spend(
        self,
        client_ip: str,
        *,
        usage_id: str,
        stage: str,
        reserve_cost_usd: float,
        has_byok_key: bool = False,
        is_local_mode: bool = False,
        charge_visible_query: bool = False,
    ) -> RateLimitQuotaStatus:
        if not self._enabled:
            return self.inspect(client_ip, has_byok_key=has_byok_key)
        now = self._clock()
        stage_ref = f"{usage_id}:{stage}"[:64]
        with self._lock:
            if has_byok_key or is_local_mode:
                return self.inspect(client_ip, has_byok_key=has_byok_key)
            if stage_ref in self._stage_reservations:
                status = self.inspect(client_ip, has_byok_key=False)
                return status.model_copy(update={"reservation_id": stage_ref})
            self._prune_spend(now)
            current_spend = sum(cost for _, cost in self._global_spend_ledger) + sum(
                cost for ts, cost, _ in self._stage_reservations.values() if ts > now - _DAY_SECONDS
            )
            reserved = max(float(reserve_cost_usd), 0.0)
            if (
                self._global_daily_spend_cap_usd > 0.0
                and reserved > 0.0
                and (
                    current_spend >= self._global_daily_spend_cap_usd
                    or current_spend + reserved > self._global_daily_spend_cap_usd + 1e-12
                )
            ):
                raise RateLimitExceededError(
                    message=(
                        "Daily shared demo inference budget has been reached for today. "
                        "Wait for the daily reset or add your own API key in Provider "
                        "Settings (BYOK) to continue immediately."
                    ),
                    hourly_limit=self._hourly_limit,
                    daily_limit=self._daily_limit,
                    hourly_remaining=0,
                    daily_remaining=0,
                    retry_after_seconds=60,
                )
            bucket = self._buckets.setdefault(client_ip, deque())
            self._prune_day(bucket, now)
            hourly_used, daily_used = self._counts(bucket, now)
            if charge_visible_query and usage_id not in self._charged_usage_ids:
                if hourly_used >= self._hourly_limit or daily_used >= self._daily_limit:
                    raise RateLimitExceededError(
                        message="Free demo quota reached.",
                        hourly_limit=self._hourly_limit,
                        daily_limit=self._daily_limit,
                        hourly_remaining=max(self._hourly_limit - hourly_used, 0),
                        daily_remaining=max(self._daily_limit - daily_used, 0),
                        retry_after_seconds=60,
                    )
                bucket.append(now)
                self._global_daily_bucket.append(now)
                self._charged_usage_ids.add(usage_id)
                hourly_used += 1
                daily_used += 1
            if reserved > 0.0:
                self._stage_reservations[stage_ref] = (now, round(reserved, 8), False)
            return RateLimitQuotaStatus(
                enabled=True,
                hourly_limit=self._hourly_limit,
                daily_limit=self._daily_limit,
                hourly_used=hourly_used,
                daily_used=daily_used,
                hourly_remaining=max(self._hourly_limit - hourly_used, 0),
                daily_remaining=max(self._daily_limit - daily_used, 0),
                bypassed_byok=False,
                retry_after_seconds=0,
                reservation_id=stage_ref if reserved > 0.0 else "",
            )

    async def aconsume(
        self,
        client_ip: str,
        *,
        has_byok_key: bool = False,
        is_local_mode: bool = False,
        reserve_cost_usd: float = 0.0,
        skip_abuse_check: bool = False,
    ) -> RateLimitQuotaStatus:
        _ = (reserve_cost_usd, skip_abuse_check)
        return self.consume(
            client_ip,
            has_byok_key=has_byok_key,
            is_local_mode=is_local_mode,
        )


class SQLiteRateLimiter(InMemoryIPRateLimiter):
    """Persistent SQLite-backed rate limiter, anti-abuse guard, and spend reservation ledger.

    Persists rolling 24-hour events across container/process restarts and guards concurrent
    admissions with an asyncio lock plus single-transaction SQLite operations.
    """

    def __init__(
        self,
        sqlite_repo: "SQLiteRepository",
        *,
        hourly_limit: int = 10,
        daily_limit: int = 25,
        abuse_hourly_limit: int = 60,
        global_daily_limit: int = 500,
        global_daily_spend_cap_usd: float = 0.70,
        enabled: bool = True,
        clock: Callable[[], float] = time.time,
    ) -> None:
        super().__init__(
            hourly_limit=hourly_limit,
            daily_limit=daily_limit,
            abuse_hourly_limit=abuse_hourly_limit,
            global_daily_limit=global_daily_limit,
            global_daily_spend_cap_usd=global_daily_spend_cap_usd,
            enabled=enabled,
            clock=clock,
        )
        self._repo = sqlite_repo
        self._async_lock = asyncio.Lock()

    async def aconsume_abuse_guard(self, client_ip: str) -> None:
        if not self._enabled:
            return
        now = self._clock()
        async with self._async_lock:
            allowed, retry_after = await self._repo.atomic_consume_abuse_event(
                client_ip=client_ip,
                now_epoch=now,
                abuse_hourly_limit=self._abuse_hourly_limit,
            )
        if not allowed:
            raise RateLimitExceededError(
                message=(
                    f"Too many requests from this IP ({self._abuse_hourly_limit} requests/hour "
                    "platform abuse limit). Please wait briefly before trying again."
                ),
                hourly_limit=self._abuse_hourly_limit,
                daily_limit=self._daily_limit,
                hourly_remaining=0,
                daily_remaining=0,
                retry_after_seconds=retry_after,
                code="ABUSE_RATE_LIMIT_EXCEEDED",
                byok_bypassable=False,
            )

    async def arecord_hosted_spend(self, estimated_cost_usd: float) -> None:
        if estimated_cost_usd <= 0.0:
            return
        now = self._clock()
        async with self._async_lock:
            await self._repo.record_rate_limit_spend(
                cost_usd=estimated_cost_usd,
                now_epoch=now,
                request_ref="",
                settled=True,
            )

    async def asettle_spend(
        self, reservation_id: str, actual_cost_usd: float, *, release_unused: bool = False
    ) -> None:
        """Replace a pre-execution reservation with actual estimated spend.

        If `actual_cost_usd <= 0` (e.g. missing usage telemetry or interrupted stream),
        keep the reservation unless dispatch was explicitly ruled out.
        """
        now = self._clock()
        async with self._async_lock:
            await self._repo.record_rate_limit_spend(
                cost_usd=actual_cost_usd,
                now_epoch=now,
                request_ref=reservation_id,
                release_unused=release_unused,
                settled=True,
            )

    async def ainspect_global_daily_spend_usd(self) -> float:
        now = self._clock()
        async with self._async_lock:
            return await self._repo.get_global_daily_spend_usd(now)

    async def ainspect(self, client_ip: str, *, has_byok_key: bool = False) -> RateLimitQuotaStatus:
        now = self._clock()
        async with self._async_lock:
            hourly_used, daily_used = await self._repo.get_rate_limit_counts(client_ip, now)
        return RateLimitQuotaStatus(
            enabled=self._enabled,
            hourly_limit=self._hourly_limit,
            daily_limit=self._daily_limit,
            hourly_used=hourly_used,
            daily_used=daily_used,
            hourly_remaining=max(self._hourly_limit - hourly_used, 0),
            daily_remaining=max(self._daily_limit - daily_used, 0),
            bypassed_byok=has_byok_key,
            retry_after_seconds=0,
        )

    async def aconsume(
        self,
        client_ip: str,
        *,
        has_byok_key: bool = False,
        is_local_mode: bool = False,
        reserve_cost_usd: float = DEFAULT_FAST_RAG_RESERVE_USD,
        skip_abuse_check: bool = False,
    ) -> RateLimitQuotaStatus:
        if not self._enabled:
            return await self.ainspect(client_ip, has_byok_key=has_byok_key)

        now = self._clock()
        request_ref = f"rsv_{uuid4().hex[:16]}"
        async with self._async_lock:
            result = await self._repo.atomic_consume_rate_limit(
                client_ip=client_ip,
                now_epoch=now,
                hourly_limit=self._hourly_limit,
                daily_limit=self._daily_limit,
                abuse_hourly_limit=self._abuse_hourly_limit,
                global_daily_limit=self._global_daily_limit,
                global_daily_spend_cap_usd=self._global_daily_spend_cap_usd,
                has_byok_key=has_byok_key,
                is_local_mode=is_local_mode,
                reserve_cost_usd=reserve_cost_usd,
                request_ref=request_ref,
                skip_abuse_check=skip_abuse_check,
            )

        if not result["allowed"]:
            reason = result["reason"]
            hourly_used = int(result["hourly_used"])
            daily_used = int(result["daily_used"])
            retry_after = int(result["retry_after_seconds"])
            if reason == "abuse":
                raise RateLimitExceededError(
                    message=(
                        f"Too many requests from this IP ({self._abuse_hourly_limit} "
                        "requests/hour platform abuse limit). Please wait briefly before "
                        "trying again."
                    ),
                    hourly_limit=self._abuse_hourly_limit,
                    daily_limit=self._daily_limit,
                    hourly_remaining=0,
                    daily_remaining=0,
                    retry_after_seconds=retry_after,
                    code="ABUSE_RATE_LIMIT_EXCEEDED",
                    byok_bypassable=False,
                )
            if reason == "global_spend":
                raise RateLimitExceededError(
                    message=(
                        "Daily shared demo inference budget has been reached for today. "
                        "Wait for the daily reset or add your own API key in Provider "
                        "Settings (BYOK) to continue immediately."
                    ),
                    hourly_limit=self._hourly_limit,
                    daily_limit=self._daily_limit,
                    hourly_remaining=0,
                    daily_remaining=0,
                    retry_after_seconds=retry_after,
                )
            if reason == "global_query":
                raise RateLimitExceededError(
                    message=(
                        "Daily shared hosted demo capacity has been reached for today. "
                        "Wait for the daily reset or add your own API key in Provider "
                        "Settings (BYOK) to continue immediately."
                    ),
                    hourly_limit=self._hourly_limit,
                    daily_limit=self._daily_limit,
                    hourly_remaining=0,
                    daily_remaining=0,
                    retry_after_seconds=retry_after,
                )
            if reason == "hourly":
                raise RateLimitExceededError(
                    message=(
                        f"Hourly free demo quota reached ({self._hourly_limit} queries/hour). "
                        "Wait for renewal or add your own session API key in Provider Settings "
                        "(BYOK) to continue right away."
                    ),
                    hourly_limit=self._hourly_limit,
                    daily_limit=self._daily_limit,
                    hourly_remaining=0,
                    daily_remaining=max(self._daily_limit - daily_used, 0),
                    retry_after_seconds=retry_after,
                )
            raise RateLimitExceededError(
                message=(
                    f"Daily free demo quota reached ({self._daily_limit} queries/day). "
                    "Wait for renewal or add your own session API key in Provider Settings "
                    "(BYOK) to continue right away."
                ),
                hourly_limit=self._hourly_limit,
                daily_limit=self._daily_limit,
                hourly_remaining=max(self._hourly_limit - hourly_used, 0),
                daily_remaining=0,
                retry_after_seconds=retry_after,
            )

        hourly_used = int(result["hourly_used"])
        daily_used = int(result["daily_used"])
        return RateLimitQuotaStatus(
            enabled=True,
            hourly_limit=self._hourly_limit,
            daily_limit=self._daily_limit,
            hourly_used=hourly_used,
            daily_used=daily_used,
            hourly_remaining=max(self._hourly_limit - hourly_used, 0),
            daily_remaining=max(self._daily_limit - daily_used, 0),
            bypassed_byok=has_byok_key,
            retry_after_seconds=0,
            reservation_id=str(result.get("reservation_id", "")),
        )

    async def areserve_stage_spend(
        self,
        client_ip: str,
        *,
        usage_id: str,
        stage: str,
        reserve_cost_usd: float,
        has_byok_key: bool = False,
        is_local_mode: bool = False,
        charge_visible_query: bool = False,
    ) -> RateLimitQuotaStatus:
        if not self._enabled:
            return await self.ainspect(client_ip, has_byok_key=has_byok_key)
        now = self._clock()
        async with self._async_lock:
            result = await self._repo.atomic_reserve_stage_spend(
                client_ip=client_ip,
                now_epoch=now,
                usage_id=usage_id,
                stage=stage,
                hourly_limit=self._hourly_limit,
                daily_limit=self._daily_limit,
                global_daily_limit=self._global_daily_limit,
                global_daily_spend_cap_usd=self._global_daily_spend_cap_usd,
                has_byok_key=has_byok_key,
                is_local_mode=is_local_mode,
                reserve_cost_usd=reserve_cost_usd,
                charge_visible_query=charge_visible_query,
            )
        if not result["allowed"]:
            reason = result["reason"]
            hourly_used = int(result["hourly_used"])
            daily_used = int(result["daily_used"])
            retry_after = int(result["retry_after_seconds"])
            if reason == "global_spend":
                raise RateLimitExceededError(
                    message=(
                        "Daily shared demo inference budget has been reached for today. "
                        "Wait for the daily reset or add your own API key in Provider "
                        "Settings (BYOK) to continue immediately."
                    ),
                    hourly_limit=self._hourly_limit,
                    daily_limit=self._daily_limit,
                    hourly_remaining=0,
                    daily_remaining=0,
                    retry_after_seconds=retry_after,
                )
            if reason == "global_query":
                raise RateLimitExceededError(
                    message=(
                        "Daily shared hosted demo capacity has been reached for today. "
                        "Wait for the daily reset or add your own API key in Provider "
                        "Settings (BYOK) to continue immediately."
                    ),
                    hourly_limit=self._hourly_limit,
                    daily_limit=self._daily_limit,
                    hourly_remaining=0,
                    daily_remaining=0,
                    retry_after_seconds=retry_after,
                )
            if reason == "hourly":
                raise RateLimitExceededError(
                    message=(
                        f"Hourly free demo quota reached ({self._hourly_limit} queries/hour). "
                        "Wait for renewal or add your own session API key in Provider Settings "
                        "(BYOK) to continue right away."
                    ),
                    hourly_limit=self._hourly_limit,
                    daily_limit=self._daily_limit,
                    hourly_remaining=0,
                    daily_remaining=max(self._daily_limit - daily_used, 0),
                    retry_after_seconds=retry_after,
                )
            raise RateLimitExceededError(
                message=(
                    f"Daily free demo quota reached ({self._daily_limit} queries/day). "
                    "Wait for renewal or add your own session API key in Provider Settings "
                    "(BYOK) to continue right away."
                ),
                hourly_limit=self._hourly_limit,
                daily_limit=self._daily_limit,
                hourly_remaining=max(self._hourly_limit - hourly_used, 0),
                daily_remaining=0,
                retry_after_seconds=retry_after,
            )
        hourly_used = int(result["hourly_used"])
        daily_used = int(result["daily_used"])
        return RateLimitQuotaStatus(
            enabled=True,
            hourly_limit=self._hourly_limit,
            daily_limit=self._daily_limit,
            hourly_used=hourly_used,
            daily_used=daily_used,
            hourly_remaining=max(self._hourly_limit - hourly_used, 0),
            daily_remaining=max(self._daily_limit - daily_used, 0),
            bypassed_byok=has_byok_key,
            retry_after_seconds=0,
            reservation_id=str(result.get("reservation_id", "")),
        )
