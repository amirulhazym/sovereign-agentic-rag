"""Provider-agnostic per-IP quota, general anti-abuse guard, and global spend safeguard."""

import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import Request
from pydantic import BaseModel, ConfigDict

from app.core.exceptions import RateLimitExceededError

_HOUR_SECONDS = 3600.0
_DAY_SECONDS = 86400.0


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
            return round(sum(cost for _, cost in self._global_spend_ledger), 6)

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
