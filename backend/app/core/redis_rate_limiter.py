"""Optional authoritative Redis distributed quota & spend store (Step 9, default OFF).

Enforces a single shared atomic ledger across multiple backend replicas:
- Never double-counts between Redis and SQLite.
- Idempotent per `(usage_id, stage)` reservation and reconciliation.
- Fails CLOSED (`QuotaStoreUnavailableError`) for paid execution if Redis is unreachable
  rather than silently falling back to per-replica local limits.
"""

from __future__ import annotations

import asyncio
import json

from pydantic import BaseModel, ConfigDict

from app.workers.redis_queue import (
    AsyncRedisClientProtocol,
    InMemoryRedisBackend,
    RedisUnavailableError,
)

# Standalone Redis. Bucket timestamps come from Redis so replicas agree at rollover.
# Receipts expire after 48 hours. Store money in integer hundred-millionths of a USD.
_ATOMIC_STAGE = """
redis.replicate_commands()
local now = tonumber(redis.call('TIME')[1])
local day = math.floor(now / 86400)
local usage = ARGV[7]
local rec = redis.call('GET', KEYS[3])
local r = rec and cjson.decode(rec) or nil
local bucket = KEYS[1] .. ':' .. (r and r.day or day)
local hits = KEYS[4] .. ':turns'
local total = tonumber(redis.call('GET', bucket) or '0')
local amount = tonumber(ARGV[2])
redis.call('ZREMRANGEBYSCORE', hits, '-inf', now - 86400)
local cur_h = redis.call('ZCOUNT', hits, '(' .. (now - 3600), '+inf')
local cur_d = redis.call('ZCARD', hits)
if ARGV[1] == 'inspect' then return {1, total, 0, cur_h, cur_d} end
if ARGV[1] == 'settle' then
    if r and not r.done then
        total = math.max(0, total - r.amount + amount)
        r.amount = amount
        r.done = true
        redis.call('SET', bucket, total, 'EX', 259200)
        redis.call('SET', KEYS[3], cjson.encode(r), 'KEEPTTL')
    end
    return {1, total, 0, cur_h, cur_d}
end
if r then return {2, total, r.amount, cur_h, cur_d} end
local visible = ARGV[5] == '1' and not redis.call('ZSCORE', hits, usage)
if visible and cur_h >= tonumber(ARGV[4]) then
    return {-1, total, 0, cur_h, cur_d}
end
local day_lim = tonumber(ARGV[6])
if visible and day_lim > 0 and cur_d >= day_lim then
    return {-3, total, 0, cur_h, cur_d}
end
local cap = tonumber(ARGV[3])
if cap > 0 and total + amount > cap then return {-2, total, 0, cur_h, cur_d} end
local turns = KEYS[1] .. ':global-turns'
local limit = tonumber(ARGV[8])
if visible and limit > 0 then
    redis.call('ZREMRANGEBYSCORE', turns, '-inf', now - 86400)
    if not redis.call('ZSCORE', turns, usage) and redis.call('ZCARD', turns) >= limit then
        return {-4, total, 0, cur_h, cur_d}
    end
    redis.call('ZADD', turns, 'NX', now, usage)
    redis.call('EXPIRE', turns, 86400)
end
if visible then
    redis.call('ZADD', hits, now, usage)
    redis.call('EXPIRE', hits, 86400)
    cur_h = cur_h + 1
    cur_d = cur_d + 1
end
redis.call('SET', bucket, total + amount, 'EX', 259200)
redis.call('SET', KEYS[3], cjson.encode({day=day, amount=amount, done=false}), 'EX', 172800)
return {1, total + amount, amount, cur_h, cur_d}
"""
_SCALE = 100_000_000


class QuotaStoreUnavailableError(RuntimeError):
    """Raised when the authoritative distributed quota store cannot be reached."""


class DistributedReservationOutcome(BaseModel):
    """Outcome of a single atomic distributed quota reservation attempt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed: bool
    reason: str = ""
    idempotent_replay: bool = False
    reserved_cost_usd: float = 0.0
    total_spend_usd: float = 0.0
    hourly_used: int = 0
    daily_used: int = 0


class RedisDistributedQuotaStore:
    """Single authoritative shared quota & spend store across horizontally scaled replicas."""

    def __init__(
        self,
        *,
        redis_client: AsyncRedisClientProtocol,
        daily_spend_cap_usd: float = 0.70,
        queries_per_hour: int = 10,
        queries_per_day: int = 30,
        global_daily_limit: int = 0,
        namespace: str = "sovereign_rag",
    ) -> None:
        self._redis = redis_client
        self._daily_spend_cap_usd = max(0.0, float(daily_spend_cap_usd))
        self._queries_per_hour = max(1, int(queries_per_hour))
        self._global_limit = max(global_daily_limit, 0)
        self._queries_per_day = max(1, int(queries_per_day))
        self._ns = namespace.strip(":") or "sovereign_rag"
        self._lock = asyncio.Lock()

    async def _atomic(self, op, usage, stage, cost, ip="", visible=False):
        try:
            return await self._redis.eval(
                _ATOMIC_STAGE,
                4,
                self._totals_key(),
                self._ip_count_key(ip),
                f"{self._ns}:receipt:{len(usage)}:{usage}:{stage}",
                self._ip_day_count_key(ip),
                op,
                round(cost * _SCALE),
                round(self._daily_spend_cap_usd * _SCALE),
                self._queries_per_hour,
                int(visible),
                self._queries_per_day,
                usage,
                self._global_limit,
            )
        except Exception as exc:
            raise QuotaStoreUnavailableError("Redis quota transaction failed.") from exc

    def _reservations_hash(self) -> str:
        return f"{self._ns}:quota:reservations"

    def _totals_key(self) -> str:
        return f"{self._ns}:quota:daily_spend_usd"

    def _ip_count_key(self, client_ip: str) -> str:
        return f"{self._ns}:quota:ip:{client_ip}:hourly"

    def _ip_day_count_key(self, client_ip: str) -> str:
        return f"{self._ns}:quota:ip:{client_ip}:daily"

    async def inspect_quota(self, client_ip: str):
        """Read the same counters used by reservation without charging a turn."""
        from app.core.exceptions import QuotaStoreUnavailableHttpError
        from app.core.rate_limiter import RateLimitQuotaStatus

        try:
            if isinstance(self._redis, InMemoryRedisBackend):
                hour = int(await self._redis.get(self._ip_count_key(client_ip)) or "0")
                day = int(await self._redis.get(self._ip_day_count_key(client_ip)) or "0")
            else:
                _, _, _, hour, day = await self._atomic("inspect", "", "", 0, client_ip)
        except (QuotaStoreUnavailableError, RedisUnavailableError) as exc:
            raise QuotaStoreUnavailableHttpError("Quota unavailable") from exc
        return RateLimitQuotaStatus(
            hourly_limit=self._queries_per_hour,
            hourly_used=hour,
            hourly_remaining=max(0, self._queries_per_hour - hour),
            daily_limit=self._queries_per_day,
            daily_used=day,
            daily_remaining=max(0, self._queries_per_day - day),
        )

    async def reserve_stage_spend(
        self,
        *,
        client_ip: str,
        usage_id: str,
        stage: str,
        estimated_cost_usd: float,
        count_visible_query: bool = False,
    ) -> DistributedReservationOutcome:
        """Atomically check and reserve spend + optional visible query count in Redis."""
        cost = max(0.0, float(estimated_cost_usd))
        if not isinstance(self._redis, InMemoryRedisBackend):
            res = await self._atomic(
                "reserve",
                usage_id,
                stage,
                cost,
                client_ip,
                count_visible_query,
            )
            code, total, reserved = res[0], res[1], res[2]
            cur_h = int(res[3]) if len(res) > 3 else 0
            cur_d = int(res[4]) if len(res) > 4 else 0
            return DistributedReservationOutcome(
                allowed=code > 0,
                idempotent_replay=code == 2,
                reserved_cost_usd=reserved / _SCALE,
                total_spend_usd=total / _SCALE,
                hourly_used=cur_h,
                daily_used=cur_d,
                reason={
                    -1: "hourly_rate_limit_exceeded",
                    -2: "global_daily_spend_cap_exceeded",
                    -4: "global_daily_limit_exceeded",
                    -3: "daily_rate_limit_exceeded",
                }.get(code, ""),
            )
        stage_key = f"{usage_id}:{stage}"
        async with self._lock:
            try:
                existing_raw = await self._redis.hget(self._reservations_hash(), stage_key)
                current_spend = float(await self._redis.get(self._totals_key()) or "0.0")
                ip_count = int(await self._redis.get(self._ip_count_key(client_ip)) or "0")
                ip_day_count = int(
                    await self._redis.get(self._ip_day_count_key(client_ip)) or "0"
                )
                if existing_raw is not None:
                    existing = json.loads(existing_raw)
                    return DistributedReservationOutcome(
                        allowed=True,
                        idempotent_replay=True,
                        reserved_cost_usd=float(existing.get("cost_usd", 0.0)),
                        total_spend_usd=current_spend,
                        hourly_used=ip_count,
                        daily_used=ip_day_count,
                    )

                visible_key = f"{self._ns}:visible:{client_ip}:{usage_id}"
                if count_visible_query and await self._redis.get(visible_key):
                    count_visible_query = False
                if count_visible_query:
                    if ip_count >= self._queries_per_hour:
                        return DistributedReservationOutcome(
                            allowed=False,
                            reason="hourly_rate_limit_exceeded",
                            total_spend_usd=current_spend,
                            hourly_used=ip_count,
                            daily_used=ip_day_count,
                        )
                    if ip_day_count >= self._queries_per_day:
                        return DistributedReservationOutcome(
                            allowed=False,
                            reason="daily_rate_limit_exceeded",
                            total_spend_usd=current_spend,
                            hourly_used=ip_count,
                            daily_used=ip_day_count,
                        )

                projected = round(current_spend + cost, 8)
                if self._daily_spend_cap_usd > 0 and projected > self._daily_spend_cap_usd + 1e-9:
                    return DistributedReservationOutcome(
                        allowed=False,
                        reason="global_daily_spend_cap_exceeded",
                        total_spend_usd=current_spend,
                        hourly_used=ip_count,
                        daily_used=ip_day_count,
                    )

                await self._redis.set(self._totals_key(), f"{projected:.8f}", ex=86400)
                if count_visible_query:
                    await self._redis.set(visible_key, "1", ex=86400)
                    ip_count += 1
                    ip_day_count += 1
                    await self._redis.set(
                        self._ip_count_key(client_ip),
                        str(ip_count),
                        ex=3600,
                    )
                    await self._redis.set(
                        self._ip_day_count_key(client_ip),
                        str(ip_day_count),
                        ex=86400,
                    )
                await self._redis.hset(
                    self._reservations_hash(),
                    stage_key,
                    json.dumps(
                        {
                            "usage_id": usage_id,
                            "stage": stage,
                            "client_ip": client_ip,
                            "cost_usd": cost,
                            "settled": False,
                        }
                    ),
                )
                return DistributedReservationOutcome(
                    allowed=True,
                    reserved_cost_usd=cost,
                    total_spend_usd=projected,
                    hourly_used=ip_count,
                    daily_used=ip_day_count,
                )
            except RedisUnavailableError as exc:
                raise QuotaStoreUnavailableError(
                    "Authoritative distributed quota store is unavailable; refusing paid execution."
                ) from exc

    async def reconcile_stage_spend(
        self,
        *,
        usage_id: str,
        stage: str,
        actual_cost_usd: float,
    ) -> float:
        """Idempotently settle a prior stage reservation to actual spend; returns daily total."""
        actual = max(0.0, float(actual_cost_usd))
        if not isinstance(self._redis, InMemoryRedisBackend):
            res = await self._atomic("settle", usage_id, stage, actual)
            return res[1] / _SCALE
        stage_key = f"{usage_id}:{stage}"
        async with self._lock:
            try:
                raw = await self._redis.hget(self._reservations_hash(), stage_key)
                current_spend = float(await self._redis.get(self._totals_key()) or "0.0")
                if raw is None:
                    return current_spend
                rec = json.loads(raw)
                if rec.get("settled"):
                    return current_spend
                reserved = float(rec.get("cost_usd", 0.0))
                adjusted = max(0.0, round(current_spend - reserved + actual, 8))
                rec["cost_usd"] = actual
                rec["settled"] = True
                await self._redis.set(self._totals_key(), f"{adjusted:.8f}", ex=86400)
                await self._redis.hset(self._reservations_hash(), stage_key, json.dumps(rec))
                return adjusted
            except RedisUnavailableError as exc:
                raise QuotaStoreUnavailableError(
                    "Authoritative distributed quota store unavailable during reconciliation."
                ) from exc
