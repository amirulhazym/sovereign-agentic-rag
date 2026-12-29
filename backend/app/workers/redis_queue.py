"""Optional Redis-backed ingestion job queue sharing Step 8 job contracts (default OFF).

Disabled by default so single-node SQLite deployments never require `redis`. When enabled,
provides idempotent job enqueueing, TTL-bounded worker leases, stranded-lease recovery,
explicit job cancellation, and safe credential redaction.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from app.services.ingestion_jobs import IngestionJobRecord


class RedisUnavailableError(RuntimeError):
    """Raised when the optional Redis backend is unreachable or returns an I/O error."""


def redact_redis_url(url: str) -> str:
    """Mask embedded credentials in a Redis connection URI before logging or diagnostics."""
    if not url:
        return ""
    parsed = urlsplit(url)
    if not parsed.username and not parsed.password:
        return url
    host_part = parsed.hostname or ""
    if parsed.port:
        host_part = f"{host_part}:{parsed.port}"
    netloc = f"***@{host_part}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


class AsyncRedisClientProtocol(Protocol):
    """Narrow async Redis surface needed by `RedisJobQueue` and `RedisDistributedQuotaStore`."""

    async def ping(self) -> bool: ...

    async def get(self, key: str) -> str | None: ...

    async def set(
        self,
        key: str,
        value: str,
        *,
        nx: bool = False,
        ex: float | None = None,
    ) -> bool: ...

    async def delete(self, *keys: str) -> int: ...

    async def lpush(self, key: str, value: str) -> int: ...

    async def rpop(self, key: str) -> str | None: ...

    async def lrem(self, key: str, count: int, value: str) -> int: ...

    async def hset(self, key: str, field: str, value: str) -> int: ...

    async def hget(self, key: str, field: str) -> str | None: ...

    async def hdel(self, key: str, field: str) -> int: ...

    async def hgetall(self, key: str) -> dict[str, str]: ...


class InMemoryRedisBackend:
    """Deterministic in-process async Redis fake with injectable clock, TTL, and outage switch."""

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.time
        self._unavailable = False
        self._kv: dict[str, tuple[str, float | None]] = {}
        self._lists: dict[str, deque[str]] = {}
        self._hashes: dict[str, dict[str, str]] = {}

    def set_unavailable(self, unavailable: bool) -> None:
        self._unavailable = bool(unavailable)

    def _check_up(self) -> None:
        if self._unavailable:
            raise RedisUnavailableError("Redis backend is currently unavailable.")

    def _evict_if_expired(self, key: str) -> None:
        item = self._kv.get(key)
        if item is not None:
            _, exp = item
            if exp is not None and self._clock() >= exp:
                del self._kv[key]

    async def ping(self) -> bool:
        self._check_up()
        return True

    async def get(self, key: str) -> str | None:
        self._check_up()
        self._evict_if_expired(key)
        item = self._kv.get(key)
        return None if item is None else item[0]

    async def set(
        self,
        key: str,
        value: str,
        *,
        nx: bool = False,
        ex: float | None = None,
    ) -> bool:
        self._check_up()
        self._evict_if_expired(key)
        if nx and key in self._kv:
            return False
        exp = (self._clock() + float(ex)) if ex is not None else None
        self._kv[key] = (value, exp)
        return True

    async def delete(self, *keys: str) -> int:
        self._check_up()
        removed = 0
        for key in keys:
            if key in self._kv:
                del self._kv[key]
                removed += 1
            if key in self._lists:
                del self._lists[key]
                removed += 1
            if key in self._hashes:
                del self._hashes[key]
                removed += 1
        return removed

    async def lpush(self, key: str, value: str) -> int:
        self._check_up()
        dq = self._lists.setdefault(key, deque())
        dq.appendleft(value)
        return len(dq)

    async def rpop(self, key: str) -> str | None:
        self._check_up()
        dq = self._lists.get(key)
        if not dq:
            return None
        return dq.pop()

    async def lrem(self, key: str, count: int, value: str) -> int:
        self._check_up()
        dq = self._lists.get(key)
        if not dq:
            return 0
        removed = 0
        kept: deque[str] = deque()
        for item in dq:
            if item == value and (count == 0 or removed < abs(count)):
                removed += 1
            else:
                kept.append(item)
        self._lists[key] = kept
        return removed

    async def hset(self, key: str, field: str, value: str) -> int:
        self._check_up()
        h = self._hashes.setdefault(key, {})
        is_new = 0 if field in h else 1
        h[field] = value
        return is_new

    async def hget(self, key: str, field: str) -> str | None:
        self._check_up()
        return self._hashes.get(key, {}).get(field)

    async def hdel(self, key: str, field: str) -> int:
        self._check_up()
        h = self._hashes.get(key)
        if h and field in h:
            del h[field]
            return 1
        return 0

    async def hgetall(self, key: str) -> dict[str, str]:
        self._check_up()
        return dict(self._hashes.get(key, {}))


def create_optional_redis_client(redis_url: str) -> Any:
    """Lazily construct a real `redis.asyncio.Redis` client only when explicitly enabled."""
    try:
        import redis.asyncio as aioredis  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Optional package 'redis' is not installed. Install redis>=5.0 to enable REDIS_ENABLED."
        ) from exc
    return aioredis.from_url(redis_url, decode_responses=True)


class RedisJobQueue:
    """Idempotent Redis queue sharing Step 8's `IngestionJobRecord` contract."""

    def __init__(
        self,
        *,
        redis_client: AsyncRedisClientProtocol,
        namespace: str = "sovereign_rag",
        lease_seconds: float = 60.0,
    ) -> None:
        self._redis = redis_client
        self._ns = namespace.strip(":") or "sovereign_rag"
        self._lease_seconds = max(1.0, float(lease_seconds))

    def _queue_key(self) -> str:
        return f"{self._ns}:jobs:queued"

    def _jobs_hash(self) -> str:
        return f"{self._ns}:jobs:records"

    def _leases_hash(self) -> str:
        return f"{self._ns}:jobs:leases"

    def _idem_key(
        self, tenant_id: str, collection_id: str, doc_id: str, revision: str, stage: str
    ) -> str:
        return f"{self._ns}:jobs:idem:{tenant_id}:{collection_id}:{doc_id}:{revision}:{stage}"

    async def enqueue_job(
        self,
        *,
        tenant_id: str = "default",
        collection_id: str,
        doc_id: str,
        revision: str,
        stage: str = "core_index",
        max_attempts: int = 3,
        now_epoch: float | None = None,
    ) -> IngestionJobRecord:
        ts = float(now_epoch if now_epoch is not None else time.time())
        idem_key = self._idem_key(tenant_id, collection_id, doc_id, revision, stage)
        existing_id = await self._redis.get(idem_key)
        if existing_id:
            raw = await self._redis.hget(self._jobs_hash(), existing_id)
            if raw:
                return IngestionJobRecord.model_validate_json(raw)

        job = IngestionJobRecord(
            job_id=f"rjob_{uuid4().hex[:14]}",
            tenant_id=tenant_id,
            collection_id=collection_id,
            doc_id=doc_id,
            revision=revision,
            stage=stage,
            attempt=0,
            max_attempts=max(1, int(max_attempts)),
            status="queued",
            created_at_epoch=ts,
            updated_at_epoch=ts,
        )
        claimed_idem = await self._redis.set(idem_key, job.job_id, nx=True)
        if not claimed_idem:
            winner_id = await self._redis.get(idem_key)
            if winner_id:
                raw = await self._redis.hget(self._jobs_hash(), winner_id)
                if raw:
                    return IngestionJobRecord.model_validate_json(raw)

        await self._redis.hset(self._jobs_hash(), job.job_id, job.model_dump_json())
        await self._redis.lpush(self._queue_key(), job.job_id)
        return job

    async def claim_next_job(
        self,
        *,
        worker_id: str,
        now_epoch: float,
        lease_seconds: float | None = None,
    ) -> IngestionJobRecord | None:
        ttl = max(1.0, float(lease_seconds or self._lease_seconds))
        while True:
            job_id = await self._redis.rpop(self._queue_key())
            if not job_id:
                return None
            raw = await self._redis.hget(self._jobs_hash(), job_id)
            if not raw:
                continue
            job = IngestionJobRecord.model_validate_json(raw)
            if job.status in ("completed", "cancelled", "quarantined"):
                continue
            updated = job.model_copy(
                update={
                    "status": "running",
                    "attempt": job.attempt + 1,
                    "lease_owner": worker_id,
                    "lease_expires_at": float(now_epoch) + ttl,
                    "updated_at_epoch": float(now_epoch),
                }
            )
            await self._redis.hset(self._jobs_hash(), job_id, updated.model_dump_json())
            await self._redis.hset(
                self._leases_hash(),
                job_id,
                json.dumps({"worker_id": worker_id, "expires_at": updated.lease_expires_at}),
            )
            return updated

    async def ack_job(self, job_id: str, *, now_epoch: float | None = None) -> IngestionJobRecord:
        ts = float(now_epoch if now_epoch is not None else time.time())
        raw = await self._redis.hget(self._jobs_hash(), job_id)
        if not raw:
            raise ValueError(f"Unknown Redis job: {job_id}")
        job = IngestionJobRecord.model_validate_json(raw)
        done = job.model_copy(
            update={
                "status": "completed",
                "lease_owner": "",
                "lease_expires_at": 0.0,
                "updated_at_epoch": ts,
            }
        )
        await self._redis.hset(self._jobs_hash(), job_id, done.model_dump_json())
        await self._redis.hdel(self._leases_hash(), job_id)
        return done

    async def cancel_job(self, job_id: str, *, now_epoch: float | None = None) -> bool:
        ts = float(now_epoch if now_epoch is not None else time.time())
        raw = await self._redis.hget(self._jobs_hash(), job_id)
        if not raw:
            return False
        job = IngestionJobRecord.model_validate_json(raw)
        cancelled = job.model_copy(
            update={
                "status": "cancelled",
                "lease_owner": "",
                "lease_expires_at": 0.0,
                "error_category": "cancelled",
                "updated_at_epoch": ts,
            }
        )
        await self._redis.hset(self._jobs_hash(), job_id, cancelled.model_dump_json())
        await self._redis.hdel(self._leases_hash(), job_id)
        await self._redis.lrem(self._queue_key(), 0, job_id)
        return True

    async def recover_stranded_jobs(self, *, now_epoch: float) -> int:
        leases = await self._redis.hgetall(self._leases_hash())
        recovered = 0
        for job_id, lease_raw in leases.items():
            meta = json.loads(lease_raw)
            if float(meta.get("expires_at", 0.0)) > float(now_epoch):
                continue
            raw = await self._redis.hget(self._jobs_hash(), job_id)
            await self._redis.hdel(self._leases_hash(), job_id)
            if not raw:
                continue
            job = IngestionJobRecord.model_validate_json(raw)
            if job.status != "running":
                continue
            if job.attempt >= job.max_attempts:
                updated = job.model_copy(
                    update={
                        "status": "quarantined",
                        "lease_owner": "",
                        "lease_expires_at": 0.0,
                        "error_category": "lease_expired_exhausted",
                        "updated_at_epoch": float(now_epoch),
                    }
                )
                await self._redis.hset(self._jobs_hash(), job_id, updated.model_dump_json())
            else:
                updated = job.model_copy(
                    update={
                        "status": "queued",
                        "lease_owner": "",
                        "lease_expires_at": 0.0,
                        "updated_at_epoch": float(now_epoch),
                    }
                )
                await self._redis.hset(self._jobs_hash(), job_id, updated.model_dump_json())
                await self._redis.lpush(self._queue_key(), job_id)
            recovered += 1
        return recovered
