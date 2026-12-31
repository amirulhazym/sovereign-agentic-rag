"""Replaceable upload payload storage abstraction & SQLite adapter (Task 2).

Decouples durable raw upload byte persistence from ingestion orchestration so local SQLite
or persistent-volume deployments recover cleanly after hard process crashes without
mandatory cloud storage, while allowing future S3/object-storage adapters behind the exact
same `PayloadStoreProtocol`.

Security invariant: NEVER log raw document bytes or file contents.
"""

from __future__ import annotations

import hashlib
import time
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from app.repositories.sqlite_repo import SQLiteRepository


class PayloadStorageLimitError(RuntimeError):
    """Raised when an upload payload exceeds per-file or aggregate staging storage limits."""


class StoredUploadPayload(BaseModel):
    """Durable source bytes retrieved for crash-safe ingestion replay."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    filename: str
    content_hash: str
    payload: bytes
    byte_size: int
    created_at_epoch: float = 0.0


class PayloadStoreProtocol(Protocol):
    """Replaceable source-payload staging seam (SQLite / local disk / future object storage)."""

    async def save_payload(
        self,
        *,
        job_id: str,
        filename: str,
        content_hash: str,
        payload: bytes,
        now_epoch: float | None = None,
    ) -> int: ...

    async def load_payload(self, job_id: str) -> StoredUploadPayload | None: ...

    async def delete_payload(self, job_id: str) -> bool: ...

    async def cleanup_orphaned_payloads(self) -> int: ...


class SQLitePayloadStore:
    """SQLite-backed durable upload payload store enforcing size and aggregate caps."""

    def __init__(
        self,
        *,
        sqlite_repo: SQLiteRepository,
        max_payload_bytes: int = 15 * 1024 * 1024,
        max_total_bytes: int = 100 * 1024 * 1024,
    ) -> None:
        self._sqlite = sqlite_repo
        self._max_payload_bytes = max(1, int(max_payload_bytes))
        self._max_total_bytes = max(self._max_payload_bytes, int(max_total_bytes))

    def stage_limits(self, repo: SQLiteRepository) -> tuple[int, int]:
        """Use the same SQLite transaction for the job and immutable bytes."""
        if repo is not self._sqlite:
            raise ValueError("SQLite job and payload must share a repository")
        return self._max_payload_bytes, self._max_total_bytes

    async def save_payload(
        self,
        *,
        job_id: str,
        filename: str,
        content_hash: str,
        payload: bytes,
        now_epoch: float | None = None,
    ) -> int:
        byte_size = len(payload)
        if byte_size > self._max_payload_bytes:
            raise PayloadStorageLimitError(
                f"Upload payload ({byte_size} bytes) exceeds per-file staging cap "
                f"({self._max_payload_bytes} bytes)."
            )
        current_total = await self._sqlite.get_total_ingestion_payload_bytes()
        if current_total + byte_size > self._max_total_bytes:
            raise PayloadStorageLimitError(
                "Aggregate durable upload staging storage limit reached."
            )
        ts = float(now_epoch if now_epoch is not None else time.time())
        resolved_hash = content_hash or hashlib.sha256(payload).hexdigest()
        await self._sqlite.save_ingestion_payload(
            job_id=job_id,
            filename=filename,
            content_hash=resolved_hash,
            payload=payload,
            now_epoch=ts,
        )
        return byte_size

    async def load_payload(self, job_id: str) -> StoredUploadPayload | None:
        row = await self._sqlite.load_ingestion_payload(job_id)
        if row is None:
            return None
        return StoredUploadPayload(
            job_id=row["job_id"],
            filename=row["filename"],
            content_hash=row["content_hash"],
            payload=row["payload"],
            byte_size=row["byte_size"],
            created_at_epoch=row["created_at_epoch"],
        )

    async def delete_payload(self, job_id: str) -> bool:
        return await self._sqlite.delete_ingestion_payload(job_id)

    async def cleanup_orphaned_payloads(self) -> int:
        return await self._sqlite.cleanup_orphaned_ingestion_payloads()
