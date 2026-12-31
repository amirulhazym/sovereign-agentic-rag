"""Durable local ingestion job contract and restartable executor (Step 8).

Persists job state, attempt counts, lease ownership, and idempotency keys in SQLite so
crashes between parsing and indexing recover safely, duplicate deliveries are no-ops,
exhausted failures quarantine deterministically, and deleted/revised documents are never
resurrected by stale queued jobs.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.exceptions import DocumentNotFoundError
from app.repositories.qdrant_repo import VectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import DocumentStatus
from app.services.ingestion import DocumentIngestionService

IngestionJobStatus = Literal[
    "queued",
    "running",
    "retrying",
    "completed",
    "quarantined",
    "cancelled",
]


class IngestionJobRecord(BaseModel):
    """Serializable state for a single durable ingestion job stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: str
    tenant_id: str = "default"
    collection_id: str
    doc_id: str
    revision: str
    stage: str = "core_index"
    attempt: int = Field(default=0, ge=0)
    max_attempts: int = Field(default=3, ge=1)
    lease_owner: str = ""
    lease_expires_at: float = 0.0
    status: IngestionJobStatus = "queued"
    error_category: str = ""
    error_message: str = ""
    next_run_after: float = 0.0
    created_at_epoch: float = 0.0
    updated_at_epoch: float = 0.0


class DurableIngestionExecutor:
    """Restartable local ingestion worker using identical contracts to distributed workers."""

    def __init__(
        self,
        *,
        sqlite_repo: SQLiteRepository,
        vector_repo: VectorRepository,
        ingestion_service: DocumentIngestionService,
        payload_store: Any | None = None,
        worker_id: str = "local_worker_1",
        lease_seconds: float = 60.0,
        max_attempts: int = 3,
        base_backoff_seconds: float = 2.0,
    ) -> None:
        self._sqlite = sqlite_repo
        self._vectors = vector_repo
        self._ingestion = ingestion_service
        self._payload_store = payload_store
        self._worker_id = worker_id
        self._lease_seconds = max(1.0, float(lease_seconds))
        self._max_attempts = max(1, int(max_attempts))
        self._base_backoff_seconds = max(0.5, float(base_backoff_seconds))
        self._bg_stop: asyncio.Event | None = None
        self._bg_task: asyncio.Task[None] | None = None

    def start_background_recovery(self, *, interval_seconds: float = 10.0) -> None:
        """Start a single bounded background recovery loop for expired leases and retries."""
        if self._bg_task is not None and not self._bg_task.done():
            return
        self._bg_stop = asyncio.Event()
        interval = max(0.05, float(interval_seconds))

        async def _loop() -> None:
            assert self._bg_stop is not None
            while not self._bg_stop.is_set():
                with contextlib.suppress(Exception):
                    await self.recover_and_process_pending()
                try:
                    await asyncio.wait_for(self._bg_stop.wait(), timeout=interval)
                except TimeoutError:
                    continue

        self._bg_task = asyncio.create_task(_loop(), name=f"ingestion_recovery_{self._worker_id}")

    async def stop_background_recovery(self) -> None:
        """Gracefully stop the background recovery loop during application shutdown."""
        if self._bg_stop is not None:
            self._bg_stop.set()
        if self._bg_task is not None:
            if not self._bg_task.done():
                self._bg_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._bg_task
            self._bg_task = None
            self._bg_stop = None

    async def enqueue(
        self,
        *,
        tenant_id: str = "default",
        collection_id: str,
        doc_id: str,
        revision: str,
        stage: str = "core_index",
        max_attempts: int | None = None,
        now_epoch: float | None = None,
        filename: str = "",
        file_bytes: bytes | None = None,
    ) -> IngestionJobRecord:
        """Persist an idempotent job entry and optional durable source payload before work."""
        ts = float(now_epoch if now_epoch is not None else time.time())
        from app.repositories.payload_store import SQLitePayloadStore

        staged = None
        if file_bytes is not None and isinstance(self._payload_store, SQLitePayloadStore):
            staged = (
                filename or "uploaded_document.txt",
                file_bytes,
                *self._payload_store.stage_limits(self._sqlite),
            )
        job = await self._sqlite.enqueue_ingestion_job(
            tenant_id=tenant_id,
            collection_id=collection_id,
            doc_id=doc_id,
            revision=revision,
            staged=staged,
            stage=stage,
            max_attempts=max_attempts or self._max_attempts,
            now_epoch=ts,
        )
        if (
            self._payload_store is not None
            and staged is None
            and file_bytes is not None
            and job.status not in ("completed", "cancelled")
        ):
            try:
                await self._payload_store.save_payload(
                    job_id=job.job_id,
                    filename=filename or "uploaded_document.txt",
                    content_hash=revision,
                    payload=file_bytes,
                    now_epoch=ts,
                )
            except Exception as exc:  # noqa: BLE001
                await self._sqlite.update_ingestion_job(
                    job.job_id,
                    status="cancelled",
                    lease_owner="",
                    lease_expires_at=0.0,
                    error_category="payload_staging_failed",
                    error_message=str(exc),
                    now_epoch=ts,
                )
                raise
        return job

    async def resume_job(
        self,
        *,
        job_id: str,
        now_epoch: float | None = None,
    ) -> IngestionJobRecord:
        """Resume a persisted job strictly from its durable PayloadStore bytes (crash recovery)."""
        ts = float(now_epoch if now_epoch is not None else time.time())
        job = await self._sqlite.get_ingestion_job(job_id)
        if job is None:
            raise ValueError(f"Unknown ingestion job: {job_id}")
        if job.status in ("completed", "cancelled", "quarantined"):
            return job
        if not await self._is_document_current(job):
            await self._cleanup_deleted(job)
            if self._payload_store is not None:
                await self._payload_store.delete_payload(job_id)
            return await self._sqlite.update_ingestion_job(
                job_id,
                status="cancelled",
                lease_owner="",
                lease_expires_at=0.0,
                error_category="obsolete_or_deleted",
                error_message="Document deleted or superseded before recovery.",
                now_epoch=ts,
            )
        if self._payload_store is None:
            raise RuntimeError("No payload_store configured for durable job recovery.")
        stored = await self._payload_store.load_payload(job_id)
        if stored is None:
            return await self._sqlite.update_ingestion_job(
                job_id,
                status="quarantined",
                lease_owner="",
                lease_expires_at=0.0,
                error_category="missing_payload",
                error_message="Staged upload payload missing during recovery.",
                now_epoch=ts,
            )
        actual_hash = hashlib.sha256(stored.payload).hexdigest()
        if actual_hash != job.revision:
            await self._payload_store.delete_payload(job_id)
            return await self._sqlite.update_ingestion_job(
                job_id,
                status="quarantined",
                lease_owner="",
                lease_expires_at=0.0,
                error_category="payload_hash_mismatch",
                error_message="Persisted upload payload hash did not match job revision.",
                now_epoch=ts,
            )
        return await self.run_job(
            job_id=job_id,
            filename=stored.filename,
            file_bytes=stored.payload,
            now_epoch=now_epoch,
        )

    async def recover_and_process_pending(
        self,
        *,
        now_epoch: float | None = None,
        max_jobs_per_sweep: int = 200,
    ) -> int:
        """Recover expired leases, replay pending durable jobs (>20 safe), and clean orphans."""
        ts = float(now_epoch if now_epoch is not None else time.time())
        await self.recover_stranded(now_epoch=ts)
        processed = 0
        seen_ids: set[str] = set()
        while processed < max_jobs_per_sweep:
            if self._payload_store is None:
                break
            batch = await self._sqlite.list_runnable_ingestion_jobs(now_epoch=ts, limit=20)
            fresh = [j for j in batch if j.job_id not in seen_ids]
            if not fresh:
                break
            for job in fresh:
                if processed >= max_jobs_per_sweep:
                    break
                seen_ids.add(job.job_id)
                await self.resume_job(job_id=job.job_id, now_epoch=now_epoch)
                processed += 1
        if self._payload_store is not None:
            await self._payload_store.cleanup_orphaned_payloads()
        return processed

    async def recover_stranded(self, *, now_epoch: float | None = None) -> int:
        """Return expired running leases to `queued` (or quarantine if attempts exhausted)."""
        ts = float(now_epoch if now_epoch is not None else time.time())
        return await self._sqlite.recover_stranded_ingestion_jobs(now_epoch=ts)

    async def _cleanup_deleted(self, job: IngestionJobRecord) -> None:
        """Never purge vectors for an existing successor revision."""
        try:
            await self._sqlite.get_document(job.doc_id)
        except DocumentNotFoundError:
            await self._vectors.delete_document(job.collection_id, job.doc_id)

    async def _is_document_current(self, job: IngestionJobRecord) -> bool:
        """Return True iff the target document still exists in the same collection & revision."""
        try:
            doc = await self._sqlite.get_document(job.doc_id)
        except DocumentNotFoundError:
            return False
        if doc.collection_id != job.collection_id:
            return False
        if doc.content_hash != job.revision:
            return False
        return True

    async def run_job(
        self,
        *,
        job_id: str,
        filename: str,
        file_bytes: bytes,
        now_epoch: float | None = None,
    ) -> IngestionJobRecord:
        """Execute one durable job attempt with lease, delete/revise safety, and quarantine."""
        ts = float(now_epoch if now_epoch is not None else time.time())
        job = await self._sqlite.get_ingestion_job(job_id)
        if job is None:
            raise ValueError(f"Unknown ingestion job: {job_id}")

        if job.status in ("completed", "cancelled", "quarantined"):
            return job

        # Guard 1: Obsolete or deleted document MUST NEVER be indexed or resurrected
        if not await self._is_document_current(job):
            await self._cleanup_deleted(job)
            if self._payload_store is not None:
                await self._payload_store.delete_payload(job_id)
            return await self._sqlite.update_ingestion_job(
                job_id,
                status="cancelled",
                lease_owner="",
                lease_expires_at=0.0,
                error_category="obsolete_or_deleted",
                error_message="Document deleted or superseded before indexing.",
                now_epoch=ts,
            )

        # Atomic claim: prevents duplicate processing when another worker holds an active lease
        leased = await self._sqlite.claim_ingestion_job(
            job_id=job_id,
            worker_id=self._worker_id,
            lease_seconds=self._lease_seconds,
            now_epoch=ts,
        )
        if leased is None:
            current = await self._sqlite.get_ingestion_job(job_id)
            return current or job

        # Periodic lease renewal heartbeat for long-running ingestion
        renew_stop = asyncio.Event()
        renew_interval = max(0.5, self._lease_seconds * 0.5)

        async def _heartbeat() -> None:
            while not renew_stop.is_set():
                try:
                    await asyncio.wait_for(renew_stop.wait(), timeout=renew_interval)
                except TimeoutError:
                    with contextlib.suppress(Exception):
                        await self._sqlite.renew_ingestion_job_lease(
                            job_id=leased.job_id,
                            expected_lease_owner=self._worker_id,
                            expected_attempt=leased.attempt,
                            lease_seconds=self._lease_seconds,
                            now_epoch=time.time(),
                        )

        hb_task = asyncio.create_task(_heartbeat())
        try:
            processed = await self._ingestion.process_document(
                doc_id=leased.doc_id,
                collection_id=leased.collection_id,
                filename=filename,
                file_bytes=file_bytes,
            )
        except Exception as exc:  # noqa: BLE001
            renew_stop.set()
            hb_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await hb_task
            return await self._handle_failure(
                leased,
                error_category=type(exc).__name__,
                error_message=str(exc),
                now_epoch=ts if now_epoch is not None else time.time(),
            )
        finally:
            renew_stop.set()
            if not hb_task.done():
                hb_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await hb_task

        # Guard 2: Verify document was not deleted/superseded concurrently during processing
        if not await self._is_document_current(leased):
            await self._cleanup_deleted(leased)
            if self._payload_store is not None:
                await self._payload_store.delete_payload(job_id)
            fenced = await self._sqlite.fenced_update_ingestion_job(
                job_id,
                expected_lease_owner=self._worker_id,
                expected_attempt=leased.attempt,
                status="cancelled",
                lease_owner="",
                lease_expires_at=0.0,
                error_category="obsolete_or_deleted",
                error_message="Document deleted or superseded during indexing.",
                now_epoch=ts if now_epoch is not None else time.time(),
            )
            return fenced or (await self._sqlite.get_ingestion_job(job_id) or leased)

        if processed.status == DocumentStatus.READY:
            fenced = await self._sqlite.fenced_update_ingestion_job(
                job_id,
                expected_lease_owner=self._worker_id,
                expected_attempt=leased.attempt,
                status="completed",
                lease_owner="",
                lease_expires_at=0.0,
                error_category="",
                error_message="",
                now_epoch=ts if now_epoch is not None else time.time(),
            )
            if fenced is not None and self._payload_store is not None:
                await self._payload_store.delete_payload(job_id)
            return fenced or (await self._sqlite.get_ingestion_job(job_id) or leased)

        return await self._handle_failure(
            leased,
            error_category="ingestion_failed",
            error_message=processed.error_message or "Document processing failed.",
            now_epoch=ts if now_epoch is not None else time.time(),
        )

    async def _handle_failure(
        self,
        job: IngestionJobRecord,
        *,
        error_category: str,
        error_message: str,
        now_epoch: float,
    ) -> IngestionJobRecord:
        terminal = job.attempt >= job.max_attempts
        delay = min(300.0, self._base_backoff_seconds * (2.0 ** max(0, job.attempt - 1)))
        result = await self._sqlite.fenced_update_ingestion_job(
            job.job_id,
            expected_lease_owner=job.lease_owner,
            expected_attempt=job.attempt,
            status="quarantined" if terminal else "retrying",
            lease_owner="",
            lease_expires_at=0.0,
            next_run_after=None if terminal else now_epoch + delay,
            error_category=error_category
            or ("max_attempts_exhausted" if terminal else "transient_error"),
            error_message=error_message[:500],
            now_epoch=now_epoch,
        )
        return result or await self._sqlite.get_ingestion_job(job.job_id) or job
