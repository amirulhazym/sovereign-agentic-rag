"""Durable local ingestion job contract and restartable executor (Step 8).

Persists job state, attempt counts, lease ownership, and idempotency keys in SQLite so
crashes between parsing and indexing recover safely, duplicate deliveries are no-ops,
exhausted failures quarantine deterministically, and deleted/revised documents are never
resurrected by stale queued jobs.
"""

from __future__ import annotations

import time
from typing import Literal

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
        worker_id: str = "local_worker_1",
        lease_seconds: float = 60.0,
        max_attempts: int = 3,
        base_backoff_seconds: float = 2.0,
    ) -> None:
        self._sqlite = sqlite_repo
        self._vectors = vector_repo
        self._ingestion = ingestion_service
        self._worker_id = worker_id
        self._lease_seconds = max(1.0, float(lease_seconds))
        self._max_attempts = max(1, int(max_attempts))
        self._base_backoff_seconds = max(0.5, float(base_backoff_seconds))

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
    ) -> IngestionJobRecord:
        """Persist an idempotent job entry keyed by `(tenant, collection, doc, revision, stage)`."""
        ts = float(now_epoch if now_epoch is not None else time.time())
        return await self._sqlite.enqueue_ingestion_job(
            tenant_id=tenant_id,
            collection_id=collection_id,
            doc_id=doc_id,
            revision=revision,
            stage=stage,
            max_attempts=max_attempts or self._max_attempts,
            now_epoch=ts,
        )

    async def recover_stranded(self, *, now_epoch: float | None = None) -> int:
        """Return expired running leases to `queued` (or quarantine if attempts exhausted)."""
        ts = float(now_epoch if now_epoch is not None else time.time())
        return await self._sqlite.recover_stranded_ingestion_jobs(now_epoch=ts)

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
            await self._vectors.delete_document(job.collection_id, job.doc_id)
            return await self._sqlite.update_ingestion_job(
                job_id,
                status="cancelled",
                lease_owner="",
                lease_expires_at=0.0,
                error_category="obsolete_or_deleted",
                error_message="Document deleted or superseded before indexing.",
                now_epoch=ts,
            )

        # Acquire lease & increment attempt count
        attempt = job.attempt + 1
        leased = await self._sqlite.update_ingestion_job(
            job_id,
            status="running",
            attempt=attempt,
            lease_owner=self._worker_id,
            lease_expires_at=ts + self._lease_seconds,
            now_epoch=ts,
        )

        try:
            processed = await self._ingestion.process_document(
                doc_id=leased.doc_id,
                collection_id=leased.collection_id,
                filename=filename,
                file_bytes=file_bytes,
            )
        except Exception as exc:  # noqa: BLE001
            return await self._handle_failure(
                leased,
                error_category=type(exc).__name__,
                error_message=str(exc),
                now_epoch=ts,
            )

        # Guard 2: Verify document was not deleted/superseded concurrently during processing
        if not await self._is_document_current(leased):
            await self._vectors.delete_document(leased.collection_id, leased.doc_id)
            return await self._sqlite.update_ingestion_job(
                job_id,
                status="cancelled",
                lease_owner="",
                lease_expires_at=0.0,
                error_category="obsolete_or_deleted",
                error_message="Document deleted or superseded during indexing.",
                now_epoch=ts,
            )

        if processed.status == DocumentStatus.READY:
            return await self._sqlite.update_ingestion_job(
                job_id,
                status="completed",
                lease_owner="",
                lease_expires_at=0.0,
                error_category="",
                error_message="",
                now_epoch=ts,
            )

        return await self._handle_failure(
            leased,
            error_category="ingestion_failed",
            error_message=processed.error_message or "Document processing failed.",
            now_epoch=ts,
        )

    async def _handle_failure(
        self,
        job: IngestionJobRecord,
        *,
        error_category: str,
        error_message: str,
        now_epoch: float,
    ) -> IngestionJobRecord:
        if job.attempt >= job.max_attempts:
            return await self._sqlite.update_ingestion_job(
                job.job_id,
                status="quarantined",
                lease_owner="",
                lease_expires_at=0.0,
                error_category=error_category or "max_attempts_exhausted",
                error_message=error_message[:500],
                now_epoch=now_epoch,
            )
        backoff = min(300.0, self._base_backoff_seconds * (2.0 ** max(0, job.attempt - 1)))
        return await self._sqlite.update_ingestion_job(
            job.job_id,
            status="retrying",
            lease_owner="",
            lease_expires_at=0.0,
            next_run_after=now_epoch + backoff,
            error_category=error_category or "transient_error",
            error_message=error_message[:500],
            now_epoch=now_epoch,
        )
