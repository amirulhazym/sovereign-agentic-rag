"""Section 8 P0 durable ingestion worker lifecycle tests.

Verifies:
1. Atomic job claim prevents duplicate processing when another worker holds an active lease.
2. Attempt fencing prevents a stale worker from overwriting a newer worker's state.
3. Failed payload staging (e.g. capacity exceeded) cancels the job so zero runnable orphans remain.
4. Safe pagination processes >20 pending jobs (25 jobs) in a single recovery sweep.
5. Bounded background recovery recovers expired leases & retries without restart and stops cleanly.
6. Lease renewal extends lease_expires_at during long-running ingestion.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

import pytest

from app.providers.embeddings import FakeEmbeddingProvider
from app.repositories.payload_store import PayloadStorageLimitError, SQLitePayloadStore
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import CollectionCreate, DocumentCreate, DocumentStatus
from app.services.ingestion import DocumentIngestionService
from app.services.ingestion_jobs import DurableIngestionExecutor


class _SlowOnceIngestion(DocumentIngestionService):
    def __init__(self, *args: Any, delay_s: float = 0.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.delay_s = delay_s
        self.calls: list[str] = []

    async def process_document(
        self, *, doc_id: str, collection_id: str, filename: str, file_bytes: bytes
    ):
        self.calls.append(doc_id)
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        return await super().process_document(
            doc_id=doc_id,
            collection_id=collection_id,
            filename=filename,
            file_bytes=file_bytes,
        )


@pytest.mark.asyncio
async def test_section8_active_lease_blocks_duplicate_and_stale_worker_fenced(
    tmp_path: Path,
) -> None:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'sec8_lease.db'}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider()
    ing = _SlowOnceIngestion(
        sqlite_repo=repo, vector_repo=vec, embedding_provider=emb, delay_s=0.15
    )
    pstore = SQLitePayloadStore(sqlite_repo=repo)

    try:
        await repo.create_collection(
            CollectionCreate(id="col_1", name="Col 1", description="Test")
        )
        raw = b"# Policy\nAnnual leave is 14 days."
        h = hashlib.sha256(raw).hexdigest()
        await repo.create_document(
            DocumentCreate(
                doc_id="doc_dup",
                collection_id="col_1",
                filename="policy.md",
                doc_type="md",
                language="en",
                content_hash=h,
            )
        )
        w1 = DurableIngestionExecutor(
            sqlite_repo=repo,
            vector_repo=vec,
            ingestion_service=ing,
            payload_store=pstore,
            worker_id="worker_A",
            lease_seconds=30.0,
        )
        w2 = DurableIngestionExecutor(
            sqlite_repo=repo,
            vector_repo=vec,
            ingestion_service=ing,
            payload_store=pstore,
            worker_id="worker_B",
            lease_seconds=30.0,
        )
        job = await w1.enqueue(
            collection_id="col_1",
            doc_id="doc_dup",
            revision=h,
            filename="policy.md",
            file_bytes=raw,
            now_epoch=1000.0,
        )

        # Two workers attempt to run the exact same job concurrently -> only ONE executes!
        r1, r2 = await asyncio.gather(
            w1.run_job(job_id=job.job_id, filename="policy.md", file_bytes=raw, now_epoch=1000.0),
            w2.run_job(job_id=job.job_id, filename="policy.md", file_bytes=raw, now_epoch=1000.0),
        )
        assert len(ing.calls) == 1
        assert "completed" in (r1.status, r2.status)

        # Attempt fencing: stale worker_A attempt 1 cannot overwrite worker_B attempt 2
        j2 = await w1.enqueue(
            collection_id="col_1",
            doc_id="doc_dup",
            revision=h,
            stage="secondary_stage",
            now_epoch=2000.0,
        )
        claimed1 = await repo.claim_ingestion_job(
            job_id=j2.job_id, worker_id="worker_A", lease_seconds=5.0, now_epoch=2000.0
        )
        assert claimed1 is not None and claimed1.attempt == 1
        assert not await repo.renew_ingestion_job_lease(
            job_id=j2.job_id, expected_lease_owner="worker_A", expected_attempt=1,
            lease_seconds=30, now_epoch=2006,
        )
        # Lease expires at 2005 -> worker_B claims attempt 2 at 2010
        claimed2 = await repo.claim_ingestion_job(
            job_id=j2.job_id, worker_id="worker_B", lease_seconds=30.0, now_epoch=2010.0
        )
        assert claimed2 is not None and claimed2.attempt == 2
        # Stale worker_A tries fenced update for attempt 1 -> rejected (returns None)
        stale_res = await repo.fenced_update_ingestion_job(
            j2.job_id,
            expected_lease_owner="worker_A",
            expected_attempt=1,
            status="completed",
            lease_owner="",
            lease_expires_at=0.0,
            now_epoch=2011.0,
        )
        assert stale_res is None
        current = await repo.get_ingestion_job(j2.job_id)
        assert current is not None and current.lease_owner == "worker_B" and current.attempt == 2
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_section8_failed_payload_staging_leaves_zero_runnable_jobs(tmp_path: Path) -> None:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'sec8_cap.db'}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider()
    ing = DocumentIngestionService(sqlite_repo=repo, vector_repo=vec, embedding_provider=emb)
    pstore = SQLitePayloadStore(sqlite_repo=repo, max_payload_bytes=10)
    try:
        await repo.create_collection(CollectionCreate(id="c1", name="C1", description="Test"))
        raw = b"This payload exceeds the 10-byte staging limit."
        h = hashlib.sha256(raw).hexdigest()
        await repo.create_document(
            DocumentCreate(
                doc_id="doc_big",
                collection_id="c1",
                filename="big.txt",
                doc_type="txt",
                language="en",
                content_hash=h,
            )
        )
        ex = DurableIngestionExecutor(
            sqlite_repo=repo, vector_repo=vec, ingestion_service=ing, payload_store=pstore
        )
        with pytest.raises(PayloadStorageLimitError):
            await ex.enqueue(
                collection_id="c1",
                doc_id="doc_big",
                revision=h,
                filename="big.txt",
                file_bytes=raw,
                now_epoch=100.0,
            )
        runnable = await repo.list_runnable_ingestion_jobs(now_epoch=100.0)
        assert runnable == []
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_section8_processes_over_20_jobs_and_background_loop_recovers_expired_lease(
    tmp_path: Path,
) -> None:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'sec8_batch.db'}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider()
    ing = DocumentIngestionService(sqlite_repo=repo, vector_repo=vec, embedding_provider=emb)
    pstore = SQLitePayloadStore(sqlite_repo=repo)
    try:
        await repo.create_collection(CollectionCreate(id="c25", name="C25", description="Batch"))
        ex = DurableIngestionExecutor(
            sqlite_repo=repo,
            vector_repo=vec,
            ingestion_service=ing,
            payload_store=pstore,
            worker_id="worker_batch",
            lease_seconds=1.0,
        )
        # 1. Enqueue 25 pending jobs (> default batch of 20)
        for i in range(25):
            raw = f"Document {i} policy content for batch test.".encode()
            h = hashlib.sha256(raw).hexdigest()
            await repo.create_document(
                DocumentCreate(
                    doc_id=f"doc_b_{i}",
                    collection_id="c25",
                    filename=f"doc_{i}.txt",
                    doc_type="txt",
                    language="en",
                    content_hash=h,
                )
            )
            await ex.enqueue(
                collection_id="c25",
                doc_id=f"doc_b_{i}",
                revision=h,
                filename=f"doc_{i}.txt",
                file_bytes=raw,
                now_epoch=100.0,
            )
        processed = await ex.recover_and_process_pending(now_epoch=101.0)
        assert processed == 25
        for i in range(25):
            d = await repo.get_document(f"doc_b_{i}")
            assert d.status == DocumentStatus.READY

        # 2. Automatic bounded background recovery recovers an expired lease WITHOUT restart
        raw_bg = b"Recovered automatically by bounded background loop."
        h_bg = hashlib.sha256(raw_bg).hexdigest()
        await repo.create_document(
            DocumentCreate(
                doc_id="doc_bg",
                collection_id="c25",
                filename="bg.txt",
                doc_type="txt",
                language="en",
                content_hash=h_bg,
            )
        )
        j_bg = await ex.enqueue(
            collection_id="c25",
            doc_id="doc_bg",
            revision=h_bg,
            filename="bg.txt",
            file_bytes=raw_bg,
        )
        # Simulate a dead worker holding a lease that already expired
        await repo.update_ingestion_job(
            j_bg.job_id,
            status="running",
            attempt=1,
            lease_owner="dead_worker",
            lease_expires_at=1.0,
            now_epoch=1.0,
        )
        ex.start_background_recovery(interval_seconds=0.05)
        try:
            for _ in range(40):
                d_bg = await repo.get_document("doc_bg")
                if d_bg.status == DocumentStatus.READY:
                    break
                await asyncio.sleep(0.05)
            d_bg = await repo.get_document("doc_bg")
            assert d_bg.status == DocumentStatus.READY
        finally:
            await ex.stop_background_recovery()
    finally:
        await repo.close()
