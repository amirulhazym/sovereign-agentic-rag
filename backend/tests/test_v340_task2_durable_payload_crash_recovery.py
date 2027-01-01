"""Task 2 TDD tests: replaceable PayloadStore, atomic registration, and real restart recovery."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from app.providers.embeddings import FakeEmbeddingProvider
from app.repositories.payload_store import PayloadStorageLimitError, SQLitePayloadStore
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import CollectionCreate, DocumentStatus
from app.services.ingestion import DocumentIngestionService
from app.services.ingestion_jobs import DurableIngestionExecutor


@pytest.mark.asyncio
async def test_durable_payload_store_limits_cleanup_and_delete_safety(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "payload_limits.db"
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await repo.init_schema()
    payload_store = SQLitePayloadStore(
        sqlite_repo=repo,
        max_payload_bytes=512,
        max_total_bytes=1024,
    )
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider()
    ingest = DocumentIngestionService(sqlite_repo=repo, vector_repo=vec, embedding_provider=emb)
    await repo.create_collection(CollectionCreate(id="ops", name="Ops", description="Ops"))

    # 1. File size limit enforced fail-closed
    with pytest.raises(PayloadStorageLimitError):
        await payload_store.save_payload(
            job_id="job_too_big",
            filename="huge.txt",
            content_hash="abc",
            payload=b"x" * 600,
        )

    # 2. Enqueue persists payload before work; resume_job recovers from stored bytes & cleans up
    raw = b"# Recovery Policy\nTier-1 RTO is 15 minutes.\n"
    disp = await ingest.prepare_upload(collection_id="ops", filename="rto.md", file_bytes=raw)
    executor = DurableIngestionExecutor(
        sqlite_repo=repo,
        vector_repo=vec,
        ingestion_service=ingest,
        payload_store=payload_store,
        worker_id="w1",
        lease_seconds=10.0,
        max_attempts=2,
    )
    with pytest.raises(PayloadStorageLimitError):
        await executor.enqueue(
            collection_id="ops",
            doc_id=disp.document.doc_id,
            revision=disp.document.content_hash,
            filename="rto.md",
            file_bytes=b"x" * 600,
        )
    assert not await repo.list_runnable_ingestion_jobs(now_epoch=100)
    job = await executor.enqueue(
        collection_id="ops",
        doc_id=disp.document.doc_id,
        revision=disp.document.content_hash,
        filename="rto.md",
        file_bytes=raw,
    )
    stored = await payload_store.load_payload(job.job_id)
    assert stored is not None
    assert stored.payload == raw

    # Simulate interruption before worker ran, then recover strictly from persisted payload!
    done = await executor.resume_job(job_id=job.job_id, now_epoch=100.0)
    assert done.status == "completed"
    doc_ready = await repo.get_document(disp.document.doc_id)
    assert doc_ready.status == DocumentStatus.READY
    # Successful temporary payload MUST be cleaned up immediately on READY
    assert await payload_store.load_payload(job.job_id) is None

    # 3. Deleted document with persisted payload MUST cancel & clean payload (never resurrect!)
    raw_del = b"# Temp Doc\nDelete before recovery.\n"
    disp_del = await ingest.prepare_upload(
        collection_id="ops", filename="del.md", file_bytes=raw_del
    )
    job_del = await executor.enqueue(
        collection_id="ops",
        doc_id=disp_del.document.doc_id,
        revision=disp_del.document.content_hash,
        filename="del.md",
        file_bytes=raw_del,
    )
    await repo.delete_document("ops", disp_del.document.doc_id)
    cancelled = await executor.resume_job(job_id=job_del.job_id, now_epoch=120.0)
    assert cancelled.status == "cancelled"
    assert await payload_store.load_payload(job_del.job_id) is None

    # 4. Orphan cleanup removes payloads whose jobs are missing/terminal
    await payload_store.save_payload(
        job_id="orphan_job_xyz",
        filename="orphan.txt",
        content_hash=hashlib.sha256(b"orphan").hexdigest(),
        payload=b"orphan",
    )
    cleaned = await payload_store.cleanup_orphaned_payloads()
    assert cleaned >= 1
    await repo.close()


def _run_probe(code: str, *, phase_seconds: float = 30) -> subprocess.CompletedProcess[str]:
    """Measure cold imports separately and dump all threads on a stalled recovery."""
    watchdog = f"""
import faulthandler, sys, time
_started = time.monotonic()

def _arm(name):
    faulthandler.dump_traceback_later({phase_seconds}, exit=True)
    print("phase=" + name, file=sys.stderr, flush=True)

def _start_worker():
    print("import_seconds=", time.monotonic() - _started, file=sys.stderr, flush=True)
    _arm("worker")

_arm("imports")
"""
    # Keep an outer bound even if the child cannot initialize the watchdog.
    return subprocess.run(
        [sys.executable, "-u", "-c", watchdog + code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=2 * phase_seconds + 5,
    )


@pytest.mark.parametrize(
    "crash_stage",
    ["after_register", "during_parse", "during_embed", "during_vector_write", "before_ready"],
)
def test_real_subprocess_crash_and_restart_recovers_without_resubmitting_file(
    tmp_path: Path,
    crash_stage: str,
) -> None:
    """Spawn a real Python subprocess that crashes mid-stage, then restart a fresh process."""
    db_path = tmp_path / f"crash_{crash_stage}.db"

    # Process 1: register upload + persist payload + crash hard (os._exit(9)) at `crash_stage`
    p1_code = f"""
import asyncio, os
from pathlib import Path
from app.providers.embeddings import FakeEmbeddingProvider
from app.repositories.payload_store import SQLitePayloadStore
from app.repositories.qdrant_repo import QdrantHybridRepository
from qdrant_client import AsyncQdrantClient
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import CollectionCreate, DocumentStatus
from app.services.ingestion import DocumentIngestionService
from app.services.ingestion_jobs import DurableIngestionExecutor

class _CrashingEmbed(FakeEmbeddingProvider):
    async def embed_dense(self, texts):
        if {crash_stage!r} == "during_embed":
            os._exit(9)
        return await super().embed_dense(texts)

async def main():
    repo = SQLiteRepository("sqlite+aiosqlite:///{db_path.as_posix()}")
    await repo.init_schema()
    pstore = SQLitePayloadStore(sqlite_repo=repo)
    client = AsyncQdrantClient(path={str(tmp_path / "disk")!r})
    vec = QdrantHybridRepository(client, dense_dim=16, is_local_path=True)
    emb = _CrashingEmbed()
    ingest = DocumentIngestionService(sqlite_repo=repo, vector_repo=vec, embedding_provider=emb)
    await repo.create_collection(CollectionCreate(id="ops", name="Ops", description="Ops"))
    raw = b"# Crash Test\\nRecovered cleanly from durable payload after {crash_stage}.\\n"
    raw *= 100
    disp = await ingest.prepare_upload(collection_id="ops", filename="crash.md", file_bytes=raw)
    ex = DurableIngestionExecutor(
        sqlite_repo=repo,
        vector_repo=vec,
        ingestion_service=ingest,
        payload_store=pstore,
        worker_id="proc1",
        lease_seconds=1.0,
        max_attempts=3,
    )
    job = await ex.enqueue(
        collection_id="ops",
        doc_id=disp.document.doc_id,
        revision=disp.document.content_hash,
        filename="crash.md",
        file_bytes=raw,
        now_epoch=100.0,
    )
    if {crash_stage!r} == "after_register":
        os._exit(9)
    if {crash_stage!r} == "during_parse":
        def stop_in_parser(*args, **kwargs):
            os._exit(9)
        ingest._parser.parse = stop_in_parser
    if {crash_stage!r} == "during_vector_write":
        original = vec.upsert_chunks
        async def stop_in_upsert(items):
            assert len(items)>1
            await original(items[:1])
            os._exit(9)
        vec.upsert_chunks = stop_in_upsert
    if {crash_stage!r} == "before_ready":
        update = repo.update_document_status
        async def stop_before_ready(doc_id, status, **kwargs):
            if status == DocumentStatus.READY:
                os._exit(9)
            return await update(doc_id, status, **kwargs)
        repo.update_document_status = stop_before_ready
    await ex.resume_job(job_id=job.job_id, now_epoch=101.0)

_start_worker()
asyncio.run(main())
"""
    r1 = _run_probe(p1_code)
    assert r1.returncode == 9, f"Expected hard crash exit 9, got {r1.returncode}: {r1.stderr}"

    # Process 2: brand-new process recovers stranded leases & completes to READY without raw file!
    p2_code = f"""
import asyncio
from app.providers.embeddings import FakeEmbeddingProvider
from app.repositories.payload_store import SQLitePayloadStore
from app.repositories.qdrant_repo import QdrantHybridRepository
from qdrant_client import AsyncQdrantClient
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import DocumentStatus
from app.services.ingestion import DocumentIngestionService
from app.services.ingestion_jobs import DurableIngestionExecutor

async def main():
    repo = SQLiteRepository("sqlite+aiosqlite:///{db_path.as_posix()}")
    await repo.init_schema()
    pstore = SQLitePayloadStore(sqlite_repo=repo)
    client = AsyncQdrantClient(path={str(tmp_path / "disk")!r})
    vec = QdrantHybridRepository(client, dense_dim=16, is_local_path=True)
    emb = FakeEmbeddingProvider()
    ingest = DocumentIngestionService(sqlite_repo=repo, vector_repo=vec, embedding_provider=emb)
    ex = DurableIngestionExecutor(
        sqlite_repo=repo,
        vector_repo=vec,
        ingestion_service=ingest,
        payload_store=pstore,
        worker_id="proc2",
        lease_seconds=30.0,
        max_attempts=3,
    )
    if {crash_stage!r} == "during_vector_write":
        assert (await client.count("sovereign_rag_chunks")).count == 1
    written = []
    upsert = vec.upsert_chunks
    async def record(items):
        written.extend(item.chunk.child_id for item in items)
        await upsert(items)
    vec.upsert_chunks = record
    print("recover_pending", file=sys.stderr)
    processed = await ex.recover_and_process_pending(now_epoch=200.0)
    print("verify_recovery", file=sys.stderr)
    assert processed == 1, f"Expected 1 recovered job, got {{processed}}"
    docs = await repo.list_collection_documents("ops")
    assert len(docs) == 1 and docs[0].status == DocumentStatus.READY
    jobs = await repo.list_ingestion_jobs(doc_id=docs[0].doc_id)
    assert jobs[0].status == "completed"
    assert await pstore.load_payload(jobs[0].job_id) is None
    await repo.close()
    records, offset = await client.scroll("sovereign_rag_chunks", limit=len(written)+1)
    assert written and offset is None
    assert sorted(written) == sorted(r.payload["child_id"] for r in records)
    assert len(written) == len(set(written))
    await client.close()
    print("RECOVERY_OK")

_start_worker()
asyncio.run(main())
"""
    r2 = _run_probe(p2_code)
    assert r2.returncode == 0, f"Recovery process failed: {r2.stdout}\n{r2.stderr}"
    assert "RECOVERY_OK" in r2.stdout


@pytest.mark.parametrize("phase", ["imports", "worker"])
def test_crash_probe_reports_stalled_phase(phase: str) -> None:
    delay = "import time; time.sleep(10)"
    code = delay if phase == "imports" else "_start_worker()\n" + delay
    result = _run_probe(code, phase_seconds=0.5)
    assert result.returncode != 0
    assert f"phase={phase}" in result.stderr
    assert "Timeout" in result.stderr
    assert "<string>" in result.stderr
