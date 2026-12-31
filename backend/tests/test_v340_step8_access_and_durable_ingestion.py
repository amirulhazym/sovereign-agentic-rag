"""Step 8 TDD tests: AccessContext isolation and durable ingestion crash/delete/revise safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.access_context import AccessContext, build_access_context
from app.providers.embeddings import FakeEmbeddingProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import CollectionCreate, DocumentStatus
from app.services.ingestion import DocumentIngestionService
from app.services.ingestion_jobs import DurableIngestionExecutor


def test_access_context_isolates_identical_doc_ids_across_tenants() -> None:
    ctx_a = build_access_context(
        principal_id="user_a",
        tenant_id="org_alpha",
        workspace_id="ws_1",
        allowed_collection_ids=["hr_docs"],
        permission_revision="rev_1",
        is_admin=False,
    )
    ctx_b = build_access_context(
        principal_id="user_b",
        tenant_id="org_beta",
        workspace_id="ws_1",
        allowed_collection_ids=["hr_docs"],
        permission_revision="rev_1",
        is_admin=False,
    )
    assert ctx_a.can_access_collection("hr_docs") is True
    assert ctx_a.can_access_collection("secret_docs") is False
    # Identical (collection_id, doc_id) across distinct tenants produce distinct scoped keys!
    assert ctx_a.scoped_document_key("hr_docs", "doc_001") != ctx_b.scoped_document_key(
        "hr_docs", "doc_001"
    )
    assert isinstance(ctx_a, AccessContext)


@pytest.mark.asyncio
async def test_durable_ingestion_crash_quarantine_and_delete_safety(
    tmp_path: Path,
) -> None:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'step8_ingest.db'}")
    await repo.init_schema()
    # Idempotent repeated migration invocation must succeed cleanly
    await repo.init_schema()

    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider()
    ingest = DocumentIngestionService(sqlite_repo=repo, vector_repo=vec, embedding_provider=emb)
    await repo.create_collection(CollectionCreate(id="hr_docs", name="HR", description="HR"))

    # 1. Crash between parse & index -> lease expires -> restarted worker recovers & completes!
    payload_v1 = b"# Overtime Policy\nPublic holiday overtime rate is 2.0x.\n"
    disp = await ingest.prepare_upload(
        collection_id="hr_docs",
        filename="ot_v1.md",
        file_bytes=payload_v1,
    )
    executor = DurableIngestionExecutor(
        sqlite_repo=repo,
        vector_repo=vec,
        ingestion_service=ingest,
        worker_id="worker_1",
        lease_seconds=10.0,
        max_attempts=2,
    )
    job = await executor.enqueue(
        tenant_id="org_alpha",
        collection_id="hr_docs",
        doc_id=disp.document.doc_id,
        revision=disp.document.content_hash,
    )
    # Simulate worker crash: claim job with lease expiring at t=100, never finish
    claimed = await repo.claim_next_ingestion_job(
        worker_id="crashed_worker",
        now_epoch=95.0,
        lease_seconds=5.0,
    )
    assert claimed is not None and claimed.job_id == job.job_id
    assert claimed.status == "running"

    # Stranded lease recovery at t=105 returns job to queued, then worker_2 completes it!
    recovered = await repo.recover_stranded_ingestion_jobs(now_epoch=105.0)
    assert recovered == 1

    executor_2 = DurableIngestionExecutor(
        sqlite_repo=repo,
        vector_repo=vec,
        ingestion_service=ingest,
        worker_id="worker_2",
        lease_seconds=30.0,
        max_attempts=3,
    )
    done_job = await executor_2.run_job(
        job_id=job.job_id,
        filename="ot_v1.md",
        file_bytes=payload_v1,
        now_epoch=106.0,
    )
    assert done_job.status == "completed"
    doc_ready = await repo.get_document(disp.document.doc_id)
    assert doc_ready.status == DocumentStatus.READY

    # Duplicate delivery of same completed (tenant, doc, revision) is a safe idempotent no-op!
    dup_job = await executor_2.enqueue(
        tenant_id="org_alpha",
        collection_id="hr_docs",
        doc_id=disp.document.doc_id,
        revision=disp.document.content_hash,
    )
    assert dup_job.job_id == job.job_id
    assert dup_job.status == "completed"

    # 2. Delete document while job is queued -> obsolete job MUST NOT resurrect deleted doc!
    payload_del = b"# Temp Policy\nTemporary policy text to delete.\n"
    disp_del = await ingest.prepare_upload(
        collection_id="hr_docs",
        filename="temp_delete.md",
        file_bytes=payload_del,
    )
    job_del = await executor_2.enqueue(
        tenant_id="org_alpha",
        collection_id="hr_docs",
        doc_id=disp_del.document.doc_id,
        revision=disp_del.document.content_hash,
    )
    # Delete the document BEFORE the worker executes job_del!
    await repo.delete_document("hr_docs", disp_del.document.doc_id)
    await vec.delete_document("hr_docs", disp_del.document.doc_id)

    cancelled_job = await executor_2.run_job(
        job_id=job_del.job_id,
        filename="temp_delete.md",
        file_bytes=payload_del,
        now_epoch=120.0,
    )
    assert cancelled_job.status == "cancelled"
    # Verify deleted doc was NOT resurrected in SQLite or Qdrant!
    remaining_docs = await repo.list_collection_documents("hr_docs")
    assert all(d.doc_id != disp_del.document.doc_id for d in remaining_docs)
    assert all(
        item.chunk.doc_id != disp_del.document.doc_id for item in vec._items.values()
    )

    # 3. Exhausted retries quarantine the job cleanly
    payload_bad = b""  # Empty file fails parser deterministically
    disp_bad = await ingest.prepare_upload(
        collection_id="hr_docs",
        filename="empty_broken.txt",
        file_bytes=b"placeholder",
    )
    job_bad = await executor_2.enqueue(
        tenant_id="org_alpha",
        collection_id="hr_docs",
        doc_id=disp_bad.document.doc_id,
        revision=disp_bad.document.content_hash,
        max_attempts=2,
    )
    j_try1 = await executor_2.run_job(
        job_id=job_bad.job_id,
        filename="empty_broken.txt",
        file_bytes=payload_bad,
        now_epoch=130.0,
    )
    assert j_try1.status == "retrying"
    j_try2 = await executor_2.run_job(
        job_id=job_bad.job_id,
        filename="empty_broken.txt",
        file_bytes=payload_bad,
        now_epoch=200.0,
    )
    assert j_try2.status == "quarantined"

    # 4. Stale revision job must cancel cleanly when superseded by a newer revision
    payload_rev1 = b"# Travel Policy v1\nAllowance is RM100.\n"
    disp_rev = await ingest.prepare_upload(
        collection_id="hr_docs",
        filename="travel.md",
        file_bytes=payload_rev1,
    )
    stale_job = await executor_2.enqueue(
        tenant_id="org_alpha",
        collection_id="hr_docs",
        doc_id=disp_rev.document.doc_id,
        revision="obsolete_old_hash_rev0",
    )
    cancelled_stale = await executor_2.run_job(
        job_id=stale_job.job_id,
        filename="travel.md",
        file_bytes=payload_rev1,
        now_epoch=210.0,
    )
    assert cancelled_stale.status == "cancelled"
    assert cancelled_stale.error_category == "obsolete_or_deleted"
    await repo.close()
