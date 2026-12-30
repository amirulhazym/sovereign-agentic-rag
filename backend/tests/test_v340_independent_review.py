"""Independent review regression tests reconciled from ChatGPT patches 1-3."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.core.rate_limiter import TurnUsageLedger


@pytest.mark.asyncio
async def test_unknown_classifier_cost_is_not_a_free_call():
    store = AsyncMock()
    ledger = TurnUsageLedger(usage_id="u")
    ledger.record_stage_reservation(
        stage="semantic_classifier", reservation_id="redis:u", reserved_usd=0.0001
    )
    store.reconcile_stage_spend.side_effect = [RuntimeError("lost"), 0]
    with pytest.raises(RuntimeError):
        await ledger.reconcile_once(None, redis_quota_store=store)
    assert not ledger.reconciled
    await ledger.reconcile_once(None, redis_quota_store=store)
    assert store.reconcile_stage_spend.await_count == 2
    assert store.reconcile_stage_spend.await_args.kwargs["actual_cost_usd"] == 0.0001


@pytest.mark.asyncio
async def test_duplicate_delivery_respects_worker_lease(tmp_path):
    from app.repositories.sqlite_repo import SQLiteRepository
    from app.schemas.workspace import CollectionCreate, DocumentCreate
    from app.services.ingestion_jobs import DurableIngestionExecutor

    repo = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'jobs.db'}")
    await repo.init_schema()
    try:
        await repo.create_collection(CollectionCreate(id="ops", name="Ops"))
        await repo.create_document(
            DocumentCreate(
                doc_id="d",
                collection_id="ops",
                filename="d.md",
                content_hash="h",
                doc_type="md",
                language="en",
            )
        )
        job = await repo.enqueue_ingestion_job(
            collection_id="ops", doc_id="d", revision="h", now_epoch=10
        )
        await repo.claim_next_ingestion_job(worker_id="one", now_epoch=11, lease_seconds=60)
        ingest = AsyncMock()
        ingest.process_document.return_value.status = "READY"
        ex = DurableIngestionExecutor(
            sqlite_repo=repo, vector_repo=AsyncMock(), ingestion_service=ingest, worker_id="two"
        )
        current = await ex.run_job(
            job_id=job.job_id, filename="d.md", file_bytes=b"x", now_epoch=12
        )
        ingest.process_document.assert_not_awaited()
        assert current.lease_owner == "one"
    finally:
        await repo.close()


def test_stale_edge_invalidates_the_entire_path():
    from app.services.chat_service import verified_paths_from_parents

    parents = {
        str(i): SimpleNamespace(doc_id=str(i), collection_id="ops", page_number=i) for i in (1, 2)
    }
    edges = [
        dict(doc_id=k, chunk_id=k, collection_id="ops", page_number=int(k), revision="r")
        for k in parents
    ]
    paths = [{"edges": edges}]
    assert verified_paths_from_parents(paths, parents, {"1": "r", "2": "r"}) == (1, ["1", "2"])
    assert verified_paths_from_parents(paths, parents, {"1": "old", "2": "r"}) == (0, [])
    parents["2"].page_number = 7
    assert verified_paths_from_parents(paths, parents, {"1": "r", "2": "r"}) == (0, [])
