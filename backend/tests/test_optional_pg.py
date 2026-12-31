import asyncio
import os
from uuid import uuid4

import pytest

from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)


async def test_disposable_postgres():
    url = os.getenv("DISPOSABLE_POSTGRES_URL")
    if not url:
        pytest.skip("requires disposable Postgres")
    r = SQLiteRepository(url)
    col = "ops" + uuid4().hex[:8]
    try:
        await r.init_schema()
        await r.init_schema()
        await r.create_collection(CollectionCreate(id=col, name=col))
        await r.create_document(
            DocumentCreate(
                doc_id=col, collection_id=col, filename="p.md", doc_type="md", content_hash="a" * 64
            )
        )
        await r.upsert_parent_chunks(
            [
                ParentChunkRecord(
                    doc_id=col,
                    collection_id=col,
                    filename="p.md",
                    page_number=1,
                    parent_id=col,
                    section_header="Freight",
                    breadcrumb="",
                    content="shipping tariffs",
                    token_count=2,
                )
            ]
        )
        await r.update_document_status(col, DocumentStatus.READY)

        async def probe(cid):
            return await r.probe_workspace_relevance(query="shipping", allowed_collection_ids=[cid])

        assert (await probe(col)).hits[0].doc_id == col
        assert not (await probe("other")).hits
        j = await r.enqueue_ingestion_job(collection_id=col, doc_id=col, revision="a" * 64)

        async def claim(w, t):
            return await r.claim_ingestion_job(
                job_id=j.job_id, worker_id=w, lease_seconds=5, now_epoch=t
            )

        a, b = await asyncio.gather(claim("a", 10), claim("b", 10))
        assert bool(a) != bool(b)
        assert (await claim("c", 17)).attempt == 2
        assert not await r.renew_ingestion_job_lease(
            job_id=j.job_id,
            expected_lease_owner=(a or b).lease_owner,
            expected_attempt=1,
            lease_seconds=10,
            now_epoch=18,
        )
        await r.delete_document(col, col)
        assert not (await probe(col)).hits
    finally:
        await r.close()


def test_pg_app_upload():
    from fastapi.testclient import TestClient

    from app.core.config import Settings
    from app.main import create_app
    from app.providers.embeddings import FakeEmbeddingProvider
    from app.repositories.qdrant_repo import InMemoryVectorRepository

    url = os.getenv("DISPOSABLE_POSTGRES_URL")
    if not url:
        pytest.skip("requires disposable Postgres")
    app = create_app(
        settings=Settings(_env_file=None, database_url=url),
        embedding_provider=FakeEmbeddingProvider(dense_dim=16),
        vector_repo=InMemoryVectorRepository(),
    )
    cid = "pg" + uuid4().hex[:10]
    root = "/api/v1/collections"
    with TestClient(app) as client:
        assert app.state.sqlite_repo._engine.dialect.name == "postgresql"
        assert client.post(root, json={"id": cid, "name": cid}).status_code == 201
        path = f"{root}/{cid}/documents"
        assert client.post(
            path, files={"file": ("p.md", b"Team Orion owns Node Delta.", "text/markdown")}
        ).is_success
        assert client.get(path).json()[0]["status"].lower() == "ready"
        doc_id = client.get(path).json()[0]["doc_id"]
        assert client.delete(f"{path}/{doc_id}").is_success
        assert client.get(path).json() == []
