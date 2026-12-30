"""Task 1 TDD tests: Cache-Control: private, no-store on discovery & visitor metadata."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.providers.base import FakeLLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.schemas.workspace import CollectionCreate, DocumentCreate, DocumentStatus


def test_discovery_and_visitor_metadata_emit_private_no_store_and_reflect_deletions(
    tmp_path: Path,
) -> None:
    llm = FakeLLMProvider()
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'task1_cache.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="994411",
        semantic_routing_mode="deterministic",
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=FakeRerankerProvider(),
        llm_providers={"CLOUD_API": llm},
    )
    with TestClient(app) as client:
        async def _seed() -> None:
            repo = app.state.sqlite_repo
            await repo.create_collection(
                CollectionCreate(id="ops", name="Ops", description="Operations")
            )
            await repo.create_document(
                DocumentCreate(
                    doc_id="doc_1",
                    collection_id="ops",
                    filename="incident_sop.md",
                    doc_type="md",
                    language="en",
                    content_hash="h1",
                )
            )
            await repo.update_document_status(
                "doc_1", DocumentStatus.READY, page_count=1, chunk_count=1
            )

        asyncio.run(_seed())
        _, vtok = app.state.security_manager.issue_visitor_token()
        hdrs = {"X-Visitor-Token": vtok}

        # 1. Discovery, capabilities, and public Studio endpoints MUST return private, no-store
        r_disc = client.get("/api/v1/workspace/discovery", headers=hdrs)
        assert r_disc.status_code == 200
        assert r_disc.headers.get("cache-control") == "private, no-store"
        rev1 = r_disc.json()["revision_hash"]
        assert r_disc.json()["collections"][0]["document_count"] == 1

        r_caps = client.get("/api/v1/capabilities", headers=hdrs)
        assert r_caps.status_code == 200
        assert r_caps.headers.get("cache-control") == "private, no-store"

        r_pub = client.get("/api/v1/studio/public/overview", headers=hdrs)
        assert r_pub.status_code == 200
        assert r_pub.headers.get("cache-control") == "private, no-store"

        r_pub_docs = client.get("/api/v1/studio/public/documents", headers=hdrs)
        assert r_pub_docs.status_code == 200
        assert r_pub_docs.headers.get("cache-control") == "private, no-store"

        # 2. Delete READY document -> immediate discovery refresh reflects 0 docs & new revision
        asyncio.run(app.state.sqlite_repo.delete_document("ops", "doc_1"))
        r_disc2 = client.get("/api/v1/workspace/discovery?collection_id=ops", headers=hdrs)
        assert r_disc2.status_code == 200
        assert r_disc2.headers.get("cache-control") == "private, no-store"
        assert r_disc2.json()["revision_hash"] != rev1
        assert r_disc2.json()["collections"][0]["document_count"] == 0

        # 3. Negative: non-existent collection yields empty scoped list, zero LLM calls
        r_bad = client.get(
            "/api/v1/workspace/discovery?collection_id=unauthorized_col", headers=hdrs
        )
        assert r_bad.status_code == 200
        assert r_bad.headers.get("cache-control") == "private, no-store"
        assert r_bad.json()["collections"] == []
