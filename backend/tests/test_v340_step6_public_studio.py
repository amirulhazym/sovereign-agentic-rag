"""Step 6 TDD tests: role-aware public Studio projection, visitor isolation, and admin PIN lock."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.providers.base import FakeLLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.schemas.workspace import (
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)


def test_public_studio_enforces_visitor_isolation_allowlist_and_admin_lock(
    tmp_path: Path,
) -> None:
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'step6_studio.db'}",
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
        llm_providers={"CLOUD_API": FakeLLMProvider()},
    )
    with TestClient(app) as client:
        async def _seed() -> None:
            repo = app.state.sqlite_repo
            await repo.create_collection(
                CollectionCreate(id="hr_docs", name="HR Policies", description="HR")
            )
            await repo.create_document(
                DocumentCreate(
                    doc_id="doc_ready",
                    collection_id="hr_docs",
                    filename="overtime_policy.md",
                    doc_type="md",
                    language="en",
                    content_hash="h_ready",
                )
            )
            await repo.upsert_parent_chunks(
                [
                    ParentChunkRecord(
                        parent_id="p_1",
                        doc_id="doc_ready",
                        collection_id="hr_docs",
                        filename="overtime_policy.md",
                        page_number=2,
                        section_header="Holiday OT",
                        breadcrumb="HR | Holiday OT",
                        content="Public holiday overtime is paid at 2.0x hourly rate.",
                        token_count=10,
                    )
                ]
            )
            await repo.update_document_status(
                "doc_ready", DocumentStatus.READY, page_count=2, chunk_count=1
            )
            # Pending/unindexed doc must NOT leak into public read-only view
            await repo.create_document(
                DocumentCreate(
                    doc_id="doc_pending",
                    collection_id="hr_docs",
                    filename="draft_secret_plan.md",
                    doc_type="md",
                    language="en",
                    content_hash="h_pending",
                )
            )

        asyncio.run(_seed())

        # 1. Admin routes remain STRICTLY 401/403 locked for anonymous visitors
        assert client.get("/api/v1/studio/traces").status_code in {401, 403}
        assert client.get("/api/v1/studio/feedback").status_code in {401, 403}
        assert client.get("/api/v1/studio/health").status_code in {401, 403}
        assert client.get("/api/v1/studio/eval/reports").status_code in {401, 403}
        assert client.get("/api/v1/documents/doc_ready/chunks").status_code in {401, 403}

        # 2. Capabilities NEVER grant studio_authorized=True to anonymous visitors
        caps = client.get("/api/v1/capabilities").json()
        assert caps["studio_requires_auth"] is True
        assert caps["studio_authorized"] is False
        assert caps["can_upload_documents"] is False

        # 3. Public Studio overview & documents work WITHOUT Admin PIN (READY docs only!)
        ov = client.get("/api/v1/studio/public/overview")
        assert ov.status_code == 200
        ov_data = ov.json()
        assert ov_data["studio_mode"] == "public_readonly"
        assert ov_data["ready_document_count"] == 1
        assert "994411" not in json.dumps(ov_data)
        assert "reports_dir" not in ov_data

        docs_resp = client.get("/api/v1/studio/public/documents")
        assert docs_resp.status_code == 200
        docs_data = docs_resp.json()
        assert [d["doc_id"] for d in docs_data] == ["doc_ready"]
        assert "draft_secret_plan.md" not in json.dumps(docs_data)

        prev = client.get("/api/v1/studio/public/documents/doc_ready/preview")
        assert prev.status_code == 200
        prev_data = prev.json()
        assert prev_data["doc_id"] == "doc_ready"
        assert len(prev_data["pages"]) == 1
        assert prev_data["pages"][0]["page_number"] == 2
        assert "2.0x" in prev_data["pages"][0]["snippet"]
        # Pending/unpublished doc preview blocked!
        assert client.get("/api/v1/studio/public/documents/doc_pending/preview").status_code == 404

        # 4. Visitor A creates a chat trace; Visitor A sees OWN sanitized trace, Visitor B CANNOT!
        r_a = client.post(
            "/api/v1/chat/stream",
            json={"collection_id": "hr_docs", "question": "Hi Rara!"},
        )
        assert r_a.status_code == 200
        vtok_a = r_a.headers["X-Visitor-Token"]
        done_lines = [
            json.loads(ln[5:].strip())
            for ln in r_a.text.splitlines()
            if ln.startswith("data:") and '"trace_id"' in ln
        ]
        trace_id_a = done_lines[-1]["trace_id"]
        assert trace_id_a

        # Anonymous request without visitor token gets empty list & 403 on direct trace lookup
        assert client.get("/api/v1/studio/public/traces").json() == []
        assert client.get(f"/api/v1/studio/public/traces/{trace_id_a}").status_code == 403

        # Visitor A sees own sanitized projection (no raw reasoning/system prompt/tool payload)
        own_list = client.get(
            "/api/v1/studio/public/traces",
            headers={"X-Visitor-Token": vtok_a},
        )
        assert own_list.status_code == 200
        own_items = own_list.json()
        assert len(own_items) == 1
        assert own_items[0]["trace_id"] == trace_id_a
        assert "reasoning_content" not in own_items[0]
        assert "system_prompt" not in own_items[0]
        assert "question" not in own_items[0]  # Strict allowlist: no raw prompt leak!

        own_detail = client.get(
            f"/api/v1/studio/public/traces/{trace_id_a}",
            headers={"X-Visitor-Token": vtok_a},
        )
        assert own_detail.status_code == 200
        assert own_detail.json()["trace_id"] == trace_id_a

        # Visitor B (different signed token) gets 403 on Visitor A's trace_id
        with TestClient(app) as visitor_b:
            r_b = visitor_b.post(
                "/api/v1/chat/stream",
                json={"collection_id": "hr_docs", "question": "Hello!"},
            )
            vtok_b = r_b.headers["X-Visitor-Token"]
            assert (
                visitor_b.get(
                    f"/api/v1/studio/public/traces/{trace_id_a}",
                    headers={"X-Visitor-Token": vtok_b},
                ).status_code
                == 403
            )
            b_traces = visitor_b.get(
                "/api/v1/studio/public/traces",
                headers={"X-Visitor-Token": vtok_b},
            ).json()
            assert all(t["trace_id"] != trace_id_a for t in b_traces)
