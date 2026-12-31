"""Task 6 (F07): Independent backend security verification for Public Developer Studio.

Verifies backend enforcement independently of frontend visibility:
- Visitors can read authorized READY document metadata, their own sanitized execution traces,
  safe performance telemetry, and approved architecture overview.
- Visitors NEVER receive other visitors' traces, provider secrets, internal credentials,
  raw model reasoning content, unauthorized/non-READY document metadata, or admin mutation access.
- Authorization-dependent public studio endpoints emit Cache-Control: private, no-store.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.providers.embeddings import FakeEmbeddingProvider, RerankerProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.schemas.workspace import CollectionCreate, DocumentCreate, DocumentStatus


class _DummyReranker(RerankerProvider):
    async def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        return [0.9 for _ in passages]


def test_f07_public_studio_backend_enforcement_and_isolation(tmp_path: Path) -> None:
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'f07_studio.db'}",
        default_inference_mode="CLOUD_API",
        deepseek_api_key="sk-secret-do-not-leak-99999",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="778899",
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=_DummyReranker(),
    )
    with TestClient(app) as client:
        # Mint two distinct visitors FIRST so seeded session/trace use the minted visitor ID
        vid_a, tok_a = app.state.security_manager.issue_visitor_token()
        _, tok_b = app.state.security_manager.issue_visitor_token()
        hdr_a = {"X-Visitor-Token": tok_a}
        hdr_b = {"X-Visitor-Token": tok_b}

        async def _seed() -> None:
            repo = app.state.sqlite_repo
            await repo.create_collection(
                CollectionCreate(id="col_pub", name="Public Docs", description="Authorized docs")
            )
            await repo.create_document(
                DocumentCreate(
                    doc_id="doc_ready",
                    collection_id="col_pub",
                    filename="published_sop.md",
                    doc_type="md",
                    language="en",
                    content_hash="h_r",
                )
            )
            await repo.update_document_status(
                "doc_ready", DocumentStatus.READY, page_count=3, chunk_count=12
            )
            await repo.create_document(
                DocumentCreate(
                    doc_id="doc_pending",
                    collection_id="col_pub",
                    filename="internal_draft_unready.md",
                    doc_type="md",
                    language="en",
                    content_hash="h_p",
                )
            )

            # Seed Visitor A session + trace with sensitive-looking fields to verify redaction
            s_a = await repo.ensure_chat_session(
                session_id="sess_vis_a",
                collection_id="col_pub",
                title="Visitor A",
                visitor_id=vid_a,
            )
            await repo.save_execution_trace(
                trace_id="trace_vis_a",
                message_id="msg_vis_a",
                session_id=s_a.session_id,
                collection_id="col_pub",
                question="Public question A",
                inference_mode="CLOUD_API",
                attempts=[],
                rewritten_queries=["Public question A"],
                reranker_candidates=[],
                grader_verdict="sufficient",
                cache_hit_tokens=0,
                total_latency_ms=120,
                ttft_ms=40,
                prompt_tokens=100,
                completion_tokens=40,
                refusal_triggered=False,
                citation_count=0,
                visitor_id=vid_a,
            )

        asyncio.run(_seed())

        # 1. Visitor A can read public overview, READY docs, preview, and own traces
        for ep in (
            "/api/v1/studio/public/overview",
            "/api/v1/studio/public/documents",
            "/api/v1/studio/public/documents/doc_ready/preview",
            "/api/v1/studio/public/traces",
            "/api/v1/studio/public/traces/trace_vis_a",
        ):
            r = client.get(ep, headers=hdr_a)
            assert r.status_code == 200, (ep, r.text)
            assert r.headers.get("cache-control") == "private, no-store"
            body_text = json.dumps(r.json())
            assert "sk-secret-do-not-leak-99999" not in body_text
            assert "778899" not in body_text
            assert "reasoning_content" not in body_text

        # 2. Only READY documents appear in public documents & preview (no PENDING/unready leak)
        docs_a = client.get("/api/v1/studio/public/documents", headers=hdr_a).json()
        doc_ids = {d["doc_id"] for d in docs_a}
        assert "doc_ready" in doc_ids
        assert "doc_pending" not in doc_ids
        r_pend_prev = client.get(
            "/api/v1/studio/public/documents/doc_pending/preview", headers=hdr_a
        )
        assert r_pend_prev.status_code == 404

        # 3. Visitor A sees own trace; Visitor B NEVER sees Visitor A's trace (list or detail)
        traces_a = client.get("/api/v1/studio/public/traces", headers=hdr_a).json()
        assert any(t["trace_id"] == "trace_vis_a" for t in traces_a)

        traces_b = client.get("/api/v1/studio/public/traces", headers=hdr_b).json()
        assert not any(t["trace_id"] == "trace_vis_a" for t in traces_b)

        detail_b = client.get("/api/v1/studio/public/traces/trace_vis_a", headers=hdr_b)
        assert detail_b.status_code in (403, 404)

        # 4. Admin Studio routes & KB mutation routes strictly reject visitors (401/403)
        for admin_ep in (
            "/api/v1/studio/traces",
            "/api/v1/studio/feedback",
            "/api/v1/studio/eval/reports",
            "/api/v1/studio/health",
        ):
            r_adm = client.get(admin_ep, headers=hdr_a)
            assert r_adm.status_code in (401, 403), (admin_ep, r_adm.status_code)

        r_create = client.post(
            "/api/v1/collections",
            json={"id": "col_hack", "name": "Hack", "description": "Blocked"},
            headers=hdr_a,
        )
        assert r_create.status_code in (401, 403)
        r_del = client.delete(
            "/api/v1/collections/col_pub/documents/doc_ready", headers=hdr_a
        )
        assert r_del.status_code in (401, 403)
