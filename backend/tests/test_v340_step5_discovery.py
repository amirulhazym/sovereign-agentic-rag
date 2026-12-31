"""Step 5 TDD tests: dynamic discovery, unfamiliar fixtures, FTS5 stopwords, LIKE fallback."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.providers.base import FakeLLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider
from app.repositories.fts_index import sanitize_fts_query
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)
from app.services.discovery import build_workspace_discovery


def test_fts_stopwords_downweight_filler_words() -> None:
    # Filler / polite / temporal words alone must not create false-positive FTS matches
    assert sanitize_fts_query("hai boleh bagitau pasal kadar semasa tak?") == ""
    # Genuine workspace terms survive intact
    q = sanitize_fts_query("Apa prosedur tuntutan overtime dan NVMe failover?")
    assert '"overtime"' in q
    assert '"nvme"' in q
    assert '"failover"' in q


@pytest.mark.asyncio
async def test_discovery_handles_empty_unfamiliar_revised_deleted_and_restricted_collections(
    tmp_path: Path,
) -> None:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'step5_disc.db'}")
    await repo.init_schema()

    # 1. Empty workspace
    empty_disc = await build_workspace_discovery(sqlite_repo=repo)
    assert empty_disc.total_ready_documents == 0
    assert empty_disc.collections == []
    assert empty_disc.beginner_starters == []

    # 2. Unfamiliar company fixture (ZERO HR/IT demo keywords! Logistics + BioLab)
    await repo.create_collection(
        CollectionCreate(
            id="nordic_coldchain",
            name="Nordic Cold-Chain Logistics",
            description="Cryogenic pallet telemetry and port customs SOPs",
        )
    )
    await repo.create_collection(
        CollectionCreate(
            id="secret_board",
            name="Restricted Board Minutes",
            description="Confidential board resolutions",
        )
    )
    await repo.create_document(
        DocumentCreate(
            doc_id="doc_cryo",
            collection_id="nordic_coldchain",
            filename="arctic_pallet_thermal_sop.md",
            doc_type="md",
            language="en",
            content_hash="hash_cryo_v1",
        )
    )
    await repo.upsert_parent_chunks(
        [
            ParentChunkRecord(
                parent_id="p_cryo_1",
                doc_id="doc_cryo",
                collection_id="nordic_coldchain",
                filename="arctic_pallet_thermal_sop.md",
                page_number=1,
                section_header="Cryo-Valve Excursion Thresholds",
                breadcrumb="Arctic Pallet Thermal SOP | Cryo-Valve Excursion Thresholds",
                content="Alert KRYO-42 triggers above -18C for more than 12 minutes.",
                token_count=12,
            )
        ]
    )
    await repo.update_document_status("doc_cryo", DocumentStatus.READY, page_count=1, chunk_count=1)

    await repo.create_document(
        DocumentCreate(
            doc_id="doc_board",
            collection_id="secret_board",
            filename="q4_merger_terms.pdf",
            doc_type="pdf",
            language="en",
            content_hash="hash_board_1",
        )
    )
    await repo.update_document_status(
        "doc_board", DocumentStatus.READY, page_count=3, chunk_count=3
    )

    # Restricted view (only nordic_coldchain permitted): NEVER leaks secret_board count or title!
    disc_v1 = await build_workspace_discovery(
        sqlite_repo=repo, allowed_collection_ids=["nordic_coldchain"]
    )
    assert disc_v1.total_collections == 1
    assert disc_v1.total_ready_documents == 1
    assert [c.id for c in disc_v1.collections] == ["nordic_coldchain"]
    assert "q4_merger_terms.pdf" not in disc_v1.model_dump_json()
    assert len(disc_v1.beginner_starters) >= 1
    assert any(
        "Cryo-Valve Excursion Thresholds" in s.prompt or "Arctic Pallet Thermal" in s.prompt
        for s in (disc_v1.beginner_starters + disc_v1.technical_starters)
    )

    # 3. Document revision / deletion updates revision_hash and removes deleted doc immediately
    await repo.delete_document("nordic_coldchain", "doc_cryo")
    disc_after_del = await build_workspace_discovery(
        sqlite_repo=repo, allowed_collection_ids=["nordic_coldchain"]
    )
    assert disc_after_del.revision_hash != disc_v1.revision_hash
    assert disc_after_del.total_ready_documents == 0

    # 4. LIKE fallback respects allowed_collection_ids when FTS5 is disabled
    repo.fts5_enabled = False
    probe_restricted = await repo.probe_workspace_relevance(
        query="merger terms",
        allowed_collection_ids=["nordic_coldchain"],
    )
    assert probe_restricted.backend == "like_fallback"
    assert probe_restricted.hits == []
    probe_allowed = await repo.probe_workspace_relevance(
        query="merger terms",
        allowed_collection_ids=["secret_board"],
    )
    assert probe_allowed.backend == "like_fallback"
    assert len(probe_allowed.hits) == 1
    assert probe_allowed.hits[0].doc_id == "doc_board"

    await repo.close()


def test_http_discovery_endpoint_returns_authorized_starters_with_zero_llm_calls(
    tmp_path: Path,
) -> None:
    spy_llm = FakeLLMProvider()
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'step5_http.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=True,
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=FakeRerankerProvider(),
        llm_providers={"CLOUD_API": spy_llm},
    )
    with TestClient(app) as client:
        async def _seed() -> None:
            repo = app.state.sqlite_repo
            await repo.create_collection(
                CollectionCreate(
                    id="malaysian_enterprise_policy",
                    name="HR & Enterprise Policies",
                    description="HR and PDPA compliance",
                )
            )
            await repo.create_document(
                DocumentCreate(
                    doc_id="doc_hr",
                    collection_id="malaysian_enterprise_policy",
                    filename="hr_employment_and_overtime_policy_my.md",
                    doc_type="md",
                    language="en",
                    content_hash="h_hr",
                )
            )
            await repo.update_document_status(
                "doc_hr", DocumentStatus.READY, page_count=3, chunk_count=3
            )

        asyncio.run(_seed())
        resp = client.get("/api/v1/workspace/discovery")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_ready_documents"] == 1
        assert "PDPA" not in str(data["technical_starters"])
        assert len(data["beginner_starters"]) >= 1
        assert len(data["technical_starters"]) >= 1
        assert data["revision_hash"]
        assert len(spy_llm.calls) == 0  # Zero LLM calls on page load!
