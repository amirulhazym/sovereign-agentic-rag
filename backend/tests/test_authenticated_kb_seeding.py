"""Tests for authenticated real KB seeding against protected public demo mode."""

import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.providers.base import FakeLLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository


def _load_curate_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "curate_real_kb.py"
    spec = importlib.util.spec_from_file_location("curate_real_kb", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["curate_real_kb"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_mini_manifest(tmp_path: Path) -> tuple[Path, Path]:
    kb_dir = tmp_path / "real_kb"
    col_dir = kb_dir / "test_public_kb"
    col_dir.mkdir(parents=True, exist_ok=True)
    (col_dir / "sample.md").write_text("# Sample Policy\nLeave entitlement is 18 days.\n", "utf-8")
    manifest = {
        "collections": [
            {
                "id": "test_public_kb",
                "name": "Test Public KB",
                "description": "Disposable test collection",
            }
        ],
        "documents": [
            {
                "id": "doc_1",
                "collection_id": "test_public_kb",
                "filename": "sample.md",
                "format": "md",
                "source_url": "https://example.com/sample.md",
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, kb_dir


class _TestClientTransport(httpx.BaseTransport):
    def __init__(self, client: TestClient) -> None:
        self._client = client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        resp = self._client.request(
            request.method,
            request.url.path + (f"?{request.url.query.decode()}" if request.url.query else ""),
            headers=dict(request.headers),
            content=request.read(),
        )
        return httpx.Response(
            status_code=resp.status_code,
            headers=dict(resp.headers),
            content=resp.content,
        )


def test_authenticated_seeding_rejects_missing_and_wrong_pin_then_dedups(tmp_path: Path) -> None:
    """Protected public demo mode rejects unauth/wrong PIN and seeds idempotently with valid PIN."""
    curate = _load_curate_module()
    manifest_path, kb_dir = _write_mini_manifest(tmp_path)
    db_path = tmp_path / "seed_auth.db"
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="998877",
        studio_session_secret="test-secret-for-seeding-tests-123456",
        default_inference_mode="CLOUD_API",
    )
    app = create_app(
        settings,
        sqlite_repo=SQLiteRepository(settings.sqlite_url),
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=FakeRerankerProvider(),
        llm_providers={"CLOUD_API": FakeLLMProvider()},
    )
    with TestClient(app) as tc:
        transport = _TestClientTransport(tc)

        # 1. Missing credentials -> rejected cleanly
        unauth = curate.seed_into_api(
            manifest_path,
            kb_dir,
            "http://testserver",
            transport=transport,
        )
        assert unauth["auth_error"]

        # 2. Wrong PIN -> rejected cleanly
        wrong = curate.seed_into_api(
            manifest_path,
            kb_dir,
            "http://testserver",
            studio_pin="000000",
            transport=transport,
        )
        assert wrong["auth_error"]

        # 3. Valid PIN -> uploads, polls to READY, verifies count == 1
        ok = curate.seed_into_api(
            manifest_path,
            kb_dir,
            "http://testserver",
            studio_pin="998877",
            poll_timeout_seconds=10.0,
            transport=transport,
        )
        assert ok["auth_error"] == ""
        assert ok["collections_created"] == 1
        assert ok["uploaded"] == 1
        assert ok["ready"] == 1
        assert ok["failed"] == []
        assert ok["collection_counts"]["test_public_kb"] == 1

        # 4. Re-running with valid PIN -> deduplicated cleanly
        rerun = curate.seed_into_api(
            manifest_path,
            kb_dir,
            "http://testserver",
            studio_pin="998877",
            poll_timeout_seconds=10.0,
            transport=transport,
        )
        assert rerun["auth_error"] == ""
        assert rerun["collections_existing"] == 1
        assert rerun["deduplicated"] == 1
        assert rerun["uploaded"] == 0
        assert rerun["failed"] == []


@pytest.mark.asyncio
async def test_local_unauthenticated_seeding_works(tmp_path: Path) -> None:
    """Local dev mode allows seeding without Studio PIN credentials."""
    curate = _load_curate_module()
    manifest_path, kb_dir = _write_mini_manifest(tmp_path)
    db_path = tmp_path / "seed_local.db"
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=False,
        public_demo_readonly_kb=False,
        studio_dev_pin="",
        default_inference_mode="CLOUD_API",
    )
    app = create_app(
        settings,
        sqlite_repo=SQLiteRepository(settings.sqlite_url),
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=FakeRerankerProvider(),
        llm_providers={"CLOUD_API": FakeLLMProvider()},
    )
    with TestClient(app) as tc:
        transport = _TestClientTransport(tc)
        ok = curate.seed_into_api(
            manifest_path,
            kb_dir,
            "http://testserver",
            poll_timeout_seconds=10.0,
            transport=transport,
        )
        assert ok["auth_error"] == ""
        assert ok["uploaded"] == 1
        assert ok["ready"] == 1
        assert ok["failed"] == []
