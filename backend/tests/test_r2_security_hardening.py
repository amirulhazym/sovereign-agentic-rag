"""Regression & security tests for R2 Tier A public-demo hardening."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.security import SecurityManager, redact_sensitive_text
from app.main import create_app
from app.providers.base import FakeLLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, ScoredParent
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.schemas.workspace import ParentChunkRecord


class _HighReranker:
    async def rerank(
        self,
        query: str,
        parents: list[ParentChunkRecord],
        top_k: int = 5,
    ) -> list[ScoredParent]:
        return [ScoredParent(parent=p, score=0.91) for p in parents[:top_k]]


def _parse_done_event(sse_text: str) -> dict[str, Any]:
    for block in sse_text.strip().split("\n\n"):
        ev = ""
        data: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data = json.loads(line.removeprefix("data:").strip())
        if ev == "done":
            return data
    raise AssertionError(f"No done event found in SSE output: {sse_text[:300]}")


def _build_public_demo_app(
    tmp_path: Path,
    *,
    studio_pin: str = "9876",
    public_demo_mode: bool = True,
    public_demo_readonly_kb: bool = True,
    trust_proxy_headers: bool = False,
    rate_limit_hourly: int = 10,
    max_upload_bytes: int = 1024,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "r2.db"
    eval_dir = tmp_path / "eval_reports"
    eval_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        eval_reports_dir=str(eval_dir),
        studio_dev_pin=studio_pin,
        studio_session_secret="test-signing-secret-0123456789abcdef",
        public_demo_mode=public_demo_mode,
        public_demo_readonly_kb=public_demo_readonly_kb,
        trust_proxy_headers=trust_proxy_headers,
        rate_limit_queries_per_hour=rate_limit_hourly,
        rate_limit_queries_per_day=rate_limit_hourly * 2,
        max_upload_bytes=max_upload_bytes,
        default_inference_mode="CLOUD_API",
    )
    fake_llm = FakeLLMProvider(stream_tokens=["Hotel cap is RM280 [1]."])
    app = create_app(
        settings=settings,
        embedding_provider=FakeEmbeddingProvider(dense_dim=16),
        reranker_provider=_HighReranker(),
        vector_repo=InMemoryVectorRepository(),
        llm_providers={"CLOUD_API": fake_llm, "LOCAL_ONPREM": fake_llm},
    )
    return app


def _seed_as_admin(client: TestClient, studio_pin: str = "9876") -> dict[str, str]:
    auth = client.post("/api/v1/studio/verify-pin", json={"pin": studio_pin}).json()
    headers = {"Authorization": f"Bearer {auth['auth_token']}"}
    assert client.post("/api/v1/collections/seed", headers=headers).status_code == 202
    return headers


def test_r2_studio_auth_and_fail_closed_public_demo(tmp_path: Path) -> None:
    # 1. Fail-closed when public_demo_mode=True and STUDIO_DEV_PIN is empty
    app_no_pin = _build_public_demo_app(tmp_path / "nopin", studio_pin="", public_demo_mode=True)
    with TestClient(app_no_pin) as client:
        assert client.get("/api/v1/studio/traces").status_code == 401
        assert client.get("/api/v1/studio/health").status_code == 401
        verify = client.post("/api/v1/studio/verify-pin", json={"pin": ""})
        assert verify.status_code == 200
        assert verify.json()["authorized"] is False
        assert verify.json()["pin_required"] is True

    # 2. PIN configured: anonymous 401 -> verify-pin -> HTTPS Secure Cookie & Bearer 200
    app = _build_public_demo_app(tmp_path / "pin", studio_pin="9876", public_demo_mode=True)
    with TestClient(app, base_url="https://testserver") as client:
        for path in (
            "/api/v1/studio/traces",
            "/api/v1/studio/feedback",
            "/api/v1/studio/eval/reports",
            "/api/v1/studio/health",
        ):
            assert client.get(path).status_code == 401, path

        bad = client.post("/api/v1/studio/verify-pin", json={"pin": "1111"})
        assert bad.json()["authorized"] is False

        ok = client.post("/api/v1/studio/verify-pin", json={"pin": "9876"})
        assert ok.status_code == 200
        body = ok.json()
        assert body["authorized"] is True
        token = body["auth_token"]
        assert isinstance(token, str) and len(token) > 20

        # Cookie works automatically on this TestClient
        assert client.get("/api/v1/studio/health").status_code == 200
        assert client.get("/api/v1/studio/traces").status_code == 200

    # Bearer token works cleanly even from a fresh cookieless client
    with TestClient(app) as fresh_client:
        assert fresh_client.get("/api/v1/studio/health").status_code == 401
        assert (
            fresh_client.get(
                "/api/v1/studio/health",
                headers={"Authorization": f"Bearer {token}"},
            ).status_code
            == 200
        )


def test_r2_visitor_session_isolation_across_two_anonymous_clients(tmp_path: Path) -> None:
    app = _build_public_demo_app(tmp_path, studio_pin="9876")
    with TestClient(app, base_url="https://testserver") as admin:
        _seed_as_admin(admin)
    with (
        TestClient(app, base_url="https://testserver") as visitor_a,
        TestClient(app, base_url="https://testserver") as visitor_b,
    ):
        # Visitor A creates a chat session
        res_a = visitor_a.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "auto",
                "question": "What is the outstation hotel cap?",
                "inference_mode": "CLOUD_API",
            },
        )
        assert res_a.status_code == 200
        assert res_a.headers.get("X-Visitor-Token")
        done_a = _parse_done_event(res_a.text)
        sess_a = done_a["session_id"]
        msg_a = done_a["message_id"]

        # Visitor A sees its own session & messages
        assert len(visitor_a.get("/api/v1/sessions").json()) == 1
        assert len(visitor_a.get(f"/api/v1/sessions/{sess_a}/messages").json()) == 2

        # Visitor B sees ZERO of Visitor A's sessions and cannot read/mutate/comment
        assert visitor_b.get("/api/v1/sessions").json() == []
        assert visitor_b.get(f"/api/v1/sessions/{sess_a}/messages").status_code == 404
        assert (
            visitor_b.patch(f"/api/v1/sessions/{sess_a}", json={"title": "Hijacked"}).status_code
            == 404
        )
        assert visitor_b.delete(f"/api/v1/sessions/{sess_a}").status_code == 404
        assert (
            visitor_b.post(
                f"/api/v1/messages/{msg_a}/feedback",
                json={"rating": "down", "comment": "spoof"},
            ).status_code
            == 404
        )
        hijack_stream = visitor_b.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "auto",
                "session_id": sess_a,
                "question": "Leak prior turns",
                "inference_mode": "CLOUD_API",
            },
        )
        assert hijack_stream.status_code == 403
        assert hijack_stream.json()["error"]["code"] == "SESSION_ACCESS_DENIED"


def test_r2_public_demo_readonly_kb_and_upload_size_cap(tmp_path: Path) -> None:
    app = _build_public_demo_app(
        tmp_path,
        studio_pin="9876",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        max_upload_bytes=128,
    )
    with TestClient(app) as admin:
        _seed_as_admin(admin)
    with TestClient(app) as client:
        cols = client.get("/api/v1/collections").json()
        assert len(cols) >= 1
        col_id = cols[0]["id"]
        docs = client.get(f"/api/v1/collections/{col_id}/documents").json()
        doc_id = docs[0]["doc_id"]

        # Anonymous mutations & chunk dumps are blocked in public read-only demo mode
        assert (
            client.post(
                "/api/v1/collections",
                json={"id": "new_kb", "name": "New KB", "description": "test"},
            ).status_code
            == 403
        )
        assert client.post("/api/v1/collections/seed").status_code == 403
        assert (
            client.post(
                f"/api/v1/collections/{col_id}/documents",
                files={"file": ("small.md", b"# Hello", "text/markdown")},
            ).status_code
            == 403
        )
        assert client.delete(f"/api/v1/collections/{col_id}/documents/{doc_id}").status_code == 403
        assert client.get(f"/api/v1/documents/{doc_id}/chunks").status_code == 403

        # Unlock Studio Admin -> KB mutations allowed, but 413 upload cap still enforced!
        auth = client.post("/api/v1/studio/verify-pin", json={"pin": "9876"}).json()
        headers = {"Authorization": f"Bearer {auth['auth_token']}"}
        assert client.get(f"/api/v1/documents/{doc_id}/chunks", headers=headers).status_code == 200
        oversized = client.post(
            f"/api/v1/collections/{col_id}/documents",
            files={"file": ("big.md", b"A" * 512, "text/markdown")},
            headers=headers,
        )
        assert oversized.status_code == 413
        assert oversized.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_r2_ssrf_guard_and_provider_test_rate_limit_and_ip_spoof_resistance(
    tmp_path: Path,
) -> None:
    app = _build_public_demo_app(
        tmp_path,
        studio_pin="9876",
        public_demo_mode=True,
        trust_proxy_headers=False,
        rate_limit_hourly=2,
    )
    with TestClient(app) as client:
        # 1. SSRF URLs blocked on /providers/test
        for bad_url in (
            "http://169.254.169.254/latest/meta-data",
            "https://127.0.0.1:8000/v1",
            "http://api.openai.com/v1",
            "https://evil.example.com/v1",
        ):
            res = client.post(
                "/api/v1/providers/test",
                headers={
                    "X-LLM-Provider": "openai_compatible",
                    "X-LLM-Base-URL": bad_url,
                    "X-LLM-Model": "gpt-4o-mini",
                    "X-LLM-API-Key": "sk-test-secret-1234567890",
                },
                json={
                    "provider": "openai_compatible",
                    "base_url": bad_url,
                    "model": "gpt-4o-mini",
                },
            )
            assert res.status_code in {403, 429}, (bad_url, res.status_code, res.text)
            if res.status_code == 403:
                assert "sk-test-secret-1234567890" not in res.text

    # 2. X-Forwarded-For spoofing ignored when trust_proxy_headers=False
    app_rl = _build_public_demo_app(
        tmp_path / "rl",
        studio_pin="9876",
        public_demo_mode=True,
        trust_proxy_headers=False,
        rate_limit_hourly=2,
    )
    with TestClient(app_rl) as admin:
        _seed_as_admin(admin)
    with TestClient(app_rl) as client:
        for i in range(2):
            ok = client.post(
                "/api/v1/chat/stream",
                headers={"X-Forwarded-For": f"203.0.113.{i + 10}"},
                json={
                    "collection_id": "auto",
                    "question": f"What is the hotel cap? ({i})",
                    "inference_mode": "CLOUD_API",
                },
            )
            assert ok.status_code == 200
        # 3rd call with spoofed X-Forwarded-For MUST still hit 429
        blocked = client.post(
            "/api/v1/chat/stream",
            headers={"X-Forwarded-For": "198.51.100.99"},
            json={
                "collection_id": "auto",
                "question": "What is the hotel cap? (2)",
                "inference_mode": "CLOUD_API",
            },
        )
        assert blocked.status_code == 429

    # 3. Direct SSRF check on /chat/stream BYOK override
    app_ssrf = _build_public_demo_app(tmp_path / "ssrf", public_demo_mode=True)
    with TestClient(app_ssrf) as admin:
        _seed_as_admin(admin)
    with TestClient(app_ssrf) as client:
        ssrf_chat = client.post(
            "/api/v1/chat/stream",
            headers={
                "X-LLM-Provider": "openai_compatible",
                "X-LLM-Base-URL": "http://169.254.169.254/latest/meta-data",
                "X-LLM-Model": "gpt-4o-mini",
                "X-LLM-API-Key": "sk-secret-key-999999999999",
            },
            json={
                "collection_id": "auto",
                "question": "SSRF attempt",
                "inference_mode": "CLOUD_API",
            },
        )
        assert ssrf_chat.status_code == 403
        assert ssrf_chat.json()["error"]["code"] == "SSRF_URL_BLOCKED"
        assert "sk-secret-key-999999999999" not in ssrf_chat.text


def test_r2_secret_redaction_and_local_ollama_allowed_outside_public_demo() -> None:
    sample = (
        "Failed with Bearer eyJhbGciOiJIUzI1NiJ9.aaa.bbb "
        "and sk-abcdef1234567890abcd and AIzaSyDummyKey1234567890"
    )
    redacted = redact_sensitive_text(sample)
    assert "eyJhbGciOiJIUzI1NiJ9" not in redacted
    assert "sk-abcdef1234567890abcd" not in redacted
    assert "AIzaSyDummyKey1234567890" not in redacted

    local_sec = SecurityManager(Settings(public_demo_mode=False))
    # Local Ollama loopback allowed in local mode
    assert (
        local_sec.validate_outbound_provider_url("http://127.0.0.1:11434", provider_type="ollama")
        == "http://127.0.0.1:11434"
    )
    # Public demo mode blocks Ollama loopback
    public_sec = SecurityManager(Settings(public_demo_mode=True))
    try:
        public_sec.validate_outbound_provider_url("http://127.0.0.1:11434", provider_type="ollama")
        raise AssertionError("Expected SSRF block for Ollama in public_demo_mode")
    except Exception as exc:
        assert getattr(exc, "code", "") == "SSRF_URL_BLOCKED"
