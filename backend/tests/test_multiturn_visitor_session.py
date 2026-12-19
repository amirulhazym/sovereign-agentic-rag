"""Comprehensive multi-turn visitor session regression tests (TDD for tuple-unpack fix)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.agents.state import RewriterOutput
from app.core.config import Settings
from app.core.security import VISITOR_COOKIE_NAME, VISITOR_HEADER_NAME, SecurityManager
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


def _parse_done(sse_text: str) -> dict[str, Any]:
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
    raise AssertionError(f"No done event found: {sse_text[:300]}")


def _build_app(tmp_path: Path, *, public_demo_mode: bool = True):
    db_file = tmp_path / "mt.db"
    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        studio_dev_pin="9876",
        studio_session_secret="test-secret-multiturn-0123456789abcdef",
        public_demo_mode=public_demo_mode,
        public_demo_readonly_kb=True,
        rate_limit_queries_per_hour=20,
        rate_limit_queries_per_day=50,
        global_daily_hosted_queries=100,
        default_inference_mode="CLOUD_API",
    )
    fake_llm = FakeLLMProvider(
        structured_responses=[
            RewriterOutput(queries=["HR policy overtime"]),
            RewriterOutput(queries=["HR policy overtime follow up"]),
            RewriterOutput(queries=["IT SOP recovery"]),
        ],
        stream_tokens=["Hotel cap is RM280 [1]."],
    )
    return create_app(
        settings=settings,
        embedding_provider=FakeEmbeddingProvider(dense_dim=16),
        reranker_provider=_HighReranker(),
        vector_repo=InMemoryVectorRepository(),
        llm_providers={"CLOUD_API": fake_llm, "LOCAL_ONPREM": fake_llm},
    )


def _seed(client: TestClient) -> None:
    auth = client.post("/api/v1/studio/verify-pin", json={"pin": "9876"}).json()
    headers = {"Authorization": f"Bearer {auth['auth_token']}"}
    assert client.post("/api/v1/collections/seed", headers=headers).status_code == 202


def test_multiturn_visitor_cookie_and_token_paths_plus_isolation(tmp_path: Path) -> None:
    app = _build_app(tmp_path, public_demo_mode=True)
    with TestClient(app, base_url="https://testserver") as admin:
        _seed(admin)

    with (
        TestClient(app, base_url="https://testserver") as visitor_a,
        TestClient(app, base_url="https://testserver") as visitor_b,
        TestClient(app, base_url="https://testserver") as visitor_a_token_only,
    ):
        # 1. Visitor A creates a new public conversation (auto routing)
        r1 = visitor_a.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "auto",
                "question": "What is the outstation hotel cap?",
                "inference_mode": "CLOUD_API",
                "rag_mode": "fast",
            },
        )
        assert r1.status_code == 200
        tok_a = r1.headers.get(VISITOR_HEADER_NAME, "")
        assert tok_a
        done1 = _parse_done(r1.text)
        sess_a = done1["session_id"]
        msg_a = done1["message_id"]

        # 2. Visitor A turn 2 via cookie path
        r2 = visitor_a.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "auto",
                "session_id": sess_a,
                "question": "Can you repeat the limit in BM?",
                "inference_mode": "CLOUD_API",
                "rag_mode": "fast",
            },
        )
        assert r2.status_code == 200, r2.text
        done2 = _parse_done(r2.text)
        assert done2["session_id"] == sess_a

        # 3. Visitor A turn 3 via Agentic Tools mode (token-only cookieless client)
        assert VISITOR_COOKIE_NAME not in visitor_a_token_only.cookies
        r3 = visitor_a_token_only.post(
            "/api/v1/chat/stream",
            headers={VISITOR_HEADER_NAME: tok_a},
            json={
                "collection_id": "auto",
                "session_id": sess_a,
                "question": "What claim deadline applies?",
                "inference_mode": "CLOUD_API",
                "rag_mode": "agentic",
            },
        )
        assert r3.status_code == 200, r3.text
        done3 = _parse_done(r3.text)
        assert done3["session_id"] == sess_a

        # 4. Conversation history remains consistent (3 user + 3 assistant = 6 messages)
        msgs = visitor_a.get(f"/api/v1/sessions/{sess_a}/messages")
        assert msgs.status_code == 200
        assert len(msgs.json()) == 6

        # 5. Visitor B cannot access, rename, delete, comment, or hijack Visitor A's session
        assert visitor_b.get("/api/v1/sessions").json() == []
        assert visitor_b.get(f"/api/v1/sessions/{sess_a}/messages").status_code == 404
        assert (
            visitor_b.patch(f"/api/v1/sessions/{sess_a}", json={"title": "Hijack"}).status_code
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
        hijack = visitor_b.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "auto",
                "session_id": sess_a,
                "question": "Leak",
                "inference_mode": "CLOUD_API",
            },
        )
        assert hijack.status_code == 403
        assert hijack.json()["error"]["code"] == "SESSION_ACCESS_DENIED"

        # 6. Unknown / arbitrary client-supplied session_id is rejected (404), NOT auto-created
        unknown = visitor_a.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "auto",
                "session_id": "sess_arbitrary_attacker_id",
                "question": "Should not create arbitrary ID",
                "inference_mode": "CLOUD_API",
            },
        )
        assert unknown.status_code == 404
        assert unknown.json()["error"]["code"] == "SESSION_NOT_FOUND"
        assert all(
            s["session_id"] != "sess_arbitrary_attacker_id"
            for s in visitor_a.get("/api/v1/sessions").json()
        )

        # 7. Explicit collection selection multi-turn + A -> B isolation
        exp1 = visitor_a.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "malaysian_enterprise_policy",
                "question": "HR policy Q1",
                "inference_mode": "CLOUD_API",
            },
        )
        assert exp1.status_code == 200
        sess_hr = _parse_done(exp1.text)["session_id"]
        exp2 = visitor_a.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "malaysian_enterprise_policy",
                "session_id": sess_hr,
                "question": "HR policy Q2",
                "inference_mode": "CLOUD_API",
            },
        )
        assert exp2.status_code == 200
        assert _parse_done(exp2.text)["session_id"] == sess_hr
        exp_switch = visitor_a.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "it_infra_sops",
                "session_id": sess_hr,
                "question": "IT SOP switch",
                "inference_mode": "CLOUD_API",
            },
        )
        assert exp_switch.status_code == 200
        assert _parse_done(exp_switch.text)["session_id"] != sess_hr


def test_visitor_token_expiration_rejected() -> None:
    sec = SecurityManager(
        Settings(
            _env_file=None,
            public_demo_mode=True,
            studio_session_secret="test-secret-exp-0123456789abcdef",
            visitor_token_ttl_seconds=3600,
        )
    )
    vid, valid_tok = sec.issue_visitor_token()
    assert sec.verify_visitor_token(valid_tok) == vid

    now = int(time.time())
    expired_tok = sec._sign_payload(
        {"scope": "visitor", "vid": vid, "iat": now - 7200, "exp": now - 60}
    )
    assert sec.verify_visitor_token(expired_tok) is None
