"""TDD test suite for v3.3.0 PR 2: decision contract, DB migration, FTS5, reasoning, billing."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import aiosqlite
import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.agents.agentic_runner import AgenticToolRunner
from app.agents.routing.decision_contract import (
    ALL_READONLY_KB_TOOLS,
    ConversationPolicyDecision,
    ReasoningPolicySpec,
    build_policy_decision,
)
from app.core.config import Settings
from app.core.exceptions import RateLimitExceededError
from app.core.rate_limiter import SQLiteRateLimiter
from app.main import create_app
from app.providers.base import ChatMessage, FakeLLMProvider, StreamChunk, ToolCallChunk
from app.providers.cloud_deepseek import CloudDeepSeekLLMAdapter
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider
from app.providers.openai_compatible import OpenAICompatibleLLMAdapter, _serialize_openai_messages
from app.providers.reasoning_policy import build_deepseek_reasoning_params
from app.repositories.fts_index import sanitize_fts_query
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)


def _sse_response(events: list[dict[str, Any] | str], status: int = 200) -> httpx.Response:
    lines: list[str] = []
    for item in events:
        if isinstance(item, str):
            lines.append(f"data: {item}\n\n")
        else:
            lines.append(f"data: {json.dumps(item)}\n\n")
    return httpx.Response(
        status,
        headers={"content-type": "text/event-stream"},
        content="".join(lines).encode("utf-8"),
    )


# 1. Typed ConversationPolicyDecision invariants
def test_policy_decision_rejects_contradictory_states() -> None:
    with pytest.raises(ValidationError):
        ConversationPolicyDecision(
            action="out_of_scope",
            task_type="out_of_scope",
            scope_decision="out_of_scope",
            evidence_requirement="kb_retrieve",
            context_requirement="none",
            inference_requirement="none",
            allowed_tools=(),
            effective_route="deterministic",
            response_budget=64,
            reasoning_policy=ReasoningPolicySpec(mode="none", effort="none"),
            language="en",
            reason_code="bad",
            billing_responsibility="zero_deterministic",
        )

    with pytest.raises(ValidationError):
        ConversationPolicyDecision(
            action="social",
            task_type="social",
            scope_decision="in_scope_social",
            evidence_requirement="none",
            context_requirement="none",
            inference_requirement="none",
            allowed_tools=ALL_READONLY_KB_TOOLS,
            effective_route="deterministic",
            response_budget=64,
            reasoning_policy=ReasoningPolicySpec(mode="none", effort="none"),
            language="en",
            reason_code="bad_tools",
            billing_responsibility="zero_deterministic",
        )

    with pytest.raises(ValidationError):
        ConversationPolicyDecision(
            action="product_help",
            task_type="product_help",
            scope_decision="in_scope_meta",
            evidence_requirement="none",
            context_requirement="none",
            inference_requirement="none",
            allowed_tools=(),
            effective_route="deterministic",
            response_budget=128,
            reasoning_policy=ReasoningPolicySpec(mode="none", effort="none"),
            language="en",
            reason_code="bad_billing",
            billing_responsibility="hosted_quota",
        )


def test_build_policy_decision_adaptive_reasoning_and_budgets() -> None:
    social = build_policy_decision(
        action="social",
        intent_route="direct",
        language="ms",
        reason_code="social_introduction",
        needs_evidence=False,
        social_subtype="introduction",
    )
    assert social.action == "introduction"
    assert social.inference_requirement == "none"
    assert social.billing_responsibility == "zero_deterministic"
    assert social.allowed_tools == ()
    assert social.reasoning_policy.mode == "none"

    fast_simple = build_policy_decision(
        action="retrieve",
        intent_route="single_collection",
        language="en",
        reason_code="factual_retrieval",
        needs_evidence=True,
        rag_mode="fast",
        inference_mode="CLOUD_API",
    )
    assert fast_simple.reasoning_policy.mode == "disabled"
    assert fast_simple.billing_responsibility == "hosted_quota"
    assert fast_simple.response_budget == 768

    fast_compare = build_policy_decision(
        action="retrieve",
        intent_route="multi_doc_compare",
        language="en",
        reason_code="multi_doc_comparison",
        needs_evidence=True,
        rag_mode="fast",
        inference_mode="CLOUD_API",
    )
    assert fast_compare.action == "multi_document_compare"
    assert fast_compare.reasoning_policy.mode == "enabled"
    assert fast_compare.reasoning_policy.effort == "high"
    assert fast_compare.response_budget == 1536

    agentic_simple = build_policy_decision(
        action="retrieve",
        intent_route="single_collection",
        language="en",
        reason_code="factual_retrieval",
        needs_evidence=True,
        rag_mode="agentic",
        inference_mode="CLOUD_API",
    )
    assert agentic_simple.reasoning_policy.mode == "enabled"
    assert agentic_simple.reasoning_policy.effort == "low"
    assert agentic_simple.allowed_tools == ALL_READONLY_KB_TOOLS


# 2. Disposable v3.2.3 -> v3.3.0 migration & nullable collection_id preservation
@pytest.mark.asyncio
async def test_v323_to_v330_sqlite_migration_and_collection_delete_safety(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v323.db"
    async with aiosqlite.connect(str(db_path)) as raw:
        await raw.execute("PRAGMA foreign_keys=ON")
        await raw.execute(
            "CREATE TABLE collections ("
            "id VARCHAR(64) PRIMARY KEY, name VARCHAR(128) NOT NULL, "
            "description TEXT NOT NULL, is_seeded BOOLEAN NOT NULL, created_at DATETIME)"
        )
        await raw.execute(
            "CREATE TABLE chat_sessions ("
            "session_id VARCHAR(128) PRIMARY KEY, "
            "collection_id VARCHAR(64) NOT NULL REFERENCES collections(id) ON DELETE CASCADE, "
            "visitor_id VARCHAR(64) NOT NULL DEFAULT '', "
            "title VARCHAR(255) NOT NULL, created_at DATETIME)"
        )
        await raw.execute(
            "CREATE TABLE chat_messages ("
            "message_id VARCHAR(128) PRIMARY KEY, "
            "session_id VARCHAR(128) NOT NULL "
            "REFERENCES chat_sessions(session_id) ON DELETE CASCADE, "
            "role VARCHAR(16) NOT NULL, content TEXT NOT NULL, "
            "inference_mode VARCHAR(24) NOT NULL, citations_json TEXT NOT NULL, "
            "agent_trace_json TEXT NOT NULL, cache_hit_tokens INTEGER NOT NULL, "
            "latency_ms INTEGER NOT NULL, created_at DATETIME)"
        )
        await raw.execute(
            "INSERT INTO collections VALUES ('col_a', 'Col A', 'desc', 1, '2026-12-20T00:00:00Z')"
        )
        await raw.execute(
            "INSERT INTO chat_sessions VALUES "
            "('sess_1', 'col_a', 'vis_1', 'My chat', '2026-12-20T00:00:00Z')"
        )
        await raw.execute(
            "INSERT INTO chat_messages VALUES "
            "('msg_1', 'sess_1', 'assistant', 'Hi', 'CLOUD_API', '[]', '[]', 0, 5, "
            "'2026-12-20T00:00:00Z')"
        )
        await raw.commit()

    repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await repo.init_schema()
    # Idempotency check: second init_schema must be safe and preserve all rows
    await repo.init_schema()

    msgs = await repo.list_session_messages("sess_1", visitor_id="vis_1")
    assert len(msgs) == 1
    assert msgs[0].response_provenance == "legacy_unknown"

    # Deleting collection must SET NULL on chat_sessions, NOT wipe unrelated chat history!
    await repo.delete_collection("col_a")
    sess = await repo.get_session("sess_1", visitor_id="vis_1")
    assert sess.collection_id is None
    msgs_after = await repo.list_session_messages("sess_1", visitor_id="vis_1")
    assert len(msgs_after) == 1
    await repo.close()


# 3. Empty-KB session persistence + lazy hydration
@pytest.mark.asyncio
async def test_empty_kb_persists_social_session_without_collection(tmp_path: Path) -> None:
    db_path = tmp_path / "empty_kb_v330.db"
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await repo.init_schema()
    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="123456",
        studio_session_secret="secret-for-v330-pr2-tests-0123456789",
        default_inference_mode="CLOUD_API",
        server_local_llm_enabled=False,
    )
    app = create_app(
        settings,
        sqlite_repo=repo,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=FakeRerankerProvider(),
        llm_providers={"CLOUD_API": FakeLLMProvider()},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "Salam perkenalan"},
            )
            assert resp.status_code == 200
            vtok = resp.headers["X-Visitor-Token"]
            sessions = (
                await client.get("/api/v1/sessions", headers={"X-Visitor-Token": vtok})
            ).json()
            assert len(sessions) == 1
            assert sessions[0]["collection_id"] is None
            msgs = (
                await client.get(
                    f"/api/v1/sessions/{sessions[0]['session_id']}/messages",
                    headers={"X-Visitor-Token": vtok},
                )
            ).json()
            assert len(msgs) == 2
            assert msgs[1]["response_provenance"] == "social"


# 4. SQLite FTS5 lifecycle, scoping, sanitization, and fallback
def test_fts5_query_sanitization() -> None:
    assert sanitize_fts_query("") == ""
    assert sanitize_fts_query("??? !!!") == ""
    q = sanitize_fts_query('overtime "rate" OR DROP TABLE; Tier-1*')
    assert "DROP" not in q or '"drop"' in q
    assert '"overtime"' in q
    assert '"tier"' in q


@pytest.mark.asyncio
async def test_fts5_workspace_relevance_lifecycle_and_fallback(tmp_path: Path) -> None:
    db_path = tmp_path / "fts5_test.db"
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await repo.init_schema()
    assert repo.fts5_enabled is True

    await repo.create_collection(
        CollectionCreate(id="hr_col", name="HR", description="HR policies", is_seeded=True)
    )
    await repo.create_collection(
        CollectionCreate(id="sec_col", name="Security", description="Restricted", is_seeded=True)
    )
    d1 = await repo.create_document(
        DocumentCreate(
            doc_id="doc_dress",
            collection_id="hr_col",
            filename="office_dress_code_policy.md",
            doc_type="md",
            language="en",
            content_hash="h_dress",
        )
    )
    d2 = await repo.create_document(
        DocumentCreate(
            doc_id="doc_secret",
            collection_id="sec_col",
            filename="zero_trust_vault_runbook.md",
            doc_type="md",
            language="en",
            content_hash="h_secret",
        )
    )
    await repo.upsert_parent_chunks(
        [
            ParentChunkRecord(
                parent_id="p_dress_1",
                doc_id=d1.doc_id,
                collection_id="hr_col",
                filename=d1.filename,
                page_number=1,
                section_header="Smart Casual Dress Code",
                breadcrumb="Dress Code | Page 1",
                content="Employees should wear smart casual attire from Monday to Thursday.",
                token_count=12,
            ),
            ParentChunkRecord(
                parent_id="p_sec_1",
                doc_id=d2.doc_id,
                collection_id="sec_col",
                filename=d2.filename,
                page_number=1,
                section_header="Hardware Security Module",
                breadcrumb="Vault | Page 1",
                content="Zero trust vault rotation occurs every 90 days.",
                token_count=10,
            ),
        ]
    )
    await repo.update_document_status(d1.doc_id, DocumentStatus.READY, page_count=1, chunk_count=1)
    await repo.update_document_status(d2.doc_id, DocumentStatus.READY, page_count=1, chunk_count=1)

    # Scoped FTS5 hit respects allowed_collection_ids
    res_hr = await repo.probe_workspace_relevance(
        query="zero trust vault", allowed_collection_ids=["hr_col"]
    )
    assert res_hr.backend == "fts5"
    assert res_hr.hits == []

    res_dress = await repo.probe_workspace_relevance(
        query="dress code attire", allowed_collection_ids=["hr_col"]
    )
    assert res_dress.backend == "fts5"
    assert len(res_dress.hits) == 1
    assert res_dress.hits[0].doc_id == "doc_dress"

    # Deletion cleans up FTS5
    await repo.delete_document("hr_col", "doc_dress")
    res_after_del = await repo.probe_workspace_relevance(
        query="dress code attire", allowed_collection_ids=["hr_col"]
    )
    assert res_after_del.hits == []

    # Backfill & LIKE fallback when FTS5 unavailable
    rebuilt = await repo.backfill_workspace_fts()
    assert rebuilt == 1
    repo.fts5_enabled = False
    res_fb = await repo.probe_workspace_relevance(
        query="vault runbook", allowed_collection_ids=["sec_col"]
    )
    assert res_fb.backend == "like_fallback"
    assert len(res_fb.hits) == 1
    await repo.close()


# 5. Adaptive reasoning + DeepSeek reasoning_content continuation + max_tokens + truncation
def test_deepseek_reasoning_policy_and_serialization() -> None:
    assert build_deepseek_reasoning_params(
        mode="disabled", effort="none", has_tools=True, has_tool_history=True
    ) == {"thinking": {"type": "disabled"}}
    assert build_deepseek_reasoning_params(
        mode="enabled",
        effort="high",
        has_tools=True,
        has_tool_history=True,
        prior_plain_assistant_missing_reasoning=False,
    ) == {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}
    # Old persisted assistant message without reasoning_content -> safe disabled boundary
    assert build_deepseek_reasoning_params(
        mode="enabled",
        effort="high",
        has_tools=True,
        has_tool_history=True,
        prior_plain_assistant_missing_reasoning=True,
    ) == {"thinking": {"type": "disabled"}}

    msgs = [
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="assistant", content="hello", reasoning_content="thought-1"),
        ChatMessage(
            role="assistant",
            content="",
            tool_calls=[ToolCallChunk(id="tc1", name="list_kb_documents", arguments_json="{}")],
            reasoning_content="thought-2",
        ),
        ChatMessage(role="tool", tool_call_id="tc1", name="list_kb_documents", content="{}"),
    ]
    ds_serialized = _serialize_openai_messages(msgs, include_reasoning_content=True)
    assert ds_serialized[1]["reasoning_content"] == "thought-1"
    assert ds_serialized[2]["reasoning_content"] == "thought-2"

    generic_serialized = _serialize_openai_messages(msgs, include_reasoning_content=False)
    assert "reasoning_content" not in generic_serialized[1]
    assert "reasoning_content" not in generic_serialized[2]


@pytest.mark.asyncio
async def test_deepseek_stream_passes_max_tokens_and_flags_length_truncation() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return _sse_response(
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"reasoning_content": "secret thought", "content": "Partial"},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 16},
                },
                "[DONE]",
            ]
        )

    async with httpx.AsyncClient(
        base_url="https://api.deepseek.com", transport=httpx.MockTransport(handler)
    ) as client:
        ds = CloudDeepSeekLLMAdapter(client=client, api_key="sk-test", model="deepseek-flash")
        chunks = [
            c
            async for c in ds.stream_answer(
                [ChatMessage(role="user", content="Compare")],
                reasoning_mode="enabled",
                reasoning_effort="high",
                max_output_tokens=256,
            )
        ]
        assert captured[0]["max_tokens"] == 256
        assert captured[0]["thinking"] == {"type": "enabled"}
        assert captured[0]["reasoning_effort"] == "high"
        final = next(c for c in chunks if c.is_final)
        assert final.finish_reason == "length"
        assert final.truncated is True

    # Generic OpenAI-compatible host must NOT receive DeepSeek thinking / reasoning_effort fields
    generic_captured: list[dict[str, Any]] = []

    def generic_handler(request: httpx.Request) -> httpx.Response:
        generic_captured.append(json.loads(request.content.decode("utf-8")))
        return _sse_response(
            [
                {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
                "[DONE]",
            ]
        )

    async with httpx.AsyncClient(
        base_url="https://api.openai.com/v1", transport=httpx.MockTransport(generic_handler)
    ) as client:
        oa = OpenAICompatibleLLMAdapter(
            client=client, api_key="sk-test", model="gpt-4o-mini", provider_id="openai"
        )
        _ = [
            c
            async for c in oa.stream_answer(
                [ChatMessage(role="user", content="hi")],
                reasoning_mode="enabled",
                reasoning_effort="high",
                max_output_tokens=128,
            )
        ]
        assert "thinking" not in generic_captured[0]
        assert "reasoning_effort" not in generic_captured[0]
        assert generic_captured[0]["max_tokens"] == 128


@pytest.mark.asyncio
async def test_agentic_runner_appends_truncation_notice_without_leaking_reasoning(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "trunc_agentic.db"
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await repo.init_schema()
    await repo.create_collection(
        CollectionCreate(id="col_a", name="Col A", description="desc", is_seeded=True)
    )

    class TruncatingLLM:
        async def ping(self) -> bool:
            return True

        async def generate_structured(self, messages: Any, schema: Any) -> Any:
            raise NotImplementedError

        async def stream_answer(self, messages: Any, **kwargs: Any):
            yield StreamChunk(delta="Partial answer", reasoning_content="PRIVATE_COT")
            yield StreamChunk(
                delta="",
                is_final=True,
                prompt_tokens=10,
                completion_tokens=16,
                finish_reason="length",
                truncated=True,
            )

    runner = AgenticToolRunner(
        sqlite_repo=repo,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=FakeRerankerProvider(),
        llm_provider=TruncatingLLM(),
        max_steps=2,
    )
    from app.providers.embeddings import ScoredParent

    grounded_parent = ScoredParent(
        parent=ParentChunkRecord(
            parent_id="p_trunc_1",
            doc_id="doc_trunc",
            collection_id="col_a",
            filename="policy.md",
            page_number=1,
            section_header="Rule",
            breadcrumb="Policy | Page 1",
            content="Sample verified policy content.",
            token_count=6,
        ),
        score=0.9,
    )
    events = [
        ev
        async for ev in runner.astream_run(
            question="Explain policy",
            collection_id="col_a",
            requested_scope="col_a",
            prior_grounded_parents=[grounded_parent],
        )
    ]
    raw_dump = json.dumps([ev.model_dump() for ev in events])
    assert "PRIVATE_COT" not in raw_dump
    done = next(ev for ev in events if ev.event_type == "done")
    assert "output token limit" in done.answer.lower()
    await repo.close()


# 6. Atomic projected spend reservation boundary & concurrency
@pytest.mark.asyncio
async def test_projected_spend_reservation_enforces_exact_cap_and_concurrency(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "spend_cap.db"
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await repo.init_schema()
    limiter = SQLiteRateLimiter(
        sqlite_repo=repo,
        hourly_limit=100,
        daily_limit=100,
        abuse_hourly_limit=100,
        global_daily_limit=100,
        global_daily_spend_cap_usd=0.0020,
    )
    # Seed 0.0010 USD already spent; next reservation of 0.0015 USD -> projected 0.0025 > 0.0020!
    await limiter.arecord_hosted_spend(0.0010)
    with pytest.raises(RateLimitExceededError):
        await limiter.aconsume("1.2.3.4", reserve_cost_usd=0.0015)

    # Exact fit reservation of 0.0010 USD -> projected 0.0020 == 0.0020 ALLOWED
    q = await limiter.aconsume("1.2.3.4", reserve_cost_usd=0.0010)
    assert q.reservation_id

    # Concurrency test: reset with cap 0.0030 and fire 5 concurrent 0.0015 requests -> max 2 ok
    db_path2 = tmp_path / "spend_conc.db"
    repo2 = SQLiteRepository(f"sqlite+aiosqlite:///{db_path2.as_posix()}")
    await repo2.init_schema()
    lim2 = SQLiteRateLimiter(
        sqlite_repo=repo2,
        hourly_limit=100,
        daily_limit=100,
        abuse_hourly_limit=100,
        global_daily_limit=100,
        global_daily_spend_cap_usd=0.0030,
    )

    async def _try_one(i: int) -> bool:
        try:
            await lim2.aconsume(f"10.0.0.{i}", reserve_cost_usd=0.0015)
            return True
        except RateLimitExceededError:
            return False

    results = await asyncio.gather(*[_try_one(i) for i in range(5)])
    assert sum(results) == 2
    assert await lim2.ainspect_global_daily_spend_usd() <= 0.0030 + 1e-9
    await repo.close()
    await repo2.close()
