"""TDD regression suite verifying ChatGPT Review Round 2 findings F01-F11."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from app.agents.agentic_runner import AgenticToolRunner
from app.agents.conversation_router import (
    AccessibleCollectionSummary,
    RuntimeCapabilities,
    build_deterministic_reply,
    decide_conversation_action,
)
from app.agents.routing.scope import OUT_OF_SCOPE_TEMPLATE_EN, OUT_OF_SCOPE_TEMPLATE_MS
from app.core.config import Settings
from app.main import create_app
from app.providers.base import ChatMessage, StreamChunk, ToolCallChunk
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider, ScoredParent
from app.repositories.qdrant_repo import InMemoryVectorRepository, VectorChunkUpsert
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    ChildChunkRecord,
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)


def _caps() -> RuntimeCapabilities:
    return RuntimeCapabilities(
        app_version="3.3.0-rc1",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        can_upload_documents=False,
        can_manage_kb=False,
        studio_requires_auth=True,
        studio_authorized=False,
        server_local_configured=False,
        server_cloud_configured=True,
        default_inference_mode="CLOUD_API",
        accessible_collections=[
            AccessibleCollectionSummary(id="hr_col", name="HR Policies", document_count=1),
            AccessibleCollectionSummary(id="it_col", name="IT SOPs", document_count=1),
        ],
    )


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        name = ""
        data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data = line.removeprefix("data:").strip()
        if name and data:
            events.append((name, json.loads(data)))
    return events


class _FixedReranker(FakeRerankerProvider):
    async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
        return [ScoredParent(parent=p, score=0.92) for p in parents[:top_k]]


class _RecordingReasoningLLM:
    def __init__(
        self,
        *,
        tokens: list[str] | None = None,
        tool_calls_first: list[ToolCallChunk] | None = None,
        prompt_tokens: int = 100,
        completion_tokens: int = 25,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._tokens = list(tokens or ["Verified policy fact [1]."])
        self._tool_calls_first = tool_calls_first
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self._turn = 0

    async def ping(self) -> bool:
        return True

    async def generate_structured(self, messages: Any, schema: Any) -> Any:
        raise NotImplementedError

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        reasoning_mode: str | None = None,
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
    ):
        self.calls.append(
            {
                "messages": list(messages),
                "tools": tools,
                "reasoning_mode": reasoning_mode,
                "reasoning_effort": reasoning_effort,
                "max_output_tokens": max_output_tokens,
            }
        )
        self._turn += 1
        if self._tool_calls_first and self._turn == 1:
            yield StreamChunk(delta="", tool_calls=self._tool_calls_first)
            yield StreamChunk(
                delta="",
                is_final=True,
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens,
            )
            return
        for tok in self._tokens:
            yield StreamChunk(delta=tok)
        yield StreamChunk(
            delta="",
            is_final=True,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
        )


async def _seed_workspace(tmp_path: Path, name: str = "r2.db"):
    db_path = tmp_path / name
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider()
    await repo.create_collection(
        CollectionCreate(
            id="hr_col", name="HR Policies", description="Leave & dress", is_seeded=True
        )
    )
    await repo.create_collection(
        CollectionCreate(id="it_col", name="IT SOPs", description="DR & NVMe", is_seeded=True)
    )
    doc = await repo.create_document(
        DocumentCreate(
            doc_id="hr_uniform",
            collection_id="hr_col",
            filename="uniform_policy_2026.md",
            doc_type="md",
            language="en",
            content_hash=f"h_{name}",
        )
    )
    parent = ParentChunkRecord(
        parent_id="p_uni_1",
        doc_id=doc.doc_id,
        collection_id="hr_col",
        filename=doc.filename,
        page_number=2,
        section_header="Badge Lanyard Colors",
        breadcrumb="Uniform | Page 2",
        content="Permanent staff wear orange lanyards. Contractors wear blue lanyards.",
        token_count=14,
    )
    await repo.upsert_parent_chunks([parent])
    await repo.update_document_status(doc.doc_id, DocumentStatus.READY, page_count=2, chunk_count=1)
    dv = (await emb.embed_dense([parent.content]))[0]
    sv = (await emb.embed_sparse([parent.content]))[0]
    await vec.upsert_chunks(
        [
            VectorChunkUpsert(
                chunk=ChildChunkRecord(
                    child_id="c_uni_1",
                    parent_id=parent.parent_id,
                    doc_id=parent.doc_id,
                    collection_id=parent.collection_id,
                    filename=parent.filename,
                    page_number=2,
                    language="en",
                    doc_type="md",
                    breadcrumb=parent.breadcrumb,
                    content=parent.content,
                ),
                dense_vector=dv,
                sparse_vector=sv,
            )
        ]
    )
    return db_path, repo, vec, emb


# F01: exact ChatGPT review failing cases
@pytest.mark.parametrize(
    ("query", "expected_action"),
    [
        ("Salam perkenalan, aku Amirul", "social"),
        ("Aku Amirul, salam kenal", "social"),
        ("Aku Amirul. Saja nak cuba aplikasi ni sebenarnya.", "social"),
        ("Thanks for your help...", "social"),
        ("What is your name?", "identity"),
        ("Boleh terangkan fungsi Rara?", "product_help"),
        ("Hi Rara, I just found this app. How does it work?", "product_help"),
        (
            "Aku sebenarnya tengah nervous sebab ada interview AI engineer. "
            "Kau rasa macam mana aku nak explain projek RAG ni?",
            "out_of_scope",
        ),
        ("Tolong karangkan ucapan hari jadi untuk bos HR saya", "out_of_scope"),
        ("Boleh buatkan skrip Python untuk kira recovery time?", "out_of_scope"),
        ("What\u2019s the capital of Japan?", "out_of_scope"),
        ("What's the capital of Japan?", "out_of_scope"),
        ("Jepun punya ibu negara apa?", "out_of_scope"),
    ],
)
def test_f01_all_review_cases_routed_accurately(query: str, expected_action: str) -> None:
    d = decide_conversation_action(query)
    assert d.action == expected_action, f"{query!r} -> {d}"
    assert d.needs_evidence is False
    reply = build_deterministic_reply(d, _caps())
    assert reply.strip()
    if expected_action == "out_of_scope":
        assert reply in {OUT_OF_SCOPE_TEMPLATE_EN, OUT_OF_SCOPE_TEMPLATE_MS}


def test_f01_provenance_query_after_grounded_turn() -> None:
    hist = [
        ChatMessage(role="user", content="What lanyard color do staff wear?"),
        ChatMessage(
            role="assistant",
            content="Permanent staff wear orange lanyards [hr_uniform:p2].",
        ),
    ]
    d = decide_conversation_action(
        "Where did you get that?", chat_history=hist, has_prior_grounded_answer=True
    )
    assert d.action == "provenance"
    assert d.needs_evidence is False


# F10: context-aware social replies avoid repetitive doc advertising
def test_f10_subsequent_gratitude_is_brief_without_doc_pitch() -> None:
    hist = [
        ChatMessage(role="user", content="What lanyard color?"),
        ChatMessage(role="assistant", content="Orange [hr_uniform:p2]."),
    ]
    d = decide_conversation_action(
        "Thanks!", chat_history=hist, has_prior_grounded_answer=True
    )
    reply = build_deterministic_reply(d, _caps())
    assert "document" not in reply.lower()
    assert "happy to help" in reply.lower()


# F02, F03, F08, F09, F04 integrated HTTP test
@pytest.mark.asyncio
async def test_f02_f03_f04_f08_f09_integrated_http_flow(tmp_path: Path) -> None:
    db_path, repo, vec, emb = await _seed_workspace(tmp_path, "f02_09.db")
    llm = _RecordingReasoningLLM(tokens=["Permanent staff wear orange lanyards [1]."])
    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="123456",
        studio_session_secret="secret-for-v330-r2-tests-0123456789",
        default_inference_mode="CLOUD_API",
        server_local_llm_enabled=False,
    )
    app = create_app(
        settings,
        sqlite_repo=repo,
        vector_repo=vec,
        embedding_provider=emb,
        reranker_provider=_FixedReranker(),
        llm_providers={"CLOUD_API": llm},
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # F12: candidate version identity check
            caps = (await client.get("/api/v1/capabilities")).json()
            assert caps["app_version"] == "3.3.0-rc1"

            # F09: Fresh auto-scope social session MUST keep collection_id=NULL (not all_cols[0]!)
            r_soc = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "Salam perkenalan, aku Amirul"},
            )
            assert r_soc.status_code == 200
            vtok = r_soc.headers["X-Visitor-Token"]
            d_soc = next(p for n, p in _parse_sse(r_soc.text) if n == "done")
            assert d_soc["conversation_action"] == "social"
            assert d_soc["telemetry"]["workspace_probe_ms"] is None
            sessions = (
                await client.get("/api/v1/sessions", headers={"X-Visitor-Token": vtok})
            ).json()
            assert sessions[0]["collection_id"] is None

            # F02: Unknown gibberish does NOT unconditionally enter RAG; FTS5 probe runs & clarifies
            r_unk = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "blorb zintrax quux?"},
            )
            d_unk = next(p for n, p in _parse_sse(r_unk.text) if n == "done")
            assert d_unk["conversation_action"] == "clarify"
            assert d_unk["telemetry"]["reason_code"] == "uncertain_scope_clarification"
            assert d_unk["telemetry"]["workspace_probe_ms"] is not None
            assert len(llm.calls) == 0

            # F03: Unfamiliar workspace term ("lanyards") IS discovered via FTS5 runtime probe!
            r_fts = await client.post(
                "/api/v1/chat/stream",
                json={"collection_id": "auto", "question": "orange lanyards"},
            )
            d_fts = next(p for n, p in _parse_sse(r_fts.text) if n == "done")
            assert d_fts["telemetry"]["workspace_probe_ms"] is not None
            assert d_fts["telemetry"]["reason_code"] == "fts5_workspace_match"
            # F04: Fast RAG actually propagated reasoning_mode, reasoning_effort, max_output_tokens!
            assert len(llm.calls) == 1
            assert llm.calls[0]["reasoning_mode"] == "disabled"
            assert llm.calls[0]["max_output_tokens"] == 768
            sid = d_fts["session_id"]
            vtok2 = r_fts.headers["X-Visitor-Token"]

            # F01 provenance end-to-end: answers from persisted citations with 0 LLM calls
            r_prov = await client.post(
                "/api/v1/chat/stream",
                headers={"X-Visitor-Token": vtok2},
                json={
                    "collection_id": "auto",
                    "session_id": sid,
                    "question": "Where did you get that?",
                },
            )
            ev_prov = _parse_sse(r_prov.text)
            txt_prov = "".join(p["delta"] for n, p in ev_prov if n == "token")
            assert "uniform_policy_2026.md" in txt_prov
            assert len(llm.calls) == 1

            # F08: Persisted chat messages include typed `segments`
            msgs = (
                await client.get(
                    f"/api/v1/sessions/{sid}/messages", headers={"X-Visitor-Token": vtok2}
                )
            ).json()
            asst_grounded = next(m for m in msgs if m["role"] == "assistant" and m["citations"])
            assert asst_grounded["segments"]
            assert asst_grounded["segments"][0]["type"] == "verified_claim"
            assert asst_grounded["segments"][0]["citations"]


# F05: Clean provider execution boundary preserves thinking-enabled mode after legacy greeting
@pytest.mark.asyncio
async def test_f05_agentic_keeps_thinking_enabled_after_plain_history(tmp_path: Path) -> None:
    _, repo, vec, emb = await _seed_workspace(tmp_path, "f05.db")
    llm = _RecordingReasoningLLM(tokens=["Not supported."])
    runner = AgenticToolRunner(
        sqlite_repo=repo,
        vector_repo=vec,
        embedding_provider=emb,
        reranker_provider=_FixedReranker(),
        llm_provider=llm,
        max_steps=2,
    )
    events = [
        ev
        async for ev in runner.astream_run(
            question="Compare orange vs blue lanyards",
            collection_id="hr_col",
            requested_scope="hr_col",
            chat_history=[
                ChatMessage(role="user", content="Hi"),
                ChatMessage(role="assistant", content="Hi! I'm Rara."),
            ],
            reasoning_mode="enabled",
            reasoning_effort="high",
            max_output_tokens=512,
        )
    ]
    # Outbound messages MUST NOT contain raw assistant turn lacking reasoning_content
    sent_msgs = llm.calls[0]["messages"]
    assert not any(m.role == "assistant" and m.reasoning_content is None for m in sent_msgs)
    assert llm.calls[0]["reasoning_mode"] == "enabled"
    assert llm.calls[0]["reasoning_effort"] == "high"
    # F07: Because ZERO tool evidence was gathered, runner MUST refuse instead of emitting
    # unsupported non-empty claims as verified!
    done = next(ev for ev in events if ev.event_type == "done")
    assert done.refusal_triggered is True
    assert done.citations == []
    assert done.effective_reasoning_mode == "enabled"
    await repo.close()


# F11: Total token budget exhaustion skips extra final synthesis call
@pytest.mark.asyncio
async def test_f11_budget_exhaustion_skips_extra_synthesis(tmp_path: Path) -> None:
    _, repo, vec, emb = await _seed_workspace(tmp_path, "f11.db")
    llm = _RecordingReasoningLLM(
        tool_calls_first=[ToolCallChunk(id="tc1", name="list_kb_documents", arguments_json="{}")],
        prompt_tokens=9000,
        completion_tokens=9000,
    )
    runner = AgenticToolRunner(
        sqlite_repo=repo,
        vector_repo=vec,
        embedding_provider=emb,
        reranker_provider=_FixedReranker(),
        llm_provider=llm,
        max_steps=3,
    )
    events = [
        ev
        async for ev in runner.astream_run(
            question="Find lanyard rules",
            collection_id="hr_col",
            requested_scope="hr_col",
            # Realistic budget allowing step-1 serialized prompt + tool schemas (R4 F04);
            # step 1 returns 18,000 tokens so subsequent calls/synthesis are skipped.
            total_token_budget=2200,
        )
    ]
    # Only 1 LLM call occurred; extra final synthesis was SKIPPED once budget was exceeded!
    assert len(llm.calls) == 1
    done = next(ev for ev in events if ev.event_type == "done")
    assert done.provider_call_count == 1
    assert "budget" in done.answer.lower() or done.refusal_triggered is True
    await repo.close()
