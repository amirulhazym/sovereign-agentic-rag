"""Step 4 TDD tests: pending clarification state, OPR T04-T06, contact T10, provenance T15."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agents.conversation_router import decide_conversation_action
from app.agents.routing.clarification_state import (
    PendingClarificationRecord,
    lookup_reviewed_acronym,
)
from app.core.config import Settings
from app.main import create_app
from app.providers.base import FakeLLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository, VectorChunkUpsert
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    ChildChunkRecord,
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        name, data = "", ""
        for ln in block.splitlines():
            if ln.startswith("event:"):
                name = ln.removeprefix("event:").strip()
            elif ln.startswith("data:"):
                data = ln.removeprefix("data:").strip()
        if name and data:
            events.append((name, json.loads(data)))
    return events


def test_reviewed_acronym_glossary_and_t06_opr_vs_document_routing() -> None:
    entry = lookup_reviewed_acronym("OPR")
    assert entry is not None
    assert "Overnight Policy Rate" in entry.expansion

    # T06a: External current BNM OPR rate -> NOT KB retrieval (kadar alone must not force KB!)
    dec_ext = decide_conversation_action("berapa kadar OPR terkini Bank Negara Malaysia?")
    assert dec_ext.needs_evidence is False
    assert dec_ext.reason_code == "external_current_info_limit"
    assert dec_ext.semantic_topic == "OPR"

    # T06b: Explicit workspace document question -> KB retrieval!
    dec_doc = decide_conversation_action("Dalam dokumen kita ada sebut OPR tak?")
    assert dec_doc.action == "retrieve"
    assert dec_doc.needs_evidence is True

    # T10: External contact request -> safe clarification/limit without inventing contacts
    dec_contact = decide_conversation_action("Nombor HR Rytbank.")
    assert dec_contact.needs_evidence is False
    assert dec_contact.reason_code == "external_contact_not_available"


@pytest.mark.asyncio
async def test_pending_clarification_persistence_version_guard_and_clearing(
    tmp_path: Path,
) -> None:
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'step4_clarify.db'}")
    await repo.init_schema()

    rec = PendingClarificationRecord(
        workspace_id="default",
        visitor_id="vis_1",
        session_id="sess_1",
        topic="OPR",
        missing_detail="Whether asking for live BNM rate or workspace document mention",
        origin_message_id="msg_1",
        attempts=1,
        language="ms",
        turn_version=1,
        collection_scope="auto",
        expires_at_epoch=9_999_999_999.0,
    )
    saved = await repo.upsert_pending_clarification(rec)
    assert saved.turn_version == 1
    assert saved.attempts == 1

    loaded = await repo.get_pending_clarification(
        workspace_id="default",
        visitor_id="vis_1",
        session_id="sess_1",
        now_epoch=1_000_000.0,
    )
    assert loaded is not None
    assert loaded.topic == "OPR"

    # Stale turn_version rejected cleanly (optimistic concurrency protection)
    stale_ok = await repo.upsert_pending_clarification(
        saved.model_copy(update={"attempts": 2, "turn_version": 2}),
        expected_turn_version=0,
    )
    assert stale_ok is None

    # Visitor isolation: foreign visitor cannot read vis_1's pending clarification
    foreign = await repo.get_pending_clarification(
        workspace_id="default",
        visitor_id="vis_other",
        session_id="sess_1",
        now_epoch=1_000_000.0,
    )
    assert foreign is None

    # Expired clarification returns None
    expired = await repo.get_pending_clarification(
        workspace_id="default",
        visitor_id="vis_1",
        session_id="sess_1",
        now_epoch=10_000_000_000.0,
    )
    assert expired is None

    await repo.clear_pending_clarification(
        workspace_id="default", visitor_id="vis_1", session_id="sess_1"
    )
    after_clear = await repo.get_pending_clarification(
        workspace_id="default",
        visitor_id="vis_1",
        session_id="sess_1",
        now_epoch=1_000_000.0,
    )
    assert after_clear is None
    await repo.close()


def test_t04_t05_opr_followup_advances_without_repeating_generic_clarification(
    tmp_path: Path,
) -> None:
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'step4_opr.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=True,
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
        asyncio.run(
            app.state.sqlite_repo.create_collection(
                CollectionCreate(id="hr_docs", name="HR Policies", description="HR")
            )
        )
        # T04: First OPR turn greets, acknowledges OPR, explains live rate limit (no invented rate!)
        r1 = client.post(
            "/api/v1/chat/stream",
            json={"collection_id": "auto", "question": "hai boleh bagitau pasal opr semasa tak?"},
        )
        assert r1.status_code == 200
        vtok = r1.headers["X-Visitor-Token"]
        ev1 = _parse_sse(r1.text)
        txt1 = "".join(p["delta"] for n, p in ev1 if n == "token")
        done1 = next(p for n, p in ev1 if n == "done")
        sid = done1["session_id"]
        assert "opr" in txt1.lower()
        assert "3.00%" not in txt1 and "2.75%" not in txt1  # Never invents live OPR rate

        # T05: Immediate follow-up uses pending OPR topic & does NOT repeat generic clarification!
        r2 = client.post(
            "/api/v1/chat/stream",
            headers={"X-Visitor-Token": vtok},
            json={
                "collection_id": "auto",
                "session_id": sid,
                "question": "berkenaan dengan opr. tahu kan opr?",
            },
        )
        assert r2.status_code == 200
        ev2 = _parse_sse(r2.text)
        txt2 = "".join(p["delta"] for n, p in ev2 if n == "token")
        assert "overnight policy rate" in txt2.lower()
        assert "boleh jelaskan sedikit?" not in txt2.lower()
        assert txt2.strip() != txt1.strip()
        assert txt1.startswith("Hai!")
        assert len(txt1.split()) <= 30 and len(txt2.split()) <= 30
        assert "dokumen" not in txt2.lower()


def test_t15_provenance_resolves_across_intervening_thanks_but_not_after_oos(
    tmp_path: Path,
) -> None:
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider()

    class GroundedOTLLM(FakeLLMProvider):
        async def stream_answer(self, messages, **kwargs):
            from app.providers.base import StreamChunk

            yield StreamChunk(delta="Public holiday overtime is paid at 2.0x hourly rate [1].")
            yield StreamChunk(delta="", is_final=True, prompt_tokens=100, completion_tokens=20)

    class HighScoreReranker(FakeRerankerProvider):
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            from app.providers.embeddings import ScoredParent

            return [ScoredParent(parent=p, score=0.92) for p in parents[:top_k]]

    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'step4_prov.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=True,
        semantic_routing_mode="deterministic",
    )
    app = create_app(
        settings=settings,
        vector_repo=vec,
        embedding_provider=emb,
        reranker_provider=HighScoreReranker(),
        llm_providers={"CLOUD_API": GroundedOTLLM()},
    )
    with TestClient(app) as client:
        async def _seed() -> None:
            repo = app.state.sqlite_repo
            await repo.create_collection(
                CollectionCreate(
                    id="malaysian_enterprise_policy",
                    name="HR & Enterprise Policies",
                    description="HR policies",
                )
            )
            await repo.create_document(
                DocumentCreate(
                    doc_id="doc_hr",
                    collection_id="malaysian_enterprise_policy",
                    filename="hr_employment_and_overtime_policy_my.md",
                    doc_type="md",
                    language="en",
                    content_hash="hash_hr_1",
                )
            )
            parent = ParentChunkRecord(
                parent_id="p_hr_1",
                doc_id="doc_hr",
                collection_id="malaysian_enterprise_policy",
                filename="hr_employment_and_overtime_policy_my.md",
                page_number=2,
                section_header="Public Holiday Overtime",
                breadcrumb="HR Policy | Public Holiday Overtime",
                content="Employees working on a public holiday are paid 2.0x the hourly rate.",
                token_count=14,
            )
            await repo.upsert_parent_chunks([parent])
            await repo.update_document_status(
                "doc_hr", DocumentStatus.READY, page_count=2, chunk_count=1
            )
            child = ChildChunkRecord(
                child_id="c_hr_1",
                parent_id="p_hr_1",
                doc_id="doc_hr",
                collection_id="malaysian_enterprise_policy",
                filename="hr_employment_and_overtime_policy_my.md",
                page_number=2,
                language="en",
                doc_type="md",
                breadcrumb="HR Policy | Public Holiday Overtime",
                content=parent.content,
            )
            dvec = (await emb.embed_dense([child.content]))[0]
            svec = (await emb.embed_sparse([child.content]))[0]
            await vec.upsert_chunks(
                [VectorChunkUpsert(chunk=child, dense_vector=dvec, sparse_vector=svec)]
            )

        asyncio.run(_seed())

        # Turn 1: Grounded OT answer
        r1 = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "malaysian_enterprise_policy",
                "question": "What is our public holiday overtime rate?",
            },
        )
        assert r1.status_code == 200
        vtok = r1.headers["X-Visitor-Token"]
        d1 = next(p for n, p in _parse_sse(r1.text) if n == "done")
        sid = d1["session_id"]

        # Turn 2: Intervening thank-you
        r2 = client.post(
            "/api/v1/chat/stream",
            headers={"X-Visitor-Token": vtok},
            json={
                "collection_id": "malaysian_enterprise_policy",
                "session_id": sid,
                "question": "Thanks!",
            },
        )
        assert r2.status_code == 200

        # Turn 3: "Where did you get that?" -> resolves the substantive OT source across thank-you!
        r3 = client.post(
            "/api/v1/chat/stream",
            headers={"X-Visitor-Token": vtok},
            json={
                "collection_id": "malaysian_enterprise_policy",
                "session_id": sid,
                "question": "Where did you get that?",
            },
        )
        assert r3.status_code == 200
        txt3 = "".join(p["delta"] for n, p in _parse_sse(r3.text) if n == "token")
        assert "hr_employment_and_overtime_policy_my.md" in txt3

        # Turn 4: Distinct unsupported task (out_of_scope)
        r4 = client.post(
            "/api/v1/chat/stream",
            headers={"X-Visitor-Token": vtok},
            json={
                "collection_id": "malaysian_enterprise_policy",
                "session_id": sid,
                "question": "What is the capital of Japan?",
            },
        )
        assert r4.status_code == 200

        # Turn 5: "Where did you get that?" right after OOS refusal -> MUST NOT silently cite HR!
        r5 = client.post(
            "/api/v1/chat/stream",
            headers={"X-Visitor-Token": vtok},
            json={
                "collection_id": "malaysian_enterprise_policy",
                "session_id": sid,
                "question": "Where did you get that?",
            },
        )
        assert r5.status_code == 200
        txt5 = "".join(p["delta"] for n, p in _parse_sse(r5.text) if n == "token")
        assert "hr_employment_and_overtime_policy_my.md" not in txt5


@pytest.mark.parametrize(
    "question",
    [
        "Does our HR policy document mention OPR?",
        "Does the HR policy mention OPR?",
        "Does our treasury risk manual mention OPR?",
        "Is OPR mentioned in the employee handbook?",
        "Polisi HR kita ada sebut OPR tak?",
        "Adakah dokumen polisi HR menyebut OPR?",
        "Does our finance policy mention the current interest rate?",
    ],
)
def test_document_lookup_over_external_topic(question: str) -> None:
    decision = decide_conversation_action(question, scope="finance")
    assert decision.action == "retrieve" and decision.needs_evidence
    assert decision.scope == "finance" and decision.factual_subquery == question


@pytest.mark.parametrize(
    "question",
    [
        "What is the current OPR?",
        "Berapa OPR semasa?",
        "What is the overnight policy rate today?",
        "What is our overnight policy rate today?",
        "Does our HR team know the latest OPR?",
    ],
)
def test_live_topic_stays_direct(question: str) -> None:
    decision = decide_conversation_action(question)
    assert decision.reason_code == "external_current_info_limit"
    assert not decision.needs_evidence
