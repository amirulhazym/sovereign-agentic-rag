"""Unit tests for v3.4.1 claim-to-evidence support validation and historical provenance safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agents.claim_support import verify_claim_citation_support
from app.agents.evidence_registry import EvidenceRegistry
from app.agents.validators import validate_and_normalize_citations
from app.providers.embeddings import FakeEmbeddingProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.chat import ChatStreamRequest
from app.schemas.workspace import (
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)
from app.services.chat_service import ChatService


def _parent(
    doc_id: str, page: int, content: str, *, col: str = "ops", pid: str | None = None
) -> ParentChunkRecord:
    return ParentChunkRecord(
        parent_id=pid or f"{doc_id}_p{page}",
        doc_id=doc_id,
        collection_id=col,
        filename=f"{doc_id}.md",
        page_number=page,
        section_header=f"Section p{page}",
        breadcrumb=f"{doc_id}.md > p{page}",
        content=content,
        token_count=30,
    )


def test_bilingual_normalized_equivalents_are_supported() -> None:
    p_mult = _parent(
        "policy_a", 2, "Holiday shift compensation is 2.0x hourly rate under Clause 4.2."
    )
    assert (
        verify_claim_citation_support("Compensation is two times hourly rate.", p_mult).supported
        is True
    )
    assert (
        verify_claim_citation_support("Bayaran ialah dua kali ganda kadar sejam.", p_mult).supported
        is True
    )

    p_dur = _parent(
        "sla_b",
        1,
        "Incident notification must occur within 72 hours and failover within 15 minutes.",
    )
    assert (
        verify_claim_citation_support("Notification must happen within 3 days.", p_dur).supported
        is True
    )
    assert (
        verify_claim_citation_support(
            "Notifikasi mesti dibuat dalam tempoh tiga hari.", p_dur
        ).supported
        is True
    )
    assert (
        verify_claim_citation_support("Pemulihan mesti selesai dalam suku jam.", p_dur).supported
        is True
    )


def test_coincidental_numeric_match_with_different_units_rejected() -> None:
    p_time = _parent(
        "runbook_x", 1, "Failover recovery target is 60 minutes with 2.0 GB log buffer."
    )
    res_unit = verify_claim_citation_support("Leave approval requires 60 days notice.", p_time)
    assert res_unit.supported is False
    assert res_unit.reason == "unsupported_structured_claim"

    res_mult = verify_claim_citation_support("Overtime multiplier is 2.0x hourly rate.", p_time)
    assert res_mult.supported is False
    assert res_mult.reason == "unsupported_structured_claim"


def test_inequality_and_negation_reversals_rejected() -> None:
    p_rto = _parent("dr_sop", 1, "Tier-1 RTO target must be <= 15 minutes.")
    assert verify_claim_citation_support("Tier-1 RTO is <= 15 minutes.", p_rto).supported is True
    res_ineq = verify_claim_citation_support("Tier-1 RTO must be >= 15 minutes.", p_rto)
    assert res_ineq.supported is False
    assert res_ineq.reason == "inequality_direction_mismatch"

    p_allow = _parent(
        "travel_sop", 1, "Employees are eligible for RM25 meal allowance after 9:00 PM."
    )
    res_neg = verify_claim_citation_support(
        "Employees are not eligible for RM25 meal allowance.", p_allow
    )
    assert res_neg.supported is False
    assert res_neg.reason == "negation_polarity_mismatch"


def test_unrelated_clause_id_rejected_even_if_number_coincides() -> None:
    p_clause = _parent("manual_z", 3, "Clause 4.2 specifies a 7 working days approval window.")
    res = verify_claim_citation_support(
        "Under Clause 9.9, approval takes 7 working days.", p_clause
    )
    assert res.supported is False
    assert res.reason == "clause_mismatch"


def test_valid_qualitative_paraphrase_with_low_lexical_overlap_is_not_rejected() -> None:
    p_qual = _parent(
        "ethics_guide", 1, "Staff must disclose outside board memberships to compliance leadership."
    )
    res = verify_claim_citation_support(
        "Workers need to report external directorships to governance.", p_qual
    )
    assert res.supported is True


def test_multi_claim_preserves_supported_claim_and_suppresses_unsupported_claim() -> None:
    p_z = _parent("zqx_manual", 1, "ZQX-900 thermal cutoff triggers at 85C.")
    p_a = _parent("alpha_guide", 1, "Zone A requires hard hats at all times.")
    reg = EvidenceRegistry(prefix="S")
    reg.register(p_z, 0.95)
    reg.register(p_a, 0.40)

    text = "The ZQX-900 cutoff triggers at 85C [S1]. Overtime pay is 2.0x hourly rate [S2]."
    cleaned, cites = validate_and_normalize_citations(
        text, reg.ranked_parents(), evidence_snapshot=reg.snapshot()
    )
    assert "[zqx_manual:p1]" in cleaned
    assert "[alpha_guide:p1]" not in cleaned
    assert [c.doc_id for c in cites] == ["zqx_manual"]


def test_evidence_registry_rejects_unauthorized_and_stale_revision() -> None:
    reg = EvidenceRegistry(
        prefix="S",
        allowed_collection_ids=["col_a"],
        ready_revisions={"doc_ready": "rev_v2"},
    )
    p_unauth = _parent("doc_secret", 1, "Secret", col="col_b")
    p_stale = _parent("doc_ready", 1, "Old content", col="col_a")
    p_valid = _parent("doc_ready", 1, "Current content", col="col_a", pid="doc_ready_p1_v2")

    assert reg.register(p_unauth, 0.9) is None
    assert reg.register(p_stale, 0.9, revision="rev_v1") is None
    assert reg.register(p_valid, 0.9, revision="rev_v2") == "S1"
    assert len(reg) == 1


@pytest.mark.asyncio
async def test_historical_unverified_agentic_provenance_reported_honestly(tmp_path: Path) -> None:
    """Section 7: Pre-v3.4.1 Agentic citations lacking citation_verified=True stay unverified."""
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{(tmp_path / 'hist.db').as_posix()}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider(dense_dim=16)
    try:
        await repo.create_collection(
            CollectionCreate(id="it_sops", name="IT SOPs", description="IT")
        )
        await repo.create_document(
            DocumentCreate(
                doc_id="disaster_recovery_failover_runbook",
                collection_id="it_sops",
                filename="disaster_recovery_failover_runbook.md",
                doc_type="md",
                content_hash="rev_current".ljust(64, "0"),
            )
        )
        await repo.update_document_status(
            "disaster_recovery_failover_runbook", DocumentStatus.READY, page_count=1, chunk_count=1
        )
        await repo.ensure_chat_session(
            session_id="sess_legacy", collection_id="it_sops", title="Legacy", visitor_id="vis_1"
        )
        await repo.append_chat_message(
            session_id="sess_legacy",
            role="user",
            content="Berapa kadar OT?",
            inference_mode="CLOUD_API",
        )
        # Legacy v3.4.0 Agentic row: lacks `citation_verified` and has Tool:* trace
        await repo.append_chat_message(
            session_id="sess_legacy",
            role="assistant",
            content="Kadar OT ialah 2.0x [disaster_recovery_failover_runbook:p1].",
            inference_mode="CLOUD_API",
            citations=[
                {
                    "doc_id": "disaster_recovery_failover_runbook",
                    "filename": "disaster_recovery_failover_runbook.md",
                    "page": 1,
                }
            ],
            agent_trace=[{"node": "Tool:hybrid_search", "status": "completed"}],
            response_provenance="workspace_grounded",
        )

        svc = ChatService(
            sqlite_repo=repo,
            vector_repo=vec,
            embedding_provider=emb,
            reranker_provider=None,  # type: ignore[arg-type]
            llm_providers={},
            semantic_routing_mode="deterministic",
        )
        req = ChatStreamRequest(
            collection_id="auto",
            session_id="sess_legacy",
            question="Where did you get that?",
            rag_mode="fast",
        )
        prep = await svc.prepare_turn(req, visitor_id="vis_1", persist_user_message=True)
        tokens: list[str] = []
        async for frame in svc.stream_events(
            request=req,
            collection=prep.collection,
            session_id=prep.session_id,
            chat_history=prep.chat_history,
            mode=prep.mode,
            prior_ctx=prep.prior_ctx,
            visitor_id="vis_1",
            decision=prep.decision,
            policy=prep.policy,
        ):
            if frame.startswith("event: token\n"):
                tokens.append(json.loads(frame.split("data: ", 1)[1])["delta"])
        reply = "".join(tokens)
        assert "unverified historical record" in reply.lower()
        assert "disaster_recovery_failover_runbook.md" not in reply
    finally:
        await repo.close()


@pytest.mark.parametrize(("source", "claim"), [
    ("Holiday overtime is 2.0x. File within 7 days.",
     "Holiday overtime is 9.0x and file within 7 days."),
    ("Claim 5% within 7 days.", "Claim 9% within 7 days."),
    ("Pay $25 at 3 pm.", "Pay $50 at 3 pm."),
    ("Store 5 GB for 7 days.", "Store 5 GB/s for 7 days."),
    ("Check at 2 hours and 3 hours.", "Check at 2 hours and 4 hours."),
    ("Clause 4.2 permits AB-12.", "Clause 4.2 permits AB-13."),
    ("Pay RM50 on 2027-01-01.", "Pay RM50 on 2027-01-02."),
])
def test_partial_numeric_overlap_cannot_verify_claim(source: str, claim: str) -> None:
    p = _parent("policy", 2, source)
    assert not verify_claim_citation_support(claim, p).supported
    _, citations = validate_and_normalize_citations(claim + " [policy:p2]", [p])
    assert not citations


def test_complete_bilingual_numeric_match_and_separate_sources() -> None:
    p = _parent("pay", 2, "Pay 2.0x within 72 hours.")
    q = _parent("fee", 1, "Fee is 5%.")
    _, citations = validate_and_normalize_citations(
        "Bayar dua kali ganda dalam tiga hari [pay:p2]. Fi 5 peratus [fee:p1].", [p, q]
    )
    assert [c.doc_id for c in citations] == ["pay", "fee"]


@pytest.mark.parametrize(("positive", "negative"), [
    ("Staff are eligible for 2.0x overtime", "Staff are not eligible for 2.0x overtime"),
    ("Remote access is allowed", "Remote access is prohibited"),
    ("Approval is required", "Approval is optional"),
    ("Staf layak menerima RM25", "Staf tidak layak menerima RM25"),
    ("Akses jauh dibenarkan", "Akses jauh dilarang"),
    ("Staf boleh memohon cuti", "Staf tidak boleh memohon cuti"),
])
def test_local_polarity_both_directions(positive: str, negative: str) -> None:
    for correct, wrong in ((positive, negative), (negative, positive)):
        p = _parent("rules", 1, correct + ". Visitor parking is not allowed.")
        assert verify_claim_citation_support(correct, p).supported
        assert not verify_claim_citation_support(wrong, p).supported
        assert not validate_and_normalize_citations(wrong + " [rules:p1]", [p])[1]


def test_local_polarity_separates_subjects() -> None:
    p = _parent("rules", 1, "Staff are eligible for RM25 but visitors are not eligible for RM25.")
    for claim in ("Staff are eligible for RM25", "Visitors are not eligible for RM25"):
        assert verify_claim_citation_support(claim, p).supported
    for claim in ("Staff are not eligible for RM25", "Visitors are eligible for RM25"):
        assert not verify_claim_citation_support(claim, p).supported


@pytest.mark.parametrize(("source", "valid", "swapped"), [
    ("Notification within 72 hours and failover within 15 minutes.",
     "Failover within 15 minutes", "Failover within 72 hours"),
    ("Notification within 72 hours and failover within 15 minutes.",
     "Notifikasi dalam tiga hari", "Notifikasi dalam suku jam"),
    ("RPO 5 minutes, RTO 15 minutes.", "RTO 15 minit", "RTO 5 minit"),
    ("Minimum 5 kg and maximum 10 kg.", "Maksimum 10 kg", "Maksimum 5 kg"),
    ("Operating temperature 35°C. Storage temperature 55°C.",
     "Storage temperature 55°C", "Storage temperature 35°C"),
    ("Employees receive RM50 but contractors receive RM20.",
     "Pekerja menerima RM50", "Pekerja menerima RM20"),
    ("ZX-100: 35°C; ZX-200: 55°C.", "ZX-100: 35°C", "ZX-100: 55°C"),
    ("Alpha 20 GB and Beta 30 GB.", "Alpha 20 GB and Beta 30 GB",
     "Alpha 30 GB and Beta 20 GB"),
    ("Recovery 30 minutes, capacity 30 GB.", "Capacity 30 GB", "Capacity 30 minutes"),
])
def test_attribute_value_binding(source: str, valid: str, swapped: str) -> None:
    p = _parent("manual", 2, source)
    assert verify_claim_citation_support(valid, p).supported
    assert not verify_claim_citation_support(swapped, p).supported
    assert not validate_and_normalize_citations(swapped + " [manual:p2]", [p])[1]
