"""Section 7 & Section 10 P0 regressions: conversational UX, phrase families, & PDPA discovery.

Verifies all 11 historical owner-reported UX failures plus counterexamples and ensures
workspace discovery never suggests PDPA starters when no PDPA document is READY.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from app.agents.conversation_router import decide_conversation_action
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import CollectionCreate, DocumentCreate, DocumentStatus
from app.services.discovery import build_workspace_discovery


def test_section7_all_11_ux_regressions_and_counterexamples() -> None:
    # 1. Salam perkenalan -> social introduction (no retrieval)
    d1 = decide_conversation_action("Salam perkenalan", chat_history=[])
    assert d1.action == "social" and d1.needs_evidence is False

    # 2. Informal BM intro -> identity (no unnecessary clarification)
    d2 = decide_conversation_action("hai. introduce sikit pasal kau", chat_history=[])
    assert d2.action == "identity" and d2.needs_evidence is False

    # 3. Product help -> capability response (no retrieval)
    d3 = decide_conversation_action("What can you help me with?", chat_history=[])
    assert d3.action == "product_help" and d3.needs_evidence is False

    # 4. Live OPR request with greeting -> external_current_info_limit + greeting acknowledged
    d4 = decide_conversation_action("hai boleh bagitau pasal opr semasa tak?", chat_history=[])
    assert d4.action == "clarify"
    assert d4.reason_code == "external_current_info_limit"
    assert d4.greeting_prefix_stripped is True

    # 5. OPR follow-up -> external_current_info_limit (recognizes OPR topic)
    d5 = decide_conversation_action("berkenaan dengan opr. tahu kan opr?", chat_history=[])
    assert d5.action == "clarify"
    assert d5.reason_code == "external_current_info_limit"

    # 6. Greeting + BM/EN overtime policy -> retrieve + greeting acknowledged once
    d6 = decide_conversation_action(
        "hai boleh cerita sikit pasal overtime public holiday?", chat_history=[]
    )
    assert d6.action == "retrieve"
    assert d6.language in ("ms", "mixed")
    assert d6.greeting_prefix_stripped is True

    # 7. Provenance -> provenance_lookup when prior grounded answer exists
    d7 = decide_conversation_action(
        "Where did you get that?", chat_history=[], has_prior_grounded_answer=True
    )
    assert d7.action == "provenance" and d7.needs_evidence is False

    # 8. Natural BM document discovery -> workspace_metadata (no full RAG retrieval)
    for phrase in (
        "Dokumen apa je yang kau simpan dalam sistem ni?",
        "Fail apa saja yang ada dalam sistem?",
        "Dokumen apa yang tersedia sekarang?",
    ):
        d8 = decide_conversation_action(phrase, chat_history=[])
        assert d8.action == "workspace_metadata", (phrase, d8.action, d8.reason_code)
        assert d8.needs_evidence is False

    # 9. Coding request with HR domain noun -> deterministic out_of_scope (NOT retrieve)
    for phrase in (
        "Can you code a calculator for my overtime?",
        "Tolong buatkan kalkulator untuk kira gaji saya",
        "Build me a converter for mileage claims",
    ):
        d9 = decide_conversation_action(phrase, chat_history=[])
        assert d9.action == "out_of_scope", (phrase, d9.action, d9.reason_code)
        assert d9.needs_evidence is False

    # 10. Trivia -> deterministic out_of_scope (zero workspace probe)
    for phrase in (
        "Which city is the capital of Japan?",
        "What city is the capital of France?",
    ):
        d10 = decide_conversation_action(phrase, chat_history=[])
        assert d10.action == "out_of_scope", (phrase, d10.action, d10.reason_code)
        assert d10.needs_workspace_probe is False

    # 11. Counterexample: asking whether policy mentions a calculator -> retrieve!
    d11 = decide_conversation_action(
        "Does the overtime policy mention a calculator?", chat_history=[]
    )
    assert d11.action == "retrieve"


def test_section10_discovery_omits_pdpa_starters_when_pdpa_doc_unavailable(
    tmp_path: Path,
) -> None:
    """Curated demo starters must NEVER reference PDPA if no PDPA document is READY."""

    async def _run() -> None:
        repo = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'disc_pdpa.db'}")
        await repo.init_schema()
        try:
            await repo.create_collection(
                CollectionCreate(
                    id="malaysian_enterprise_policy",
                    name="Malaysian Enterprise Policy",
                    description="HR leave & overtime handbook",
                )
            )
            await repo.create_document(
                DocumentCreate(
                    doc_id="doc_hr_only",
                    collection_id="malaysian_enterprise_policy",
                    filename="hr_overtime_and_leave_policy.md",
                    doc_type="md",
                    language="en",
                    content_hash="h_hr_only",
                )
            )
            await repo.update_document_status(
                "doc_hr_only", DocumentStatus.READY, page_count=2, chunk_count=4
            )

            disc = await build_workspace_discovery(
                sqlite_repo=repo, collection_id="malaysian_enterprise_policy"
            )
            all_prompts = [
                f"{s.title} {s.prompt}".lower()
                for s in (*disc.beginner_starters, *disc.technical_starters)
            ]
            assert not any("pdpa" in p for p in all_prompts), all_prompts
            assert any("overtime" in p for p in all_prompts), all_prompts
        finally:
            await repo.close()

    asyncio.run(_run())
