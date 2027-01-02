"""Comprehensive contract tests for SPEC-01 v3.1 Phase 1 backend upgrades."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.agents.validators import (
    StreamingCitationGuard,
    build_retrieved_reference_citations,
    validate_and_normalize_citations,
)
from app.core.config import Settings
from app.main import create_app
from app.providers.base import ChatMessage, FakeLLMProvider
from app.providers.embeddings import (
    FakeEmbeddingProvider,
    ONNXRerankerProvider,
    ScoredParent,
)
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.schemas.workspace import ParentChunkRecord
from app.services.chat_service import compress_chat_history


def _parent(doc_id: str, page: int, content: str, score: float = 0.91) -> ScoredParent:
    return ScoredParent(
        parent=ParentChunkRecord(
            parent_id=f"{doc_id}_p{page}_s0",
            doc_id=doc_id,
            collection_id="malaysian_enterprise_policy",
            filename=f"{doc_id}.md",
            page_number=page,
            section_header="Section",
            breadcrumb=f"{doc_id}.md | Page {page} > Section",
            content=content,
            token_count=len(content.split()),
        ),
        score=score,
    )


def test_alias_citations_streaming_guard_and_retrieved_reference_fallback() -> None:
    """Verify [1]/[1, 2]/[Source 1] map deterministically, guard blocks phantoms, fallback works."""
    # Deliberately unsorted input to verify deterministic (doc_id, page_number, parent_id) order
    p_pdpa = _parent("pdpa_compliance", 2, "Seksyen 12B 72 jam.", 0.87)
    p_hr = _parent("hr_policy_my", 2, "Klausa 4.2 bayaran 2.0x.", 0.94)
    allowed = [p_pdpa, p_hr]  # Sorted order: [1]=hr_policy_my:p2, [2]=pdpa_compliance:p2

    raw = (
        "Bayaran 2.0x [1] dan laporan 72 jam [Source 2]. "
        "Gabungan [1, 2] serta fail [hr_policy_my.md:p2] dan palsu [99]."
    )
    cleaned, items = validate_and_normalize_citations(raw, allowed)
    assert "[hr_policy_my:p2]" in cleaned
    assert "[hr_policy_my.md:p2]" not in cleaned
    assert "[pdpa_compliance:p2]" in cleaned
    assert "[1]" not in cleaned
    assert "[99]" not in cleaned
    assert [c.citation_key for c in items] == ["[hr_policy_my:p2]", "[pdpa_compliance:p2]"]
    assert all(c.citation_mode == "inline" for c in items)

    # StreamingCitationGuard transforms split [1] and drops split [phantom:p99] before emit
    guard = StreamingCitationGuard(allowed)
    deltas = ["Bayaran 2.0x [", "1] dan ", "[phantom_", "doc:p99] serta [2", "]."]
    streamed = "".join(guard.feed(d) for d in deltas) + guard.flush()
    assert streamed == "Bayaran 2.0x [hr_policy_my:p2] dan  serta [pdpa_compliance:p2]."

    # Rank alone must never create answer references.
    assert not build_retrieved_reference_citations(allowed, max_items=3)


async def test_onnx_reranker_prepends_breadcrumb_and_normalizes_raw_logits() -> None:
    """Verify ONNXRerankerProvider feeds breadcrumb headings and sigmoid-normalizes logits."""
    captured_docs: list[str] = []

    class _LogitCrossEncoder:
        def rerank(self, query: str, documents: list[str]):
            captured_docs.extend(documents)
            return [2.383, -8.52][: len(documents)]

    reranker = ONNXRerankerProvider(
        model_loader=lambda: _LogitCrossEncoder(),
        normalize_logits=True,
    )
    parents = [
        _parent("hr_policy", 2, "Bayaran 2.0x hari kelepasan am.").parent,
        _parent("dr_sop", 1, "Tier-1 RPO 5 min.").parent,
    ]
    ranked = await reranker.rerank("tuntutan OT public holiday", parents, top_k=2)

    assert "[hr_policy.md | Page 2 > Section]" in captured_docs[0]
    assert 0.90 < ranked[0].score < 0.93
    assert ranked[1].score < 0.01


def test_sliding_window_memory_compresses_long_sessions_over_ten_turns() -> None:
    """Verify <=10 messages pass verbatim; >10 compress older turns + retain last 6 verbatim."""
    short_history = [
        ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"Turn {i}")
        for i in range(10)
    ]
    assert compress_chat_history(short_history) == short_history

    long_history = [
        ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"Turn message {i}")
        for i in range(14)
    ]
    compressed = compress_chat_history(long_history, verbatim_tail=6, trigger_threshold=10)
    assert len(compressed) == 7  # 1 rolling summary + 6 verbatim tail
    assert compressed[0].role == "system"
    assert "8 messages compressed" in compressed[0].content
    assert "Turn message 0" in compressed[0].content
    assert [m.content for m in compressed[1:]] == [f"Turn message {i}" for i in range(8, 14)]


def test_auto_routing_retrieved_fallback_and_full_studio_crud_endpoints(tmp_path: Path) -> None:
    """Verify auto routing, retrieved fallback, and CRUD delete/chunks/sessions/studio."""
    db_file = tmp_path / "v31_studio.db"
    reports_dir = tmp_path / "eval_reports"
    reports_dir.mkdir()
    (reports_dir / "benchmark_report_v31.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-12-09T00:00:00Z",
                "sample_count": 12,
                "runs_per_sample": 3,
                "judge_summaries": [{"judge_name": "LocalNLIVerifier", "pass_rate": 0.92}],
            }
        ),
        encoding="utf-8",
    )

    class _HighReranker:
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            return [ScoredParent(parent=p, score=0.91) for p in parents[:top_k]]

    # An uncited paraphrase must not promote ranked candidates to answer sources.
    llm = FakeLLMProvider(
        stream_tokens=["Pekerja bukan eksekutif layak menuntut bayaran 2.0x gaji sejam."],
        prompt_tokens=320,
        completion_tokens=18,
    )
    settings = Settings(
        _env_file=None,
        sqlite_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        eval_reports_dir=str(reports_dir),
        studio_dev_pin="4242",
    )
    vector_repo = InMemoryVectorRepository()
    app = create_app(
        settings=settings,
        vector_repo=vector_repo,
        embedding_provider=FakeEmbeddingProvider(dense_dim=16),
        reranker_provider=_HighReranker(),
        llm_providers={"LOCAL_ONPREM": llm, "CLOUD_API": llm},
    )

    with TestClient(app) as client:
        assert client.post("/api/v1/collections/seed").status_code == 202

        # 1. Auto-collection routing for HR OT question
        res = client.post(
            "/api/v1/chat/stream",
            json={
                "collection_id": "auto",
                "question": "Apa prosedur tuntutan OT kalau kerja public holiday?",
                "inference_mode": "LOCAL_ONPREM",
            },
        )
        assert res.status_code == 200
        blocks = [b for b in res.text.strip().split("\n\n") if b.strip()]
        events: dict[str, list[dict]] = {}
        for block in blocks:
            ev, data = "", {}
            for line in block.splitlines():
                if line.startswith("event:"):
                    ev = line.removeprefix("event:").strip()
                elif line.startswith("data:"):
                    data = json.loads(line.removeprefix("data:").strip())
            events.setdefault(ev, []).append(data)

        cit_payload = events["citations"][0]
        assert cit_payload["citation_mode"] == "none"
        assert cit_payload["sources"] == []

        done_payload = events["done"][0]
        assert done_payload["routed_collection_id"] == "malaysian_enterprise_policy"
        assert done_payload["trace_id"].startswith("trace_")
        assert done_payload["prompt_tokens"] == 320
        assert done_payload["completion_tokens"] == 18
        session_id = done_payload["session_id"]
        message_id = done_payload["message_id"]

        # 2. Studio routes require PIN authentication before accessing traces/feedback/eval/health
        assert client.get("/api/v1/studio/traces").status_code == 401
        assert client.get("/api/v1/studio/feedback").status_code == 401
        assert client.get("/api/v1/studio/eval/reports").status_code == 401
        assert client.get("/api/v1/studio/health").status_code == 401

        pin_bad = client.post("/api/v1/studio/verify-pin", json={"pin": "0000"})
        assert pin_bad.status_code == 200
        assert pin_bad.json()["pin_required"] is True
        assert pin_bad.json()["authorized"] is False
        assert pin_bad.json().get("auth_token") is None

        pin_ok = client.post("/api/v1/studio/verify-pin", json={"pin": "4242"})
        assert pin_ok.status_code == 200
        assert pin_ok.json()["pin_required"] is True
        assert pin_ok.json()["authorized"] is True
        assert pin_ok.json().get("auth_token")

        # Studio traces persisted with attempt waterfall (now authenticated via HttpOnly cookie)
        traces_res = client.get("/api/v1/studio/traces")
        assert traces_res.status_code == 200
        traces = traces_res.json()
        assert len(traces) == 1
        assert traces[0]["message_id"] == message_id
        assert traces[0]["attempts"][0]["grader_bypassed"] is True

        # 3. Message feedback + Studio feedback export
        fb_res = client.post(
            f"/api/v1/messages/{message_id}/feedback",
            json={"rating": "up", "comment": "Crisp BM-EN answer"},
        )
        assert fb_res.status_code == 200
        assert fb_res.json()["rating"] == "up"

        fb_list = client.get("/api/v1/studio/feedback")
        assert fb_list.status_code == 200
        assert len(fb_list.json()) == 1
        assert "OT" in fb_list.json()[0]["question"]

        # 4. Global sessions list, rename, and delete
        all_sess = client.get("/api/v1/sessions")
        assert all_sess.status_code == 200
        assert len(all_sess.json()) == 1

        renamed = client.patch(
            f"/api/v1/sessions/{session_id}",
            json={"title": "Public Holiday OT Claim"},
        )
        assert renamed.status_code == 200
        assert renamed.json()["title"] == "Public Holiday OT Claim"

        deleted_sess = client.delete(f"/api/v1/sessions/{session_id}")
        assert deleted_sess.status_code == 200
        assert deleted_sess.json()["deleted"] is True
        assert client.get("/api/v1/sessions").json() == []

        # 5. Document chunk inspector & DELETE document (SQLite + Qdrant)
        docs = client.get("/api/v1/collections/it_infra_sops/documents").json()
        target_doc_id = docs[0]["doc_id"]
        chunks_res = client.get(f"/api/v1/documents/{target_doc_id}/chunks")
        assert chunks_res.status_code == 200
        chunks_body = chunks_res.json()
        assert chunks_body["parent_count"] >= 1
        assert chunks_body["child_count"] >= 1
        assert chunks_body["chunks"][0]["parent"]["breadcrumb"]

        vectors_before = len(vector_repo._items)
        del_doc = client.delete(f"/api/v1/collections/it_infra_sops/documents/{target_doc_id}")
        assert del_doc.status_code == 200
        assert del_doc.json()["deleted"] is True
        assert len(vector_repo._items) < vectors_before
        assert client.get(f"/api/v1/documents/{target_doc_id}/status").status_code == 404

        # 6. Eval reports and Studio health (authenticated)
        eval_res = client.get("/api/v1/studio/eval/reports")
        assert eval_res.status_code == 200
        assert len(eval_res.json()["reports"]) == 1
        assert eval_res.json()["reports"][0]["report_file"] == "benchmark_report_v31.json"

        health_res = client.get("/api/v1/studio/health")
        assert health_res.status_code == 200
        assert health_res.json()["app_version"] == "3.4.1"
        assert health_res.json()["runtime"]["studio_pin_enabled"] is True


def test_citation_item_preserves_full_parent_content_beyond_snippet_limit() -> None:
    """Ensure CitationItem carries full ParentChunk content for Evidence Drawer and eval."""
    long_content = (
        "Section 1 intro " + ("x " * 160) + "Had penginapan hotel rasmi: Maksimum RM280.00 semalam."
    )
    parent = ParentChunkRecord(
        parent_id="p_long",
        doc_id="hr_policy",
        collection_id="malaysian_enterprise_policy",
        filename="hr_policy.md",
        page_number=3,
        section_header="Outstation Allowance",
        breadcrumb="hr_policy.md | Page 3 > Outstation Allowance",
        content=long_content,
        token_count=120,
    )
    _, items = validate_and_normalize_citations("Hotel cap is RM280.00 [1].", [parent])
    assert len(items) == 1
    assert len(items[0].snippet) <= 280
    assert "RM280.00" not in items[0].snippet
    assert "RM280.00" in items[0].content


def test_reference_candidates_never_establish_support_by_rank() -> None:
    claim = "Thermal cutoff activates at 85 degrees."
    candidates = [
        _parent("unrelated", 1, "Transport at 85 degrees.", 0.99),
        _parent("manual", 2, claim, 0.65),
    ]
    assert not build_retrieved_reference_citations(candidates)
    refs = build_retrieved_reference_citations(candidates, answer=claim)
    assert [r.doc_id for r in refs] == ["manual"]
    assert refs[0].citation_verified is False
    for bad in (claim + " [S99]", "Thermal cutoff activates at 95 degrees.", "85"):
        assert not build_retrieved_reference_citations(candidates, answer=bad)
    assert not build_retrieved_reference_citations(
        [_parent("copy", 1, claim), *candidates], answer=claim
    )
