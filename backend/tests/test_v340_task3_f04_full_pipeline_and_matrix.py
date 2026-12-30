"""Task 3 TDD regressions: F04 full-pipeline hybrid trace (fast & agentic) + 10-category matrix."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.providers.base import FakeLLMProvider, StreamChunk, ToolCallChunk
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider, ScoredParent
from app.repositories.qdrant_repo import InMemoryVectorRepository, VectorChunkUpsert
from app.schemas.workspace import (
    ChildChunkRecord,
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for blk in raw.strip().split("\n\n"):
        name, data = "", ""
        for ln in blk.splitlines():
            if ln.startswith("event:"):
                name = ln.removeprefix("event:").strip()
            elif ln.startswith("data:"):
                data = ln.removeprefix("data:").strip()
        if name and data:
            out.append((name, json.loads(data)))
    return out


class _ImperfectSmallModelFakeLLM(FakeLLMProvider):
    """Simulates a small local model whose semantic classifier misclassifies BM OT as unrelated."""

    def __init__(self) -> None:
        super().__init__()
        self.structured_calls = 0
        self.stream_calls = 0
        self.tool_calls = 0

    async def generate_structured(self, messages, schema):
        self.structured_calls += 1
        if schema.__name__ == "SemanticInterpretationResult":
            return schema.model_validate(
                {
                    "intent": "unrelated",
                    "language": "ms",
                    "has_greeting": False,
                    "topic": "",
                    "supported_subquery": "",
                    "unsupported_category": "general",
                    "refers_to_turn": None,
                    "needs_current_information": False,
                    "uncertainty": 0.0,
                }
            )
        if schema.__name__ == "RewriterOutput":
            return schema.model_validate({"queries": ["public holiday overtime rate"]})
        return await super().generate_structured(messages, schema)

    async def stream_answer(self, messages, *, tools=None, **kwargs):
        _ = kwargs
        self.stream_calls += 1
        has_tool = any(m.role == "tool" for m in messages)
        if tools and not has_tool:
            self.tool_calls += 1
            yield StreamChunk(
                delta="",
                tool_calls=[
                    ToolCallChunk(
                        id=f"call_f04_{self.tool_calls}",
                        name="hybrid_search",
                        arguments_json=json.dumps({"query": "overtime public holiday", "top_k": 4}),
                    )
                ],
                finish_reason="tool_calls",
                is_final=True,
                prompt_tokens=65,
                completion_tokens=18,
            )
            return
        user_q = next((m.content for m in reversed(messages) if m.role == "user"), "").lower()
        if "zqx" in user_q or "thermal" in user_q:
            text = "ZQX-900 thermal cutoff triggers at 85C [1]."
        else:
            text = (
                "Untuk kerja pada cuti umum (public holiday), kadar bayaran overtime ialah 2.0x "
                "kadar sejam dengan kelulusan pengurus [1]."
            )
        yield StreamChunk(delta=text)
        yield StreamChunk(delta="", is_final=True, prompt_tokens=110, completion_tokens=32)


class _HighRerank(FakeRerankerProvider):
    async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
        _ = query
        return [ScoredParent(parent=p, score=0.91) for p in parents[:top_k]]


@pytest.mark.parametrize("rag_mode", ["fast", "agentic"])
def test_f04_full_pipeline_hybrid_handles_bm_overtime_and_10_categories(
    tmp_path: Path,
    rag_mode: str,
) -> None:
    """Even with an imperfect small semantic classifier, hybrid pipeline answers BM OT grounded."""
    llm = _ImperfectSmallModelFakeLLM()
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / f'f04_pipe_{rag_mode}.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="994411",
        semantic_routing_mode="hybrid",
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=_HighRerank(),
        llm_providers={"CLOUD_API": llm},
    )
    with TestClient(app) as client:

        async def _seed() -> None:
            repo = app.state.sqlite_repo
            vec = app.state.vector_repo
            emb = app.state.embedding_provider
            await repo.create_collection(
                CollectionCreate(
                    id="malaysian_enterprise_policy",
                    name="Malaysian Enterprise Policy",
                    description="HR overtime and leave policies",
                )
            )
            await repo.create_collection(
                CollectionCreate(
                    id="plant_hardware_manual",
                    name="Plant Hardware Manual",
                    description="Unfamiliar ZQX-900 thermal sensor manual",
                )
            )
            seed_docs = [
                (
                    "doc_hr",
                    "malaysian_enterprise_policy",
                    "hr_overtime_policy.md",
                    "p_hr_1",
                    "Public holiday overtime is paid at 2.0x hourly rate with manager approval.",
                ),
                (
                    "doc_zqx",
                    "plant_hardware_manual",
                    "zqx900_thermal_spec.md",
                    "p_zqx_1",
                    "ZQX-900 thermal cutoff triggers at 85C.",
                ),
            ]
            for did, cid, fn, pid, content in seed_docs:
                await repo.create_document(
                    DocumentCreate(
                        doc_id=did,
                        collection_id=cid,
                        filename=fn,
                        doc_type="md",
                        language="en",
                        content_hash=f"h_{did}",
                    )
                )
                await repo.upsert_parent_chunks(
                    [
                        ParentChunkRecord(
                            parent_id=pid,
                            doc_id=did,
                            collection_id=cid,
                            filename=fn,
                            page_number=1,
                            section_header="Spec",
                            breadcrumb=f"{cid} | Spec",
                            content=content,
                            token_count=20,
                        )
                    ]
                )
                await vec.upsert_chunks(
                    [
                        VectorChunkUpsert(
                            chunk=ChildChunkRecord(
                                child_id=f"c_{pid}",
                                parent_id=pid,
                                doc_id=did,
                                collection_id=cid,
                                filename=fn,
                                page_number=1,
                                language="en",
                                doc_type="md",
                                breadcrumb=f"{cid} | Spec",
                                content=content,
                                token_count=20,
                            ),
                            dense_vector=(await emb.embed_dense([content]))[0],
                            sparse_vector=(await emb.embed_sparse([content]))[0],
                        )
                    ]
                )
                await repo.update_document_status(
                    did, DocumentStatus.READY, page_count=1, chunk_count=1
                )

        asyncio.run(_seed())
        _, vtok = app.state.security_manager.issue_visitor_token()
        hdrs = {"X-Visitor-Token": vtok}

        def ask(q: str, *, sid: str | None = None, cid: str = "auto"):
            body: dict[str, Any] = {
                "question": q,
                "collection_id": cid,
                "inference_mode": "CLOUD_API",
                "rag_mode": rag_mode,
            }
            if sid:
                body["session_id"] = sid
            r = client.post("/api/v1/chat/stream", json=body, headers=hdrs)
            assert r.status_code == 200, r.text
            evs = _parse_sse(r.text)
            txt = "".join(d.get("delta", "") for n, d in evs if n == "token")
            done = [d for n, d in evs if n == "done"][-1]
            cits = [s for n, d in evs if n == "citations" for s in (d.get("sources") or [])]
            return txt, done, cits

        # 1. Exact F04 disclosed query in hybrid mode (greeting + informal BM + EN code-switch)
        txt, done, cits = ask("hai boleh cerita sikit pasal overtime public holiday?")
        assert "2.0x" in txt
        assert txt.startswith("Hai!")
        assert len(cits) >= 1
        assert cits[0]["doc_id"] == "doc_hr"
        assert done["detected_language"] in ("ms", "mixed")
        if rag_mode == "agentic":
            assert llm.tool_calls >= 1

        # 2. Thanks followed by source request -> resolves doc_hr
        _, done_thx, _ = ask("terima kasih banyak!", sid=done["session_id"])
        txt_src, _, _ = ask("sumber jawapan tadi dari mana?", sid=done_thx["session_id"])
        assert "hr_overtime_policy.md" in txt_src

        # 3. Unfamiliar terminology / acronym from unfamiliar company document
        txt_zqx, _, cits_zqx = ask(
            "What is the ZQX-900 thermal cutoff temperature?", cid="plant_hardware_manual"
        )
        assert "85C" in txt_zqx
        assert any(c["doc_id"] == "doc_zqx" for c in cits_zqx)

        # 4. Mixed allowed + disallowed -> grounded OT only, no Tokyo
        txt_mix, _, cits_mix = ask(
            "What is the capital of Japan and what is the public holiday overtime rate?"
        )
        assert "tokyo" not in txt_mix.lower()
        assert "2.0x" in txt_mix and len(cits_mix) >= 1

        # 5. Unsupported current external info (OPR) -> zero fabricated rate
        txt_opr, _, cits_opr = ask("berapa kadar OPR terkini Bank Negara Malaysia?")
        assert cits_opr == [] and "3.00%" not in txt_opr

        # 6. Workspace discovery reflects unfamiliar collection without hardcoded terms
        r_disc = client.get("/api/v1/workspace/discovery", headers=hdrs)
        assert r_disc.status_code == 200
        col_ids = {c["id"] for c in r_disc.json()["collections"]}
        assert "plant_hardware_manual" in col_ids


@pytest.mark.parametrize("rag_mode", ["fast", "agentic"])
def test_upgrade_legacy_workspace(tmp_path: Path, rag_mode: str):
    import sqlite3

    llm = _ImperfectSmallModelFakeLLM()
    settings = Settings(
        sqlite_url=f"sqlite+aiosqlite:///{tmp_path / f'f04_pipe_{rag_mode}.db'}",
        default_inference_mode="CLOUD_API",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        studio_dev_pin="994411",
        semantic_routing_mode="hybrid",
    )
    app = create_app(
        settings=settings,
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=_HighRerank(),
        llm_providers={"CLOUD_API": llm},
    )
    seed_docs = [
        (
            "doc_hr",
            "malaysian_enterprise_policy",
            "hr_overtime_policy.md",
            "p_hr_1",
            "Public holiday overtime is paid at 2.0x hourly rate with manager approval.",
        ),
        (
            "doc_zqx",
            "plant_hardware_manual",
            "zqx900_thermal_spec.md",
            "p_zqx_1",
            "ZQX-900 thermal cutoff triggers at 85C.",
        ),
    ]

    seed_docs.extend(
        [
            ("doc_a", "plant_hardware_manual", "a.md", "p_a", "Motor voltage 24V"),
            ("doc_b", "plant_hardware_manual", "b.md", "p_b", "Relay current 2A"),
        ]
    )
    db = tmp_path / f"f04_pipe_{rag_mode}.db"
    stamp = "2026-01-01 00:00:00"
    with sqlite3.connect(db) as conn:
        conn.executescript((Path(__file__).parent / "fixtures/v330.sql").read_text())
        for cid in {d[1] for d in seed_docs}:
            conn.execute(
                "INSERT INTO collections VALUES (?,?,?,?,?)", (cid, cid, "Manual", 1, stamp)
            )
        for did, cid, fn, pid, content in seed_docs:
            conn.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (did, cid, fn, "md", "en", "h_" + did, 1, 1, "READY", "", stamp, stamp),
            )
            conn.execute(
                "INSERT INTO parent_chunks VALUES (?,?,?,?,?,?,?,?,?)",
                (pid, did, cid, fn, 1, "Spec", cid, content, 20),
            )
    conn.close()

    async def restore_index():
        vec = app.state.vector_repo
        emb = app.state.embedding_provider
        for did, cid, fn, pid, content in seed_docs:
            await vec.upsert_chunks(
                [
                    VectorChunkUpsert(
                        chunk=ChildChunkRecord(
                            child_id=f"c_{pid}",
                            parent_id=pid,
                            doc_id=did,
                            collection_id=cid,
                            filename=fn,
                            page_number=1,
                            language="en",
                            doc_type="md",
                            breadcrumb=f"{cid} | Spec",
                            content=content,
                            token_count=20,
                        ),
                        dense_vector=(await emb.embed_dense([content]))[0],
                        sparse_vector=(await emb.embed_sparse([content]))[0],
                    )
                ]
            )

    with TestClient(app) as client:
        asyncio.run(restore_index())
        discovery = client.get("/api/v1/workspace/discovery")
        assert discovery.status_code == 200
        assert all(d[2] in discovery.text for d in seed_docs)
        _, token = app.state.security_manager.issue_visitor_token()
        result = client.post(
            "/api/v1/chat/stream",
            headers={"X-Visitor-Token": token},
            json={
                "question": "What is the public holiday overtime rate?",
                "collection_id": "auto",
                "inference_mode": "CLOUD_API",
                "rag_mode": rag_mode,
            },
        )
        assert result.status_code == 200
        assert any(n == "citations" and d.get("sources") for n, d in _parse_sse(result.text))
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert conn.execute("SELECT count(*) FROM documents WHERE status='READY'").fetchone() == (
            4,
        )
        assert {"pending_clarifications", "ingestion_jobs", "ingestion_payloads"} <= {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master")
        }
    conn.close()
