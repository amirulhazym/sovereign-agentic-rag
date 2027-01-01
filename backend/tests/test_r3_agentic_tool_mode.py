"""TDD tests for Workstream R3: Level 3 tool-calling Agentic Mode (max_steps=5) & 4 tools."""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from app.agents.agentic_runner import AgenticToolRunner
from app.agents.tools import AGENTIC_TOOL_DEFINITIONS, AgenticToolBox
from app.core.config import Settings
from app.main import create_app
from app.providers.base import ChatMessage, StreamChunk, ToolCallChunk
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import CollectionCreate
from app.services.ingestion import DocumentIngestionService


class FakeToolCallingLLMProvider:
    """Scripted LLMProvider that emits native ToolCallChunks across multi-step agent turns."""

    def __init__(self, scripted_turns: list[list[StreamChunk]]) -> None:
        self._turns = list(scripted_turns)
        self.recorded_calls: list[tuple[list[ChatMessage], list[dict[str, Any]] | None]] = []

    async def ping(self) -> bool:
        return True

    async def generate_structured(
        self,
        messages: list[ChatMessage],
        schema: type[BaseModel],
    ) -> BaseModel:
        raise NotImplementedError("Not used by tool-calling agentic runner")

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        self.recorded_calls.append((list(messages), tools))
        if not self._turns:
            yield StreamChunk(delta="Fallback final synthesis.", is_final=False)
            yield StreamChunk(delta="", is_final=True, provider="fake", model="fake-agent")
            return
        chunks = self._turns.pop(0)
        for chunk in chunks:
            yield chunk


async def _seed_multi_format_workspace(
    tmp_path: Path,
) -> tuple[SQLiteRepository, InMemoryVectorRepository, FakeEmbeddingProvider, FakeRerankerProvider]:
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{tmp_path / 'r3.db'}")
    await sqlite_repo.init_schema()
    vector_repo = InMemoryVectorRepository()
    embedder = FakeEmbeddingProvider()
    reranker = FakeRerankerProvider()

    await sqlite_repo.create_collection(
        CollectionCreate(
            id="finance_ops",
            name="Finance Operations",
            description="Quarterly fuel & budget spreadsheets plus policy documents.",
        )
    )
    await sqlite_repo.create_collection(
        CollectionCreate(
            id="restricted_hr",
            name="Restricted HR",
            description="Private HR compensation records.",
        )
    )

    ingestion = DocumentIngestionService(
        sqlite_repo=sqlite_repo,
        vector_repo=vector_repo,
        embedding_provider=embedder,
    )

    csv_bytes = (
        b"region,quarter,budget_myr\n"
        b"North,Q1,12000\n"
        b"South,Q1,18000\n"
        b"North,Q2,15000\n"
    )
    md_bytes = (
        b"# Cloud Disaster Recovery Policy\n\n"
        b"Production databases require RPO <= 15 minutes and RTO <= 60 minutes.\n"
    )
    hr_bytes = b"# Executive Bonus\n\nSecret executive bonus target is 40%.\n"
    for col_id, fname, payload in [
        ("finance_ops", "budget_2026.csv", csv_bytes),
        ("finance_ops", "dr_policy.md", md_bytes),
        ("restricted_hr", "exec_bonus.md", hr_bytes),
    ]:
        dispatched = await ingestion.prepare_upload(
            collection_id=col_id,
            filename=fname,
            file_bytes=payload,
        )
        await ingestion.process_document(
            doc_id=dispatched.document.doc_id,
            collection_id=col_id,
            filename=fname,
            file_bytes=payload,
        )

    return sqlite_repo, vector_repo, embedder, reranker


@pytest.mark.asyncio
async def test_agentic_toolbox_executes_all_four_readonly_tools_with_tenant_isolation(
    tmp_path: Path,
) -> None:
    sqlite_repo, vector_repo, embedder, reranker = await _seed_multi_format_workspace(tmp_path)
    try:
        assert {t["function"]["name"] for t in AGENTIC_TOOL_DEFINITIONS} == {
            "list_kb_documents",
            "hybrid_search",
            "read_document_section",
            "query_tabular_data",
        }

        toolbox = AgenticToolBox(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=reranker,
            allowed_collection_ids=["finance_ops"],
        )

        # 1. list_kb_documents respects collection boundary (no restricted_hr leak)
        listed = json.loads(await toolbox.execute("list_kb_documents", {}))
        doc_names = {d["filename"] for d in listed["documents"]}
        assert "budget_2026.csv" in doc_names
        assert "dr_policy.md" in doc_names
        assert "exec_bonus.md" not in doc_names
        assert len(listed["tables"]) == 1

        # 2. hybrid_search returns matching passages only within finance_ops
        search_res = json.loads(
            await toolbox.execute("hybrid_search", {"query": "RPO RTO minutes", "top_k": 3})
        )
        assert search_res["hits"]
        assert all(h["collection_id"] == "finance_ops" for h in search_res["hits"])

        # 3. read_document_section hydrates full page for dr_policy and blocks restricted_hr doc
        dr_doc = next(d for d in listed["documents"] if d["filename"] == "dr_policy.md")
        section = json.loads(
            await toolbox.execute(
                "read_document_section", {"doc_id": dr_doc["doc_id"], "page_number": 1}
            )
        )
        assert "15 minutes" in section["sections"][0]["content"]

        # 4. query_tabular_data computes deterministic SQL/Python aggregation
        tab_res = json.loads(
            await toolbox.execute(
                "query_tabular_data",
                {
                    "metric": "sum",
                    "column": "budget_myr",
                    "filters": {"region": "North"},
                },
            )
        )
        assert tab_res["value"] == 27000.0
        assert tab_res["row_count"] == 2
        assert len(toolbox.collected_parents) >= 2
    finally:
        await sqlite_repo.close()


@pytest.mark.asyncio
async def test_agentic_runner_executes_multi_step_tool_loop_and_emits_citations(
    tmp_path: Path,
) -> None:
    sqlite_repo, vector_repo, embedder, reranker = await _seed_multi_format_workspace(tmp_path)
    try:
        fake_llm = FakeToolCallingLLMProvider(
            scripted_turns=[
                [
                    StreamChunk(
                        tool_calls=[
                            ToolCallChunk(
                                id="call_1",
                                name="query_tabular_data",
                                arguments_json=json.dumps(
                                    {
                                        "metric": "sum",
                                        "column": "budget_myr",
                                        "filters": {"region": "North"},
                                    }
                                ),
                            )
                        ]
                    ),
                    StreamChunk(
                        is_final=True,
                        prompt_tokens=120,
                        completion_tokens=20,
                        provider="fake",
                        model="fake-agent",
                    ),
                ],
                [
                    StreamChunk(delta="The total North region budget is MYR 27,000 [S1]."),
                    StreamChunk(
                        is_final=True,
                        prompt_tokens=240,
                        completion_tokens=15,
                        provider="fake",
                        model="fake-agent",
                    ),
                ],
            ]
        )

        runner = AgenticToolRunner(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=reranker,
            llm_provider=fake_llm,
            max_steps=5,
        )

        events = [
            ev
            async for ev in runner.astream_run(
                question="What is the total North region budget?",
                collection_id="finance_ops",
                collection_name="Finance Operations",
                collection_description="Finance docs",
                chat_history=[],
            )
        ]

        node_names = [e.node for e in events if e.event_type == "node_status"]
        assert any("Tool:query_tabular_data" in n for n in node_names)

        token_text = "".join(e.delta for e in events if e.event_type == "token")
        assert "27,000" in token_text

        done_ev = next(e for e in events if e.event_type == "done")
        assert done_ev.intent_route == "agentic_tools"
        assert done_ev.refusal_triggered is False
        assert len(done_ev.citations) >= 1
        assert done_ev.prompt_tokens == 360
        assert len(fake_llm.recorded_calls) == 2
        assert fake_llm.recorded_calls[0][1] is not None
    finally:
        await sqlite_repo.close()


@pytest.mark.asyncio
async def test_agentic_runner_enforces_max_steps_bound_and_forces_final_synthesis(
    tmp_path: Path,
) -> None:
    sqlite_repo, vector_repo, embedder, reranker = await _seed_multi_format_workspace(tmp_path)
    try:
        # Script 6 consecutive tool calls (> max_steps=3) to verify strict loop cap
        loop_turn = [
            StreamChunk(
                tool_calls=[
                    ToolCallChunk(
                        id="call_loop",
                        name="list_kb_documents",
                        arguments_json="{}",
                    )
                ]
            ),
            StreamChunk(is_final=True, prompt_tokens=50, completion_tokens=10),
        ]
        synthesis_turn = [
            StreamChunk(delta="Reached bounded step limit; summarizing available documents."),
            StreamChunk(is_final=True, prompt_tokens=80, completion_tokens=12),
        ]
        fake_llm = FakeToolCallingLLMProvider(
            scripted_turns=[loop_turn, loop_turn, loop_turn, synthesis_turn]
        )

        runner = AgenticToolRunner(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=reranker,
            llm_provider=fake_llm,
            max_steps=3,
        )

        events = [
            ev
            async for ev in runner.astream_run(
                question="Keep listing documents forever.",
                collection_id="finance_ops",
                collection_name="Finance Operations",
                collection_description="Finance docs",
                chat_history=[],
            )
        ]

        tool_events = [
            e
            for e in events
            if e.event_type == "node_status"
            and e.node.startswith("Tool:")
            and e.status == "completed"
        ]
        assert len(tool_events) == 3
        # Final call must be invoked with tools=None to guarantee termination
        assert fake_llm.recorded_calls[-1][1] is None
        done_ev = next(e for e in events if e.event_type == "done")
        assert done_ev.retries_used == 3
    finally:
        await sqlite_repo.close()


@pytest.mark.asyncio
async def test_chat_stream_api_dispatches_agentic_rag_mode_and_persists_trace(
    tmp_path: Path,
) -> None:
    sqlite_repo, vector_repo, embedder, reranker = await _seed_multi_format_workspace(tmp_path)
    fake_llm = FakeToolCallingLLMProvider(
        scripted_turns=[
            [
                StreamChunk(
                    tool_calls=[
                        ToolCallChunk(
                            id="call_search",
                            name="hybrid_search",
                            arguments_json=json.dumps({"query": "RPO RTO target"}),
                        )
                    ]
                ),
                StreamChunk(is_final=True, prompt_tokens=90, completion_tokens=15),
            ],
            [
                StreamChunk(
                    delta="Production requires RPO <= 15 minutes and RTO <= 60 minutes [S1]."
                ),
                StreamChunk(is_final=True, prompt_tokens=160, completion_tokens=20),
            ],
        ]
    )

    app = create_app(
        settings=Settings(
            sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'r3_api.db'}",
            rate_limit_enabled=False,
        ),
        sqlite_repo=sqlite_repo,
        vector_repo=vector_repo,
        embedding_provider=embedder,
        reranker_provider=reranker,
        llm_providers={"LOCAL_ONPREM": fake_llm, "CLOUD_API": fake_llm},
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "finance_ops",
                    "question": "What are the DR RPO and RTO targets?",
                    "rag_mode": "agentic",
                },
            )
            assert resp.status_code == 200
            body = resp.text
            assert "Tool:hybrid_search" in body
            assert '"rag_mode":"agentic"' in body
            assert "15 minutes" in body

            traces_resp = await client.get("/api/v1/studio/traces")
            assert traces_resp.status_code == 200
            traces = traces_resp.json()
            assert len(traces) >= 1
            assert traces[0]["intent_route"] == "agentic_tools"
