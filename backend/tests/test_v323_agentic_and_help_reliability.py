"""TDD regression suite for Sovereign Agentic RAG v3.2.3 (A1 + R4).

Covers:
- A01-A22: structured assistant tool_calls lifecycle, OpenAI-compatible outbound
  JSON serialization, streaming delta fragmentation/interleaving, validation,
  DeepSeek thinking-mode scoping, generic BYOK isolation, redacted HTTP 400
  diagnostics without retries, token/citation/quota accounting, and Fast RAG parity.
- R4: bounded EN/BM capability-intent routing across Fast RAG and Agentic Tools,
  domain/mixed non-capture precision, session-history states, empty workspace
  honesty, singular/plural grammar, and zero LLM/retrieval/quota consumption.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from app.agents.agentic_runner import AgenticToolRunner
from app.agents.conversation_router import (
    AccessibleCollectionSummary,
    RuntimeCapabilities,
    build_deterministic_reply,
    decide_conversation_action,
)
from app.agents.state import WorkflowEvent
from app.core.config import Settings
from app.core.exceptions import ProviderError
from app.main import create_app
from app.providers.anthropic_adapter import AnthropicLLMAdapter
from app.providers.base import ChatMessage, StreamChunk, ToolCallChunk
from app.providers.cloud_deepseek import CloudDeepSeekLLMAdapter
from app.providers.embeddings import (
    FakeEmbeddingProvider,
    FakeRerankerProvider,
)
from app.providers.gemini_adapter import GeminiLLMAdapter
from app.providers.local_onprem import LocalOnPremLLMAdapter
from app.providers.openai_compatible import OpenAICompatibleLLMAdapter
from app.providers.registry import LLMProviderRegistry
from app.repositories.qdrant_repo import InMemoryVectorRepository, VectorChunkUpsert
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    ChildChunkRecord,
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        ev_data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                ev_data = line.removeprefix("data:").strip()
        if ev_name and ev_data:
            events.append((ev_name, json.loads(ev_data)))
    return events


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


class _RecordingEmbedder(FakeEmbeddingProvider):
    def __init__(self) -> None:
        super().__init__(dense_dim=8)
        self.dense_calls = 0

    async def embed_dense(self, texts: list[str]) -> list[list[float]]:
        self.dense_calls += 1
        return await super().embed_dense(texts)


class _RecordingReranker(FakeRerankerProvider):
    def __init__(self, fixed_score: float = 0.88) -> None:
        self.fixed_score = fixed_score
        self.rerank_calls = 0

    async def rerank(
        self,
        query: str,
        parents: list[ParentChunkRecord],
        top_k: int = 5,
    ) -> list[Any]:
        from app.providers.embeddings import ScoredParent

        self.rerank_calls += 1
        return [ScoredParent(parent=p, score=self.fixed_score) for p in parents[:top_k]]


class _RecordingVectorRepo(InMemoryVectorRepository):
    def __init__(self) -> None:
        super().__init__()
        self.search_calls: list[dict[str, Any]] = []

    async def hybrid_search(self, **kwargs: Any) -> Any:
        self.search_calls.append(
            {
                "collection_id": kwargs.get("collection_id"),
                "top_k": kwargs.get("top_k"),
            }
        )
        return await super().hybrid_search(**kwargs)


async def _seed_two_collections(
    tmp_path: Path,
) -> tuple[SQLiteRepository, _RecordingVectorRepo, _RecordingEmbedder, _RecordingReranker]:
    db_path = tmp_path / "v323_test.db"
    sqlite_repo = SQLiteRepository(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    await sqlite_repo.init_schema()
    vector_repo = _RecordingVectorRepo()
    embedder = _RecordingEmbedder()
    reranker = _RecordingReranker(fixed_score=0.9)

    await sqlite_repo.create_collection(
        CollectionCreate(
            id="malaysian_enterprise_policy",
            name="HR & Enterprise Policies",
            description="Overtime, leave, and claims policies.",
            is_seeded=True,
        )
    )
    await sqlite_repo.create_collection(
        CollectionCreate(
            id="it_infra_sops",
            name="IT Infrastructure SOPs",
            description="Disaster recovery runbooks and Tier-1/Tier-3 RPO/RTO targets.",
            is_seeded=True,
        )
    )
    doc_hr = await sqlite_repo.create_document(
        DocumentCreate(
            doc_id="doc_hr",
            collection_id="malaysian_enterprise_policy",
            filename="hr_employment_and_overtime_policy_my.md",
            content_hash="hash_hr_v323",
            doc_type="md",
            language="mixed",
            page_count=2,
        )
    )
    doc_dr = await sqlite_repo.create_document(
        DocumentCreate(
            doc_id="doc_dr",
            collection_id="it_infra_sops",
            filename="disaster_recovery_failover_runbook.md",
            content_hash="hash_dr_v323",
            doc_type="md",
            language="en",
            page_count=2,
        )
    )
    p_hr = ParentChunkRecord(
        parent_id="p_hr_1",
        doc_id=doc_hr.doc_id,
        collection_id="malaysian_enterprise_policy",
        filename=doc_hr.filename,
        page_number=1,
        section_header="Overtime Rates",
        breadcrumb="HR Policy | Page 1 > Overtime Rates",
        content="Weekday overtime (OT) is paid at 1.5x and Public Holiday OT is 2.0x.",
        token_count=20,
    )
    p_dr = ParentChunkRecord(
        parent_id="p_dr_1",
        doc_id=doc_dr.doc_id,
        collection_id="it_infra_sops",
        filename=doc_dr.filename,
        page_number=1,
        section_header="Recovery Targets",
        breadcrumb="DR Runbook | Page 1 > Recovery Targets",
        content="Tier-1 requires RPO <= 15 minutes and RTO <= 60 minutes. Tier-3 RTO <= 24 hours.",
        token_count=20,
    )
    await sqlite_repo.upsert_parent_chunks([p_hr, p_dr])
    await sqlite_repo.update_document_status(
        doc_hr.doc_id, DocumentStatus.READY, page_count=2, chunk_count=1
    )
    await sqlite_repo.update_document_status(
        doc_dr.doc_id, DocumentStatus.READY, page_count=2, chunk_count=1
    )
    seed_embedder = FakeEmbeddingProvider(dense_dim=8)
    for idx, parent in enumerate([p_hr, p_dr]):
        dense = (await seed_embedder.embed_dense([parent.content]))[0]
        sparse = (await seed_embedder.embed_sparse([parent.content]))[0]
        child = ChildChunkRecord(
            child_id=f"c_{idx}",
            parent_id=parent.parent_id,
            doc_id=parent.doc_id,
            collection_id=parent.collection_id,
            filename=parent.filename,
            page_number=parent.page_number,
            breadcrumb=parent.breadcrumb,
            content=parent.content,
            language="en",
            doc_type="md",
        )
        await vector_repo.upsert_chunks(
            [VectorChunkUpsert(chunk=child, dense_vector=dense, sparse_vector=sparse)]
        )
    return sqlite_repo, vector_repo, embedder, reranker


def _assert_valid_openai_tool_history(messages: list[dict[str, Any]]) -> None:
    """Validate OpenAI/DeepSeek tool-call pairing rules on actual outbound JSON messages."""
    pending_ids: list[str] = []
    seen_tool_ids: set[str] = set()
    for msg in messages:
        role = msg.get("role")
        if role == "tool":
            tcid = msg.get("tool_call_id")
            assert tcid, f"role=tool missing tool_call_id: {msg}"
            assert tcid in pending_ids, (
                f"Orphan/unmatched role=tool id={tcid}; pending={pending_ids}"
            )
            assert tcid not in seen_tool_ids, f"Duplicate role=tool id={tcid}"
            seen_tool_ids.add(tcid)
            continue

        if pending_ids:
            assert seen_tool_ids == set(pending_ids), (
                f"Unanswered assistant tool_calls before role={role}: "
                f"pending={pending_ids}, seen={seen_tool_ids}"
            )
            pending_ids = []
            seen_tool_ids = set()

        if role == "assistant" and msg.get("tool_calls"):
            tcs = msg["tool_calls"]
            assert isinstance(tcs, list) and len(tcs) >= 1
            for tc in tcs:
                assert tc.get("id"), f"tool_call missing id: {tc}"
                assert tc.get("type") == "function", f"tool_call invalid type: {tc}"
                fn = tc.get("function") or {}
                assert fn.get("name"), f"tool_call missing function.name: {tc}"
                assert isinstance(fn.get("arguments"), str), f"arguments must be str: {tc}"
                pending_ids.append(str(tc["id"]))
            seen_tool_ids = set()

    assert not pending_ids or seen_tool_ids == set(pending_ids), (
        f"Trailing unanswered tool_calls: pending={pending_ids}, seen={seen_tool_ids}"
    )


class _ScriptedToolProvider:
    """Fake provider yielding scripted StreamChunks for error/edge tests."""

    def __init__(self, turns: list[list[StreamChunk]], *, raise_on_turn: Exception | None = None):
        self._turns = list(turns)
        self._raise_on_turn = raise_on_turn
        self.calls: list[tuple[list[ChatMessage], list[dict[str, Any]] | None]] = []

    async def ping(self) -> bool:
        return True

    async def generate_structured(self, messages: list[ChatMessage], schema: type[Any]) -> Any:
        raise NotImplementedError

    async def stream_answer(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        self.calls.append((list(messages), tools))
        if self._raise_on_turn is not None and not self._turns:
            raise self._raise_on_turn
        turn = self._turns.pop(0)
        for chunk in turn:
            yield chunk


# ============================================================================
# A1 REGRESSION SUITE (A01 - A22)
# ============================================================================


@pytest.mark.asyncio
async def test_a01_a06_a07_a08_single_tool_call_real_outbound_json(tmp_path: Path) -> None:
    """A01/A06/A07/A08: real outbound JSON includes assistant tool_calls + matching tool ID."""
    sqlite_repo, vector_repo, embedder, reranker = await _seed_two_collections(tmp_path)
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if len(captured_payloads) == 1:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_ds_001",
                                            "type": "function",
                                            "function": {
                                                "name": "hybrid_search",
                                                "arguments": '{"query":"Tier-1 RPO"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                    {"choices": [], "usage": {"prompt_tokens": 110, "completion_tokens": 18}},
                    "[DONE]",
                ]
            )
        return _sse_response(
            [
                {"choices": [{"index": 0, "delta": {"content": "Tier-1 RPO <= 15 minutes [S1]."}}]},
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 220, "completion_tokens": 14},
                },
                "[DONE]",
            ]
        )

    try:
        async with httpx.AsyncClient(
            base_url="https://api.deepseek.com",
            transport=httpx.MockTransport(handler),
        ) as client:
            adapter = CloudDeepSeekLLMAdapter(
                client=client,
                api_key="sk-test-secret",
                model="deepseek-flash",
            )
            runner = AgenticToolRunner(
                sqlite_repo=sqlite_repo,
                vector_repo=vector_repo,
                embedding_provider=embedder,
                reranker_provider=reranker,
                llm_provider=adapter,
                max_steps=5,
            )
            events = [
                ev
                async for ev in runner.astream_run(
                    question="What is the Tier-1 RPO?",
                    collection_id="it_infra_sops",
                    collection_name="IT Infrastructure SOPs",
                )
            ]

        assert len(captured_payloads) == 2
        second_msgs = captured_payloads[1]["messages"]
        _assert_valid_openai_tool_history(second_msgs)
        assistant_msg = next(m for m in second_msgs if m["role"] == "assistant")
        tool_msg = next(m for m in second_msgs if m["role"] == "tool")
        assert assistant_msg["tool_calls"][0]["id"] == "call_ds_001"
        assert assistant_msg["tool_calls"][0]["type"] == "function"
        assert assistant_msg["tool_calls"][0]["function"]["name"] == "hybrid_search"
        assert assistant_msg["content"] is None
        assert "Calling tools" not in str(assistant_msg.get("content") or "")
        assert tool_msg["tool_call_id"] == "call_ds_001"

        tool_events = [
            e for e in events if e.event_type == "node_status" and e.node == "Tool:hybrid_search"
        ]
        assert len(tool_events) == 1
        done_ev = next(e for e in events if e.event_type == "done")
        assert done_ev.prompt_tokens == 330
        assert done_ev.completion_tokens == 32
        assert len(done_ev.citations) == 1
    finally:
        await sqlite_repo.close()


@pytest.mark.asyncio
async def test_a02_a13_a20_two_parallel_calls_and_multi_round_citations(tmp_path: Path) -> None:
    """A02/A13/A19/A20: parallel calls stay in one assistant turn, followed by another round."""
    sqlite_repo, vector_repo, embedder, reranker = await _seed_two_collections(tmp_path)
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        step = len(captured_payloads)
        if step == 1:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_list_1",
                                            "type": "function",
                                            "function": {
                                                "name": "list_kb_documents",
                                                "arguments": "{}",
                                            },
                                        },
                                        {
                                            "index": 1,
                                            "id": "call_search_1",
                                            "type": "function",
                                            "function": {
                                                "name": "hybrid_search",
                                                "arguments": '{"query":"Tier-1 RPO"}',
                                            },
                                        },
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                    {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 25}},
                    "[DONE]",
                ]
            )
        if step == 2:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_read_2",
                                            "type": "function",
                                            "function": {
                                                "name": "read_document_section",
                                                "arguments": '{"doc_id":"doc_dr","page_number":1}',
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                    {"choices": [], "usage": {"prompt_tokens": 180, "completion_tokens": 15}},
                    "[DONE]",
                ]
            )
        return _sse_response(
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Verified Tier-1 RPO <= 15m and RTO <= 60m [S1]."},
                            "finish_reason": "stop",
                        }
                    ]
                },
                {"choices": [], "usage": {"prompt_tokens": 250, "completion_tokens": 20}},
                "[DONE]",
            ]
        )

    try:
        async with httpx.AsyncClient(
            base_url="https://api.deepseek.com",
            transport=httpx.MockTransport(handler),
        ) as client:
            adapter = OpenAICompatibleLLMAdapter(
                client=client,
                api_key="sk-test",
                model="deepseek-flash",
                provider_id="deepseek",
            )
            runner = AgenticToolRunner(
                sqlite_repo=sqlite_repo,
                vector_repo=vector_repo,
                embedding_provider=embedder,
                reranker_provider=reranker,
                llm_provider=adapter,
                max_steps=5,
            )
            events = [
                ev
                async for ev in runner.astream_run(
                    question="List documents and confirm Tier-1 RPO and RTO.",
                    collection_id="it_infra_sops",
                    collection_name="IT Infrastructure SOPs",
                )
            ]

        assert len(captured_payloads) == 3
        _assert_valid_openai_tool_history(captured_payloads[1]["messages"])
        _assert_valid_openai_tool_history(captured_payloads[2]["messages"])
        assistants = [m for m in captured_payloads[2]["messages"] if m["role"] == "assistant"]
        assert len(assistants) == 2
        assert [tc["id"] for tc in assistants[0]["tool_calls"]] == ["call_list_1", "call_search_1"]
        assert [tc["id"] for tc in assistants[1]["tool_calls"]] == ["call_read_2"]

        done_ev = next(e for e in events if e.event_type == "done")
        assert done_ev.prompt_tokens == 530
        assert done_ev.completion_tokens == 60
        assert done_ev.retries_used == 2
        assert len(done_ev.citations) == 1
        assert done_ev.citations[0].doc_id == "doc_dr"
    finally:
        await sqlite_repo.close()


@pytest.mark.asyncio
async def test_a03_a04_a05_fragmented_and_interleaved_sse_tool_deltas() -> None:
    """A03/A04/A05: >=4 argument fragments, id/name only in chunk 0, interleaved indexes."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_response(
            [
                {"choices": [{"index": 0, "delta": {}}]},
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_A",
                                        "type": "function",
                                        "function": {"name": "hybrid_search", "arguments": '{"qu'},
                                    }
                                ]
                            },
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 1,
                                        "id": "call_B",
                                        "type": "function",
                                        "function": {
                                            "name": "list_kb_documents",
                                            "arguments": "{",
                                        },
                                    }
                                ]
                            },
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": 'ery":'}}
                                ]
                            },
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": '"Tier-1'}}
                                ]
                            },
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 1, "function": {"arguments": "}"}}
                                ]
                            },
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": ' RTO"}'}}
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 12}},
                "[DONE]",
            ]
        )

    async with httpx.AsyncClient(
        base_url="https://api.deepseek.com",
        transport=httpx.MockTransport(handler),
    ) as client:
        adapter = OpenAICompatibleLLMAdapter(
            client=client,
            api_key="sk-test",
            model="deepseek-flash",
            provider_id="deepseek",
        )
        chunks = [c async for c in adapter.stream_answer([ChatMessage(role="user", content="hi")])]

    tool_calls = [tc for c in chunks for tc in c.tool_calls]
    assert len(tool_calls) == 2
    assert tool_calls[0].id == "call_A"
    assert tool_calls[0].name == "hybrid_search"
    assert json.loads(tool_calls[0].arguments_json) == {"query": "Tier-1 RTO"}
    assert tool_calls[1].id == "call_B"
    assert tool_calls[1].name == "list_kb_documents"
    assert json.loads(tool_calls[1].arguments_json) == {}


@pytest.mark.asyncio
async def test_a09_a11_a12_malformed_args_unknown_tool_and_tool_error(tmp_path: Path) -> None:
    """A09/A11/A12: malformed JSON & unknown tools never execute; errors stay protocol-safe."""
    sqlite_repo, vector_repo, embedder, reranker = await _seed_two_collections(tmp_path)
    provider = _ScriptedToolProvider(
        turns=[
            [
                StreamChunk(
                    tool_calls=[
                        ToolCallChunk(
                            id="call_bad_json",
                            name="hybrid_search",
                            arguments_json='{"query": "broken',
                        ),
                        ToolCallChunk(
                            id="call_unknown",
                            name="delete_all_files",
                            arguments_json="{}",
                        ),
                        ToolCallChunk(
                            id="call_missing_doc",
                            name="read_document_section",
                            arguments_json='{"doc_id":"nonexistent_doc"}',
                        ),
                    ]
                ),
                StreamChunk(is_final=True, prompt_tokens=40, completion_tokens=10),
            ],
            [
                StreamChunk(delta="Unable to run invalid tool requests; no evidence found."),
                StreamChunk(is_final=True, prompt_tokens=60, completion_tokens=10),
            ],
        ]
    )
    try:
        runner = AgenticToolRunner(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=reranker,
            llm_provider=provider,
            max_steps=5,
        )
        _ = [
            ev
            async for ev in runner.astream_run(
                question="Test safety.",
                collection_id="it_infra_sops",
            )
        ]
        # Malformed hybrid_search must NOT trigger vector search!
        assert len(vector_repo.search_calls) == 0
        second_msgs = provider.calls[1][0]
        assistant_msg = next(m for m in second_msgs if m.role == "assistant")
        assert [tc.id for tc in (assistant_msg.tool_calls or [])] == [
            "call_bad_json",
            "call_unknown",
            "call_missing_doc",
        ]
        tool_msgs = [m for m in second_msgs if m.role == "tool"]
        assert [m.tool_call_id for m in tool_msgs] == [
            "call_bad_json",
            "call_unknown",
            "call_missing_doc",
        ]
        assert "invalid" in tool_msgs[0].content.lower() or "json" in tool_msgs[0].content.lower()
        assert (
            "not permitted" in tool_msgs[1].content.lower()
            or "unknown" in tool_msgs[1].content.lower()
        )
        assert "not found" in tool_msgs[2].content.lower()
    finally:
        await sqlite_repo.close()


@pytest.mark.asyncio
async def test_a10_interrupted_and_corrupted_tool_streams_never_execute() -> None:
    """A10: missing finish/DONE, conflicting IDs, duplicate IDs, or missing name fail closed."""

    def make_handler(events: list[dict[str, Any] | str]) -> Any:
        def _h(request: httpx.Request) -> httpx.Response:
            return _sse_response(events)

        return _h

    cases = [
        # Interrupted before finish_reason / [DONE]
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_cut",
                                    "type": "function",
                                    "function": {"name": "hybrid_search", "arguments": '{"qu'},
                                }
                            ]
                        },
                    }
                ]
            }
        ],
        # Truncated finish_reason == "length"
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_len",
                                    "type": "function",
                                    "function": {"name": "hybrid_search", "arguments": '{"query":'},
                                }
                            ]
                        },
                        "finish_reason": "length",
                    }
                ]
            },
            "[DONE]",
        ],
        # Missing ID
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "type": "function",
                                    "function": {"name": "hybrid_search", "arguments": "{}"},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            "[DONE]",
        ],
        # Conflicting ID on same index
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "hybrid_search", "arguments": "{"},
                                }
                            ]
                        },
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_2",
                                    "function": {"arguments": "}"},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            "[DONE]",
        ],
        # Duplicate ID across two distinct indexes
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "dup_id",
                                    "function": {"name": "list_kb_documents", "arguments": "{}"},
                                },
                                {
                                    "index": 1,
                                    "id": "dup_id",
                                    "function": {"name": "list_kb_documents", "arguments": "{}"},
                                },
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            "[DONE]",
        ],
    ]

    for ev_list in cases:
        async with httpx.AsyncClient(
            base_url="https://api.deepseek.com",
            transport=httpx.MockTransport(make_handler(ev_list)),
        ) as client:
            adapter = OpenAICompatibleLLMAdapter(
                client=client,
                api_key="sk-test",
                model="deepseek-flash",
                provider_id="deepseek",
            )
            emitted_tools: list[ToolCallChunk] = []
            with pytest.raises(ProviderError):
                async for chunk in adapter.stream_answer(
                    [ChatMessage(role="user", content="hi")]
                ):
                    emitted_tools.extend(chunk.tool_calls)
            assert emitted_tools == []


@pytest.mark.asyncio
async def test_a14_max_steps_synthesis_with_tools_none_real_adapter(tmp_path: Path) -> None:
    """A14: max_steps exhaustion sends final request with tools omitted and valid tool history."""
    sqlite_repo, vector_repo, embedder, reranker = await _seed_two_collections(tmp_path)
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        idx = len(captured_payloads)
        if idx <= 2:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": f"call_step_{idx}",
                                            "type": "function",
                                            "function": {
                                                "name": "list_kb_documents",
                                                "arguments": "{}",
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                    {"choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": 5}},
                    "[DONE]",
                ]
            )
        return _sse_response(
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Final grounded summary."},
                            "finish_reason": "stop",
                        }
                    ]
                },
                {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 8}},
                "[DONE]",
            ]
        )

    try:
        async with httpx.AsyncClient(
            base_url="https://api.deepseek.com",
            transport=httpx.MockTransport(handler),
        ) as client:
            adapter = CloudDeepSeekLLMAdapter(
                client=client,
                api_key="sk-test",
                model="deepseek-flash",
            )
            runner = AgenticToolRunner(
                sqlite_repo=sqlite_repo,
                vector_repo=vector_repo,
                embedding_provider=embedder,
                reranker_provider=reranker,
                llm_provider=adapter,
                max_steps=2,
            )
            events = [
                ev
                async for ev in runner.astream_run(
                    question="Loop twice.",
                    collection_id="it_infra_sops",
                )
            ]

        assert len(captured_payloads) == 3
        assert "tools" in captured_payloads[0]
        assert "tools" in captured_payloads[1]
        assert "tools" not in captured_payloads[2]
        _assert_valid_openai_tool_history(captured_payloads[2]["messages"])
        done_ev = next(e for e in events if e.event_type == "done")
        assert done_ev.retries_used == 2
        assert done_ev.prompt_tokens == 110
    finally:
        await sqlite_repo.close()


@pytest.mark.asyncio
async def test_a15_a16_deepseek_thinking_config_and_generic_byok_isolation(tmp_path: Path) -> None:
    """A15/A16: DeepSeek disables thinking for tool turns; generic OpenAI BYOK never gets it."""
    ds_payloads: list[dict[str, Any]] = []
    ds_thinking_payloads: list[dict[str, Any]] = []
    byok_payloads: list[dict[str, Any]] = []

    def ds_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ds_payloads.append(body)
        return _sse_response(
            [
                {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
                "[DONE]",
            ]
        )

    def ds_thinking_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ds_thinking_payloads.append(body)
        if len(ds_thinking_payloads) == 1:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "reasoning_content": "PRIVATE_CHAIN_OF_THOUGHT_XYZ",
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_think_1",
                                            "type": "function",
                                            "function": {
                                                "name": "list_kb_documents",
                                                "arguments": "{}",
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                    "[DONE]",
                ]
            )
        return _sse_response(
            [
                {"choices": [{"index": 0, "delta": {"content": "Done."}, "finish_reason": "stop"}]},
                "[DONE]",
            ]
        )

    def byok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        byok_payloads.append(body)
        return _sse_response(
            [
                {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
                "[DONE]",
            ]
        )

    sqlite_repo, vector_repo, embedder, reranker = await _seed_two_collections(tmp_path)
    try:
        # DeepSeek instantiated via generic OpenAICompatibleLLMAdapter (e.g., main.py / BYOK)
        async with httpx.AsyncClient(
            base_url="https://api.deepseek.com",
            transport=httpx.MockTransport(ds_handler),
        ) as client:
            ds_adapter = OpenAICompatibleLLMAdapter(
                client=client,
                api_key="sk-ds",
                model="deepseek-flash",
                provider_id="cloud_openai_compatible",
            )
            _ = [
                c
                async for c in ds_adapter.stream_answer(
                    [ChatMessage(role="user", content="hi")],
                    tools=[{"type": "function", "function": {"name": "list_kb_documents"}}],
                )
            ]
        assert ds_payloads[0].get("thinking") == {"type": "disabled"}

        # If DeepSeek reasoning_content IS returned (thinking enabled), it replays transiently
        # in the active turn ONLY and NEVER leaks into emitted WorkflowEvents or traces!
        async with httpx.AsyncClient(
            base_url="https://api.deepseek.com",
            transport=httpx.MockTransport(ds_thinking_handler),
        ) as client:
            ds_think = OpenAICompatibleLLMAdapter(
                client=client,
                api_key="sk-ds",
                model="deepseek-flash",
                provider_id="deepseek",
                deepseek_thinking="enabled",
            )
            runner = AgenticToolRunner(
                sqlite_repo=sqlite_repo,
                vector_repo=vector_repo,
                embedding_provider=embedder,
                reranker_provider=reranker,
                llm_provider=ds_think,
                max_steps=3,
            )
            events: list[WorkflowEvent] = [
                ev
                async for ev in runner.astream_run(
                    question="List docs.",
                    collection_id="it_infra_sops",
                )
            ]
        # v3.3.0: explicit adaptive reasoning sends {"type": "enabled"} when opted in
        assert ds_thinking_payloads[0].get("thinking") == {"type": "enabled"}
        second_assistant = next(
            m for m in ds_thinking_payloads[1]["messages"] if m["role"] == "assistant"
        )
        assert second_assistant["reasoning_content"] == "PRIVATE_CHAIN_OF_THOUGHT_XYZ"
        serialized_events = json.dumps([e.model_dump() for e in events])
        assert "PRIVATE_CHAIN_OF_THOUGHT_XYZ" not in serialized_events

        # Generic OpenAI-compatible BYOK (e.g., api.openai.com) gets ZERO DeepSeek fields
        async with httpx.AsyncClient(
            base_url="https://api.openai.com/v1",
            transport=httpx.MockTransport(byok_handler),
        ) as client:
            byok_adapter = OpenAICompatibleLLMAdapter(
                client=client,
                api_key="sk-oa",
                model="gpt-4o-mini",
                provider_id="openai",
            )
            _ = [
                c
                async for c in byok_adapter.stream_answer(
                    [
                        ChatMessage(role="user", content="hi"),
                        ChatMessage(
                            role="assistant",
                            content="",
                            tool_calls=[
                                ToolCallChunk(
                                    id="c1",
                                    name="list_kb_documents",
                                    arguments_json="{}",
                                )
                            ],
                            reasoning_content="SHOULD_BE_DROPPED",
                        ),
                        ChatMessage(
                            role="tool",
                            tool_call_id="c1",
                            name="list_kb_documents",
                            content="{}",
                        ),
                    ],
                    tools=[{"type": "function", "function": {"name": "list_kb_documents"}}],
                )
            ]
        assert "thinking" not in byok_payloads[0]
        assert "reasoning_content" not in json.dumps(byok_payloads[0])
    finally:
        await sqlite_repo.close()


@pytest.mark.asyncio
async def test_a17_ollama_anthropic_gemini_remain_compatible() -> None:
    """A17: adding optional ChatMessage fields never pollutes Ollama or breaks Anthropic/Gemini."""
    ollama_bodies: list[dict[str, Any]] = []
    anthropic_bodies: list[dict[str, Any]] = []

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        ollama_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            content=b'{"message":{"role":"assistant","content":"ok"},"done":true}\n',
        )

    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        anthropic_bodies.append(json.loads(request.content.decode("utf-8")))
        sse_bytes = (
            b'data: {"type":"content_block_delta","index":0,'
            b'"delta":{"type":"text_delta","text":"ok"}}\n\n'
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_bytes,
        )

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b'data: {"candidates":[{"content":{"parts":[{"text":"ok"}]}}]}\n\n',
        )

    async with httpx.AsyncClient(
        base_url="http://mock-ollama/v1", transport=httpx.MockTransport(ollama_handler)
    ) as client:
        ollama = LocalOnPremLLMAdapter(client=client, model="qwen-test")
        _ = [c async for c in ollama.stream_answer([ChatMessage(role="user", content="hi")])]
    assert set(ollama_bodies[0]["messages"][0].keys()) == {"role", "content"}

    async with httpx.AsyncClient(
        base_url="https://api.anthropic.com", transport=httpx.MockTransport(anthropic_handler)
    ) as client:
        anth = AnthropicLLMAdapter(client=client, api_key="sk-ant-test")
        _ = [
            c
            async for c in anth.stream_answer(
                [
                    ChatMessage(role="user", content="hi"),
                    ChatMessage(
                        role="assistant",
                        content="",
                        tool_calls=[
                            ToolCallChunk(id="tu_1", name="list_kb_documents", arguments_json="{}")
                        ],
                    ),
                    ChatMessage(
                        role="tool",
                        tool_call_id="tu_1",
                        name="list_kb_documents",
                        content="{}",
                    ),
                ]
            )
        ]
    assert anthropic_bodies[0]["messages"][1]["content"][0]["type"] == "tool_use"
    assert anthropic_bodies[0]["messages"][1]["content"][0]["id"] == "tu_1"

    async with httpx.AsyncClient(
        base_url="https://generativelanguage.googleapis.com",
        transport=httpx.MockTransport(gemini_handler),
    ) as client:
        gem = GeminiLLMAdapter(client=client, api_key="AIzaTestKey123456")
        chunks = [c async for c in gem.stream_answer([ChatMessage(role="user", content="hi")])]
    assert "".join(c.delta for c in chunks) == "ok"

    # Registry preserves preset deepseek
    from app.providers.registry import BYOKProviderOverride

    reg = LLMProviderRegistry(default_providers={})
    cfg = reg.resolve_override_config(
        BYOKProviderOverride(api_key="sk-ds", provider="deepseek")
    )
    assert cfg.base_url == "https://api.deepseek.com"


@pytest.mark.asyncio
async def test_a18_redacted_http_400_diagnostics_without_blind_retry() -> None:
    """A18: HTTP 400 captures bounded redacted error detail and is never retried."""
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": "invalid_request_error",
                    "type": "invalid_request_error",
                    "message": (
                        "messages with role 'tool' must follow tool_calls; "
                        "leaked key sk-secret1234567890"
                    ),
                }
            },
        )

    async with httpx.AsyncClient(
        base_url="https://api.deepseek.com",
        transport=httpx.MockTransport(handler),
    ) as client:
        adapter = CloudDeepSeekLLMAdapter(
            client=client,
            api_key="sk-secret1234567890",
            model="deepseek-flash",
            max_retries=2,
            retry_base_delay_seconds=0.0,
        )
        with pytest.raises(ProviderError) as exc_info:
            async for _ in adapter.stream_answer([ChatMessage(role="user", content="hi")]):
                pass

    assert attempts["count"] == 1
    err = exc_info.value
    assert err.upstream_status == 400
    assert "sk-secret1234567890" not in err.message
    assert "tool_calls" in err.message
    assert isinstance(err.detail, dict)
    assert err.detail.get("error_category") == "bad_request"


@pytest.mark.asyncio
async def test_a21_a22_quota_single_charge_for_agentic_and_fast_rag_unaffected(
    tmp_path: Path,
) -> None:
    """A21/A22: multi-step Agentic query consumes exactly 1 quota; Fast RAG still works."""
    sqlite_repo, vector_repo, embedder, reranker = await _seed_two_collections(tmp_path)
    agentic_calls = {"n": 0}

    def ds_handler(request: httpx.Request) -> httpx.Response:
        agentic_calls["n"] += 1
        body = json.loads(request.content.decode("utf-8"))
        if body.get("tools") and agentic_calls["n"] == 1:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_q1",
                                            "type": "function",
                                            "function": {
                                                "name": "hybrid_search",
                                                "arguments": '{"query":"Tier-1 RPO"}',
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                    {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10}},
                    "[DONE]",
                ]
            )
        return _sse_response(
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Tier-1 RPO <= 15 minutes [S1]."},
                            "finish_reason": "stop",
                        }
                    ]
                },
                {"choices": [], "usage": {"prompt_tokens": 200, "completion_tokens": 15}},
                "[DONE]",
            ]
        )

    async with httpx.AsyncClient(
        base_url="https://api.deepseek.com",
        transport=httpx.MockTransport(ds_handler),
    ) as client:
        ds_adapter = CloudDeepSeekLLMAdapter(
            client=client,
            api_key="sk-test",
            model="deepseek-flash",
        )
        settings = Settings(
            _env_file=None,
            sqlite_url=f"sqlite+aiosqlite:///{(tmp_path / 'a21.db').as_posix()}",
            public_demo_mode=True,
            public_demo_readonly_kb=True,
            studio_dev_pin="123456",
            studio_session_secret="secret-for-v323-quota-0123456789abcdef",
            default_inference_mode="CLOUD_API",
            server_local_llm_enabled=False,
            rate_limit_queries_per_hour=5,
            rate_limit_queries_per_day=10,
        )
        app = create_app(
            settings,
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=reranker,
            llm_providers={"CLOUD_API": ds_adapter},
        )
        async with app.router.lifespan_context(app):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as api:
                r_agent = await api.post(
                    "/api/v1/chat/stream",
                    json={
                        "collection_id": "it_infra_sops",
                        "question": "What is Tier-1 RPO?",
                        "inference_mode": "CLOUD_API",
                        "rag_mode": "agentic",
                    },
                )
                assert r_agent.status_code == 200
                assert r_agent.headers["X-RateLimit-Remaining-Hour"] == "4"
                assert r_agent.headers["X-RateLimit-Remaining-Day"] == "9"
                ev_agent = _parse_sse(r_agent.text)
                assert not any(n == "error" for n, _ in ev_agent)
                assert any(n == "done" for n, _ in ev_agent)

                # Fast RAG remains unaffected
                r_fast = await api.post(
                    "/api/v1/chat/stream",
                    json={
                        "collection_id": "it_infra_sops",
                        "question": "What is Tier-1 RTO?",
                        "inference_mode": "CLOUD_API",
                        "rag_mode": "fast",
                    },
                )
                assert r_fast.status_code == 200
                assert r_fast.headers["X-RateLimit-Remaining-Hour"] == "3"
                ev_fast = _parse_sse(r_fast.text)
                assert not any(n == "error" for n, _ in ev_fast)
                assert any(n == "done" for n, _ in ev_fast)


# ============================================================================
# R4 CONVERSATION ROUTING & RARA RESPONSE REGRESSION SUITE
# ============================================================================

_PURE_CAPABILITY_EN = [
    "What can you help me with?",
    "What can you help with?",
    "What can you do for me?",
    "What are you able to do?",
    "What are you capable of?",
    "How can you assist me?",
    "What can I ask you?",
    "What kind of questions can I ask?",
    "Can you help me?",
    "Tell me about your capabilities.",
    "hello. tell me about your definitive capabilities.",
    "What do you support?",
    "Hi, what can you help me with?",
    "Hello Rara, how can you assist me?",
    "Can you tell me what you can do?",
    "  WHAT'RE   you capable of??  ",
    "tell me about your core capabilities please!",
]

_PURE_CAPABILITY_MS = [
    "Apa yang awak boleh bantu?",
    "Apa yang kau boleh bantu?",
    "Apa yang boleh saya tanya?",
    "Boleh bantu saya?",
    "Awak boleh buat apa?",
    "Apa fungsi awak?",
    "Hi Rara, boleh explain awak boleh buat apa?",
]


@pytest.mark.parametrize("query", _PURE_CAPABILITY_EN)
def test_r4_pure_capability_variants_en_route_deterministically(query: str) -> None:
    dec = decide_conversation_action(query, scope="auto", chat_history=[])
    assert dec.action in {"product_help", "identity"}, f"query={query!r} got {dec}"
    assert dec.needs_evidence is False
    assert dec.intent_route == "direct"
    assert dec.language == "en"


@pytest.mark.parametrize("query", _PURE_CAPABILITY_MS)
def test_r4_pure_capability_variants_ms_route_deterministically(query: str) -> None:
    dec = decide_conversation_action(query, scope="auto", chat_history=[])
    assert dec.action in {"product_help", "identity"}, f"query={query!r} got {dec}"
    assert dec.needs_evidence is False
    assert dec.intent_route == "direct"
    assert dec.language == "ms", f"query={query!r} got lang={dec.language}"


_DOMAIN_AND_MIXED_CASES = [
    ("Can you help me calculate overtime?", "retrieve", True),
    ("Can you help me with disaster recovery?", "retrieve", True),
    ("How can you help me understand the overtime policy?", "retrieve", True),
    ("What can you help me with regarding HR policies?", "retrieve", True),
    ("Hi, what is the Tier-1 RTO?", "retrieve", True),
    ("What can I claim for public holiday overtime?", "retrieve", True),
    ("Who are you and what is the overtime rate?", "mixed", True),
    ("Can you explain what the document says?", "retrieve", True),
    ("Boleh bantu saya tentang OT cuti umum?", "retrieve", True),
    ("Awak boleh bantu kira overtime saya?", "retrieve", True),
    ("Can you compare Tier-1 and Tier-3?", "retrieve", True),
]


@pytest.mark.parametrize("query,expected_action,expected_evidence", _DOMAIN_AND_MIXED_CASES)
def test_r4_domain_and_mixed_questions_are_never_swallowed(
    query: str, expected_action: str, expected_evidence: bool
) -> None:
    dec = decide_conversation_action(query, scope="auto", chat_history=[])
    assert dec.action == expected_action, f"query={query!r} got {dec}"
    assert dec.needs_evidence is expected_evidence


def test_r4_contextual_followups_preserve_prior_grounded_context() -> None:
    history = [
        ChatMessage(role="user", content="What are Tier-1 RPO and RTO?"),
        ChatMessage(role="assistant", content="Tier-1 RPO <= 15m and RTO <= 60m [1]."),
    ]
    d_tier3 = decide_conversation_action(
        "What about Tier-3?", scope="auto", chat_history=history, has_prior_grounded_answer=True
    )
    assert d_tier3.action == "followup"
    assert d_tier3.needs_evidence is True

    d_trans = decide_conversation_action(
        "Can you translate the previous answer?",
        scope="auto",
        chat_history=history,
        has_prior_grounded_answer=True,
    )
    assert d_trans.action == "explain_previous"
    assert d_trans.needs_evidence is True

    d_again = decide_conversation_action(
        "Explain that again.",
        scope="auto",
        chat_history=history,
        has_prior_grounded_answer=True,
    )
    assert d_again.action == "explain_previous"
    assert d_again.needs_evidence is True

    # Pure capability query stays product_help even after grounded OR help history
    d_cap_after_grounded = decide_conversation_action(
        "What can you help me with?",
        scope="auto",
        chat_history=history,
        has_prior_grounded_answer=True,
    )
    assert d_cap_after_grounded.action == "product_help"
    assert d_cap_after_grounded.needs_evidence is False

    help_history = [
        ChatMessage(role="user", content="Hi"),
        ChatMessage(role="assistant", content="Hi! I'm Rara, your bilingual document assistant."),
    ]
    d_cap_after_help = decide_conversation_action(
        "hello. tell me about your definitive capabilities.",
        scope="auto",
        chat_history=help_history,
        has_prior_grounded_answer=False,
    )
    assert d_cap_after_help.action == "product_help"
    assert d_cap_after_help.needs_evidence is False


@pytest.mark.asyncio
async def test_r4_end_to_end_both_modes_zero_quota_zero_retrieval_and_histories(
    tmp_path: Path,
) -> None:
    """R4: both Fast RAG & Agentic Tools return Rara with 0 LLM/embed/vector/rerank/quota."""
    sqlite_repo, vector_repo, embedder, reranker = await _seed_two_collections(tmp_path)
    llm_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        llm_calls["n"] += 1
        return _sse_response(
            [
                {"choices": [{"index": 0, "delta": {"content": "should not run"}}]},
                "[DONE]",
            ]
        )

    async with httpx.AsyncClient(
        base_url="https://api.deepseek.com", transport=httpx.MockTransport(handler)
    ) as client:
        ds = CloudDeepSeekLLMAdapter(client=client, api_key="sk-test", model="deepseek-flash")
        settings = Settings(
            _env_file=None,
            sqlite_url=f"sqlite+aiosqlite:///{(tmp_path / 'r4_e2e.db').as_posix()}",
            public_demo_mode=True,
            public_demo_readonly_kb=True,
            studio_dev_pin="123456",
            studio_session_secret="secret-for-v323-r4-0123456789abcdef",
            default_inference_mode="CLOUD_API",
            server_local_llm_enabled=False,
            rate_limit_queries_per_hour=10,
            rate_limit_queries_per_day=25,
        )
        app = create_app(
            settings,
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedder,
            reranker_provider=reranker,
            llm_providers={"CLOUD_API": ds},
        )
        async with app.router.lifespan_context(app):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as api:
                embedder.dense_calls = 0
                vector_repo.search_calls.clear()
                reranker.rerank_calls = 0

                for rag_mode, q in [
                    ("fast", "What can you help me with?"),
                    ("agentic", "What can you help me with?"),
                    ("agentic", "hello. tell me about your definitive capabilities."),
                    ("fast", "hello. tell me about your definitive capabilities."),
                ]:
                    resp = await api.post(
                        "/api/v1/chat/stream",
                        json={
                            "collection_id": "auto",
                            "question": q,
                            "inference_mode": "CLOUD_API",
                            "rag_mode": rag_mode,
                        },
                    )
                    assert resp.status_code == 200
                    assert resp.headers["X-RateLimit-Remaining-Hour"] == "10"
                    assert resp.headers["X-RateLimit-Remaining-Day"] == "25"
                    evs = _parse_sse(resp.text)
                    text = "".join(p["delta"] for n, p in evs if n == "token")
                    done = [p for n, p in evs if n == "done"][0]
                    assert done["conversation_action"] == "product_help"
                    assert done["refusal_triggered"] is False
                    assert "Rara" in text
                    assert "collection(s)" not in text
                    assert "document(s)" not in text
                    assert "byok" not in text.lower()
                    assert "upload" not in text.lower()
                    assert "2 documents" in text
                    assert "2 collections" in text

                assert llm_calls["n"] == 0
                assert embedder.dense_calls == 0
                assert len(vector_repo.search_calls) == 0
                assert reranker.rerank_calls == 0


def test_r4_rara_copy_singular_plural_and_empty_collections() -> None:
    dec = decide_conversation_action("What can you help me with?", scope="auto")
    caps_empty = RuntimeCapabilities(
        app_version="3.2.3",
        public_demo_mode=True,
        public_demo_readonly_kb=True,
        can_upload_documents=False,
        can_manage_kb=False,
        studio_requires_auth=True,
        studio_authorized=False,
        server_local_configured=False,
        server_cloud_configured=True,
        default_inference_mode="CLOUD_API",
        accessible_collections=[],
    )
    reply_empty = build_deterministic_reply(dec, caps_empty)
    assert "collection(s)" not in reply_empty
    assert "document(s)" not in reply_empty
    assert "no document collections" in reply_empty.lower()
    assert "disaster recovery" not in reply_empty.lower()

    caps_one = caps_empty.model_copy(
        update={
            "accessible_collections": [
                AccessibleCollectionSummary(
                    id="custom_sales", name="Sales Playbook", document_count=1
                )
            ]
        }
    )
    reply_one = build_deterministic_reply(dec, caps_one)
    assert "1 document" in reply_one and "1 documents" not in reply_one
    assert "1 collection" in reply_one and "1 collections" not in reply_one
    assert "Sales Playbook" in reply_one
    assert "collection(s)" not in reply_one
    assert "document(s)" not in reply_one
    assert "disaster recovery" not in reply_one.lower()
