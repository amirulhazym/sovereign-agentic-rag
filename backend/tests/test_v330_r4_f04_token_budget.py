"""R4 F04 mandatory offline regression suite for cumulative token budget preflight & ledger."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.agents.agentic_runner import AgenticToolRunner
from app.agents.token_budget import TokenBudgetLedger, estimate_serialized_input_bound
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


async def _seed_one(tmp_path: Path, name: str):
    db = tmp_path / name
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{db.as_posix()}")
    await repo.init_schema()
    vec = InMemoryVectorRepository()
    emb = FakeEmbeddingProvider()
    await repo.create_collection(
        CollectionCreate(id="hr_col", name="HR", description="OT", is_seeded=True)
    )
    await repo.create_document(
        DocumentCreate(
            doc_id="ot_doc",
            collection_id="hr_col",
            filename="ot.md",
            doc_type="md",
            language="en",
            content_hash=f"h_{name}",
        )
    )
    p = ParentChunkRecord(
        parent_id="p1",
        doc_id="ot_doc",
        collection_id="hr_col",
        filename="ot.md",
        page_number=1,
        section_header="OT",
        breadcrumb="OT",
        content="Overtime rate is 1.5x.",
        token_count=6,
    )
    await repo.upsert_parent_chunks([p])
    await repo.update_document_status("ot_doc", DocumentStatus.READY, page_count=1, chunk_count=1)
    await vec.upsert_chunks(
        [
            VectorChunkUpsert(
                chunk=ChildChunkRecord(
                    child_id="c1",
                    parent_id="p1",
                    doc_id="ot_doc",
                    collection_id="hr_col",
                    filename="ot.md",
                    page_number=1,
                    language="en",
                    doc_type="md",
                    breadcrumb="OT",
                    content=p.content,
                ),
                dense_vector=(await emb.embed_dense([p.content]))[0],
                sparse_vector=(await emb.embed_sparse([p.content]))[0],
            )
        ]
    )
    return repo, vec, emb, p


def test_f04_ledger_arithmetic_cases() -> None:
    # 16,000 total, 15,000 settled, 2,000 next input -> NO CALL
    led = TokenBudgetLedger(request_budget=16000, settled_usage=15000, min_viable_output=32)
    d1 = led.preflight_and_reserve(
        stage="s1", messages=[], tools=None, policy_output_cap=768, explicit_input_bound=2000
    )
    assert d1.allowed is False
    assert d1.output_cap == 0
    assert d1.reason == "execution_budget_exhausted"

    # 1,000 remaining, 600 bounded input -> at most 400 output
    led2 = TokenBudgetLedger(request_budget=16000, settled_usage=15000, min_viable_output=32)
    d2 = led2.preflight_and_reserve(
        stage="s2", messages=[], tools=None, policy_output_cap=768, explicit_input_bound=600
    )
    assert d2.allowed is True
    assert d2.output_cap == 400
    assert d2.reserved_tokens == 1000
    assert led2.remaining == 0

    # Release unsent restores reservation
    led2.release_unsent(d2.reservation_id)
    assert led2.remaining == 1000

    # Missing usage retains conservative reservation (15000 initial + 1000 retained = 16000)
    d3 = led2.preflight_and_reserve(
        stage="s3", messages=[], tools=None, policy_output_cap=768, explicit_input_bound=600
    )
    led2.settle(d3.reservation_id, prompt_tokens=0, completion_tokens=0, usage_reported=False)
    assert led2.settled_usage == 16000
    assert led2.remaining == 0

    # Exact fit and cached input still counts toward total volume
    led3 = TokenBudgetLedger(request_budget=500, min_viable_output=100)
    d4 = led3.preflight_and_reserve(
        stage="fit", messages=[], tools=None, policy_output_cap=200, explicit_input_bound=300
    )
    assert d4.allowed is True and d4.output_cap == 200
    led3.settle(
        d4.reservation_id,
        prompt_tokens=300,
        completion_tokens=200,
        cached_input_tokens=250,
        usage_reported=True,
    )
    assert led3.settled_usage == 500
    assert led3.remaining == 0


def test_f04_tool_schema_increases_input_bound() -> None:
    msgs = [ChatMessage(role="user", content="Hello")]
    b_no_tools, _ = estimate_serialized_input_bound(msgs, tools=None)
    b_with_tools, _ = estimate_serialized_input_bound(
        msgs, tools=[{"type": "function", "function": {"name": "search", "description": "x" * 900}}]
    )
    assert b_with_tools > b_no_tools + 250


@pytest.mark.asyncio
async def test_f04_first_call_oversize_makes_zero_calls(tmp_path: Path) -> None:
    repo, vec, emb, _ = await _seed_one(tmp_path, "f04_first.db")

    class _Spy:
        calls = 0

        async def ping(self) -> bool:
            return True

        async def generate_structured(self, m: Any, s: Any) -> Any:
            raise NotImplementedError

        async def stream_answer(self, messages: Any, **kwargs: Any):
            self.calls += 1
            yield StreamChunk(delta="bad")
            yield StreamChunk(delta="", is_final=True, prompt_tokens=1, completion_tokens=1)

    spy = _Spy()
    runner = AgenticToolRunner(
        sqlite_repo=repo,
        vector_repo=vec,
        embedding_provider=emb,
        reranker_provider=FakeRerankerProvider(),
        llm_provider=spy,
        max_steps=2,
    )
    events = [
        ev
        async for ev in runner.astream_run(
            question="policy " * 400,
            collection_id="hr_col",
            requested_scope="hr_col",
            total_token_budget=500,
            max_output_tokens=768,
        )
    ]
    done = next(ev for ev in events if ev.event_type == "done")
    assert spy.calls == 0
    assert done.refusal_triggered is True
    assert done.refusal_reason == "execution_budget_exhausted"
    await repo.close()


@pytest.mark.asyncio
async def test_f04_empty_final_with_collected_parents_reports_budget_exhausted(
    tmp_path: Path,
) -> None:
    repo, vec, emb, p = await _seed_one(tmp_path, "f04_ev.db")

    class _RR(FakeRerankerProvider):
        async def rerank(self, query: str, parents: list[ParentChunkRecord], top_k: int = 5):
            return [ScoredParent(parent=p, score=0.95)]

    class _ToolThenExhaust:
        def __init__(self) -> None:
            self.calls = 0
            self.max_tokens_seen: list[int | None] = []

        async def ping(self) -> bool:
            return True

        async def generate_structured(self, m: Any, s: Any) -> Any:
            raise NotImplementedError

        async def stream_answer(
            self,
            messages: Any,
            *,
            tools: Any = None,
            reasoning_mode: Any = None,
            reasoning_effort: Any = None,
            max_output_tokens: int | None = None,
        ):
            self.calls += 1
            self.max_tokens_seen.append(max_output_tokens)
            yield StreamChunk(
                delta="",
                tool_calls=[
                    ToolCallChunk(
                        id="tc1", name="hybrid_search", arguments_json='{"query":"overtime"}'
                    )
                ],
            )
            yield StreamChunk(
                delta="",
                is_final=True,
                prompt_tokens=2000,
                completion_tokens=1500,
                usage_reported=True,
            )

    llm = _ToolThenExhaust()
    led = TokenBudgetLedger(request_budget=3600, min_viable_output=32)
    runner = AgenticToolRunner(
        sqlite_repo=repo,
        vector_repo=vec,
        embedding_provider=emb,
        reranker_provider=_RR(),
        llm_provider=llm,
        max_steps=1,
    )
    events = [
        ev
        async for ev in runner.astream_run(
            question="What is overtime?",
            collection_id="hr_col",
            requested_scope="hr_col",
            max_output_tokens=768,
            budget_ledger=led,
        )
    ]
    done = next(ev for ev in events if ev.event_type == "done")
    # Tool collected parents, then final synthesis preflight blocked (overrun halt or exhaustion)!
    assert llm.calls == 1
    assert done.refusal_triggered is True
    assert done.refusal_reason in {"execution_budget_exhausted", "execution_budget_overrun_halt"}
    assert done.refusal_reason != "no_evidence"
    assert "after gathering document evidence" in done.answer.lower()
    assert done.truncated is False
    assert led.entries[0].settled_tokens == 3500
    assert led.overrun_observed is True
    await repo.close()


@pytest.mark.asyncio
async def test_f04_unsupported_cap_fails_closed(tmp_path: Path) -> None:
    repo, vec, emb, _ = await _seed_one(tmp_path, "f04_nocap.db")

    class _NoCapLLM:
        calls = 0

        async def ping(self) -> bool:
            return True

        async def generate_structured(self, m: Any, s: Any) -> Any:
            raise NotImplementedError

        async def stream_answer(self, messages: Any):
            self.calls += 1
            yield StreamChunk(delta="nope")

    llm = _NoCapLLM()
    runner = AgenticToolRunner(
        sqlite_repo=repo,
        vector_repo=vec,
        embedding_provider=emb,
        reranker_provider=FakeRerankerProvider(),
        llm_provider=llm,
        max_steps=2,
    )
    events = [
        ev
        async for ev in runner.astream_run(
            question="Check OT",
            collection_id="hr_col",
            requested_scope="hr_col",
            require_output_cap_support=True,
        )
    ]
    done = next(ev for ev in events if ev.event_type == "done")
    assert llm.calls == 0
    assert done.refusal_reason == "execution_budget_cap_unsupported"
    await repo.close()


@pytest.mark.parametrize("prompt,output,remaining", [(0, 100, 300), (500, 0, 100), (0, 0, 0)])
def test_partial_usage_retains_missing_component(
    prompt: int, output: int, remaining: int
) -> None:
    ledger = TokenBudgetLedger(request_budget=1000)
    call = ledger.preflight_and_reserve(
        stage="tool", messages=[], tools=None, policy_output_cap=400, explicit_input_bound=600
    )
    for _ in range(2):
        ledger.settle(call.reservation_id, prompt_tokens=prompt,
                      completion_tokens=output, usage_reported=True)
    assert ledger.remaining == remaining
