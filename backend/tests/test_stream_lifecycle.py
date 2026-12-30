import asyncio

import pytest

from app.api.v1.routers.chat import _heartbeat


@pytest.mark.asyncio
async def test_cancel_during_tool_wait_closes_generator():
    stopped = asyncio.Event()

    async def events():
        try:
            await asyncio.Event().wait()
            yield "never"
        finally:
            stopped.set()

    stream = _heartbeat(events(), interval=0.01)
    assert (await anext(stream)).startswith(":")
    await stream.aclose()
    assert stopped.is_set()


def test_public_trace_uses_only_executed_names():
    from types import SimpleNamespace

    from app.services.studio_projection import extract_public_tool_names

    trace = SimpleNamespace(
        attempts=[
            {
                "grader_reason": "hybrid_search unavailable",
                "rewritten_queries": ["list_kb_documents(secret)"],
                "executed_tools": ["read_document_section", "forbidden"],
            }
        ]
    )
    assert extract_public_tool_names(trace) == ["read_document_section"]


@pytest.mark.parametrize("backend", ["sqlite", "redis"])
async def test_cancel_reservation_once(backend):
    from unittest.mock import AsyncMock

    from app.core.rate_limiter import TurnUsageLedger

    ledger = TurnUsageLedger(usage_id="cancel")
    ledger.record_stage_reservation(
        stage="agentic", reservation_id=backend + ":1", reserved_usd=0.001
    )
    store = AsyncMock()
    kwargs = {"redis_quota_store": store} if backend == "redis" else {}
    await asyncio.gather(*(ledger.settle_interrupted(store, **kwargs) for _ in range(2)))
    method = store.reconcile_stage_spend if backend == "redis" else store.asettle_spend
    assert method.await_count == 1 and ledger.reconciled
