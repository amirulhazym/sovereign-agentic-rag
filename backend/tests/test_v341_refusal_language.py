"""RC3 bilingual deterministic refusal regressions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agents.routing.scope import OUT_OF_SCOPE_TEMPLATE_EN, OUT_OF_SCOPE_TEMPLATE_MS
from app.core.config import Settings
from app.main import create_app
from app.providers.base import FakeLLMProvider
from app.providers.embeddings import FakeEmbeddingProvider, FakeRerankerProvider
from app.repositories.qdrant_repo import InMemoryVectorRepository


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


@pytest.mark.parametrize("mode", ["fast", "agentic"])
@pytest.mark.parametrize("routing", ["hybrid", "semantic_first"])
def test_refusal_language(tmp_path: Path, mode: str, routing: str) -> None:
    llm = FakeLLMProvider()
    app = create_app(
        settings=Settings(
            sqlite_url=f"sqlite+aiosqlite:///{tmp_path / 'refusal.db'}",
            default_inference_mode="CLOUD_API",
            public_demo_mode=True,
            semantic_routing_mode=routing,
        ),
        vector_repo=InMemoryVectorRepository(),
        embedding_provider=FakeEmbeddingProvider(),
        reranker_provider=FakeRerankerProvider(),
        llm_providers={"CLOUD_API": llm},
    )
    with TestClient(app) as client:
        for question, expected in [
            ("Boleh buatkan skrip Python untuk kira recovery time?", OUT_OF_SCOPE_TEMPLATE_MS),
            ("Write a Python function to calculate recovery time", OUT_OF_SCOPE_TEMPLATE_EN),
        ]:
            res = client.post(
                "/api/v1/chat/stream",
                json={
                    "collection_id": "auto",
                    "question": question,
                    "rag_mode": mode,
                },
            )
            assert res.status_code == 200
            events = _parse_sse(res.text)
            assert "".join(p["delta"] for n, p in events if n == "token") == expected
            stats = next(p["telemetry"] for n, p in events if n == "done")
            assert stats["provider_call_count"] == stats["tool_call_count"] == 0
            assert not stats.get("retrieval_ms") and not stats["quota_consumed"]
            assert not llm.calls
