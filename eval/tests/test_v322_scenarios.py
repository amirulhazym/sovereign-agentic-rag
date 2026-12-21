"""Validation & contract tests for the 300-scenario v3.2.2 bilingual evaluation suite.

Strictly verifies zero `backend/` imports inside `eval/`, exact 300 scenario count,
all 14 category targets, zero semantic-group split leakage, R001-R051 coverage,
and offline HTTP/metrics aggregation via ASGI/mocked httpx transport.
"""

from __future__ import annotations

import ast
from pathlib import Path

import httpx
import pytest

from eval_harness.v322_suite import (
    CATEGORY_TARGETS,
    ScenarioExecutionRecord,
    compute_v322_metrics,
    execute_http_scenarios,
    load_v322_scenarios,
    validate_v322_dataset,
)

EVAL_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = EVAL_ROOT / "datasets" / "v322_conversation_scenarios.jsonl"


def test_v322_dataset_has_300_unique_scenarios_and_zero_split_leakage() -> None:
    """Confirm 300 scenarios, exact 14 category quotas, frozen splits, and R001-R051 coverage."""
    scenarios = load_v322_scenarios(DATASET_PATH)
    report = validate_v322_dataset(scenarios)
    assert report["valid"], f"Dataset validation failed: {report['errors']}"
    assert report["total_scenarios"] == 300
    assert report["starter_case_count"] == 51
    assert report["category_counts"] == CATEGORY_TARGETS
    assert report["split_counts"]["dev"] >= 180
    assert report["split_counts"]["held_out"] >= 80


def test_original_golden_datasets_remain_intact() -> None:
    """Keep the original 36-question and 18-question datasets unmodified."""
    g36 = (EVAL_ROOT / "datasets" / "golden_dataset.jsonl").read_text(encoding="utf-8").splitlines()
    g18 = (
        (EVAL_ROOT / "datasets" / "golden_dataset_v32_multiformat.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len([ln for ln in g36 if ln.strip()]) == 36
    assert len([ln for ln in g18 if ln.strip()]) == 18


def test_eval_subproject_has_zero_backend_imports() -> None:
    """Enforce strict architectural isolation: no `app.*` or `backend.*` imports inside `eval/`."""
    violations: list[str] = []
    for py_file in (EVAL_ROOT / "eval_harness").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "app" or alias.name.startswith(("app.", "backend.")):
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "app" or node.module.startswith(("app.", "backend.")):
                    violations.append(f"{py_file.name}: from {node.module}")
    assert not violations, f"Disallowed backend imports in eval/: {violations}"


@pytest.mark.asyncio
async def test_execute_http_scenarios_and_metrics_with_mock_transport() -> None:
    """Verify SSE parsing, confusion matrix, false-direct, false-refusal, and Recall@k."""
    scenarios = load_v322_scenarios(DATASET_PATH)
    subset = [sc for sc in scenarios if sc.starter_case_id in {"R001", "R008", "R039", "R045"}]
    assert len(subset) == 4

    def _handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content.decode("utf-8"))
        q = body["question"].lower()
        if "tell me about you" in q:
            sse = (
                'event: token\ndata: {"delta": "I am Rara, your Agentic RAG."}\n\n'
                'event: citations\ndata: {"sources": [], "citation_mode": "none"}\n\n'
                'event: done\ndata: {"session_id": "s1", "intent_route": "direct", '
                '"conversation_action": "product_help", "refusal_triggered": false, '
                '"prompt_tokens": 0, "completion_tokens": 0}\n\n'
            )
        elif "weather" in q:
            sse = (
                'event: token\ndata: {"delta": "No web search supported."}\n\n'
                'event: citations\ndata: {"sources": [], "citation_mode": "none"}\n\n'
                'event: done\ndata: {"session_id": "s2", "intent_route": "direct", '
                '"conversation_action": "out_of_scope", "refusal_triggered": false, '
                '"prompt_tokens": 0, "completion_tokens": 0}\n\n'
            )
        elif "overtime" in q:
            sse = (
                'event: token\ndata: {"delta": "Weekday OT is 1.5x and '
                'Public Holiday is 2.0x [1]."}\n\n'
                'event: citations\ndata: {"sources": [{"filename": '
                '"hr_employment_and_overtime_policy_my.md", "page": 2}], '
                '"citation_mode": "inline"}\n\n'
                'event: done\ndata: {"session_id": "s3", "intent_route": "single_collection", '
                '"conversation_action": "retrieve", "refusal_triggered": false, '
                '"prompt_tokens": 250, "completion_tokens": 25}\n\n'
            )
        else:
            sse = (
                'event: token\ndata: {"delta": "Tier-1 RPO <= 5 minutes, '
                'RTO <= 15 minutes [1]."}\n\n'
                'event: citations\ndata: {"sources": [{"filename": '
                '"disaster_recovery_failover_runbook.md", "page": 1}], '
                '"citation_mode": "inline"}\n\n'
                'event: done\ndata: {"session_id": "s4", "intent_route": "single_collection", '
                '"conversation_action": "retrieve", "refusal_triggered": false, '
                '"prompt_tokens": 300, "completion_tokens": 30}\n\n'
            )
        return httpx.Response(200, text=sse, headers={"X-Visitor-Token": "tok-test"})

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport, base_url="http://mock") as client:
        records, summary = await execute_http_scenarios(
            subset,
            base_url="http://mock",
            recall_k=3,
            billed_inference=False,
            http_client=client,
        )

    assert len(records) == 4
    assert summary.action_accuracy == 1.0
    assert summary.false_direct_rate == 0.0
    assert summary.false_refusal_rate == 0.0
    assert summary.citation_hit_at_k == 1.0
    assert summary.doc_page_exact_match_rate == 1.0
    assert summary.retrieval_recall_at_k is None
    assert summary.citation_entailment_rate is None
    assert summary.billed_cost_usd is None
    assert summary.estimated_cost_usd > 0.0


def test_compute_metrics_flags_false_direct_and_false_refusal() -> None:
    """Confirm release-gate error rates catch false-direct and false-refusal regressions."""
    recs = [
        ScenarioExecutionRecord(
            scenario_id="S001",
            category="natural_document_qa",
            split="dev",
            rag_mode="fast",
            expected_action="retrieve",
            observed_action="direct",
            action_matched=False,
            is_answerable=True,
            refusal_triggered=False,
            elapsed_ms=12.0,
        ),
        ScenarioExecutionRecord(
            scenario_id="S002",
            category="natural_document_qa",
            split="held_out",
            rag_mode="fast",
            expected_action="retrieve",
            observed_action="refusal",
            action_matched=False,
            is_answerable=True,
            refusal_triggered=True,
            elapsed_ms=25.0,
        ),
    ]
    summary = compute_v322_metrics(recs, unique_scenarios_in_dataset=300, recall_k=3)
    assert summary.false_direct_count == 1
    assert summary.false_direct_rate == 0.5
    assert summary.false_refusal_count == 1
    assert summary.false_refusal_rate == 0.5
