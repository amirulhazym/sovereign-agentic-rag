"""Unit tests for the reusable v3.4.1 scenario acceptance framework."""
from __future__ import annotations

from app.services.acceptance import ScenarioExpectation, evaluate_scenario_receipt


def test_sanitized_broken_agentic_receipt_fails_as_fail_citation() -> None:
    """Reproduces the exact v3.4.0 04_agentic_ot failure pattern using sanitized fixture data."""
    broken_receipt = {
        "label": "04_agentic_ot",
        "http_status": 200,
        "selected_route": "agentic_tools",
        "executed_tools": [
            "Tool:list_kb_documents",
            "Tool:hybrid_search",
            "Tool:read_document_section",
        ],
        "answer": (
            "Kadar bayaran OT cuti umum ialah 2.0x gaji sejam "
            "[disaster_recovery_failover_runbook:p1]."
        ),
        "citations": [
            {
                "doc_id": "disaster_recovery_failover_runbook",
                "filename": "disaster_recovery_failover_runbook.md",
                "page": 1,
            }
        ],
        "elapsed_ms": 26998.3,
    }
    expectation = ScenarioExpectation(
        scenario_id="04_agentic_ot",
        expected_doc_ids=["hr_employment_and_overtime_policy_my"],
        allowed_pages_by_doc={"hr_employment_and_overtime_policy_my": [2]},
        required_claims=["2.0x"],
        forbid_unexpected_citations=True,
        required_tools=["Tool:hybrid_search"],
        expected_routes=["agentic_tools"],
    )
    res = evaluate_scenario_receipt(broken_receipt, expectation)
    assert res.outcome == "FAIL_CITATION"
    assert res.passed is False


def test_generic_manufacturing_scenario_passes_with_verified_citations() -> None:
    receipt = {
        "http_status": 200,
        "selected_route": "agentic_tools",
        "executed_tools": ["Tool:hybrid_search"],
        "answer": "The ZQX-900 thermal cutoff triggers at 85C [zqx900_manual:p3].",
        "citations": [{"doc_id": "zqx900_manual", "filename": "zqx900_manual.md", "page": 3}],
        "elapsed_ms": 4120.0,
    }
    exp = ScenarioExpectation(
        scenario_id="mfg_zqx900",
        expected_doc_ids=["zqx900_manual"],
        allowed_pages_by_doc={"zqx900_manual": [3]},
        required_claims=["85C", "ZQX-900"],
        forbid_unexpected_citations=True,
        max_latency_ms=30000,
    )
    res = evaluate_scenario_receipt(receipt, exp)
    assert res.outcome == "PASS"
    assert res.passed is True


def test_distinct_non_passing_outcomes_never_counted_as_pass() -> None:
    exp = ScenarioExpectation(scenario_id="generic", expected_doc_ids=["doc_a"])

    assert evaluate_scenario_receipt({"http_status": 429, "answer": ""}, exp).outcome == (
        "BLOCKED_RATE_LIMIT"
    )
    assert evaluate_scenario_receipt({"http_status": 503, "answer": ""}, exp).outcome == (
        "BLOCKED_DEPENDENCY"
    )
    assert evaluate_scenario_receipt(
        {"classification": "PASS_STDOUT_ONLY", "http_status": 200}, exp
    ).outcome == "PARTIAL"
    assert evaluate_scenario_receipt(
        {"classification": "SKIPPED"}, exp
    ).outcome == "SKIPPED"
    assert evaluate_scenario_receipt(
        {"http_status": None, "error": "RemoteProtocolError"}, exp
    ).outcome == "FAIL_LATENCY_TIMEOUT"

    exp_rej = ScenarioExpectation(
        scenario_id="unauth_write",
        expected_http_status=403,
        is_expected_rejection=True,
    )
    res_rej = evaluate_scenario_receipt({"http_status": 403, "answer": ""}, exp_rej)
    assert res_rej.outcome == "EXPECTED_REJECTION"
    assert res_rej.passed is True


def test_required_inline_evidence_rejects_empty_parity():
    receipt = {"http_status": 200, "answer": "2.0x gaji sejam", "citations": []}
    exp = ScenarioExpectation(scenario_id="grounded", require_verified_inline=True)
    assert evaluate_scenario_receipt(receipt, exp).outcome == "FAIL_CITATION"
    receipt["answer"] += " [policy:p2]"
    item = {"doc_id": "policy", "page": 2}
    receipt["citations"] = [item]
    assert evaluate_scenario_receipt(receipt, exp).outcome == "FAIL_CITATION"
    item["citation_verified"] = True
    assert evaluate_scenario_receipt(receipt, exp).passed
