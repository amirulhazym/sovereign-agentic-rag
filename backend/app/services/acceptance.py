"""Reusable scenario acceptance validator with strict citation and outcome taxonomy (v3.4.1).

Replaces weak citation-count-only assertions with generic, configurable expectations
covering document identity, page ranges, inline/structured citation agreement, factual
claims, tools, routing, provider usage, latency ceilings, and non-passing states.
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

AcceptanceOutcome = Literal[
    "PASS",
    "FAIL_CITATION",
    "FAIL_FACTUAL",
    "FAIL_LATENCY_TIMEOUT",
    "FAIL_ROUTING",
    "FAIL_SCOPE",
    "BLOCKED_RATE_LIMIT",
    "BLOCKED_DEPENDENCY",
    "EXPECTED_REJECTION",
    "PARTIAL",
    "SKIPPED",
]

_INLINE_DOC_PAGE_RE = re.compile(r"\[([A-Za-z0-9_.\-]+):p(\d+)\]")


class ScenarioExpectation(BaseModel):
    """Generic configurable acceptance contract for one scenario receipt."""

    model_config = ConfigDict(frozen=True)

    scenario_id: str
    expected_http_status: int = 200
    expected_doc_ids: list[str] = Field(default_factory=list)
    allowed_pages_by_doc: dict[str, list[int]] = Field(default_factory=dict)
    allowed_doc_ids: list[str] = Field(default_factory=list)
    forbidden_doc_ids: list[str] = Field(default_factory=list)
    required_claims: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    require_inline_structured_agreement: bool = True
    require_verified_inline: bool = False
    forbid_unexpected_citations: bool = False
    required_tools: list[str] = Field(default_factory=list)
    expected_routes: list[str] = Field(default_factory=list)
    expect_zero_provider_calls: bool = False
    expect_refusal: bool | None = None
    max_latency_ms: int | None = None
    require_full_json: bool = True
    is_expected_rejection: bool = False


class AcceptanceEvaluation(BaseModel):
    """Structured result of evaluating one scenario receipt against a ScenarioExpectation."""

    model_config = ConfigDict(frozen=True)

    scenario_id: str
    outcome: AcceptanceOutcome
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    inline_citations: list[tuple[str, int]] = Field(default_factory=list)
    structured_citations: list[tuple[str, int]] = Field(default_factory=list)


def _extract_inline_doc_pages(answer: str) -> list[tuple[str, int]]:
    seen: list[tuple[str, int]] = []
    for match in _INLINE_DOC_PAGE_RE.finditer(answer or ""):
        pair = (match.group(1), int(match.group(2)))
        if pair not in seen:
            seen.append(pair)
    return seen


def _extract_structured_doc_pages(citations: list[dict[str, Any]]) -> list[tuple[str, int]]:
    seen: list[tuple[str, int]] = []
    for item in citations or []:
        if not isinstance(item, dict):
            continue
        did = str(item.get("doc_id") or "").strip()
        page = int(item.get("page") or 0)
        if did and page > 0:
            pair = (did, page)
            if pair not in seen:
                seen.append(pair)
    return seen


def evaluate_scenario_receipt(
    receipt: dict[str, Any],
    expectation: ScenarioExpectation,
) -> AcceptanceEvaluation:
    """Evaluate a raw scenario receipt against generic configurable expectations."""
    raw_class = str(receipt.get("classification") or "").upper()
    if raw_class == "SKIPPED":
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="SKIPPED",
            passed=False,
            reasons=["Scenario marked SKIPPED."],
        )

    http_status = receipt.get("http_status")
    if http_status is None:
        http_status = receipt.get("status_code")

    error_text = str(receipt.get("error") or "")
    if "RemoteProtocolError" in error_text or "Timeout" in error_text:
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="FAIL_LATENCY_TIMEOUT",
            passed=False,
            reasons=[error_text or "Stream timeout / RemoteProtocolError."],
        )

    if http_status == 429:
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="BLOCKED_RATE_LIMIT",
            passed=False,
            reasons=["Request blocked by HTTP 429 rate limit."],
        )

    if http_status in {502, 503, 504}:
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="BLOCKED_DEPENDENCY",
            passed=False,
            reasons=[f"Upstream dependency returned HTTP {http_status}."],
        )

    if http_status is None:
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="FAIL_LATENCY_TIMEOUT",
            passed=False,
            reasons=[error_text or "Missing HTTP status / stream timeout."],
        )

    if expectation.require_full_json and (
        "STDOUT_ONLY" in raw_class or "answer" not in receipt
    ):
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="PARTIAL",
            passed=False,
            reasons=["Full JSON answer payload missing (stdout-only or partial receipt)."],
        )

    if expectation.is_expected_rejection:
        if http_status == expectation.expected_http_status:
            return AcceptanceEvaluation(
                scenario_id=expectation.scenario_id,
                outcome="EXPECTED_REJECTION",
                passed=True,
                reasons=[f"Expected rejection HTTP {http_status} observed."],
            )
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="FAIL_SCOPE",
            passed=False,
            reasons=[
                f"Expected rejection HTTP {expectation.expected_http_status}, got {http_status}."
            ],
        )

    if http_status != expectation.expected_http_status:
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="FAIL_ROUTING",
            passed=False,
            reasons=[f"Expected HTTP {expectation.expected_http_status}, got {http_status}."],
        )

    elapsed_ms = receipt.get("elapsed_ms")
    if (
        expectation.max_latency_ms is not None
        and elapsed_ms is not None
        and float(elapsed_ms) > float(expectation.max_latency_ms)
    ):
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="FAIL_LATENCY_TIMEOUT",
            passed=False,
            reasons=[
                f"Elapsed {elapsed_ms}ms exceeded max_latency_ms={expectation.max_latency_ms}ms."
            ],
        )

    answer = str(receipt.get("answer") or "")
    inline_pairs = _extract_inline_doc_pages(answer)
    structured_pairs = _extract_structured_doc_pages(receipt.get("citations") or [])

    # 1. Routing / tool / provider expectations
    route = str(receipt.get("selected_route") or receipt.get("intent_route") or "")
    if expectation.expected_routes and route not in expectation.expected_routes:
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="FAIL_ROUTING",
            passed=False,
            reasons=[f"Route '{route}' not in expected {expectation.expected_routes}."],
            inline_citations=inline_pairs,
            structured_citations=structured_pairs,
        )

    executed_tools = set(receipt.get("executed_tools") or receipt.get("tools_executed") or [])
    missing_tools = [t for t in expectation.required_tools if t not in executed_tools]
    if missing_tools:
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="FAIL_ROUTING",
            passed=False,
            reasons=[f"Missing required tools: {missing_tools}."],
            inline_citations=inline_pairs,
            structured_citations=structured_pairs,
        )

    if expectation.expect_zero_provider_calls:
        pt = int(receipt.get("prompt_tokens") or 0)
        ct = int(receipt.get("completion_tokens") or 0)
        if pt > 0 or ct > 0:
            return AcceptanceEvaluation(
                scenario_id=expectation.scenario_id,
                outcome="FAIL_SCOPE",
                passed=False,
                reasons=[f"Expected zero provider tokens, observed prompt={pt}, completion={ct}."],
                inline_citations=inline_pairs,
                structured_citations=structured_pairs,
            )

    if expectation.expect_refusal is not None:
        actual_refusal = bool(receipt.get("refusal_triggered", False))
        if actual_refusal != expectation.expect_refusal:
            return AcceptanceEvaluation(
                scenario_id=expectation.scenario_id,
                outcome="FAIL_SCOPE",
                passed=False,
                reasons=[
                    f"Expected refusal_triggered={expectation.expect_refusal}, "
                    f"got {actual_refusal}."
                ],
                inline_citations=inline_pairs,
                structured_citations=structured_pairs,
            )

    # 2. Citation integrity checks (doc identity, pages, forbidden, inline/structured agreement)
    citation_reasons: list[str] = []
    if expectation.require_verified_inline:
        if not inline_pairs or set(inline_pairs) != set(structured_pairs):
            citation_reasons.append("Expected nonempty matching inline and structured evidence.")
        if any(
            not isinstance(item, dict) or item.get("citation_verified") is not True
            or item.get("citation_mode", "inline") != "inline"
            for item in receipt.get("citations") or []
        ):
            citation_reasons.append("Unverified or reference-only citation.")
    all_cited_docs = {d for d, _ in structured_pairs} | {d for d, _ in inline_pairs}

    for forbid_doc in expectation.forbidden_doc_ids:
        if forbid_doc in all_cited_docs:
            citation_reasons.append(f"Forbidden document cited: {forbid_doc}.")

    if expectation.allowed_doc_ids:
        allowed_set = set(expectation.allowed_doc_ids)
        unexpected_docs = sorted(all_cited_docs - allowed_set)
        if unexpected_docs:
            citation_reasons.append(f"Disallowed document(s) cited: {unexpected_docs}.")

    for exp_doc in expectation.expected_doc_ids:
        if exp_doc not in {d for d, _ in structured_pairs}:
            citation_reasons.append(f"Missing expected structured citation for doc '{exp_doc}'.")
        if expectation.require_inline_structured_agreement and exp_doc not in {
            d for d, _ in inline_pairs
        }:
            citation_reasons.append(f"Missing expected inline citation for doc '{exp_doc}'.")

    for doc_id, allowed_pages in expectation.allowed_pages_by_doc.items():
        cited_pages = [p for d, p in structured_pairs if d == doc_id]
        if not cited_pages:
            citation_reasons.append(f"No structured citation found for expected doc '{doc_id}'.")
        elif not any(p in allowed_pages for p in cited_pages):
            citation_reasons.append(
                f"Doc '{doc_id}' cited pages {cited_pages}, expected one of {allowed_pages}."
            )
        bad_pages = [p for p in cited_pages if p not in allowed_pages]
        if expectation.forbid_unexpected_citations and bad_pages:
            citation_reasons.append(
                f"Unexpected page(s) {bad_pages} cited for doc '{doc_id}'."
            )

    if expectation.require_inline_structured_agreement and (inline_pairs or structured_pairs):
        if set(inline_pairs) != set(structured_pairs):
            citation_reasons.append(
                f"Inline citations {inline_pairs} disagree with structured {structured_pairs}."
            )

    if expectation.forbid_unexpected_citations and expectation.expected_doc_ids:
        extra_docs = sorted(all_cited_docs - set(expectation.expected_doc_ids))
        if extra_docs:
            citation_reasons.append(f"Unexpected additional citation doc(s): {extra_docs}.")

    if citation_reasons:
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="FAIL_CITATION",
            passed=False,
            reasons=citation_reasons,
            inline_citations=inline_pairs,
            structured_citations=structured_pairs,
        )

    # 3. Factual claim checks
    answer_lower = answer.lower()
    factual_reasons: list[str] = []
    for claim in expectation.required_claims:
        if claim.lower() not in answer_lower:
            factual_reasons.append(f"Missing required claim substring: '{claim}'.")
    for bad_claim in expectation.forbidden_claims:
        if bad_claim.lower() in answer_lower:
            factual_reasons.append(f"Forbidden claim substring present: '{bad_claim}'.")

    if factual_reasons:
        return AcceptanceEvaluation(
            scenario_id=expectation.scenario_id,
            outcome="FAIL_FACTUAL",
            passed=False,
            reasons=factual_reasons,
            inline_citations=inline_pairs,
            structured_citations=structured_pairs,
        )

    return AcceptanceEvaluation(
        scenario_id=expectation.scenario_id,
        outcome="PASS",
        passed=True,
        reasons=["All scenario expectations satisfied."],
        inline_citations=inline_pairs,
        structured_citations=structured_pairs,
    )


def citation_sources_from_sse(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert decoded citations event data to the receipt's citations field."""
    from app.schemas.chat import CitationsEventPayload

    event = CitationsEventPayload.model_validate(payload)
    return [source.model_dump(mode="json") for source in event.sources]
