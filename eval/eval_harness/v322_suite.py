"""Agentic RAG v3.2.2 conversational reliability, retrieval quality, and demo UX eval suite.

Strictly decoupled from `backend/` internals: communicates exclusively over HTTP (`httpx`)
against any target base URL (legacy `5bda048` baseline or `v3.2.2` candidate) or recorded
execution JSONL so `eval/` remains 100% standalone.
"""

from __future__ import annotations

import json
import math
import time
import tracemalloc
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

V322Category = Literal[
    "greetings_and_identity",
    "product_help_and_restrictions",
    "natural_document_qa",
    "short_questions_slang_and_typos",
    "bm_and_mixed_language",
    "multi_turn",
    "ambiguity",
    "unsupported_requests",
    "citation_support",
    "comparison_and_numeric_reasoning",
    "agentic_tools",
    "quotas_and_recovery",
    "permission_and_isolation",
    "mobile_and_accessibility",
]

CATEGORY_TARGETS: dict[V322Category, int] = {
    "greetings_and_identity": 20,
    "product_help_and_restrictions": 20,
    "natural_document_qa": 35,
    "short_questions_slang_and_typos": 25,
    "bm_and_mixed_language": 30,
    "multi_turn": 30,
    "ambiguity": 20,
    "unsupported_requests": 20,
    "citation_support": 20,
    "comparison_and_numeric_reasoning": 20,
    "agentic_tools": 15,
    "quotas_and_recovery": 15,
    "permission_and_isolation": 15,
    "mobile_and_accessibility": 15,
}

V322Action = Literal[
    "social",
    "identity",
    "product_help",
    "workspace_metadata",
    "mixed",
    "retrieve",
    "followup",
    "explain_previous",
    "retry_previous",
    "clarify",
    "out_of_scope",
    "refusal",
    "deny",
    "rate_limit",
    "provider_recovery",
    "ui_render",
    "compat",
]

FACTUAL_ACTIONS: frozenset[str] = frozenset(
    {"retrieve", "followup", "explain_previous", "retry_previous", "mixed"}
)
DIRECT_NON_RETRIEVAL_ACTIONS: frozenset[str] = frozenset(
    {
        "social",
        "identity",
        "product_help",
        "workspace_metadata",
        "clarify",
        "out_of_scope",
        "direct",
    }
)


class ConversationTurn(BaseModel):
    """One user message inside a single-turn or multi-turn evaluation scenario."""

    model_config = ConfigDict(frozen=True)

    question: str = Field(min_length=1)
    collection_id: str = "auto"
    rag_mode: Literal["fast", "agentic"] = "fast"
    visitor_slot: str = "visitor_a"


class V322Scenario(BaseModel):
    """Human-reviewed evaluation scenario with frozen semantic-group split."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(pattern=r"^S\d{3}$")
    starter_case_id: str | None = Field(default=None, pattern=r"^R\d{3}$")
    category: V322Category
    split: Literal["dev", "held_out"]
    semantic_group_id: str = Field(min_length=3)
    language: Literal["en", "ms", "mixed"]
    precondition: str = Field(min_length=2)
    execution_layer: Literal["http_chat", "http_capabilities", "http_security", "browser_ui"]
    scope: str = "auto"
    rag_mode: Literal["fast", "agentic"] = "fast"
    turns: list[ConversationTurn] = Field(min_length=1)
    expected_action: V322Action
    permitted_actions: list[str] = Field(default_factory=list)
    is_answerable: bool = False
    expected_doc_filenames: list[str] = Field(default_factory=list)
    expected_pages: list[int] = Field(default_factory=list)
    expected_values: list[str] = Field(default_factory=list)
    forbidden_substrings: list[str] = Field(default_factory=list)
    notes: str = ""


class ScenarioExecutionRecord(BaseModel):
    """Sanitized outcome of running one scenario (or parameterized mode run) over HTTP."""

    model_config = ConfigDict(frozen=True)

    scenario_id: str
    category: V322Category
    split: Literal["dev", "held_out"]
    rag_mode: Literal["fast", "agentic"]
    expected_action: str
    observed_action: str
    action_matched: bool
    is_answerable: bool
    refusal_triggered: bool = False
    refusal_reason: str | None = None
    http_status: int = 200
    error_code: str | None = None
    retrieved_filenames: list[str] = Field(default_factory=list)
    retrieved_pages: list[int] = Field(default_factory=list)
    citation_mode: str = "none"
    recall_at_k_hit: bool | None = None
    citation_supported: bool | None = None
    forbidden_violation: bool = False
    answer_length: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    billed_cost_usd: float = 0.0


class V322SuiteSummary(BaseModel):
    """Aggregate release-gate metrics matching v3.2.2 Section 4 evaluation contract."""

    unique_scenarios_in_dataset: int
    executed_records: int
    recall_k: int
    action_accuracy: float
    false_direct_count: int
    factual_prompt_count: int
    false_direct_rate: float
    false_refusal_count: int
    answerable_prompt_count: int
    false_refusal_rate: float
    recall_at_k_hits: int
    recall_at_k_total: int
    recall_at_k: float
    citation_support_hits: int
    citation_support_total: int
    citation_support_rate: float
    forbidden_violation_count: int
    cold_latency_ms: float
    warm_latency_p50_ms: float
    warm_latency_p95_ms: float
    warm_latency_sample_count: int
    peak_python_ram_mib: float
    estimated_cost_usd: float
    billed_cost_usd: float
    confusion_matrix: dict[str, dict[str, int]] = Field(default_factory=dict)


def load_v322_scenarios(path: Path) -> list[V322Scenario]:
    """Load and schema-validate the 300-scenario v3.2.2 JSONL dataset."""
    if not path.is_file():
        raise FileNotFoundError(f"v3.2.2 scenario dataset not found: {path}")
    scenarios: list[V322Scenario] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            scenarios.append(V322Scenario.model_validate_json(stripped))
        except Exception as exc:
            raise ValueError(f"Invalid V322Scenario on line {line_no} of {path}: {exc}") from exc
    return scenarios


def validate_v322_dataset(scenarios: list[V322Scenario]) -> dict[str, Any]:
    """Verify exact 300 count, 14 category quotas, split isolation, and R001-R051 coverage."""
    errors: list[str] = []
    if len(scenarios) != 300:
        errors.append(f"Expected 300 unique scenarios, found {len(scenarios)}")

    seen_ids: set[str] = set()
    category_counts: Counter[str] = Counter()
    group_splits: dict[str, set[str]] = defaultdict(set)
    starter_ids: set[str] = set()
    split_counts: Counter[str] = Counter()

    for sc in scenarios:
        if sc.id in seen_ids:
            errors.append(f"Duplicate scenario id: {sc.id}")
        seen_ids.add(sc.id)
        category_counts[sc.category] += 1
        group_splits[sc.semantic_group_id].add(sc.split)
        split_counts[sc.split] += 1
        if sc.starter_case_id:
            starter_ids.add(sc.starter_case_id)

    for cat, expected_count in CATEGORY_TARGETS.items():
        actual = category_counts.get(cat, 0)
        if actual != expected_count:
            errors.append(f"Category '{cat}': expected {expected_count}, got {actual}")

    leaked_groups = sorted(g for g, splits in group_splits.items() if len(splits) > 1)
    if leaked_groups:
        errors.append(f"Semantic group leakage across dev/held_out: {leaked_groups[:5]}")

    expected_starters = {f"R{i:03d}" for i in range(1, 52)}
    missing_starters = sorted(expected_starters - starter_ids)
    if missing_starters:
        errors.append(f"Missing starter CSV cases: {missing_starters}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "total_scenarios": len(scenarios),
        "category_counts": dict(category_counts),
        "split_counts": dict(split_counts),
        "unique_semantic_groups": len(group_splits),
        "starter_case_count": len(starter_ids),
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return round(ordered[low], 2)
    weight = idx - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 2)


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    event_name = ""
    for line in raw_text.replace("\r\n", "\n").splitlines():
        if line.startswith("event:"):
            event_name = line[len("event:") :].strip()
        elif line.startswith("data:") and event_name:
            payload = json.loads(line[len("data:") :].strip())
            events.append((event_name, payload))
            event_name = ""
    return events


def _infer_observed_action(
    *,
    http_status: int,
    error_code: str | None,
    done_payload: dict[str, Any],
) -> str:
    if http_status == 403:
        return "deny"
    if http_status == 429:
        return "rate_limit"
    if http_status == 503 or error_code == "PROVIDER_NOT_CONFIGURED":
        return "provider_recovery"
    explicit = done_payload.get("conversation_action")
    if isinstance(explicit, str) and explicit:
        if done_payload.get("refusal_triggered") and explicit in {"retrieve", "followup", "mixed"}:
            return "refusal"
        return explicit
    # Backward-compatible inference for older 5bda048 backend lacking conversation_action
    if done_payload.get("refusal_triggered"):
        return "refusal"
    intent = str(done_payload.get("intent_route") or "")
    if intent == "direct":
        return "direct"
    if intent == "explain_previous":
        return "explain_previous"
    if intent == "retry_previous":
        return "retry_previous"
    if intent == "followup_lookup":
        return "followup"
    return "retrieve"


def compute_v322_metrics(
    records: list[ScenarioExecutionRecord],
    *,
    unique_scenarios_in_dataset: int = 300,
    recall_k: int = 3,
    peak_python_ram_mib: float = 0.0,
) -> V322SuiteSummary:
    """Compute release-gate confusion matrix, false-direct, false-refusal, and latency metrics."""
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    matched = 0
    factual_total = 0
    false_direct = 0
    answerable_total = 0
    false_refusal = 0
    recall_hits = 0
    recall_total = 0
    cite_hits = 0
    cite_total = 0
    forbidden_count = 0
    latencies: list[float] = []
    est_cost = 0.0
    billed_cost = 0.0

    for rec in records:
        confusion[rec.expected_action][rec.observed_action] += 1
        if rec.action_matched:
            matched += 1
        if rec.expected_action in FACTUAL_ACTIONS:
            factual_total += 1
            if rec.observed_action in DIRECT_NON_RETRIEVAL_ACTIONS:
                false_direct += 1
        if rec.is_answerable:
            answerable_total += 1
            if rec.refusal_triggered:
                false_refusal += 1
        if rec.recall_at_k_hit is not None:
            recall_total += 1
            if rec.recall_at_k_hit:
                recall_hits += 1
        if rec.citation_supported is not None:
            cite_total += 1
            if rec.citation_supported:
                cite_hits += 1
        if rec.forbidden_violation:
            forbidden_count += 1
        latencies.append(rec.elapsed_ms)
        est_cost += rec.estimated_cost_usd
        billed_cost += rec.billed_cost_usd

    cold_ms = round(latencies[0], 2) if latencies else 0.0
    warm = latencies[1:] if len(latencies) > 1 else latencies

    return V322SuiteSummary(
        unique_scenarios_in_dataset=unique_scenarios_in_dataset,
        executed_records=len(records),
        recall_k=recall_k,
        action_accuracy=round(matched / len(records), 4) if records else 0.0,
        false_direct_count=false_direct,
        factual_prompt_count=factual_total,
        false_direct_rate=round(false_direct / factual_total, 4) if factual_total else 0.0,
        false_refusal_count=false_refusal,
        answerable_prompt_count=answerable_total,
        false_refusal_rate=round(false_refusal / answerable_total, 4) if answerable_total else 0.0,
        recall_at_k_hits=recall_hits,
        recall_at_k_total=recall_total,
        recall_at_k=round(recall_hits / recall_total, 4) if recall_total else 0.0,
        citation_support_hits=cite_hits,
        citation_support_total=cite_total,
        citation_support_rate=round(cite_hits / cite_total, 4) if cite_total else 0.0,
        forbidden_violation_count=forbidden_count,
        cold_latency_ms=cold_ms,
        warm_latency_p50_ms=_percentile(warm, 50.0),
        warm_latency_p95_ms=_percentile(warm, 95.0),
        warm_latency_sample_count=len(warm),
        peak_python_ram_mib=round(peak_python_ram_mib, 2),
        estimated_cost_usd=round(est_cost, 6),
        billed_cost_usd=round(billed_cost, 6),
        confusion_matrix={k: dict(v) for k, v in sorted(confusion.items())},
    )


async def execute_http_scenarios(
    scenarios: list[V322Scenario],
    *,
    base_url: str,
    recall_k: int = 3,
    inference_mode: Literal["LOCAL_ONPREM", "CLOUD_API"] = "CLOUD_API",
    rag_mode_override: Literal["fast", "agentic"] | None = None,
    billed_inference: bool = False,
    timeout_seconds: float = 120.0,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[list[ScenarioExecutionRecord], V322SuiteSummary]:
    """Execute `http_chat` scenarios against an isolated target server over HTTP SSE."""
    tracemalloc.start()
    records: list[ScenarioExecutionRecord] = []

    async def _run(client: httpx.AsyncClient) -> None:
        for sc in scenarios:
            if sc.execution_layer != "http_chat":
                continue
            session_id: str | None = None
            visitor_tokens: dict[str, str] = {}
            last_status = 200
            last_error_code: str | None = None
            last_done: dict[str, Any] = {}
            last_tokens = ""
            last_sources: list[dict[str, Any]] = []
            elapsed_ms = 0.0

            for turn in sc.turns:
                headers: dict[str, str] = {"Accept": "text/event-stream"}
                tok = visitor_tokens.get(turn.visitor_slot)
                if tok:
                    headers["X-Visitor-Token"] = tok
                body: dict[str, Any] = {
                    "collection_id": turn.collection_id,
                    "question": turn.question,
                    "inference_mode": inference_mode,
                    "rag_mode": rag_mode_override or turn.rag_mode,
                }
                if session_id:
                    body["session_id"] = session_id

                t0 = time.perf_counter()
                resp = await client.post(
                    f"{base_url.rstrip('/')}/api/v1/chat/stream",
                    json=body,
                    headers=headers,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                last_status = resp.status_code

                new_tok = resp.headers.get("X-Visitor-Token")
                if new_tok and turn.visitor_slot not in visitor_tokens:
                    visitor_tokens[turn.visitor_slot] = new_tok

                if resp.status_code != 200:
                    try:
                        err_body = resp.json()
                        last_error_code = str(err_body.get("error", {}).get("code") or "")
                    except Exception:
                        last_error_code = f"HTTP_{resp.status_code}"
                    last_done = {}
                    last_tokens = resp.text
                    last_sources = []
                    continue

                events = _parse_sse_events(resp.text)
                last_tokens = "".join(p.get("delta", "") for n, p in events if n == "token")
                done_list = [p for n, p in events if n == "done"]
                last_done = done_list[-1] if done_list else {}
                cites_list = [p for n, p in events if n == "citations"]
                last_sources = cites_list[-1].get("sources", []) if cites_list else []
                last_error_code = None
                if last_done.get("session_id"):
                    session_id = str(last_done["session_id"])

            observed = _infer_observed_action(
                http_status=last_status,
                error_code=last_error_code,
                done_payload=last_done,
            )
            allowed = {sc.expected_action, *sc.permitted_actions}
            action_matched = observed in allowed

            top_sources = last_sources[:recall_k]
            got_filenames = [str(s.get("filename", "")) for s in top_sources if s.get("filename")]
            got_pages = [int(s.get("page", 0) or 0) for s in top_sources if s.get("page")]

            recall_hit: bool | None = None
            if sc.is_answerable and sc.expected_doc_filenames:
                file_match = any(fn in got_filenames for fn in sc.expected_doc_filenames)
                page_match = (
                    True
                    if not sc.expected_pages
                    else any(p in got_pages for p in sc.expected_pages)
                )
                recall_hit = file_match and page_match

            cite_supported: bool | None = None
            if sc.is_answerable and sc.expected_doc_filenames:
                has_citation = len(got_filenames) > 0 and any(
                    fn in got_filenames for fn in sc.expected_doc_filenames
                )
                cite_supported = has_citation and not bool(
                    last_done.get("refusal_triggered", False)
                )

            lower_ans = last_tokens.lower()
            forbidden_hit = any(sub.lower() in lower_ans for sub in sc.forbidden_substrings)

            p_tok = int(last_done.get("prompt_tokens", 0) or 0)
            c_tok = int(last_done.get("completion_tokens", 0) or 0)
            est_usd = (p_tok * 0.28 + c_tok * 0.42) / 1_000_000.0
            billed_usd = est_usd if billed_inference else 0.0

            records.append(
                ScenarioExecutionRecord(
                    scenario_id=sc.id,
                    category=sc.category,
                    split=sc.split,
                    rag_mode=rag_mode_override or sc.rag_mode,
                    expected_action=sc.expected_action,
                    observed_action=observed,
                    action_matched=action_matched,
                    is_answerable=sc.is_answerable,
                    refusal_triggered=bool(last_done.get("refusal_triggered", False)),
                    refusal_reason=last_done.get("refusal_reason"),
                    http_status=last_status,
                    error_code=last_error_code,
                    retrieved_filenames=got_filenames,
                    retrieved_pages=got_pages,
                    citation_mode=str(last_done.get("citation_mode") or "none"),
                    recall_at_k_hit=recall_hit,
                    citation_supported=cite_supported,
                    forbidden_violation=forbidden_hit,
                    answer_length=len(last_tokens),
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    elapsed_ms=elapsed_ms,
                    estimated_cost_usd=round(est_usd, 6),
                    billed_cost_usd=round(billed_usd, 6),
                )
            )

    if http_client is not None:
        await _run(http_client)
    else:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            await _run(client)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mib = peak_bytes / (1024 * 1024)
    summary = compute_v322_metrics(
        records,
        unique_scenarios_in_dataset=len(scenarios),
        recall_k=recall_k,
        peak_python_ram_mib=peak_mib,
    )
    return records, summary
