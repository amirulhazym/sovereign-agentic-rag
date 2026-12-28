"""Sanitized stage-level observability schema for Sovereign Agentic RAG v3.3.0.

Measures provider TTFT separately from user-visible TTFT and represents unmeasurable values
as `None` (never inventing fake zero timings). Strictly excludes secrets, raw document text,
and private `reasoning_content`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

CostSource = Literal["provider_reported", "estimated", "zero_deterministic", "unknown"]
ReasoningMode = Literal["none", "disabled", "enabled", "auto"]
ReasoningEffort = Literal["none", "low", "high", "max"]


class StageTelemetry(BaseModel):
    """Per-turn sanitized routing, retrieval, provider, latency, cost, and quota telemetry."""

    model_config = ConfigDict(frozen=True)

    intent: str | None = None
    effective_route: str | None = None
    reason_code: str | None = None
    task_type: str | None = None
    evidence_source: str | None = None
    context_policy: str | None = None
    response_provenance: str | None = None

    workspace_probe_ms: int | None = None
    router_ms: int | None = None
    embedding_ms: int | None = None
    retrieval_ms: int | None = None
    reranker_ms: int | None = None
    provider_ttft_ms: int | None = None
    user_visible_ttft_ms: int | None = None
    total_latency_ms: int | None = None

    provider_call_count: int | None = None
    tool_call_count: int | None = None
    retry_count: int | None = None

    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None

    reasoning_mode: ReasoningMode | None = None
    reasoning_effort: ReasoningEffort | None = None

    estimated_cost_usd: float | None = None
    cost_source: CostSource | None = None
    quota_consumed: bool | None = None
    cold_start: bool | None = None
