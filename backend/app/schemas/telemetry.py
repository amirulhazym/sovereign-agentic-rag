"""Sanitized stage-level observability schema and monotonic span recorder (v3.4.0).

Measures provider TTFT separately from user-visible TTFT, captures monotonic stage spans
with parent hierarchy without summing overlapping concurrent durations, and strictly
excludes secrets, raw user text, raw document text, and private `reasoning_content`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.security import redact_sensitive_text

CostSource = Literal["provider_reported", "estimated", "zero_deterministic", "unknown"]
ReasoningMode = Literal["none", "disabled", "enabled", "auto"]
ReasoningEffort = Literal["none", "low", "high", "max"]


def _sanitize_short_reason(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = redact_sensitive_text(value.replace("\n", " ").replace("\r", " ")).strip()
    return cleaned[:160] if cleaned else None


class StageSpan(BaseModel):
    """Single monotonic stage timing span without raw payload or secret leakage."""

    model_config = ConfigDict(frozen=True)

    stage: str
    parent_stage: str | None = None
    request_id: str = ""
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    candidate_count: int | None = None
    cache_hit: bool | None = None
    cold_start: bool | None = None
    retry_count: int = Field(default=0, ge=0)
    fallback_reason: str | None = None


def compute_non_overlapping_wall_ms(spans: list[StageSpan]) -> int:
    """Merge overlapping [start_ms, end_ms] intervals so concurrent spans are never summed."""
    if not spans:
        return 0
    intervals = sorted((s.start_ms, max(s.end_ms, s.start_ms)) for s in spans)
    merged_start, merged_end = intervals[0]
    total = 0
    for start, end in intervals[1:]:
        if start <= merged_end:
            if end > merged_end:
                merged_end = end
        else:
            total += merged_end - merged_start
            merged_start, merged_end = start, end
    total += merged_end - merged_start
    return max(int(total), 0)


class TelemetryRecorder:
    """Switchable monotonic stage-span recorder with injectable clock for deterministic tests."""

    def __init__(
        self,
        *,
        request_id: str = "",
        clock: Callable[[], float] = time.perf_counter,
        enabled: bool = True,
    ) -> None:
        self._request_id = request_id
        self._clock = clock
        self._enabled = enabled
        self._origin = clock()
        self._spans: list[StageSpan] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def request_id(self) -> str:
        return self._request_id

    @property
    def spans(self) -> list[StageSpan]:
        return list(self._spans)

    def elapsed_ms(self) -> int:
        return max(int(round((self._clock() - self._origin) * 1000)), 0)

    def record_manual_span(
        self,
        *,
        stage: str,
        start_ms: int,
        end_ms: int,
        parent_stage: str | None = None,
        candidate_count: int | None = None,
        cache_hit: bool | None = None,
        cold_start: bool | None = None,
        retry_count: int = 0,
        fallback_reason: str | None = None,
    ) -> StageSpan | None:
        if not self._enabled:
            return None
        s_ms = max(int(start_ms), 0)
        e_ms = max(int(end_ms), s_ms)
        span = StageSpan(
            stage=stage[:64],
            parent_stage=parent_stage[:64] if parent_stage else None,
            request_id=self._request_id[:64],
            start_ms=s_ms,
            end_ms=e_ms,
            duration_ms=e_ms - s_ms,
            candidate_count=candidate_count,
            cache_hit=cache_hit,
            cold_start=cold_start,
            retry_count=max(int(retry_count), 0),
            fallback_reason=_sanitize_short_reason(fallback_reason),
        )
        self._spans.append(span)
        return span

    @contextmanager
    def span(
        self,
        stage: str,
        *,
        parent_stage: str | None = None,
        candidate_count: int | None = None,
        cache_hit: bool | None = None,
        cold_start: bool | None = None,
        retry_count: int = 0,
        fallback_reason: str | None = None,
    ) -> Iterator[dict[str, object]]:
        meta: dict[str, object] = {
            "candidate_count": candidate_count,
            "cache_hit": cache_hit,
            "cold_start": cold_start,
            "retry_count": retry_count,
            "fallback_reason": fallback_reason,
        }
        if not self._enabled:
            yield meta
            return
        start_ms = self.elapsed_ms()
        try:
            yield meta
        finally:
            end_ms = self.elapsed_ms()
            self.record_manual_span(
                stage=stage,
                parent_stage=parent_stage,
                start_ms=start_ms,
                end_ms=end_ms,
                candidate_count=(
                    int(meta["candidate_count"])
                    if meta.get("candidate_count") is not None
                    else None
                ),
                cache_hit=(
                    bool(meta["cache_hit"]) if meta.get("cache_hit") is not None else None
                ),
                cold_start=(
                    bool(meta["cold_start"]) if meta.get("cold_start") is not None else None
                ),
                retry_count=int(meta.get("retry_count") or 0),
                fallback_reason=(
                    str(meta["fallback_reason"]) if meta.get("fallback_reason") else None
                ),
            )


class StageTelemetry(BaseModel):
    """Per-turn sanitized routing, retrieval, provider, latency, cost, and quota telemetry."""

    model_config = ConfigDict(frozen=True)

    request_id: str | None = None
    intent: str | None = None
    effective_route: str | None = None
    reason_code: str | None = None
    task_type: str | None = None
    evidence_source: str | None = None
    context_policy: str | None = None
    response_provenance: str | None = None

    queue_ms: int | None = None
    workspace_probe_ms: int | None = None
    router_ms: int | None = None
    semantic_ms: int | None = None
    embedding_ms: int | None = None
    retrieval_ms: int | None = None
    hydration_ms: int | None = None
    reranker_ms: int | None = None
    rerank_original_ms: int | None = None
    rerank_expanded_ms: int | None = None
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
    cancelled: bool = False
    spans: list[StageSpan] = Field(default_factory=list)
