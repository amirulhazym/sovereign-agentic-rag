"""Pydantic v2 contracts for chat SSE streaming, readiness probes, and telemetry."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agents.validators import CitationItem
from app.schemas.telemetry import StageTelemetry
from app.services.parsers.base import SupportedDocType


class ChatStreamRequest(BaseModel):
    """Input payload for POST /api/v1/chat/stream."""

    model_config = ConfigDict(frozen=True)

    collection_id: str = Field(min_length=2, max_length=64)
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    inference_mode: Literal["LOCAL_ONPREM", "CLOUD_API"] | None = None
    rag_mode: Literal["fast", "agentic"] = "fast"
    language_filter: Literal["en", "ms", "mixed"] | None = None
    doc_type_filter: SupportedDocType | None = None


class NodeStatusEventPayload(BaseModel):
    """Payload for SSE `event: node_status`."""

    model_config = ConfigDict(frozen=True)

    node: str
    status: str
    attempt: int
    latency_ms: int
    detail: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class TokenEventPayload(BaseModel):
    """Payload for SSE `event: token`."""

    model_config = ConfigDict(frozen=True)

    delta: str


class CitationsEventPayload(BaseModel):
    """Payload for SSE `event: citations`."""

    model_config = ConfigDict(frozen=True)

    sources: list[CitationItem]
    citation_mode: Literal["inline", "retrieved_reference", "none"] = "inline"


class ResponseSegment(BaseModel):
    """Typed response segment preserving source boundaries across mixed requests."""

    model_config = ConfigDict(frozen=True)

    type: Literal[
        "social_text",
        "verified_claim",
        "retrieved_reference",
        "product_metadata",
        "grounded_transform",
        "partial_refusal",
        "insufficient_evidence",
        "budget_exhausted",
        "technical_error",
    ]
    text: str
    citations: list[str] = Field(default_factory=list)


class DoneEventPayload(BaseModel):
    """Payload for SSE `event: done`."""

    model_config = ConfigDict(frozen=True)

    message_id: str
    session_id: str
    mode: Literal["LOCAL_ONPREM", "CLOUD_API"]
    rag_mode: Literal["fast", "agentic"] = "fast"
    retries_used: int
    cache_hit_tokens: int
    total_latency_ms: int
    refusal_triggered: bool = False
    trace_id: str = ""
    ttft_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    routed_collection_id: str = ""
    routed_collection_name: str = ""
    intent_route: str = "single_collection"
    detected_language: Literal["en", "ms", "mixed"] = "mixed"
    searched_collections: list[str] = Field(default_factory=list)
    searched_collection_names: list[str] = Field(default_factory=list)
    fallback_applied: bool = False
    citation_mode: Literal["inline", "retrieved_reference", "none"] = "inline"
    attempts: list[dict[str, Any]] = Field(default_factory=list)
    conversation_action: str | None = None
    refusal_reason: str | None = None
    telemetry: StageTelemetry | None = None
    segments: list[ResponseSegment] | None = None


class ErrorEventPayload(BaseModel):
    """Payload for SSE `event: error` emitted when streaming fails after HTTP 200."""

    model_config = ConfigDict(frozen=True)

    code: str
    message: str
    recoverable: bool = True


class ReadinessResponse(BaseModel):
    """Response model for GET /ready infrastructure health verification."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ready", "degraded"]
    checks: dict[str, str]
