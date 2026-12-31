"""LangGraph state schema, control-node JSON contracts, attempt traces, and stream events."""

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from app.agents.validators import CitationItem
from app.providers.base import ChatMessage
from app.providers.embeddings import ScoredParent
from app.schemas.workspace import ParentChunkRecord

IntentRoute = Literal[
    "direct",
    "explain_previous",
    "retry_previous",
    "followup_lookup",
    "single_collection",
    "multi_doc_compare",
    "agentic_tools",
]


class RouterOutput(BaseModel):
    """Structured JSON output emitted by QueryRouter."""

    model_config = ConfigDict(frozen=True)

    route: IntentRoute
    detected_language: Literal["en", "ms", "mixed"]


class RewriterOutput(BaseModel):
    """Structured JSON output emitted by QueryRewriter (/no_think, temperature=0.0)."""

    model_config = ConfigDict(frozen=True)

    queries: list[str]
    reasoning: str = ""


class GraderOutput(BaseModel):
    """Structured JSON output emitted by RelevanceGrader (/no_think, temperature=0.0)."""

    model_config = ConfigDict(frozen=True)

    is_sufficient: bool
    approved_parent_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class RerankerCandidateTrace(BaseModel):
    """Single scored candidate recorded in per-attempt execution traces for /studio."""

    model_config = ConfigDict(frozen=True)

    parent_id: str
    doc_id: str
    filename: str
    page: int
    score: float
    used: bool
    breadcrumb: str = ""


class AttemptTraceRecord(BaseModel):
    """Non-overwritten snapshot of a single retrieval-rerank-grade attempt (0, 1, or 2)."""

    model_config = ConfigDict(frozen=True)

    executed_tools: list[str] = Field(default_factory=list)
    attempt: int
    rewritten_queries: list[str] = Field(default_factory=list)
    collections_searched: list[str] = Field(default_factory=list)
    retrieved_count: int = 0
    reranker_candidates: list[RerankerCandidateTrace] = Field(default_factory=list)
    grader_decision: str = ""
    grader_reason: str = ""
    grader_bypassed: bool = False


class WorkflowEvent(BaseModel):
    """Unified streaming event produced by AgenticRAGWorkflow during graph execution."""

    model_config = ConfigDict(frozen=True)

    event_type: Literal["node_status", "token", "citations", "done"]
    node: str = ""
    status: str = ""
    attempt: int = 0
    latency_ms: int = 0
    detail: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    delta: str = ""
    citations: list[CitationItem] = Field(default_factory=list)
    citation_mode: Literal["inline", "retrieved_reference", "none"] = "inline"
    answer: str = ""
    retries_used: int = 0
    cache_hit_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: int = 0
    refusal_triggered: bool = False
    refusal_reason: str = ""
    routed_collection_id: str = ""
    routed_collection_name: str = ""
    intent_route: IntentRoute = "single_collection"
    detected_language: Literal["en", "ms", "mixed"] = "mixed"
    searched_collections: list[str] = Field(default_factory=list)
    searched_collection_names: list[str] = Field(default_factory=list)
    fallback_applied: bool = False
    rewritten_queries: list[str] = Field(default_factory=list)
    attempt_traces: list[AttemptTraceRecord] = Field(default_factory=list)
    provider_call_count: int = 0
    effective_reasoning_mode: str | None = None
    effective_reasoning_effort: str | None = None
    reasoning_downgrade_reason: str | None = None
    truncated: bool = False


class RAGGraphState(TypedDict):
    """Centralized state passed across all nodes of the bounded LangGraph workflow."""

    question: str
    effective_question: str
    requested_scope: str
    collection_id: str
    collection_name: str
    collection_description: str
    routed_collection_id: str
    routed_collection_name: str
    active_search_collections: list[str]
    searched_collections: list[str]
    searched_collection_names: list[str]
    fallback_applied: bool
    skip_rewriter_on_fallback: bool
    chat_history: list[ChatMessage]
    prior_grounded_answer: str
    prior_grounded_parents: list[ScoredParent]
    prior_substantive_question: str
    prior_turn_failed_or_refused: bool
    inference_mode: Literal["LOCAL_ONPREM", "CLOUD_API"]
    language_filter: str | None
    doc_type_filter: str | None
    detected_language: Literal["en", "ms", "mixed"]
    detected_language_override: Literal["en", "ms", "mixed"] | None
    route: IntentRoute
    rewritten_queries: list[str]
    previous_queries: list[str]
    candidate_parents: list[ParentChunkRecord]
    graph_parent_ids: list[str]
    reranked_parents: list[ScoredParent]
    relevant_parents: list[ScoredParent]
    retry_count: int
    attempt_traces: list[AttemptTraceRecord]
    answer: str
    validated_citations: list[CitationItem]
    citation_mode: Literal["inline", "retrieved_reference", "none"]
    refusal_triggered: bool
    refusal_reason: str
    can_upload_documents: bool
    social_intro: str
    cache_hit_tokens: int
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: int
    reasoning_mode: Literal["auto", "disabled", "enabled"]
    reasoning_effort: Literal["none", "low", "high", "max"]
    max_output_tokens: int
    provider_call_count: int
    truncated: bool
