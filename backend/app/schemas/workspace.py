"""Pydantic v2 domain schemas for collections, documents, hierarchical chunks, and chat."""

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.services.parsers.base import SupportedDocType


class DocumentStatus(StrEnum):
    """Ingestion lifecycle states persisted in SQLite and polled by Next.js."""

    PENDING = "PENDING"
    INDEXING = "INDEXING"
    READY = "READY"
    FAILED = "FAILED"


class CollectionCreate(BaseModel):
    """Input payload to register a new isolated tenant Collection."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9_]+$")
    name: str = Field(min_length=2, max_length=128)
    description: str = ""
    is_seeded: bool = False


class CollectionRead(BaseModel):
    """Public summary of a Collection workspace."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    description: str
    is_seeded: bool
    document_count: int = 0
    created_at: datetime


class DocumentCreate(BaseModel):
    """Input payload for registering a newly uploaded or seeded document."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    collection_id: str
    filename: str
    doc_type: SupportedDocType
    language: Literal["en", "ms", "mixed"] = "mixed"
    content_hash: str


class DocumentRead(BaseModel):
    """Persisted DocumentRecord metadata exposed by status and listing endpoints."""

    model_config = ConfigDict(from_attributes=True)

    doc_id: str
    collection_id: str
    filename: str
    doc_type: SupportedDocType
    language: Literal["en", "ms", "mixed"]
    content_hash: str
    page_count: int = 0
    chunk_count: int = 0
    status: DocumentStatus
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class ParentChunkRecord(BaseModel):
    """Structure-preserving ParentChunk stored in SQLite for full LLM hydration."""

    model_config = ConfigDict(from_attributes=True)

    parent_id: str
    doc_id: str
    collection_id: str
    filename: str
    page_number: int
    section_header: str
    breadcrumb: str
    content: str
    token_count: int


class ChildChunkRecord(BaseModel):
    """Search-optimized ChildChunk prefixed with a Breadcrumb for Qdrant hybrid indexing."""

    model_config = ConfigDict(frozen=True)

    child_id: str
    parent_id: str
    doc_id: str
    collection_id: str
    filename: str
    page_number: int
    language: Literal["en", "ms", "mixed"]
    doc_type: SupportedDocType
    breadcrumb: str
    content: str


class TabularDatasetRecord(BaseModel):
    """Persisted structured sheet/CSV dataset enabling zero-hallucination numeric queries."""

    model_config = ConfigDict(from_attributes=True)

    table_id: str
    doc_id: str
    collection_id: str
    table_name: str
    columns: list[str]
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0


class ChatSessionRead(BaseModel):
    """Persisted conversation thread (collection_id nullable for empty/social threads)."""

    model_config = ConfigDict(from_attributes=True)

    session_id: str
    collection_id: str | None = None
    title: str
    created_at: datetime


class ChatMessageRead(BaseModel):
    """Persisted user or assistant turn with citations, provenance, and inference telemetry."""

    model_config = ConfigDict(from_attributes=True)

    message_id: str
    session_id: str
    role: Literal["user", "assistant"]
    content: str
    inference_mode: Literal["LOCAL_ONPREM", "CLOUD_API"]
    citations: list[dict[str, Any]] = Field(default_factory=list)
    agent_trace: list[dict[str, Any]] = Field(default_factory=list)
    cache_hit_tokens: int = 0
    latency_ms: int = 0
    response_provenance: str = "legacy_unknown"
    source_message_id: str | None = None
    segments: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime


class SessionRenameRequest(BaseModel):
    """Payload for PATCH /api/v1/sessions/{session_id}."""

    model_config = ConfigDict(frozen=True)

    title: str = Field(min_length=1, max_length=200)


class MessageFeedbackCreate(BaseModel):
    """Payload for POST /api/v1/messages/{message_id}/feedback."""

    model_config = ConfigDict(frozen=True)

    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=1000)


class MessageFeedbackRead(BaseModel):
    """Persisted user thumbs up/down feedback on an assistant response."""

    model_config = ConfigDict(from_attributes=True)

    feedback_id: str
    message_id: str
    session_id: str
    rating: Literal["up", "down"]
    comment: str = ""
    created_at: datetime


class FeedbackExportItem(BaseModel):
    """Feedback turn enriched with user question & assistant answer for eval export."""

    model_config = ConfigDict(frozen=True)

    feedback_id: str
    message_id: str
    session_id: str
    collection_id: str | None = None
    rating: Literal["up", "down"]
    comment: str
    question: str
    answer: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    inference_mode: str
    created_at: datetime


class ExecutionTraceRead(BaseModel):
    """Full non-overwritten execution trace record served to /studio."""

    model_config = ConfigDict(from_attributes=True)

    trace_id: str
    message_id: str
    session_id: str
    collection_id: str
    question: str
    inference_mode: str
    attempts: list[dict[str, Any]] = Field(default_factory=list)
    rewritten_queries: list[str] = Field(default_factory=list)
    reranker_candidates: list[dict[str, Any]] = Field(default_factory=list)
    grader_verdict: str = ""
    ttft_ms: int = 0
    total_latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    refusal_triggered: bool = False
    citation_count: int = 0
    intent_route: str = "single_collection"
    searched_collections: list[str] = Field(default_factory=list)
    fallback_applied: bool = False
    created_at: datetime


class DocumentChunkView(BaseModel):
    """ParentChunk paired with its derived ChildChunk slices for /studio Chunk Inspector."""

    model_config = ConfigDict(frozen=True)

    parent: ParentChunkRecord
    children: list[ChildChunkRecord] = Field(default_factory=list)


class DocumentChunksResponse(BaseModel):
    """Response for GET /api/v1/documents/{doc_id}/chunks."""

    model_config = ConfigDict(frozen=True)

    document: DocumentRead
    parent_count: int
    child_count: int
    chunks: list[DocumentChunkView]


class DeleteResourceResponse(BaseModel):
    """Standard acknowledgement for DELETE endpoints."""

    model_config = ConfigDict(frozen=True)

    deleted: bool
    resource_id: str
