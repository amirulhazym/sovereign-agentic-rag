"""Server-side visitor-safe projection models for Public Developer Studio (Step 6).

All public models enforce `extra="forbid"` allowlists and strictly exclude:
- raw model reasoning (`reasoning_content`)
- system prompts and internal prompt templates
- raw tool arguments or raw tool output payloads
- secrets, PINs, API keys, and internal filesystem paths
- other visitors' questions, sessions, or traces
- raw user feedback exports and admin runtime health diagnostics
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.security import redact_sensitive_text
from app.schemas.workspace import DocumentRead, ExecutionTraceRead, ParentChunkRecord

_DECLARED_PUBLIC_TOOLS = frozenset(
    {
        "list_kb_documents",
        "hybrid_search",
        "read_document_section",
        "query_tabular_data",
    }
)


class PublicStudioDocumentItem(BaseModel):
    """Sanitized public view of a READY authorized workspace document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    collection_id: str
    filename: str
    doc_type: str
    language: str
    page_count: int
    chunk_count: int
    created_at: datetime


class PublicDocumentPageSnippet(BaseModel):
    """Bounded sanitized document page preview (with page-level fallback when offsets absent)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int
    section_header: str
    breadcrumb: str
    snippet: str


class PublicDocumentPreviewResponse(BaseModel):
    """Sanitized page-level preview for a single authorized READY document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    collection_id: str
    filename: str
    page_count: int
    pages: list[PublicDocumentPageSnippet] = Field(default_factory=list)


class PublicTraceSummary(BaseModel):
    """Visitor-owned sanitized trace summary (explicit allowlist; no raw prompts/secrets)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trace_id: str
    session_id: str
    collection_id: str
    inference_mode: str
    intent_route: str
    searched_collections: list[str] = Field(default_factory=list)
    fallback_applied: bool = False
    citation_count: int = 0
    refusal_triggered: bool = False
    total_latency_ms: int = 0
    tool_names: list[str] = Field(default_factory=list)
    created_at: datetime


class PublicPublishedEvalSummary(BaseModel):
    """Aggregate published evaluation headline metrics only (zero paths or raw rows)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generated_at: str
    sample_count: int
    pass_rate: float
    judge_count: int


class PublicStudioOverviewResponse(BaseModel):
    """Safe public overview for `/studio` read-only mode."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    app_version: str
    public_demo_mode: bool
    studio_mode: Literal["public_readonly", "admin"]
    accessible_collection_count: int
    ready_document_count: int
    published_eval_summary: PublicPublishedEvalSummary | None = None


def extract_public_tool_names(trace: ExecutionTraceRead) -> list[str]:
    """Extract only allowlisted tool names executed during the trace (never raw arguments)."""
    found: list[str] = []
    for att in trace.attempts:
        reason = str(att.get("grader_reason", ""))
        for tool_name in _DECLARED_PUBLIC_TOOLS:
            if tool_name in reason and tool_name not in found:
                found.append(tool_name)
        for q in att.get("rewritten_queries", []) or []:
            q_str = str(q)
            for tool_name in _DECLARED_PUBLIC_TOOLS:
                if q_str.startswith(f"{tool_name}(") and tool_name not in found:
                    found.append(tool_name)
    return found


def project_public_document(doc: DocumentRead) -> PublicStudioDocumentItem:
    return PublicStudioDocumentItem(
        doc_id=doc.doc_id,
        collection_id=doc.collection_id,
        filename=doc.filename,
        doc_type=doc.doc_type,
        language=doc.language,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        created_at=doc.created_at,
    )


def project_public_page_snippets(
    parents: list[ParentChunkRecord],
    *,
    max_pages: int = 20,
    max_snippet_chars: int = 500,
) -> list[PublicDocumentPageSnippet]:
    pages: list[PublicDocumentPageSnippet] = []
    for p in parents[:max_pages]:
        raw = redact_sensitive_text(p.content.strip())
        if len(raw) > max_snippet_chars:
            raw = raw[: max_snippet_chars - 3].rstrip() + "..."
        pages.append(
            PublicDocumentPageSnippet(
                page_number=p.page_number,
                section_header=redact_sensitive_text(p.section_header)[:120],
                breadcrumb=redact_sensitive_text(p.breadcrumb)[:180],
                snippet=raw,
            )
        )
    return pages


def project_public_trace(trace: ExecutionTraceRead) -> PublicTraceSummary:
    return PublicTraceSummary(
        trace_id=trace.trace_id,
        session_id=trace.session_id,
        collection_id=trace.collection_id,
        inference_mode=trace.inference_mode,
        intent_route=trace.intent_route,
        searched_collections=list(trace.searched_collections),
        fallback_applied=bool(trace.fallback_applied),
        citation_count=trace.citation_count,
        refusal_triggered=bool(trace.refusal_triggered),
        total_latency_ms=trace.total_latency_ms,
        tool_names=extract_public_tool_names(trace),
        created_at=trace.created_at,
    )


def project_published_eval_summary(
    raw_report: dict[str, Any] | None,
) -> PublicPublishedEvalSummary | None:
    if not raw_report or not isinstance(raw_report, dict):
        return None
    summaries = raw_report.get("judge_summaries")
    if not isinstance(summaries, list) or not summaries:
        return None
    pass_rates = [
        float(s.get("pass_rate", 0.0))
        for s in summaries
        if isinstance(s, dict) and isinstance(s.get("pass_rate"), int | float)
    ]
    avg_pass = round(sum(pass_rates) / len(pass_rates), 4) if pass_rates else 0.0
    return PublicPublishedEvalSummary(
        generated_at=str(raw_report.get("generated_at", ""))[:64],
        sample_count=int(raw_report.get("sample_count", 0) or 0),
        pass_rate=avg_pass,
        judge_count=len(summaries),
    )
