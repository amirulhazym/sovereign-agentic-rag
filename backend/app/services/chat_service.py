"""Orchestrates chat session memory, auto-routing, dual-mode streaming, and trace persistence."""

import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel

from app.agents.graph import AgenticRAGWorkflow
from app.agents.nodes import auto_select_collection
from app.core.exceptions import (
    AppError,
    CollectionNotFoundError,
    ProviderUnavailableError,
)
from app.providers.base import ChatMessage, LLMProvider
from app.providers.embeddings import EmbeddingProvider, RerankerProvider
from app.repositories.qdrant_repo import VectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.chat import (
    ChatStreamRequest,
    CitationsEventPayload,
    DoneEventPayload,
    ErrorEventPayload,
    NodeStatusEventPayload,
    TokenEventPayload,
)
from app.schemas.workspace import CollectionRead

logger = logging.getLogger(__name__)


def format_sse(event_name: str, payload: BaseModel) -> str:
    """Serialize a typed Pydantic payload into a standard SSE wire frame."""
    return f"event: {event_name}\ndata: {payload.model_dump_json()}\n\n"


def compress_chat_history(
    messages: list[ChatMessage],
    *,
    verbatim_tail: int = 6,
    trigger_threshold: int = 10,
    max_summary_chars: int = 1200,
) -> list[ChatMessage]:
    """Keep last `verbatim_tail` turns verbatim; summarize older turns once > `trigger_threshold`.

    Prevents KV-cache overflow on 16GB local CPU runs and caps token bloat in long demos.
    """
    if len(messages) <= trigger_threshold:
        return list(messages)

    older = messages[:-verbatim_tail]
    recent = messages[-verbatim_tail:]

    bullet_lines: list[str] = []
    used_chars = 0
    for msg in older:
        prefix = "User" if msg.role == "user" else "Assistant"
        compact = re.sub(r"\s+", " ", msg.content).strip()
        if len(compact) > 140:
            compact = compact[:137].rstrip() + "..."
        line = f"- {prefix}: {compact}"
        if used_chars + len(line) > max_summary_chars:
            bullet_lines.append(f"- (... {len(older) - len(bullet_lines)} earlier turns condensed)")
            break
        bullet_lines.append(line)
        used_chars += len(line) + 1

    summary_msg = ChatMessage(
        role="system",
        content=(
            f"Rolling Summary of Earlier Conversation ({len(older)} messages compressed):\n"
            + "\n".join(bullet_lines)
        ),
    )
    return [summary_msg, *recent]


class ChatService:
    """Deep service handling conversation state, sliding-window memory, and SSE streaming."""

    def __init__(
        self,
        *,
        sqlite_repo: SQLiteRepository,
        vector_repo: VectorRepository,
        embedding_provider: EmbeddingProvider,
        reranker_provider: RerankerProvider,
        llm_providers: dict[str, LLMProvider],
        default_inference_mode: Literal["LOCAL_ONPREM", "CLOUD_API"] = "LOCAL_ONPREM",
        max_retries: int = 2,
        reranker_tau_high: float = 0.65,
        reranker_tau_low: float = 0.25,
    ) -> None:
        self._sqlite = sqlite_repo
        self._vectors = vector_repo
        self._embedder = embedding_provider
        self._reranker = reranker_provider
        self._llm_providers = llm_providers
        self._default_mode = default_inference_mode
        self._max_retries = max_retries
        self._tau_high = reranker_tau_high
        self._tau_low = reranker_tau_low

    async def prepare_stream(
        self, request: ChatStreamRequest
    ) -> tuple[CollectionRead, str, list[ChatMessage], Literal["LOCAL_ONPREM", "CLOUD_API"]]:
        """Validate/auto-route collection & provider, compress history, and record user turn."""
        if request.collection_id in {"auto", "all"}:
            collections = await self._sqlite.list_collections()
            if not collections:
                raise CollectionNotFoundError(request.collection_id)
            collection = await auto_select_collection(
                question=request.question,
                collections=collections,
                sqlite_repo=self._sqlite,
                embedding_provider=self._embedder,
            )
        else:
            collection = await self._sqlite.get_collection(request.collection_id)

        mode: Literal["LOCAL_ONPREM", "CLOUD_API"] = (
            request.inference_mode or self._default_mode
        )
        if mode not in self._llm_providers:
            raise ProviderUnavailableError(
                "PROVIDER_NOT_CONFIGURED",
                f"Inference mode '{mode}' is not configured on this server.",
            )

        session_id = request.session_id or f"sess_{uuid4().hex[:12]}"
        await self._sqlite.ensure_chat_session(
            session_id=session_id,
            collection_id=collection.id,
            title=request.question[:60],
        )

        # Load prior turns BEFORE inserting the current user question to avoid duplicate tail
        prior_records = await self._sqlite.list_session_messages(session_id)
        raw_history = [
            ChatMessage(role=msg.role, content=msg.content) for msg in prior_records
        ]
        chat_history = compress_chat_history(raw_history)

        await self._sqlite.append_chat_message(
            session_id=session_id,
            role="user",
            content=request.question,
            inference_mode=mode,
        )
        return collection, session_id, chat_history, mode

    async def stream_events(
        self,
        *,
        request: ChatStreamRequest,
        collection: CollectionRead,
        session_id: str,
        chat_history: list[ChatMessage],
        mode: Literal["LOCAL_ONPREM", "CLOUD_API"],
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[str]:
        """Execute AgenticRAGWorkflow, persist rich execution traces, and yield typed SSE frames."""
        llm_provider = self._llm_providers[mode]
        workflow = AgenticRAGWorkflow(
            sqlite_repo=self._sqlite,
            vector_repo=self._vectors,
            embedding_provider=self._embedder,
            reranker_provider=self._reranker,
            llm_provider=llm_provider,
            max_retries=self._max_retries,
            reranker_tau_high=self._tau_high,
            reranker_tau_low=self._tau_low,
        )
        agent_trace: list[dict[str, Any]] = []
        was_auto_routed = request.collection_id in {"auto", "all"}

        try:
            async for event in workflow.astream_run(
                question=request.question,
                collection_id=collection.id,
                collection_name=collection.name,
                collection_description=collection.description,
                chat_history=chat_history,
                inference_mode=mode,
                language_filter=request.language_filter,
                doc_type_filter=request.doc_type_filter,
            ):
                if is_disconnected is not None and await is_disconnected():
                    logger.info("SSE client disconnected for session_id=%s", session_id)
                    break

                if event.event_type == "node_status":
                    metadata = dict(event.metadata)
                    detail = event.detail
                    if (
                        event.node == "QueryRouter"
                        and event.status == "completed"
                        and was_auto_routed
                    ):
                        metadata["auto_routed"] = True
                        metadata["routed_collection_id"] = collection.id
                        metadata["routed_collection_name"] = collection.name
                        if "auto_collection=" not in detail:
                            detail = f"{detail} auto_collection={collection.id}"

                    payload = NodeStatusEventPayload(
                        node=event.node,
                        status=event.status,
                        attempt=event.attempt,
                        latency_ms=event.latency_ms,
                        detail=detail,
                        metadata=metadata,
                    )
                    if event.status in {"completed", "retrying"}:
                        agent_trace.append(payload.model_dump())
                    yield format_sse("node_status", payload)
                elif event.event_type == "token":
                    yield format_sse("token", TokenEventPayload(delta=event.delta))
                elif event.event_type == "citations":
                    yield format_sse(
                        "citations",
                        CitationsEventPayload(
                            sources=event.citations,
                            citation_mode=event.citation_mode,
                        ),
                    )
                elif event.event_type == "done":
                    message_id = f"msg_{uuid4().hex[:12]}"
                    trace_id = f"trace_{uuid4().hex[:12]}"
                    attempts_serialized = [a.model_dump() for a in event.attempt_traces]

                    all_rewritten: list[str] = []
                    latest_candidates: list[dict[str, Any]] = []
                    latest_grader_verdict = ""
                    for att in attempts_serialized:
                        for q in att.get("rewritten_queries", []):
                            if q not in all_rewritten:
                                all_rewritten.append(q)
                        if att.get("reranker_candidates"):
                            latest_candidates = att["reranker_candidates"]
                        if att.get("grader_decision"):
                            dec = att["grader_decision"]
                            rsn = att.get("grader_reason", "")
                            latest_grader_verdict = f"{dec}: {rsn}".strip(": ")

                    await self._sqlite.append_chat_message(
                        message_id=message_id,
                        session_id=session_id,
                        role="assistant",
                        content=event.answer,
                        inference_mode=mode,
                        citations=[c.model_dump() for c in event.citations],
                        agent_trace=agent_trace,
                        cache_hit_tokens=event.cache_hit_tokens,
                        latency_ms=event.latency_ms,
                    )
                    await self._sqlite.save_execution_trace(
                        trace_id=trace_id,
                        message_id=message_id,
                        session_id=session_id,
                        collection_id=event.routed_collection_id or collection.id,
                        question=request.question,
                        inference_mode=mode,
                        attempts=attempts_serialized,
                        rewritten_queries=all_rewritten,
                        reranker_candidates=latest_candidates,
                        grader_verdict=latest_grader_verdict,
                        ttft_ms=event.ttft_ms,
                        total_latency_ms=event.latency_ms,
                        prompt_tokens=event.prompt_tokens,
                        completion_tokens=event.completion_tokens,
                        cache_hit_tokens=event.cache_hit_tokens,
                        refusal_triggered=event.refusal_triggered,
                        citation_count=len(event.citations),
                    )
                    yield format_sse(
                        "done",
                        DoneEventPayload(
                            message_id=message_id,
                            session_id=session_id,
                            mode=mode,
                            retries_used=event.retries_used,
                            cache_hit_tokens=event.cache_hit_tokens,
                            total_latency_ms=event.latency_ms,
                            refusal_triggered=event.refusal_triggered,
                            trace_id=trace_id,
                            ttft_ms=event.ttft_ms,
                            prompt_tokens=event.prompt_tokens,
                            completion_tokens=event.completion_tokens,
                            routed_collection_id=event.routed_collection_id or collection.id,
                            routed_collection_name=event.routed_collection_name or collection.name,
                            citation_mode=event.citation_mode,
                            attempts=attempts_serialized,
                        ),
                    )
        except AppError as exc:
            yield format_sse(
                "error",
                ErrorEventPayload(
                    code=exc.code,
                    message=exc.message,
                    recoverable=True,
                ),
            )
        except Exception:
            logger.exception("Unexpected SSE stream failure for session_id=%s", session_id)
            yield format_sse(
                "error",
                ErrorEventPayload(
                    code="STREAM_INTERNAL_ERROR",
                    message="An unexpected error occurred while streaming the response.",
                    recoverable=False,
                ),
            )
