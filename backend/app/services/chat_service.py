"""Orchestrates chat session memory, auto-routing, dual-mode streaming, and trace persistence."""

import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel

from app.agents.agentic_runner import AgenticToolRunner
from app.agents.graph import AgenticRAGWorkflow
from app.agents.nodes import (
    _looks_like_refusal,
    auto_select_collection,
    friendly_collection_name,
    is_explain_previous_cue,
    is_greeting_only,
    is_retry_cue,
)
from app.core.exceptions import (
    AppError,
    CollectionNotFoundError,
    ForbiddenOperationError,
    ProviderUnavailableError,
    SessionNotFoundError,
)
from app.core.rate_limiter import InMemoryIPRateLimiter
from app.core.security import SecurityManager, redact_sensitive_text
from app.providers.base import ChatMessage, LLMProvider, estimate_llm_cost_usd
from app.providers.embeddings import EmbeddingProvider, RerankerProvider, ScoredParent
from app.providers.registry import (
    BYOKProviderOverride,
    LLMProviderRegistry,
    validate_byok_mode_compatibility,
)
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
from app.schemas.workspace import ChatMessageRead, CollectionRead, ParentChunkRecord

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PriorTurnContext:
    """Grounded provenance & recovery metadata extracted from persisted session turns."""

    prior_grounded_answer: str = ""
    prior_grounded_parents: list[ScoredParent] = field(default_factory=list)
    prior_substantive_question: str = ""
    prior_turn_failed_or_refused: bool = False


def format_sse(event_name: str, payload: BaseModel) -> str:
    """Serialize a typed Pydantic payload into a standard SSE wire frame."""
    return f"event: {event_name}\ndata: {payload.model_dump_json()}\n\n"


def sanitize_chat_history(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Strip orphaned unanswered user turns and blank assistant replies for strict alternation.

    Ensures Qwen/Ollama and DeepSeek always receive strictly alternating `user -> assistant`
    pairs prior to appending the current user turn.
    """
    cleaned: list[ChatMessage] = []
    pending_user: ChatMessage | None = None
    for msg in messages:
        text = msg.content.strip()
        if msg.role == "system":
            if text:
                cleaned.append(msg)
            continue
        if msg.role == "user":
            if text:
                pending_user = ChatMessage(role="user", content=text)
            continue
        if msg.role == "assistant":
            if pending_user is not None and text:
                cleaned.append(pending_user)
                cleaned.append(ChatMessage(role="assistant", content=text))
                pending_user = None
            elif pending_user is not None:
                pending_user = None
    return cleaned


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


def _is_refusal_record(msg: ChatMessageRead) -> bool:
    if msg.role != "assistant":
        return False
    if not msg.content.strip():
        return True
    if any(
        isinstance(step, dict) and "refusal" in str(step.get("node", "")).lower()
        for step in msg.agent_trace
    ):
        return True
    return len(msg.citations) == 0 and _looks_like_refusal(msg.content)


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
        llm_registry: LLMProviderRegistry | None = None,
        security_manager: SecurityManager | None = None,
        rate_limiter: InMemoryIPRateLimiter | None = None,
        cloud_model_name: str = "deepseek-flash",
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
        self._llm_registry = llm_registry or LLMProviderRegistry(default_providers=llm_providers)
        self._security = security_manager
        self._rate_limiter = rate_limiter
        self._cloud_model_name = cloud_model_name
        self._default_mode = default_inference_mode
        self._max_retries = max_retries
        self._tau_high = reranker_tau_high
        self._tau_low = reranker_tau_low

    async def _build_prior_turn_context(
        self,
        prior_records: list[ChatMessageRead],
        fallback_collection_id: str,
    ) -> PriorTurnContext:
        if not prior_records:
            return PriorTurnContext()

        last_record = prior_records[-1]
        prior_failed_or_refused = (
            last_record.role == "user" or _is_refusal_record(last_record)
        )

        prior_substantive = ""
        for rec in reversed(prior_records):
            if rec.role != "user":
                continue
            text = rec.content.strip()
            if not text:
                continue
            if is_greeting_only(text) or is_retry_cue(text) or is_explain_previous_cue(text):
                continue
            prior_substantive = text
            break

        grounded_rec: ChatMessageRead | None = None
        for rec in reversed(prior_records):
            if rec.role == "assistant" and not _is_refusal_record(rec) and rec.citations:
                grounded_rec = rec
                break
        if grounded_rec is None:
            for rec in reversed(prior_records):
                if rec.role == "assistant" and not _is_refusal_record(rec) and rec.content.strip():
                    grounded_rec = rec
                    break

        if grounded_rec is None:
            return PriorTurnContext(
                prior_substantive_question=prior_substantive,
                prior_turn_failed_or_refused=prior_failed_or_refused,
            )

        doc_pages: list[tuple[str, int]] = []
        score_by_doc_page: dict[tuple[str, int], float] = {}
        raw_cites_by_doc_page: dict[tuple[str, int], dict[str, Any]] = {}
        for cit in grounded_rec.citations:
            if not isinstance(cit, dict):
                continue
            doc_id = str(cit.get("doc_id", "")).strip()
            page = int(cit.get("page", 1) or 1)
            if not doc_id:
                continue
            key = (doc_id, page)
            if key not in raw_cites_by_doc_page:
                doc_pages.append(key)
                raw_cites_by_doc_page[key] = cit
                score_by_doc_page[key] = float(cit.get("score", 0.9) or 0.9)

        hydrated_parents = await self._sqlite.get_parent_chunks_by_doc_pages(doc_pages)
        scored_parents: list[ScoredParent] = []
        found_pairs: set[tuple[str, int]] = set()
        for parent in hydrated_parents:
            pair = (parent.doc_id, parent.page_number)
            found_pairs.add(pair)
            scored_parents.append(
                ScoredParent(parent=parent, score=score_by_doc_page.get(pair, 0.9))
            )

        # Fallback if a cited document was deleted since the previous turn
        for pair in doc_pages:
            if pair in found_pairs:
                continue
            cit = raw_cites_by_doc_page[pair]
            text_body = str(cit.get("content") or cit.get("snippet") or "").strip()
            if not text_body:
                continue
            doc_id, page = pair
            scored_parents.append(
                ScoredParent(
                    parent=ParentChunkRecord(
                        parent_id=f"{doc_id}_p{page}_cited",
                        doc_id=doc_id,
                        collection_id=fallback_collection_id,
                        filename=str(cit.get("filename") or f"{doc_id}.md"),
                        page_number=page,
                        section_header="Cited Section",
                        breadcrumb=str(cit.get("breadcrumb") or f"{doc_id} | Page {page}"),
                        content=text_body,
                        token_count=max(len(text_body.split()), 1),
                    ),
                    score=score_by_doc_page.get(pair, 0.9),
                )
            )

        return PriorTurnContext(
            prior_grounded_answer=grounded_rec.content.strip(),
            prior_grounded_parents=scored_parents,
            prior_substantive_question=prior_substantive,
            prior_turn_failed_or_refused=prior_failed_or_refused,
        )

    async def prepare_stream_with_context(
        self,
        request: ChatStreamRequest,
        *,
        byok_override: BYOKProviderOverride | None = None,
        visitor_id: str | None = None,
    ) -> tuple[
        CollectionRead,
        str,
        list[ChatMessage],
        Literal["LOCAL_ONPREM", "CLOUD_API"],
        PriorTurnContext,
    ]:
        """Validate/auto-route collection & provider, sanitize history, and return prior context."""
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
        if byok_override is not None:
            # Validate BYOK config, outbound SSRF policy, and mode compatibility
            override_cfg = self._llm_registry.resolve_override_config(byok_override)
            validate_byok_mode_compatibility(override_cfg, mode)
            if self._security is not None:
                self._security.validate_outbound_provider_url(
                    override_cfg.base_url,
                    provider_type=override_cfg.provider_type,
                )
        elif mode not in self._llm_providers:
            raise ProviderUnavailableError(
                "PROVIDER_NOT_CONFIGURED",
                f"Inference mode '{mode}' is not configured on this server.",
            )

        requested_session_id = request.session_id
        explicit_scope = request.collection_id not in {"auto", "all"}
        if requested_session_id:
            if visitor_id is not None:
                owner_info = await self._sqlite.get_chat_session_owner(requested_session_id)
                if owner_info is None:
                    raise SessionNotFoundError(requested_session_id)
                owner_session, owner_vid = owner_info
                if not visitor_id or owner_vid != visitor_id:
                    raise ForbiddenOperationError(
                        "You do not have access to this conversation session.",
                        code="SESSION_ACCESS_DENIED",
                    )
                if explicit_scope and owner_session.collection_id != collection.id:
                    # Isolate explicit Collection A -> Collection B switches into a fresh session
                    requested_session_id = None
            elif explicit_scope:
                existing_session = await self._sqlite.get_chat_session(requested_session_id)
                if existing_session is not None and existing_session.collection_id != collection.id:
                    requested_session_id = None

        session_id = requested_session_id or f"sess_{uuid4().hex[:12]}"
        await self._sqlite.ensure_chat_session(
            session_id=session_id,
            collection_id=collection.id,
            title=request.question[:60],
            visitor_id=visitor_id or "",
        )

        # Load prior turns BEFORE inserting the current user question to avoid duplicate tail
        prior_records = await self._sqlite.list_session_messages(
            session_id,
            visitor_id=visitor_id,
        )
        prior_ctx = await self._build_prior_turn_context(prior_records, collection.id)

        raw_history = [
            ChatMessage(role=msg.role, content=msg.content) for msg in prior_records
        ]
        sanitized_history = sanitize_chat_history(raw_history)
        chat_history = compress_chat_history(sanitized_history)

        await self._sqlite.append_chat_message(
            session_id=session_id,
            role="user",
            content=request.question,
            inference_mode=mode,
        )
        return collection, session_id, chat_history, mode, prior_ctx

    async def prepare_stream(
        self, request: ChatStreamRequest
    ) -> tuple[CollectionRead, str, list[ChatMessage], Literal["LOCAL_ONPREM", "CLOUD_API"]]:
        """Validate/auto-route collection & provider, sanitize history, and record user turn."""
        collection, session_id, chat_history, mode, _ = (
            await self.prepare_stream_with_context(request)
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
        prior_ctx: PriorTurnContext | None = None,
        byok_override: BYOKProviderOverride | None = None,
        visitor_id: str | None = None,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
        spend_reservation_id: str = "",
    ) -> AsyncIterator[str]:
        """Execute AgenticRAGWorkflow, persist rich execution traces, and yield typed SSE frames."""
        ephemeral_client = None
        if byok_override is not None:
            override_cfg = self._llm_registry.resolve_override_config(byok_override)
            llm_provider, ephemeral_client = self._llm_registry.build_ephemeral_adapter(
                override_cfg
            )
        else:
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
        if prior_ctx is None:
            persisted_records = await self._sqlite.list_session_messages(
                session_id,
                visitor_id=visitor_id,
            )
            if (
                persisted_records
                and persisted_records[-1].role == "user"
                and persisted_records[-1].content == request.question
            ):
                persisted_records = persisted_records[:-1]
            prior_ctx = await self._build_prior_turn_context(
                persisted_records, collection.id
            )
        effective_scope = "auto" if was_auto_routed else collection.id

        try:
            if request.rag_mode == "agentic":
                runner = AgenticToolRunner(
                    sqlite_repo=self._sqlite,
                    vector_repo=self._vectors,
                    embedding_provider=self._embedder,
                    reranker_provider=self._reranker,
                    llm_provider=llm_provider,
                    max_steps=5,
                )
                event_stream = runner.astream_run(
                    question=request.question,
                    collection_id="auto" if was_auto_routed else collection.id,
                    requested_scope=effective_scope,
                    collection_name=friendly_collection_name(collection.id, collection.name),
                    collection_description=collection.description,
                    chat_history=chat_history,
                    inference_mode=mode,
                    language_filter=request.language_filter,
                    doc_type_filter=request.doc_type_filter,
                )
            else:
                event_stream = workflow.astream_run(
                    question=request.question,
                    collection_id="auto" if was_auto_routed else collection.id,
                    requested_scope=effective_scope,
                    collection_name=friendly_collection_name(collection.id, collection.name),
                    collection_description=collection.description,
                    chat_history=chat_history,
                    prior_grounded_answer=prior_ctx.prior_grounded_answer,
                    prior_grounded_parents=prior_ctx.prior_grounded_parents,
                    prior_substantive_question=prior_ctx.prior_substantive_question,
                    prior_turn_failed_or_refused=prior_ctx.prior_turn_failed_or_refused,
                    inference_mode=mode,
                    language_filter=request.language_filter,
                    doc_type_filter=request.doc_type_filter,
                )

            async for event in event_stream:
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
                        metadata.setdefault("auto_routed", True)
                        metadata.setdefault("routed_collection_id", collection.id)
                        metadata.setdefault(
                            "routed_collection_name",
                            friendly_collection_name(collection.id, collection.name),
                        )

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
                    for q in event.rewritten_queries:
                        if q not in all_rewritten:
                            all_rewritten.append(q)

                    final_collection_id = event.routed_collection_id or collection.id
                    final_collection_name = (
                        event.routed_collection_name
                        or friendly_collection_name(collection.id, collection.name)
                    )
                    searched_cols = event.searched_collections or (
                        [final_collection_id]
                        if final_collection_id and final_collection_id not in {"auto", "all"}
                        else []
                    )
                    searched_names = event.searched_collection_names or (
                        [final_collection_name] if final_collection_name else []
                    )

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
                        collection_id=final_collection_id,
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
                        intent_route=event.intent_route,
                        searched_collections=searched_cols,
                        fallback_applied=event.fallback_applied,
                        visitor_id=visitor_id or "",
                    )
                    if (
                        self._rate_limiter is not None
                        and mode == "CLOUD_API"
                        and (byok_override is None or not byok_override.api_key)
                    ):
                        # Account conservatively for Fast RAG control nodes (QueryRewriter /
                        # RelevanceGrader) whose structured calls omit provider usage metrics,
                        # without mutating event.prompt_tokens shown in UI traces.
                        billed_prompt = event.prompt_tokens
                        billed_completion = event.completion_tokens
                        if request.rag_mode != "agentic" and billed_prompt + billed_completion > 0:
                            control_nodes_run = sum(
                                1
                                for step in agent_trace
                                if isinstance(step, dict)
                                and step.get("node") in {"QueryRewriter", "RelevanceGrader"}
                            )
                            billed_prompt += control_nodes_run * 600
                            billed_completion += control_nodes_run * 120
                        turn_cost = estimate_llm_cost_usd(
                            model=self._cloud_model_name,
                            prompt_tokens=billed_prompt,
                            completion_tokens=billed_completion,
                            cache_hit_tokens=event.cache_hit_tokens,
                        )
                        if spend_reservation_id:
                            await self._rate_limiter.asettle_spend(
                                spend_reservation_id, turn_cost
                            )
                        elif turn_cost > 0.0:
                            await self._rate_limiter.arecord_hosted_spend(turn_cost)
                    yield format_sse(
                        "done",
                        DoneEventPayload(
                            message_id=message_id,
                            session_id=session_id,
                            mode=mode,
                            rag_mode=request.rag_mode,
                            retries_used=event.retries_used,
                            cache_hit_tokens=event.cache_hit_tokens,
                            total_latency_ms=event.latency_ms,
                            refusal_triggered=event.refusal_triggered,
                            trace_id=trace_id,
                            ttft_ms=event.ttft_ms,
                            prompt_tokens=event.prompt_tokens,
                            completion_tokens=event.completion_tokens,
                            routed_collection_id=final_collection_id,
                            routed_collection_name=final_collection_name,
                            intent_route=event.intent_route,
                            detected_language=event.detected_language,
                            searched_collections=searched_cols,
                            searched_collection_names=searched_names,
                            fallback_applied=event.fallback_applied,
                            citation_mode=event.citation_mode,
                            attempts=attempts_serialized,
                        ),
                    )
        except AppError as exc:
            yield format_sse(
                "error",
                ErrorEventPayload(
                    code=exc.code,
                    message=redact_sensitive_text(exc.message),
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
        finally:
            if ephemeral_client is not None:
                await ephemeral_client.aclose()
