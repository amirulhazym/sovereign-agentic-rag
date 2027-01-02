"""Orchestrates chat session memory, auto-routing, dual-mode streaming, and trace persistence."""

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel

from app.agents.agentic_runner import AgenticToolRunner
from app.agents.conversation_router import (
    AccessibleDocumentSummary,
    ConversationDecision,
    RuntimeCapabilities,
    build_deterministic_reply,
    build_mixed_social_intro,
    decide_conversation_action,
)
from app.agents.graph import AgenticRAGWorkflow
from app.agents.nodes import (
    _looks_like_refusal,
    auto_select_collection,
    friendly_collection_name,
    is_explain_previous_cue,
    is_greeting_only,
    is_retry_cue,
)
from app.agents.routing.clarification_state import (
    DEFAULT_CLARIFICATION_TTL_SECONDS,
    PendingClarificationRecord,
    matches_pending_topic,
)
from app.agents.routing.decision_contract import (
    ConversationPolicyDecision,
    build_policy_decision,
)
from app.agents.routing.scope import (
    build_out_of_scope_refusal,
    is_earlier_provenance_reference,
)
from app.agents.routing.semantic_interpreter import (
    SemanticIntentInterpreter,
    SemanticRoutingMode,
    map_semantic_to_decision,
)
from app.core.exceptions import (
    AppError,
    CollectionNotFoundError,
    ForbiddenOperationError,
    ProviderUnavailableError,
    SessionNotFoundError,
)
from app.core.rate_limiter import InMemoryIPRateLimiter, TurnUsageLedger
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
    ResponseSegment,
    TokenEventPayload,
)
from app.schemas.telemetry import StageTelemetry, TelemetryRecorder
from app.schemas.workspace import (
    ChatMessageRead,
    CollectionRead,
    DocumentStatus,
    ParentChunkRecord,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PriorTurnContext:
    """Grounded provenance & recovery metadata extracted from persisted session turns."""

    prior_grounded_answer: str = ""
    prior_grounded_parents: list[ScoredParent] = field(default_factory=list)
    prior_grounded_message_id: str | None = None
    prior_grounded_citations: list[dict[str, Any]] = field(default_factory=list)
    prior_grounded_was_agentic: bool = False
    prior_last_assistant_provenance: str = ""
    prior_last_assistant_citations: list[dict[str, Any]] = field(default_factory=list)
    prior_last_assistant_was_agentic: bool = False
    prior_last_assistant_source_message_id: str | None = None
    prior_last_turn_was_brief_gratitude: bool = False
    prior_substantive_question: str = ""
    prior_turn_failed_or_refused: bool = False
    prior_turn_was_out_of_scope: bool = False


@dataclass(slots=True)
class PreparedChatTurn:
    """Validated pre-stream turn state including shared ConversationDecision & policy."""

    collection: CollectionRead | None
    session_id: str
    chat_history: list[ChatMessage]
    mode: Literal["LOCAL_ONPREM", "CLOUD_API"]
    prior_ctx: PriorTurnContext
    decision: ConversationDecision
    persist_session: bool = True
    router_ms: int | None = None
    workspace_probe_ms: int | None = None
    semantic_ms: int | None = None
    semantic_fallback_reason: str | None = None
    policy: ConversationPolicyDecision | None = None
    requires_semantic_interpretation: bool = False
    valid_session_message_ids: set[str] = field(default_factory=set)
    prior_collection_id: str = ""
    pending_clarification: PendingClarificationRecord | None = None


def verified_paths_from_parents(paths, authorized_parents, ready_revisions):
    """Keep a path only if every supporting page belongs to its current document."""
    ids: dict[str, None] = {}
    count = 0
    for path in paths:
        edges = path.get("edges") or []
        if not edges:
            continue
        for edge in edges:
            parent = authorized_parents.get(edge.get("chunk_id"))
            if (
                not parent
                or parent.doc_id != edge.get("doc_id")
                or parent.collection_id != edge.get("collection_id")
                or parent.page_number != edge.get("page_number")
                or not edge.get("revision")
                or ready_revisions.get(parent.doc_id) != edge["revision"]
            ):
                break
        else:
            count += 1
            for edge in edges:
                ids[edge["chunk_id"]] = None
    return count, list(ids)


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


def _inference_question(text: str) -> str:
    """Reapply scope policy to persisted questions, including pre-upgrade sessions."""
    decision = decide_conversation_action(text)
    if decision.action in {"out_of_scope", "security_refusal"}:
        return ""
    if decision.action == "mixed":
        return decision.factual_subquery.strip()
    return text.strip()


def _inference_answer(record: ChatMessageRead) -> str:
    if record.segments:
        return "\n\n".join(
            str(segment.get("text", "")).strip()
            for segment in record.segments
            if segment.get("type") != "partial_refusal"
        )
    return record.content.strip()


def _inference_history(records: list[ChatMessageRead]) -> list[ChatMessage]:
    """Project complete pairs before compression. Keep the display transcript intact."""
    history: list[ChatMessage] = []
    for user, reply in zip(records, records[1:], strict=False):
        if user.role != "user" or reply.role != "assistant":
            continue
        if reply.response_provenance in {"out_of_scope", "security_refusal"}:
            continue
        question = _inference_question(user.content)
        answer = _inference_answer(reply)
        if question and answer:
            history.extend(
                [
                    ChatMessage(role="user", content=question),
                    ChatMessage(role="assistant", content=answer),
                ]
            )
    return history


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


class _TurnProvider:
    """Observe actual provider dispatch, independent of queued graph/SSE events."""

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider
        self.started = False
        self.streaming = False

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._provider, name)
        if name not in ("stream_answer", "generate_structured"):
            return method

        # Adapters inspect the original signature for tool and reasoning capabilities.
        @wraps(method)
        def dispatch(*args: Any, **kwargs: Any) -> Any:
            self.started = True
            self.streaming |= name == "stream_answer"
            return method(*args, **kwargs)

        return dispatch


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
        crag_exhausted_score_threshold: float = 0.08,
        fast_rag_reasoning_mode: Literal["auto", "disabled", "enabled"] = "auto",
        agentic_reasoning_mode: Literal["auto", "disabled", "enabled"] = "auto",
        fast_rag_reasoning_max_effort: Literal["low", "high", "max"] = "high",
        agentic_reasoning_max_effort: Literal["low", "high", "max"] = "high",
        monotonic_clock: Callable[[], float] = time.perf_counter,
        telemetry_spans_enabled: bool = True,
        semantic_routing_mode: SemanticRoutingMode = "hybrid",
        graph_augmentation_service: Any | None = None,
        redis_quota_store: Any | None = None,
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
        self._exhausted_score_threshold = float(crag_exhausted_score_threshold)
        self._fast_reasoning_mode = fast_rag_reasoning_mode
        self._agentic_reasoning_mode = agentic_reasoning_mode
        self._fast_reasoning_max_effort = fast_rag_reasoning_max_effort
        self._agentic_reasoning_max_effort = agentic_reasoning_max_effort
        self._clock = monotonic_clock
        self._telemetry_spans_enabled = telemetry_spans_enabled
        self._semantic_routing_mode: SemanticRoutingMode = semantic_routing_mode
        self._semantic_interpreter = SemanticIntentInterpreter(clock=monotonic_clock)
        self._graph_aug = graph_augmentation_service
        self._redis_quota_store = redis_quota_store

    async def _build_prior_turn_context(
        self,
        prior_records: list[ChatMessageRead],
        fallback_collection_id: str,
        *,
        hydrate_parents: bool = True,
    ) -> PriorTurnContext:
        if not prior_records:
            return PriorTurnContext()

        last_record = prior_records[-1]
        prior_failed_or_refused = last_record.role == "user" or _is_refusal_record(last_record)
        prior_was_oos = (
            last_record.role == "assistant"
            and not last_record.citations
            and (
                last_record.response_provenance in {"out_of_scope", "security_refusal"}
                or "outside my scope" in last_record.content.lower()
                or "di luar skop saya" in last_record.content.lower()
                or "override my operating rules" in last_record.content.lower()
                or "memintas peraturan operasi" in last_record.content.lower()
            )
        )

        prior_substantive = ""
        for rec in reversed(prior_records):
            if rec.role != "user":
                continue
            text = _inference_question(rec.content)
            if not text:
                continue
            if is_greeting_only(text) or is_retry_cue(text) or is_explain_previous_cue(text):
                continue
            prior_substantive = text
            break

        last_asst: ChatMessageRead | None = None
        last_user: ChatMessageRead | None = None
        for rec in reversed(prior_records):
            if last_asst is None and rec.role == "assistant":
                last_asst = rec
            elif last_asst is not None and last_user is None and rec.role == "user":
                last_user = rec
                break

        grounded_rec: ChatMessageRead | None = None
        for rec in reversed(prior_records):
            if rec.role == "assistant" and not _is_refusal_record(rec) and rec.citations:
                grounded_rec = rec
                break

        last_asst_prov = last_asst.response_provenance if last_asst else ""
        last_turn_was_brief_gratitude = bool(
            last_asst is not None
            and last_asst_prov == "social"
            and last_user is not None
            and any(
                tok in last_user.content.lower()
                for tok in (
                    "thanks",
                    "thank you",
                    "tq",
                    "terima kasih",
                    "appreciated",
                    "awesome",
                    "great",
                    "okay",
                    "ok",
                    "baik",
                    "mantap",
                )
            )
        )
        if last_turn_was_brief_gratitude and grounded_rec is not None:
            # Bridge thanks and source confirmations only within one grounded thread.
            # A legacy source pointer alone cannot jump over an intervening topic.
            for rec in reversed(prior_records):
                if rec is grounded_rec:
                    break
                if rec.role != "assistant" or rec.response_provenance == "social":
                    continue
                if (
                    rec.response_provenance == "runtime_metadata"
                    and rec.source_message_id == grounded_rec.message_id
                ):
                    continue
                last_turn_was_brief_gratitude = False
                break
        last_asst_cites: list[dict[str, Any]] = list(last_asst.citations) if last_asst else []
        last_asst_src_id: str | None = (
            getattr(last_asst, "source_message_id", None) if last_asst else None
        )
        if last_asst and not last_asst_cites and last_asst_src_id:
            src_rec = next((r for r in prior_records if r.message_id == last_asst_src_id), None)
            if src_rec and src_rec.citations:
                last_asst_cites = list(src_rec.citations)

        def _trace_is_agentic(rec: ChatMessageRead | None) -> bool:
            if rec is None:
                return False
            for step in rec.agent_trace:
                if not isinstance(step, dict):
                    continue
                node = str(step.get("node", ""))
                meta = step.get("metadata") or {}
                if node.startswith("Tool:") or node == "AgentPlanner":
                    return True
                if isinstance(meta, dict) and meta.get("rag_mode") == "agentic":
                    return True
            return False

        last_asst_was_agentic = _trace_is_agentic(last_asst)
        grounded_was_agentic = _trace_is_agentic(grounded_rec)

        if grounded_rec is None or not hydrate_parents:
            return PriorTurnContext(
                prior_grounded_answer=_inference_answer(grounded_rec) if grounded_rec else "",
                prior_grounded_message_id=grounded_rec.message_id if grounded_rec else None,
                prior_grounded_citations=list(grounded_rec.citations) if grounded_rec else [],
                prior_grounded_was_agentic=grounded_was_agentic,
                prior_last_assistant_provenance=last_asst_prov,
                prior_last_assistant_citations=last_asst_cites,
                prior_last_assistant_was_agentic=last_asst_was_agentic,
                prior_last_assistant_source_message_id=last_asst_src_id,
                prior_last_turn_was_brief_gratitude=last_turn_was_brief_gratitude,
                prior_substantive_question=prior_substantive,
                prior_turn_failed_or_refused=prior_failed_or_refused,
                prior_turn_was_out_of_scope=prior_was_oos,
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
            prior_grounded_answer=_inference_answer(grounded_rec),
            prior_grounded_parents=scored_parents,
            prior_grounded_message_id=grounded_rec.message_id,
            prior_grounded_citations=list(grounded_rec.citations),
            prior_substantive_question=prior_substantive,
            prior_turn_failed_or_refused=prior_failed_or_refused,
            prior_turn_was_out_of_scope=prior_was_oos,
        )

    async def prepare_preflight(
        self,
        request: ChatStreamRequest,
        *,
        byok_override: BYOKProviderOverride | None = None,
        visitor_id: str | None = None,
        capabilities: RuntimeCapabilities | None = None,
        persist_user_message: bool = False,
    ) -> PreparedChatTurn:
        """Pure preflight with ZERO paid calls (auth, SSRF, scope, deterministic fast-path)."""
        return await self.prepare_turn(
            request,
            byok_override=byok_override,
            visitor_id=visitor_id,
            capabilities=capabilities,
            persist_user_message=persist_user_message,
        )

    async def prepare_turn(
        self,
        request: ChatStreamRequest,
        *,
        byok_override: BYOKProviderOverride | None = None,
        visitor_id: str | None = None,
        capabilities: RuntimeCapabilities | None = None,
        persist_user_message: bool = False,
    ) -> PreparedChatTurn:
        """Validate session ownership, classify intent before expensive work, and resolve scope."""
        _ = capabilities
        mode: Literal["LOCAL_ONPREM", "CLOUD_API"] = request.inference_mode or self._default_mode
        # Always validate BYOK outbound URLs immediately (fail-closed 403 SSRF protection)
        if byok_override is not None and self._security is not None:
            override_cfg_pre = self._llm_registry.resolve_override_config(byok_override)
            validate_byok_mode_compatibility(override_cfg_pre, mode)
            self._security.validate_outbound_provider_url(
                override_cfg_pre.base_url,
                provider_type=override_cfg_pre.provider_type,
            )
        requested_session_id = request.session_id
        explicit_scope = request.collection_id not in {"auto", "all"}

        # 1. Verify session ownership FIRST before returning any data or invoking models/search
        prior_records: list[ChatMessageRead] = []
        prior_collection_id = ""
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
                prior_collection_id = owner_session.collection_id
                if explicit_scope and owner_session.collection_id != request.collection_id:
                    requested_session_id = None
            else:
                existing_session = await self._sqlite.get_chat_session(requested_session_id)
                if existing_session is not None:
                    prior_collection_id = existing_session.collection_id
                    if explicit_scope and existing_session.collection_id != request.collection_id:
                        requested_session_id = None

        pending_clarification: PendingClarificationRecord | None = None
        if requested_session_id:
            prior_records = await self._sqlite.list_session_messages(
                requested_session_id,
                visitor_id=visitor_id,
            )
            pending_clarification = await self._sqlite.get_pending_clarification(
                workspace_id="default",
                visitor_id=visitor_id or "",
                session_id=requested_session_id,
            )
            if (
                pending_clarification is not None
                and explicit_scope
                and pending_clarification.collection_scope not in {"auto", request.collection_id}
            ):
                await self._sqlite.clear_pending_clarification(
                    workspace_id="default",
                    visitor_id=visitor_id or "",
                    session_id=requested_session_id,
                )
                pending_clarification = None

        fallback_cid = request.collection_id if explicit_scope else (prior_collection_id or "auto")
        # Lazy evidence hydration: do NOT load ParentChunks before intent classification!
        light_ctx = await self._build_prior_turn_context(
            prior_records, fallback_cid, hydrate_parents=False
        )
        sanitized_history = _inference_history(prior_records)
        chat_history = compress_chat_history(sanitized_history)

        has_grounded_prior = bool(light_ctx.prior_grounded_answer)
        router_t0 = self._clock()
        decision = decide_conversation_action(
            request.question,
            scope="auto" if not explicit_scope else request.collection_id,
            chat_history=chat_history,
            has_prior_grounded_answer=has_grounded_prior,
            prior_turn_failed_or_refused=light_ctx.prior_turn_failed_or_refused,
            prior_turn_was_out_of_scope=light_ctx.prior_turn_was_out_of_scope,
        )
        router_ms = max(int((self._clock() - router_t0) * 1000), 0)
        workspace_probe_ms: int | None = None

        # Step 4: Advance an active pending clarification instead of repeating generic text!
        if (
            pending_clarification is not None
            and not decision.needs_evidence
            and decision.action == "clarify"
            and matches_pending_topic(pending_clarification, request.question)
        ):
            decision = decision.model_copy(
                update={
                    "reason_code": "pending_clarification_advance",
                    "semantic_topic": pending_clarification.topic,
                    "needs_workspace_probe": False,
                }
            )

        # F02/F03: Run lightweight authorized SQLite FTS5 probe ONLY on genuinely uncertain
        # inputs (never on obvious greetings or confidently refused out-of-scope requests).
        if decision.needs_workspace_probe:
            allowed_probe_cols: list[str] | None = (
                [request.collection_id] if explicit_scope else None
            )
            probe = await self._sqlite.probe_workspace_relevance(
                query=decision.factual_subquery or request.question,
                allowed_collection_ids=allowed_probe_cols,
                limit=5,
            )
            workspace_probe_ms = probe.latency_ms
            if probe.hits:
                decision = decision.model_copy(
                    update={
                        "action": "retrieve",
                        "intent_route": "single_collection",
                        "needs_evidence": True,
                        "reason_code": f"{probe.backend}_workspace_match",
                        "needs_workspace_probe": False,
                    }
                )
            else:
                decision = decision.model_copy(
                    update={
                        "reason_code": "uncertain_scope_clarification",
                        "needs_workspace_probe": False,
                    }
                )

        policy = build_policy_decision(
            action=decision.action,
            intent_route=decision.intent_route,
            language=decision.language,
            reason_code=decision.reason_code,
            needs_evidence=decision.needs_evidence,
            social_subtype=decision.social_subtype,
            rag_mode=request.rag_mode,
            inference_mode=mode,
            has_byok_key=bool(byok_override and byok_override.api_key),
            fast_reasoning_mode=self._fast_reasoning_mode,
            agentic_reasoning_mode=self._agentic_reasoning_mode,
            fast_reasoning_max_effort=self._fast_reasoning_max_effort,
            agentic_reasoning_max_effort=self._agentic_reasoning_max_effort,
        )
        prior_ctx = (
            await self._build_prior_turn_context(prior_records, fallback_cid, hydrate_parents=True)
            if decision.action == "explain_previous"
            else light_ctx
        )

        # 2. Deterministic zero-LLM turns skip provider checks & embedding auto-selection
        if not decision.needs_evidence:
            collection: CollectionRead | None = None
            if explicit_scope:
                collection = await self._sqlite.get_collection(request.collection_id)
            elif prior_collection_id:
                # Preserve existing session collection context only if already bound
                all_cols = await self._sqlite.list_collections()
                collection = next((c for c in all_cols if c.id == prior_collection_id), None)
            # F09: Fresh auto-scope non-evidence turns keep collection=None (never all_cols[0]!)

            session_id = requested_session_id or f"sess_{uuid4().hex[:12]}"
            # Empty-KB threads can now persist cleanly with collection_id=NULL!
            persist_session = True
            if persist_session and persist_user_message:
                await self._sqlite.ensure_chat_session(
                    session_id=session_id,
                    collection_id=collection.id if collection is not None else None,
                    title=request.question[:60],
                    visitor_id=visitor_id or "",
                )
                await self._sqlite.append_chat_message(
                    session_id=session_id,
                    role="user",
                    content=request.question,
                    inference_mode=mode,
                )
            return PreparedChatTurn(
                collection=collection,
                session_id=session_id,
                chat_history=chat_history,
                mode=mode,
                prior_ctx=prior_ctx,
                decision=decision,
                persist_session=persist_session,
                router_ms=router_ms,
                workspace_probe_ms=workspace_probe_ms,
                policy=policy,
                requires_semantic_interpretation=self._should_invoke_semantic(decision),
                valid_session_message_ids={r.message_id for r in prior_records},
                prior_collection_id=prior_collection_id,
                pending_clarification=pending_clarification,
            )

        # 3. Evidence/LLM turns validate collection & provider strictly
        if not explicit_scope:
            collections = await self._sqlite.list_collections()
            if not collections:
                raise CollectionNotFoundError(request.collection_id)
            sticky_cid = ""
            if decision.action in {"followup", "explain_previous", "retry_previous"}:
                if prior_ctx.prior_grounded_parents:
                    sticky_cid = prior_ctx.prior_grounded_parents[0].parent.collection_id
                elif prior_collection_id:
                    sticky_cid = prior_collection_id
            sticky_col = next((c for c in collections if c.id == sticky_cid), None)
            if sticky_col is not None:
                collection = sticky_col
            else:
                selection_query = decision.factual_subquery or request.question
                collection = await auto_select_collection(
                    question=selection_query,
                    collections=collections,
                    sqlite_repo=self._sqlite,
                    embedding_provider=self._embedder,
                )
        else:
            collection = await self._sqlite.get_collection(request.collection_id)

        if byok_override is not None:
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

        session_id = requested_session_id or f"sess_{uuid4().hex[:12]}"
        if persist_user_message:
            await self._sqlite.ensure_chat_session(
                session_id=session_id,
                collection_id=collection.id,
                title=request.question[:60],
                visitor_id=visitor_id or "",
            )
            await self._sqlite.append_chat_message(
                session_id=session_id,
                role="user",
                content=request.question,
                inference_mode=mode,
            )
        return PreparedChatTurn(
            collection=collection,
            session_id=session_id,
            chat_history=chat_history,
            mode=mode,
            prior_ctx=prior_ctx,
            decision=decision,
            persist_session=True,
            router_ms=router_ms,
            workspace_probe_ms=workspace_probe_ms,
            policy=policy,
            requires_semantic_interpretation=self._should_invoke_semantic(decision),
            valid_session_message_ids={r.message_id for r in prior_records},
            prior_collection_id=prior_collection_id,
            pending_clarification=pending_clarification,
        )

    def _should_invoke_semantic(self, decision: ConversationDecision) -> bool:
        """Determine whether metered semantic interpretation should run for this preflight."""
        if self._semantic_routing_mode == "deterministic":
            return False
        if decision.action == "security_refusal" or decision.script_class != "supported":
            return False
        if decision.action == "out_of_scope":
            return False
        if self._semantic_routing_mode == "semantic_first":
            return True
        # Default `hybrid`: invoke semantic interpreter on genuinely ambiguous turns
        return decision.reason_code == "uncertain_scope_clarification"

    async def run_semantic_interpretation(
        self,
        prepared: PreparedChatTurn,
        *,
        request: ChatStreamRequest,
        byok_override: BYOKProviderOverride | None = None,
        pending_clarification_topic: str | None = None,
    ) -> PreparedChatTurn:
        """Run metered provider-neutral semantic interpretation after Step 2 reservation.

        Strictly respects private LOCAL_ONPREM isolation (never falls back to CLOUD_API).
        """
        if not prepared.requires_semantic_interpretation:
            return prepared

        ephemeral_client = None
        llm_provider: LLMProvider | None = None
        if byok_override is not None:
            override_cfg = self._llm_registry.resolve_override_config(byok_override)
            llm_provider, ephemeral_client = self._llm_registry.build_ephemeral_adapter(
                override_cfg
            )
        else:
            # Strict private isolation: LOCAL_ONPREM only reads LOCAL_ONPREM; NEVER CLOUD_API!
            llm_provider = self._llm_providers.get(prepared.mode)

        if llm_provider is None:
            prepared.semantic_fallback_reason = "semantic_fallback_provider_unavailable"
            return prepared

        try:
            all_cols = await self._sqlite.list_collections()
            authorized_topics = [
                friendly_collection_name(c.id, c.name)
                for c in all_cols
                if request.collection_id in {"auto", "all", c.id}
            ]
            recent_lines = [
                f"{'User' if m.role == 'user' else 'Assistant'}: {m.content[:160]}"
                for m in prepared.chat_history[-4:]
                if m.role in {"user", "assistant"} and m.content.strip()
            ]
            outcome = await self._semantic_interpreter.interpret(
                llm_provider=llm_provider,
                user_message=request.question,
                authorized_topics=authorized_topics,
                recent_context=recent_lines,
                pending_clarification_topic=pending_clarification_topic,
                valid_session_message_ids=prepared.valid_session_message_ids,
            )
        finally:
            if ephemeral_client is not None:
                await ephemeral_client.aclose()

        prepared.semantic_ms = outcome.latency_ms
        if not outcome.ok or outcome.result is None:
            prepared.semantic_fallback_reason = outcome.fallback_reason
            # Preserve safe deterministic preflight decision while billing classifier call
            prepared.policy = build_policy_decision(
                action=prepared.decision.action,
                intent_route=prepared.decision.intent_route,
                language=prepared.decision.language,
                reason_code=prepared.decision.reason_code,
                needs_evidence=prepared.decision.needs_evidence,
                social_subtype=prepared.decision.social_subtype,
                rag_mode=request.rag_mode,
                inference_mode=prepared.mode,
                has_byok_key=bool(byok_override and byok_override.api_key),
                fast_reasoning_mode=self._fast_reasoning_mode,
                agentic_reasoning_mode=self._agentic_reasoning_mode,
                fast_reasoning_max_effort=self._fast_reasoning_max_effort,
                agentic_reasoning_max_effort=self._agentic_reasoning_max_effort,
                semantic_classifier_used=True,
            )
            return prepared

        explicit_scope = request.collection_id not in {"auto", "all"}
        mapped_decision = map_semantic_to_decision(
            outcome.result,
            original_text=request.question,
            scope="auto" if not explicit_scope else request.collection_id,
            has_prior_turn=bool(prepared.chat_history),
            has_prior_grounded=bool(prepared.prior_ctx.prior_grounded_answer),
        )
        prepared.decision = mapped_decision
        prepared.policy = build_policy_decision(
            action=mapped_decision.action,
            intent_route=mapped_decision.intent_route,
            language=mapped_decision.language,
            reason_code=mapped_decision.reason_code,
            needs_evidence=mapped_decision.needs_evidence,
            social_subtype=mapped_decision.social_subtype,
            rag_mode=request.rag_mode,
            inference_mode=prepared.mode,
            has_byok_key=bool(byok_override and byok_override.api_key),
            fast_reasoning_mode=self._fast_reasoning_mode,
            agentic_reasoning_mode=self._agentic_reasoning_mode,
            fast_reasoning_max_effort=self._fast_reasoning_max_effort,
            agentic_reasoning_max_effort=self._agentic_reasoning_max_effort,
            semantic_classifier_used=True,
        )

        # If semantic interpretation upgraded the turn to require retrieval, resolve collection now
        if mapped_decision.needs_evidence and prepared.collection is None:
            if explicit_scope:
                prepared.collection = await self._sqlite.get_collection(request.collection_id)
            else:
                cols = await self._sqlite.list_collections()
                if not cols:
                    raise CollectionNotFoundError(request.collection_id)
                selection_query = mapped_decision.factual_subquery or request.question
                prepared.collection = await auto_select_collection(
                    question=selection_query,
                    collections=cols,
                    sqlite_repo=self._sqlite,
                    embedding_provider=self._embedder,
                )
        return prepared

    async def commit_user_turn(
        self,
        prepared: PreparedChatTurn,
        *,
        question: str,
        visitor_id: str | None = None,
    ) -> None:
        """Persist session and user turn after rate-limit admission succeeds."""
        if not prepared.persist_session:
            return
        await self._sqlite.ensure_chat_session(
            session_id=prepared.session_id,
            collection_id=prepared.collection.id if prepared.collection is not None else None,
            title=question[:60],
            visitor_id=visitor_id or "",
        )
        await self._sqlite.append_chat_message(
            session_id=prepared.session_id,
            role="user",
            content=question,
            inference_mode=prepared.mode,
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
        """Backwards-compatible wrapper preserving tuple return for existing callers/tests."""
        prepared = await self.prepare_turn(
            request,
            byok_override=byok_override,
            visitor_id=visitor_id,
            persist_user_message=True,
        )
        if prepared.collection is None:
            raise CollectionNotFoundError(request.collection_id)
        return (
            prepared.collection,
            prepared.session_id,
            prepared.chat_history,
            prepared.mode,
            prepared.prior_ctx,
        )

    async def prepare_stream(
        self, request: ChatStreamRequest
    ) -> tuple[CollectionRead, str, list[ChatMessage], Literal["LOCAL_ONPREM", "CLOUD_API"]]:
        """Validate/auto-route collection & provider, sanitize history, and record user turn."""
        collection, session_id, chat_history, mode, _ = await self.prepare_stream_with_context(
            request
        )
        return collection, session_id, chat_history, mode

    async def _list_authorized_documents(
        self,
        *,
        requested_scope: str,
        collection: CollectionRead | None,
    ) -> list[AccessibleDocumentSummary]:
        """Read authorized document metadata from SQLite without touching Qdrant or LLMs."""
        if requested_scope not in {"auto", "all"} and collection is not None:
            target_cols = [collection]
        else:
            target_cols = await self._sqlite.list_collections()
        summaries: list[AccessibleDocumentSummary] = []
        for col in target_cols:
            col_name = friendly_collection_name(col.id, col.name)
            docs = await self._sqlite.list_collection_documents(col.id)
            for doc in docs:
                summaries.append(
                    AccessibleDocumentSummary(
                        collection_id=col.id,
                        collection_name=col_name,
                        filename=doc.filename,
                        doc_type=doc.doc_type,
                        language=doc.language,
                    )
                )
        return summaries

    async def stream_events(
        self,
        *,
        request: ChatStreamRequest,
        collection: CollectionRead | None,
        session_id: str,
        chat_history: list[ChatMessage],
        mode: Literal["LOCAL_ONPREM", "CLOUD_API"],
        prior_ctx: PriorTurnContext | None = None,
        byok_override: BYOKProviderOverride | None = None,
        visitor_id: str | None = None,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
        spend_reservation_id: str = "",
        decision: ConversationDecision | None = None,
        capabilities: RuntimeCapabilities | None = None,
        persist_session: bool = True,
        router_ms: int | None = None,
        workspace_probe_ms: int | None = None,
        semantic_ms: int | None = None,
        semantic_fallback_reason: str | None = None,
        quota_consumed: bool | None = None,
        policy: ConversationPolicyDecision | None = None,
        request_id: str = "",
        usage_ledger: TurnUsageLedger | None = None,
    ) -> AsyncIterator[str]:
        """Execute deterministic reply or bounded RAG workflow and yield typed SSE frames."""
        resolved_request_id = request_id or f"req_{uuid4().hex[:12]}"
        recorder = TelemetryRecorder(
            request_id=resolved_request_id,
            clock=self._clock,
            enabled=self._telemetry_spans_enabled,
        )
        stream_t0 = self._clock()
        was_auto_routed = request.collection_id in {"auto", "all"}
        effective_scope = "auto" if was_auto_routed else request.collection_id
        resolved_router_ms = router_ms
        if decision is None:
            r_t0 = self._clock()
            resolved_decision = decide_conversation_action(
                request.question,
                scope=effective_scope,
                chat_history=chat_history,
                has_prior_grounded_answer=bool(prior_ctx and prior_ctx.prior_grounded_answer),
                prior_turn_failed_or_refused=bool(
                    prior_ctx and prior_ctx.prior_turn_failed_or_refused
                ),
                prior_turn_was_out_of_scope=bool(
                    prior_ctx and prior_ctx.prior_turn_was_out_of_scope
                ),
            )
            resolved_router_ms = max(int((self._clock() - r_t0) * 1000), 0)
        else:
            resolved_decision = decision
        if resolved_router_ms is not None:
            recorder.record_manual_span(
                stage="routing",
                start_ms=0,
                end_ms=resolved_router_ms,
            )
        if workspace_probe_ms is not None:
            probe_start = resolved_router_ms or 0
            recorder.record_manual_span(
                stage="workspace_probe",
                parent_stage="routing",
                start_ms=probe_start,
                end_ms=probe_start + workspace_probe_ms,
            )
        if semantic_ms is not None:
            sem_start = (resolved_router_ms or 0) + (workspace_probe_ms or 0)
            recorder.record_manual_span(
                stage="semantic_interpretation",
                parent_stage="routing",
                start_ms=sem_start,
                end_ms=sem_start + semantic_ms,
                fallback_reason=semantic_fallback_reason,
            )

        # Zero-LLM deterministic path shared across BOTH Fast RAG and Agentic Tools
        if not resolved_decision.needs_evidence:
            resolved_caps = capabilities or RuntimeCapabilities(
                app_version="3.3.0-rc",
                public_demo_mode=False,
                public_demo_readonly_kb=False,
                can_upload_documents=True,
                can_manage_kb=True,
                studio_requires_auth=False,
                studio_authorized=True,
                server_local_configured="LOCAL_ONPREM" in self._llm_providers,
                server_cloud_configured="CLOUD_API" in self._llm_providers,
                default_inference_mode=self._default_mode,
            )
            accessible_docs = (
                await self._list_authorized_documents(
                    requested_scope=effective_scope,
                    collection=collection,
                )
                if resolved_decision.action == "workspace_metadata"
                else []
            )
            provenance_source_id = None
            if resolved_decision.action == "provenance":
                _grounded_provs = {
                    "workspace_grounded",
                    "mixed",
                    "grounded_transform",
                    "retrieved_reference",
                }
                last_prov = prior_ctx.prior_last_assistant_provenance if prior_ctx else ""
                asks_earlier = is_earlier_provenance_reference(resolved_decision.original_text)
                if (
                    prior_ctx
                    and (last_prov in _grounded_provs or last_prov == "legacy_unknown")
                    and prior_ctx.prior_last_assistant_citations
                ):
                    cited = prior_ctx.prior_last_assistant_citations
                    target_is_last = True
                elif (
                    prior_ctx
                    and prior_ctx.prior_last_turn_was_brief_gratitude
                    and prior_ctx.prior_grounded_citations
                ):
                    # Step 4 (T15): Intervening brief gratitude ("Thanks!") keeps the prior
                    # substantive grounded answer relevant; distinct OOS/refusal turns do NOT.
                    cited = prior_ctx.prior_grounded_citations
                    target_is_last = False
                elif prior_ctx and asks_earlier and prior_ctx.prior_grounded_citations:
                    cited = prior_ctx.prior_grounded_citations
                    target_is_last = False
                else:
                    cited = []
                    target_is_last = False

                # R2-03: Re-verify source document existence & authorization at response time.
                if effective_scope in {"auto", "all"}:
                    auth_cols = await self._sqlite.list_collections()
                    auth_docs = [
                        d
                        for col in auth_cols
                        for d in await self._sqlite.list_collection_documents(col.id)
                    ]
                elif collection is not None:
                    auth_docs = await self._sqlite.list_collection_documents(collection.id)
                else:
                    auth_docs = []
                auth_docs_by_id = {
                    d.doc_id: d for d in auth_docs if d.status == DocumentStatus.READY
                }
                auth_filenames = {d.filename for d in auth_docs if d.status == DocumentStatus.READY}
                valid_items: list[str] = []
                unavailable_count = 0
                unverified_legacy_count = 0
                for c in cited[:5]:
                    if not isinstance(c, dict):
                        continue
                    # Section 7 Historical Provenance Safety: distinguish legacy pre-v3.4.1
                    # citations (especially unverified legacy Agentic records) from newly verified
                    # v3.4.1 citations without rewriting or reconstructing historical records.
                    target_was_agentic = bool(
                        prior_ctx
                        and (
                            prior_ctx.prior_last_assistant_was_agentic
                            if target_is_last
                            else prior_ctx.prior_grounded_was_agentic
                        )
                    )
                    cit_verified = c.get("citation_verified")
                    if c.get("citation_mode") == "retrieved_reference":
                        unverified_legacy_count += 1
                        continue
                    if cit_verified is False or (
                        cit_verified is not True
                        and (target_was_agentic or "citation_verified" in c)
                    ):
                        unverified_legacy_count += 1
                        continue
                    did = str(c.get("doc_id") or "").strip()
                    fn = str(c.get("filename") or did or "document")
                    pg = int(c.get("page") or 1)
                    cited_rev = str(c.get("doc_revision") or "").strip()
                    if did:
                        matched_doc = auth_docs_by_id.get(did)
                        if matched_doc is None:
                            unavailable_count += 1
                            continue
                        if (
                            cited_rev
                            and matched_doc.content_hash
                            and cited_rev != matched_doc.content_hash
                        ):
                            unavailable_count += 1
                            continue
                    elif fn not in auth_filenames:
                        unavailable_count += 1
                        continue
                    valid_items.append(f"- **{fn}** (Page {pg})")

                if valid_items:
                    if prior_ctx:
                        provenance_source_id = prior_ctx.prior_grounded_message_id
                    if target_is_last:
                        header = (
                            "Jawapan terdahulu saya diambil daripada sumber berikut:"
                            if resolved_decision.language == "ms"
                            else "That previous answer came from these workspace sources:"
                        )
                    else:
                        header = (
                            "Jawapan dokumen lebih awal dalam perbualan ini diambil daripada:"
                            if resolved_decision.language == "ms"
                            else "The earlier grounded answer in this thread came from:"
                        )
                    reply_text = f"{header}\n" + "\n".join(valid_items)
                    if unavailable_count > 0:
                        note = (
                            " (Sebahagian sumber tidak lagi tersedia atau tidak dibenarkan.)"
                            if resolved_decision.language == "ms"
                            else (
                                " (Some previously cited sources are no longer available "
                                "or authorized.)"
                            )
                        )
                        reply_text += f"\n\n*{note.strip()}*"
                elif unverified_legacy_count > 0:
                    reply_text = (
                        "Rekod sitasi bagi jawapan terdahulu ini berasal daripada versi sejarah "
                        "yang belum disahkan dan tidak dapat disahkan semula secara automatik. "
                        "Sila tanya semula soalan anda untuk mendapatkan sumber yang disahkan."
                        if resolved_decision.language == "ms"
                        else (
                            "The citation metadata for that earlier reply comes from an unverified "
                            "historical record and cannot be reliably verified. Please re-ask the "
                            "question to generate verified citations."
                        )
                    )
                elif unavailable_count > 0:
                    reply_text = (
                        "Sumber yang dirujuk sebelum ini tidak lagi tersedia atau tidak "
                        "dibenarkan dalam skop semasa."
                        if resolved_decision.language == "ms"
                        else (
                            "The previously cited source is no longer available or authorized "
                            "in your current scope."
                        )
                    )
                elif (
                    prior_ctx
                    and prior_ctx.prior_grounded_citations
                    and last_prov not in _grounded_provs
                ):
                    if resolved_decision.language == "ms":
                        reply_text = (
                            "Balasan terakhir saya bukan jawapan daripada dokumen ruang kerja. "
                            "Adakah anda merujuk kepada jawapan dokumen yang lebih awal dalam "
                            "perbualan ini?"
                        )
                    else:
                        reply_text = (
                            "My last reply was not sourced from workspace documents. "
                            "Did you mean the earlier grounded document answer in this thread?"
                        )
                else:
                    reply_text = (
                        "Tiada sumber dokumen yang direkodkan untuk jawapan terdahulu tersebut."
                        if resolved_decision.language == "ms"
                        else "No verified document sources were recorded for that previous reply."
                    )
            else:
                reply_text = build_deterministic_reply(
                    resolved_decision,
                    resolved_caps,
                    accessible_docs,
                )
            message_id = f"msg_{uuid4().hex[:12]}"
            trace_id = f"trace_{uuid4().hex[:12]}"
            user_visible_ttft_ms = max(int((self._clock() - stream_t0) * 1000), 0)
            yield format_sse("token", TokenEventPayload(delta=reply_text))
            yield format_sse("citations", CitationsEventPayload(sources=[], citation_mode="none"))
            det_total_ms = max(int((self._clock() - stream_t0) * 1000), 0)
            recorder.record_manual_span(
                stage="deterministic_reply",
                start_ms=0,
                end_ms=det_total_ms,
            )
            det_telemetry = StageTelemetry(
                request_id=resolved_request_id,
                intent=resolved_decision.action,
                effective_route="deterministic",
                reason_code=resolved_decision.reason_code,
                task_type=resolved_decision.action,
                evidence_source=(
                    "prior_grounded"
                    if provenance_source_id is not None
                    else (
                        "runtime_metadata"
                        if resolved_decision.action == "workspace_metadata"
                        else "none"
                    )
                ),
                context_policy="none",
                response_provenance=(
                    "runtime_metadata"
                    if resolved_decision.action
                    in {"workspace_metadata", "identity", "product_help", "provenance"}
                    else resolved_decision.action
                ),
                workspace_probe_ms=workspace_probe_ms,
                router_ms=resolved_router_ms,
                semantic_ms=semantic_ms,
                embedding_ms=None,
                retrieval_ms=None,
                reranker_ms=None,
                provider_ttft_ms=None,
                user_visible_ttft_ms=user_visible_ttft_ms,
                total_latency_ms=det_total_ms,
                provider_call_count=0,
                tool_call_count=0,
                retry_count=0,
                input_tokens=0,
                output_tokens=0,
                cached_tokens=0,
                reasoning_mode="none",
                reasoning_effort="none",
                estimated_cost_usd=0.0,
                cost_source=(
                    "estimated"
                    if (policy is not None and policy.semantic_classifier_used)
                    else "zero_deterministic"
                ),
                quota_consumed=(
                    True
                    if (
                        policy is not None
                        and policy.semantic_classifier_used
                        and policy.billing_responsibility == "hosted_quota"
                    )
                    else (False if quota_consumed is None else quota_consumed)
                ),
                cold_start=None,
                spans=recorder.spans,
            )
            if (
                usage_ledger is not None
                and self._rate_limiter is not None
                and mode == "CLOUD_API"
                and (byok_override is None or not byok_override.api_key)
            ):
                await usage_ledger.reconcile_once(
                    self._rate_limiter,
                    stage_actual_costs={},
                    redis_quota_store=self._redis_quota_store,
                )

            det_segment_type: Literal[
                "social_text",
                "product_metadata",
                "partial_refusal",
                "technical_error",
            ] = (
                "product_metadata"
                if resolved_decision.action
                in {"workspace_metadata", "identity", "product_help", "provenance"}
                else (
                    "partial_refusal"
                    if resolved_decision.action in {"out_of_scope", "security_refusal"}
                    else "social_text"
                )
            )
            det_segments = [ResponseSegment(type=det_segment_type, text=reply_text, citations=[])]

            if persist_session:
                await self._sqlite.append_chat_message(
                    message_id=message_id,
                    session_id=session_id,
                    role="assistant",
                    content=reply_text,
                    inference_mode=mode,
                    citations=[],
                    agent_trace=[],
                    cache_hit_tokens=0,
                    latency_ms=det_total_ms,
                    response_provenance=(
                        det_telemetry.response_provenance or resolved_decision.action
                    ),
                    source_message_id=provenance_source_id,
                    segments=[s.model_dump() for s in det_segments],
                )
                # Step 4: Persist or clear bounded pending clarification state
                if resolved_decision.action == "clarify" and resolved_decision.semantic_topic:
                    existing_pending = await self._sqlite.get_pending_clarification(
                        workspace_id="default",
                        visitor_id=visitor_id or "",
                        session_id=session_id,
                    )
                    next_attempts = min(
                        (existing_pending.attempts + 1) if existing_pending is not None else 1,
                        5,
                    )
                    next_ver = (
                        (existing_pending.turn_version + 1) if existing_pending is not None else 1
                    )
                    await self._sqlite.upsert_pending_clarification(
                        PendingClarificationRecord(
                            workspace_id="default",
                            visitor_id=visitor_id or "",
                            session_id=session_id,
                            topic=resolved_decision.semantic_topic,
                            missing_detail=resolved_decision.reason_code,
                            origin_message_id=message_id,
                            attempts=next_attempts,
                            language=resolved_decision.language,
                            turn_version=next_ver,
                            collection_scope=effective_scope,
                            expires_at_epoch=time.time() + DEFAULT_CLARIFICATION_TTL_SECONDS,
                        )
                    )
                elif resolved_decision.action not in {"social", "clarify"}:
                    await self._sqlite.clear_pending_clarification(
                        workspace_id="default",
                        visitor_id=visitor_id or "",
                        session_id=session_id,
                    )
                if collection is not None:
                    await self._sqlite.save_execution_trace(
                        trace_id=trace_id,
                        message_id=message_id,
                        session_id=session_id,
                        collection_id=collection.id,
                        question=request.question,
                        inference_mode=mode,
                        attempts=[],
                        rewritten_queries=[],
                        reranker_candidates=[],
                        grader_verdict=f"deterministic:{resolved_decision.action}",
                        ttft_ms=user_visible_ttft_ms,
                        total_latency_ms=det_total_ms,
                        prompt_tokens=0,
                        completion_tokens=0,
                        cache_hit_tokens=0,
                        refusal_triggered=resolved_decision.action
                        in {"out_of_scope", "security_refusal"},
                        citation_count=0,
                        intent_route=resolved_decision.intent_route,
                        searched_collections=[],
                        fallback_applied=False,
                        visitor_id=visitor_id or "",
                    )

            det_segment_type_unused = det_segment_type
            _ = det_segment_type_unused
            yield format_sse(
                "done",
                DoneEventPayload(
                    message_id=message_id,
                    session_id=session_id,
                    mode=mode,
                    rag_mode=request.rag_mode,
                    retries_used=0,
                    cache_hit_tokens=0,
                    total_latency_ms=det_total_ms,
                    refusal_triggered=resolved_decision.action
                    in {"out_of_scope", "security_refusal"},
                    trace_id=trace_id if (persist_session and collection is not None) else "",
                    ttft_ms=user_visible_ttft_ms,
                    prompt_tokens=0,
                    completion_tokens=0,
                    routed_collection_id=collection.id if collection is not None else "",
                    routed_collection_name=(
                        friendly_collection_name(collection.id, collection.name)
                        if collection is not None
                        else ""
                    ),
                    intent_route=resolved_decision.intent_route,
                    detected_language=resolved_decision.language,
                    searched_collections=[],
                    searched_collection_names=[],
                    fallback_applied=False,
                    citation_mode="none",
                    attempts=[],
                    conversation_action=resolved_decision.action,
                    refusal_reason=(
                        resolved_decision.reason_code
                        if resolved_decision.action in {"out_of_scope", "security_refusal"}
                        else None
                    ),
                    telemetry=det_telemetry,
                    segments=det_segments,
                ),
            )
            return

        if collection is None:
            raise CollectionNotFoundError(request.collection_id)

        ephemeral_client = None
        if byok_override is not None:
            override_cfg = self._llm_registry.resolve_override_config(byok_override)
            llm_provider, ephemeral_client = self._llm_registry.build_ephemeral_adapter(
                override_cfg
            )
        else:
            llm_provider = self._llm_providers[mode]
        turn_provider = _TurnProvider(llm_provider)
        workflow = AgenticRAGWorkflow(
            sqlite_repo=self._sqlite,
            vector_repo=self._vectors,
            embedding_provider=self._embedder,
            reranker_provider=self._reranker,
            llm_provider=turn_provider,
            max_retries=self._max_retries,
            reranker_tau_high=self._tau_high,
            reranker_tau_low=self._tau_low,
            exhausted_score_threshold=self._exhausted_score_threshold,
        )
        agent_trace: list[dict[str, Any]] = []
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
            prior_ctx = await self._build_prior_turn_context(persisted_records, collection.id)

        # R4 F02 invariant: a mixed decision MUST have a non-empty supported subquery and
        # MUST NEVER fall back to sending the full excluded original message downstream!
        if resolved_decision.action == "mixed" and not resolved_decision.factual_subquery.strip():
            raise AppError(
                code="INVALID_MIXED_DECISION",
                message=(
                    "Mixed decision lacked supported subquery; refused fallback to full message."
                ),
                status_code=400,
            )
        effective_question = (
            resolved_decision.factual_subquery
            if resolved_decision.action == "mixed"
            else (resolved_decision.factual_subquery or request.question)
        )
        can_upload = capabilities.can_upload_documents if capabilities is not None else True
        social_intro = (
            build_mixed_social_intro(resolved_decision.language)
            if resolved_decision.social_intro_needed
            else ""
        )

        if not social_intro and resolved_decision.greeting_prefix_stripped:
            opener = resolved_decision.original_text.strip().casefold()
            if opener.startswith(("assalam", "assalamu")):
                social_intro = "Waalaikumsalam! "
            else:
                social_intro = "Hi! " if resolved_decision.language == "en" else "Hai! "

        resolved_policy = policy or build_policy_decision(
            action=resolved_decision.action,
            intent_route=resolved_decision.intent_route,
            language=resolved_decision.language,
            reason_code=resolved_decision.reason_code,
            needs_evidence=resolved_decision.needs_evidence,
            social_subtype=resolved_decision.social_subtype,
            rag_mode=request.rag_mode,
            inference_mode=mode,
            has_byok_key=bool(byok_override and byok_override.api_key),
            fast_reasoning_mode=self._fast_reasoning_mode,
            agentic_reasoning_mode=self._agentic_reasoning_mode,
            fast_reasoning_max_effort=self._fast_reasoning_max_effort,
            agentic_reasoning_max_effort=self._agentic_reasoning_max_effort,
        )
        # R2-04: Single authoritative backend execution decision (never raw request.rag_mode!).
        use_agentic = resolved_policy.inference_requirement == "agentic_tools" and bool(
            resolved_policy.allowed_tools
        )
        terminal_emitted = False
        reservation_settled = False
        event_stream = None
        try:
            verified_graph_parent_ids: list[str] = []
            if self._graph_aug is not None:
                from app.agents.graph_augmentation import is_relationship_query
                from app.core.access_context import build_access_context

                if is_relationship_query(effective_question):
                    allowed_cols = (
                        [c.id for c in await self._sqlite.list_collections()]
                        if was_auto_routed
                        else [collection.id]
                    )
                    access_ctx = build_access_context(
                        principal_id=visitor_id or "anonymous",
                        allowed_collection_ids=allowed_cols,
                    )
                    ready_revisions: dict[str, str] = {}
                    for cid in allowed_cols:
                        for d in await self._sqlite.list_collection_documents(cid):
                            if d.status == DocumentStatus.READY:
                                ready_revisions[d.doc_id] = d.content_hash
                    phrase_seeds = re.findall(
                        r"\b[A-Z][A-Za-z0-9\-]*(?:\s+[A-Z][A-Za-z0-9\-]*){1,3}\b",
                        effective_question,
                    )
                    token_seeds = re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-]{2,48}", effective_question)
                    seed_tokens = list(dict.fromkeys([*phrase_seeds, *token_seeds]))[:6]
                    g_res = await self._graph_aug.augment(
                        query=effective_question,
                        seed_entities=seed_tokens,
                        access_context=access_ctx,
                        active_doc_ids=set(ready_revisions),
                    )
                    keys = {
                        e["chunk_id"]
                        for path in g_res.verified_paths
                        for e in path.get("edges", [])
                        if e.get("chunk_id")
                    }
                    parents = (
                        await self._sqlite.get_parent_chunks_by_ids(sorted(keys)) if keys else []
                    )
                    verified_count, verified_graph_parent_ids = verified_paths_from_parents(
                        g_res.verified_paths,
                        {
                            p.parent_id: p
                            for p in parents
                            if access_ctx.can_access_document(p.collection_id, p.doc_id)
                        },
                        ready_revisions,
                    )
                    yield format_sse(
                        "node_status",
                        NodeStatusEventPayload(
                            node="GraphAugmentation",
                            status="completed" if g_res.graph_available else "degraded",
                            attempt=1,
                            latency_ms=0,
                            detail=(
                                g_res.note
                                or f"Verified {verified_count} graph paths "
                                f"({len(verified_graph_parent_ids)} parents)"
                            ),
                            metadata={
                                "graph_available": g_res.graph_available,
                                "incomplete_coverage": g_res.incomplete_coverage,
                                "verified_paths": verified_count,
                                "verified_parent_ids": len(verified_graph_parent_ids),
                                "conflict_notes": list(g_res.conflict_notes),
                            },
                        ),
                    )

            if use_agentic:
                runner = AgenticToolRunner(
                    sqlite_repo=self._sqlite,
                    vector_repo=self._vectors,
                    embedding_provider=self._embedder,
                    reranker_provider=self._reranker,
                    llm_provider=turn_provider,
                    max_steps=5,
                )
                pol_rmode = (
                    "disabled"
                    if resolved_policy.reasoning_policy.mode in {"none", "disabled"}
                    else "enabled"
                )
                event_stream = runner.astream_run(
                    question=effective_question,
                    collection_id="auto" if was_auto_routed else collection.id,
                    requested_scope=effective_scope,
                    collection_name=friendly_collection_name(collection.id, collection.name),
                    collection_description=collection.description,
                    chat_history=chat_history,
                    inference_mode=mode,
                    language_filter=request.language_filter,
                    doc_type_filter=request.doc_type_filter,
                    can_upload_documents=can_upload,
                    social_intro=social_intro,
                    prior_grounded_parents=(
                        prior_ctx.prior_grounded_parents
                        if resolved_decision.action == "explain_previous"
                        else None
                    ),
                    reasoning_mode=pol_rmode,
                    reasoning_effort=resolved_policy.reasoning_policy.effort,
                    max_output_tokens=resolved_policy.response_budget,
                    allowed_tools=resolved_policy.allowed_tools,
                    detected_language_override=resolved_decision.language,
                    graph_parent_ids=verified_graph_parent_ids,
                )
            else:
                pol_rmode_fast: Literal["auto", "disabled", "enabled"] = (
                    "disabled"
                    if resolved_policy.reasoning_policy.mode in {"none", "disabled"}
                    else "enabled"
                )
                event_stream = workflow.astream_run(
                    question=effective_question,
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
                    can_upload_documents=can_upload,
                    social_intro=social_intro,
                    reasoning_mode=pol_rmode_fast,
                    reasoning_effort=resolved_policy.reasoning_policy.effort,
                    max_output_tokens=resolved_policy.response_budget,
                    detected_language_override=resolved_decision.language,
                    graph_parent_ids=verified_graph_parent_ids,
                )

            user_visible_ttft_ms: int | None = None
            tool_call_count = 0
            reranker_ms_total: int | None = None
            retrieval_ms_total: int | None = None
            async for event in event_stream:
                if is_disconnected is not None and await is_disconnected():
                    logger.info("SSE client disconnected for session_id=%s", session_id)
                    break

                if event.event_type == "node_status":
                    metadata = dict(event.metadata)
                    detail = event.detail
                    if event.node.startswith("Tool:") and event.status == "completed":
                        tool_call_count += 1
                    elif event.node == "HybridRetriever" and event.status == "completed":
                        retrieval_ms_total = (retrieval_ms_total or 0) + max(
                            int(event.latency_ms), 0
                        )
                    elif event.node == "CrossEncoderReranker" and event.status == "completed":
                        reranker_ms_total = (reranker_ms_total or 0) + max(int(event.latency_ms), 0)
                    if event.status in {"completed", "retrying"}:
                        end_now = recorder.elapsed_ms()
                        dur = max(int(event.latency_ms), 0)
                        recorder.record_manual_span(
                            stage=event.node,
                            parent_stage="agentic" if use_agentic else "fast_rag",
                            start_ms=max(end_now - dur, 0),
                            end_ms=end_now,
                            retry_count=max(int(event.attempt), 0),
                            fallback_reason=(
                                "cross_collection_fallback"
                                if metadata.get("fallback_applied")
                                else None
                            ),
                        )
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
                    if user_visible_ttft_ms is None and event.delta:
                        user_visible_ttft_ms = max(int((self._clock() - stream_t0) * 1000), 0)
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
                    searched_cols = list(event.searched_collections or [])
                    searched_names = list(event.searched_collection_names or [])

                    # R2-05: Distinguish inline verified citations vs un-cited retrieved references!
                    has_inline_citations = (
                        bool(event.citations)
                        and event.citation_mode == "inline"
                        and not event.refusal_triggered
                    )
                    has_retrieved_refs = (
                        bool(event.citations)
                        and event.citation_mode == "retrieved_reference"
                        and not event.refusal_triggered
                    )
                    has_any_evidence = has_inline_citations or has_retrieved_refs
                    budget_stop = (event.refusal_reason or "").startswith("execution_budget_")
                    computed_provenance = (
                        ("budget_exhausted" if budget_stop else "insufficient_evidence")
                        if (event.refusal_triggered or not has_any_evidence)
                        else (
                            "grounded_transform"
                            if resolved_decision.action == "explain_previous"
                            else (
                                "retrieved_reference"
                                if has_retrieved_refs
                                else (
                                    "mixed"
                                    if resolved_decision.action == "mixed"
                                    else "workspace_grounded"
                                )
                            )
                        )
                    )
                    source_msg_id = (
                        prior_ctx.prior_grounded_message_id
                        if resolved_decision.action == "explain_previous"
                        else None
                    )
                    final_answer_text = event.answer
                    cite_keys = [c.citation_key for c in event.citations]
                    segments: list[ResponseSegment] = []
                    if social_intro and final_answer_text.startswith(social_intro):
                        segments.append(
                            ResponseSegment(
                                type="social_text",
                                text=social_intro.strip(),
                                citations=[],
                            )
                        )
                        body_text = final_answer_text.removeprefix(social_intro).strip()
                    else:
                        body_text = final_answer_text
                    if resolved_decision.action == "explain_previous" and has_any_evidence:
                        segments.append(
                            ResponseSegment(
                                type="grounded_transform",
                                text=body_text,
                                citations=cite_keys,
                            )
                        )
                    elif has_inline_citations:
                        segments.append(
                            ResponseSegment(
                                type="verified_claim",
                                text=body_text,
                                citations=cite_keys,
                            )
                        )
                    elif has_retrieved_refs:
                        segments.append(
                            ResponseSegment(
                                type="retrieved_reference",
                                text=body_text,
                                citations=cite_keys,
                            )
                        )
                    else:
                        # F07/R2-05: never mark non-refusal text as verified_claim without evidence!
                        segments.append(
                            ResponseSegment(
                                type="budget_exhausted" if budget_stop else "insufficient_evidence",
                                text=body_text,
                                citations=[],
                            )
                        )
                    if resolved_decision.partial_oos_refusal:
                        oos_tail = build_out_of_scope_refusal(
                            resolved_decision.language, resolved_decision.original_text
                        )
                        tail_block = f"\n\n{oos_tail}"
                        yield format_sse("token", TokenEventPayload(delta=tail_block))
                        final_answer_text = f"{final_answer_text}{tail_block}"
                        segments.append(
                            ResponseSegment(
                                type="partial_refusal",
                                text=oos_tail,
                                citations=[],
                            )
                        )

                    await self._sqlite.append_chat_message(
                        message_id=message_id,
                        session_id=session_id,
                        role="assistant",
                        content=final_answer_text,
                        inference_mode=mode,
                        citations=[c.model_dump() for c in event.citations],
                        agent_trace=agent_trace,
                        cache_hit_tokens=event.cache_hit_tokens,
                        latency_ms=event.latency_ms,
                        response_provenance=computed_provenance,
                        source_message_id=source_msg_id,
                        segments=[s.model_dump() for s in segments],
                    )
                    await self._sqlite.clear_pending_clarification(
                        workspace_id="default",
                        visitor_id=visitor_id or "",
                        session_id=session_id,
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
                    turn_cost: float | None = None
                    cost_source: Literal[
                        "provider_reported", "estimated", "zero_deterministic", "unknown"
                    ] = "unknown"
                    if (
                        self._rate_limiter is not None
                        and mode == "CLOUD_API"
                        and (byok_override is None or not byok_override.api_key)
                    ):
                        # R2-04 & R2-06: Account conservatively for Fast RAG control nodes
                        # (QueryRewriter / RelevanceGrader) using explicit fallback estimates
                        # when structured calls omit usage metrics.
                        billed_prompt = event.prompt_tokens
                        billed_completion = event.completion_tokens
                        applied_heuristic = False
                        if not use_agentic and billed_prompt + billed_completion > 0:
                            control_nodes_run = sum(
                                1
                                for step in agent_trace
                                if isinstance(step, dict)
                                and step.get("node") in {"QueryRewriter", "RelevanceGrader"}
                            )
                            if control_nodes_run > 0:
                                billed_prompt += control_nodes_run * 600
                                billed_completion += control_nodes_run * 120
                                applied_heuristic = True
                        turn_cost = estimate_llm_cost_usd(
                            model=self._cloud_model_name,
                            prompt_tokens=billed_prompt,
                            completion_tokens=billed_completion,
                            cache_hit_tokens=event.cache_hit_tokens,
                        )
                        if billed_prompt + billed_completion > 0:
                            cost_source = "estimated" if applied_heuristic else "provider_reported"
                        else:
                            cost_source = "unknown"
                        if usage_ledger is not None and not reservation_settled:
                            stage_key = "agentic_execution" if use_agentic else "rag_generation"
                            await usage_ledger.reconcile_once(
                                self._rate_limiter,
                                stage_actual_costs={stage_key: turn_cost},
                                redis_quota_store=self._redis_quota_store,
                            )
                            reservation_settled = True
                        elif spend_reservation_id and not reservation_settled:
                            await self._rate_limiter.asettle_spend(spend_reservation_id, turn_cost)
                            reservation_settled = True
                        elif turn_cost > 0.0 and not reservation_settled:
                            await self._rate_limiter.arecord_hosted_spend(turn_cost)
                            reservation_settled = True
                    elif mode == "LOCAL_ONPREM":
                        turn_cost = 0.0
                        cost_source = "zero_deterministic"

                    rag_telemetry = StageTelemetry(
                        request_id=resolved_request_id,
                        intent=resolved_decision.action,
                        effective_route=(
                            f"{'agentic' if use_agentic else 'fast'}:{event.intent_route}"
                        ),
                        reason_code=resolved_decision.reason_code,
                        task_type=resolved_decision.action,
                        evidence_source=(
                            "prior_grounded"
                            if resolved_decision.action == "explain_previous"
                            else ("workspace_kb" if event.citations else "none")
                        ),
                        context_policy=(
                            "prior_grounded_parents"
                            if resolved_decision.action == "explain_previous"
                            else "untrusted_history_data"
                        ),
                        response_provenance=computed_provenance,
                        workspace_probe_ms=workspace_probe_ms,
                        router_ms=resolved_router_ms,
                        semantic_ms=semantic_ms,
                        embedding_ms=None,
                        retrieval_ms=retrieval_ms_total,
                        reranker_ms=reranker_ms_total,
                        provider_ttft_ms=event.ttft_ms if event.ttft_ms > 0 else None,
                        user_visible_ttft_ms=user_visible_ttft_ms,
                        total_latency_ms=event.latency_ms,
                        provider_call_count=event.provider_call_count or None,
                        tool_call_count=tool_call_count,
                        retry_count=event.retries_used,
                        input_tokens=event.prompt_tokens if event.prompt_tokens > 0 else None,
                        output_tokens=(
                            event.completion_tokens if event.completion_tokens > 0 else None
                        ),
                        cached_tokens=event.cache_hit_tokens,
                        reasoning_mode=(
                            event.effective_reasoning_mode or resolved_policy.reasoning_policy.mode
                        ),
                        reasoning_effort=(
                            event.effective_reasoning_effort
                            or resolved_policy.reasoning_policy.effort
                        ),
                        estimated_cost_usd=turn_cost,
                        cost_source=cost_source,
                        quota_consumed=(
                            quota_consumed
                            if quota_consumed is not None
                            else (
                                mode == "CLOUD_API"
                                and (byok_override is None or not byok_override.api_key)
                            )
                        ),
                        cold_start=None,
                        spans=recorder.spans,
                    )
                    if not terminal_emitted:
                        terminal_emitted = True
                        yield format_sse(
                            "done",
                            DoneEventPayload(
                                message_id=message_id,
                                session_id=session_id,
                                mode=mode,
                                rag_mode="agentic" if use_agentic else "fast",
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
                                conversation_action=resolved_decision.action,
                                refusal_reason=event.refusal_reason or None,
                                telemetry=rag_telemetry,
                                segments=segments,
                            ),
                        )
        except AppError as exc:
            if not terminal_emitted:
                terminal_emitted = True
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
            if not terminal_emitted:
                terminal_emitted = True
                yield format_sse(
                    "error",
                    ErrorEventPayload(
                        code="STREAM_INTERNAL_ERROR",
                        message="An unexpected error occurred while streaming the response.",
                        recoverable=False,
                    ),
                )
        finally:
            if event_stream is not None and hasattr(event_stream, "aclose"):
                with contextlib.suppress(Exception):
                    await event_stream.aclose()
            if (
                not reservation_settled
                and self._rate_limiter is not None
                and mode == "CLOUD_API"
                and (byok_override is None or not byok_override.api_key)
            ):
                reservation_settled = True
                if usage_ledger is not None:
                    with contextlib.suppress(Exception):
                        if turn_provider.streaming or (
                            turn_provider.started and not terminal_emitted
                        ):
                            await usage_ledger.settle_interrupted(
                                self._rate_limiter, redis_quota_store=self._redis_quota_store
                            )
                        else:
                            await asyncio.shield(
                                usage_ledger.reconcile_once(
                                    self._rate_limiter,
                                    redis_quota_store=self._redis_quota_store,
                                    release_unused=not turn_provider.started,
                                )
                            )
                elif spend_reservation_id:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(
                            self._rate_limiter.asettle_spend(spend_reservation_id, 0.0)
                        )
            if ephemeral_client is not None:
                await ephemeral_client.aclose()
