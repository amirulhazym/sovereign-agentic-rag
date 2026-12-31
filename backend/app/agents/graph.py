"""Compiled bounded adaptive LangGraph StateGraph (max_retries=2) with async streaming."""

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator
from typing import Literal

from langgraph.graph import END, StateGraph

from app.agents.nodes import (
    RAGAgentNodes,
    _looks_like_refusal,
    is_explain_previous_cue,
    is_greeting_only,
    is_retry_cue,
)
from app.agents.state import RAGGraphState, WorkflowEvent
from app.providers.base import ChatMessage, LLMProvider
from app.providers.embeddings import EmbeddingProvider, RerankerProvider, ScoredParent
from app.repositories.qdrant_repo import VectorRepository
from app.repositories.sqlite_repo import SQLiteRepository


def _infer_prior_context_from_history(
    history: list[ChatMessage],
) -> tuple[str, str]:
    """Derive fallback prior grounded answer & substantive user question from plain ChatMessages."""
    prior_answer = ""
    for msg in reversed(history):
        if msg.role == "assistant" and msg.content.strip() and not _looks_like_refusal(msg.content):
            prior_answer = msg.content.strip()
            break

    prior_question = ""
    for msg in reversed(history):
        if msg.role != "user":
            continue
        text = msg.content.strip()
        if not text:
            continue
        if is_greeting_only(text) or is_retry_cue(text) or is_explain_previous_cue(text):
            continue
        prior_question = text
        break

    return prior_answer, prior_question


class AgenticRAGWorkflow:
    """Deep module compiling the adaptive bounded LangGraph state machine and streaming it."""

    def __init__(
        self,
        *,
        sqlite_repo: SQLiteRepository,
        vector_repo: VectorRepository,
        embedding_provider: EmbeddingProvider,
        reranker_provider: RerankerProvider,
        llm_provider: LLMProvider,
        max_retries: int = 2,
        reranker_tau_high: float = 0.65,
        reranker_tau_low: float = 0.25,
        exhausted_score_threshold: float = 0.08,
    ) -> None:
        self._nodes = RAGAgentNodes(
            sqlite_repo=sqlite_repo,
            vector_repo=vector_repo,
            embedding_provider=embedding_provider,
            reranker_provider=reranker_provider,
            llm_provider=llm_provider,
            max_retries=max_retries,
            reranker_tau_high=reranker_tau_high,
            reranker_tau_low=reranker_tau_low,
            exhausted_score_threshold=exhausted_score_threshold,
        )
        self._graph = self._build_compiled_graph()

    def _build_compiled_graph(self):
        workflow = StateGraph(RAGGraphState)
        workflow.add_node("QueryRouter", self._nodes.query_router)
        workflow.add_node("QueryRewriter", self._nodes.query_rewriter)
        workflow.add_node("HybridRetriever", self._nodes.hybrid_retriever)
        workflow.add_node("CrossEncoderReranker", self._nodes.cross_encoder_reranker)
        workflow.add_node("RelevanceGrader", self._nodes.relevance_grader)
        workflow.add_node("GroundedGenerator", self._nodes.grounded_generator)
        workflow.add_node("GracefulRefusal", self._nodes.graceful_refusal)

        workflow.set_entry_point("QueryRouter")
        workflow.add_conditional_edges(
            "QueryRouter",
            self._nodes.route_after_router,
            {
                "GroundedGenerator": "GroundedGenerator",
                "QueryRewriter": "QueryRewriter",
                "HybridRetriever": "HybridRetriever",
            },
        )
        workflow.add_edge("QueryRewriter", "HybridRetriever")
        workflow.add_edge("HybridRetriever", "CrossEncoderReranker")
        workflow.add_edge("CrossEncoderReranker", "RelevanceGrader")
        workflow.add_conditional_edges(
            "RelevanceGrader",
            self._nodes.route_after_grading,
            {
                "GroundedGenerator": "GroundedGenerator",
                "QueryRewriter": "QueryRewriter",
                "HybridRetriever": "HybridRetriever",
                "GracefulRefusal": "GracefulRefusal",
            },
        )
        workflow.add_edge("GroundedGenerator", END)
        workflow.add_edge("GracefulRefusal", END)
        return workflow.compile()

    async def astream_run(
        self,
        *,
        question: str,
        collection_id: str,
        requested_scope: str | None = None,
        collection_name: str = "",
        collection_description: str = "",
        chat_history: list[ChatMessage] | None = None,
        prior_grounded_answer: str = "",
        prior_grounded_parents: list[ScoredParent] | None = None,
        prior_substantive_question: str = "",
        prior_turn_failed_or_refused: bool = False,
        inference_mode: Literal["LOCAL_ONPREM", "CLOUD_API"] = "LOCAL_ONPREM",
        language_filter: str | None = None,
        doc_type_filter: str | None = None,
        can_upload_documents: bool = True,
        social_intro: str = "",
        reasoning_mode: Literal["auto", "disabled", "enabled"] = "disabled",
        reasoning_effort: Literal["none", "low", "high", "max"] = "none",
        max_output_tokens: int = 768,
        detected_language_override: Literal["en", "ms", "mixed"] | None = None,
        graph_parent_ids: list[str] | None = None,
    ) -> AsyncIterator[WorkflowEvent]:
        """Execute LangGraph workflow and yield live node_status, token, citations, and done."""
        self._nodes.reset_turn_caches()
        start_time = time.perf_counter()
        queue: asyncio.Queue[WorkflowEvent | Exception | None] = asyncio.Queue()

        history_list = list(chat_history or [])
        inferred_answer, inferred_question = _infer_prior_context_from_history(history_list)
        effective_scope = requested_scope or collection_id
        is_auto = effective_scope in {"auto", "all"} or collection_id in {"auto", "all"}

        initial_state: RAGGraphState = {
            "question": question,
            "effective_question": question,
            "requested_scope": "auto" if is_auto else effective_scope,
            "collection_id": collection_id,
            "collection_name": collection_name or collection_id,
            "collection_description": collection_description,
            "routed_collection_id": "" if is_auto else collection_id,
            "routed_collection_name": (
                "" if is_auto else (collection_name or collection_id)
            ),
            "active_search_collections": [] if is_auto else [collection_id],
            "searched_collections": [],
            "searched_collection_names": [],
            "fallback_applied": False,
            "skip_rewriter_on_fallback": False,
            "chat_history": history_list,
            "prior_grounded_answer": prior_grounded_answer or inferred_answer,
            "prior_grounded_parents": list(prior_grounded_parents or []),
            "prior_substantive_question": prior_substantive_question or inferred_question,
            "prior_turn_failed_or_refused": prior_turn_failed_or_refused,
            "inference_mode": inference_mode,
            "language_filter": language_filter,
            "doc_type_filter": doc_type_filter,
            "detected_language": detected_language_override or "mixed",
            "detected_language_override": detected_language_override,
            "route": "single_collection",
            "rewritten_queries": [],
            "previous_queries": [],
            "candidate_parents": [],
            "graph_parent_ids": list(graph_parent_ids or []),
            "reranked_parents": [],
            "relevant_parents": [],
            "retry_count": 0,
            "attempt_traces": [],
            "answer": "",
            "validated_citations": [],
            "citation_mode": "none",
            "refusal_triggered": False,
            "refusal_reason": "",
            "can_upload_documents": can_upload_documents,
            "social_intro": social_intro,
            "cache_hit_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "ttft_ms": 0,
            "reasoning_mode": reasoning_mode,
            "reasoning_effort": reasoning_effort,
            "max_output_tokens": max_output_tokens,
            "provider_call_count": 0,
            "truncated": False,
        }

        final_holder: dict[str, RAGGraphState] = {}

        async def _run_graph() -> None:
            try:
                final_state = await self._graph.ainvoke(
                    initial_state,
                    config={"configurable": {"emitter": queue.put}},
                )
                final_holder["state"] = final_state
            except Exception as exc:
                await queue.put(exc)
            finally:
                await queue.put(None)

        runner = asyncio.create_task(_run_graph())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item

            final_state = final_holder.get("state", initial_state)
            total_ms = max(int((time.perf_counter() - start_time) * 1000), 0)
            yield WorkflowEvent(
                event_type="done",
                answer=final_state.get("answer", ""),
                citations=final_state.get("validated_citations", []),
                citation_mode=final_state.get("citation_mode", "none"),
                retries_used=final_state.get("retry_count", 0),
                cache_hit_tokens=final_state.get("cache_hit_tokens", 0),
                prompt_tokens=final_state.get("prompt_tokens", 0),
                completion_tokens=final_state.get("completion_tokens", 0),
                ttft_ms=final_state.get("ttft_ms", 0),
                latency_ms=total_ms,
                refusal_triggered=final_state.get("refusal_triggered", False),
                refusal_reason=final_state.get("refusal_reason", ""),
                routed_collection_id=final_state.get("routed_collection_id", collection_id),
                routed_collection_name=final_state.get(
                    "routed_collection_name", collection_name or collection_id
                ),
                intent_route=final_state.get("route", "single_collection"),
                detected_language=final_state.get("detected_language", "mixed"),
                searched_collections=list(final_state.get("searched_collections", [])),
                searched_collection_names=list(final_state.get("searched_collection_names", [])),
                fallback_applied=bool(final_state.get("fallback_applied", False)),
                rewritten_queries=list(final_state.get("previous_queries", [])),
                attempt_traces=final_state.get("attempt_traces", []),
                provider_call_count=int(final_state.get("provider_call_count", 0) or 0),
                effective_reasoning_mode=final_state.get("reasoning_mode", reasoning_mode),
                effective_reasoning_effort=final_state.get("reasoning_effort", reasoning_effort),
                truncated=bool(final_state.get("truncated", False)),
            )
        finally:
            if not runner.done():
                runner.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await runner
