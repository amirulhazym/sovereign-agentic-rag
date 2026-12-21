"""Bounded Level 3 tool-calling Agentic Mode runner (`max_steps=5`) with verified citations."""

from __future__ import annotations

import inspect
import json
import re
import time
from collections.abc import AsyncIterator
from typing import Any, Literal

from app.agents.state import (
    AttemptTraceRecord,
    RerankerCandidateTrace,
    WorkflowEvent,
)
from app.agents.tools import AGENTIC_TOOL_DEFINITIONS, AgenticToolBox
from app.agents.validators import (
    build_graceful_refusal,
    build_retrieved_reference_citations,
    validate_and_normalize_citations,
)
from app.providers.base import ChatMessage, LLMProvider, ToolCallChunk
from app.providers.embeddings import EmbeddingProvider, RerankerProvider, ScoredParent
from app.repositories.qdrant_repo import VectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.services.chunking import detect_language

_AGENTIC_SYSTEM_PROMPT = (
    "You are a grounded enterprise research assistant operating in Agentic Tool-Calling Mode.\n"
    "You have 4 read-only knowledge base tools: list_kb_documents, hybrid_search, "
    "read_document_section, and query_tabular_data.\n"
    "Rules:\n"
    "1. Use tools to gather factual evidence before answering. For spreadsheet/CSV totals, "
    "averages, min, max, or counts, ALWAYS call query_tabular_data instead of doing mental math.\n"
    "2. Never fabricate facts, numbers, or citations. Only cite evidence returned by your tools "
    "using [S1], [S2], ... matching the source_alias values returned by the tools.\n"
    "3. Respond in the same language as the user's question (English or Bahasa Melayu).\n"
    "4. If the tools return no relevant evidence inside the active collection scope, clearly state "
    "that the information is not found in the indexed documents."
)


def _supports_tools_kwarg(provider: LLMProvider) -> bool:
    try:
        sig = inspect.signature(provider.stream_answer)
    except (TypeError, ValueError):
        return False
    return "tools" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _safe_parse_json(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw) if raw.strip() else {}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {}


class AgenticToolRunner:
    """Executes a bounded multi-step tool-calling loop (`max_steps=5`) and emits WorkflowEvents."""

    def __init__(
        self,
        *,
        sqlite_repo: SQLiteRepository,
        vector_repo: VectorRepository,
        embedding_provider: EmbeddingProvider,
        reranker_provider: RerankerProvider,
        llm_provider: LLMProvider,
        max_steps: int = 5,
    ) -> None:
        self._sqlite = sqlite_repo
        self._vectors = vector_repo
        self._embedder = embedding_provider
        self._reranker = reranker_provider
        self._llm = llm_provider
        self._max_steps = max(1, min(max_steps, 5))

    async def astream_run(
        self,
        *,
        question: str,
        collection_id: str,
        requested_scope: str | None = None,
        collection_name: str = "",
        collection_description: str = "",
        chat_history: list[ChatMessage] | None = None,
        inference_mode: Literal["LOCAL_ONPREM", "CLOUD_API"] = "LOCAL_ONPREM",
        language_filter: str | None = None,
        doc_type_filter: str | None = None,
        can_upload_documents: bool = True,
        social_intro: str = "",
        prior_grounded_parents: list[ScoredParent] | None = None,
    ) -> AsyncIterator[WorkflowEvent]:
        """Run bounded ReAct / native tool-calling loop and stream typed WorkflowEvents."""
        start_time = time.perf_counter()
        detected_language = detect_language(question)
        scope = requested_scope or collection_id

        if scope in {"auto", "all"}:
            all_cols = await self._sqlite.list_collections()
            allowed_col_ids = [c.id for c in all_cols]
            col_names_by_id = {c.id: c.name for c in all_cols}
        else:
            allowed_col_ids = [collection_id]
            col_names_by_id = {collection_id: collection_name or collection_id}

        toolbox = AgenticToolBox(
            sqlite_repo=self._sqlite,
            vector_repo=self._vectors,
            embedding_provider=self._embedder,
            reranker_provider=self._reranker,
            allowed_collection_ids=allowed_col_ids,
            language_filter=language_filter,
            doc_type_filter=doc_type_filter,
        )

        yield WorkflowEvent(
            event_type="node_status",
            node="AgentPlanner",
            status="completed",
            attempt=0,
            latency_ms=int((time.perf_counter() - start_time) * 1000),
            detail=(
                f"Agentic Tools Mode active (max {self._max_steps} steps, "
                f"scope: {', '.join(allowed_col_ids)})"
            ),
            metadata={
                "rag_mode": "agentic",
                "max_steps": self._max_steps,
                "allowed_collections": allowed_col_ids,
            },
        )

        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=_AGENTIC_SYSTEM_PROMPT),
            ChatMessage(
                role="system",
                content=(
                    f"Active Collection Scope: {collection_name or collection_id}\n"
                    f"Description: {collection_description or 'Enterprise knowledge base.'}"
                ),
            ),
        ]
        if chat_history:
            messages.extend(chat_history[-6:])
        messages.append(ChatMessage(role="user", content=question))

        supports_tools = _supports_tools_kwarg(self._llm)
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_cache_hits = 0
        ttft_ms = 0
        steps_used = 0
        attempt_traces: list[AttemptTraceRecord] = []
        final_text = ""

        for step in range(1, self._max_steps + 1):
            step_start = time.perf_counter()
            yield WorkflowEvent(
                event_type="node_status",
                node="AgentPlanner",
                status="started",
                attempt=step,
                latency_ms=0,
                detail=f"Step {step}/{self._max_steps}: planning next tool call or final answer",
            )

            step_text_parts: list[str] = []
            step_tool_calls: list[ToolCallChunk] = []

            stream = (
                self._llm.stream_answer(messages, tools=AGENTIC_TOOL_DEFINITIONS)
                if supports_tools
                else self._llm.stream_answer(messages)
            )
            async for chunk in stream:
                if chunk.tool_calls:
                    step_tool_calls.extend(chunk.tool_calls)
                if chunk.delta:
                    step_text_parts.append(chunk.delta)
                if chunk.is_final:
                    total_prompt_tokens += chunk.prompt_tokens
                    total_completion_tokens += chunk.completion_tokens
                    total_cache_hits += chunk.cache_hit_tokens

            if step_tool_calls:
                steps_used = step
                assistant_summary = (
                    "".join(step_text_parts).strip()
                    or "Calling tools: " + ", ".join(tc.name for tc in step_tool_calls)
                )
                messages.append(ChatMessage(role="assistant", content=assistant_summary))

                step_queries: list[str] = []
                for idx, tc in enumerate(step_tool_calls):
                    t0 = time.perf_counter()
                    parsed_args = _safe_parse_json(tc.arguments_json)
                    if "query" in parsed_args:
                        step_queries.append(str(parsed_args["query"]))
                    elif tc.name == "query_tabular_data":
                        step_queries.append(
                            f"tabular:{parsed_args.get('metric', 'list')}("
                            f"{parsed_args.get('column') or '*'})"
                        )
                    else:
                        step_queries.append(f"{tc.name}({json.dumps(parsed_args)[:80]})")

                    tool_output = await toolbox.execute(tc.name, parsed_args)
                    tool_latency_ms = int((time.perf_counter() - t0) * 1000)

                    yield WorkflowEvent(
                        event_type="node_status",
                        node=f"Tool:{tc.name}",
                        status="completed",
                        attempt=step,
                        latency_ms=tool_latency_ms,
                        detail=f"Executed {tc.name} ({tool_latency_ms}ms)",
                        metadata={
                            "tool_name": tc.name,
                            "arguments": parsed_args,
                            "result_preview": tool_output[:280],
                        },
                    )
                    messages.append(
                        ChatMessage(
                            role="tool",
                            name=tc.name,
                            tool_call_id=tc.id or f"call_{step}_{idx}",
                            content=tool_output,
                        )
                    )

                attempt_traces.append(
                    AttemptTraceRecord(
                        attempt=step,
                        rewritten_queries=step_queries,
                        collections_searched=list(toolbox.searched_collections or allowed_col_ids),
                        retrieved_count=len(toolbox.collected_parents),
                        reranker_candidates=[
                            RerankerCandidateTrace(
                                parent_id=sp.parent.parent_id,
                                doc_id=sp.parent.doc_id,
                                filename=sp.parent.filename,
                                page=sp.parent.page_number,
                                score=round(sp.score, 4),
                                used=True,
                                breadcrumb=sp.parent.breadcrumb,
                            )
                            for sp in toolbox.collected_parents[:6]
                        ],
                        grader_decision="tool_step_completed",
                        grader_reason=(
                            f"Executed {', '.join(tc.name for tc in step_tool_calls)} "
                            f"in {int((time.perf_counter() - step_start) * 1000)}ms"
                        ),
                        grader_bypassed=True,
                    )
                )
                continue

            # Model returned a direct final answer without requesting more tools
            final_text = "".join(step_text_parts).strip()
            break

        # If max_steps exhausted while model was still invoking tools, force final synthesis
        if not final_text:
            messages.append(
                ChatMessage(
                    role="user",
                    content=(
                        "You have reached the maximum tool step limit. "
                        "Provide your final concise, grounded answer now using only the tool "
                        "evidence above, citing [S1], [S2], etc."
                    ),
                )
            )
            synth_parts: list[str] = []
            synth_stream = (
                self._llm.stream_answer(messages, tools=None)
                if supports_tools
                else self._llm.stream_answer(messages)
            )
            async for chunk in synth_stream:
                if chunk.delta:
                    if ttft_ms == 0:
                        ttft_ms = int((time.perf_counter() - start_time) * 1000)
                    synth_parts.append(chunk.delta)
                if chunk.is_final:
                    total_prompt_tokens += chunk.prompt_tokens
                    total_completion_tokens += chunk.completion_tokens
                    total_cache_hits += chunk.cache_hit_tokens
            final_text = "".join(synth_parts).strip()

        collected_parents = toolbox.collected_parents or list(prior_grounded_parents or [])
        refusal_triggered = False
        refusal_reason = ""
        citation_mode: Literal["inline", "retrieved_reference", "none"] = "none"
        citations = []

        if not final_text:
            searched_names_tmp = [
                col_names_by_id.get(cid, cid)
                for cid in (toolbox.searched_collections or allowed_col_ids)
            ]
            refusal_reason = "no_evidence"
            final_text = build_graceful_refusal(
                detected_language,
                requested_scope=scope,
                searched_collection_names=searched_names_tmp,
                can_upload_documents=can_upload_documents,
                refusal_reason=refusal_reason,
            )
            refusal_triggered = True
        elif collected_parents:
            # Normalize [S1] / [S2] agent tool aliases to numeric [1] / [2] for standard validator
            normalized_input = re.sub(r"\[S(\d+)\]", r"[\1]", final_text)
            cleaned_text, inline_cites = validate_and_normalize_citations(
                normalized_input,
                collected_parents,
            )
            final_text = cleaned_text
            if inline_cites:
                citations = inline_cites
                citation_mode = "inline"
            else:
                citations = build_retrieved_reference_citations(collected_parents, max_items=3)
                citation_mode = "retrieved_reference" if citations else "none"

        if social_intro and not refusal_triggered:
            final_text = f"{social_intro}{final_text}"

        if ttft_ms == 0:
            ttft_ms = int((time.perf_counter() - start_time) * 1000)

        yield WorkflowEvent(event_type="token", delta=final_text)

        yield WorkflowEvent(
            event_type="citations",
            citations=citations,
            citation_mode=citation_mode,
        )

        searched_cols = toolbox.searched_collections or allowed_col_ids
        searched_names = [col_names_by_id.get(cid, cid) for cid in searched_cols]

        total_latency_ms = int((time.perf_counter() - start_time) * 1000)
        yield WorkflowEvent(
            event_type="node_status",
            node="GroundedGenerator",
            status="completed",
            attempt=steps_used,
            latency_ms=total_latency_ms,
            detail=f"Synthesized grounded answer after {steps_used} agent tool step(s).",
            metadata={"rag_mode": "agentic", "tool_steps": steps_used},
        )

        yield WorkflowEvent(
            event_type="done",
            answer=final_text,
            citations=citations,
            citation_mode=citation_mode,
            retries_used=steps_used,
            cache_hit_tokens=total_cache_hits,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            ttft_ms=ttft_ms,
            latency_ms=total_latency_ms,
            refusal_triggered=refusal_triggered,
            refusal_reason=refusal_reason,
            routed_collection_id=searched_cols[0] if searched_cols else collection_id,
            routed_collection_name=searched_names[0] if searched_names else collection_name,
            intent_route="agentic_tools",
            detected_language=detected_language,
            searched_collections=searched_cols,
            searched_collection_names=searched_names,
            fallback_applied=False,
            attempt_traces=attempt_traces,
        )
