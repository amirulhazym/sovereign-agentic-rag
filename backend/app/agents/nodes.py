"""Adaptive confidence-gated LangGraph nodes with deterministic routing and citation guards.

Key v3.1 optimizations:
- Node 1 (`QueryRouter`): `<5ms` deterministic EN/BM/mixed + greeting/compare router plus
  Auto-Collection Routing when `collection_id == "auto"` (zero LLM call overhead).
- Attempt-0 fast-path: skips `QueryRewriter` on initial retrieval (`retry_count == 0`) since
  `BAAI/bge-m3` + BM25 already bridges bilingual EN/BM semantics; rewrites only on retries.
- Cross-Encoder Confidence Gate (`tau_high` / `tau_low`): bypasses slow LLM `RelevanceGrader`
  when top reranker score is clearly high (`>= tau_high`) or clearly irrelevant (`< tau_low`),
  invoking LLM grading only in the ambiguous mid-band `[tau_low, tau_high)`.
- `GroundedGenerator`: uses dual prompt profiles (compact local vs. >=1,024-tok cached cloud),
  pre-emit `StreamingCitationGuard` mapping `[1]` -> `[doc_id:pX]` live, and a verified
  retrieved-sources fallback so evidence drawers are never empty when sources were used.
"""

import math
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig

from app.agents.state import (
    AttemptTraceRecord,
    GraderOutput,
    RAGGraphState,
    RerankerCandidateTrace,
    RewriterOutput,
    WorkflowEvent,
)
from app.agents.validators import (
    StreamingCitationGuard,
    build_graceful_refusal,
    build_retrieved_reference_citations,
    validate_and_normalize_citations,
)
from app.providers.base import ChatMessage, LLMProvider
from app.providers.embeddings import EmbeddingProvider, RerankerProvider
from app.providers.prompts import build_grounded_messages
from app.repositories.qdrant_repo import VectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import CollectionRead

EventEmitter = Callable[[WorkflowEvent], Awaitable[None]]

_GREETING_EXACT = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "hai",
        "helo",
        "salam",
        "assalamualaikum",
        "good morning",
        "good afternoon",
        "good evening",
        "selamat pagi",
        "selamat petang",
        "selamat malam",
        "thanks",
        "thank you",
        "terima kasih",
        "tq",
        "tqvm",
        "apa khabar",
        "how are you",
        "who are you",
        "siapa anda",
    }
)
_GREETING_PREFIXES = (
    "hi ",
    "hello ",
    "hey ",
    "hai ",
    "helo ",
    "salam ",
    "assalamualaikum ",
    "terima kasih",
    "thank you",
    "thanks",
    "apa khabar",
    "good morning",
    "selamat pagi",
)
_COMPARE_CUES = (
    "compare",
    "comparison",
    "versus",
    " vs ",
    "banding",
    "bandingkan",
    "perbezaan",
    "difference between",
    "differences between",
)
_MS_QUERY_TOKENS = frozenset(
    {
        "apa",
        "apakah",
        "berapa",
        "berapakah",
        "bagaimana",
        "kenapa",
        "siapa",
        "bila",
        "kalau",
        "jika",
        "sekiranya",
        "boleh",
        "bolehkah",
        "kena",
        "perlu",
        "wajib",
        "mesti",
        "tak",
        "tidak",
        "tiada",
        "macam",
        "mana",
        "saya",
        "anda",
        "pekerja",
        "staf",
        "bayaran",
        "cuti",
        "tuntutan",
        "tuntut",
        "kerja",
        "hari",
        "tempoh",
        "dasar",
        "polisi",
        "syarikat",
        "dalam",
        "mengikut",
        "layak",
        "untuk",
        "kepada",
        "dengan",
        "pada",
        "adalah",
        "ialah",
        "yang",
        "dan",
        "atau",
        "terima",
        "kasih",
        "hai",
        "helo",
        "salam",
        "selamat",
        "khabar",
        "banding",
        "bandingkan",
        "nyatakan",
        "jelaskan",
        "elaun",
        "resit",
        "gaji",
        "sejam",
        "semalam",
        "minggu",
        "tahun",
        "suhu",
        "tindakan",
        "kecemasan",
        "kebocoran",
        "peribadi",
        "dilarang",
        "dibenarkan",
        "berkhidmat",
        "caruman",
        "subsidi",
        "harga",
        "langganan",
        "kata",
        "laluan",
        "maaf",
        "prosedur",
    }
)
_EN_QUERY_TOKENS = frozenset(
    {
        "what",
        "which",
        "how",
        "when",
        "where",
        "who",
        "why",
        "list",
        "explain",
        "compare",
        "summarize",
        "describe",
        "tell",
        "check",
        "verify",
        "the",
        "and",
        "for",
        "with",
        "from",
        "this",
        "that",
        "must",
        "should",
        "before",
        "after",
        "during",
        "between",
        "is",
        "are",
        "can",
        "policy",
        "system",
        "employee",
        "temperature",
        "error",
        "public",
        "holiday",
        "overtime",
        "portal",
        "server",
        "storage",
        "drive",
        "replacement",
        "leave",
        "approval",
        "password",
        "targets",
        "workloads",
        "firmware",
        "capacity",
        "allowance",
        "claim",
        "rate",
        "mode",
        "permitted",
        "deadline",
        "breach",
        "data",
        "hello",
        "hi",
        "hey",
        "thanks",
        "thank",
        "morning",
        "afternoon",
        "outstation",
        "mileage",
        "hotel",
        "tax",
        "receipt",
        "failover",
        "rebuild",
        "quorum",
        "fencing",
        "reboot",
        "shutdown",
        "hot",
        "swap",
    }
)
_REFUSAL_MARKERS = (
    "do not contain sufficient",
    "do not contain verified",
    "cannot verify",
    "insufficient evidence",
    "tidak mengandungi bukti",
    "tidak mengandungi maklumat",
    "tiada bukti yang mencukupi",
    "maaf, dokumen",
)


def detect_query_language(question: str) -> Literal["en", "ms", "mixed"]:
    """Fast deterministic EN / BM / BM-EN code-switching language classifier."""
    tokens = re.findall(r"[a-z]+", question.lower())
    if not tokens:
        return "mixed"
    ms_hits = sum(1 for tok in tokens if tok in _MS_QUERY_TOKENS)
    en_hits = sum(1 for tok in tokens if tok in _EN_QUERY_TOKENS)
    total = ms_hits + en_hits
    if total == 0:
        return "mixed"
    if ms_hits >= 1 and en_hits >= 1 and min(ms_hits, en_hits) / total >= 0.2:
        return "mixed"
    if ms_hits > en_hits:
        return "ms"
    if en_hits > ms_hits:
        return "en"
    return "mixed"


def classify_query_intent(
    question: str,
) -> tuple[
    Literal["direct", "single_collection", "multi_doc_compare"],
    Literal["en", "ms", "mixed"],
]:
    """Deterministic `<1ms` router classifying direct greetings vs retrieval/compare."""
    detected_lang = detect_query_language(question)
    cleaned = re.sub(r"[^\w\s]", " ", question.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    word_count = len(cleaned.split())

    if not cleaned:
        return "direct", detected_lang

    if cleaned in _GREETING_EXACT:
        return "direct", detected_lang

    if word_count <= 6 and any(cleaned.startswith(prefix) for prefix in _GREETING_PREFIXES):
        # Ensure it's genuinely a greeting/thanks and not "Hi, what is the RPO target?"
        domain_indicators = (
            "ot",
            "rpo",
            "rto",
            "nvme",
            "pdpa",
            "policy",
            "polisi",
            "cuti",
            "elaun",
            "error",
            "err_",
            "failover",
            "raid",
            "wfh",
            "gaji",
            "hotel",
            "mileage",
            "password",
            "epf",
            "socso",
        )
        if not any(ind in cleaned for ind in domain_indicators):
            return "direct", detected_lang

    padded = f" {cleaned} "
    if any(cue in padded for cue in _COMPARE_CUES):
        return "multi_doc_compare", detected_lang

    return "single_collection", detected_lang


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


async def auto_select_collection(
    *,
    question: str,
    collections: list[CollectionRead],
    sqlite_repo: SQLiteRepository,
    embedding_provider: EmbeddingProvider,
) -> CollectionRead:
    """Pick the best matching Collection via hybrid lexical + dense descriptor similarity."""
    if len(collections) == 1:
        return collections[0]

    q_tokens = set(re.findall(r"[a-z0-9_]+", question.lower()))
    profiles: list[str] = []
    lexical_scores: list[float] = []

    # Lightweight domain hints augmenting collection names/descriptions
    domain_hints: dict[str, set[str]] = {
        "hr": {
            "ot",
            "overtime",
            "cuti",
            "leave",
            "pdpa",
            "nric",
            "mykad",
            "salary",
            "gaji",
            "elaun",
            "allowance",
            "wfh",
            "hybrid",
            "hibrid",
            "mileage",
            "perbatuan",
            "hotel",
            "outstation",
            "resit",
            "receipt",
            "klausa",
            "seksyen",
            "breach",
            "kebocoran",
            "confidential",
            "hris",
            "epf",
            "socso",
            "perkeso",
            "public",
            "holiday",
            "kelepasan",
            "polisi",
            "policy",
            "compliance",
            "pekerja",
            "staf",
        },
        "it": {
            "nvme",
            "raid",
            "rpo",
            "rto",
            "failover",
            "stonith",
            "quorum",
            "etcd",
            "firmware",
            "dwpd",
            "pcie",
            "smart",
            "err_nvme_0x04",
            "err_nvme_0x12",
            "err_fan_0x09",
            "fan",
            "chassis",
            "thermal",
            "temp",
            "suhu",
            "server",
            "storage",
            "drive",
            "tier",
            "qdrant",
            "pagerduty",
            "mdadm",
            "lsblk",
            "cisco",
            "bgp",
            "tacacs",
            "kubernetes",
            "gpu",
            "h100",
            "sop",
            "runbook",
            "infra",
            "infrastructure",
            "disaster",
            "recovery",
        },
    }

    for col in collections:
        docs = await sqlite_repo.list_collection_documents(col.id)
        doc_names = " ".join(d.filename.replace("_", " ") for d in docs)
        profile = f"{col.id.replace('_', ' ')} {col.name} {col.description} {doc_names}"
        profiles.append(profile)
        p_tokens = set(re.findall(r"[a-z0-9_]+", profile.lower()))
        overlap = len(q_tokens & p_tokens) / max(len(q_tokens), 1)

        # Boost if collection profile aligns with HR/policy or IT/infra vocabulary
        hint_bonus = 0.0
        if p_tokens & {"hr", "policy", "compliance", "pdpa", "malaysian", "overtime"}:
            hint_bonus += 0.35 * (len(q_tokens & domain_hints["hr"]) / max(len(q_tokens), 1))
        if p_tokens & {
            "it",
            "infra",
            "infrastructure",
            "nvme",
            "sops",
            "sop",
            "server",
            "failover",
        }:
            hint_bonus += 0.35 * (len(q_tokens & domain_hints["it"]) / max(len(q_tokens), 1))
        lexical_scores.append(overlap + hint_bonus)

    try:
        vectors = await embedding_provider.embed_dense([question, *profiles])
        q_vec = vectors[0]
        dense_scores = [_cosine(q_vec, vec) for vec in vectors[1:]]
    except Exception:
        dense_scores = [0.0] * len(collections)

    best_idx = 0
    best_combined = -1e9
    for idx in range(len(collections)):
        combined = lexical_scores[idx] * 0.65 + dense_scores[idx] * 0.35
        if combined > best_combined:
            best_combined = combined
            best_idx = idx
    return collections[best_idx]


async def _emit(config: RunnableConfig, event: WorkflowEvent) -> None:
    emitter: EventEmitter | None = config.get("configurable", {}).get("emitter")
    if emitter is not None:
        await emitter(event)


def _elapsed_ms(start: float) -> int:
    return max(int((time.perf_counter() - start) * 1000), 0)


def _looks_like_refusal(answer: str) -> bool:
    lowered = answer.strip().lower()
    if not lowered:
        return True
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


class RAGAgentNodes:
    """Cohesive node implementations bound to injected storage and provider seams."""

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
    ) -> None:
        self._sqlite = sqlite_repo
        self._vectors = vector_repo
        self._embedder = embedding_provider
        self._reranker = reranker_provider
        self._llm = llm_provider
        self._max_retries = max_retries
        self._tau_high = reranker_tau_high
        self._tau_low = reranker_tau_low

    async def query_router(
        self, state: RAGGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Classify intent & EN/BM/mixed language deterministically in <5ms + auto-route."""
        start = time.perf_counter()
        attempt = state.get("retry_count", 0)
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="QueryRouter",
                status="started",
                attempt=attempt,
            ),
        )

        route, detected_lang = classify_query_intent(state["question"])
        routed_id = state.get("routed_collection_id") or state["collection_id"]
        routed_name = (
            state.get("routed_collection_name") or state.get("collection_name") or routed_id
        )
        routed_desc = state.get("collection_description", "")

        auto_routed = False
        if state["collection_id"] in {"auto", "all"}:
            collections = await self._sqlite.list_collections()
            if collections:
                chosen = await auto_select_collection(
                    question=state["question"],
                    collections=collections,
                    sqlite_repo=self._sqlite,
                    embedding_provider=self._embedder,
                )
                routed_id = chosen.id
                routed_name = chosen.name
                routed_desc = chosen.description
                auto_routed = True

        detail = f"route={route} lang={detected_lang}"
        if auto_routed:
            detail += f" auto_collection={routed_id}"

        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="QueryRouter",
                status="completed",
                attempt=attempt,
                latency_ms=_elapsed_ms(start),
                detail=detail,
                metadata={
                    "route": route,
                    "detected_language": detected_lang,
                    "routed_collection_id": routed_id,
                    "routed_collection_name": routed_name,
                    "auto_routed": auto_routed,
                },
            ),
        )
        return {
            "route": route,
            "detected_language": detected_lang,
            "collection_id": routed_id,
            "routed_collection_id": routed_id,
            "routed_collection_name": routed_name,
            "collection_description": routed_desc,
            "rewritten_queries": [state["question"]],
            "previous_queries": [state["question"]],
        }

    async def query_rewriter(
        self, state: RAGGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Expand technical acronyms and bilingual BM<->EN terms on retrieval retries."""
        start = time.perf_counter()
        attempt = state.get("retry_count", 0)
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="QueryRewriter",
                status="started",
                attempt=attempt,
            ),
        )
        previous = state.get("previous_queries", [])
        retry_hint = ""
        if previous:
            retry_hint = (
                f"\nPrevious queries had weak matches: {previous}. "
                "Generate 1-2 alternative queries expanding acronyms and bridging BM <-> EN."
            )
        messages = [
            ChatMessage(
                role="system",
                content=(
                    "Rewrite the question into 1-2 short hybrid search queries bridging "
                    "Bahasa Melayu <-> English and expanding acronyms (OT, DR, WFH).\n"
                    'Return compact JSON ONLY: {"queries": ["..."], "reasoning": ""}.'
                ),
            ),
            ChatMessage(
                role="user",
                content=f"Question: {state['question']}{retry_hint}",
            ),
        ]
        rewritten = await self._llm.generate_structured(messages, RewriterOutput)
        queries = [q.strip() for q in rewritten.queries if q.strip()] or [state["question"]]
        updated_previous = list(dict.fromkeys([*previous, *queries]))
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="QueryRewriter",
                status="completed",
                attempt=attempt,
                latency_ms=_elapsed_ms(start),
                detail=f"queries={len(queries)}: {', '.join(queries[:2])}",
                metadata={
                    "rewritten_queries": queries,
                    "reasoning": rewritten.reasoning,
                },
            ),
        )
        return {
            "rewritten_queries": queries,
            "previous_queries": updated_previous,
        }

    async def hybrid_retriever(
        self, state: RAGGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Run Dense+Sparse Qdrant RRF scoped by active collection_id and hydrate ParentChunks."""
        start = time.perf_counter()
        attempt = state.get("retry_count", 0)
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="HybridRetriever",
                status="started",
                attempt=attempt,
            ),
        )
        queries = state.get("rewritten_queries") or [state["question"]]
        dense_vecs = await self._embedder.embed_dense(queries)
        sparse_vecs = await self._embedder.embed_sparse(queries)

        parent_ids: list[str] = []
        total_child_hits = 0
        for dense_vec, sparse_vec in zip(dense_vecs, sparse_vecs, strict=True):
            hits = await self._vectors.hybrid_search(
                collection_id=state["collection_id"],
                dense_vector=dense_vec,
                sparse_vector=sparse_vec,
                top_k=12,
                language=state.get("language_filter"),
                doc_type=state.get("doc_type_filter"),
            )
            total_child_hits += len(hits)
            for hit in hits:
                if hit.parent_id not in parent_ids:
                    parent_ids.append(hit.parent_id)

        hydrated_parents = await self._sqlite.get_parent_chunks_by_ids(parent_ids)
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="HybridRetriever",
                status="completed",
                attempt=attempt,
                latency_ms=_elapsed_ms(start),
                detail=f"{total_child_hits} child hits -> {len(hydrated_parents)} unique parents",
                metadata={
                    "collection_id": state["collection_id"],
                    "queries": queries,
                    "child_hits": total_child_hits,
                    "unique_parents": len(hydrated_parents),
                },
            ),
        )
        return {"candidate_parents": hydrated_parents}

    async def cross_encoder_reranker(
        self, state: RAGGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Re-score hydrated ParentChunks with the Cross-Encoder reranker (Top-5)."""
        start = time.perf_counter()
        attempt = state.get("retry_count", 0)
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="CrossEncoderReranker",
                status="started",
                attempt=attempt,
            ),
        )
        candidates = state.get("candidate_parents", [])
        reranked = await self._reranker.rerank(state["question"], candidates, top_k=5)
        top_score = round(reranked[0].score, 4) if reranked else 0.0
        candidate_summary = [
            {
                "parent_id": item.parent.parent_id,
                "doc_id": item.parent.doc_id,
                "filename": item.parent.filename,
                "page": item.parent.page_number,
                "score": round(item.score, 4),
                "breadcrumb": item.parent.breadcrumb,
            }
            for item in reranked
        ]
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="CrossEncoderReranker",
                status="completed",
                attempt=attempt,
                latency_ms=_elapsed_ms(start),
                detail=f"top {len(reranked)} scored (max={top_score:.2f})",
                metadata={
                    "top_score": top_score,
                    "candidates": candidate_summary,
                },
            ),
        )
        return {"reranked_parents": reranked}

    async def relevance_grader(
        self, state: RAGGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Cross-Encoder confidence-gated evidence check enforcing max_retries=2."""
        start = time.perf_counter()
        attempt = state.get("retry_count", 0)
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="RelevanceGrader",
                status="started",
                attempt=attempt,
            ),
        )
        reranked = state.get("reranked_parents", [])
        prior_traces = list(state.get("attempt_traces", []))
        active_queries = list(state.get("rewritten_queries") or [state["question"]])
        retrieved_count = len(state.get("candidate_parents", []))

        def _build_attempt_record(
            *,
            selected_ids: set[str],
            decision: str,
            reason: str,
            bypassed: bool,
        ) -> AttemptTraceRecord:
            return AttemptTraceRecord(
                attempt=attempt,
                rewritten_queries=active_queries,
                retrieved_count=retrieved_count,
                reranker_candidates=[
                    RerankerCandidateTrace(
                        parent_id=item.parent.parent_id,
                        doc_id=item.parent.doc_id,
                        filename=item.parent.filename,
                        page=item.parent.page_number,
                        score=round(item.score, 4),
                        used=(item.parent.parent_id in selected_ids),
                        breadcrumb=item.parent.breadcrumb,
                    )
                    for item in reranked
                ],
                grader_decision=decision,
                grader_reason=reason,
                grader_bypassed=bypassed,
            )

        if not reranked:
            will_retry = attempt < self._max_retries
            next_retry = attempt + 1 if will_retry else attempt
            record = _build_attempt_record(
                selected_ids=set(),
                decision="reject_empty",
                reason="0 candidates retrieved",
                bypassed=True,
            )
            await _emit(
                config,
                WorkflowEvent(
                    event_type="node_status",
                    node="RelevanceGrader",
                    status="retrying" if will_retry else "completed",
                    attempt=attempt,
                    latency_ms=_elapsed_ms(start),
                    detail="0 candidates found",
                    metadata={
                        "decision": "reject_empty",
                        "bypassed": True,
                        "attempt_trace": record.model_dump(),
                    },
                ),
            )
            return {
                "relevant_parents": [],
                "retry_count": next_retry,
                "refusal_triggered": not will_retry,
                "attempt_traces": [*prior_traces, record],
            }

        top_score = float(reranked[0].score)

        # Fast-Path A: High reranker confidence -> bypass slow LLM RelevanceGrader
        if top_score >= self._tau_high:
            if state.get("route") == "multi_doc_compare":
                selected = [
                    item for item in reranked if item.score >= max(self._tau_low * 0.5, 0.10)
                ][:4]
                if len(selected) < 2 and len(reranked) >= 2:
                    selected = reranked[: min(3, len(reranked))]
            else:
                selected = [item for item in reranked if item.score >= self._tau_low][:3]
            if not selected:
                selected = [reranked[0]]
            selected_ids = {item.parent.parent_id for item in selected}
            reason = (
                f"Confidence gate bypass (top_score={top_score:.2f} >= {self._tau_high:.2f}); "
                f"{len(selected)} parent(s) approved"
            )
            record = _build_attempt_record(
                selected_ids=selected_ids,
                decision="approved_fast_gate",
                reason=reason,
                bypassed=True,
            )
            await _emit(
                config,
                WorkflowEvent(
                    event_type="node_status",
                    node="RelevanceGrader",
                    status="completed",
                    attempt=attempt,
                    latency_ms=_elapsed_ms(start),
                    detail=reason,
                    metadata={
                        "decision": "approved_fast_gate",
                        "bypassed": True,
                        "top_score": round(top_score, 4),
                        "approved_count": len(selected),
                        "attempt_trace": record.model_dump(),
                    },
                ),
            )
            return {
                "relevant_parents": selected,
                "refusal_triggered": False,
                "attempt_traces": [*prior_traces, record],
            }

        # Fast-Path B: Very low reranker confidence -> reject without LLM call & retry/refuse
        if top_score < self._tau_low:
            will_retry = attempt < self._max_retries
            next_retry = attempt + 1 if will_retry else attempt
            reason = (
                f"Low confidence gate reject (top_score={top_score:.3f} < {self._tau_low:.2f})"
            )
            record = _build_attempt_record(
                selected_ids=set(),
                decision="rejected_low_confidence",
                reason=reason,
                bypassed=True,
            )
            await _emit(
                config,
                WorkflowEvent(
                    event_type="node_status",
                    node="RelevanceGrader",
                    status="retrying" if will_retry else "completed",
                    attempt=attempt,
                    latency_ms=_elapsed_ms(start),
                    detail=reason,
                    metadata={
                        "decision": "rejected_low_confidence",
                        "bypassed": True,
                        "top_score": round(top_score, 4),
                        "attempt_trace": record.model_dump(),
                    },
                ),
            )
            return {
                "relevant_parents": [],
                "retry_count": next_retry,
                "refusal_triggered": not will_retry,
                "attempt_traces": [*prior_traces, record],
            }

        # Mid-Band Ambiguous Zone [tau_low, tau_high): invoke LLM RelevanceGrader
        evidence_preview = "\n\n".join(
            f"[parent_id={item.parent.parent_id}] "
            f"(score={item.score:.2f} | {item.parent.breadcrumb})\n"
            f"{item.parent.content[:700]}"
            for item in reranked[:4]
        )
        messages = [
            ChatMessage(
                role="system",
                content=(
                    "You are a strict relevance grader. Determine whether the candidate passages "
                    "contain sufficient factual evidence to answer the user question.\n"
                    'Return compact JSON ONLY (keep reason <= 12 words): '
                    '{"is_sufficient": bool, "approved_parent_ids": ["..."], "reason": "..."}.'
                ),
            ),
            ChatMessage(
                role="user",
                content=f"Question: {state['question']}\n\nCandidates:\n{evidence_preview}",
            ),
        ]
        verdict = await self._llm.generate_structured(messages, GraderOutput)

        if verdict.is_sufficient:
            approved_set = set(verdict.approved_parent_ids)
            selected = [item for item in reranked if item.parent.parent_id in approved_set]
            if not selected:
                selected = reranked[:3]
            selected_ids = {item.parent.parent_id for item in selected}
            reason = verdict.reason or f"{len(selected)} relevant parents approved"
            record = _build_attempt_record(
                selected_ids=selected_ids,
                decision="approved_llm_grader",
                reason=reason,
                bypassed=False,
            )
            await _emit(
                config,
                WorkflowEvent(
                    event_type="node_status",
                    node="RelevanceGrader",
                    status="completed",
                    attempt=attempt,
                    latency_ms=_elapsed_ms(start),
                    detail=f"{len(selected)} relevant parents approved ({reason})",
                    metadata={
                        "decision": "approved_llm_grader",
                        "bypassed": False,
                        "top_score": round(top_score, 4),
                        "attempt_trace": record.model_dump(),
                    },
                ),
            )
            return {
                "relevant_parents": selected,
                "refusal_triggered": False,
                "attempt_traces": [*prior_traces, record],
            }

        will_retry = attempt < self._max_retries
        next_retry = attempt + 1 if will_retry else attempt
        reason = verdict.reason or "Insufficient evidence"
        record = _build_attempt_record(
            selected_ids=set(),
            decision="rejected_llm_grader",
            reason=reason,
            bypassed=False,
        )
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="RelevanceGrader",
                status="retrying" if will_retry else "completed",
                attempt=attempt,
                latency_ms=_elapsed_ms(start),
                detail=reason,
                metadata={
                    "decision": "rejected_llm_grader",
                    "bypassed": False,
                    "top_score": round(top_score, 4),
                    "attempt_trace": record.model_dump(),
                },
            ),
        )
        return {
            "relevant_parents": [],
            "retry_count": next_retry,
            "refusal_triggered": not will_retry,
            "attempt_traces": [*prior_traces, record],
        }

    async def grounded_generator(
        self, state: RAGGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Stream grounded tokens through pre-emit CitationGuard and emit verified sources."""
        start = time.perf_counter()
        attempt = state.get("retry_count", 0)
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="GroundedGenerator",
                status="started",
                attempt=attempt,
            ),
        )

        relevant_scored = state.get("relevant_parents", [])
        is_direct = state.get("route") == "direct"
        if is_direct:
            messages = [
                ChatMessage(
                    role="system",
                    content=(
                        "You are Sovereign Agentic RAG. Respond politely and concisely in the "
                        "user's language to their greeting or meta-question."
                    ),
                ),
                *state.get("chat_history", []),
                ChatMessage(role="user", content=state["question"]),
            ]
        else:
            messages = build_grounded_messages(
                collection_id=state["collection_id"],
                collection_description=state.get("collection_description", ""),
                history=state.get("chat_history", []),
                parents=[item.parent for item in relevant_scored],
                question=state["question"],
                inference_mode=state.get("inference_mode", "CLOUD_API"),
            )

        guard = StreamingCitationGuard(relevant_scored) if not is_direct else None
        emitted_parts: list[str] = []
        cache_hit_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0
        ttft_ms = 0

        async for chunk in self._llm.stream_answer(messages):
            if chunk.delta:
                safe_delta = guard.feed(chunk.delta) if guard is not None else chunk.delta
                if safe_delta:
                    if ttft_ms == 0:
                        ttft_ms = _elapsed_ms(start)
                    emitted_parts.append(safe_delta)
                    await _emit(config, WorkflowEvent(event_type="token", delta=safe_delta))
            if chunk.is_final:
                cache_hit_tokens = chunk.cache_hit_tokens
                prompt_tokens = chunk.prompt_tokens
                completion_tokens = chunk.completion_tokens

        if guard is not None:
            tail = guard.flush()
            if tail:
                if ttft_ms == 0:
                    ttft_ms = _elapsed_ms(start)
                emitted_parts.append(tail)
                await _emit(config, WorkflowEvent(event_type="token", delta=tail))

        raw_answer = "".join(emitted_parts)
        validated_answer, citations = validate_and_normalize_citations(
            raw_answer, relevant_scored
        )

        citation_mode: Literal["inline", "retrieved_reference", "none"] = "none"
        if citations:
            citation_mode = "inline"
        elif not is_direct and relevant_scored and not _looks_like_refusal(validated_answer):
            citations = build_retrieved_reference_citations(relevant_scored, max_items=3)
            citation_mode = "retrieved_reference" if citations else "none"

        await _emit(
            config,
            WorkflowEvent(
                event_type="citations",
                citations=citations,
                citation_mode=citation_mode,
            ),
        )
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="GroundedGenerator",
                status="completed",
                attempt=attempt,
                latency_ms=_elapsed_ms(start),
                detail=f"citations={len(citations)} ({citation_mode}) ttft={ttft_ms}ms",
                metadata={
                    "citation_count": len(citations),
                    "citation_mode": citation_mode,
                    "ttft_ms": ttft_ms,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "cache_hit_tokens": cache_hit_tokens,
                },
            ),
        )
        return {
            "answer": validated_answer,
            "validated_citations": citations,
            "citation_mode": citation_mode,
            "cache_hit_tokens": cache_hit_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "ttft_ms": ttft_ms,
            "refusal_triggered": False,
        }

    async def graceful_refusal(
        self, state: RAGGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Emit deterministic bilingual refusal with zero citations when retries exhaust."""
        start = time.perf_counter()
        attempt = state.get("retry_count", 0)
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="GracefulRefusal",
                status="started",
                attempt=attempt,
            ),
        )
        refusal_text = build_graceful_refusal(state.get("detected_language", "mixed"))
        await _emit(config, WorkflowEvent(event_type="token", delta=refusal_text))
        await _emit(
            config,
            WorkflowEvent(event_type="citations", citations=[], citation_mode="none"),
        )
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="GracefulRefusal",
                status="completed",
                attempt=attempt,
                latency_ms=_elapsed_ms(start),
                detail="Bounded retries exhausted; emitted sovereign refusal",
            ),
        )
        return {
            "answer": refusal_text,
            "validated_citations": [],
            "citation_mode": "none",
            "refusal_triggered": True,
            "cache_hit_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "ttft_ms": _elapsed_ms(start),
        }

    def route_after_router(self, state: RAGGraphState) -> str:
        if state.get("route") == "direct":
            return "GroundedGenerator"
        # Attempt-0 fast-path: skip QueryRewriter on first try (bge-m3 + BM25 handles EN/BM)
        return "HybridRetriever"

    def route_after_grading(self, state: RAGGraphState) -> str:
        if state.get("relevant_parents"):
            return "GroundedGenerator"
        if state.get("refusal_triggered"):
            return "GracefulRefusal"
        return "QueryRewriter"
