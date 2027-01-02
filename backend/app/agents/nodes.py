"""Adaptive confidence-gated LangGraph nodes with history-aware routing and Auto fallback.

Key v3.1.1 capabilities:
- Node 1 (`QueryRouter`): `<5ms` deterministic EN/BM/mixed + 5-route history-aware router
  (`direct`, `explain_previous`, `retry_previous`, `followup_lookup`, `single_collection`,
  `multi_doc_compare`) plus Auto-Collection Routing when `requested_scope == "auto"`.
- `explain_previous`: skips fresh Qdrant search and passes the prior grounded answer + verified
  ParentChunks into a Two-Tier Grounding prompt (Workspace Document facts + Plain-Language meaning).
- `retry_previous`: resolves retry cues (`semula`, `try again`, `give me response`) back to the
  last substantive user question automatically.
- `followup_lookup`: runs one lightweight history-aware contextual query rewrite BEFORE Attempt-0
  retrieval so elliptical follow-ups (`What about Tier-2?`, `Kalau cuti sakit pula?`) become clean
  standalone queries.
- Adaptive Cross-Collection Fallback (`requested_scope == "auto"`): if Attempt 0 misses, Retry 1
  broadens to remaining unsearched collections in parallel before Retry 2 rewrites across all
  collections, strictly bounded at `max_retries=2`.
"""

import asyncio
import inspect
import math
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig

from app.agents.conversation_router import decide_conversation_action
from app.agents.evidence_registry import EvidenceRegistry
from app.agents.retrieval_query import expand_retrieval_query
from app.agents.routing.language import detect_language
from app.agents.state import (
    AttemptTraceRecord,
    GraderOutput,
    IntentRoute,
    RAGGraphState,
    RerankerCandidateTrace,
    RewriterOutput,
    WorkflowEvent,
)
from app.agents.validators import (
    StreamingCitationGuard,
    build_graceful_refusal,
    build_retrieved_reference_citations,
)
from app.providers.base import ChatMessage, LLMProvider
from app.providers.embeddings import EmbeddingProvider, RerankerProvider, ScoredParent
from app.providers.prompts import (
    build_explain_previous_messages,
    build_grounded_messages,
)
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
_RETRY_PHRASES = (
    "semula",
    "cuba lagi",
    "cuba semula",
    "ulang semula",
    "ulang lagi",
    "try again",
    "try it again",
    "redo",
    "retry",
    "jawab semula",
    "jawab lagi",
    "please respond",
    "please answer",
    "answer me",
    "give me response",
    "give me a response",
    "give me an answer",
)
_RETRY_EXACT = frozenset({"again", "again please", "ulang", "retry", "redo", "semula"})
_RETRY_REGEX = re.compile(r"\bgive me\b.{0,24}\b(response|answer|reply)\b")

_EXPLAIN_PREVIOUS_CUES = (
    "tak faham",
    "tidak faham",
    "kurang faham",
    "x faham",
    "xfaham",
    "dont understand",
    "don t understand",
    "do not understand",
    "cant understand",
    "can t understand",
    "confused",
    "pening",
    "explain simply",
    "simply explain",
    "explain it",
    "explain that",
    "explain this",
    "explain again",
    "explain further",
    "explain in simple",
    "explain in plain",
    "explain the previous",
    "explain previous",
    "explain earlier",
    "simple terms",
    "plain english",
    "plain language",
    "layman",
    "eli5",
    "lebih mudah",
    "secara mudah",
    "secara ringkas",
    "mudah faham",
    "jelaskan lagi",
    "terangkan lagi",
    "terangkan maksud",
    "huraikan lagi",
    "ringkaskan",
    "summarize that",
    "summarize it",
    "summary of that",
    "tldr",
    "tl dr",
    "what does it mean",
    "what does that mean",
    "what do they mean",
    "what do these mean",
    "what do those mean",
    "apa maksudnya",
    "maksudnya",
    "maksud dia",
    "maksud itu",
    "apa maksud itu",
    "give an example",
    "give me an example",
    "bagi contoh",
    "contohnya",
    "in bm",
    "in malay",
    "dalam bm",
    "dalam bahasa melayu",
    "in english",
    "dalam bahasa inggeris",
    "translate that",
    "translate it",
    "translate to",
    "translate the previous",
    "translate previous",
    "translate earlier",
    "terjemah",
    "terjemahkan",
)

_FOLLOWUP_STEMS = (
    "what about",
    "how about",
    "and what about",
    "what of",
    "and for ",
    "what if ",
    "kalau ",
    "bagaimana pula",
    "macam mana pula",
    "macam mana dengan",
    "berapa pula",
    "apa pula",
    "siapa pula",
    "bila pula",
    "dan untuk",
    "same for",
    "berapa limit dia",
    "berapa had dia",
)
_FOLLOWUP_TRAIL_WORDS = frozenset({"pula", "pulak"})
_ANAPHORIC_PRONOUN_RE = re.compile(r"\b(it|its|that|those|these|them|their|dia|tersebut)\b")
_DOMAIN_INDICATORS = (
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
    "stonith",
    "quorum",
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
        "aku",
        "anda",
        "awak",
        "kau",
        "kamu",
        "bantu",
        "fungsi",
        "tanya",
        "buat",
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
        "faham",
        "maksud",
        "maksudnya",
        "semula",
        "tolong",
        "ringkas",
        "ringkaskan",
        "mudah",
        "contoh",
        "contohnya",
        "bagi",
        "terangkan",
        "huraikan",
        "ulang",
        "cuba",
        "jawab",
        "pula",
        "pulak",
        "sakit",
        "nombor",
        "telefon",
        "bimbit",
        "terjemah",
        "terjemahkan",
        "lagi",
        "dia",
        "itu",
        "ini",
        "tersebut",
        "had",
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
        "summary",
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
        "does",
        "do",
        "mean",
        "means",
        "simply",
        "simple",
        "understand",
        "confused",
        "please",
        "again",
        "retry",
        "redo",
        "give",
        "me",
        "response",
        "answer",
        "about",
        "plain",
        "terms",
        "example",
        "translate",
        "mobile",
        "phone",
        "number",
        "personal",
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
        "limit",
        "limits",
        "sick",
        "annual",
        "recovery",
        "continuity",
        "company",
        "enterprise",
        "compliance",
        "require",
        "say",
        "our",
        "your",
        "its",
        "it",
        "they",
        "them",
        "their",
        "those",
        "these",
    }
)
_REFUSAL_MARKERS = (
    "do not contain sufficient",
    "do not contain verified",
    "found 0 verified matches",
    "0 verified matches",
    "cannot verify",
    "insufficient evidence",
    "tidak mengandungi bukti",
    "tidak mengandungi maklumat",
    "tiada bukti yang mencukupi",
    "menemui 0 padanan disahkan",
    "maaf, dokumen",
    "maaf, saya telah menyemak",
)


def friendly_collection_name(collection_id: str, raw_name: str = "") -> str:
    """Return a clean human-readable display name for seeded and custom collections."""
    if collection_id == "malaysian_enterprise_policy":
        return "HR & Enterprise Policies"
    if collection_id == "it_infra_sops":
        return "IT Infrastructure SOPs"
    return raw_name or collection_id


def detect_query_language(question: str) -> Literal["en", "ms", "mixed"]:
    """Fast deterministic EN / BM / BM-EN code-switching language classifier."""
    return detect_language(question)


def _looks_like_refusal(answer: str) -> bool:
    lowered = answer.strip().lower()
    if not lowered:
        return True
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def _normalize_for_intent(question: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", question.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def is_retry_cue(question: str) -> bool:
    """Return True if the user message is asking to retry/redo the previous failed turn."""
    cleaned = _normalize_for_intent(question)
    if not cleaned:
        return False
    # Never hijack explicit explain/transform-previous cues as retry
    if any(
        tok in cleaned
        for tok in ("jawapan tadi", "previous answer", "earlier answer", "terangkan semula")
    ):
        return False
    words = cleaned.split()
    if cleaned in _RETRY_EXACT:
        return True
    if len(words) <= 12 and not any(ind in cleaned for ind in _DOMAIN_INDICATORS):
        if any(phrase in cleaned for phrase in _RETRY_PHRASES):
            return True
        if _RETRY_REGEX.search(cleaned):
            return True
    return False


_STYLE_ONLY_EXPLAIN_CUES = frozenset(
    {
        "simple terms",
        "plain english",
        "plain language",
        "layman",
        "eli5",
        "lebih mudah",
        "secara mudah",
        "secara ringkas",
        "mudah faham",
        "in bm",
        "in malay",
        "dalam bm",
        "dalam bahasa melayu",
        "in english",
        "dalam bahasa inggeris",
    }
)
_EXPLAIN_PREV_ANAPHORA_RE = re.compile(
    r"\b(?:that|this|it|those|these|them|previous|earlier|above|last|answer|reply|"
    r"tadi|itu|ini|tersebut|jawapan|sebelumnya|maksudnya)\b",
    flags=re.IGNORECASE,
)


def is_explain_previous_cue(question: str) -> bool:
    """Return True iff the user asks to clarify/simplify/translate a PREVIOUS answer.

    Guards against B3 false positives such as `"Explain HTTP 429 in simple terms."`
    where `"in simple terms"` modifies a brand-new standalone subject rather than
    the previous turn.
    """
    cleaned = _normalize_for_intent(question)
    if not cleaned:
        return False
    if "terangkan semula jawapan tadi" in cleaned or "jawapan tadi" in cleaned:
        return True
    for cue in _EXPLAIN_PREVIOUS_CUES:
        if cue not in cleaned:
            continue
        if cue in _STYLE_ONLY_EXPLAIN_CUES:
            # Style-only cues require either an anaphoric marker ("that", "it", "tadi")
            # OR being the entire short utterance (e.g., "in BM please", "ringkaskan").
            if _EXPLAIN_PREV_ANAPHORA_RE.search(cleaned):
                return True
            if re.match(
                r"^(?:explain|terangkan|jelaskan|huraikan|define|describe)"
                r"\s+(?!(?:in|dalam|secara|lagi|semula|this|that|it|the\s+previous|previous|earlier)\b)\w+",
                cleaned,
            ):
                continue
            words = cleaned.split()
            if len(words) <= 5:
                return True
            continue
        return True
    words = cleaned.split()
    if "apa maksud" in cleaned and len(words) <= 5:
        if not any(ind in cleaned for ind in _DOMAIN_INDICATORS):
            return True
    return False


def is_greeting_only(question: str) -> bool:
    """Return True if the message is a standalone social greeting, identity, or help turn."""
    decision = decide_conversation_action(question)
    return decision.action in {"social", "identity", "product_help", "workspace_metadata"}


def classify_query_intent(
    question: str,
    *,
    chat_history: list[ChatMessage] | None = None,
    has_prior_grounded_answer: bool | None = None,
    prior_turn_failed_or_refused: bool = False,
) -> tuple[IntentRoute, Literal["en", "ms", "mixed"]]:
    """Deterministic `<1ms` history-aware router delegating to shared ConversationDecision."""
    decision = decide_conversation_action(
        question,
        chat_history=chat_history,
        has_prior_grounded_answer=has_prior_grounded_answer,
        prior_turn_failed_or_refused=prior_turn_failed_or_refused,
    )
    return decision.intent_route, decision.language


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
        exhausted_score_threshold: float = 0.08,
    ) -> None:
        self._sqlite = sqlite_repo
        self._vectors = vector_repo
        self._embedder = embedding_provider
        self._reranker = reranker_provider
        self._llm = llm_provider
        self._max_retries = max_retries
        self._tau_high = reranker_tau_high
        self._tau_low = reranker_tau_low
        self._exhausted_score_threshold = float(exhausted_score_threshold)
        self._turn_dense_cache: dict[str, list[float]] = {}
        self._turn_sparse_cache: dict[str, Any] = {}
        self._turn_rerank_cache: dict[tuple[str, tuple[str, ...]], list[ScoredParent]] = {}
        self._turn_best_score: float = 0.0
        self._turn_identifier_hit = False

    def reset_turn_caches(self) -> None:
        """Clear turn-scoped embedding/rerank caches at the start of a new workflow run."""
        self._turn_dense_cache.clear()
        self._turn_sparse_cache.clear()
        self._turn_rerank_cache.clear()
        self._turn_best_score = 0.0
        self._turn_identifier_hit = False

    async def _embed_queries_cached(
        self, queries: list[str]
    ) -> tuple[list[list[float]], list[Any]]:
        """Embed only uncached queries within the current turn and reuse cached vectors."""
        missing = [q for q in queries if q not in self._turn_dense_cache]
        if missing:
            new_dense, new_sparse = await asyncio.gather(
                self._embedder.embed_dense(missing),
                self._embedder.embed_sparse(missing),
            )
            for q, dv, sv in zip(missing, new_dense, new_sparse, strict=True):
                self._turn_dense_cache[q] = dv
                self._turn_sparse_cache[q] = sv
        return (
            [self._turn_dense_cache[q] for q in queries],
            [self._turn_sparse_cache[q] for q in queries],
        )

    async def _rerank_cached(
        self, query: str, candidates: list[Any], top_k: int
    ) -> list[ScoredParent]:
        """Deduplicate identical (query, candidate_batch) reranker calls within one turn."""
        if not candidates:
            return []
        cache_key = (
            query.strip().lower(),
            tuple(sorted(c.parent_id for c in candidates)),
        )
        cached = self._turn_rerank_cache.get(cache_key)
        if cached is not None:
            return list(cached[:top_k])
        scored = await self._reranker.rerank(query, candidates, top_k=len(candidates))
        self._turn_rerank_cache[cache_key] = list(scored)
        return list(scored[:top_k])

    async def query_router(self, state: RAGGraphState, config: RunnableConfig) -> dict[str, Any]:
        """Classify multi-turn intent & EN/BM/mixed language in <5ms + Auto-Route."""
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

        history = state.get("chat_history", [])
        prior_grounded_answer = state.get("prior_grounded_answer", "").strip()
        prior_grounded_parents = list(state.get("prior_grounded_parents", []))
        prior_substantive_q = state.get("prior_substantive_question", "").strip()
        prior_failed_or_refused = bool(state.get("prior_turn_failed_or_refused", False))

        has_prior_grounded = bool(prior_grounded_answer) or any(
            m.role == "assistant" and m.content.strip() and not _looks_like_refusal(m.content)
            for m in history
        )

        route, detected_lang = classify_query_intent(
            state["question"],
            chat_history=history,
            has_prior_grounded_answer=has_prior_grounded,
            prior_turn_failed_or_refused=prior_failed_or_refused,
        )
        if state.get("detected_language_override"):
            detected_lang = state["detected_language_override"]  # type: ignore[assignment]
        # Never downgrade an FTS5-verified retrieval query back to `direct` inside LangGraph.
        if route == "direct" and state.get("route") in {
            "single_collection",
            "multi_doc_compare",
            "followup_lookup",
            "retry_previous",
        }:
            pre_dec = decide_conversation_action(
                state["question"],
                chat_history=history,
                has_prior_grounded_answer=has_prior_grounded,
                prior_turn_failed_or_refused=prior_failed_or_refused,
            )
            if pre_dec.needs_workspace_probe:
                route = state["route"]

        effective_question = state["question"]
        if route == "retry_previous":
            if prior_substantive_q:
                effective_question = prior_substantive_q
            else:
                route = "single_collection"

        requested_scope = state.get("requested_scope") or state["collection_id"]
        routed_id = state.get("routed_collection_id") or state["collection_id"]
        routed_name = state.get("routed_collection_name") or state.get("collection_name") or ""
        routed_desc = state.get("collection_description", "")
        auto_routed = False

        if route == "explain_previous":
            if prior_grounded_parents:
                first_col = prior_grounded_parents[0].parent.collection_id
                routed_id = first_col
                routed_name = friendly_collection_name(first_col, routed_name)
            elif routed_id in {"auto", "all"}:
                routed_name = "Workspace Documents"
            else:
                routed_name = friendly_collection_name(routed_id, routed_name)

            explain_trace = AttemptTraceRecord(
                attempt=0,
                rewritten_queries=[state["question"]],
                collections_searched=(
                    [routed_id] if routed_id and routed_id not in {"auto", "all"} else []
                ),
                retrieved_count=len(prior_grounded_parents),
                reranker_candidates=[
                    RerankerCandidateTrace(
                        parent_id=item.parent.parent_id,
                        doc_id=item.parent.doc_id,
                        filename=item.parent.filename,
                        page=item.parent.page_number,
                        score=round(item.score, 4),
                        used=True,
                        breadcrumb=item.parent.breadcrumb,
                    )
                    for item in prior_grounded_parents
                ],
                grader_decision="reused_prior_grounding",
                grader_reason=(
                    f"Reused {len(prior_grounded_parents)} verified parent source(s) "
                    "from prior grounded turn"
                ),
                grader_bypassed=True,
            )

            detail = (
                f"route=explain_previous lang={detected_lang} "
                f"reused_sources={len(prior_grounded_parents)}"
            )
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
                        "effective_question": effective_question,
                        "requested_scope": requested_scope,
                        "routed_collection_id": routed_id,
                        "routed_collection_name": routed_name,
                        "auto_routed": False,
                        "reused_sources": len(prior_grounded_parents),
                    },
                ),
            )
            return {
                "route": route,
                "detected_language": detected_lang,
                "effective_question": effective_question,
                "requested_scope": requested_scope,
                "collection_id": routed_id,
                "routed_collection_id": routed_id,
                "routed_collection_name": routed_name,
                "collection_description": routed_desc,
                "active_search_collections": [],
                "searched_collections": (
                    [routed_id] if routed_id and routed_id not in {"auto", "all"} else []
                ),
                "searched_collection_names": [routed_name] if routed_name else [],
                "relevant_parents": prior_grounded_parents,
                "attempt_traces": [explain_trace],
                "rewritten_queries": [effective_question],
                "previous_queries": [effective_question],
            }

        if requested_scope in {"auto", "all"} or state["collection_id"] in {"auto", "all"}:
            collections = await self._sqlite.list_collections()
            if collections:
                chosen = await auto_select_collection(
                    question=effective_question,
                    collections=collections,
                    sqlite_repo=self._sqlite,
                    embedding_provider=self._embedder,
                )
                routed_id = chosen.id
                routed_name = friendly_collection_name(chosen.id, chosen.name)
                routed_desc = chosen.description
                auto_routed = True
        else:
            routed_name = friendly_collection_name(routed_id, routed_name)

        detail = f"route={route} lang={detected_lang}"
        if route == "retry_previous":
            detail += f" resolved='{effective_question[:48]}'"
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
                    "effective_question": effective_question,
                    "requested_scope": requested_scope,
                    "routed_collection_id": routed_id,
                    "routed_collection_name": routed_name,
                    "auto_routed": auto_routed,
                },
            ),
        )
        return {
            "route": route,
            "detected_language": detected_lang,
            "effective_question": effective_question,
            "requested_scope": requested_scope,
            "collection_id": routed_id,
            "routed_collection_id": routed_id,
            "routed_collection_name": routed_name,
            "collection_description": routed_desc,
            "active_search_collections": [routed_id] if routed_id else [],
            "rewritten_queries": [effective_question],
            "previous_queries": [effective_question],
        }

    async def query_rewriter(self, state: RAGGraphState, config: RunnableConfig) -> dict[str, Any]:
        """Contextualize elliptical follow-ups or expand bilingual/acronym retries."""
        start = time.perf_counter()
        attempt = state.get("retry_count", 0)
        is_contextual_followup = state.get("route") == "followup_lookup" and attempt == 0
        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="QueryRewriter",
                status="started",
                attempt=attempt,
            ),
        )

        base_question = state.get("effective_question") or state["question"]
        previous = state.get("previous_queries", [])

        if is_contextual_followup:
            history_tail = state.get("chat_history", [])[-4:]
            history_lines = [
                f"{'User' if m.role == 'user' else 'Assistant'}: {m.content[:260]}"
                for m in history_tail
            ]
            history_text = "\n".join(history_lines) or "(No prior turns)"
            messages = [
                ChatMessage(
                    role="system",
                    content=(
                        "Rewrite the user's context-dependent follow-up question into 1 clear, "
                        "self-contained standalone search query using the conversation history. "
                        "Preserve the user's language and any exact terms (e.g., Tier-2, RPO, RTO, "
                        "cuti sakit, OT).\n"
                        'Return compact JSON ONLY: {"queries": ["..."], "reasoning": ""}.'
                    ),
                ),
                ChatMessage(
                    role="user",
                    content=(
                        f"Recent Conversation:\n{history_text}\n\n"
                        f"Follow-up Question: {base_question}"
                    ),
                ),
            ]
        else:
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
                    content=f"Question: {base_question}{retry_hint}",
                ),
            ]

        rewritten = await self._llm.generate_structured(messages, RewriterOutput)
        queries = [q.strip() for q in rewritten.queries if q.strip()] or [base_question]
        updated_previous = list(dict.fromkeys([*previous, *queries]))

        updates: dict[str, Any] = {
            "rewritten_queries": queries,
            "previous_queries": updated_previous,
            "skip_rewriter_on_fallback": False,
        }

        if is_contextual_followup:
            standalone_q = queries[0]
            updates["effective_question"] = standalone_q
            if state.get("requested_scope") in {"auto", "all"}:
                collections = await self._sqlite.list_collections()
                if collections:
                    chosen = await auto_select_collection(
                        question=standalone_q,
                        collections=collections,
                        sqlite_repo=self._sqlite,
                        embedding_provider=self._embedder,
                    )
                    updates["collection_id"] = chosen.id
                    updates["routed_collection_id"] = chosen.id
                    updates["routed_collection_name"] = friendly_collection_name(
                        chosen.id, chosen.name
                    )
                    updates["collection_description"] = chosen.description
                    updates["active_search_collections"] = [chosen.id]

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
                    "contextual_followup": is_contextual_followup,
                },
            ),
        )
        return updates

    async def hybrid_retriever(
        self, state: RAGGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Run Dense+Sparse Qdrant RRF scoped to active collection(s) and hydrate ParentChunks."""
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
        effective_q = state.get("effective_question") or state["question"]
        raw_queries = state.get("rewritten_queries") or [effective_q]
        expanded_queries: list[str] = []
        for q_item in raw_queries:
            if q_item not in expanded_queries:
                expanded_queries.append(q_item)
            exp = expand_retrieval_query(q_item)
            if exp != q_item and exp not in expanded_queries:
                expanded_queries.append(exp)
        queries = expanded_queries
        target_collections = list(
            dict.fromkeys(
                c for c in (state.get("active_search_collections") or [state["collection_id"]]) if c
            )
        )

        dense_vecs, sparse_vecs = await self._embed_queries_cached(queries)

        async def _search_one_collection(col_id: str) -> list[Any]:
            col_hits: list[Any] = []
            for dense_vec, sparse_vec in zip(dense_vecs, sparse_vecs, strict=True):
                hits = await self._vectors.hybrid_search(
                    collection_id=col_id,
                    dense_vector=dense_vec,
                    sparse_vector=sparse_vec,
                    top_k=12,
                    language=state.get("language_filter"),
                    doc_type=state.get("doc_type_filter"),
                )
                col_hits.extend(hits)
            return col_hits

        if len(target_collections) > 1:
            grouped_hits = await asyncio.gather(
                *(_search_one_collection(cid) for cid in target_collections)
            )
            all_hits = [hit for batch in grouped_hits for hit in batch]
        else:
            all_hits = await _search_one_collection(target_collections[0])

        parent_ids: list[str] = []
        for hit in all_hits:
            if hit.parent_id not in parent_ids:
                parent_ids.append(hit.parent_id)
        for gp_id in state.get("graph_parent_ids") or []:
            if gp_id not in parent_ids:
                parent_ids.append(gp_id)

        hydrated_parents = await self._sqlite.get_parent_chunks_by_ids(parent_ids)

        searched_ids = list(
            dict.fromkeys([*state.get("searched_collections", []), *target_collections])
        )
        col_name_lookup: dict[str, str] = {}
        try:
            for col in await self._sqlite.list_collections():
                col_name_lookup[col.id] = friendly_collection_name(col.id, col.name)
        except Exception:
            pass
        searched_names = [
            col_name_lookup.get(
                cid,
                friendly_collection_name(
                    cid,
                    state.get("routed_collection_name", "")
                    if cid == state.get("routed_collection_id")
                    else "",
                ),
            )
            for cid in searched_ids
        ]

        await _emit(
            config,
            WorkflowEvent(
                event_type="node_status",
                node="HybridRetriever",
                status="completed",
                attempt=attempt,
                latency_ms=_elapsed_ms(start),
                detail=(
                    f"{len(all_hits)} child hits -> {len(hydrated_parents)} unique parents "
                    f"across {', '.join(target_collections)}"
                ),
                metadata={
                    "collection_id": target_collections[0],
                    "collections_searched": target_collections,
                    "searched_collections": searched_ids,
                    "searched_collection_names": searched_names,
                    "fallback_applied": bool(state.get("fallback_applied", False)),
                    "queries": queries,
                    "child_hits": len(all_hits),
                    "unique_parents": len(hydrated_parents),
                },
            ),
        )
        return {
            "candidate_parents": hydrated_parents,
            "searched_collections": searched_ids,
            "searched_collection_names": searched_names,
            "skip_rewriter_on_fallback": False,
        }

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
        ranking_query = state.get("effective_question") or state["question"]
        reranked = await self._rerank_cached(ranking_query, candidates, top_k=5)
        top_score = round(reranked[0].score, 4) if reranked else 0.0
        if top_score > self._turn_best_score:
            self._turn_best_score = top_score

        # An exact equipment code can survive a language mismatch. Permit the
        # normal bounded rewrite, without treating the identifier as evidence.
        if candidates and top_score < self._exhausted_score_threshold:
            tokens = re.findall(r"\b[\w-]+\b", ranking_query.casefold())
            identifiers = {
                t for t in tokens if any(c.isalpha() for c in t) and any(c.isdigit() for c in t)
            }
            if identifiers and any(
                identifiers.intersection(re.findall(r"\b[\w-]+\b", p.content.casefold()))
                for p in candidates
            ):
                self._turn_identifier_hit = True

        # Always score a genuinely distinct rewrite once it has been generated.
        rewrites = state.get("rewritten_queries") or []
        should_expand_rerank = (
            bool(candidates)
            and top_score < self._tau_high
            and (
                top_score >= self._exhausted_score_threshold
                or attempt == 0
                or any(q.strip() and q.strip() != ranking_query for q in rewrites)
            )
        )
        if should_expand_rerank:
            extra_queries: list[str] = []
            expanded_rank = expand_retrieval_query(ranking_query)
            if expanded_rank != ranking_query:
                extra_queries.append(expanded_rank)
            for rw_q in state.get("rewritten_queries") or []:
                cleaned_rw = rw_q.strip()
                if cleaned_rw and cleaned_rw != ranking_query and cleaned_rw not in extra_queries:
                    extra_queries.append(cleaned_rw)
                    break
            if extra_queries:
                best_by_parent: dict[str, ScoredParent] = {
                    item.parent.parent_id: item for item in reranked
                }
                for sq in extra_queries:
                    scored_batch = await self._rerank_cached(
                        sq, candidates, top_k=len(candidates)
                    )
                    for item in scored_batch:
                        pid = item.parent.parent_id
                        prev = best_by_parent.get(pid)
                        if prev is None or item.score > prev.score:
                            best_by_parent[pid] = item
                reranked = sorted(best_by_parent.values(), key=lambda x: x.score, reverse=True)[:5]
                top_score = round(reranked[0].score, 4) if reranked else 0.0
                if top_score > self._turn_best_score:
                    self._turn_best_score = top_score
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

    async def _plan_auto_fallback_retry(self, state: RAGGraphState) -> tuple[list[str], bool, bool]:
        """Compute next target collections for bounded CRAG retries in `auto` mode."""
        current_targets = list(state.get("active_search_collections") or [state["collection_id"]])
        fallback_applied = bool(state.get("fallback_applied", False))
        if state.get("requested_scope") not in {"auto", "all"}:
            return current_targets, fallback_applied, False

        all_cols = await self._sqlite.list_collections()
        already_searched = set(state.get("searched_collections", []))
        remaining = [c.id for c in all_cols if c.id not in already_searched]
        if remaining:
            # Retry 1: immediately broaden to all unsearched collections using the clean query
            return remaining, True, True
        if len(all_cols) > 1:
            # Retry 2: rewrite query and search across ALL collections together before refusing
            return [c.id for c in all_cols], True, False
        return current_targets, fallback_applied, False

    async def _resolve_winning_collection_updates(
        self, state: RAGGraphState, selected: list[Any]
    ) -> dict[str, Any]:
        """Update routed_collection metadata if cross-collection fallback won on another tenant."""
        if not selected:
            return {}
        winning_col_id = selected[0].parent.collection_id
        if not winning_col_id or winning_col_id == state.get("routed_collection_id"):
            return {}
        try:
            col = await self._sqlite.get_collection(winning_col_id)
            return {
                "collection_id": col.id,
                "routed_collection_id": col.id,
                "routed_collection_name": friendly_collection_name(col.id, col.name),
                "collection_description": col.description,
            }
        except Exception:
            return {
                "collection_id": winning_col_id,
                "routed_collection_id": winning_col_id,
                "routed_collection_name": friendly_collection_name(winning_col_id),
            }

    async def relevance_grader(
        self, state: RAGGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Cross-Encoder confidence-gated evidence check with bounded Auto fallback."""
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
        effective_q = state.get("effective_question") or state["question"]
        active_queries = list(state.get("rewritten_queries") or [effective_q])
        retrieved_count = len(state.get("candidate_parents", []))
        attempt_collections = list(
            state.get("active_search_collections") or [state["collection_id"]]
        )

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
                collections_searched=attempt_collections,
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
            next_cols, fb_applied, skip_rewriter = (
                await self._plan_auto_fallback_retry(state)
                if will_retry
                else (attempt_collections, bool(state.get("fallback_applied", False)), False)
            )
            reason = (
                f"0 candidates in {', '.join(attempt_collections)}; "
                f"broadening to {', '.join(next_cols)}"
                if will_retry and fb_applied and next_cols != attempt_collections
                else "0 candidates retrieved"
            )
            record = _build_attempt_record(
                selected_ids=set(),
                decision="reject_empty",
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
                        "decision": "reject_empty",
                        "bypassed": True,
                        "fallback_applied": fb_applied,
                        "next_collections": next_cols if will_retry else [],
                        "attempt_trace": record.model_dump(),
                    },
                ),
            )
            return {
                "relevant_parents": [],
                "retry_count": next_retry,
                "refusal_triggered": not will_retry,
                "active_search_collections": next_cols,
                "fallback_applied": fb_applied,
                "skip_rewriter_on_fallback": skip_rewriter,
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
            winning_updates = await self._resolve_winning_collection_updates(state, selected)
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
                        "fallback_applied": bool(state.get("fallback_applied", False)),
                        "attempt_trace": record.model_dump(),
                    },
                ),
            )
            return {
                **winning_updates,
                "relevant_parents": selected,
                "refusal_triggered": False,
                "skip_rewriter_on_fallback": False,
                "attempt_traces": [*prior_traces, record],
            }

        # Fast-Path B: Very low reranker confidence -> reject without LLM call & retry/fallback
        if top_score < self._tau_low:
            will_retry = attempt < self._max_retries
            next_cols, fb_applied, skip_rewriter = (
                await self._plan_auto_fallback_retry(state)
                if will_retry
                else (attempt_collections, bool(state.get("fallback_applied", False)), False)
            )
            # Early stop when ALL authorized collections have already been searched with
            # demonstrably exhausted scores (< configured threshold), preventing redundant
            # full-workspace re-retrieval on unsupported topics while preserving borderline
            # cross-lingual / technical rewrite recovery (>= threshold).
            if (
                will_retry
                and not skip_rewriter
                and state.get("requested_scope") in {"auto", "all"}
                and not self._turn_identifier_hit
                and self._turn_best_score < self._exhausted_score_threshold
            ):
                all_cols = await self._sqlite.list_collections()
                searched_set = set(state.get("searched_collections", []))
                if all_cols and all(c.id in searched_set for c in all_cols):
                    will_retry = False

            next_retry = attempt + 1 if will_retry else attempt
            reason = f"Low confidence gate reject (top_score={top_score:.3f} < {self._tau_low:.2f})"
            if will_retry and fb_applied and next_cols != attempt_collections:
                reason += f"; fallback -> {', '.join(next_cols)}"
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
                        "fallback_applied": fb_applied,
                        "next_collections": next_cols if will_retry else [],
                        "attempt_trace": record.model_dump(),
                    },
                ),
            )
            return {
                "relevant_parents": [],
                "retry_count": next_retry,
                "refusal_triggered": not will_retry,
                "active_search_collections": next_cols,
                "fallback_applied": fb_applied,
                "skip_rewriter_on_fallback": skip_rewriter,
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
                    "Return compact JSON ONLY (keep reason <= 12 words): "
                    '{"is_sufficient": bool, "approved_parent_ids": ["..."], "reason": "..."}.'
                ),
            ),
            ChatMessage(
                role="user",
                content=f"Question: {effective_q}\n\nCandidates:\n{evidence_preview}",
            ),
        ]
        verdict = await self._llm.generate_structured(messages, GraderOutput)

        if verdict.is_sufficient:
            approved_set = set(verdict.approved_parent_ids)
            selected = [item for item in reranked if item.parent.parent_id in approved_set]
            if not selected:
                selected = reranked[:3]
            selected_ids = {item.parent.parent_id for item in selected}
            winning_updates = await self._resolve_winning_collection_updates(state, selected)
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
                        "fallback_applied": bool(state.get("fallback_applied", False)),
                        "attempt_trace": record.model_dump(),
                    },
                ),
            )
            return {
                **winning_updates,
                "relevant_parents": selected,
                "refusal_triggered": False,
                "skip_rewriter_on_fallback": False,
                "attempt_traces": [*prior_traces, record],
            }

        will_retry = attempt < self._max_retries
        next_retry = attempt + 1 if will_retry else attempt
        next_cols, fb_applied, skip_rewriter = (
            await self._plan_auto_fallback_retry(state)
            if will_retry
            else (attempt_collections, bool(state.get("fallback_applied", False)), False)
        )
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
                    "fallback_applied": fb_applied,
                    "next_collections": next_cols if will_retry else [],
                    "attempt_trace": record.model_dump(),
                },
            ),
        )
        return {
            "relevant_parents": [],
            "retry_count": next_retry,
            "refusal_triggered": not will_retry,
            "active_search_collections": next_cols,
            "fallback_applied": fb_applied,
            "skip_rewriter_on_fallback": skip_rewriter,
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
        route = state.get("route", "single_collection")
        is_direct = route == "direct"
        is_explain_prev = route == "explain_previous"
        turn_snapshot = (
            EvidenceRegistry.from_allowed_parents(relevant_scored, prefix="", preserve_order=True)
            if (not is_direct and relevant_scored)
            else None
        )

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
        elif is_explain_prev:
            prior_ans = state.get("prior_grounded_answer", "").strip()
            if not prior_ans:
                for msg in reversed(state.get("chat_history", [])):
                    if msg.role == "assistant" and not _looks_like_refusal(msg.content):
                        prior_ans = msg.content
                        break
            messages = build_explain_previous_messages(
                prior_answer=prior_ans,
                parents=[item.parent for item in relevant_scored],
                question=state["question"],
                detected_language=state.get("detected_language", "mixed"),
                inference_mode=state.get("inference_mode", "CLOUD_API"),
                evidence_snapshot=turn_snapshot,
            )
        else:
            generation_question = state.get("effective_question") or state["question"]
            messages = build_grounded_messages(
                collection_id=state["collection_id"],
                collection_description=state.get("collection_description", ""),
                history=state.get("chat_history", []),
                parents=[item.parent for item in relevant_scored],
                question=generation_question,
                inference_mode=state.get("inference_mode", "CLOUD_API"),
                evidence_snapshot=turn_snapshot,
            )

        guard = (
            StreamingCitationGuard(relevant_scored, evidence_snapshot=turn_snapshot)
            if (not is_direct and relevant_scored)
            else None
        )
        emitted_parts: list[str] = []
        cache_hit_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0
        ttft_ms = 0
        truncated = False
        req_rmode = state.get("reasoning_mode", "disabled")
        req_reffort = state.get("reasoning_effort", "none")
        req_max_tokens = int(state.get("max_output_tokens", 768) or 768)

        social_intro = state.get("social_intro", "")
        if social_intro:
            ttft_ms = _elapsed_ms(start)
            emitted_parts.append(social_intro)
            await _emit(config, WorkflowEvent(event_type="token", delta=social_intro))

        try:
            sig = inspect.signature(self._llm.stream_answer)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            params = {}
            has_var_kw = False
        gen_kwargs: dict[str, Any] = {}
        if has_var_kw or "reasoning_mode" in params:
            gen_kwargs["reasoning_mode"] = req_rmode
        if has_var_kw or "reasoning_effort" in params:
            gen_kwargs["reasoning_effort"] = req_reffort
        if has_var_kw or "max_output_tokens" in params:
            gen_kwargs["max_output_tokens"] = req_max_tokens

        async for chunk in self._llm.stream_answer(messages, **gen_kwargs):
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
                if getattr(chunk, "truncated", False):
                    truncated = True

        if guard is not None:
            tail = guard.flush()
            if tail:
                if ttft_ms == 0:
                    ttft_ms = _elapsed_ms(start)
                emitted_parts.append(tail)
                await _emit(config, WorkflowEvent(event_type="token", delta=tail))

        unsupported = (
            guard is not None and not "".join(emitted_parts).removeprefix(social_intro).strip()
        )
        if unsupported:
            refusal = build_graceful_refusal(
                state.get("detected_language", "mixed"),
                can_upload_documents=state.get("can_upload_documents", False),
            )
            emitted_parts.append(refusal)
            await _emit(config, WorkflowEvent(event_type="token", delta=refusal))

        if truncated and not unsupported:
            trunc_note = (
                "\n\n*(Note: This response reached the configured output token limit "
                "and may be incomplete. Ask a narrower follow-up if needed.)*"
            )
            emitted_parts.append(trunc_note)
            await _emit(config, WorkflowEvent(event_type="token", delta=trunc_note))

        raw_answer = "".join(emitted_parts)
        # The guard checked the model stream before emission. Never reinterpret
        # greetings, truncation notices or system refusals as model claims.
        validated_answer = raw_answer.strip()
        citations = guard.citations if guard is not None else []

        citation_mode: Literal["inline", "retrieved_reference", "none"] = "none"
        if citations:
            citation_mode = "inline"
        elif not is_direct and relevant_scored and not _looks_like_refusal(validated_answer):
            citations = build_retrieved_reference_citations(
                relevant_scored, answer=raw_answer.removeprefix(social_intro)
            )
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
                    "route": route,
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
            "refusal_triggered": unsupported,
            "provider_call_count": int(state.get("provider_call_count", 0) or 0) + 1,
            "truncated": truncated,
        }

    async def graceful_refusal(
        self, state: RAGGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Emit deterministic bilingual refusal with honest scope and zero citations."""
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
        checked_names = list(state.get("searched_collection_names", []))
        if not checked_names and state.get("routed_collection_name"):
            checked_names = [state["routed_collection_name"]]
        detected_lang = state.get("detected_language", "mixed")
        can_upload = bool(state.get("can_upload_documents", True))
        attempt_traces = list(state.get("attempt_traces", []))
        had_candidates = any(tr.retrieved_count > 0 for tr in attempt_traces)
        refusal_reason = "low_confidence" if had_candidates else "no_evidence"
        if not had_candidates:
            try:
                searched_ids = list(state.get("searched_collections", [])) or [
                    state.get("collection_id", "")
                ]
                all_cols = await self._sqlite.list_collections()
                counts = {c.id: c.document_count for c in all_cols}
                if searched_ids and all(counts.get(cid, 0) == 0 for cid in searched_ids if cid):
                    refusal_reason = "empty_collection"
            except Exception:
                pass

        refusal_text = build_graceful_refusal(
            detected_lang,
            requested_scope=state.get("requested_scope", ""),
            searched_collection_names=checked_names,
            can_upload_documents=can_upload,
            refusal_reason=refusal_reason,
        )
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
                detail=f"Bounded retries exhausted; emitted sovereign refusal ({refusal_reason})",
                metadata={
                    "detected_language": detected_lang,
                    "refusal_reason": refusal_reason,
                    "searched_collections": list(state.get("searched_collections", [])),
                    "searched_collection_names": checked_names,
                },
            ),
        )
        return {
            "answer": refusal_text,
            "validated_citations": [],
            "citation_mode": "none",
            "refusal_triggered": True,
            "refusal_reason": refusal_reason,
            "cache_hit_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "ttft_ms": _elapsed_ms(start),
        }

    def route_after_router(self, state: RAGGraphState) -> str:
        route = state.get("route", "single_collection")
        if route in {"direct", "explain_previous"}:
            return "GroundedGenerator"
        if route == "followup_lookup":
            return "QueryRewriter"
        # Attempt-0 fast-path: skip QueryRewriter on first try (bge-m3 + BM25 handles EN/BM)
        return "HybridRetriever"

    def route_after_grading(self, state: RAGGraphState) -> str:
        if state.get("relevant_parents"):
            return "GroundedGenerator"
        if state.get("refusal_triggered"):
            return "GracefulRefusal"
        if state.get("skip_rewriter_on_fallback"):
            return "HybridRetriever"
        return "QueryRewriter"
