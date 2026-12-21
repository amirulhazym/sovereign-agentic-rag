"""Shared deterministic conversational decision layer for Fast RAG and Agentic Tools.

Runs before expensive embeddings, vector search, reranking, or paid LLM calls so social
greetings, identity/product help, authorized workspace metadata queries, ambiguous references,
and clearly out-of-scope world queries are handled consistently across both modes without
fabricating evidence or burning owner-funded cloud tokens.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agents.state import IntentRoute
from app.providers.base import ChatMessage

ConversationAction = Literal[
    "social",
    "identity",
    "product_help",
    "workspace_metadata",
    "mixed",
    "retrieve",
    "followup",
    "explain_previous",
    "retry_previous",
    "clarify",
    "out_of_scope",
]

HelpTopic = Literal[
    "none",
    "general",
    "upload",
    "local_availability",
    "byok_privacy",
]


class AccessibleCollectionSummary(BaseModel):
    """Safe public metadata for one accessible collection."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    document_count: int = 0


class AccessibleDocumentSummary(BaseModel):
    """Safe authorized document metadata returned for workspace discovery queries."""

    model_config = ConfigDict(frozen=True)

    collection_id: str
    collection_name: str
    filename: str
    doc_type: str = "md"
    language: str = "mixed"


class RuntimeCapabilities(BaseModel):
    """Server-derived safe capability view (never exposes secrets or internal endpoints)."""

    model_config = ConfigDict(frozen=True)

    app_version: str
    public_demo_mode: bool
    public_demo_readonly_kb: bool
    can_upload_documents: bool
    can_manage_kb: bool
    studio_requires_auth: bool
    studio_authorized: bool
    server_local_configured: bool
    server_cloud_configured: bool
    default_inference_mode: str
    supported_languages: list[str] = Field(default_factory=lambda: ["en", "ms", "mixed"])
    byok_allowed_hosts_enforced: bool = False
    accessible_collections: list[AccessibleCollectionSummary] = Field(default_factory=list)


class ConversationDecision(BaseModel):
    """Typed pre-retrieval decision shared by Fast RAG and Agentic Tools."""

    model_config = ConfigDict(frozen=True)

    action: ConversationAction
    intent_route: IntentRoute
    language: Literal["en", "ms", "mixed"]
    factual_subquery: str
    scope: str
    needs_evidence: bool
    reason_code: str
    greeting_prefix_stripped: bool = False
    social_intro_needed: bool = False
    help_topic: HelpTopic = "none"


# Whole-word standalone greeting wrapper at the start of an utterance.
_LEADING_GREETING_RE = re.compile(
    r"^(?:"
    r"assalamualaikum|assalamu\s*alaikum|salam\s+sejahtera|salam|"
    r"good\s+(?:morning|afternoon|evening)|"
    r"selamat\s+(?:pagi|tengah\s+hari|petang|malam)|"
    r"hi+|hello+|hey+|hai+|helo+|yo+"
    r")"
    r"(?:\s+(?:there|everyone|team|bot|assistant|ai|rara|friend|bro|sis|awak|anda))?"
    r"(?:[\s,!.:;\-]+|$)",
    flags=re.IGNORECASE,
)

_PURE_SOCIAL_RE = re.compile(
    r"^(?:"
    r"thanks?(?:\s+(?:a\s+lot|so\s+much|very\s+much|bot|assistant|again))?|"
    r"thank\s+you(?:\s+(?:so\s+much|very\s+much|bot|assistant|again))?|"
    r"terima\s+kasih(?:\s+(?:banyak(?:\s+banyak)?|ya|awak|anda))?|"
    r"tq(?:vm)?|ty|ok(?:ay)?(?:\s+thanks?)?|got\s+it|understood|faham|"
    r"apa\s+khabar(?:\s+(?:awak|anda|hari\s+ini))?|"
    r"how\s+are\s+you(?:\s+(?:doing|today))?|"
    r"bye|goodbye|see\s+you|selamat\s+tinggal|jumpa\s+lagi|"
    r"nice\s+to\s+meet\s+you|gembira\s+berkenalan"
    r")$",
    flags=re.IGNORECASE,
)

_IDENTITY_RE = re.compile(
    r"\b(?:"
    r"who\s+are\s+you|what\s+are\s+you|tell\s+me\s+about\s+(?:you|yourself)|"
    r"introduce\s+yourself|about\s+yourself|"
    r"siapa\s+(?:anda|awak|kamu)|apa\s+(?:anda|awak)|"
    r"ceritakan\s+tentang\s+(?:anda|awak|diri)|kenalkan\s+diri"
    r")\b",
    flags=re.IGNORECASE,
)

_PRODUCT_HELP_GENERAL_RE = re.compile(
    r"^(?:"
    r"(?:please\s+|tolong\s+)?"
    r"(?:can\s+you\s+tell\s+me\s+|could\s+you\s+tell\s+me\s+|tell\s+me\s+)?"
    r"(?:"
    r"what\s+can\s+you\s+(?:help(?:\s+(?:me|us))?\s+with|do(?:\s+(?:for\s+me|for\s+us))?|assist(?:\s+(?:me|us))?\s+with|support)|"
    r"what\s+(?:are\s+you|re\s+you|you\s+(?:re|are))\s+(?:able\s+to\s+do|capable\s+of)|"
    r"how\s+can\s+you\s+(?:help(?:\s+(?:me|us))?|assist(?:\s+(?:me|us))?|work)|"
    r"how\s+do\s+you\s+work|"
    r"what\s+(?:do|can)\s+you\s+(?:do|support)|"
    r"what\s+(?:can|could|may|should)\s+i\s+ask(?:\s+you)?|"
    r"what\s+(?:kind|kinds|type|types|sort|sorts)\s+of\s+questions?\s+(?:can|could|may)\s+i\s+ask(?:\s+you)?|"
    r"(?:can|could)\s+you\s+(?:help|assist)(?:\s+(?:me|us))?|"
    r"(?:what\s+(?:are|is)\s+|(?:tell\s+me\s+)?about\s+|describe\s+|explain\s+|share\s+|list\s+)?your\s+(?:[a-z]+\s+){0,2}(?:capabilit(?:y|ies)|features?|functions?|abilities|skills|scope|limitations)|"
    r"what\s+you\s+can\s+do|"
    r"apa(?:kah)?\s+(?:yang\s+)?(?:anda|awak|kamu|kau)\s+boleh\s+(?:bantu|buat|tolong)|"
    r"(?:anda|awak|kamu|kau)\s+boleh\s+(?:bantu|buat|tolong)(?:\s+(?:saya|aku|kami))?\s+apa|"
    r"apa(?:kah)?\s+(?:yang\s+)?boleh\s+(?:saya|aku|kami)\s+tanya|"
    r"boleh(?:kah)?\s+(?:bantu|tolong)(?:\s+(?:saya|aku|kami))?|"
    r"apa(?:kah)?\s+(?:fungsi|keupayaan|kelebihan|ciri(?:\s+ciri)?)(?:\s+(?:anda|awak|kamu|kau))?|"
    r"(?:boleh\s+)?(?:explain|terangkan|jelaskan|ceritakan)\s+(?:apa(?:\s+yang)?\s+)?(?:anda|awak|kamu|kau)\s+boleh\s+(?:bantu|buat|tolong)(?:\s+apa)?|"
    r"macam\s+mana\s+(?:nak|cara)\s+guna|"
    r"bagaimana\s+(?:anda|awak|kamu|kau)\s+berfungsi|"
    r"boleh\s+tolong\s+apa|"
    r"help|bantuan|tolong"
    r")"
    r"(?:\s+(?:please|here|today|right\s+now|tolong|sila|ya|di\s+sini|hari\s+ini))?"
    r")$",
    flags=re.IGNORECASE,
)

_UPLOAD_HELP_RE = re.compile(
    r"\b(?:"
    r"(?:can|may|could|how\s+(?:do|can))\s+i\s+upload|"
    r"upload\s+(?:a\s+)?(?:file|files|doc|docs|document|documents|pdf)|"
    r"add\s+(?:my\s+own\s+)?(?:file|files|document|documents)|"
    r"boleh(?:kah)?\s+(?:saya\s+)?(?:muat\s+naik|upload)|"
    r"cara\s+(?:muat\s+naik|upload)"
    r")\b",
    flags=re.IGNORECASE,
)

_LOCAL_AVAIL_HELP_RE = re.compile(
    r"\b(?:"
    r"(?:are\s+you|is\s+this|do\s+you)\s+(?:running|using|host(?:ing)?)\s+(?:qwen|ollama|local)|"
    r"(?:is|can\s+i\s+use)\s+(?:qwen|ollama|private\s+local)(?:\s+(?:here|available|enabled))?|"
    r"guna\s+(?:qwen|ollama|private\s+local)|"
    r"ada\s+(?:qwen|ollama|mod\s+lokal)"
    r")\b",
    flags=re.IGNORECASE,
)

_BYOK_HELP_RE = re.compile(
    r"\b(?:"
    r"(?:can\s+i|how\s+(?:do|can)\s+i)\s+use\s+my\s+own\s+(?:api\s+)?key|"
    r"how\s+does\s+byok\s+work|is\s+my\s+(?:api\s+)?key\s+(?:stored|saved)|"
    r"guna\s+(?:api\s+)?key\s+sendiri"
    r")\b",
    flags=re.IGNORECASE,
)

_WORKSPACE_METADATA_RE = re.compile(
    r"\b(?:"
    r"what\s+(?:documents?|docs|files?|policies|collections?|knowledge\s+base)\s+"
    r"(?:are\s+available|do\s+you\s+have|are\s+loaded|are\s+indexed|can\s+i\s+ask\s+about)|"
    r"list\s+(?:all\s+)?(?:the\s+)?(?:available\s+)?(?:documents?|docs|files?|collections?)|"
    r"show\s+(?:me\s+)?(?:the\s+)?(?:available\s+)?(?:documents?|docs|files?|collections?)|"
    r"senarai(?:kan)?\s+(?:dokumen|fail|koleksi)|"
    r"apa\s+(?:dokumen|fail|koleksi)\s+yang\s+(?:ada|tersedia)"
    r")\b",
    flags=re.IGNORECASE,
)

_OUT_OF_SCOPE_WORLD_RE = re.compile(
    r"\b(?:"
    r"weather(?:\s+(?:today|tomorrow|now|in))?|cuaca(?:\s+(?:hari\s+ini|esok|sekarang))?|"
    r"temperature\s+outside|suhu\s+luar|"
    r"stock\s+price|harga\s+saham|bitcoin\s+price|crypto\s+price|"
    r"exchange\s+rate|kadar\s+tukaran|"
    r"latest\s+news|berita\s+terkini|"
    r"who\s+won\s+the\s+(?:match|game|world\s+cup|election)|"
    r"football\s+score|keputusan\s+bola|"
    r"what\s+time\s+is\s+it|pukul\s+berapa\s+sekarang|"
    r"recipe\s+for|resepi\s+"
    r")\b",
    flags=re.IGNORECASE,
)

_AMBIGUOUS_CLAIM_RE = re.compile(
    r"^(?:"
    r"how\s+much\s+can\s+i\s+claim|"
    r"what\s+can\s+i\s+claim|"
    r"berapa\s+(?:saya\s+)?boleh\s+(?:claim|tuntut)|"
    r"apa\s+(?:yang\s+)?(?:saya\s+)?boleh\s+(?:claim|tuntut)"
    r")$",
    flags=re.IGNORECASE,
)

# Whole-word factual domain terms used to detect mixed social+factual clauses cleanly.
_FACTUAL_DOMAIN_WORD_RE = re.compile(
    r"\b(?:"
    r"ot|overtime|dr|disaster|recovery|rpo|rto|failover|nvme|raid|dwpd|firmware|smart|quorum|stonith|etcd|"
    r"pdpa|nric|mykad|breach|kebocoran|commissioner|seksyen|klausa|"
    r"hr|infrastructure|policy|polisi|dasar|sop|runbook|tier|workload|workloads|"
    r"leave|cuti|annual|medical|sick|sakit|hospitalisasi|replacement|"
    r"holiday|kelepasan|umum|rate|kadar|salary|gaji|allowance|elaun|"
    r"claim|tuntut|tuntutan|travel|outstation|mileage|perbatuan|hotel|subsistence|parking|"
    r"calculate|kira|payroll|invoice|contract|budget|sales|revenue|spreadsheet|csv|xlsx|"
    r"compliance|security|server|database|incident|outage|sla|kpi|"
    r"benefits?|insurance|perubatan|resign|termination|probation|notice|parental|maternity|paternity|bonus|"
    r"wfh|hybrid|hibrid|socso|perkeso|epf|kwsp|retention|backup|tempoh|receipt|resit|"
    r"err_nvme_0x04|err_nvme_0x12|err_fan_0x09|fan|thermal|chassis|temperature|suhu|rebuild"
    r")\b",
    flags=re.IGNORECASE,
)

# Mixed clause separator when an utterance pivots from identity/help to a factual question
_MIXED_SPLIT_RE = re.compile(
    r"\b(?:and|dan|also|juga|plus|serta|but|tapi)\b\s*"
    r"(?=(?:what|how|when|where|which|who|why|can|does|do|is|are|berapa|apa|apakah|"
    r"bagaimana|macam\s+mana|boleh|bila|kenapa|nyatakan|jelaskan|terangkan)\b)",
    flags=re.IGNORECASE,
)


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def strip_greeting_wrapper(question: str) -> tuple[str, bool]:
    """Strip standalone leading greeting wrapper(s) while preserving the factual remainder."""
    current = question.strip()
    stripped_any = False
    for _ in range(3):
        match = _LEADING_GREETING_RE.match(current)
        if not match:
            break
        remainder = current[match.end() :].strip()
        stripped_any = True
        current = remainder
        if not current:
            break
    return current, stripped_any


def _extract_mixed_factual_clause(text: str) -> str | None:
    """If an identity/help message also contains a factual question clause, extract it."""
    if not _FACTUAL_DOMAIN_WORD_RE.search(text):
        return None
    # Split on explicit sentence / question boundary first
    parts = [p.strip() for p in re.split(r"[?.!;\n]+", text) if p.strip()]
    if len(parts) >= 2:
        factual_parts = [p for p in parts if _FACTUAL_DOMAIN_WORD_RE.search(p)]
        if factual_parts:
            return " ".join(factual_parts)
    # Split on conjunction before interrogative (e.g., "who are you and what is the OT rate?")
    m = _MIXED_SPLIT_RE.search(text)
    if m:
        tail = text[m.end() :].strip(" ,;:-")
        if tail and _FACTUAL_DOMAIN_WORD_RE.search(tail):
            return tail
    return None


def decide_conversation_action(
    question: str,
    *,
    scope: str = "auto",
    chat_history: list[ChatMessage] | None = None,
    has_prior_grounded_answer: bool | None = None,
    prior_turn_failed_or_refused: bool = False,
) -> ConversationDecision:
    """Classify an incoming chat turn into a shared deterministic pre-retrieval decision."""
    from app.agents.nodes import (
        _ANAPHORIC_PRONOUN_RE,
        _COMPARE_CUES,
        _FOLLOWUP_STEMS,
        _FOLLOWUP_TRAIL_WORDS,
        _looks_like_refusal,
        detect_query_language,
        is_explain_previous_cue,
        is_retry_cue,
    )

    original = question.strip()
    remainder, greeting_stripped = strip_greeting_wrapper(original)
    lang = detect_query_language(remainder if remainder.strip() else original)
    cleaned_original = _normalize_text(original)
    cleaned_rem = _normalize_text(remainder)

    history = chat_history or []
    has_prior_user = any(m.role == "user" and m.content.strip() for m in history)
    if has_prior_grounded_answer is None:
        has_prior_grounded_answer = any(
            m.role == "assistant"
            and m.content.strip()
            and not _looks_like_refusal(m.content)
            for m in history
        )

    # 1. Pure greeting or standalone social pleasantry
    if not cleaned_rem:
        return ConversationDecision(
            action="social",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code="pure_greeting",
            greeting_prefix_stripped=greeting_stripped,
        )

    if _PURE_SOCIAL_RE.fullmatch(cleaned_rem):
        return ConversationDecision(
            action="social",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code="pure_social_pleasantry",
            greeting_prefix_stripped=greeting_stripped,
        )

    # 2. Check identity / product help / workspace metadata (and detect mixed prompts!)
    is_identity = bool(_IDENTITY_RE.search(cleaned_rem))
    is_help_general = bool(_PRODUCT_HELP_GENERAL_RE.fullmatch(cleaned_rem))
    if not is_help_general and _FACTUAL_DOMAIN_WORD_RE.search(cleaned_rem):
        # Allow multi-clause prompts like "What can you help me with? What is Tier-1 RTO?"
        clauses = [c.strip() for c in re.split(r"[?.!;\n]+", remainder) if c.strip()]
        if len(clauses) >= 2 and _PRODUCT_HELP_GENERAL_RE.fullmatch(_normalize_text(clauses[0])):
            is_help_general = True
    is_upload_help = bool(_UPLOAD_HELP_RE.search(cleaned_rem))
    is_local_help = bool(_LOCAL_AVAIL_HELP_RE.search(cleaned_rem))
    is_byok_help = bool(_BYOK_HELP_RE.search(cleaned_rem))
    is_metadata = bool(_WORKSPACE_METADATA_RE.search(cleaned_rem))

    if is_identity or is_help_general or is_upload_help or is_local_help or is_byok_help:
        mixed_clause = _extract_mixed_factual_clause(remainder)
        if mixed_clause:
            padded_clause = f" {_normalize_text(mixed_clause)} "
            route: IntentRoute = (
                "multi_doc_compare"
                if any(cue in padded_clause for cue in _COMPARE_CUES)
                else "single_collection"
            )
            return ConversationDecision(
                action="mixed",
                intent_route=route,
                language=lang,
                factual_subquery=mixed_clause,
                scope=scope,
                needs_evidence=True,
                reason_code="mixed_social_and_factual",
                greeting_prefix_stripped=greeting_stripped,
                social_intro_needed=True,
            )

        if is_upload_help:
            return ConversationDecision(
                action="product_help",
                intent_route="direct",
                language=lang,
                factual_subquery="",
                scope=scope,
                needs_evidence=False,
                reason_code="upload_help",
                greeting_prefix_stripped=greeting_stripped,
                help_topic="upload",
            )
        if is_local_help:
            return ConversationDecision(
                action="product_help",
                intent_route="direct",
                language=lang,
                factual_subquery="",
                scope=scope,
                needs_evidence=False,
                reason_code="local_availability_help",
                greeting_prefix_stripped=greeting_stripped,
                help_topic="local_availability",
            )
        if is_byok_help:
            return ConversationDecision(
                action="product_help",
                intent_route="direct",
                language=lang,
                factual_subquery="",
                scope=scope,
                needs_evidence=False,
                reason_code="byok_privacy_help",
                greeting_prefix_stripped=greeting_stripped,
                help_topic="byok_privacy",
            )
        if is_identity and not is_help_general:
            return ConversationDecision(
                action="identity",
                intent_route="direct",
                language=lang,
                factual_subquery="",
                scope=scope,
                needs_evidence=False,
                reason_code="identity_query",
                greeting_prefix_stripped=greeting_stripped,
                help_topic="general",
            )
        return ConversationDecision(
            action="product_help",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code="identity_and_product_help" if is_identity else "product_help_query",
            greeting_prefix_stripped=greeting_stripped,
            help_topic="general",
        )

    if is_metadata and not _FACTUAL_DOMAIN_WORD_RE.search(cleaned_rem):
        return ConversationDecision(
            action="workspace_metadata",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code="workspace_documents_metadata",
            greeting_prefix_stripped=greeting_stripped,
        )

    # 3. Retry / Explain Previous cues (handle both grounded context and missing-context clarify!)
    if is_retry_cue(remainder):
        if prior_turn_failed_or_refused or has_prior_user:
            return ConversationDecision(
                action="retry_previous",
                intent_route="retry_previous",
                language=lang,
                factual_subquery=remainder,
                scope=scope,
                needs_evidence=True,
                reason_code="retry_previous_substantive",
                greeting_prefix_stripped=greeting_stripped,
            )
        return ConversationDecision(
            action="clarify",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code="ambiguous_retry_no_context",
            greeting_prefix_stripped=greeting_stripped,
        )

    if is_explain_previous_cue(remainder):
        if has_prior_grounded_answer:
            return ConversationDecision(
                action="explain_previous",
                intent_route="explain_previous",
                language=lang,
                factual_subquery=remainder,
                scope=scope,
                needs_evidence=True,
                reason_code="explain_previous_grounded",
                greeting_prefix_stripped=greeting_stripped,
            )
        # No prior grounded answer (e.g., after a greeting only) -> ask clarification, never invent!
        if not _FACTUAL_DOMAIN_WORD_RE.search(cleaned_rem):
            return ConversationDecision(
                action="clarify",
                intent_route="direct",
                language=lang,
                factual_subquery="",
                scope=scope,
                needs_evidence=False,
                reason_code="ambiguous_reference_no_context",
                greeting_prefix_stripped=greeting_stripped,
            )

    # 4. Clearly out-of-scope live external world queries (zero enterprise domain indicators)
    if _OUT_OF_SCOPE_WORLD_RE.search(cleaned_rem) and not _FACTUAL_DOMAIN_WORD_RE.search(
        cleaned_rem
    ):
        return ConversationDecision(
            action="out_of_scope",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code="out_of_scope_live_external",
            greeting_prefix_stripped=greeting_stripped,
        )

    # 5. Ambiguous unspecified claim question with no prior context (R044)
    if not has_prior_grounded_answer and _AMBIGUOUS_CLAIM_RE.fullmatch(cleaned_rem):
        return ConversationDecision(
            action="clarify",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code="ambiguous_claim_unspecified",
            greeting_prefix_stripped=greeting_stripped,
        )

    # 6. Multi-doc compare
    padded = f" {cleaned_rem} "
    if any(cue in padded for cue in _COMPARE_CUES):
        return ConversationDecision(
            action="retrieve",
            intent_route="multi_doc_compare",
            language=lang,
            factual_subquery=remainder,
            scope=scope,
            needs_evidence=True,
            reason_code="multi_doc_comparison",
            greeting_prefix_stripped=greeting_stripped,
        )

    # 7. Contextual follow-up (requires prior user or grounded answer)
    words = cleaned_rem.split()
    word_count = len(words)
    if has_prior_user or has_prior_grounded_answer:
        if any(stem in padded for stem in _FOLLOWUP_STEMS):
            return ConversationDecision(
                action="followup",
                intent_route="followup_lookup",
                language=lang,
                factual_subquery=remainder,
                scope=scope,
                needs_evidence=True,
                reason_code="followup_with_context",
                greeting_prefix_stripped=greeting_stripped,
            )
        if any(tok in _FOLLOWUP_TRAIL_WORDS for tok in words) and word_count <= 12:
            return ConversationDecision(
                action="followup",
                intent_route="followup_lookup",
                language=lang,
                factual_subquery=remainder,
                scope=scope,
                needs_evidence=True,
                reason_code="followup_with_context",
                greeting_prefix_stripped=greeting_stripped,
            )
        if word_count <= 14 and _ANAPHORIC_PRONOUN_RE.search(cleaned_rem):
            if not any(
                cleaned_rem.startswith(prefix)
                for prefix in ("what is the ", "what are the ", "which ", "list the ", "explain ")
            ):
                return ConversationDecision(
                    action="followup",
                    intent_route="followup_lookup",
                    language=lang,
                    factual_subquery=remainder,
                    scope=scope,
                    needs_evidence=True,
                    reason_code="followup_anaphoric_pronoun",
                    greeting_prefix_stripped=greeting_stripped,
                )
        if word_count <= 4 and (
            remainder.endswith("?") or any(ch.isdigit() for ch in cleaned_rem)
        ):
            # Only treat as follow-up if the short query lacks standalone domain keywords
            # or explicitly references a numbered tier/section (e.g., "What about Tier-3?")
            if has_prior_grounded_answer and (
                any(ch.isdigit() for ch in cleaned_rem)
                or not _FACTUAL_DOMAIN_WORD_RE.search(cleaned_rem)
            ):
                return ConversationDecision(
                    action="followup",
                    intent_route="followup_lookup",
                    language=lang,
                    factual_subquery=remainder,
                    scope=scope,
                    needs_evidence=True,
                    reason_code="followup_short_turn",
                    greeting_prefix_stripped=greeting_stripped,
                )

    # 8. Default: factual retrieval (never drop factual questions into direct!)
    _ = cleaned_original
    return ConversationDecision(
        action="retrieve",
        intent_route="single_collection",
        language=lang,
        factual_subquery=remainder,
        scope=scope,
        needs_evidence=True,
        reason_code="factual_retrieval",
        greeting_prefix_stripped=greeting_stripped,
    )


def build_mixed_social_intro(language: Literal["en", "ms", "mixed"]) -> str:
    """Short localized intro prepended when a prompt combines greeting/identity with a factual Q."""
    if language == "ms":
        return (
            "Saya **Rara**, pembantu **Agentic RAG** dwibahasa (BM/EN) anda "
            "yang menjawab berdasarkan bukti berdaftar.\n\n"
        )
    return (
        "I am **Rara**, your **Agentic RAG**, a bilingual (EN/BM) grounded enterprise "
        "document assistant.\n\n"
    )


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return singular if count == 1 else (plural or f"{singular}s")


def _build_rara_examples(
    collections: list[AccessibleCollectionSummary],
    language: Literal["en", "ms", "mixed"],
) -> list[str]:
    examples: list[str] = []
    has_hr = any(
        c.id == "malaysian_enterprise_policy"
        or "hr" in c.name.lower()
        or "policy" in c.name.lower()
        for c in collections
    )
    has_it = any(
        c.id == "it_infra_sops"
        or "it " in c.name.lower()
        or "infra" in c.name.lower()
        or "sop" in c.name.lower()
        for c in collections
    )
    if has_it:
        examples.append(
            "Apakah sasaran pemulihan bencana (RPO/RTO)?"
            if language == "ms"
            else "What are the disaster recovery targets?"
        )
    if has_hr:
        examples.append("Berapa kadar overtime pada cuti umum?")
    if not examples and collections:
        first_name = collections[0].name
        examples.append(
            f"Apakah perkara utama dalam {first_name}?"
            if language == "ms"
            else f"What are the key points in {first_name}?"
        )
    return examples


def _format_collection_topics(
    collections: list[AccessibleCollectionSummary],
    language: Literal["en", "ms", "mixed"],
) -> str:
    names = [c.name for c in collections if c.name.strip()]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    conj = "dan" if language == "ms" else "and"
    if len(names) == 2:
        return f"{names[0]} {conj} {names[1]}"
    return f"{', '.join(names[:-1])}, {conj} {names[-1]}"


def build_deterministic_reply(
    decision: ConversationDecision,
    capabilities: RuntimeCapabilities,
    accessible_docs: list[AccessibleDocumentSummary] | None = None,
) -> str:
    """Construct an accurate, zero-LLM localized reply grounded in live server capabilities."""
    lang = decision.language
    docs = accessible_docs or []
    total_docs = sum(c.document_count for c in capabilities.accessible_collections)

    if decision.action == "social":
        if decision.reason_code == "pure_social_pleasantry":
            if lang == "ms":
                return (
                    "Sama-sama! Jika anda ada soalan lain tentang dokumen ruang kerja yang "
                    "tersedia, teruskan bertanya."
                )
            return (
                "You're welcome! Ask anytime if you have another question about the available "
                "workspace documents."
            )
        if lang == "ms":
            return (
                "Hai! Saya **Rara**, pembantu **Agentic RAG** dwibahasa (BM/EN) anda. "
                "Tanya saya soalan tentang dasar HR, tuntutan, PDPA, atau SOP infrastruktur IT "
                "yang tersedia dalam ruang kerja ini."
            )
        return (
            "Hi! I am **Rara**, your **Agentic RAG**, a bilingual (EN/BM) enterprise document "
            "assistant. Ask me grounded questions about the indexed workspace policies, "
            "procedures, or SOPs."
        )

    if decision.action == "workspace_metadata":
        if not docs:
            if lang == "ms":
                return (
                    "Tiada dokumen yang diindeks dalam skop ruang kerja ini buat masa sekarang."
                )
            return "There are currently no indexed documents available in this workspace scope."
        lines: list[str] = []
        if lang == "ms":
            lines.append(
                f"Berikut ialah **{len(docs)} dokumen** yang tersedia dalam skop dibenarkan:"
            )
        else:
            doc_noun = _plural(len(docs), "document")
            lines.append(
                f"Here are the **{len(docs)} {doc_noun}** currently available in your "
                "authorized workspace scope:"
            )
        for doc in docs:
            lines.append(f"- **{doc.filename}** ({doc.collection_name})")
        return "\n".join(lines)

    if decision.action == "out_of_scope":
        if lang == "ms":
            return (
                "Maaf, saya hanya menjawab berdasarkan dokumen perusahaan yang diindeks dalam "
                "ruang kerja ini dan tidak membuat carian web luar atau menyemak maklumat "
                "langsung seperti cuaca atau berita. Sila tanya tentang dasar atau SOP yang "
                "tersedia."
            )
        return (
            "I only answer questions grounded in the indexed enterprise documents in this "
            "workspace and do not perform external web searches or live lookups (such as "
            "weather, news, or market prices). Please ask about the available workspace policies "
            "or SOPs."
        )

    if decision.action == "clarify":
        if decision.reason_code == "ambiguous_claim_unspecified":
            if lang == "ms":
                return (
                    "Tuntutan jenis mana yang anda maksudkan? Polisi ruang kerja merangkumi "
                    "beberapa kategori seperti **kerja lebih masa (OT)**, **perbatuan luar "
                    "kawasan (mileage)**, **elaun makan harian**, **penginapan hotel**, dan "
                    "**elaun lewat malam**. Nyatakan kategori supaya saya boleh menyemak kadar "
                    "tepat daripada dokumen."
                )
            return (
                "Which type of claim or allowance are you asking about? For example, "
                "**overtime (OT)**, **outstation mileage**, **daily subsistence**, **hotel "
                "accommodation**, or **late-night meal/transport**. Specify the category and I "
                "will check the exact policy wording and citations."
            )
        if lang == "ms":
            return (
                "Tiada jawapan dokumen terdahulu dalam perbualan ini untuk dijelaskan atau "
                "diulang. Nyatakan topik atau soalan khusus daripada dokumen yang ingin anda semak."
            )
        return (
            "There is no prior grounded document answer in this thread to explain or repeat yet. "
            "Please share the specific policy, SOP, or topic you want me to check."
        )

    # Identity & product_help actions
    if decision.help_topic == "upload":
        if capabilities.can_upload_documents:
            if lang == "ms":
                return (
                    "Ya, anda dibenarkan memuat naik dokumen dalam mod ini. Klik ikon klip kertas "
                    "pada bar mesej atau buka **Knowledge base** di Developer Studio untuk "
                    "memuat naik fail `.pdf`, `.md`, `.txt`, `.docx`, `.xlsx`, `.csv`, `.png`, "
                    "atau `.jpg`."
                )
            return (
                "Yes, document uploads are enabled for your session. Use the paperclip button "
                "in the composer or open **Knowledge base** in Developer Studio to upload "
                "`.pdf`, `.md`, `.txt`, `.docx`, `.xlsx`, `.csv`, `.png`, or `.jpg` files."
            )
        if lang == "ms":
            return (
                "Ruang kerja demo awam ini berada dalam mod **baca sahaja (read-only)** bagi "
                "pelawat tanpa log masuk admin, jadi muat naik fail tidak tersedia di sini. "
                "Anda boleh terus bertanya soalan terhadap koleksi dokumen sedia ada."
            )
        return (
            "This public demo workspace is **read-only** for visitors, so file uploads are "
            "disabled here. You can ask questions directly against the pre-indexed collections "
            "(or deploy locally / authenticate as admin to upload your own documents)."
        )

    if decision.help_topic == "local_availability":
        if capabilities.server_local_configured:
            if lang == "ms":
                return (
                    "Ya, mod **Private local** (Ollama / Qwen) dikonfigurasi pada pelayan ini "
                    "di samping mod **Fast cloud** dan pilihan BYOK."
                )
            return (
                "Yes, **Private local** (Ollama / Qwen) is configured on this server alongside "
                "**Fast cloud** and optional session BYOK."
            )
        if lang == "ms":
            return (
                "Tidak. Demo awam ini berjalan menggunakan **Fast cloud** (DeepSeek terurus "
                "pelayan) serta pilihan **BYOK** sesi sahaja. Mod **Private local** (Ollama / "
                "Qwen) tidak dihoskan pada kontena awam ini dan dikekalkan untuk penggunaan "
                "lokal/on-prem."
            )
        return (
            "No. **Private local** (Ollama / Qwen) is not hosted on this public demo container. "
            "This deployment runs **Fast cloud** (server-managed DeepSeek) plus optional "
            "session-only BYOK, while Ollama Qwen remains supported for local and on-premises "
            "installations."
        )

    if decision.help_topic == "byok_privacy":
        host_note = (
            " Outbound BYOK endpoints are restricted to approved HTTPS providers."
            if capabilities.byok_allowed_hosts_enforced
            else ""
        )
        if lang == "ms":
            return (
                "Anda boleh memasukkan kunci API anda sendiri melalui **Provider settings** "
                "(BYOK). Kunci hanya disimpan dalam memori sesi pelayar buat sementara waktu "
                "dan tidak disimpan ke `localStorage`, kuki, atau pangkalan data pelayan."
            )
        return (
            "You can supply your own API key in **Provider settings** (BYOK). Keys stay in "
            "browser session memory only and are never saved to `localStorage`, cookies, or "
            f"server storage.{host_note}"
        )

    # General identity + capabilities summary (concise, warm, mobile-friendly)
    cols = capabilities.accessible_collections
    col_count = len(cols)
    topics_en = _format_collection_topics(cols, "en")
    topics_ms = _format_collection_topics(cols, "ms")
    doc_word_en = _plural(total_docs, "document")
    col_word_en = _plural(col_count, "collection")

    if not cols or total_docs == 0:
        if lang == "ms":
            if not cols:
                return (
                    "Hai! Saya **Rara**, pembantu dokumen dwibahasa anda.\n\n"
                    "Saya boleh membantu anda mencari jawapan, meringkaskan dokumen, "
                    "membandingkan maklumat, dan menyemak butiran penting berdasarkan sumber asal "
                    "dalam Bahasa Melayu, Inggeris, atau kedua-duanya.\n\n"
                    "Tiada koleksi dokumen yang diindeks dalam ruang kerja ini buat masa sekarang. "
                    "Saya akan memaklumkan anda apabila dokumen tersedia untuk ditanya."
                )
            return (
                "Hai! Saya **Rara**, pembantu dokumen dwibahasa anda.\n\n"
                f"Ruang kerja ini mempunyai **{col_count} koleksi** ({topics_ms}), "
                "tetapi tiada dokumen yang diindeks lagi buat masa sekarang."
            )
        if not cols:
            return (
                "Hi! I'm **Rara**, your bilingual document assistant.\n\n"
                "I can help you find answers, summarize documents, compare information, "
                "and check important details against their original sources in English, "
                "Bahasa Melayu, or both.\n\n"
                "There are no document collections indexed in this workspace yet. "
                "Once documents are added, I'll answer strictly from those sources."
            )
        return (
            "Hi! I'm **Rara**, your bilingual document assistant.\n\n"
            f"This workspace has **{col_count} {col_word_en}** ({topics_en}), "
            "but there are no indexed documents available yet."
        )

    examples = _build_rara_examples(cols, lang)
    examples_block = "\n".join(f"- {q}" for q in examples)
    if lang == "ms":
        readonly_note_ms = (
            " Ruang kerja awam ini adalah baca sahaja (read-only), jadi anda boleh terus "
            "bertanya berdasarkan dokumen yang tersedia."
            if not capabilities.can_upload_documents
            else ""
        )
        return (
            "Hai! Saya **Rara**, pembantu dokumen dwibahasa anda.\n\n"
            "Saya boleh membantu anda mencari jawapan, meringkaskan dokumen, "
            "membandingkan maklumat, dan menyemak butiran penting berdasarkan sumber asal.\n\n"
            "Anda boleh bertanya dalam Bahasa Melayu, Inggeris, atau kedua-duanya.\n\n"
            f"Ruang kerja ini mengandungi **{total_docs} dokumen** merentasi "
            f"**{col_count} koleksi**, merangkumi {topics_ms}.{readonly_note_ms}\n\n"
            f"Cuba tanya saya:\n{examples_block}\n\n"
            "Saya akan memaklumkan anda jika dokumen yang tersedia tidak mengandungi maklumat "
            "yang mencukupi."
        )
    readonly_note_en = (
        " This public workspace is read-only for visitors, so you can explore the available "
        "documents right away."
        if not capabilities.can_upload_documents
        else ""
    )
    return (
        "Hi! I'm **Rara**, your bilingual document assistant.\n\n"
        "I can help you find answers, summarize documents, compare information, and check "
        "important details against their original sources.\n\n"
        "You can ask me in English, Bahasa Melayu, or both.\n\n"
        f"This workspace currently contains **{total_docs} {doc_word_en}** across "
        f"**{col_count} {col_word_en}**, covering {topics_en}.{readonly_note_en}\n\n"
        f"Try asking me:\n{examples_block}\n\n"
        "I'll let you know when the available documents don't contain enough information."
    )
