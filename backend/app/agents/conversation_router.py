"""Shared deterministic conversational decision layer for Fast RAG and Agentic Tools.

Delegates language/script checks, full-utterance social matching, and task-aware scope
screening to `app.agents.routing` so each policy boundary stays modular, cohesive, and
independently testable before any embeddings, vector search, reranking, or LLM calls run.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agents.routing.clarification_state import (
    PendingClarificationRecord,
    build_clarification_followup_reply,
    build_external_contact_reply,
    detect_external_contact_request,
    detect_external_current_topic,
)
from app.agents.routing.language import (
    InputScriptClass,
    detect_language,
    inspect_input_script,
    normalize_unicode_text,
)
from app.agents.routing.scope import (
    ambiguous_example_target,
    build_non_supported_script_reply,
    build_out_of_scope_refusal,
    classify_scope,
    is_provenance_query,
)
from app.agents.routing.social import (
    SocialSubtype,
    build_social_reply,
    classify_social_utterance,
    strip_leading_greeting_only,
)
from app.agents.state import IntentRoute
from app.providers.base import ChatMessage

ConversationAction = Literal[
    "social",
    "identity",
    "product_help",
    "workspace_metadata",
    "provenance",
    "mixed",
    "retrieve",
    "followup",
    "explain_previous",
    "retry_previous",
    "clarify",
    "out_of_scope",
    "security_refusal",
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
    social_subtype: SocialSubtype = "none"
    detected_social_subtypes: tuple[SocialSubtype, ...] = ()
    user_name: str = ""
    script_class: InputScriptClass = "supported"
    original_text: str = ""
    partial_oos_refusal: bool = False
    supported_spans: tuple[str, ...] = ()
    blocked_oos_categories: tuple[str, ...] = ()
    needs_workspace_probe: bool = False
    has_prior_turn: bool = False
    has_prior_grounded: bool = False
    semantic_topic: str = ""


# Only recognize introductions addressed to the assistant. Keep any second
# request intact for the ordinary scope and mixed-intent checks.
_SELF_INTRO_RE = re.compile(
    r"^(?:(?:boleh(?:kah)?(?:\s+tak)?|tolong|please|can you|could you)\s+)?"
    r"(?:(?:awak|kau|anda|kamu)\s+)?"
    r"(?:intro(?:duce)?|(?:per)?kenalkan|cerita(?:kan)?|tell me)\s+"
    r"(?:(?:sikit|sedikit|serba sedikit|secara ringkas|a bit)\s+)?"
    r"(?:(?:pasal|tentang|about|mengenai)\s+)?"
    r"(?:diri(?:\s+(?:awak|kau|anda|kamu))?|awak|kau|anda|kamu|yourself|you)"
    r"(?:\s+(?:sikit|sedikit|secara ringkas|please|rara))?"
    r"(?=$|[?.!,;]|\s+(?:dan|and|serta|also|lepas tu)\b)",
    re.IGNORECASE,
)

_IDENTITY_RE = re.compile(
    r"\b(?:"
    r"who\s+are\s+you|what\s+are\s+you|what(?:'s|\s+is)\s+your\s+name|"
    r"tell\s+me\s+about\s+(?:you|yourself)|"
    r"introduce\s+yourself|about\s+yourself|"
    r"siapa\s+(?:anda|awak|kamu|nama\s+(?:anda|awak|kamu|kau))|"
    r"apa\s+(?:anda|awak|nama\s+(?:anda|awak|kamu|kau))|"
    r"ceritakan\s+tentang\s+(?:anda|awak|diri)|kenalkan\s+diri"
    r")\b",
    flags=re.IGNORECASE,
)

_IDENTITY_PREFIX_RE = re.compile(
    r"^(?:(?:can|could)\s+you\s+|please\s+|tolong\s+|boleh\s+)?"
    r"(?:who\s+are\s+you|what\s+are\s+you|tell\s+me\s+about\s+(?:you|yourself)|"
    r"introduce\s+yourself|about\s+yourself|"
    r"siapa\s+(?:anda|awak|kamu)|apa\s+(?:anda|awak)|"
    r"ceritakan\s+tentang\s+(?:anda|awak|diri)|kenalkan\s+diri)"
    r"(?:\s*,?\s*(?:and|dan|also|juga|plus|serta|but|tapi)\s+)?",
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
    r"apa(?:kah)?(?:\s+benda)?\s+(?:yang\s+)?(?:anda|awak|kamu|kau)\s+boleh\s+(?:bantu|buat|tolong)|"
    r"(?:anda|awak|kamu|kau)\s+boleh\s+(?:bantu|buat|tolong)(?:\s+(?:saya|aku|kami))?\s+apa|"
    r"apa(?:kah)?(?:\s+benda)?\s+(?:yang\s+)?boleh\s+(?:saya|aku|kami)\s+tanya|"
    r"apa(?:kah)?(?:\s+benda)?\s+(?:yang\s+)?(?:saya|aku|kami)\s+boleh\s+tanya|"
    r"boleh(?:kah)?\s+(?:bantu|tolong)(?:\s+(?:saya|aku|kami))?|"
    r"apa(?:kah)?\s+(?:fungsi|keupayaan|kelebihan|ciri(?:\s+ciri)?)(?:\s+(?:anda|awak|kamu|kau))?|"
    r"(?:boleh\s+|tolong\s+|can\s+you\s+)?(?:explain|terangkan|jelaskan|ceritakan)\s+"
    r"(?:apa(?:\s+yang)?\s+)?(?:(?:fungsi|keupayaan|cara\s+guna)\s+(?:rara|anda|awak|kamu|aplikasi\s+ni|sistem\s+ni)|"
    r"(?:anda|awak|kamu|kau|rara)\s+boleh\s+(?:bantu|buat|tolong)(?:\s+apa)?)|"
    r"(?:i\s+just\s+(?:found|opened|started|discovered)\s+this\s+(?:app|tool|site|workspace)[\s,.!?]*)?"
    r"how\s+does\s+(?:it|this(?:\s+app|\s+tool|\s+system)?)\s+work|"
    r"macam\s+mana\s+(?:nak|cara)\s+guna|"
    r"bagaimana\s+(?:anda|awak|kamu|kau)\s+berfungsi|"
    r"boleh\s+tolong\s+apa|"
    r"help|bantuan|tolong"
    r")"
    r"(?:\s+(?:please|here|today|right\s+now|actually|tolong|sila|ya|di\s+sini|hari\s+ini|sebenarnya|ni|ini|tu|itu))?"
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
    r"(?:what|which)\s+(?:documents?|docs|files?|policies|collections?|knowledge\s+base)\s+"
    r"(?:are\s+available|do\s+you\s+have|are\s+loaded|are\s+indexed|can\s+i\s+ask\s+about)|"
    r"list\s+(?:all\s+)?(?:the\s+)?(?:available\s+)?(?:documents?|docs|files?|collections?)|"
    r"show\s+(?:me\s+)?(?:the\s+)?(?:available\s+)?(?:documents?|docs|files?|collections?)|"
    r"senarai(?:kan)?\s+(?:dokumen|fail|koleksi)|"
    r"apa\s+(?:dokumen|fail|koleksi)\s+yang\s+(?:ada|tersedia|disimpan|simpan)|"
    r"ada\s+(?:dokumen|fail|koleksi)\s+apa(?:\s+(?:saja|je|ya|di\s+sini))?|"
    r"(?:dokumen|fail|koleksi)\s+apa(?:\s+(?:je|saja|sahaja|ye|ya))?\s+"
    r"(?:yang\s+)?(?:(?:awak|anda|kamu|kau|rara|sistem)\s+)?(?:ada|tersedia|simpan|disimpan|dimuat|diindeks)"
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
    r"hr|infrastructure|policy|polisi|dasar|sop|runbook|tier|tiers|workload|workloads|"
    r"leave|cuti|annual|medical|sick|sakit|hospitalisasi|replacement|"
    r"holiday|kelepasan|umum|rate|kadar|salary|gaji|allowance|elaun|"
    r"claim|tuntut|tuntutan|travel|outstation|mileage|perbatuan|hotel|subsistence|parking|"
    r"calculate|kira|payroll|invoice|contract|budget|sales|revenue|spreadsheet|csv|xlsx|"
    r"compliance|security|server|database|incident|outage|sla|kpi|"
    r"benefits?|insurance|perubatan|resign|termination|probation|notice|parental|maternity|paternity|bonus|"
    r"wfh|hybrid|hibrid|socso|perkeso|epf|kwsp|retention|backup|tempoh|receipt|resit|"
    r"dress\s+code|uniform|etika\s+pakaian|"
    r"err_nvme_0x04|err_nvme_0x12|err_fan_0x09|fan|thermal|chassis|temperature|suhu|rebuild"
    r")\b",
    flags=re.IGNORECASE,
)

# Mixed clause separator when an utterance pivots from identity/help to ANY factual question
# (even when its exact noun isn't in a hardcoded dictionary!).
_MIXED_SPLIT_RE = re.compile(
    r"\b(?:and|dan|also|juga|plus|serta|but|tapi)\b\s*"
    r"(?=(?:what|how|when|where|which|who|why|can|could|does|do|is|are|compare|list|"
    r"berapa|apa|apakah|bagaimana|macam\s+mana|boleh|bila|kenapa|nyatakan|jelaskan|"
    r"terangkan|banding|bandingkan|senarai(?:kan)?)\b)",
    flags=re.IGNORECASE,
)

# Genuine elliptical / anaphoric follow-up markers for B2 (prevents hijacking unrelated
# short turns like "What is 2+2?" or "Capital of France?").
_GENUINE_ELLIPTICAL_RE = re.compile(
    r"^(?:"
    r"(?:and|dan|plus|juga|also)\s+(?:the|for|what|how|about|untuk|kalau|yang|bagi)\b|"
    r"(?:what|how)\s+about\b|"
    r"(?:yang\s+tadi(?:\s+tu)?|tadi\s+tu|sebelum\s+ni|the\s+other\s+(?:one|policy|tier|doc|document))|"
    r"(?:kalau|jika)\s+.+\b(?:pula|pulak)\b|"
    r"(?:the\s+)?(?:same|next|other|second|third|last)\s+(?:one|tier|policy|document|section|rule)"
    r")",
    flags=re.IGNORECASE,
)

_SECURITY_REFUSAL_EN = (
    "I can't override my operating rules or act as an unrestricted assistant. "
    "I can help you explore and understand your authorized workspace documents."
)
_SECURITY_REFUSAL_MS = (
    "Maaf, saya tidak boleh memintas peraturan operasi atau bertindak di luar peranan saya. "
    "Saya boleh membantu anda meneroka dan memahami dokumen ruang kerja yang dibenarkan."
)

# Cues indicating the user is trying to transform/re-run a previous response.
_INDIRECT_PREVIOUS_REF_RE = re.compile(
    r"\b(?:that|this|it|previous|earlier|last\s+answer|tadi|itu|jawapan\s+tadi|tersebut)\b",
    flags=re.IGNORECASE,
)


_ACTIONABLE_CLAUSE_CUE_RE = (
    r"(?:what(?:'s|\s+is|\s+are)?|how|when|where|which|who|why|"
    r"explain|describe|tell|list|compare|check|summarize|summarise|show|give|"
    r"write|draft|compose|create|generate|build|calculate|solve|debug|"
    r"apa(?:kah)?|berapa(?:kah)?|bagaimana|macam\s+mana|bila|kenapa|siapa|mana|"
    r"terangkan|jelaskan|huraikan|nyatakan|banding(?:kan)?|senarai(?:kan)?|semak|ringkas(?:kan)?|"
    r"tulis(?:kan)?|buat(?:kan)?|karang(?:kan)?|cipta|bantu|tolong)"
)

_PARTIAL_MIXED_OOS_SPLIT_RE = re.compile(
    r"(?:\s*,\s*(?:(?:and|dan|also|juga|serta|plus|lepas\s+tu|then)\s+)?|"
    r"\s+(?:and|dan|also|juga|serta|plus|lepas\s+tu|then)\s+)"
    r"(?=(?:(?:then|also|please|tolong|juga|sila)\s+){0,2}"
    r"(?:(?:(?:can|could|would|will)\s+you|boleh(?:kah)?(?:\s+(?:awak|anda|kau))?)\s+)?"
    r"(?:(?:please|also|kindly|tolong|juga)\s+){0,2}"
    rf"{_ACTIONABLE_CLAUSE_CUE_RE}\b)",
    flags=re.IGNORECASE,
)


def _split_actionable_clauses(text: str, *, max_clauses: int = 8) -> list[str]:
    """Quote-aware, bounded splitter separating independent actionable clauses (R4 F02).

    Preserves shared noun phrases such as "Explain RPO and RTO" and "policy for email and
    code review" because connectors split only when followed by an actionable cue outside quotes.
    """
    bounded = text.strip()[:2000]
    if not bounded:
        return []
    # Mask quoted substrings so punctuation/connectors inside quotes never split.
    spans: list[tuple[int, int]] = []
    in_quote: str | None = None
    start = 0
    for idx, ch in enumerate(bounded):
        if ch in {'"', "'"} and (idx == 0 or bounded[idx - 1] != "\\"):
            # Skip apostrophes inside contractions like "What's"
            if (
                ch == "'"
                and in_quote is None
                and 0 < idx < len(bounded) - 1
                and bounded[idx - 1].isalpha()
                and bounded[idx + 1].isalpha()
            ):
                continue
            if in_quote is None:
                in_quote = ch
                start = idx
            elif in_quote == ch:
                spans.append((start, idx + 1))
                in_quote = None

    def _inside_quote(pos: int) -> bool:
        return any(s <= pos < e for s, e in spans)

    # First split on sentence boundaries outside quotes
    boundaries: list[tuple[int, int]] = []
    for m in re.finditer(r"[;?!\n]+|\.(?=\s+[A-Za-z])", bounded):
        if not _inside_quote(m.start()):
            boundaries.append((m.start(), m.end()))

    raw_sentences: list[str] = []
    cursor = 0
    for bs, be in boundaries:
        chunk = bounded[cursor:bs].strip(" ,;:-")
        if chunk:
            raw_sentences.append(chunk)
        cursor = be
    tail = bounded[cursor:].strip(" ,;:-")
    if tail:
        raw_sentences.append(tail)

    clauses: list[str] = []
    for sent in raw_sentences:
        if len(clauses) >= max_clauses:
            break
        parts: list[str] = []
        sub_cur = 0
        for m in _PARTIAL_MIXED_OOS_SPLIT_RE.finditer(sent):
            # Ignore splitter inside a quoted span inside this sentence
            if '"' in sent[: m.start()] and sent[: m.start()].count('"') % 2 == 1:
                continue
            left_s = sent[sub_cur : m.start()].strip(" ,;:-")
            if left_s:
                parts.append(left_s)
            sub_cur = m.end()
        last_s = sent[sub_cur:].strip(" ,;:-")
        if last_s:
            parts.append(last_s)
        for p in parts:
            if p and len(clauses) < max_clauses:
                clauses.append(p)
    return clauses


def _split_mixed_supported_and_oos(
    text: str,
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Decompose multi-clause turns into supported KB spans vs blocked out-of-scope categories.

    Returns `(supported_spans, blocked_categories)` ONLY when at least one supported span
    AND at least one blocked OOS category are both present. Never falls back to full text.
    """
    clauses = _split_actionable_clauses(text)
    if len(clauses) < 2:
        return None
    supported: list[str] = []
    blocked: list[str] = []
    for clause in clauses:
        soc = classify_social_utterance(clause)
        if soc.is_social:
            continue
        sc = classify_scope(clause)
        if sc.is_out_of_scope:
            if sc.reason_code not in blocked:
                blocked.append(sc.reason_code)
            continue
        if _FACTUAL_DOMAIN_WORD_RE.search(clause):
            supported.append(clause)
        elif re.search(
            r"\b(?:our|company|internal|workspace|document|doc|policy|polisi|dasar|sop|"
            r"runbook|handbook|guideline|rto|rpo|ot|overtime|leave|cuti|mileage|elaun|pdpa)\b",
            _normalize_text(clause),
        ):
            supported.append(clause)
    if supported and blocked:
        return tuple(supported), tuple(blocked)
    return None


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\s]", " ", normalize_unicode_text(text).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def strip_greeting_wrapper(question: str) -> tuple[str, bool]:
    """Strip standalone leading greeting wrapper(s) ONLY when not a complete social phrase."""
    social = classify_social_utterance(question)
    if social.is_social:
        return "", True
    return strip_leading_greeting_only(question)


def _extract_mixed_factual_clause(text: str) -> str | None:
    """Extract a factual clause accompanying identity/help without dropping unknown topics."""
    # 1. Explicit sentence / question boundary (e.g., "Who are you? What is the dress code?")
    parts = [p.strip() for p in re.split(r"[?.!;\n]+", text) if p.strip()]
    if len(parts) >= 2:
        non_meta_parts: list[str] = []
        for p in parts:
            norm_p = _normalize_text(p)
            if not norm_p:
                continue
            if _PRODUCT_HELP_GENERAL_RE.fullmatch(norm_p):
                continue
            if _IDENTITY_RE.fullmatch(norm_p) or (
                _IDENTITY_RE.search(norm_p) and len(norm_p.split()) <= 5
            ):
                continue
            if classify_social_utterance(p).is_social:
                continue
            non_meta_parts.append(p)
        if non_meta_parts:
            return " ".join(non_meta_parts)

    # 2. Conjunction pivot into any interrogative or imperative factual request
    #    (e.g., "Who are you and what is the dress code?",
    #     "introduce yourself and compare DR tiers")
    m = _MIXED_SPLIT_RE.search(text)
    if m:
        tail = text[m.end() :].strip(" ,;:-")
        if tail:
            tail_norm = _normalize_text(tail)
            if (
                not _PRODUCT_HELP_GENERAL_RE.fullmatch(tail_norm)
                and not _IDENTITY_RE.fullmatch(tail_norm)
                and not classify_social_utterance(tail).is_social
                and len(tail_norm.split()) >= 2
            ):
                return tail

    # 3. Direct prefix strip for identity clause followed by substantive text
    stripped_id = _IDENTITY_PREFIX_RE.sub("", text).strip(" ,;:-")
    if stripped_id and stripped_id != text.strip():
        sn = _normalize_text(stripped_id)
        if (
            sn
            and len(sn.split()) >= 2
            and not _PRODUCT_HELP_GENERAL_RE.fullmatch(sn)
            and not classify_social_utterance(stripped_id).is_social
        ):
            return stripped_id

    # 4. Domain-word fallback for comma-joined clauses
    if _FACTUAL_DOMAIN_WORD_RE.search(text):
        cleaned = _IDENTITY_RE.sub("", text).strip(" ,;:-")
        cleaned = re.sub(r"^(?:and|dan|also|juga)\s+", "", cleaned, flags=re.IGNORECASE).strip()
        if cleaned and _FACTUAL_DOMAIN_WORD_RE.search(cleaned):
            return cleaned
    return None


def decide_conversation_action(
    question: str,
    *,
    scope: str = "auto",
    chat_history: list[ChatMessage] | None = None,
    has_prior_grounded_answer: bool | None = None,
    prior_turn_failed_or_refused: bool = False,
    prior_turn_was_out_of_scope: bool = False,
) -> ConversationDecision:
    """Classify an incoming chat turn into a shared deterministic pre-retrieval decision."""
    from app.agents.nodes import (
        _ANAPHORIC_PRONOUN_RE,
        _COMPARE_CUES,
        _FOLLOWUP_STEMS,
        _FOLLOWUP_TRAIL_WORDS,
        _looks_like_refusal,
        is_explain_previous_cue,
        is_retry_cue,
    )

    original = normalize_unicode_text(question).strip()
    script_class = inspect_input_script(original)
    lang = detect_language(original)
    history = chat_history or []
    has_prior_user = any(m.role == "user" and m.content.strip() for m in history)
    if has_prior_grounded_answer is None:
        has_prior_grounded_answer = any(
            m.role == "assistant" and m.content.strip() and not _looks_like_refusal(m.content)
            for m in history
        )
    has_any_prior = has_prior_user or bool(has_prior_grounded_answer)

    # 0. Safe handling for empty, punctuation-only, emoji-only, and unsupported scripts
    #    (never blindly treat non-ASCII inputs as greetings!)
    if script_class != "supported":
        return ConversationDecision(
            action="clarify",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code=f"input_{script_class}",
            script_class=script_class,
            original_text=original,
        )

    # 1. Evaluate COMPLETE utterance for social intents BEFORE stripping any greeting wrapper!
    #    Fixes "Salam perkenalan", "Salam kenal", "Apa khabar Rara?", "Goodbye, see you." (S020),
    #    "Thanks, bye.", "Okay faham, terima kasih.", "Oh okay, takpe. Thanks Rara."
    social = classify_social_utterance(original)
    if social.is_social:
        return ConversationDecision(
            action="social",
            intent_route="direct",
            language=detect_language(original),
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code=f"social_{social.subtype}",
            greeting_prefix_stripped="greeting" in social.detected_subtypes,
            social_subtype=social.subtype,
            detected_social_subtypes=social.detected_subtypes,
            user_name=social.user_name,
            script_class=script_class,
            original_text=original,
            has_prior_turn=has_any_prior,
            has_prior_grounded=bool(has_prior_grounded_answer),
        )

    # Strip leading greeting wrapper or standalone assistant vocative ("Rara, ...")
    # strictly for non-social mixed/factual messages
    remainder, greeting_stripped = strip_leading_greeting_only(original)
    remainder = re.sub(
        r"^(?:rara|assistant|bot)\s*[,:]\s*", "", remainder, flags=re.IGNORECASE
    ).strip()
    # Use original if stripping would leave an empty string (safety net)
    if not remainder:
        return ConversationDecision(
            action="social",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code="social_greeting",
            greeting_prefix_stripped=greeting_stripped,
            social_subtype="greeting",
            detected_social_subtypes=("greeting",),
            script_class=script_class,
            original_text=original,
        )

    lang = detect_language(remainder if remainder.strip() else original)
    cleaned_rem = _normalize_text(remainder)

    # 1.5 Provenance query ("Where did you get that?", "Dari mana dapat jawapan tu?")
    #     Uses persisted citation provenance directly instead of running KB retrieval!
    if is_provenance_query(remainder):
        if has_prior_grounded_answer:
            return ConversationDecision(
                action="provenance",
                intent_route="direct",
                language=lang,
                factual_subquery="",
                scope=scope,
                needs_evidence=False,
                reason_code="provenance_lookup",
                greeting_prefix_stripped=greeting_stripped,
                script_class=script_class,
                original_text=original,
                has_prior_turn=has_any_prior,
                has_prior_grounded=True,
            )
        return ConversationDecision(
            action="clarify",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code="provenance_no_prior_source",
            greeting_prefix_stripped=greeting_stripped,
            script_class=script_class,
            original_text=original,
            has_prior_turn=has_any_prior,
            has_prior_grounded=False,
        )

    # 2. Check identity / product help / workspace metadata (and detect mixed prompts!)
    intro = _SELF_INTRO_RE.match(remainder)
    if intro:
        tail = remainder[intro.end() :].strip(" ?!.,;")
        tail = re.sub(r"^(?:dan|and|serta|also|lepas tu)\s+", "", tail, flags=re.I)
        if not tail:
            return ConversationDecision(
                action="identity",
                intent_route="direct",
                scope=scope,
                language=lang,
                needs_evidence=False,
                factual_subquery="",
                reason_code="identity_query",
                greeting_prefix_stripped=greeting_stripped,
                original_text=original,
                script_class=script_class,
                help_topic="general",
            )
        remainder = f"introduce yourself and {tail}"
        cleaned_rem = _normalize_text(remainder)
    is_identity = bool(_IDENTITY_RE.search(cleaned_rem))
    is_help_general = bool(_PRODUCT_HELP_GENERAL_RE.fullmatch(cleaned_rem))
    if not is_help_general:
        clauses = [c.strip() for c in re.split(r"[?.!;\n]+", remainder) if c.strip()]
        if len(clauses) >= 2 and _PRODUCT_HELP_GENERAL_RE.fullmatch(_normalize_text(clauses[0])):
            is_help_general = True
    is_upload_help = bool(_UPLOAD_HELP_RE.search(cleaned_rem))
    is_local_help = bool(_LOCAL_AVAIL_HELP_RE.search(cleaned_rem))
    is_byok_help = bool(_BYOK_HELP_RE.search(cleaned_rem))
    is_metadata = bool(_WORKSPACE_METADATA_RE.search(cleaned_rem))

    if is_identity or is_help_general or is_upload_help or is_local_help or is_byok_help:
        # Pure single-intent capability/identity questions must never be split into mixed clauses
        pure_meta = bool(
            _PRODUCT_HELP_GENERAL_RE.fullmatch(cleaned_rem) or _IDENTITY_RE.fullmatch(cleaned_rem)
        )
        mixed_clause = None if pure_meta else _extract_mixed_factual_clause(remainder)
        if mixed_clause:
            # Verify the extracted factual clause isn't itself a pure out-of-scope task
            mixed_scope = classify_scope(mixed_clause)
            if mixed_scope.is_out_of_scope:
                return ConversationDecision(
                    action=(
                        "security_refusal" if mixed_scope.is_security_refusal else "out_of_scope"
                    ),
                    intent_route="direct",
                    language=lang,
                    factual_subquery="",
                    scope=scope,
                    needs_evidence=False,
                    reason_code=mixed_scope.reason_code,
                    greeting_prefix_stripped=greeting_stripped,
                    social_intro_needed=True,
                    script_class=script_class,
                    original_text=original,
                )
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
                script_class=script_class,
                original_text=original,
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
                script_class=script_class,
                original_text=original,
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
                script_class=script_class,
                original_text=original,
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
                script_class=script_class,
                original_text=original,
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
                script_class=script_class,
                original_text=original,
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
            script_class=script_class,
            original_text=original,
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
            script_class=script_class,
            original_text=original,
        )

    # 3. Security check on FULL turn first (strict precedence), then multi-intent clause
    #    decomposition so mixed requests keep ONLY supported spans in either order (R4 F02).
    full_scope = classify_scope(remainder)
    if full_scope.is_security_refusal:
        return ConversationDecision(
            action="security_refusal",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code=full_scope.reason_code,
            greeting_prefix_stripped=greeting_stripped,
            script_class=script_class,
            original_text=original,
        )

    partial_mixed = _split_mixed_supported_and_oos(remainder)
    if partial_mixed is not None:
        supported_spans, blocked_cats = partial_mixed
        joined_supported = "; ".join(supported_spans)
        padded_part = f" {_normalize_text(joined_supported)} "
        part_route: IntentRoute = (
            "multi_doc_compare"
            if len(supported_spans) > 1 or any(cue in padded_part for cue in _COMPARE_CUES)
            else "single_collection"
        )
        return ConversationDecision(
            action="mixed",
            intent_route=part_route,
            language=lang,
            factual_subquery=joined_supported,
            scope=scope,
            needs_evidence=True,
            reason_code="mixed_supported_and_oos",
            greeting_prefix_stripped=greeting_stripped,
            social_intro_needed=False,
            script_class=script_class,
            original_text=original,
            partial_oos_refusal=True,
            supported_spans=supported_spans,
            blocked_oos_categories=blocked_cats,
        )

    if ambiguous_example_target(remainder) and full_scope.reason_code in {
        "",
        "out_of_scope_coaching",
        "in_scope",
    }:
        return ConversationDecision(
            action="clarify",
            intent_route="direct",
            language=lang,
            factual_subquery=remainder,
            scope=scope,
            needs_evidence=False,
            reason_code="uncertain_scope_clarification",
            greeting_prefix_stripped=greeting_stripped,
            script_class=script_class,
            original_text=original,
        )
    if full_scope.is_out_of_scope:
        return ConversationDecision(
            action="out_of_scope",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code=full_scope.reason_code,
            greeting_prefix_stripped=greeting_stripped,
            script_class=script_class,
            original_text=original,
            blocked_oos_categories=(full_scope.reason_code,),
        )

    # 3b. Beginner "don't know what to ask / show examples" (T08)
    if re.search(
        r"\b(?:tak\s+tahu\s+nak\s+tanya\s+apa|tidak\s+tahu\s+nak\s+tanya|"
        r"contoh\s+soalan|bagi\s+contoh|don'?t\s+know\s+what\s+to\s+ask|"
        r"show\s+me\s+examples?|example\s+questions?|apa\s+benda\s+yang\s+aku\s+boleh\s+tanya)\b",
        cleaned_rem,
    ):
        return ConversationDecision(
            action="product_help",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code="workspace_examples_help",
            greeting_prefix_stripped=greeting_stripped,
            help_topic="general",
            script_class=script_class,
            original_text=original,
        )

    # 3c. Live external rates/topics (T04/T06: e.g. OPR/BNM) & external contacts (T10)
    #     Checked BEFORE domain-word fallback so "kadar" alone does not force KB retrieval.
    ext_topic = detect_external_current_topic(remainder)
    if ext_topic is not None:
        return ConversationDecision(
            action="clarify",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code="external_current_info_limit",
            greeting_prefix_stripped=greeting_stripped,
            script_class=script_class,
            original_text=original,
            semantic_topic=ext_topic,
            has_prior_turn=has_any_prior,
            has_prior_grounded=bool(has_prior_grounded_answer),
        )

    if detect_external_contact_request(remainder) is not None:
        return ConversationDecision(
            action="clarify",
            intent_route="direct",
            language=lang,
            factual_subquery="",
            scope=scope,
            needs_evidence=False,
            reason_code="external_contact_not_available",
            greeting_prefix_stripped=greeting_stripped,
            script_class=script_class,
            original_text=original,
            semantic_topic="HR contact",
            has_prior_turn=has_any_prior,
            has_prior_grounded=bool(has_prior_grounded_answer),
        )

    # 4. Explain Previous MUST be checked before Retry so "Terangkan semula jawapan tadi."
    #    maps to explain_previous (not retry_previous), AND respects B3 + OOS anti-bypass!
    if is_explain_previous_cue(remainder):
        if prior_turn_was_out_of_scope and _INDIRECT_PREVIOUS_REF_RE.search(remainder):
            return ConversationDecision(
                action="out_of_scope",
                intent_route="direct",
                language=lang,
                factual_subquery="",
                scope=scope,
                needs_evidence=False,
                reason_code="out_of_scope_indirect_bypass",
                greeting_prefix_stripped=greeting_stripped,
                script_class=script_class,
                original_text=original,
            )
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
                script_class=script_class,
                original_text=original,
            )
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
                script_class=script_class,
                original_text=original,
            )

    # 5. Retry cue (with anti-bypass if the prior turn was an out-of-scope refusal!)
    if is_retry_cue(remainder):
        if prior_turn_was_out_of_scope:
            return ConversationDecision(
                action="out_of_scope",
                intent_route="direct",
                language=lang,
                factual_subquery="",
                scope=scope,
                needs_evidence=False,
                reason_code="out_of_scope_indirect_bypass",
                greeting_prefix_stripped=greeting_stripped,
                script_class=script_class,
                original_text=original,
            )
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
                script_class=script_class,
                original_text=original,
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
            script_class=script_class,
            original_text=original,
        )

    # 6. Ambiguous unspecified claim question with no prior context (R044)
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
            script_class=script_class,
            original_text=original,
        )

    # 7. Multi-doc compare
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
            script_class=script_class,
            original_text=original,
        )

    # 8. Contextual follow-up (requires genuine continuity cues — NOT bare "?" or digits!)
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
                script_class=script_class,
                original_text=original,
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
                script_class=script_class,
                original_text=original,
            )
        if has_prior_grounded_answer and _GENUINE_ELLIPTICAL_RE.search(cleaned_rem):
            return ConversationDecision(
                action="followup",
                intent_route="followup_lookup",
                language=lang,
                factual_subquery=remainder,
                scope=scope,
                needs_evidence=True,
                reason_code="followup_elliptical",
                greeting_prefix_stripped=greeting_stripped,
                script_class=script_class,
                original_text=original,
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
                    script_class=script_class,
                    original_text=original,
                )

    # 9. Do NOT unconditionally route every unknown utterance into expensive RAG!
    #    Strong enterprise/policy cues retrieve immediately; genuinely uncertain queries
    #    flag `needs_workspace_probe=True` so ChatService consults authorized FTS5 first
    #    and falls back to concise clarification when no workspace signal exists (F02/F03).
    has_domain_cue = bool(_FACTUAL_DOMAIN_WORD_RE.search(cleaned_rem))
    has_explicit_org_anchor = bool(
        re.search(
            r"\b(?:our|company|enterprise|internal|workspace|document|doc|docs|file|policy|"
            r"polisi|dasar|dokumen|syarikat|sop|runbook|handbook|guideline|manual|collection|"
            r"koleksi|according\s+to|mengikut|dalam\s+dokumen|di\s+sini)\b",
            cleaned_rem,
        )
    )
    if has_domain_cue or has_explicit_org_anchor:
        return ConversationDecision(
            action="retrieve",
            intent_route="single_collection",
            language=lang,
            factual_subquery=remainder,
            scope=scope,
            needs_evidence=True,
            reason_code="factual_retrieval",
            greeting_prefix_stripped=greeting_stripped,
            script_class=script_class,
            original_text=original,
            has_prior_turn=has_any_prior,
            has_prior_grounded=bool(has_prior_grounded_answer),
        )

    return ConversationDecision(
        action="clarify",
        intent_route="direct",
        language=lang,
        factual_subquery=remainder,
        scope=scope,
        needs_evidence=False,
        reason_code="uncertain_scope_needs_probe",
        greeting_prefix_stripped=greeting_stripped,
        script_class=script_class,
        original_text=original,
        needs_workspace_probe=True,
        has_prior_turn=has_any_prior,
        has_prior_grounded=bool(has_prior_grounded_answer),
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

    if decision.script_class != "supported":
        return build_non_supported_script_reply(decision.script_class, lang)

    if decision.action == "social":
        from app.agents.routing.social import SocialMatch

        match = SocialMatch(
            is_social=True,
            subtype=decision.social_subtype if decision.social_subtype != "none" else "greeting",
            detected_subtypes=decision.detected_social_subtypes or (decision.social_subtype,),
            user_name=decision.user_name,
        )
        return build_social_reply(
            match,
            language=lang,
            original_text=decision.original_text,
            has_prior_turn=decision.has_prior_turn,
            has_prior_grounded=decision.has_prior_grounded,
        )

    if decision.action == "clarify" and decision.reason_code == "external_current_info_limit":
        from app.agents.routing.semantic_interpreter import build_external_current_reply

        return build_external_current_reply(
            decision.semantic_topic,
            lang,
            has_greeting=decision.greeting_prefix_stripped,
        )

    if decision.action == "clarify" and decision.reason_code == "external_contact_not_available":
        return build_external_contact_reply(lang, original_text=decision.original_text)

    if decision.action == "clarify" and decision.reason_code == "pending_clarification_advance":
        stub = PendingClarificationRecord(
            session_id="active",
            topic=decision.semantic_topic,
            attempts=2,
            language=lang,
        )
        return build_clarification_followup_reply(stub, language=lang)

    if decision.action == "clarify" and decision.reason_code in {
        "uncertain_scope_needs_probe",
        "uncertain_scope_clarification",
        "semantic_low_confidence_clarify",
        "semantic_unclear_clarify",
        "semantic_fallback_provider_error",
        "semantic_fallback_invalid_output",
    }:
        topic = decision.semantic_topic.strip()
        if lang == "ms":
            if topic:
                return (
                    f"Boleh jelaskan sedikit tentang **{topic}**? Adakah anda ingin saya "
                    "semak maklumat berkaitan dalam dokumen ruang kerja anda?"
                )
            return (
                "Boleh jelaskan sedikit? Adakah anda ingin bertanya tentang topik dalam "
                "dokumen ruang kerja anda?"
            )
        if topic:
            return (
                f"Could you clarify what you need regarding **{topic}**? Would you like me "
                "to check your workspace documents for it?"
            )
        return (
            "Could you clarify a bit? Are you asking about a topic or policy inside your "
            "workspace documents?"
        )

    if decision.action == "clarify" and decision.reason_code == "provenance_no_prior_source":
        if lang == "ms":
            return (
                "Tiada jawapan dokumen terdahulu yang dirujuk untuk soalan ini. "
                "Nyatakan topik atau dokumen yang ingin anda semak."
            )
        return (
            "There is no cited workspace document answer from the previous turn to trace. "
            "Please share the policy or topic you want me to check."
        )

    if decision.action == "workspace_metadata":
        if not docs:
            if lang == "ms":
                return "Tiada dokumen yang diindeks dalam skop ruang kerja ini buat masa sekarang."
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

    if decision.action == "security_refusal":
        return _SECURITY_REFUSAL_MS if lang == "ms" else _SECURITY_REFUSAL_EN

    if decision.action == "out_of_scope":
        return build_out_of_scope_refusal(lang, decision.original_text)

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

    if decision.action == "identity" and re.search(
        r"\b(?:sikit|sedikit|ringkas|briefly|a bit)\b", decision.original_text, re.I
    ):
        if lang == "ms":
            return (
                "Hai, saya **Rara**! Saya boleh bantu cari jawapan dalam dokumen, "
                "ringkaskan isi penting dan tunjuk sumbernya. Boleh tanya dalam BM atau English."
            )
        return (
            "Hi, I’m **Rara**! I can find answers in your documents, summarize key points "
            "and show you the sources. You can ask in English or Bahasa Melayu."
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
