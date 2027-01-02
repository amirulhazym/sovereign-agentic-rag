"""Bounded pending clarification state, reviewed acronym glossary, and external-limit checks.

Implements Step 4 of the v3.4.0 plan:
- Persisted `PendingClarificationRecord` keyed by `(workspace_id, visitor_id, session_id)` with
  optimistic `turn_version` guard and expiry.
- Reviewed tentative acronym glossary (e.g. `OPR` -> Overnight Policy Rate) that NEVER invents
  current live rates or unsupported external contacts.
- Clean separation between live external queries (`external_current_info_limit`) and explicit
  workspace document questions (`Dalam dokumen kita ada sebut OPR tak?`).
"""

from __future__ import annotations

import re
import time

from pydantic import BaseModel, ConfigDict, Field

from app.agents.routing.language import LanguageCode

DEFAULT_CLARIFICATION_TTL_SECONDS = 1800.0


class ReviewedAcronymEntry(BaseModel):
    """Single reviewed tentative acronym definition (never live data)."""

    model_config = ConfigDict(frozen=True)

    acronym: str
    expansion: str
    scope_note_en: str
    scope_note_ms: str


_REVIEWED_ACRONYMS: dict[str, ReviewedAcronymEntry] = {
    "OPR": ReviewedAcronymEntry(
        acronym="OPR",
        expansion="Overnight Policy Rate (Bank Negara Malaysia)",
        scope_note_en=(
            "OPR typically refers to Bank Negara Malaysia's Overnight Policy Rate, which is a "
            "live external monetary rate."
        ),
        scope_note_ms=(
            "OPR lazimnya merujuk kepada Overnight Policy Rate (Kadar Dasar Semalaman) Bank "
            "Negara Malaysia, iaitu kadar luaran masa nyata."
        ),
    ),
    "BNM": ReviewedAcronymEntry(
        acronym="BNM",
        expansion="Bank Negara Malaysia",
        scope_note_en="BNM refers to Bank Negara Malaysia (central bank).",
        scope_note_ms="BNM merujuk kepada Bank Negara Malaysia.",
    ),
    "SBR": ReviewedAcronymEntry(
        acronym="SBR",
        expansion="Standardised Base Rate",
        scope_note_en="SBR typically refers to Malaysia's Standardised Base Rate linked to OPR.",
        scope_note_ms=(
            "SBR lazimnya merujuk kepada Standardised Base Rate (Kadar Asas Standard) yang "
            "berkait dengan OPR."
        ),
    ),
}

_WORKSPACE_DOC_ANCHOR_RE = re.compile(
    r"\b(?:dalam\s+dokumen|dokumen\s+(?:kita|kami|ini|ruang\s+kerja|syarikat)|"
    r"polisi\s+(?:kita|kami|syarikat)|dasar\s+(?:kita|kami|syarikat)|"
    r"in\s+(?:our|the|this)\s+(?:document|documents|docs|policy|policies|workspace|sop|runbook)|"
    r"our\s+(?:documents|docs|policy|policies|workspace|files)|"
    r"according\s+to\s+(?:our|the)\s+(?:doc|document|policy|sop|runbook)|"
    r"mengikut\s+(?:dokumen|polisi|dasar|sop))\b",
    flags=re.IGNORECASE,
)

# Allow bounded document titles between the workspace cue and the source type.
# "Policy rate" is a financial term, not a policy document.
_NAMED_SOURCE_RE = re.compile(
    r"\b(?:documents?|docs?|policy|policies|manuals?|handbooks?|sops?|runbooks?)\s+"
    r"(?:mentions?|covers?|discuss(?:es)?|references?|includes?)\b|"
    r"\b(?:our|in\s+(?:the|this)|according\s+to\s+the)\s+(?:[\w-]+\s+){0,4}"
    r"(?:documents?|docs?|polic(?:y|ies)(?!\s+rates?\b)|manuals?|handbooks?|sops?|runbooks?)\b"
    r"|\b(?:polisi|dokumen|manual|panduan|sop)\s+(?:[\w-]+\s+){0,4}"
    r"(?:kita|kami|syarikat|menyebut|sebut|menyatakan|menerangkan)\b",
    re.IGNORECASE,
)

_LIVE_EXTERNAL_FINANCIAL_RE = re.compile(
    r"\b(?:opr|overnight\s+policy\s+rate|bank\s+negara(?:\s+malaysia)?|bnm|"
    r"kadar\s+faedah\s+(?:semasa|terkini)|current\s+interest\s+rate|"
    r"exchange\s+rate\s+(?:today|now|current)|kadar\s+tukaran\s+(?:semasa|terkini)|"
    r"harga\s+emas\s+(?:hari\s+ini|terkini)|weather\s+today|cuaca\s+hari\s+ini)\b",
    flags=re.IGNORECASE,
)

_EXTERNAL_CONTACT_RE = re.compile(
    r"\b(?:nombor\s+(?:telefon|tel|phone|hr|pejabat|customer\s+service|khidmat\s+pelanggan)|"
    r"phone\s+number|contact\s+number|hotline|email\s+address\s+of|emel\s+hr|"
    r"no\.?\s*tel(?:efon)?\s*hr)\b",
    flags=re.IGNORECASE,
)


class PendingClarificationRecord(BaseModel):
    """Persisted bounded clarification state scoped to (workspace, visitor, session)."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str = "default"
    visitor_id: str = ""
    session_id: str
    topic: str = Field(default="", max_length=120)
    missing_detail: str = Field(default="", max_length=240)
    origin_message_id: str = ""
    attempts: int = Field(default=1, ge=1, le=5)
    language: LanguageCode = "en"
    turn_version: int = Field(default=1, ge=1)
    collection_scope: str = "auto"
    expires_at_epoch: float = Field(
        default_factory=lambda: time.time() + DEFAULT_CLARIFICATION_TTL_SECONDS
    )


def lookup_reviewed_acronym(text: str) -> ReviewedAcronymEntry | None:
    """Return a reviewed tentative acronym entry if a standalone acronym appears in `text`."""
    tokens = re.findall(r"\b[A-Za-z]{2,8}\b", text)
    for tok in tokens:
        entry = _REVIEWED_ACRONYMS.get(tok.upper())
        if entry is not None:
            return entry
    return None


def has_explicit_workspace_doc_anchor(text: str) -> bool:
    """Return True only when the user explicitly asks to check workspace documents/policies."""
    return bool(_WORKSPACE_DOC_ANCHOR_RE.search(text))


def detect_external_current_topic(text: str) -> str | None:
    """Identify live/external current-rate topics unless user explicitly asks about docs."""
    if has_explicit_workspace_doc_anchor(text) or _NAMED_SOURCE_RE.search(text):
        return None
    match = _LIVE_EXTERNAL_FINANCIAL_RE.search(text)
    if not match:
        return None
    acr = lookup_reviewed_acronym(text)
    if acr is not None:
        return acr.acronym
    return match.group(0).strip()


def detect_external_contact_request(text: str) -> str | None:
    """Detect HR/company phone/contact lookup requests so Rara never invents contact details."""
    if has_explicit_workspace_doc_anchor(text):
        return None
    if _EXTERNAL_CONTACT_RE.search(text):
        return "contact_lookup"
    return None


def matches_pending_topic(pending: PendingClarificationRecord, user_text: str) -> bool:
    """Return True when the user's follow-up continues the active pending clarification topic."""
    topic = pending.topic.strip().lower()
    lowered = user_text.strip().lower()
    if not topic or not lowered:
        return False
    if re.search(rf"\b{re.escape(topic)}\b", lowered):
        return True
    if any(
        cue in lowered
        for cue in (
            "tahu kan",
            "tau kan",
            "pasal tu",
            "about that",
            "you know",
            "maksud saya",
            "i mean",
            "yang tadi",
        )
    ):
        return True
    return False


def build_external_contact_reply(language: LanguageCode, *, original_text: str = "") -> str:
    """Truthfully decline inventing external/unverified phone numbers or support channels."""
    _ = original_text
    if language == "ms":
        return (
            "Saya tidak mempunyai akses kepada direktori luar dan tidak boleh mencari atau "
            "mengandaikan nombor telefon atau saluran hubungan syarikat/HR. Jika maklumat "
            "hubungan tersebut ada direkodkan dalam dokumen ruang kerja yang dimuat naik, "
            "nyatakan nama dokumen tersebut dan saya boleh menyemaknya."
        )
    return (
        "I do not have access to external directories and cannot look up or invent phone "
        "numbers or company/HR contact channels. If a contact detail is written inside one of "
        "your indexed workspace documents, let me know which document to check."
    )


def build_clarification_followup_reply(
    pending: PendingClarificationRecord,
    *,
    language: LanguageCode,
) -> str:
    """Advance a repeated clarification cleanly without repeating generic boilerplate."""
    topic = pending.topic.strip()
    acr = lookup_reviewed_acronym(topic) if topic else None
    if acr is not None and acr.acronym == "OPR":
        if language in ("ms", "mixed"):
            return (
                "Ya, **OPR** tu **Overnight Policy Rate**, atau Kadar Dasar Semalaman. "
                "Yang saya tak dapat sahkan tadi cuma kadar terkininya."
            )
        return (
            "Yes, **OPR** stands for **Overnight Policy Rate**. "
            "It's the current figure I can't verify here."
        )
    if language == "ms":
        if acr is not None:
            return (
                f"Ya, **{acr.acronym}** lazimnya merujuk kepada **{acr.expansion}**. "
                "Namun saya tidak mempunyai akses kepada kadar semasa masa nyata daripada sumber "
                f"luar. Jika anda mahu saya semak sama ada **{acr.acronym}** disebut dalam "
                "dokumen ruang kerja anda, cuba tanya contohnya: *\"Dalam dokumen kita ada sebut "
                f"{acr.acronym} tak?\"* atau pilih topik daripada dokumen tersedia."
            )
        if topic:
            return (
                f"Untuk topik **{topic}**, saya hanya boleh menjawab maklumat yang terdapat "
                "dalam dokumen ruang kerja anda (bukan data masa nyata luar). Nyatakan dokumen "
                "atau polisi yang ingin disemak, atau taip *\"Ada dokumen apa?\"* untuk melihat "
                "senarai dokumen tersedia."
            )
        return (
            "Saya hanya boleh menjawab berdasarkan dokumen ruang kerja yang diindeks. "
            "Anda boleh taip *\"Ada dokumen apa?\"* untuk melihat senarai dokumen tersedia."
        )
    if acr is not None:
        return (
            f"Yes, **{acr.acronym}** typically stands for **{acr.expansion}**. "
            "However, I do not have access to live external rates or real-time central bank "
            f"updates. If you want me to check whether **{acr.acronym}** appears in your indexed "
            f'workspace documents, try asking: *"Do our workspace documents mention '
            f'{acr.acronym}?"*'
        )
    if topic:
        return (
            f"For **{topic}**, I can only check information written in your authorized workspace "
            "documents (not live external updates). Specify which document or policy you want me "
            "to check, or ask *\"What documents are available?\"*."
        )
    return (
        "I can only answer from your indexed workspace documents. Ask "
        "*\"What documents are available?\"* to see what is covered here."
    )
