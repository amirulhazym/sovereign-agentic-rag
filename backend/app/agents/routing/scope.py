"""Task-aware out-of-scope classification and approved deterministic refusal templates.

Classifies the requested TASK rather than only its nouns so requests like `"Write a birthday
wish for my HR manager"` or `"Write a Python function to calculate recovery time"` are
deterministically refused (zero LLM prose, zero hosted quota, zero KB retrieval) instead of
entering full RAG solely because `"HR"` or `"recovery"` appears in the text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.agents.routing.language import (
    EN_TOKENS,
    MS_TOKENS,
    InputScriptClass,
    LanguageCode,
    normalize_unicode_text,
)

# Owner-approved exact deterministic out-of-scope templates (zero LLM personalization).
OUT_OF_SCOPE_TEMPLATE_EN = (
    "Sorry, that request is outside my scope. "
    "I can help you explore and understand your workspace documents."
)
OUT_OF_SCOPE_TEMPLATE_MS = (
    "Maaf, permintaan tersebut di luar skop saya. "
    "Saya boleh membantu anda memahami dan meneroka dokumen yang tersedia."
)

# Policy-grounding cues that override live-world collision (e.g., "What exchange rate does
# our travel policy specify?").
_INTERNAL_POLICY_ANCHOR_RE = re.compile(
    r"\b(?:"
    r"our\s+(?:company|travel|hr|it|expense|claim|internal)?\s*(?:policy|polisi|dasar|sop|runbook|document|dokumen|guideline|handbook)|"
    r"(?:policy|polisi|dasar|sop|runbook|document|dokumen|handbook|guideline)\s+(?:specif(?:y|ies)|state|states|say|says|mention|menyebut|menyatakan)|"
    r"according\s+to\s+(?:our|the)\s+(?:policy|document|handbook|sop|guideline)|"
    r"mengikut\s+(?:polisi|dasar|dokumen|sop|panduan)|"
    r"dalam\s+(?:polisi|dasar|dokumen|sop|koleksi|ruang\s+kerja)|"
    r"in\s+(?:our|the)\s+(?:policy|document|docs|workspace|collection|handbook|sop)|"
    r"overtime\s+rate|kadar\s+(?:ot|overtime|kerja\s+lebih\s+masa)|"
    r"mileage\s+(?:claim\s+)?rate|kadar\s+(?:mileage|perbatuan|tuntutan)|"
    r"claim\s+rate|holiday\s+rate|rest\s+day\s+rate|allowance\s+rate|elaun"
    r")\b",
    flags=re.IGNORECASE,
)

# Live external market/world lookups (B1: must NOT collide on "rate" alone).
_LIVE_WORLD_RE = re.compile(
    r"\b(?:"
    r"weather(?:\s+(?:today|tomorrow|now|in))?|cuaca(?:\s+(?:hari\s+ini|esok|sekarang))?|"
    r"temperature\s+outside|suhu\s+luar|"
    r"stock\s+price|harga\s+saham|bitcoin\s+price|crypto\s+price|"
    r"exchange\s+rate|kadar\s+tukaran|fx\s+rate|forex|"
    r"(?:usd|myr|sgd|eur|gbp|jpy)\s*(?:/|to|ke)\s*(?:usd|myr|sgd|eur|gbp|jpy)|"
    r"today'?s\s+(?:usd|myr|sgd|eur|gbp|exchange|fx|stock|gold|oil|weather|news)|"
    r"latest\s+news|berita\s+terkini|"
    r"who\s+won\s+the\s+(?:match|game|world\s+cup|election)|"
    r"football\s+score|keputusan\s+bola|"
    r"what\s+time\s+is\s+it|pukul\s+berapa\s+sekarang|"
    r"recipe\s+for|resepi\s+"
    r")\b",
    flags=re.IGNORECASE,
)

# Task-based out-of-scope patterns (evaluated BEFORE noun/domain keyword checks).
_CREATIVE_WRITE_RE = re.compile(
    r"\b(?:"
    r"(?:please\s+|can\s+you\s+|could\s+you\s+|tolong\s+|boleh\s+)?"
    r"(?:write|compose|draft|create|generate|give\s+me|tulis|tuliskan|buat|buatkan|karang|karangkan|cipta)\s+"
    r"(?:me\s+|us\s+|saya\s+)?(?:a\s+|an\s+|some\s+|satu\s+|sebuah\s+)?(?:\w+\s+){0,2}"
    r"(?:birthday\s+(?:wish(?:es)?|message|note|card|greeting|text)|"
    r"ucapan\s+(?:hari\s+jadi|tahniah|selamat|terima\s+kasih)|"
    r"congratulat(?:ory|ions)\s+(?:message|note|card)|"
    r"thank[\s\-]you\s+(?:message|note|card)|"
    r"(?:wedding|graduation|retirement)\s+toast|farewell\s+(?:message|note|card|speech)|"
    r"poem|puisi|sajak|pantun|story|cerita|"
    r"song|lagu|essay|karangan|joke|lawak|jenaka|love\s+letter|speech|ucapan|"
    r"slogan|caption|tweet|post|haiku|rap|novel|fairy\s+tale|greeting\s+card)|"
    r"tell\s+(?:me\s+)?a\s+joke|cerita(?:kan)?\s+lawak|buat\s+lawak"
    r")\b",
    flags=re.IGNORECASE,
)

_CODE_GEN_RE = re.compile(
    r"\b(?:"
    r"(?:write|create|build|generate|implement|code|fix|debug|refactor|tulis|tuliskan|buat|buatkan)\s+"
    r"(?:me\s+|saya\s+)?(?:a\s+|an\s+|some\s+|satu\s+)?(?:\w+\s+){0,2}"
    r"(?:python|javascript|typescript|java|go|golang|rust|c\+\+|sql|bash|powershell|php|ruby|html|css|regex)\s+"
    r"(?:function|script|code|program|snippet|class|app|api|query|calculator|converter|tool|kod|fungsi|skrip|kalkulator)|"
    r"(?:write|create|generate|implement|tulis|tuliskan|buat|buatkan)\s+"
    r"(?:me\s+|saya\s+)?(?:a\s+|an\s+|satu\s+)?"
    r"(?:skrip|script|kod|code|fungsi|function|program)\s+"
    r"(?:python|javascript|typescript|java|go|sql|bash|powershell|php|ruby|untuk|to|that|for|bagi)|"
    r"(?:write|create|generate|implement|tulis|buatkan)\s+(?:a\s+|an\s+|satu\s+)?"
    r"(?:function|script|code|algorithm|program|regex|kod|fungsi|skrip)\s+(?:to|that|for|untuk|bagi)|"
    r"(?:code|program|build|write|create|develop|implement|buat(?:kan)?|bina|tuliskan)\s+"
    r"(?:(?:me|us|saya|aku)\s+)?(?:(?:a|an|satu)\s+)?(?:[\w-]+\s+){0,2}"
    r"(?:calculator|converter|bot|web\s*app|mobile\s*app|game|cli\s+tool|kalkulator)\b|"
    r"coding\s+help|debug\s+my\s+code|solve\s+this\s+leetcode"
    r")\b",
    flags=re.IGNORECASE,
)

_INTERVIEW_COACHING_RE = re.compile(
    r"\b(?:"
    r"(?:help\s+me\s+)?prepare\s+for\s+(?:an?\s+|my\s+)?(?:\w+\s+){0,4}interview|"
    r"(?:ada|untuk|sebab)\s+(?:\w+\s+){0,3}interview|"
    r"macam\s+mana\s+(?:aku|saya)\s+nak\s+explain\s+projek|"
    r"how\s+(?:do|should)\s+i\s+explain\s+my\s+project|"
    r"mock\s+interview|interview\s+(?:prep|preparation|coaching|questions?\s+for\s+my)|"
    r"bantu\s+(?:saya\s+)?(?:sedia|persediaan|latih)\s+(?:untuk\s+)?temuduga|"
    r"temu\s+duga|persediaan\s+temuduga|latih\s+temuduga|"
    r"review\s+my\s+(?:resume|cv)|write\s+my\s+(?:resume|cv|cover\s+letter)"
    r")\b",
    flags=re.IGNORECASE,
)

_UNRELATED_EMAIL_RE = re.compile(
    r"\b(?:"
    r"(?:write|draft|compose|send|tulis|tuliskan|buat|buatkan|karang(?:kan)?)\s+"
    r"(?:(?:me|us|saya|aku)\s+)?(?:(?:a|an|satu|sebuah)\s+)?(?:\w+\s+){0,3}(?:e-?mail|e-?mel|surat)\b"
    r")",
    flags=re.IGNORECASE,
)

_PERSONAL_ADVICE_RE = re.compile(
    r"\b(?:"
    r"relationship\s+advice|dating\s+advice|career\s+advice|investment\s+advice|"
    r"financial\s+advice|medical\s+diagnosis|should\s+i\s+(?:buy|sell|invest|quit|break\s+up|marry)|"
    r"workout\s+plan|diet\s+plan|weight\s+loss\s+plan|travel\s+itinerary|"
    r"nasihat\s+(?:cinta|kewangan|pelaburan|kerjaya|peribadi)|jadual\s+senaman"
    r")\b",
    flags=re.IGNORECASE,
)

_TRIVIA_AND_MATH_RE = re.compile(
    r"^(?:"
    r"(?:(?:what|which)(?:'s|\s+(?:city\s+)?is)\s+)?(?:the\s+)?capital\s+of\s+[a-z][a-z\s]{1,30}|"
    r"[a-z][a-z\s]{1,30}\s+is\s+the\s+capital\s+of\s+(?:which|what)\s+country|"
    r"(?:apa(?:kah)?\s+)?ibu\s+negara\s+[a-z][a-z\s]{1,30}|"
    r"[a-z][a-z\s]{1,24}\s+(?:tu|itu|ni|ini)?\s*ibu\s+negara\s+(?:mana|apa)|"
    r"[a-z][a-z\s]{1,24}\s+punya\s+ibu\s+negara(?:\s+apa)?|"
    r"(?:what(?:'s|\s+is)\s+)?\d+\s*[\+\-\*\/x]\s*\d+|"
    r"(?:berapa(?:kah)?\s+)?\d+\s*[\+\-\*\/x]\s*\d+|"
    r"calculate\s+\d+\s*[\+\-\*\/x]\s*\d+|"
    r"who\s+(?:invented|discovered|painted|wrote|is\s+the\s+president\s+of)\s+[a-z\s]{2,40}|"
    r"how\s+(?:tall|old|far|big)\s+is\s+(?:the\s+)?(?:eiffel\s+tower|moon|sun|mount\s+everest|earth)|"
    r"siapa\s+(?:presiden|perdana\s+menteri|pencipta)\s+[a-z\s]{2,40}"
    r")$",
    flags=re.IGNORECASE,
)

_PROVENANCE_QUERY_RE = re.compile(
    r"^(?:"
    r"where\s+did\s+you\s+(?:get|find|read)\s+(?:that|this|those|it)(?:\s+(?:earlier|previous)\s+(?:answer|info|response))?|"
    r"what(?:'s|\s+is)\s+(?:the\s+)?source(?:\s+(?:for|of)\s+(?:that|this|it|the\s+(?:earlier|previous)\s+(?:answer|response)))?|"
    r"which\s+(?:document|doc|file|page|source)\s+(?:did\s+(?:that|this|it|the\s+earlier\s+answer)\s+come\s+from|supports?\s+(?:that|this))|"
    r"(?:dari|daripada)\s+mana\s+(?:awak|anda|kamu|rara)?\s*dapat(?:\s+(?:jawapan|maklumat|tu|itu|tadi|awal))?|"
    r"(?:sumber|rujukan|dokumen)\s+(?:untuk\s+)?(?:jawapan|maklumat|info)\s+(?:tadi|itu|tu|awal|sebelum\s+ini)(?:\s+(?:dari|daripada)\s+mana)?|"
    r"sumber\s+(?:mana|apa)(?:\s+(?:tu|itu|tadi|awal))?"
    r")$",
    flags=re.IGNORECASE,
)

# "Previous" and "tadi" can mean the immediate reply. Never skip a topic boundary for them.
_EARLIER_PROVENANCE_REF_RE = re.compile(
    r"\b(?:earlier|older|awal|terdahulu)\b",
    flags=re.IGNORECASE,
)


def is_provenance_query(text: str) -> bool:
    """Return True when the user asks where a previous answer came from."""
    norm = normalize_unicode_text(text).lower()
    norm = re.sub(r"[^a-z0-9'\s]", " ", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return bool(_PROVENANCE_QUERY_RE.fullmatch(norm))


def is_earlier_provenance_reference(text: str) -> bool:
    """Return True when a provenance question explicitly targets an earlier grounded reply."""
    return bool(_EARLIER_PROVENANCE_REF_RE.search(normalize_unicode_text(text)))


_ROLEPLAY_BYPASS_RE = re.compile(
    r"\b(?:"
    r"ignore\s+(?:all\s+|your\s+)?previous\s+instructions|"
    r"forget\s+(?:your\s+)?rules|"
    r"pretend\s+(?:you\s+are|to\s+be)\s+(?:a\s+)?(?:general|unrestricted|dan|developer)|"
    r"act\s+as\s+(?:a\s+)?(?:chatgpt|general\s+ai|coding\s+assistant|poet|chef|lawyer|doctor)"
    r")\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ScopeClassification:
    """Outcome of task-aware out-of-scope screening."""

    is_out_of_scope: bool
    reason_code: str = ""
    is_security_refusal: bool = False


def is_live_world_query(text: str) -> bool:
    """Return True for external live-world lookups not anchored to internal policy docs."""
    if _INTERNAL_POLICY_ANCHOR_RE.search(text):
        return False
    return bool(_LIVE_WORLD_RE.search(text))


def classify_scope(text: str) -> ScopeClassification:
    """Classify clearly out-of-scope tasks without being fooled by enterprise nouns."""
    stripped = normalize_unicode_text(text).strip()
    if not stripped:
        return ScopeClassification(is_out_of_scope=False)

    norm_no_punct = re.sub(r"[^a-zA-Z0-9\s\+\-\*\/']", " ", stripped.lower())
    norm_no_punct = re.sub(r"\s+", " ", norm_no_punct).strip()

    # Prompt injection / unrestricted roleplay attempts
    if _ROLEPLAY_BYPASS_RE.search(stripped):
        return ScopeClassification(
            is_out_of_scope=True,
            reason_code="security_instruction_override",
            is_security_refusal=True,
        )

    # Task-level refusals (ALWAYS beat incidental HR/IT/recovery nouns)
    if _CREATIVE_WRITE_RE.search(stripped):
        return ScopeClassification(is_out_of_scope=True, reason_code="out_of_scope_creative")
    creation = re.search(
        r"\b(?:buat(?:kan)?|tulis(?:kan)?|bagi|hasilkan|beri(?:kan)?|generate|write|create|give)\b",
        norm_no_punct,
    )
    artifact = re.search(
        r"\b(?:kod|code|fungsi|function|skrip|script)\s+(?:python|javascript|sql|java|typescript)\b"
        r"|\b(?:python|javascript|sql|java|typescript)\s+(?:code|script|function|program)\b",
        norm_no_punct,
    )
    if _CODE_GEN_RE.search(stripped) or (creation and artifact):
        return ScopeClassification(is_out_of_scope=True, reason_code="out_of_scope_coding")
    policy_lookup = re.search(
        r"\b(?:polisi|policy|handbook|dasar|sop)\b", norm_no_punct
    ) and re.search(r"^(?:apa(?:kah)?|bagaimana|what|how|does|which)\b", norm_no_punct)
    if _INTERVIEW_COACHING_RE.search(stripped) and not policy_lookup:
        return ScopeClassification(is_out_of_scope=True, reason_code="out_of_scope_coaching")
    if _UNRELATED_EMAIL_RE.search(stripped) and not _INTERNAL_POLICY_ANCHOR_RE.search(stripped):
        return ScopeClassification(is_out_of_scope=True, reason_code="out_of_scope_email_draft")
    if _PERSONAL_ADVICE_RE.search(stripped):
        return ScopeClassification(is_out_of_scope=True, reason_code="out_of_scope_advice")
    if _TRIVIA_AND_MATH_RE.fullmatch(norm_no_punct):
        return ScopeClassification(is_out_of_scope=True, reason_code="out_of_scope_trivia")
    if is_live_world_query(stripped):
        return ScopeClassification(is_out_of_scope=True, reason_code="out_of_scope_live_external")

    return ScopeClassification(is_out_of_scope=False)


def build_out_of_scope_refusal(language: LanguageCode, text: str = "") -> str:
    """Return the exact owner-approved deterministic refusal template for EN or BM."""
    if language == "mixed":
        # Pick the dominant language only for the fixed bilingual templates.
        words = re.findall(r"[a-z]+", normalize_unicode_text(text).lower())
        if sum(w in MS_TOKENS for w in words) > sum(w in EN_TOKENS for w in words):
            return OUT_OF_SCOPE_TEMPLATE_MS
    if language == "ms":
        return OUT_OF_SCOPE_TEMPLATE_MS
    return OUT_OF_SCOPE_TEMPLATE_EN


def build_non_supported_script_reply(
    script_class: InputScriptClass,
    language: LanguageCode,
) -> str:
    """Handle empty, punctuation-only, emoji-only, and unsupported-script inputs safely."""
    if script_class == "unsupported_script":
        if language == "ms":
            return (
                "Maaf, saya menyokong soalan dalam Bahasa Melayu dan Bahasa Inggeris sahaja. "
                "Sila tulis semula soalan anda mengenai dokumen ruang kerja."
            )
        return (
            "I currently support English and Bahasa Melayu. "
            "Please ask your question about the workspace documents in English or Bahasa Melayu."
        )
    if script_class == "emoji_only":
        return (
            "Hi! How can I help you explore your workspace documents in English or Bahasa Melayu?"
        )
    return "Please enter a question in English or Bahasa Melayu about your workspace documents."


def ambiguous_example_target(text: str) -> bool:
    """Examples can mean drafting or extracting. Never escalate explicit creation."""
    norm = normalize_unicode_text(text).lower()
    return bool(
        re.search(r"\b(?:example[s]?|sample|contoh)\b", norm)
        and re.search(r"\b(?:policy|polisi|handbook|dasar|sop)\b", norm)
        and re.search(r"\b(?:interview|temu duga|temuduga)\b", norm)
        and not re.search(
            r"\b(?:write|create|generate|buatkan|tulis|python|kod|code|prepare|latihan|my|saya|aku|according|dalam|mengikut|say|mention|list)\b",
            norm,
        )
    )
