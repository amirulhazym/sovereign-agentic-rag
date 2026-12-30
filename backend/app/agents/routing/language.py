"""Deterministic language detection and input-script safety classification (EN / BM / rojak).

Prevents non-ASCII inputs (emoji-only, punctuation-only, CJK/unsupported scripts) from being
silently misclassified as greetings, and detects Malaysian workplace code-switching accurately
without defaulting Malay social phrases to English.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

InputScriptClass = Literal[
    "empty",
    "punctuation_only",
    "emoji_only",
    "unsupported_script",
    "supported",
]

LanguageCode = Literal["en", "ms", "mixed"]

_UNICODE_PUNCT_TRANSLATE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u02bc": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


def normalize_unicode_text(text: str) -> str:
    """Normalize smart apostrophes, quotes, ellipses, and dashes to plain ASCII equivalents."""
    return text.translate(_UNICODE_PUNCT_TRANSLATE)

# Strong Bahasa Melayu lexical markers including social, colloquial, and workplace terms.
MS_TOKENS = frozenset(
    {
        "apa",
        "apakah",
        "assalamualaikum",
        "assalamu",
        "alaikum",
        "waalaikumussalam",
        "bagaimana",
        "bagi",
        "banyak",
        "bayaran",
        "bantu",
        "berapakah",
        "berapa",
        "berkenalan",
        "berkhidmat",
        "bila",
        "boleh",
        "bolehkah",
        "buat",
        "caruman",
        "cerita",
        "ceritakan",
        "contoh",
        "contohnya",
        "cuba",
        "cuti",
        "dah",
        "dalam",
        "dan",
        "dasar",
        "dengan",
        "dia",
        "dibenarkan",
        "dilarang",
        "dokumen",
        "elaun",
        "faham",
        "fail",
        "fungsi",
        "gaji",
        "gembira",
        "had",
        "hai",
        "hari",
        "helo",
        "huraikan",
        "ialah",
        "ini",
        "itu",
        "jawab",
        "jawapan",
        "jelaskan",
        "jika",
        "jumpa",
        "kadar",
        "kalau",
        "kami",
        "kamu",
        "kasih",
        "kata",
        "kau",
        "kebocoran",
        "kecemasan",
        "kena",
        "kenal",
        "kenapa",
        "kepada",
        "kerja",
        "khabar",
        "koleksi",
        "lagi",
        "laluan",
        "layak",
        "maaf",
        "macam",
        "maksud",
        "maksudnya",
        "mana",
        "mengikut",
        "mesti",
        "minggu",
        "mudah",
        "nak",
        "nombor",
        "nyatakan",
        "pada",
        "pasal",
        "pekerja",
        "perbatuan",
        "peribadi",
        "perkenalan",
        "perlu",
        "polisi",
        "prosedur",
        "pula",
        "pulak",
        "resit",
        "ringkas",
        "ringkaskan",
        "sakit",
        "salam",
        "sama",
        "saya",
        "sejahtera",
        "sejam",
        "sekiranya",
        "selamat",
        "semalam",
        "semula",
        "senarai",
        "senaraikan",
        "siapa",
        "sikit",
        "staf",
        "subsidi",
        "suhu",
        "syarikat",
        "tadi",
        "tahun",
        "tak",
        "takpe",
        "tanya",
        "telefon",
        "tempoh",
        "terangkan",
        "terima",
        "terjemah",
        "terjemahkan",
        "tersebut",
        "tidak",
        "tinggal",
        "tiada",
        "tolong",
        "tq",
        "tu",
        "tuntut",
        "tuntutan",
        "ulang",
        "umum",
        "untuk",
        "wajib",
        "ya",
        "yang",
        "awak",
        "anda",
        "aku",
        "adalah",
        "atau",
        "banding",
        "bandingkan",
        "bimbit",
        "harga",
        "langganan",
        "oklah",
        "okaylah",
        "xpe",
        "takpela",
        "terima kasih",
        "buatkan",
        "tuliskan",
        "tulis",
        "karangkan",
        "karang",
        "skrip",
        "kira",
        "bos",
        "jepun",
        "ibu",
        "negara",
        "punya",
        "ni",
        "saja",
        "sebenarnya",
        "aplikasi",
        "tengah",
        "rasa",
        "projek",
        "sebab",
    }
)

# High-signal English tokens including conversational and enterprise policy words.
EN_TOKENS = frozenset(
    {
        "about",
        "after",
        "again",
        "afternoon",
        "allowance",
        "and",
        "annual",
        "answer",
        "approval",
        "are",
        "before",
        "between",
        "birthday",
        "bye",
        "can",
        "capital",
        "capacity",
        "check",
        "claim",
        "company",
        "compare",
        "compliance",
        "confused",
        "continuity",
        "could",
        "data",
        "deadline",
        "describe",
        "do",
        "does",
        "drive",
        "during",
        "email",
        "employee",
        "error",
        "evening",
        "example",
        "exchange",
        "explain",
        "failover",
        "fencing",
        "firmware",
        "for",
        "from",
        "function",
        "give",
        "good",
        "goodbye",
        "hello",
        "help",
        "hey",
        "hi",
        "holiday",
        "hot",
        "hotel",
        "how",
        "interview",
        "is",
        "it",
        "its",
        "joke",
        "later",
        "leave",
        "limit",
        "limits",
        "list",
        "me",
        "mean",
        "means",
        "meet",
        "mileage",
        "mobile",
        "mode",
        "morning",
        "must",
        "my",
        "name",
        "nice",
        "number",
        "of",
        "okay",
        "our",
        "outstation",
        "overtime",
        "password",
        "permitted",
        "personal",
        "phone",
        "plain",
        "please",
        "policy",
        "portal",
        "prepare",
        "previous",
        "public",
        "python",
        "quorum",
        "rate",
        "reboot",
        "receipt",
        "recovery",
        "redo",
        "replacement",
        "require",
        "response",
        "retry",
        "say",
        "see",
        "server",
        "should",
        "shutdown",
        "sick",
        "simple",
        "simply",
        "storage",
        "summarize",
        "summary",
        "swap",
        "system",
        "targets",
        "tax",
        "tell",
        "temperature",
        "terms",
        "thank",
        "thanks",
        "that",
        "the",
        "their",
        "them",
        "these",
        "they",
        "this",
        "those",
        "to",
        "today",
        "translate",
        "understand",
        "verify",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "wish",
        "with",
        "workloads",
        "write",
        "you",
        "your",
    }
)

# Malay social stems that must bias toward `ms` even when paired with universal English
# acknowledgements like "ok", "thanks", or "good morning".
_STRONG_MS_SOCIAL_PHRASES = (
    "assalamualaikum",
    "assalamu alaikum",
    "salam perkenalan",
    "salam kenal",
    "salam sejahtera",
    "gembira berkenalan",
    "apa khabar",
    "terima kasih",
    "selamat tinggal",
    "jumpa lagi",
    "selamat pagi",
    "selamat petang",
    "selamat malam",
    "selamat tengah hari",
    "nak tanya",
    "dah faham",
    "takpe",
    "terangkan semula",
    "jawapan tadi",
    "yang tadi tu",
    "macam mana",
    "saja nak cuba",
    "fungsi rara",
    "boleh terangkan",
    "terima kasih",
    "ibu negara",
    "ucapan hari jadi",
)

# Unsupported scripts (CJK, Hiragana/Katakana, Hangul, Cyrillic, Thai, Arabic, Hebrew, Indic).
_UNSUPPORTED_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F"
    r"\u1100-\u11FF\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]"
)


def _is_emoji_char(ch: str) -> bool:
    code = ord(ch)
    if code in (0x200D, 0xFE0E, 0xFE0F, 0x20E3):
        return True
    cat = unicodedata.category(ch)
    return cat == "So" or 0x1F000 <= code <= 0x1FAFF


def inspect_input_script(text: str) -> InputScriptClass:
    """Classify empty, punctuation-only, emoji-only, or unsupported-script messages safely."""
    stripped = text.strip()
    if not stripped:
        return "empty"

    has_latin_alnum = any(("a" <= ch.lower() <= "z") or ch.isdigit() for ch in stripped)
    if has_latin_alnum:
        return "supported"

    if _UNSUPPORTED_SCRIPT_RE.search(stripped):
        return "unsupported_script"

    non_ws = [ch for ch in stripped if not ch.isspace()]
    if not non_ws:
        return "empty"

    if all(_is_emoji_char(ch) for ch in non_ws):
        return "emoji_only"

    if all(unicodedata.category(ch).startswith("P") or _is_emoji_char(ch) for ch in non_ws):
        return "punctuation_only"

    return "unsupported_script"


def detect_language(text: str) -> LanguageCode:
    """Detect English, Bahasa Melayu, or Malaysian code-switching without English blind spots."""
    lowered = normalize_unicode_text(text).lower().strip()
    if not lowered:
        return "mixed"

    # Strong Malay greeting/social openers explicitly win over neutral tokens like "ok".
    has_strong_ms_phrase = any(phrase in lowered for phrase in _STRONG_MS_SOCIAL_PHRASES)

    tokens = re.findall(r"[a-z]+", lowered)
    if not tokens:
        return "mixed"

    # Exclude brand/neutral tokens ("rara", "ok", "okay", "hi", "rto", "rpo") from drowning
    # clear Malay cues in short code-switched utterances like "Good morning, nak tanya sikit".
    neutral_social = frozenset({"ok", "okay", "rara", "bot", "ai", "oh", "ah", "um", "uh"})
    ms_hits = sum(1 for tok in tokens if tok in MS_TOKENS and tok not in neutral_social)
    en_hits = sum(1 for tok in tokens if tok in EN_TOKENS and tok not in neutral_social)

    if has_strong_ms_phrase and en_hits == 0:
        return "ms"
    if has_strong_ms_phrase and ms_hits >= en_hits:
        return "ms" if en_hits <= 1 else "mixed"

    # Specific Malay-preferred social mixes like "Thanks, dah faham" or "Good morning, nak tanya"
    total = ms_hits + en_hits
    if total == 0:
        return "mixed"

    if ms_hits >= 1 and en_hits >= 1:
        ratio = min(ms_hits, en_hits) / total
        if ratio >= 0.2:
            return "mixed"

    if ms_hits > en_hits:
        return "ms"
    if en_hits > ms_hits:
        return "en"
    return "mixed"
