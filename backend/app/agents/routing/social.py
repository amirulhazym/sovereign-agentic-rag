"""Full-utterance social intent classification and natural localized reply composition.

Evaluates the COMPLETE utterance before stripping leading greeting wrappers so phrases like
`"Salam perkenalan"` and `"Salam kenal"` stay introductions (never mutilated into factual
queries `"perkenalan"` / `"kenal"`), separates wellbeing/gratitude/farewell/introduction/
opener/acknowledgement subtypes so responses are actually appropriate, and handles compound
social phrases (`S020`, `"Thanks, bye."`, `"Oh okay, takpe. Thanks Rara."`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from app.agents.routing.language import LanguageCode, normalize_unicode_text

SocialSubtype = Literal[
    "none",
    "greeting",
    "introduction",
    "wellbeing",
    "gratitude",
    "farewell",
    "conversation_opener",
    "acknowledgement",
    "compound",
]

# Full-utterance greeting wrapper pattern (ONLY used after full-utterance social checks!).
_LEADING_GREETING_RE = re.compile(
    r"^(?:"
    r"assalamualaikum(?:\s+warahmatullahi\s+wabarakatuh)?|"
    r"assalamu\s*alaikum|"
    r"salam\s+(?:perkenalan|kenal|sejahtera|mesra)|"
    r"salam|"
    r"good\s+(?:morning|afternoon|evening|day)|"
    r"selamat\s+(?:pagi|tengah\s+hari|petang|malam)|"
    r"hi+|hello+|hey+|hai+|helo+|yo+"
    r")"
    r"(?:\s+(?:there|everyone|team|bot|assistant|ai|rara|friend|bro|sis|awak|anda|semua))?"
    r"(?:[\s,!.:;\-]+|$)",
    flags=re.IGNORECASE,
)

# Standalone social segments that can also appear in compound utterances (split by , . ; ! ? and)
_SEGMENT_RULES: tuple[tuple[SocialSubtype, re.Pattern[str]], ...] = (
    (
        "introduction",
        re.compile(
            r"^(?:"
            r"(?:salam\s+(?:perkenalan|kenal)|gembira\s+berkenalan|seronok\s+berkenalan|"
            r"selamat\s+berkenalan)|"
            r"(?:nice|pleased|great|good)\s+to\s+meet\s+you(?:\s+(?:too|rara))?|"
            r"(?:my\s+name\s+is|i\s+am|i'?m|call\s+me)\s+[a-z][a-z'\-]{0,30}(?:\s+[a-z][a-z'\-]{0,30})?|"
            r"(?:nama\s+saya|saya\s+(?:ialah|adalah)|saya|aku)\s+[a-z][a-z'\-]{0,30}"
            r")$",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "wellbeing",
        re.compile(
            r"^(?:"
            r"apa\s+khabar(?:\s+(?:awak|anda|kamu|kau|rara|bot|semua))?"
            r"(?:\s+(?:hari\s+(?:ini|ni)|sekarang|skrg|harini|tadi))?"
            r"(?:\s+(?:awak|anda|kamu|rara|semua))?|"
            r"khabar\s+(?:baik|macam\s+mana)(?:\s+(?:ke|awak|anda|kamu|rara|hari\s+(?:ini|ni)))?|"
            r"how(?:'re|\s+are)\s+(?:you|u)(?:\s+(?:rara|bot))?"
            r"(?:\s+(?:doing|holding\s+up|getting\s+on))?"
            r"(?:\s+(?:today|tonight|this\s+(?:morning|afternoon|evening)|right\s+now|now))?"
            r"(?:\s+(?:rara|bot))?|"
            r"how\s+(?:is\s+it\s+going(?:\s+(?:today|rara))?|(?:r|are)\s+u(?:\s+doing)?(?:\s+today)?)|"
            r"how'?s\s+(?:it\s+going|everything|your\s+day)(?:\s+(?:today|rara))?|"
            r"hope\s+(?:you|u)\s+(?:are|'re|re)\s+(?:doing\s+)?well(?:\s+today)?"
            r")$",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "farewell",
        re.compile(
            r"^(?:"
            r"good\s*bye|bye(?:\s+bye)?|see\s+(?:you|ya)(?:\s+(?:soon|later|around|tomorrow|next\s+time))?|"
            r"take\s+care|have\s+a\s+(?:nice|good|great)\s+(?:day|evening|weekend)|"
            r"catch\s+you\s+later|talk\s+(?:to\s+you\s+)?later|ttyl|"
            r"selamat\s+tinggal|jumpa\s+lagi|hati\s+hati|jaga\s+diri|assalamualaikum\s+bye"
            r")(?:\s+(?:rara|bot|assistant|awak|anda))?$",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "gratitude",
        re.compile(
            r"^(?:"
            r"(?:oh\s+|okay\s+|ok\s+)?thanks?(?:\s+(?:for\s+(?:your\s+|the\s+)?(?:help|info|answer|reply|time|assistance)|"
            r"for\s+(?:helping|assisting|explaining|checking)(?:\s+(?:me|us|out))?(?:\s+(?:today|earlier|just\s+now|so\s+far))?|"
            r"a\s+lot|so\s+much|very\s+much|again|bot|assistant|rara|ya))?(?:\s+(?:today|again|so\s+much|rara))?|"
            r"(?:oh\s+|okay\s+|ok\s+)?thank\s+you(?:\s+(?:for\s+(?:your\s+|the\s+)?(?:help|info|answer|reply|time|assistance)|"
            r"for\s+(?:helping|assisting|explaining|checking)(?:\s+(?:me|us|out))?(?:\s+(?:today|earlier|just\s+now|so\s+far))?|"
            r"so\s+much|very\s+much|again|bot|assistant|rara|ya))?(?:\s+(?:today|again|so\s+much|rara))?|"
            r"(?:oh\s+|okay\s+|ok\s+)?terima\s+kasih(?:\s+(?:banyak(?:\s+banyak)?|atas\s+bantuan|sebab\s+bantu(?:\s+saya)?|ya|awak|anda|rara|hari\s+ini))?|"
            r"tq(?:vm)?|ty(?:sm)?|appreciate\s+it|much\s+appreciated"
            r")$",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "conversation_opener",
        re.compile(
            r"^(?:"
            r"(?:saya\s+|aku\s+)?(?:saja\s+|just\s+)?(?:nak|mahu|ingin)\s+"
            r"(?:tanya|bertanya|cuba(?:\s+(?:aplikasi|app|sistem|ni|ini)(?:\s+(?:ni|ini))?)?)"
            r"(?:\s+(?:sikit|satu\s+soalan|soalan|sesuatu|kejap|sebenarnya))?|"
            r"(?:just\s+(?:trying|testing|checking)(?:\s+(?:this|the))?(?:\s+(?:app|out|things\s+out))?)|"
            r"boleh\s+(?:saya\s+)?tanya(?:\s+(?:sikit|satu\s+soalan|soalan|sesuatu|kejap))?|"
            r"i\s+(?:have|got)\s+a\s+question|"
            r"(?:may|can|could)\s+i\s+ask(?:\s+(?:something|a\s+question))?|"
            r"quick\s+question|one\s+question|"
            r"(?:boleh\s+)?(?:bantu|tolong)\s+saya\s+kejap|"
            r"ada\s+soalan\s+sikit"
            r")$",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "acknowledgement",
        re.compile(
            r"^(?:"
            r"oh\s+ok(?:ay)?|ok(?:ay)?(?:\s+(?:noted|cool|great|fine|good|lah|la|je|ya|faham|baik))?|"
            r"alright|all\s+right|got\s+it|understood|noted|makes\s+sense|i\s+see|cool|nice|great|"
            r"(?:dah\s+|sudah\s+)?faham|baik(?:lah)?|oklah|okaylah|"
            r"takpe(?:lah)?|tak\s+apa(?:lah)?|xpe(?:lah)?|no\s+worries|no\s+problem|never\s+mind|"
            r"nvm|nevermind|it\s+is\s+okay|its\s+ok(?:ay)?|fine\s+then"
            r")(?:\s+(?:rara|bot|ya|la|lah))?$",
            flags=re.IGNORECASE,
        ),
    ),
    # Match `hari ni` / `harini` only as trailing/modifier forms inside social clauses above.
    # For `greeting` also allow repeated whitespace, casual spelling, and optional modifier.
    (
        "greeting",
        re.compile(
            r"^(?:"
            r"assalamualaikum(?:\s+warahmatullahi\s+wabarakatuh)?|"
            r"assalamu\s*alaikum|waalaikumussalam|"
            r"salam\s+sejahtera|salam|salam\s+mesra|"
            r"good\s+(?:morning|afternoon|evening|day)|"
            r"selamat\s+(?:pagi|tengah\s+hari|tengahari|petang|malam)|"
            r"hi+|hello+|hey+|hai+|helo+|yo+"
            r")(?:\s+(?:there|everyone|team|bot|assistant|ai|rara|friend|bro|sis|awak|anda|kamu|semua))?"
            r"(?:\s+(?:today|rara|again|semua))?$",
            flags=re.IGNORECASE,
        ),
    ),
)

# Priority order when composing a reply for a compound social phrase
_COMPOUND_PRIORITY: tuple[SocialSubtype, ...] = (
    "farewell",
    "introduction",
    "wellbeing",
    "conversation_opener",
    "gratitude",
    "acknowledgement",
    "greeting",
)


@dataclass(frozen=True)
class SocialMatch:
    """Result of full-utterance social classification."""

    is_social: bool
    subtype: SocialSubtype = "none"
    detected_subtypes: tuple[SocialSubtype, ...] = ()
    user_name: str = ""


def _normalize_segment(seg: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9'\s]", " ", seg.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_user_name(text: str) -> str:
    norm = normalize_unicode_text(text)
    m = re.search(
        r"\b(?:my\s+name\s+is|i\s+am|i'm|call\s+me|nama\s+saya|saya\s+ialah|saya\s+adalah|"
        r"saya|aku)\s+([A-Za-z][A-Za-z'\-]{1,24})\b",
        norm,
        flags=re.IGNORECASE,
    )
    if not m:
        return ""
    candidate = m.group(1).strip()
    if candidate.lower() in {
        "good",
        "fine",
        "okay",
        "ok",
        "new",
        "here",
        "sorry",
        "asking",
        "nak",
        "just",
        "trying",
        "baik",
        "sebenarnya",
        "saja",
        "tengah",
        "rara",
    }:
        return ""
    return candidate[0].upper() + candidate[1:]


def _match_single_segment(norm_seg: str) -> SocialSubtype | None:
    if not norm_seg:
        return None
    for subtype, pattern in _SEGMENT_RULES:
        if pattern.fullmatch(norm_seg):
            return subtype
    return None


def _split_social_clauses(text: str) -> list[str]:
    # Split on sentence punctuation, commas, semicolons, and standalone "and"/"dan"
    raw_parts = re.split(r"[,.;!?\n]+|\s+\b(?:and|dan)\b\s+", text.strip(), flags=re.IGNORECASE)
    return [_normalize_segment(p) for p in raw_parts if _normalize_segment(p)]


def classify_social_utterance(text: str) -> SocialMatch:
    """Classify the complete utterance as social ONLY when every clause is social."""
    stripped = normalize_unicode_text(text).strip()
    if not stripped:
        return SocialMatch(is_social=False)

    # 1. Check entire normalized utterance first (catches "Salam perkenalan", "Hi Rara", etc.)
    full_norm = _normalize_segment(stripped)
    full_hit = _match_single_segment(full_norm)
    if full_hit is not None:
        return SocialMatch(
            is_social=True,
            subtype=full_hit,
            detected_subtypes=(full_hit,),
            user_name=_extract_user_name(stripped),
        )

    # 2. Split into clauses and verify ALL clauses are social (so mixed prompts like
    #    "Salam perkenalan, berapa kadar OT?" return is_social=False!).
    clauses = _split_social_clauses(stripped)
    if len(clauses) >= 2:
        matched_types: list[SocialSubtype] = []
        for clause in clauses:
            hit = _match_single_segment(clause)
            if hit is None:
                # Try stripping a greeting wrapper inside the first clause ("Hi, my name is X")
                rem, was_stripped = strip_leading_greeting_only(clause)
                if was_stripped and not rem:
                    hit = "greeting"
                elif was_stripped and rem:
                    sub_hit = _match_single_segment(_normalize_segment(rem))
                    if sub_hit is None:
                        return SocialMatch(is_social=False)
                    matched_types.append("greeting")
                    matched_types.append(sub_hit)
                    continue
                else:
                    return SocialMatch(is_social=False)
            matched_types.append(hit)

        unique_types = tuple(dict.fromkeys(matched_types))
        non_greeting = [t for t in unique_types if t != "greeting"]
        if len(unique_types) == 1:
            primary: SocialSubtype = unique_types[0]
        elif len(non_greeting) == 1:
            primary = non_greeting[0]
        else:
            primary = next(
                (p for p in _COMPOUND_PRIORITY if p in unique_types),
                "compound",
            )
        return SocialMatch(
            is_social=True,
            subtype="compound" if len(non_greeting) > 1 else primary,
            detected_subtypes=unique_types,
            user_name=_extract_user_name(stripped),
        )

    # 3. Single clause with a leading greeting + social remainder ("Hi, good afternoon",
    #    "Salam, saya nak tanya", "Hi, my name is Amirul").
    remainder, was_stripped = strip_leading_greeting_only(stripped)
    if was_stripped:
        if not remainder:
            return SocialMatch(
                is_social=True,
                subtype="greeting",
                detected_subtypes=("greeting",),
            )
        rem_norm = _normalize_segment(remainder)
        rem_hit = _match_single_segment(rem_norm)
        if rem_hit is not None:
            unique_types = tuple(dict.fromkeys(["greeting", rem_hit]))
            return SocialMatch(
                is_social=True,
                subtype=rem_hit if rem_hit != "greeting" else "greeting",
                detected_subtypes=unique_types,
                user_name=_extract_user_name(stripped),
            )
        # Re-check comma/clause split on the remainder (e.g. "Good morning, ok thanks")
        rem_clauses = _split_social_clauses(remainder)
        if len(rem_clauses) >= 2:
            sub_hits: list[SocialSubtype] = ["greeting"]
            for rc in rem_clauses:
                rc_hit = _match_single_segment(rc)
                if rc_hit is None:
                    return SocialMatch(is_social=False)
                sub_hits.append(rc_hit)
            unique_types = tuple(dict.fromkeys(sub_hits))
            return SocialMatch(
                is_social=True,
                subtype="compound",
                detected_subtypes=unique_types,
                user_name=_extract_user_name(stripped),
            )

    return SocialMatch(is_social=False)


def strip_leading_greeting_only(text: str) -> tuple[str, bool]:
    """Strip standalone leading greeting/salutation wrapper(s) preserving factual content.

    Callers should invoke `classify_social_utterance(text)` FIRST so pure introductions
    like `"Salam perkenalan"` are never partially stripped to `"perkenalan"`.
    """
    current = text.strip()
    stripped_any = False
    for _ in range(3):
        match = _LEADING_GREETING_RE.match(current)
        if not match:
            break
        remainder = current[match.end() :].strip(" ,;:-")
        stripped_any = True
        current = remainder
        if not current:
            break
    return current, stripped_any


def _is_malay_like(language: LanguageCode, original_text: str) -> bool:
    if language == "ms":
        return True
    lowered = original_text.lower()
    if any(
        cue in lowered
        for cue in ("assalamualaikum", "salam", "khabar", "terima kasih", "berkenalan", "takpe")
    ):
        return True
    return False


def build_social_reply(
    match: SocialMatch,
    *,
    language: LanguageCode,
    original_text: str = "",
    has_prior_turn: bool = False,
    has_prior_grounded: bool = False,
) -> str:
    """Compose a brief, context-aware localized reply without repetitive doc advertising."""
    lowered = normalize_unicode_text(original_text).lower()
    use_ms = _is_malay_like(language, original_text)
    subtypes = set(match.detected_subtypes) or {match.subtype}
    name_suffix = f" {match.user_name}" if match.user_name else ""

    # Islamic greeting acknowledgement when explicitly used
    if "assalamualaikum" in lowered or "assalamu alaikum" in lowered:
        if "farewell" in subtypes:
            return "Waalaikumussalam, selamat tinggal! Semoga hari anda dipermudahkan."
        if "wellbeing" in subtypes:
            return "Waalaikumussalam! Alhamdulillah, saya baik. Apa yang boleh saya bantu?"
        if has_prior_turn:
            return "Waalaikumussalam! Ada perkara lain yang ingin disemak?"
        return (
            "Waalaikumussalam! Saya Rara, pembantu dokumen ruang kerja anda. "
            "Apa yang boleh saya bantu semak hari ini?"
        )

    # Compound farewell + gratitude (e.g., "Thanks, bye.")
    if "farewell" in subtypes and "gratitude" in subtypes:
        if use_ms:
            return "Sama-sama! Jumpa lagi."
        return "You're welcome! Goodbye, see you next time."

    # Compound acknowledgement + gratitude (e.g., "Okay faham, terima kasih.")
    if "gratitude" in subtypes and "acknowledgement" in subtypes:
        if use_ms:
            return "Baik, sama-sama! Beritahu sahaja jika ada soalan lain."
        return "Glad that helped! Let me know if anything else comes up."

    # Primary subtype replies (keep subsequent turns crisp without repeating product pitches)
    if match.subtype == "farewell" or "farewell" in subtypes:
        if use_ms:
            return "Selamat tinggal! Jumpa lagi."
        return "Goodbye! Feel free to come back anytime."

    if match.subtype == "introduction" or "introduction" in subtypes:
        if use_ms:
            if name_suffix:
                return (
                    f"Salam perkenalan,{name_suffix}! Saya Rara, pembantu dokumen dwibahasa anda. "
                    "Boleh terus tanya jika ada topik yang ingin disemak."
                )
            return (
                "Salam perkenalan! Saya Rara, pembantu dokumen ruang kerja dwibahasa anda. "
                "Ada topik yang ingin anda terokai?"
            )
        if name_suffix:
            return (
                f"Nice to meet you,{name_suffix}! I'm Rara, your bilingual workspace assistant. "
                "What would you like to explore?"
            )
        return (
            "Nice to meet you! I'm Rara, your bilingual workspace document assistant. "
            "What would you like to check?"
        )

    if match.subtype == "wellbeing" or "wellbeing" in subtypes:
        if has_prior_turn:
            if use_ms:
                return "Saya baik, terima kasih! Apa khabar anda?"
            return "I'm doing well, thanks! How are you?"
        if use_ms:
            return (
                "Saya baik, terima kasih kerana bertanya! "
                "Ada soalan tentang dokumen yang boleh saya bantu?"
            )
        return (
            "I'm doing well, thanks for asking! "
            "What can I help you check in your documents?"
        )

    if match.subtype == "conversation_opener" or "conversation_opener" in subtypes:
        if use_ms:
            return "Boleh, silakan! Beritahu sahaja apa yang ingin anda cuba atau tanya."
        return "Of course, go ahead! Let me know what you'd like to ask."

    if match.subtype == "gratitude" or "gratitude" in subtypes:
        if has_prior_grounded:
            if use_ms:
                return "Sama-sama! Gembira dapat membantu."
            return "You're welcome! Happy to help."
        if use_ms:
            return "Sama-sama! Beritahu sahaja jika ada perkara lain."
        return "You're welcome! Let me know if you need anything else."

    if match.subtype == "acknowledgement" or "acknowledgement" in subtypes:
        if use_ms:
            return "Baik! Beritahu sahaja bila perlu."
        return "Got it! Let me know whenever you need anything."

    # Pure greeting (skip repeated self-introduction if conversation already started)
    if has_prior_turn:
        if use_ms:
            return "Hai semula! Ada apa yang boleh saya bantu?"
        return "Hi again! How can I help?"
    if use_ms:
        return (
            "Hai! Saya Rara, pembantu dokumen dwibahasa anda. "
            "Apa yang boleh saya bantu semak hari ini?"
        )
    return (
        "Hi! I'm Rara, your bilingual workspace document assistant. "
        "What can I help you with today?"
    )
