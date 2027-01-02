"""Deterministic, domain-agnostic claim-to-evidence consistency verification (v3.4.1).

Separates claim-level factual support from citation syntax and identity checks without
requiring an additional LLM call. Supports bilingual (English + Bahasa Melayu) normalized
equivalents while rejecting unit mismatches, wrong-clause bindings, and negation reversals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.schemas.workspace import ParentChunkRecord

# --- Bilingual number words (small cardinals commonly used in enterprise text) ---
_WORD_TO_NUM: dict[str, float] = {
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "fifteen": 15.0,
    "thirty": 30.0,
    "sixty": 60.0,
    "twice": 2.0,
    "double": 2.0,
    "satu": 1.0,
    "dua": 2.0,
    "tiga": 3.0,
    "empat": 4.0,
    "lima": 5.0,
    "enam": 6.0,
    "tujuh": 7.0,
    "lapan": 8.0,
    "sembilan": 9.0,
    "sepuluh": 10.0,
    "lima belas": 15.0,
}

# --- Duration unit normalization to minutes ---
_DURATION_UNIT_MINUTES: dict[str, float] = {
    "s": 1.0 / 60.0,
    "sec": 1.0 / 60.0,
    "secs": 1.0 / 60.0,
    "second": 1.0 / 60.0,
    "seconds": 1.0 / 60.0,
    "saat": 1.0 / 60.0,
    "m": 1.0,
    "min": 1.0,
    "mins": 1.0,
    "minute": 1.0,
    "minutes": 1.0,
    "minit": 1.0,
    "h": 60.0,
    "hr": 60.0,
    "hrs": 60.0,
    "hour": 60.0,
    "hours": 60.0,
    "jam": 60.0,
    "d": 1440.0,
    "day": 1440.0,
    "days": 1440.0,
    "hari": 1440.0,
    "working day": 1440.0,
    "working days": 1440.0,
    "hari bekerja": 1440.0,
    "week": 10080.0,
    "weeks": 10080.0,
    "minggu": 10080.0,
    "month": 43200.0,
    "months": 43200.0,
    "bulan": 43200.0,
    "year": 525600.0,
    "years": 525600.0,
    "tahun": 525600.0,
}

_MULTIPLIER_RE = re.compile(
    r"(?<!\w)(?:(\d+(?:\.\d+)?)\s*(?:x|times|kali(?:\s+ganda)?)|"
    r"(twice|double|dua\s+kali(?:\s+ganda)?|tiga\s+kali(?:\s+ganda)?|"
    r"two\s+times|three\s+times|one\s+and\s+a\s+half\s+times))\b",
    flags=re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|(?:percent|per\s*cent|peratus)\b)", re.IGNORECASE)
_CURRENCY_RE = re.compile(
    r"(?<!\w)(RM|MYR|USD|SGD|EUR|GBP|\$)\s*(\d[\d,]*(?:\.\d+)?)",
    flags=re.IGNORECASE,
)
_DURATION_RE = re.compile(
    r"\b(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|thirty|"
    r"satu|dua|tiga|empat|lima|enam|tujuh|lapan|sembilan|sepuluh)\s+"
    r"(working\s+days?|hari\s+bekerja|seconds?|secs?|saat|minutes?|mins?|minit|"
    r"hours?|hrs?|jam|days?|hari|weeks?|minggu|months?|bulan|years?|tahun)\b",
    flags=re.IGNORECASE,
)
_QUARTER_HOUR_RE = re.compile(r"\b(suku\s+jam|quarter\s+(?:of\s+an\s+)?hour)\b", re.IGNORECASE)
_TECH_UNIT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(°?C|°?F|ms|kb|mb/s|gb/s|mb|gb|tb|ghz|mhz|kw|w|kg|km|mm|cm)\b",
    flags=re.IGNORECASE,
)
_CLAUSE_RE = re.compile(
    r"\b(?:clause|klausa|section|seksyen|article|artikel|perkara|fasal)\s+(\d+(?:\.\d+)*)\b",
    flags=re.IGNORECASE,
)
_CODE_RE = re.compile(r"\b([A-Z]{2,}[A-Z0-9]*(?:[-_][A-Z0-9]+)+)\b")
_DATE_RE = re.compile(r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4})\b")
_TIME_RE = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|pagi|petang|malam)\b",
    flags=re.IGNORECASE,
)
_INEQ_LE_RE = re.compile(
    r"(<=|≤|\bat\s+most\b|\bmaximum\b|\bmax\b|\bnot\s+exceed\b|\btidak\s+melebihi\b|\bmaksimum\b)",
    flags=re.IGNORECASE,
)
_INEQ_GE_RE = re.compile(
    r"(>=|≥|\bat\s+least\b|\bminimum\b|\bmin\b|\bsekurang-kurangnya\b|\bminimum\b)",
    flags=re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(not|never|no\s+longer|prohibited|forbidden|cannot|can't|disallowed|"
    r"tidak|bukan|dilarang|tidak\s+layak|tidak\s+dibenarkan|tiada)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ClaimSignals:
    """Extracted structured high-signal claims from a text span."""

    multipliers: frozenset[float]
    percentages: frozenset[float]
    currencies: frozenset[tuple[str, float]]
    durations_minutes: frozenset[float]
    tech_quantities: frozenset[tuple[float, str]]
    clauses: frozenset[str]
    codes: frozenset[str]
    dates: frozenset[str]
    times: frozenset[str]
    has_le: bool
    has_ge: bool
    has_negation: bool

    @property
    def structured_count(self) -> int:
        return (
            len(self.multipliers)
            + len(self.percentages)
            + len(self.currencies)
            + len(self.durations_minutes)
            + len(self.tech_quantities)
            + len(self.clauses)
            + len(self.codes)
            + len(self.dates)
            + len(self.times)
        )


@dataclass(frozen=True, slots=True)
class ClaimSupportResult:
    """Outcome of deterministic claim-to-evidence support check."""

    supported: bool
    reason: str
    matched_signals: int = 0
    total_signals: int = 0


def _parse_number_token(tok: str) -> float | None:
    cleaned = tok.strip().lower().replace(",", "")
    if cleaned in _WORD_TO_NUM:
        return _WORD_TO_NUM[cleaned]
    try:
        return float(cleaned)
    except ValueError:
        return None


def _normalize_currency(sym: str) -> str:
    up = sym.strip().upper()
    if up in {"RM", "MYR"}:
        return "MYR"
    if up in {"$", "USD"}:
        return "USD"
    return up


def _normalize_tech_unit(unit: str) -> str:
    u = unit.strip().lower().replace("°", "")
    return u


def extract_claim_signals(text: str) -> ClaimSignals:
    """Extract normalized numeric, unit, duration, clause, code, and polarity signals."""
    multipliers: set[float] = set()
    for m in _MULTIPLIER_RE.finditer(text):
        if m.group(1):
            val = _parse_number_token(m.group(1))
            if val is not None:
                multipliers.add(round(val, 4))
        elif m.group(2):
            phrase = re.sub(r"\s+", " ", m.group(2).strip().lower())
            if phrase in {"twice", "double", "two times", "dua kali", "dua kali ganda"}:
                multipliers.add(2.0)
            elif phrase in {"three times", "tiga kali", "tiga kali ganda"}:
                multipliers.add(3.0)
            elif phrase == "one and a half times":
                multipliers.add(1.5)

    percentages = {round(float(m.group(1)), 4) for m in _PERCENT_RE.finditer(text)}

    currencies: set[tuple[str, float]] = set()
    for m in _CURRENCY_RE.finditer(text):
        val = _parse_number_token(m.group(2))
        if val is not None:
            currencies.add((_normalize_currency(m.group(1)), round(val, 2)))

    durations: set[float] = set()
    for m in _DURATION_RE.finditer(text):
        val = _parse_number_token(m.group(1))
        unit = re.sub(r"\s+", " ", m.group(2).strip().lower())
        factor = _DURATION_UNIT_MINUTES.get(unit)
        if val is not None and factor is not None:
            durations.add(round(val * factor, 4))
    if _QUARTER_HOUR_RE.search(text):
        durations.add(15.0)

    tech_quantities: set[tuple[float, str]] = set()
    for m in _TECH_UNIT_RE.finditer(text):
        val = _parse_number_token(m.group(1))
        if val is not None:
            tech_quantities.add((round(val, 4), _normalize_tech_unit(m.group(2))))

    clauses = {m.group(1).strip() for m in _CLAUSE_RE.finditer(text)}
    codes = {m.group(1).upper() for m in _CODE_RE.finditer(text)}

    times: set[str] = set()
    for m in _TIME_RE.finditer(text):
        hr = int(m.group(1))
        mn = m.group(2) or "00"
        mer = m.group(3).lower()
        if mer in {"pm", "petang", "malam"} and hr < 12:
            hr += 12
        elif mer in {"am", "pagi"} and hr == 12:
            hr = 0
        times.add(f"{hr:02d}:{mn}")

    return ClaimSignals(
        multipliers=frozenset(multipliers),
        percentages=frozenset(percentages),
        currencies=frozenset(currencies),
        durations_minutes=frozenset(durations),
        tech_quantities=frozenset(tech_quantities),
        clauses=frozenset(clauses),
        codes=frozenset(codes),
        dates=frozenset(_DATE_RE.findall(text)),
        times=frozenset(times),
        has_le=bool(_INEQ_LE_RE.search(text)),
        has_ge=bool(_INEQ_GE_RE.search(text)),
        has_negation=bool(_NEGATION_RE.search(text)),
    )


_POLARITY_SPLIT = re.compile(
    r"[;\n]|(?<=[.!?])\s+|\b(?:but|whereas|however|tetapi|namun|manakala)\b", re.I
)
_POLARITY_TERMS = {
    "eligible": "eligibility", "layak": "eligibility", "ineligible": "eligibility",
    "allowed": "permission", "permitted": "permission", "prohibited": "permission",
    "forbidden": "permission", "disallowed": "permission", "dilarang": "permission",
    "dibenarkan": "permission", "boleh": "permission", "can": "permission",
    "cannot": "permission", "required": "requirement", "mandatory": "requirement",
    "optional": "requirement", "wajib": "requirement", "pilihan": "requirement",
}
_POLARITY_STOP = frozenset(
    "is are the a an to for of in be not no tidak bukan yang untuk dan and".split()
)


def _polarity_signature(span: str) -> tuple[set[str], bool]:
    text = re.sub(r"\b(?:bukan eksekutif|non-executive)\b", "nonexecutive", span.lower())
    text = re.sub(r"\b(?:not exceed|tidak melebihi)\b", "maximum", text)
    text = re.sub(r"\bnot prohibited\b", "allowed", text)
    negative = bool(
        _NEGATION_RE.search(text) or re.search(r"\b(ineligible|optional|pilihan)\b", text)
    )
    tokens = re.findall(r"[^\W\d_]+", text)
    return {_POLARITY_TERMS.get(w, w) for w in tokens if w not in _POLARITY_STOP}, negative


def _polarity_conflict(claim: str, evidence: str) -> bool:
    """Compare the most relevant local propositions, ignoring unrelated restrictions."""
    sources = [_polarity_signature(s) for s in _POLARITY_SPLIT.split(evidence) if s.strip()]
    for part in _POLARITY_SPLIT.split(claim):
        words, negative = _polarity_signature(part)
        ranked = [(len(words & terms), sign) for terms, sign in sources]
        best = max((score for score, _ in ranked), default=0)
        if best >= 2 and any(sign != negative for score, sign in ranked if score == best):
            return True
    return False


_VALUE_FIELDS = (
    "multipliers", "percentages", "currencies", "durations_minutes",
    "tech_quantities", "dates", "times",
)
_VALUE_PATTERNS = (
    _MULTIPLIER_RE, _PERCENT_RE, _CURRENCY_RE, _DURATION_RE, _QUARTER_HOUR_RE,
    _TECH_UNIT_RE, _DATE_RE, _TIME_RE,
)
_PROPOSITION_BREAK = re.compile(
    r"[;\n|]|(?<=[.!?,])\s+|\b(?:and|but|whereas|dan|tetapi|manakala)\b", re.I
)
_ATTRIBUTE_TERMS = {
    "notifikasi": "notification", "pemberitahuan": "notification",
    "pemulihan": "recovery", "failover": "recovery", "maksimum": "maximum",
    "pekerja": "employee", "employees": "employee",
    "kontraktor": "contractor", "contractors": "contractor", "simpanan": "storage",
    "penyimpanan": "storage", "operasi": "operating", "suhu": "temperature",
    "kapasiti": "capacity",
}


def _value_bindings(text: str) -> list[tuple[set[str], set[tuple[str, object]]]]:
    bindings = []
    for span in _PROPOSITION_BREAK.split(text):
        signals = extract_claim_signals(span)
        values = {(field, v) for field in _VALUE_FIELDS for v in getattr(signals, field)}
        if not values:
            continue
        # Exclude values and units from attribute matching. Keep model identifiers.
        for pattern in _VALUE_PATTERNS:
            span = pattern.sub(" ", span)
        words = set(re.findall(r"\b[\w-]+\b", span.lower())) - _POLARITY_STOP
        terms = {_ATTRIBUTE_TERMS.get(w, w) for w in words}
        bindings.append((terms, values))
    return bindings


def _attribute_conflict(claim: str, evidence: str) -> bool:
    """Require the locally identified attribute to support its own values."""
    # Scope a matrix row by its explicit identifier before splitting attributes.
    ids = set(re.findall(r"\b[a-z]+[-_]\d+\b", claim.casefold()))
    if ids and "\n" in evidence:
        rows = [
            row for row in evidence.splitlines()
            if ids.intersection(re.findall(r"\b[a-z]+[-_]\d+\b", row.casefold()))
        ]
        if rows:
            evidence = "\n".join(rows)
            if not extract_claim_signals(claim).durations_minutes.issubset(
                extract_claim_signals(evidence).durations_minutes
            ):
                return True
    sources = _value_bindings(evidence)
    if len(sources) < 2:
        return False
    common = set.intersection(*(terms for terms, _ in sources))
    for terms, values in _value_bindings(claim):
        # Shared terms like "temperature" cannot distinguish storage from operation.
        anchors = (terms - common) - {"within", "must", "dalam", "mesti", "receive"}
        # A shared subject prefix ("Tier-1") can occur only on the first
        # attribute. Prefer the more specific local label when coverage ties.
        ranked = [
            ((len(anchors & labels), -len(labels - terms)), data)
            for labels, data in sources
        ]
        best = max(score for score, _ in ranked)
        if best[0] and any(not values <= data for score, data in ranked if score == best):
            return True
    return False


# Definition and explicit mention claims need evidence even without numbers.
_ACRONYM_CLAIM = re.compile(
    r"\b(?P<term>[A-Z]{2,10})\s+(?i:stands for|means|ialah|bermaksud|merujuk kepada|is)\s+"
    r"(?P<definition>[A-Za-z]+(?:[ -][A-Za-z]+){0,8})"
    r"|\b(?i:mentions?|menyebut|sebut|includes?|defines?)\s+(?P<mentioned>[A-Z]{2,10})\b"
    r"|\b(?P<subject>[A-Z]{2,10})\s+(?i:is mentioned|is defined|disebut|dinyatakan)\b"
    r"|(?P<long>[A-Z][a-z]+(?:[ -][A-Z][a-z]+){1,7})\s*\((?P<short>[A-Z]{2,10})\)"
)


_ACRONYM_STOPWORDS = frozenset(
    {"of", "for", "and", "the", "in", "to", "on", "at", "by", "dan", "untuk"}
)
_CAP_PHRASE_RE = re.compile(
    r"\b([A-Z][a-z]+(?:[ -](?:(?:of|for|and|the|in|to)\s+)?[A-Z][a-z]+){1,5})\b"
)


def _acronym_phrase_aligns(term: str, words: list[str]) -> bool:
    """Return True if a capitalized phrase plausibly expands `term` by initials."""
    content = [w for w in words if w.lower() not in _ACRONYM_STOPWORDS]
    if len(content) < 2 or not term or content[0][0].upper() != term[0]:
        return False
    initials = "".join(w[0].upper() for w in content)
    if initials == term:
        return True
    # Ordered subsequence match (e.g. "Overpayment Remuneration" -> "OR" inside "OPR")
    idx = 0
    for ch in term:
        if idx < len(initials) and initials[idx] == ch:
            idx += 1
    return idx == len(initials) and len(initials) >= 2 and len(term) <= len(initials) + 2


def acronym_claims(text: str) -> set[tuple[str, str]]:
    text = text.replace("*", "").replace("`", "")
    claims = set(re.findall(
        r"\b([A-Z]{2,10})\s*\(([A-Za-z]+(?: [A-Za-z]+){1,7})\)", text
    ))
    for match in _ACRONYM_CLAIM.finditer(text):
        term = match["term"] or match["mentioned"] or match["short"] or match["subject"]
        if match["mentioned"] and re.search(
            r"(?i)\b(?:not|never|tak|tidak|doesn't)\s+$", text[:match.start()]
        ):
            continue
        words = (match["definition"] or match["long"] or "").replace("-", " ").split()
        expansion = ""
        if len(words) >= len(term):
            prefix = words[:len(term)]
            if "".join(w[0] for w in prefix).upper() == term:
                expansion = " ".join(prefix)
        if match["definition"] and not expansion and not re.search(
            r"(?i:stands for|means|bermaksud|merujuk kepada|ialah)", match.group()
        ):
            # Ordinary predicates (e.g. OT is paid) are not definitions.
            if not all(w.istitle() for w in words[:2]) or len(words) < 2:
                if len(term) >= 3:
                    claims.add((term, ""))
                continue
        claims.add((term, expansion or " ".join(words)))
    # Generic evidence-based check: any uppercase acronym paired in the same unit with a
    # capitalized multi-word phrase whose initials align with that acronym (catches hedged
    # speculative expansions without hardcoding domain terms or phrasing).
    acronyms = set(re.findall(r"\b([A-Z]{2,10})\b", text))
    # Match expansions independently of capitalization or hedge wording.
    # Use contiguous initials for plain text. Fuzzy alignment is reserved for
    # explicit quoted terms / title phrases to avoid matching ordinary prose.
    if acronyms:
        quoted = set(re.findall(r'["“\x27]([A-Z]{2,10})["”\x27]', text))
        for run in re.findall(r"[A-Za-z]+(?:[ -][A-Za-z]+)+", text):
            words = run.replace("-", " ").split()
            initials = "".join(word[0].upper() for word in words)
            for term in acronyms:
                if len(term) >= 3:
                    start = initials.find(term)
                    if start >= 0:
                        claims.add((term, " ".join(words[start:start + len(term)])))
                if term in quoted:
                    claims.add((term, ""))
                    for left, right in zip(words, words[1:], strict=False):
                        if (len(left) > 2 and len(right) > 2
                                and left[:2].upper() == term[:2]
                                and _acronym_phrase_aligns(term, [left, right])):
                            claims.add((term, f"{left} {right}"))
        for p_match in _CAP_PHRASE_RE.finditer(text):
            phrase = p_match.group(1)
            p_words = phrase.replace("-", " ").split()
            for term in acronyms:
                if _acronym_phrase_aligns(term, p_words):
                    claims.add((term, " ".join(p_words)))
    return claims


def verify_claim_citation_support(
    claim_text: str,
    cited_parent: ParentChunkRecord,
) -> ClaimSupportResult:
    """Verify that high-signal factual claims in `claim_text` are consistent with `cited_parent`.

    - Never rejects valid qualitative paraphrases when no structured claims contradict the chunk.
    - Rejects wrong-doc / wrong-page citations where structured claims (multipliers, durations,
      currencies, units, clause IDs, codes) lack complete support in the cited passage.
    - Rejects coincidental numeric matches with different units (e.g. `2.0x` vs `2.0 GB`).
    - Rejects explicit inequality direction reversals (`<=` vs `>=`) and negation reversals on
      otherwise matching structured claims.
    """
    claim_sig = extract_claim_signals(claim_text)
    ev_text = f"{cited_parent.section_header}\n{cited_parent.content}"
    ev_sig = extract_claim_signals(ev_text)

    total = claim_sig.structured_count
    for term, expansion in acronym_claims(claim_text):
        evidence = " ".join(ev_text.replace("-", " ").split())
        if not re.search(rf"\b{term}\b", evidence, re.I) or (
            expansion and not re.search(rf"\b{re.escape(expansion)}\b", evidence, re.I)
        ):
            return ClaimSupportResult(supported=False, reason="unsupported_acronym")
    if _polarity_conflict(claim_text, cited_parent.content):
        return ClaimSupportResult(
            supported=False, reason="negation_polarity_mismatch", total_signals=total
        )
    if total == 0:
        return ClaimSupportResult(
            supported=True, reason="qualitative_ok", matched_signals=0, total_signals=0
        )

    # Check each structured category strictly by (value, unit/category)
    matched = 0
    matched += len(claim_sig.multipliers & ev_sig.multipliers)
    matched += len(claim_sig.percentages & ev_sig.percentages)
    matched += len(claim_sig.currencies & ev_sig.currencies)
    matched += len(claim_sig.durations_minutes & ev_sig.durations_minutes)
    matched += len(claim_sig.tech_quantities & ev_sig.tech_quantities)
    matched += len(claim_sig.clauses & ev_sig.clauses)
    matched += len(claim_sig.codes & ev_sig.codes)
    matched += len(claim_sig.dates & ev_sig.dates)
    matched += len(claim_sig.times & ev_sig.times)

    if matched == 0:
        return ClaimSupportResult(
            supported=False,
            reason="unsupported_structured_claim",
            matched_signals=0,
            total_signals=total,
        )

    # Explicit clause/code mismatch: if claim names a specific Clause X.Y or Code ABC-123
    # that is absent from the cited chunk, reject even if another number coincided.
    if claim_sig.clauses - ev_sig.clauses:
        return ClaimSupportResult(
            supported=False,
            reason="clause_mismatch",
            matched_signals=matched,
            total_signals=total,
        )

    if matched < total:
        return ClaimSupportResult(
            supported=False,
            reason="partial_structured_support",
            matched_signals=matched,
            total_signals=total,
        )

    if _attribute_conflict(claim_text, cited_parent.content):
        return ClaimSupportResult(
            supported=False, reason="attribute_value_mismatch",
            matched_signals=matched, total_signals=total,
        )

    # Inequality direction reversal on a matched quantitative claim (e.g., >= 15 min vs <= 15 min)
    if (claim_sig.has_le and not claim_sig.has_ge and ev_sig.has_ge and not ev_sig.has_le) or (
        claim_sig.has_ge and not claim_sig.has_le and ev_sig.has_le and not ev_sig.has_ge
    ):
        return ClaimSupportResult(
            supported=False,
            reason="inequality_direction_mismatch",
            matched_signals=matched,
            total_signals=total,
        )

    return ClaimSupportResult(
        supported=True,
        reason="structured_claim_supported",
        matched_signals=matched,
        total_signals=total,
    )
