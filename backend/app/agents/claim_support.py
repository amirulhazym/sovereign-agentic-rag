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
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per\s*cent|peratus)\b", re.IGNORECASE)
_CURRENCY_RE = re.compile(
    r"\b(RM|MYR|USD|SGD|EUR|GBP|\$)\s*(\d[\d,]*(?:\.\d+)?)",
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
    r"\b(\d+(?:\.\d+)?)\s*(°?C|°?F|ms|kb|mb|gb|tb|mb/s|gb/s|ghz|mhz|kw|w|kg|km|mm|cm)\b",
    flags=re.IGNORECASE,
)
_CLAUSE_RE = re.compile(
    r"\b(?:clause|klausa|section|seksyen|article|artikel|perkara|fasal)\s+(\d+(?:\.\d+)*)\b",
    flags=re.IGNORECASE,
)
_CODE_RE = re.compile(r"\b([A-Z]{2,}[A-Z0-9]*(?:[-_][A-Z0-9]+)+)\b")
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
        times=frozenset(times),
        has_le=bool(_INEQ_LE_RE.search(text)),
        has_ge=bool(_INEQ_GE_RE.search(text)),
        has_negation=bool(_NEGATION_RE.search(text)),
    )


def verify_claim_citation_support(
    claim_text: str,
    cited_parent: ParentChunkRecord,
) -> ClaimSupportResult:
    """Verify that high-signal factual claims in `claim_text` are consistent with `cited_parent`.

    - Never rejects valid qualitative paraphrases when no structured claims contradict the chunk.
    - Rejects wrong-doc / wrong-page citations where structured claims (multipliers, durations,
      currencies, units, clause IDs, codes) have ZERO support in the cited passage.
    - Rejects coincidental numeric matches with different units (e.g. `2.0x` vs `2.0 GB`).
    - Rejects explicit inequality direction reversals (`<=` vs `>=`) and negation reversals on
      otherwise matching structured claims.
    """
    claim_sig = extract_claim_signals(claim_text)
    ev_text = f"{cited_parent.section_header}\n{cited_parent.content}"
    ev_sig = extract_claim_signals(ev_text)

    total = claim_sig.structured_count
    if total == 0:
        # Pure qualitative claim: check only for explicit negation polarity flip when
        # meaningful content tokens overlap strongly.
        if claim_sig.has_negation != ev_sig.has_negation:
            claim_words = {
                w
                for w in re.findall(r"[a-zA-Z]{4,}", claim_text.lower())
                if w
                not in {
                    "that",
                    "this",
                    "with",
                    "from",
                    "have",
                    "were",
                    "your",
                    "they",
                    "yang",
                    "untuk",
                    "adalah",
                    "dalam",
                }
            }
            ev_words = set(re.findall(r"[a-zA-Z]{4,}", ev_text.lower()))
            overlap = claim_words & ev_words
            if len(overlap) >= 2 and claim_sig.has_negation and not ev_sig.has_negation:
                # Guard against false-positive negation on non-executive / bukan eksekutif
                if not re.search(
                    r"\b(non-?executive|bukan\s+eksekutif)\b", claim_text, re.IGNORECASE
                ):
                    return ClaimSupportResult(
                        supported=False,
                        reason="negation_polarity_mismatch",
                        matched_signals=0,
                        total_signals=0,
                    )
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
    if claim_sig.clauses and not (claim_sig.clauses & ev_sig.clauses):
        return ClaimSupportResult(
            supported=False,
            reason="clause_mismatch",
            matched_signals=matched,
            total_signals=total,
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

    # Explicit negation reversal on a matched quantitative claim (excluding non-executive)
    if (
        claim_sig.has_negation
        and not ev_sig.has_negation
        and not re.search(r"\b(non-?executive|bukan\s+eksekutif)\b", claim_text, re.IGNORECASE)
    ):
        return ClaimSupportResult(
            supported=False,
            reason="negation_polarity_mismatch",
            matched_signals=matched,
            total_signals=total,
        )

    return ClaimSupportResult(
        supported=True,
        reason="structured_claim_supported",
        matched_signals=matched,
        total_signals=total,
    )
