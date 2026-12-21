"""Safe deterministic query expansion for hybrid retrieval and cross-encoder reranking.

Preserves original entities, numbers, units, negation, and collection scope while expanding
common enterprise acronyms (DR, RTO, RPO, OT, WFH, PDPA) and concise bilingual travel/claim
shorthand so ONNX cross-encoder scoring does not falsely reject valid domain passages.
"""

from __future__ import annotations

import re

_EXPANSION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdr\b", flags=re.IGNORECASE), "Disaster Recovery RPO RTO"),
    (re.compile(r"\brto\b", flags=re.IGNORECASE), "Recovery Time Objective"),
    (re.compile(r"\brpo\b", flags=re.IGNORECASE), "Recovery Point Objective"),
    (re.compile(r"\bot\b", flags=re.IGNORECASE), "overtime kerja lebih masa"),
    (re.compile(r"\bwfh\b", flags=re.IGNORECASE), "work from home kerja hibrid"),
    (
        re.compile(r"\bpdpa\b", flags=re.IGNORECASE),
        "Personal Data Protection Act Akta Perlindungan Data Peribadi",
    ),
    (
        re.compile(
            r"\b(?:claim\s+travel|travel\s+claim|travel\s+allowance)\b",
            flags=re.IGNORECASE,
        ),
        "outstation allowance mileage tuntutan perjalanan",
    ),
)


def expand_retrieval_query(query: str) -> str:
    """Return an acronym-expanded query string or the exact input when no expansion applies."""
    base = query.strip()
    if not base:
        return base
    lowered = base.lower()
    additions: list[str] = []
    for pattern, expansion in _EXPANSION_RULES:
        if pattern.search(base):
            # Only append tokens not already present in the query
            missing_tokens = [
                tok for tok in expansion.split() if tok.lower() not in lowered
            ]
            if missing_tokens:
                additions.append(" ".join(missing_tokens))
    if not additions:
        return base
    return f"{base} ({'; '.join(additions)})"
