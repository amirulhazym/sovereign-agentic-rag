"""Post-generation CitationValidator, StreamingCitationGuard, and bilingual GracefulRefusal.

Supports deterministic mapping of short numeric aliases (`[1]`, `[2]`, `[1, 2]`, `[Source 1]`)
as well as explicit `[doc_id:pX]` / `[doc_id, page X]` references back to verified
`[doc_id:pX]` citation keys, strips phantom citations pre-emit during streaming, and
provides a verified retrieved-sources fallback when grounded text omits inline tags.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.agents.claim_support import (
    acronym_claims,
    extract_claim_signals,
    verify_claim_citation_support,
)
from app.agents.evidence_registry import EvidenceEntry, EvidenceRegistry, EvidenceSnapshot
from app.providers.embeddings import ScoredParent
from app.schemas.workspace import ParentChunkRecord

_DOC_CITATION_PATTERN = re.compile(
    r"\[(?P<doc_id>[A-Za-z0-9_.\-]+)\s*(?:[:,]\s*(?:page|p\.?|)\s*|page\s+)(?P<page>\d+)\]"
)
_ALIAS_CITATION_PATTERN = re.compile(
    r"\[(?:(?:Source|Ref|Sumber)\s*)?(?P<tokens>S?\d+(?:\s*[,;]\s*S?\d+)*)\]",
    flags=re.IGNORECASE,
)
_COMBINED_BRACKET_PATTERN = re.compile(r"\[[^\]]{1,80}\]")


class CitationItem(BaseModel):
    """Hydrated source citation attached to SSE `citations` event and UI cards."""

    model_config = ConfigDict(frozen=True)

    citation_key: str
    doc_id: str
    filename: str
    page: int
    score: float
    breadcrumb: str
    snippet: str
    content: str = ""
    citation_mode: Literal["inline", "retrieved_reference"] = "inline"
    citation_verified: bool | None = None
    doc_revision: str = ""


def _build_snippet(content: str, max_chars: int = 280) -> str:
    collapsed = re.sub(r"\s+", " ", content).strip()
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def _resolve_snapshot(
    allowed_parents: list[ScoredParent] | list[ParentChunkRecord],
    evidence_snapshot: EvidenceSnapshot | None = None,
) -> EvidenceSnapshot:
    if evidence_snapshot is not None:
        return evidence_snapshot
    # Legacy callers without an explicit EvidenceSnapshot retain deterministic alphabetical
    # order matching build_grounded_messages(evidence_snapshot=None).
    return EvidenceRegistry.from_allowed_parents(allowed_parents, prefix="", preserve_order=False)


def _make_citation_item(
    parent: ParentChunkRecord,
    score: float,
    citation_mode: Literal["inline", "retrieved_reference"] = "inline",
    *,
    doc_revision: str = "",
    citation_verified: bool = True,
) -> CitationItem:
    return CitationItem(
        citation_key=f"[{parent.doc_id}:p{parent.page_number}]",
        doc_id=parent.doc_id,
        filename=parent.filename,
        page=parent.page_number,
        score=round(score, 4),
        breadcrumb=parent.breadcrumb,
        snippet=_build_snippet(parent.content),
        content=parent.content.strip()[:2400],
        citation_mode=citation_mode,
        citation_verified=citation_verified,
        doc_revision=doc_revision,
    )


def _resolve_bracket_entries(
    bracket_text: str,
    snapshot: EvidenceSnapshot,
) -> list[EvidenceEntry] | None:
    """Resolve one `[...]` bracket segment to bound EvidenceEntry objects.

    Returns:
    - non-empty list[EvidenceEntry] for valid alias or canonical doc:page citation
    - `[]` if it looks like a citation/alias token but is unknown/unauthorized/malformed (strip)
    - `None` if it is ordinary non-citation bracketed prose (leave untouched)
    """
    alias_match = _ALIAS_CITATION_PATTERN.fullmatch(bracket_text)
    if alias_match:
        raw_tokens = [
            t.strip() for t in re.split(r"[,;]", alias_match.group("tokens")) if t.strip()
        ]
        entries: list[EvidenceEntry] = []
        seen_keys: set[tuple[str, int]] = set()
        for tok in raw_tokens:
            up = tok.upper()
            if up.startswith("S"):
                # Require S-prefixed alias to exist in snapshot's alias table (or match prefix)
                entry = snapshot.by_alias.get(up)
                if entry is None and snapshot.prefix == "" and up[1:].isdigit():
                    # Unknown [S99] or [S0] when no S-prefix was bound -> fail safely (strip)
                    entry = None
            elif up.isdigit():
                num = int(up)
                # Bare numeric [1] resolves only if bound in snapshot.by_numeric
                entry = snapshot.resolve_numeric(num) if num >= 1 else None
            else:
                entry = None
            if entry is None:
                continue
            dp_key = (entry.doc_id, entry.page_number)
            if dp_key not in seen_keys:
                seen_keys.add(dp_key)
                entries.append(entry)
        return entries

    doc_match = _DOC_CITATION_PATTERN.fullmatch(bracket_text)
    if doc_match:
        doc_id = doc_match.group("doc_id")
        page = int(doc_match.group("page"))
        entry = snapshot.resolve_doc_page(doc_id, page)
        return [entry] if entry is not None else []

    # Reject malformed filename-only or bare doc_id brackets lacking a page number (e.g. [doc.md])
    inner = bracket_text[1:-1].strip()
    if re.fullmatch(r"[A-Za-z0-9_.\-]+\.(?:md|pdf|docx|xlsx|txt|csv)", inner, flags=re.IGNORECASE):
        return []
    if any(inner == e.doc_id or inner == e.parent.filename for e in snapshot.entries):
        return []

    return None


def _extract_local_claim_clause(text: str, start: int, end: int) -> str:
    """Extract the local clause/sentence immediately preceding a citation bracket."""
    # A trailing sentence terminator before [source] belongs to the cited claim.
    boundary = len(text[:start].rstrip(" \t").rstrip(".!?;"))
    left_bound = max(
        text.rfind("\n", 0, boundary),
        text.rfind(". ", 0, boundary),
        text.rfind("! ", 0, boundary),
        text.rfind("? ", 0, boundary),
        text.rfind("; ", 0, boundary),
    )
    clause_start = left_bound + 1 if left_bound != -1 else 0
    # Also check comma-separated independent clause when another citation preceded this one
    prev_bracket_end = text.rfind("]", clause_start, start)
    if prev_bracket_end != -1:
        clause_start = prev_bracket_end + 1
    right_candidates = [
        idx
        for idx in (
            text.find("\n", end),
            text.find(". ", end),
            text.find("! ", end),
            text.find("? ", end),
        )
        if idx != -1
    ]
    clause_end = min(right_candidates) if right_candidates else len(text)
    left_part = text[clause_start:start].strip()
    right_part = text[end:clause_end].strip()
    # Strip any trailing citation brackets from left_part
    left_clean = _COMBINED_BRACKET_PATTERN.sub("", left_part).strip()
    if len(left_clean) >= 8:
        return left_clean
    combined = f"{left_clean} {_COMBINED_BRACKET_PATTERN.sub('', right_part)}".strip()
    return combined or left_clean


# Wait for the next non-space character: a citation may follow the full stop.
_BOUNDARY = re.compile(r"\n|(?<!\b[A-Zp]\.)(?<=[.!?;])[ \t]+(?=[^\s\[])")
# Only a complete, bounded absence statement can bypass inline citation.
# A marker inside arbitrary provider prose never licenses another assertion.
_ABSENCE = re.compile(
    r'(?i:(?:the |this )?(?:manual|document|policy|report) does not mention '
    r'|tiada (?:sebutan|rujukan) |tidak ada sebutan (?:khusus )?)'
    r'["“\x27]?([A-Z][A-Z0-9_-]{1,30})["”\x27]?'
    r'(?i: dalam (?:dokumen|polisi|manual) ini)?[.!]?'
)


def _absence_only(raw: str, snapshot: EvidenceSnapshot) -> bool:
    match = _ABSENCE.fullmatch(raw.strip())
    if not match:
        return False
    term = re.compile(rf"\b{re.escape(match[1])}\b", re.I)
    return not any(
        term.search(f"{e.parent.section_header}\n{e.parent.content}") for e in snapshot.entries
    )


_MAX_UNIT = 4096


def _checked_unit(
    raw: str, snapshot: EvidenceSnapshot, enforce: bool
) -> tuple[str, list[CitationItem]]:
    if not raw.strip():
        return raw, []
    if len(raw) > _MAX_UNIT or re.search(r"\[[^\]]*$", raw):
        return "", []
    # Keep independently cited clauses separate even inside one sentence.
    split = re.search(r"(?<=\])([, ]+)(and|but|dan|tetapi)\s+", raw, re.I)
    if split and not raw[split.end():].startswith("["):
        left, first = _checked_unit(raw[:split.start()], snapshot, enforce)
        right, second = _checked_unit(raw[split.end():], snapshot, enforce)
        if left and right:
            return left + split.group() + right, first + second
        if left:
            return left + raw[len(raw.rstrip(".!? \n\t")):], first
        return right, second
    if enforce and snapshot.entries:
        # A citation closes its claim. A second assertion to its right cannot
        # borrow it, even when that assertion contains no numbers or entities.
        bound = [m for m in _COMBINED_BRACKET_PATTERN.finditer(raw)
                 if _resolve_bracket_entries(m.group(), snapshot)]
        if not bound:
            if _absence_only(raw, snapshot):
                return raw, []
            # Keep only unambiguous verbatim material as an unverified reference.
            if not build_retrieved_reference_citations(
                [ScoredParent(parent=e.parent, score=e.score) for e in snapshot.entries],
                answer=raw,
            ):
                return "", []
            return raw, []
        end = bound[-1].end()
        if any(c.isalnum() for c in raw[end:]):
            raw = raw[:end] + raw[len(raw.rstrip(".!? \n\t")):]
        if not any(c.isalnum() for c in _COMBINED_BRACKET_PATTERN.sub("", raw)):
            return "", []
    clean, items = _normalize_unit(
        raw, [], evidence_snapshot=snapshot, enforce_claim_support=enforce
    )
    if enforce and snapshot.entries:
        prose = _COMBINED_BRACKET_PATTERN.sub("", raw).replace("*", "").replace("`", "")
        signals = extract_claim_signals(prose)
        if signals.structured_count or acronym_claims(prose):
            # Check each independent span, including any uncited trailing assertion.
            offset = 0
            for match in _COMBINED_BRACKET_PATTERN.finditer(raw):
                entries = _resolve_bracket_entries(match.group(), snapshot)
                if entries is None:
                    continue
                part = raw[offset:match.start()].replace("*", "").replace("`", "")
                needs_source = extract_claim_signals(part).structured_count or acronym_claims(part)
                if needs_source and not any(
                    verify_claim_citation_support(part, e.parent).supported for e in entries
                ):
                    return "", []
                offset = match.end()
        if not items:
            return "", []
    prefix = raw[:len(raw) - len(raw.lstrip())]
    suffix = raw[len(raw.rstrip()):]
    return (prefix + clean + suffix if clean else ""), items


class StreamingCitationGuard:
    """Release checked sentences or Markdown lines, never raw pending deltas."""

    def __init__(
        self,
        allowed_parents: list[ScoredParent] | list[ParentChunkRecord],
        max_bracket_len: int = 80,
        *,
        evidence_snapshot: EvidenceSnapshot | None = None,
        enforce_claim_support: bool = True,
    ) -> None:
        self._snapshot = _resolve_snapshot(allowed_parents, evidence_snapshot)
        self._enforce = enforce_claim_support
        self._buffer = ""
        self._discard = False
        self._limit = max_bracket_len
        self._citations: dict[str, CitationItem] = {}

    @property
    def citations(self) -> list[CitationItem]:
        """Use the exact bindings approved at emission, including same-page chunks."""
        return list(self._citations.values())

    def feed(self, delta: str) -> str:
        self._buffer += delta
        output = []
        while match := _BOUNDARY.search(self._buffer):
            unit, self._buffer = self._buffer[:match.end()], self._buffer[match.end():]
            if not self._discard:
                output.append(self._check(unit))
            self._discard = False
        if len(self._buffer) > _MAX_UNIT:
            self._discard = True
            self._buffer = self._buffer[-2:]
        return "".join(output)

    def _check(self, unit: str) -> str:
        if any(len(m[1]) > self._limit for m in re.finditer(r"\[([^\]]*)\]", unit)):
            return ""
        text, items = _checked_unit(unit, self._snapshot, self._enforce)
        for item in items:
            self._citations.setdefault(item.citation_key, item)
        return text

    def flush(self) -> str:
        tail, self._buffer = self._buffer, ""
        return "" if self._discard else self._check(tail)


def validate_and_normalize_citations(
    text: str,
    allowed_parents: list[ScoredParent] | list[ParentChunkRecord],
    *,
    evidence_snapshot: EvidenceSnapshot | None = None,
    enforce_claim_support: bool = True,
) -> tuple[str, list[CitationItem]]:
    snapshot = _resolve_snapshot(allowed_parents, evidence_snapshot)
    parts = []
    citations = {}
    start = 0
    for end in [m.end() for m in _BOUNDARY.finditer(text)] + [len(text)]:
        clean, items = _checked_unit(text[start:end], snapshot, enforce_claim_support)
        start = end
        parts.append(clean)
        for item in items:
            citations.setdefault(item.citation_key, item)
    return "".join(parts).strip(), list(citations.values())


def _normalize_unit(
    text: str,
    allowed_parents: list[ScoredParent] | list[ParentChunkRecord],
    *,
    evidence_snapshot: EvidenceSnapshot | None = None,
    enforce_claim_support: bool = True,
) -> tuple[str, list[CitationItem]]:
    """Map bound aliases & normalize `[doc_id:pX]` while stripping phantom/unsupported citations."""
    snapshot = _resolve_snapshot(allowed_parents, evidence_snapshot)
    emitted_items: dict[tuple[str, int], CitationItem] = {}

    def _replace_bracket(match: re.Match[str]) -> str:
        raw_bracket = match.group(0)
        entries = _resolve_bracket_entries(raw_bracket, snapshot)
        if entries is None:
            return raw_bracket
        if not entries:
            return ""

        local_clause = _extract_local_claim_clause(text, match.start(), match.end())
        kept_tags: list[str] = []
        for entry in entries:
            if enforce_claim_support and local_clause:
                support = verify_claim_citation_support(local_clause, entry.parent)
                if not support.supported:
                    continue
            dp_key = (entry.doc_id, entry.page_number)
            canonical = f"[{entry.doc_id}:p{entry.page_number}]"
            if canonical not in kept_tags:
                kept_tags.append(canonical)
            if dp_key not in emitted_items:
                emitted_items[dp_key] = _make_citation_item(
                    entry.parent,
                    entry.score,
                    "inline",
                    doc_revision=entry.revision,
                    citation_verified=True,
                )
        return "".join(kept_tags)

    normalized = _COMBINED_BRACKET_PATTERN.sub(_replace_bracket, text)
    # Clean spacing artifacts left behind when phantom/unsupported citations are stripped
    normalized = re.sub(r"[ \t]+([.,;:!?])", r"\1", normalized)
    normalized = normalized.strip()
    return normalized, list(emitted_items.values())


def build_retrieved_reference_citations(
    allowed_parents: list[ScoredParent] | list[ParentChunkRecord],
    max_items: int = 3,
    *,
    min_score: float = 0.25,
    answer: str = "",
) -> list[CitationItem]:
    """Allow one unambiguous verbatim reference, never infer verification from rank."""
    claim = " ".join(answer.split())
    if max_items < 1 or len(claim.split()) < 4 or "[" in claim or "]" in claim:
        return []
    matches = {}
    for entry in allowed_parents:
        parent = entry.parent if isinstance(entry, ScoredParent) else entry
        score = float(entry.score) if isinstance(entry, ScoredParent) else 1.0
        sentences = re.split(r"(?<=[.!?])\s+", parent.content.strip())
        if any(" ".join(sentence.split()) == claim for sentence in sentences):
            matches[(parent.collection_id, parent.doc_id, parent.page_number, parent.parent_id)] = (
                parent, score
            )
    if len(matches) != 1:
        return []
    parent, score = next(iter(matches.values()))
    if score < min_score:
        return []
    return [
        _make_citation_item(
            parent, score, citation_mode="retrieved_reference", citation_verified=False
        )
    ]


def _join_names(names: list[str], conjunction: str) -> str:
    cleaned = [n.strip() for n in names if n.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} {conjunction} {cleaned[1]}"
    return f"{', '.join(cleaned[:-1])}, {conjunction} {cleaned[-1]}"


def build_graceful_refusal(
    language: Literal["en", "ms", "mixed"],
    *,
    requested_scope: str = "",
    searched_collection_names: list[str] | None = None,
    can_upload_documents: bool = True,
    refusal_reason: str = "no_evidence",
) -> str:
    """Return a deterministic sovereign refusal with honest scope, permissions & language parity."""
    names = [n.strip() for n in (searched_collection_names or []) if n.strip()]
    is_multi_or_auto = len(names) >= 2 or requested_scope in {"auto", "all"}

    if refusal_reason == "empty_collection":
        if language == "ms":
            if can_upload_documents:
                return (
                    "Koleksi ruang kerja yang dipilih belum mempunyai dokumen yang diindeks. "
                    "Muat naik dokumen berkaitan atau pilih koleksi lain untuk mula bertanya."
                )
            return (
                "Koleksi ruang kerja yang dipilih belum mempunyai dokumen yang diindeks. "
                "Cuba pilih koleksi lain yang tersedia."
            )
        if can_upload_documents:
            return (
                "The selected collection does not have any indexed documents yet. "
                "Upload relevant documentation or choose another collection to get started."
            )
        return (
            "The selected collection does not have any indexed documents yet. "
            "Try selecting another available collection."
        )

    if len(names) >= 2:
        scope_en = _join_names(names, "and")
        scope_ms = _join_names(names, "dan")
        next_en = (
            "Please upload the relevant documentation or refine your query."
            if can_upload_documents
            else "Try refining your query or checking the available workspace documents."
        )
        next_ms = (
            "Sila muat naik dokumen berkaitan atau perincikan semula soalan anda."
            if can_upload_documents
            else "Cuba perincikan semula soalan anda atau semak dokumen tersedia."
        )
        if language == "en":
            return (
                f"I'm sorry, I checked {scope_en} and found 0 verified matches to answer "
                f"this question accurately. {next_en}"
            )
        if language == "ms":
            return (
                f"Maaf, saya telah menyemak {scope_ms} dan menemui 0 padanan disahkan "
                f"untuk menjawab soalan anda dengan tepat. {next_ms}"
            )
        return (
            f"Maaf, saya telah menyemak {scope_ms} dan menemui 0 padanan disahkan "
            f"(checked {scope_en}: 0 verified matches found). {next_ms}"
        )

    if len(names) == 1:
        col_name = names[0]
        if language == "en":
            if is_multi_or_auto:
                hint = (
                    "Try uploading relevant documentation or refining your query."
                    if can_upload_documents
                    else "Try refining your query or checking the available workspace documents."
                )
            else:
                hint = (
                    "Try searching All Collections, uploading relevant documentation, "
                    "or refining your query."
                    if can_upload_documents
                    else "Try searching All Collections or refining your query."
                )
            return (
                f"I'm sorry, the documents in {col_name} do not contain sufficient verified "
                f"evidence to answer this question accurately. {hint}"
            )
        if language == "ms":
            if is_multi_or_auto:
                hint = (
                    "Sila muat naik dokumen berkaitan atau perincikan semula soalan anda."
                    if can_upload_documents
                    else "Cuba perincikan semula soalan anda atau semak dokumen tersedia."
                )
            else:
                hint = (
                    "Cuba cari dalam Semua Koleksi, muat naik dokumen berkaitan, "
                    "atau perincikan semula soalan anda."
                    if can_upload_documents
                    else "Cuba cari dalam Semua Koleksi atau perincikan semula soalan anda."
                )
            return (
                f"Maaf, dokumen dalam koleksi {col_name} tidak mengandungi bukti disahkan "
                f"yang mencukupi untuk menjawab soalan anda dengan tepat. {hint}"
            )
        hint_mixed = (
            "Cuba cari dalam Semua Koleksi atau perincikan semula soalan anda."
            if not is_multi_or_auto
            else "Cuba perincikan semula soalan anda atau semak dokumen tersedia."
        )
        return (
            f"Maaf, dokumen dalam koleksi {col_name} tidak mengandungi bukti disahkan "
            f"yang mencukupi (0 verified matches in {col_name}). {hint_mixed}"
        )

    if language == "en":
        tail_en = (
            "Please upload the relevant documentation or refine your query."
            if can_upload_documents
            else "Try refining your query or checking the available workspace documents."
        )
        return (
            "I'm sorry, the active collection documents do not contain sufficient verified "
            f"evidence to answer this question accurately. {tail_en}"
        )
    if language == "ms":
        tail_ms = (
            "Sila muat naik dokumen berkaitan atau perincikan semula soalan anda."
            if can_upload_documents
            else "Cuba perincikan semula soalan anda atau semak dokumen tersedia."
        )
        return (
            "Maaf, dokumen dalam koleksi aktif ini tidak mengandungi bukti yang mencukupi "
            f"untuk menjawab soalan anda dengan tepat. {tail_ms}"
        )
    tail_mix = (
        "Sila muat naik dokumen berkaitan atau perincikan semula soalan anda."
        if can_upload_documents
        else "Cuba perincikan semula soalan anda atau semak dokumen tersedia."
    )
    return (
        "Maaf, dokumen dalam koleksi aktif ini tidak mengandungi bukti yang mencukupi "
        f"(0 verified matches found). {tail_mix}"
    )
