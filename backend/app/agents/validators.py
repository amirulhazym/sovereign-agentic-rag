"""Post-generation CitationValidator, StreamingCitationGuard, and bilingual GracefulRefusal.

Supports deterministic mapping of short numeric aliases (`[1]`, `[2]`, `[1, 2]`, `[Source 1]`)
as well as explicit `[doc_id:pX]` / `[doc_id, page X]` references back to verified
`[doc_id:pX]` citation keys, strips phantom citations pre-emit during streaming, and
provides a verified retrieved-sources fallback when grounded text omits inline tags.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.agents.claim_support import verify_claim_citation_support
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

    return None


def _extract_local_claim_clause(text: str, start: int, end: int) -> str:
    """Extract the local clause/sentence immediately preceding a citation bracket."""
    left_bound = max(
        text.rfind("\n", 0, start),
        text.rfind(". ", 0, start),
        text.rfind("! ", 0, start),
        text.rfind("? ", 0, start),
        text.rfind("; ", 0, start),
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


class StreamingCitationGuard:
    """Pre-emit streaming buffer converting bound aliases to `[doc_id:pX]` and blocking phantoms.

    Holds short `[...]` bracket sequences until `]` arrives so phantom references never
    flash on screen and valid bound aliases render immediately as clickable `[doc_id:pX]` pills.
    """

    def __init__(
        self,
        allowed_parents: list[ScoredParent] | list[ParentChunkRecord],
        max_bracket_len: int = 80,
        *,
        evidence_snapshot: EvidenceSnapshot | None = None,
        enforce_claim_support: bool = True,
    ) -> None:
        self._snapshot = _resolve_snapshot(allowed_parents, evidence_snapshot)
        self._max_bracket_len = max_bracket_len
        self._enforce_claim_support = enforce_claim_support
        self._buffer = ""
        self._recent_emitted = ""

    def _record_emitted(self, text: str) -> None:
        if not text:
            return
        self._recent_emitted = (self._recent_emitted + text)[-400:]

    def feed(self, delta: str) -> str:
        """Consume a raw stream delta and emit safe citation-validated text."""
        self._buffer += delta
        output: list[str] = []

        while self._buffer:
            open_idx = self._buffer.find("[")
            if open_idx == -1:
                output.append(self._buffer)
                self._record_emitted(self._buffer)
                self._buffer = ""
                break

            if open_idx > 0:
                chunk = self._buffer[:open_idx]
                output.append(chunk)
                self._record_emitted(chunk)
                self._buffer = self._buffer[open_idx:]

            close_idx = self._buffer.find("]")
            newline_idx = self._buffer.find("\n")

            if newline_idx != -1 and (close_idx == -1 or newline_idx < close_idx):
                chunk = self._buffer[: newline_idx + 1]
                output.append(chunk)
                self._record_emitted(chunk)
                self._buffer = self._buffer[newline_idx + 1 :]
                continue

            if close_idx == -1:
                if len(self._buffer) > self._max_bracket_len:
                    output.append(self._buffer)
                    self._record_emitted(self._buffer)
                    self._buffer = ""
                break

            candidate = self._buffer[: close_idx + 1]
            self._buffer = self._buffer[close_idx + 1 :]
            entries = _resolve_bracket_entries(candidate, self._snapshot)
            if entries is None:
                output.append(candidate)
                self._record_emitted(candidate)
            elif entries:
                local_clause = _extract_local_claim_clause(
                    self._recent_emitted + " ",
                    len(self._recent_emitted),
                    len(self._recent_emitted),
                )
                kept: list[str] = []
                for entry in entries:
                    if self._enforce_claim_support and local_clause:
                        if not verify_claim_citation_support(local_clause, entry.parent).supported:
                            continue
                    tag = f"[{entry.doc_id}:p{entry.page_number}]"
                    if tag not in kept:
                        kept.append(tag)
                if kept:
                    joined = "".join(kept)
                    output.append(joined)
                    self._record_emitted(joined)
                elif output and output[-1].endswith(" "):
                    output[-1] = output[-1].rstrip(" ")
            elif output and output[-1].endswith(" "):
                # Phantom/unsupported citation suppressed cleanly; trim dangling space
                output[-1] = output[-1].rstrip(" ")

        return "".join(output)

    def flush(self) -> str:
        """Flush any remaining buffered text when streaming ends."""
        if not self._buffer:
            return ""
        tail = self._buffer
        self._buffer = ""
        # Never flush an unclosed phantom alias fragment if it matches a complete bracket
        entries = _resolve_bracket_entries(tail, self._snapshot)
        if entries is not None:
            return "".join(f"[{e.doc_id}:p{e.page_number}]" for e in entries)
        return tail


def validate_and_normalize_citations(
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
    normalized = re.sub(r"[ \t]{2,}", " ", normalized).strip()
    return normalized, list(emitted_items.values())


def build_retrieved_reference_citations(
    allowed_parents: list[ScoredParent] | list[ParentChunkRecord],
    max_items: int = 3,
    *,
    min_score: float = 0.25,
) -> list[CitationItem]:
    """Fallback attaching reranker-approved sources when a grounded answer omits inline tags."""
    scored_pairs: list[tuple[ParentChunkRecord, float]] = []
    for entry in allowed_parents:
        if isinstance(entry, ScoredParent):
            scored_pairs.append((entry.parent, float(entry.score)))
        else:
            scored_pairs.append((entry, 1.0))

    scored_pairs.sort(key=lambda item: item[1], reverse=True)
    seen: set[tuple[str, int]] = set()
    items: list[CitationItem] = []
    for parent, score in scored_pairs:
        if score < min_score and items:
            continue
        if score < min_score:
            continue
        key = (parent.doc_id, parent.page_number)
        if key in seen:
            continue
        seen.add(key)
        items.append(
            _make_citation_item(
                parent,
                score,
                citation_mode="retrieved_reference",
                citation_verified=True,
            )
        )
        if len(items) >= max_items:
            break
    return items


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
