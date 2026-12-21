"""Post-generation CitationValidator, StreamingCitationGuard, and bilingual GracefulRefusal.

Supports deterministic mapping of short numeric aliases (`[1]`, `[2]`, `[1, 2]`, `[Source 1]`)
as well as explicit `[doc_id:pX]` / `[doc_id, page X]` references back to verified
`[doc_id:pX]` citation keys, strips phantom citations pre-emit during streaming, and
provides a verified retrieved-sources fallback when grounded text omits inline tags.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.providers.embeddings import ScoredParent
from app.schemas.workspace import ParentChunkRecord

_DOC_CITATION_PATTERN = re.compile(
    r"\[(?P<doc_id>[A-Za-z0-9_.\-]+)\s*(?:[:,]\s*(?:page|p\.?|)\s*|page\s+)(?P<page>\d+)\]"
)
_ALIAS_CITATION_PATTERN = re.compile(
    r"\[(?:(?:Source|Ref|Sumber)\s*)?(?P<nums>\d+(?:\s*[,;]\s*\d+)*)\]",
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


def _build_snippet(content: str, max_chars: int = 280) -> str:
    collapsed = re.sub(r"\s+", " ", content).strip()
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def _prepare_lookup_maps(
    allowed_parents: list[ScoredParent] | list[ParentChunkRecord],
) -> tuple[
    dict[int, tuple[ParentChunkRecord, float]],
    dict[tuple[str, int], tuple[ParentChunkRecord, float]],
]:
    """Build 1-based deterministic alias map (matching prompts.py sort) and (doc_id, page) map."""
    pairs: list[tuple[ParentChunkRecord, float]] = []
    for entry in allowed_parents:
        if isinstance(entry, ScoredParent):
            pairs.append((entry.parent, float(entry.score)))
        else:
            pairs.append((entry, 1.0))

    sorted_pairs = sorted(
        pairs,
        key=lambda item: (item[0].doc_id, item[0].page_number, item[0].parent_id),
    )

    alias_map: dict[int, tuple[ParentChunkRecord, float]] = {}
    doc_page_map: dict[tuple[str, int], tuple[ParentChunkRecord, float]] = {}
    for idx, (parent, score) in enumerate(sorted_pairs, start=1):
        alias_map[idx] = (parent, score)
        for candidate_id in (parent.doc_id, parent.filename):
            if not candidate_id:
                continue
            key = (candidate_id, parent.page_number)
            if key not in doc_page_map or score > doc_page_map[key][1]:
                doc_page_map[key] = (parent, score)

    return alias_map, doc_page_map


def _make_citation_item(
    parent: ParentChunkRecord,
    score: float,
    citation_mode: Literal["inline", "retrieved_reference"] = "inline",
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
    )


def _resolve_bracket_token(
    bracket_text: str,
    alias_map: dict[int, tuple[ParentChunkRecord, float]],
    doc_page_map: dict[tuple[str, int], tuple[ParentChunkRecord, float]],
    emitted_items: dict[tuple[str, int], CitationItem] | None = None,
) -> str | None:
    """Resolve one `[...]` bracket segment.

    Returns:
    - canonical string (`[doc_id:pX]` or `[doc1:p1][doc2:p2]`) if valid citation/alias
    - `""` if it looks like a phantom citation/alias (must be stripped)
    - `None` if it is ordinary non-citation bracketed prose (leave untouched)
    """
    alias_match = _ALIAS_CITATION_PATTERN.fullmatch(bracket_text)
    if alias_match:
        nums = [int(n.strip()) for n in re.split(r"[,;]", alias_match.group("nums")) if n.strip()]
        resolved_tags: list[str] = []
        for num in nums:
            entry = alias_map.get(num)
            if entry is None:
                continue
            parent, score = entry
            key = (parent.doc_id, parent.page_number)
            canonical = f"[{parent.doc_id}:p{parent.page_number}]"
            if canonical not in resolved_tags:
                resolved_tags.append(canonical)
            if emitted_items is not None and key not in emitted_items:
                emitted_items[key] = _make_citation_item(parent, score, "inline")
        return "".join(resolved_tags)

    doc_match = _DOC_CITATION_PATTERN.fullmatch(bracket_text)
    if doc_match:
        doc_id = doc_match.group("doc_id")
        page = int(doc_match.group("page"))
        key = (doc_id, page)
        entry = doc_page_map.get(key)
        if entry is None:
            return ""
        parent, score = entry
        canonical_key = (parent.doc_id, parent.page_number)
        canonical = f"[{parent.doc_id}:p{parent.page_number}]"
        if emitted_items is not None and canonical_key not in emitted_items:
            emitted_items[canonical_key] = _make_citation_item(parent, score, "inline")
        return canonical

    return None


class StreamingCitationGuard:
    """Pre-emit streaming buffer converting `[1]` aliases to `[doc_id:pX]` and blocking phantoms.

    Holds short `[...]` bracket sequences until `]` arrives so phantom references never
    flash on screen and valid `[1]` aliases render immediately as clickable `[doc_id:pX]` pills.
    """

    def __init__(
        self,
        allowed_parents: list[ScoredParent] | list[ParentChunkRecord],
        max_bracket_len: int = 80,
    ) -> None:
        self._alias_map, self._doc_page_map = _prepare_lookup_maps(allowed_parents)
        self._max_bracket_len = max_bracket_len
        self._buffer = ""

    def feed(self, delta: str) -> str:
        """Consume a raw stream delta and emit safe citation-validated text."""
        self._buffer += delta
        output: list[str] = []

        while self._buffer:
            open_idx = self._buffer.find("[")
            if open_idx == -1:
                output.append(self._buffer)
                self._buffer = ""
                break

            if open_idx > 0:
                output.append(self._buffer[:open_idx])
                self._buffer = self._buffer[open_idx:]

            close_idx = self._buffer.find("]")
            newline_idx = self._buffer.find("\n")

            if newline_idx != -1 and (close_idx == -1 or newline_idx < close_idx):
                output.append(self._buffer[: newline_idx + 1])
                self._buffer = self._buffer[newline_idx + 1 :]
                continue

            if close_idx == -1:
                if len(self._buffer) > self._max_bracket_len:
                    output.append(self._buffer)
                    self._buffer = ""
                break

            candidate = self._buffer[: close_idx + 1]
            self._buffer = self._buffer[close_idx + 1 :]
            resolved = _resolve_bracket_token(candidate, self._alias_map, self._doc_page_map)
            if resolved is None:
                output.append(candidate)
            elif resolved:
                output.append(resolved)
            # Empty string means phantom citation was suppressed cleanly before emit

        return "".join(output)

    def flush(self) -> str:
        """Flush any remaining buffered text when streaming ends."""
        if not self._buffer:
            return ""
        tail = self._buffer
        self._buffer = ""
        return tail


def validate_and_normalize_citations(
    text: str,
    allowed_parents: list[ScoredParent] | list[ParentChunkRecord],
) -> tuple[str, list[CitationItem]]:
    """Map `[1]` aliases & normalize `[doc_id:pX]` drift while stripping phantom citations."""
    alias_map, doc_page_map = _prepare_lookup_maps(allowed_parents)
    emitted_items: dict[tuple[str, int], CitationItem] = {}

    def _replace_bracket(match: re.Match[str]) -> str:
        raw_bracket = match.group(0)
        resolved = _resolve_bracket_token(
            raw_bracket, alias_map, doc_page_map, emitted_items=emitted_items
        )
        if resolved is None:
            return raw_bracket
        return resolved

    normalized = _COMBINED_BRACKET_PATTERN.sub(_replace_bracket, text)
    # Clean spacing artifacts left behind when phantom citations are stripped
    normalized = re.sub(r"[ \t]+([.,;:!?])", r"\1", normalized)
    normalized = re.sub(r"[ \t]{2,}", " ", normalized).strip()
    return normalized, list(emitted_items.values())


def build_retrieved_reference_citations(
    allowed_parents: list[ScoredParent] | list[ParentChunkRecord],
    max_items: int = 3,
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
        key = (parent.doc_id, parent.page_number)
        if key in seen:
            continue
        seen.add(key)
        items.append(_make_citation_item(parent, score, citation_mode="retrieved_reference"))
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
