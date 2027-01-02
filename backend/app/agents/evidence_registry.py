"""Turn-scoped immutable evidence identity registry for Sovereign Agentic RAG v3.4.1.

Guarantees that every evidence passage exposed to an LLM during a turn receives
exactly one stable, immutable alias at first exposure. Subsequent evidence additions,
reranking, or alphabetical sorting NEVER mutate an already-assigned alias.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from app.providers.embeddings import ScoredParent
from app.schemas.workspace import ParentChunkRecord


def _stable_evidence_key(parent: ParentChunkRecord) -> tuple[str, str, int, str]:
    """Canonical identity tuple for deduplicating evidence within a turn."""
    return (parent.collection_id, parent.doc_id, int(parent.page_number), parent.parent_id)


@dataclass(frozen=True, slots=True)
class EvidenceEntry:
    """Immutable binding between a turn-scoped alias and a verified ParentChunkRecord."""

    alias: str
    numeric_index: int
    parent_id: str
    doc_id: str
    collection_id: str
    filename: str
    page_number: int
    revision: str
    score: float
    parent: ParentChunkRecord


@dataclass(frozen=True, slots=True)
class EvidenceSnapshot:
    """Frozen validation snapshot used by prompts, StreamingCitationGuard, and CitationValidator."""

    prefix: str
    entries: tuple[EvidenceEntry, ...]
    by_alias: Mapping[str, EvidenceEntry]
    by_numeric: Mapping[int, EvidenceEntry]
    by_doc_page: Mapping[tuple[str, int], EvidenceEntry]
    by_parent_id: Mapping[str, EvidenceEntry]

    def resolve_alias_token(self, raw_alias: str) -> EvidenceEntry | None:
        """Resolve an exposed alias like 'S1' or '1' strictly against immutable bindings."""
        key = raw_alias.strip().upper()
        if not key:
            return None
        if key in self.by_alias:
            return self.by_alias[key]
        if key.isdigit():
            return self.by_numeric.get(int(key))
        return None

    def resolve_numeric(self, num: int) -> EvidenceEntry | None:
        """Resolve a 1-based numeric alias strictly against immutable bindings."""
        return self.by_numeric.get(num)

    def resolve_doc_page(self, doc_or_filename: str, page: int) -> EvidenceEntry | None:
        """Resolve a canonical [doc_id:pN] or [filename:pN] reference."""
        return self.by_doc_page.get((doc_or_filename.strip(), int(page)))


class EvidenceRegistry:
    """Append-only turn-scoped evidence registry with immutable first-exposure alias bindings.

    - Assigns stable aliases (`S1`, `S2`, ... or `1`, `2`, ...) at first exposure.
    - Deduplicates by stable evidence identity `(collection_id, doc_id, page_number, parent_id)`.
    - Keeps ranking (`ranked_parents()`) completely independent from citation alias identity.
    - Optionally enforces collection authorization and READY document revision checks.
    """

    def __init__(
        self,
        *,
        prefix: str = "S",
        allowed_collection_ids: Iterable[str] | None = None,
        ready_revisions: Mapping[str, str] | None = None,
    ) -> None:
        self._prefix = prefix.upper()
        self._allowed_collections: frozenset[str] | None = (
            frozenset(allowed_collection_ids) if allowed_collection_ids is not None else None
        )
        self._ready_revisions: dict[str, str] | None = (
            dict(ready_revisions) if ready_revisions is not None else None
        )
        self._order: list[tuple[str, str, int, str]] = []
        self._entries: dict[tuple[str, str, int, str], EvidenceEntry] = {}
        self._by_parent_id: dict[str, tuple[str, str, int, str]] = {}

    @property
    def prefix(self) -> str:
        return self._prefix

    def __len__(self) -> int:
        return len(self._order)

    def is_authorized(self, parent: ParentChunkRecord, revision: str = "") -> bool:
        """Check collection scope, READY status, and revision match when constraints are active."""
        if (
            self._allowed_collections is not None
            and parent.collection_id not in self._allowed_collections
        ):
            return False
        if self._ready_revisions is not None:
            expected_rev = self._ready_revisions.get(parent.doc_id)
            if expected_rev is None:
                return False
            if revision and expected_rev and revision != expected_rev:
                return False
        return True

    def register(
        self,
        parent: ParentChunkRecord,
        score: float = 1.0,
        *,
        revision: str = "",
    ) -> str | None:
        """Register evidence once and return its immutable alias, or None if unauthorized/stale."""
        if not self.is_authorized(parent, revision=revision):
            return None

        resolved_rev = revision
        if not resolved_rev and self._ready_revisions is not None:
            resolved_rev = self._ready_revisions.get(parent.doc_id, "")

        # Deduplicate by parent_id or full identity tuple without ever changing assigned alias.
        existing_key = self._by_parent_id.get(parent.parent_id)
        if existing_key is None:
            existing_key = _stable_evidence_key(parent)
            if existing_key not in self._entries:
                existing_key = None

        if existing_key is not None:
            prev = self._entries[existing_key]
            if float(score) > prev.score:
                self._entries[existing_key] = EvidenceEntry(
                    alias=prev.alias,
                    numeric_index=prev.numeric_index,
                    parent_id=prev.parent_id,
                    doc_id=prev.doc_id,
                    collection_id=prev.collection_id,
                    filename=prev.filename,
                    page_number=prev.page_number,
                    revision=prev.revision or resolved_rev,
                    score=float(score),
                    parent=prev.parent,
                )
            return prev.alias

        key = _stable_evidence_key(parent)
        idx = len(self._order) + 1
        alias = f"{self._prefix}{idx}" if self._prefix else str(idx)
        entry = EvidenceEntry(
            alias=alias,
            numeric_index=idx,
            parent_id=parent.parent_id,
            doc_id=parent.doc_id,
            collection_id=parent.collection_id,
            filename=parent.filename,
            page_number=int(parent.page_number),
            revision=resolved_rev,
            score=float(score),
            parent=parent,
        )
        self._order.append(key)
        self._entries[key] = entry
        self._by_parent_id[parent.parent_id] = key
        return alias

    def register_many(
        self,
        items: Iterable[ScoredParent | ParentChunkRecord],
        *,
        revisions_by_doc: Mapping[str, str] | None = None,
    ) -> list[str]:
        """Register a sequence of parents in exact exposure order."""
        aliases: list[str] = []
        for item in items:
            if isinstance(item, ScoredParent):
                parent, score = item.parent, float(item.score)
            else:
                parent, score = item, 1.0
            rev = (revisions_by_doc or {}).get(parent.doc_id, "")
            alias = self.register(parent, score, revision=rev)
            if alias is not None:
                aliases.append(alias)
        return aliases

    def ordered_entries(self) -> list[EvidenceEntry]:
        """Return entries in exact first-exposure insertion order."""
        return [self._entries[k] for k in self._order]

    def ranked_parents(self) -> list[ScoredParent]:
        """Return collected ScoredParents sorted by descending score (independent of alias)."""
        items = [
            ScoredParent(parent=self._entries[k].parent, score=self._entries[k].score)
            for k in self._order
        ]
        items.sort(key=lambda sp: sp.score, reverse=True)
        return items

    def snapshot(self) -> EvidenceSnapshot:
        """Create an immutable frozen snapshot for citation validation and streaming."""
        entries = tuple(self._entries[k] for k in self._order)
        by_alias: dict[str, EvidenceEntry] = {}
        by_numeric: dict[int, EvidenceEntry] = {}
        by_doc_page: dict[tuple[str, int], EvidenceEntry] = {}
        by_parent_id: dict[str, EvidenceEntry] = {}

        for entry in entries:
            by_alias[entry.alias.upper()] = entry
            by_numeric[entry.numeric_index] = entry
            by_parent_id[entry.parent_id] = entry
            for candidate_id in (entry.doc_id, entry.filename):
                if not candidate_id:
                    continue
                dp_key = (candidate_id, entry.page_number)
                prev = by_doc_page.get(dp_key)
                if prev is None or entry.score > prev.score:
                    by_doc_page[dp_key] = entry

        return EvidenceSnapshot(
            prefix=self._prefix,
            entries=entries,
            by_alias=by_alias,
            by_numeric=by_numeric,
            by_doc_page=by_doc_page,
            by_parent_id=by_parent_id,
        )

    @classmethod
    def from_allowed_parents(
        cls,
        allowed_parents: Iterable[ScoredParent | ParentChunkRecord],
        *,
        prefix: str = "",
        preserve_order: bool = True,
    ) -> EvidenceSnapshot:
        """Build a snapshot from a caller's parent list, preserving exposure order by default."""
        pairs: list[ScoredParent] = []
        for entry in allowed_parents:
            if isinstance(entry, ScoredParent):
                pairs.append(entry)
            else:
                pairs.append(ScoredParent(parent=entry, score=1.0))

        if not preserve_order:
            pairs = sorted(
                pairs,
                key=lambda sp: (sp.parent.doc_id, sp.parent.page_number, sp.parent.parent_id),
            )

        reg = cls(prefix=prefix)
        reg.register_many(pairs)
        return reg.snapshot()
