"""Optional GraphRAG planner augmentation with provenance validation & graceful outage fallback.

Selects graph traversal ONLY for multi-hop / relationship queries and merges validated paths
with text evidence. Any edge lacking an active, authorized supporting document is discarded.
When Neo4j is disabled or unavailable, degrades cleanly to text-only evidence with explicit
incomplete-coverage metadata.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.core.access_context import AccessContext
from app.repositories.neo4j_graph_repo import GraphUnavailableError, InMemoryGraphRepository

_RELATIONSHIP_PATTERNS = re.compile(
    r"\b("
    r"who\s+(?:manages|owns|escalates|reports\s+to|is\s+responsible|handles)"
    r"|escalation\s+(?:path|authority|chain)"
    r"|managed\s+by|owned\s+by|belongs\s+to|member\s+of|depends\s+on"
    r"|siapa\s+(?:urus|bertanggungjawab|eskalasi)"
    r")\b",
    re.IGNORECASE,
)


def is_relationship_query(query: str) -> bool:
    """Return True only when the query asks about entity relationships or multi-hop chains."""
    return bool(_RELATIONSHIP_PATTERNS.search(query or ""))


class GraphAugmentationResult(BaseModel):
    """Structured graph-augmentation outcome merged alongside Qdrant text evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    used: bool = False
    graph_available: bool = True
    incomplete_coverage: bool = False
    truncated_by_hop_limit: bool = False
    verified_paths: list[dict[str, Any]] = Field(default_factory=list)
    conflict_notes: list[str] = Field(default_factory=list)
    note: str = ""


class GraphAugmentationService:
    """Planner-side optional GraphRAG coordinator (default OFF)."""

    def __init__(
        self,
        *,
        graph_repo: InMemoryGraphRepository | Any | None = None,
        enabled: bool = False,
        max_hops: int = 2,
        max_results: int = 20,
        timeout_seconds: float = 3.0,
    ) -> None:
        self._repo = graph_repo
        self._enabled = bool(enabled)
        self._max_hops = max(1, int(max_hops))
        self._max_results = max(1, int(max_results))
        self._timeout_seconds = max(0.5, float(timeout_seconds))

    async def augment(
        self,
        *,
        query: str,
        seed_entities: list[str],
        access_context: AccessContext,
        active_doc_ids: set[str] | None = None,
    ) -> GraphAugmentationResult:
        """Augment relationship queries with provenance-verified graph paths, or degrade safely."""
        if not self._enabled or self._repo is None:
            return GraphAugmentationResult(
                used=False,
                graph_available=True,
                note="GraphRAG disabled by configuration.",
            )
        if not is_relationship_query(query) or not seed_entities:
            return GraphAugmentationResult(
                used=False,
                graph_available=True,
                note="Query does not require relationship graph traversal.",
            )

        collected_paths: list[dict[str, Any]] = []
        conflict_notes: list[str] = []
        truncated = False

        try:
            for entity in seed_entities[:5]:
                res = await self._repo.query_entity_neighborhood(
                    entity_name=entity,
                    access_context=access_context,
                    max_hops=self._max_hops,
                    max_results=self._max_results,
                    timeout_seconds=self._timeout_seconds,
                    active_doc_ids=active_doc_ids,
                )
                if res.get("truncated_by_hop_limit"):
                    truncated = True
                conflict_notes.extend(res.get("conflict_notes", []))
                for path in res.get("paths", []):
                    edges = path.get("edges", [])
                    # Every edge MUST carry authorized, active supporting source provenance
                    if not edges:
                        continue
                    valid = all(
                        bool(e.get("doc_id"))
                        and bool(e.get("chunk_id"))
                        and access_context.can_access_document(
                            str(e.get("collection_id", "")), str(e.get("doc_id", ""))
                        )
                        and (active_doc_ids is None or str(e.get("doc_id", "")) in active_doc_ids)
                        for e in edges
                    )
                    if valid:
                        collected_paths.append(path)
        except GraphUnavailableError:
            return GraphAugmentationResult(
                used=True,
                graph_available=False,
                incomplete_coverage=True,
                verified_paths=[],
                note="Graph store unavailable; fell back to permitted text evidence only.",
            )

        return GraphAugmentationResult(
            used=True,
            graph_available=True,
            incomplete_coverage=truncated,
            truncated_by_hop_limit=truncated,
            verified_paths=collected_paths[: self._max_results],
            conflict_notes=conflict_notes,
            note="Hop limit reached; answer restricted to verified paths." if truncated else "",
        )
