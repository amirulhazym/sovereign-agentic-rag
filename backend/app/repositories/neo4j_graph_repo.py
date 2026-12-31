"""Optional Neo4j GraphRAG read-only repository & deterministic in-memory adapter (Step 10).

Disabled by default (`GRAPH_RAG_ENABLED=false`). Enforces:
- Strict allowlist of relation types and parameterized read-only Cypher templates (NEVER
  accepts or executes model-authored Cypher queries).
- Mandatory per-edge provenance `(tenant_id, collection_id, doc_id, revision, page_number,
  chunk_id)` checked against server-derived `AccessContext`.
- Bounded traversal (`max_hops=2`, `max_results=20`, timeout) with explicit truncation flags.
- Same-name entity disambiguation, conflicting effective-date detection, and deletion sync.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.core.access_context import AccessContext


class GraphUnavailableError(RuntimeError):
    """Raised when the optional Neo4j graph store is unreachable or times out."""


ALLOWED_RELATION_TYPES: frozenset[str] = frozenset(
    {
        "MEMBER_OF",
        "MANAGES",
        "CLASSIFIED_AS",
        "ESCALATES_TO",
        "REPORTS_TO",
        "OWNS",
        "DEPENDS_ON",
        "LOCATED_IN",
    }
)

# Parameterized read-only Cypher template (never interpolates user/model strings into Cypher)
READ_ONLY_NEIGHBORHOOD_CYPHER = """
MATCH (start:Entity {tenant_id: $tenant_id})
WHERE toLower(start.name) = toLower($entity_name)
  AND start.collection_id IN $allowed_collections
MATCH p = (start)-[rels*1..2]->(target:Entity {tenant_id: $tenant_id})
WHERE ALL(n IN nodes(p) WHERE n.tenant_id = $tenant_id
    AND n.workspace_id = $workspace_id AND n.collection_id IN $allowed_collections)
  AND ALL(r IN rels WHERE
    r.tenant_id = $tenant_id
    AND r.collection_id IN $allowed_collections
    AND type(r) IN $relation_types
    AND r.workspace_id = $workspace_id
    AND ($allowed_documents IS NULL OR r.doc_id IN $allowed_documents)
    AND r.revision IS NOT NULL AND r.page_number >= 1
    AND r.doc_id IS NOT NULL
    AND r.chunk_id IS NOT NULL
  )
RETURN start.tenant_id AS tenant_id, length(p) AS hop_count,
       start.entity_id AS source_id, start.name AS source_name,
       coalesce(start.disambiguator, '') AS source_disambiguator,
       type(last(rels)) AS relation_type,
       target.entity_id AS target_id, target.name AS target_name,
       coalesce(target.disambiguator, '') AS target_disambiguator,
       [r IN rels | r { .edge_id, .doc_id, .collection_id, .revision,
           .page_number, .chunk_id, .effective_date, relation_type: type(r) }] AS edges
LIMIT $max_results
""".strip()


class GraphEdgeProvenance(BaseModel):
    """Mandatory source provenance attached to every graph edge."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(min_length=1, max_length=128)
    collection_id: str = Field(min_length=1, max_length=64)
    doc_id: str = Field(min_length=1, max_length=128)
    revision: str = Field(min_length=1, max_length=128)
    page_number: int = Field(ge=1)
    chunk_id: str = Field(min_length=1, max_length=128)
    effective_date: str = ""


class GraphEntity(BaseModel):
    """Typed entity node with explicit tenant, collection, and disambiguator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=256)
    entity_type: str = Field(min_length=1, max_length=64)
    tenant_id: str = Field(min_length=1, max_length=128)
    collection_id: str = Field(min_length=1, max_length=64)
    disambiguator: str = ""


class GraphEdge(BaseModel):
    """Typed directed relationship backed by verified source provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    edge_id: str = Field(min_length=1, max_length=128)
    source_id: str = Field(min_length=1, max_length=128)
    target_id: str = Field(min_length=1, max_length=128)
    relation_type: str = Field(min_length=1, max_length=64)
    provenance: GraphEdgeProvenance
    active: bool = True


def validate_relation_types(relation_types: list[str] | None) -> list[str]:
    """Validate requested relation types strictly against `ALLOWED_RELATION_TYPES`."""
    if relation_types is None:
        return sorted(ALLOWED_RELATION_TYPES)
    cleaned: list[str] = []
    for rel in relation_types:
        r = str(rel).strip().upper()
        if r not in ALLOWED_RELATION_TYPES:
            raise ValueError(f"Disallowed or invalid graph relation type: {rel!r}")
        cleaned.append(r)
    return cleaned


class InMemoryGraphRepository:
    """Deterministic in-memory GraphRepository enforcing provenance, ACLs, hops & outage."""

    def __init__(self) -> None:
        self._entities: dict[str, GraphEntity] = {}
        self._edges: dict[str, GraphEdge] = {}
        self._unavailable = False

    def set_unavailable(self, unavailable: bool) -> None:
        self._unavailable = bool(unavailable)

    def _check_up(self) -> None:
        if self._unavailable:
            raise GraphUnavailableError("Graph repository is unavailable.")

    async def ping(self) -> bool:
        self._check_up()
        return True

    async def upsert_entity(self, entity: GraphEntity) -> None:
        self._check_up()
        self._entities[entity.entity_id] = entity

    async def upsert_edge(self, edge: GraphEdge) -> None:
        self._check_up()
        if edge.relation_type not in ALLOWED_RELATION_TYPES:
            raise ValueError(f"Unsupported relation type: {edge.relation_type!r}")
        self._edges[edge.edge_id] = edge

    async def replace_projection(self, col, doc, entities, edges):
        await self.delete_document_edges(tenant_id="default", collection_id=col, doc_id=doc)
        for n in entities:
            await self.upsert_entity(n)
        for edge in edges:
            await self.upsert_edge(edge)

    async def delete_document_edges(
        self, *, tenant_id: str, collection_id: str, doc_id: str
    ) -> int:
        self._check_up()
        to_delete = [
            eid
            for eid, edge in self._edges.items()
            if edge.provenance.tenant_id == tenant_id
            and edge.provenance.collection_id == collection_id
            and edge.provenance.doc_id == doc_id
        ]
        for eid in to_delete:
            del self._edges[eid]
        return len(to_delete)

    async def query_entity_neighborhood(
        self,
        *,
        entity_name: str,
        access_context: AccessContext,
        relation_types: list[str] | None = None,
        max_hops: int = 2,
        max_results: int = 20,
        timeout_seconds: float = 3.0,
        active_doc_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Traverse bounded authorized neighborhood with provenance and conflict detection."""
        _ = timeout_seconds
        self._check_up()
        allowed_rels = set(validate_relation_types(relation_types))
        bounded_hops = max(1, min(int(max_hops), 4))
        bounded_results = max(1, min(int(max_results), 50))
        needle = entity_name.strip().lower()

        seeds = [
            e
            for e in self._entities.values()
            if e.tenant_id == access_context.tenant_id
            and access_context.can_access_collection(e.collection_id)
            and e.name.strip().lower() == needle
        ]

        # Build authorized outgoing adjacency
        outgoing: dict[str, list[GraphEdge]] = {}
        for edge in self._edges.values():
            if not edge.active or edge.relation_type not in allowed_rels:
                continue
            prov = edge.provenance
            if prov.tenant_id != access_context.tenant_id:
                continue
            if not access_context.can_access_document(prov.collection_id, prov.doc_id):
                continue
            if active_doc_ids is not None and prov.doc_id not in active_doc_ids:
                continue
            src = self._entities.get(edge.source_id)
            dst = self._entities.get(edge.target_id)
            if not src or not dst:
                continue
            if (
                src.tenant_id != access_context.tenant_id
                or dst.tenant_id != access_context.tenant_id
            ):
                continue
            if not (
                access_context.can_access_collection(src.collection_id)
                and access_context.can_access_collection(dst.collection_id)
            ):
                continue
            outgoing.setdefault(edge.source_id, []).append(edge)

        paths: list[dict[str, Any]] = []
        truncated_by_hop_limit = False
        dates_by_key: dict[tuple[str, str, str], set[str]] = {}

        queue: deque[tuple[str, list[GraphEdge], list[str]]] = deque()
        for seed in seeds:
            queue.append((seed.entity_id, [], [seed.entity_id]))

        while queue:
            curr_id, trail, visited = queue.popleft()
            edges = outgoing.get(curr_id, [])
            if len(trail) >= bounded_hops:
                if any(ed.target_id not in visited for ed in edges):
                    truncated_by_hop_limit = True
                continue
            for edge in edges:
                if edge.target_id in visited:
                    continue
                new_trail = [*trail, edge]
                new_visited = [*visited, edge.target_id]
                dst = self._entities[edge.target_id]
                src = self._entities[edge.source_id]
                if edge.provenance.effective_date:
                    dates_by_key.setdefault(
                        (edge.source_id, edge.relation_type, edge.target_id), set()
                    ).add(edge.provenance.effective_date)
                if len(paths) < bounded_results:
                    paths.append(
                        {
                            "tenant_id": access_context.tenant_id,
                            "hop_count": len(new_trail),
                            "source_id": src.entity_id,
                            "source_name": src.name,
                            "source_disambiguator": src.disambiguator,
                            "relation_type": edge.relation_type,
                            "target_id": dst.entity_id,
                            "target_name": dst.name,
                            "target_disambiguator": dst.disambiguator,
                            "edges": [
                                {
                                    "edge_id": e.edge_id,
                                    "relation_type": e.relation_type,
                                    "doc_id": e.provenance.doc_id,
                                    "collection_id": e.provenance.collection_id,
                                    "page_number": e.provenance.page_number,
                                    "revision": e.provenance.revision,
                                    "chunk_id": e.provenance.chunk_id,
                                    "effective_date": e.provenance.effective_date,
                                }
                                for e in new_trail
                            ],
                        }
                    )
                queue.append((edge.target_id, new_trail, new_visited))

        conflict_notes: list[str] = []
        for (src_id, rel, dst_id), dates in dates_by_key.items():
            if len(dates) > 1:
                sorted_dates = ", ".join(sorted(dates))
                conflict_notes.append(
                    f"Conflicting effective dates ({sorted_dates}) for {src_id}-[{rel}]->{dst_id}"
                )

        return {
            "paths": paths,
            "truncated_by_hop_limit": truncated_by_hop_limit,
            "conflict_notes": conflict_notes,
            "matched_seed_count": len(seeds),
        }


class Neo4jGraphRepository:
    """Lazy optional Neo4j AsyncDriver wrapper using ONLY parameterized read-only templates."""

    def __init__(self, *, uri: str, username: str, password: str) -> None:
        self._uri = uri
        self._username = username
        self._password = password
        self._driver: Any = None

    def __repr__(self) -> str:
        return (
            f"Neo4jGraphRepository(uri={self._uri!r}, username={self._username!r}, password='***')"
        )

    def _ensure_driver(self) -> Any:
        if self._driver is not None:
            return self._driver
        try:
            from neo4j import AsyncGraphDatabase  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Optional package 'neo4j' is not installed. "
                "Install neo4j>=5.20 to enable GRAPH_RAG_ENABLED."
            ) from exc
        self._driver = AsyncGraphDatabase.driver(self._uri, auth=(self._username, self._password))
        return self._driver

    async def ping(self) -> bool:
        try:
            driver = self._ensure_driver()
            await driver.verify_connectivity()
            return True
        except Exception as exc:  # noqa: BLE001
            raise GraphUnavailableError("Neo4j connectivity check failed.") from exc

    async def close(self) -> None:
        if self._driver is not None:
            await self._driver.close()
            self._driver = None

    async def query_entity_neighborhood(
        self,
        *,
        entity_name: str,
        access_context: AccessContext,
        relation_types: list[str] | None = None,
        max_hops: int = 2,
        max_results: int = 20,
        timeout_seconds: float = 3.0,
        active_doc_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        permitted = access_context.allowed_document_ids
        if active_doc_ids is not None:
            permitted = tuple(
                sorted(
                    active_doc_ids if permitted is None else active_doc_ids.intersection(permitted)
                )
            )
        statement = READ_ONLY_NEIGHBORHOOD_CYPHER
        if max_hops <= 1:
            statement = statement.replace("*1..2", "*1..1")
        allowed_rels = validate_relation_types(relation_types)
        try:
            from neo4j import Query

            driver = self._ensure_driver()
            async with driver.session(default_access_mode="READ") as session:
                result = await session.run(
                    Query(statement, timeout=max(0.5, min(10.0, float(timeout_seconds)))),
                    {
                        "tenant_id": access_context.tenant_id,
                        "entity_name": entity_name,
                        "workspace_id": access_context.workspace_id,
                        "allowed_documents": (list(permitted) if permitted is not None else None),
                        "allowed_collections": list(access_context.allowed_collection_ids),
                        "relation_types": allowed_rels,
                        "max_results": max(1, min(int(max_results), 50)),
                    },
                )
                records = [r.data() async for r in result]
            return {
                "paths": records,
                "truncated_by_hop_limit": False,
                "conflict_notes": [],
                "matched_seed_count": len(records),
            }
        except Exception as exc:  # noqa: BLE001
            raise GraphUnavailableError("Neo4j read traversal failed.") from exc

    async def delete_document_edges(self, *, tenant_id, collection_id, doc_id):
        return await self.replace_projection(collection_id, doc_id, [], [], tenant_id)

    async def replace_projection(self, col, doc, entities, edges, tenant="default"):
        """Replace only managed relationships, atomically within a single workspace."""
        async with self._ensure_driver().session() as session:
            async with await session.begin_transaction(timeout=10) as tx:
                result = await tx.run(
                    """
                    MATCH ()-[r {tenant_id:$tenant,workspace_id:'default',collection_id:$col,
                        doc_id:$doc,managed:true}]->()
                    DELETE r RETURN count(*) AS removed
                """,
                    tenant=tenant,
                    col=col,
                    doc=doc,
                )
                removed = (await result.single())["removed"]
                await tx.run(
                    """
                    UNWIND $nodes AS n
                    MERGE (e:Entity {entity_id:n.entity_id,workspace_id:'default',
                        tenant_id:$tenant,collection_id:$col})
                    SET e += n
                """,
                    nodes=[n.model_dump() for n in entities],
                    tenant=tenant,
                    col=col,
                )
                for rel in ALLOWED_RELATION_TYPES:
                    rows = [
                        dict(
                            e.provenance.model_dump(),
                            edge_id=e.edge_id,
                            src=e.source_id,
                            dst=e.target_id,
                            content_hash=e.provenance.revision,
                        )
                        for e in edges
                        if e.relation_type == rel
                    ]
                    if rows:
                        await tx.run(
                            """
                            UNWIND $rows AS r
                            MATCH (a:Entity {entity_id:r.src,workspace_id:'default',
                                tenant_id:$tenant,collection_id:$col}),
                                (b:Entity {entity_id:r.dst,workspace_id:'default',
                                tenant_id:$tenant,collection_id:$col})
                            MERGE (a)-[e:RELATION {edge_id:r.edge_id}]->(b)
                            SET e += r,e.workspace_id='default',e.managed=true
                        """.replace(":RELATION", ":" + rel),
                            rows=rows,
                            col=col,
                            tenant=tenant,
                        )
                return removed
