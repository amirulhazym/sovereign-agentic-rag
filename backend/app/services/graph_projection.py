"""Bounded, evidence-only projection for the default workspace."""

import hashlib
import re

from app.repositories.neo4j_graph_repo import GraphEdge, GraphEdgeProvenance, GraphEntity

_VERBS = {
    "owns": "OWNS",
    "memiliki": "OWNS",
    "manages": "MANAGES",
    "mengurus": "MANAGES",
    "reports to": "REPORTS_TO",
    "melapor kepada": "REPORTS_TO",
    "depends on": "DEPENDS_ON",
    "bergantung pada": "DEPENDS_ON",
    "escalates to": "ESCALATES_TO",
    "located in": "LOCATED_IN",
}
_LINE = re.compile(r"([\w -]{1,80}?) (" + "|".join(_VERBS) + r") ([\w -]{1,80})[.]?", re.I)


def _key(*values):
    return hashlib.sha256("\0".join(values).encode()).hexdigest()


async def project_document(repo, col, doc, revision, parents):
    entities = {}
    edges = {}
    for p in parents:
        if p.doc_id != doc or p.collection_id != col:
            raise ValueError("parent scope mismatch")
        for line in p.content.splitlines():
            match = _LINE.fullmatch(line.strip().lstrip("-* "))
            if not match:
                continue
            a, verb, b = match.groups()
            src, dst = (_key("default", col, n.strip().casefold()) for n in (a, b))
            rel = _VERBS[verb.lower()]
            for key, name in ((src, a), (dst, b)):
                entities[key] = GraphEntity(
                    entity_id=key,
                    name=name.strip(),
                    entity_type="entity",
                    tenant_id="default",
                    collection_id=col,
                )
            edge_id = _key(doc, revision, p.parent_id, src, rel, dst)
            edges[edge_id] = GraphEdge(
                edge_id=edge_id,
                source_id=src,
                target_id=dst,
                relation_type=rel,
                provenance=GraphEdgeProvenance(
                    tenant_id="default",
                    collection_id=col,
                    doc_id=doc,
                    revision=revision,
                    page_number=p.page_number,
                    chunk_id=p.parent_id,
                ),
            )
            if len(edges) > 500:
                raise ValueError("projection limit")
    await repo.replace_projection(col, doc, list(entities.values()), list(edges.values()))
