import os
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.core.access_context import AccessContext
from app.repositories.neo4j_graph_repo import InMemoryGraphRepository, Neo4jGraphRepository
from app.services.chat_service import verified_paths_from_parents
from app.services.graph_projection import project_document


@pytest.mark.parametrize("live", [False, True])
async def test_projection(live):
    repo = InMemoryGraphRepository()
    if live:
        if not os.getenv("DISPOSABLE_NEO4J_URI"):
            pytest.skip("requires disposable Neo4j")
        repo = Neo4jGraphRepository(
            uri=os.environ["DISPOSABLE_NEO4J_URI"],
            username="neo4j",
            password=os.environ["DISPOSABLE_NEO4J_PASSWORD"],
        )
    col = uuid4().hex
    ctx = AccessContext(allowed_collection_ids=(col,))
    parents = {}

    async def add(doc, txt, rev):
        p = SimpleNamespace(
            collection_id=col, doc_id=doc, parent_id=doc, page_number=1, content=txt
        )
        parents[doc] = p
        await project_document(repo, col, doc, rev, [p])

    async def paths():
        res = await repo.query_entity_neighborhood(
            access_context=ctx, entity_name="Team Orion", max_hops=2, timeout_seconds=10
        )
        return res["paths"]

    try:
        await add("a", "Team Orion owns Node Delta.", "1")
        for _ in range(2):
            await add("b", "Node Delta reports to Director Lim.", "2")
        rows = await paths()
        assert sorted(r["hop_count"] for r in rows) == [1, 2]
        assert verified_paths_from_parents(rows, parents, {"a": "1", "b": "2"}) == (2, ["a", "b"])
        await add("b", "No links.", "3")
        assert len(await paths()) == 1
        await repo.delete_document_edges(tenant_id="default", collection_id=col, doc_id="a")
        assert not await paths()
    finally:
        if live:
            await repo.close()
