"""Opt-in real Neo4j contract test. Restrict writes to a unique fixture workspace."""

import os
from uuid import uuid4

import pytest

from app.core.access_context import AccessContext
from app.repositories.neo4j_graph_repo import Neo4jGraphRepository


@pytest.mark.asyncio
async def test_real_graph_scoped_two_hops():
    uri = os.getenv("DISPOSABLE_NEO4J_URI")
    if not uri:
        pytest.skip("requires disposable Neo4j")
    neo4j = pytest.importorskip("neo4j")
    pw = os.environ["DISPOSABLE_NEO4J_PASSWORD"]
    space = uuid4().hex
    repo = Neo4jGraphRepository(uri=uri, username="neo4j", password=pw)
    ctx = AccessContext(workspace_id=space, allowed_collection_ids=("ops",))
    async with neo4j.AsyncGraphDatabase.driver(uri, auth=("neo4j", pw)) as driver:
        async with driver.session() as s:
            try:
                result_write = await s.run(
                    """
                CREATE (a:Entity {name:'Orion',entity_id:'a'}),
                       (b:Entity {name:'Delta',entity_id:'b'}),
                       (c:Entity {name:'Lim',entity_id:'c'}),
                       (a)-[x:OWNS {doc_id:'d1',chunk_id:'p1'}]->(b),
                       (b)-[y:REPORTS_TO {doc_id:'d2',chunk_id:'p2'}]->(c)
                FOREACH (n IN [a,b,c] | SET n.workspace_id=$ws, n.tenant_id='default',
                        n.collection_id='ops')
                FOREACH (r IN [x,y] | SET r.workspace_id=$ws, r.tenant_id='default',
                        r.collection_id='ops',r.page_number=1,r.revision='v1')
                """,
                    ws=space,
                )
                await result_write.consume()

                async def paths(scope, hops):
                    res = await repo.query_entity_neighborhood(
                        access_context=scope,
                        entity_name="Orion",
                        max_hops=hops,
                        timeout_seconds=10,
                    )
                    return res["paths"]

                assert len(await paths(ctx, 1)) == 1
                from app.agents.graph_augmentation import GraphAugmentationService

                service = GraphAugmentationService(
                    graph_repo=repo, enabled=True, timeout_seconds=10
                )
                result = await service.augment(
                    query="Who owns Orion?",
                    seed_entities=["Orion"],
                    access_context=ctx,
                    active_doc_ids={"d1", "d2"},
                )
                assert any(p["hop_count"] == 2 for p in result.verified_paths)
                limited = await service.augment(
                    query="Who owns Orion?",
                    seed_entities=["Orion"],
                    access_context=ctx,
                    active_doc_ids={"d1"},
                )
                assert len(limited.verified_paths) == 1
                rows = await paths(ctx, 2)
                assert len(rows) == 2
                assert any([e["chunk_id"] for e in p["edges"]] == ["p1", "p2"] for p in rows)
                assert (
                    len(await paths(ctx.model_copy(update={"allowed_document_ids": ("d1",)}), 2))
                    == 1
                )
                assert not await paths(ctx.model_copy(update={"workspace_id": space + "x"}), 2)
                result_write = await s.run(
                    "MATCH (b:Entity {workspace_id:$ws, entity_id:'b'}) "
                    "SET b.collection_id='other'",
                    ws=space,
                )
                await result_write.consume()
                assert not await paths(ctx, 2)
            finally:
                await repo.close()
                result_write = await s.run(
                    "MATCH (n:Entity {workspace_id:$ws}) DETACH DELETE n", ws=space
                )
                await result_write.consume()
