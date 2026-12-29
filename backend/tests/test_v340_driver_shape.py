"""Verify driver query and service contract without requiring a running graph."""

from unittest.mock import MagicMock

import pytest

from app.core.access_context import AccessContext
from app.repositories.neo4j_graph_repo import Neo4jGraphRepository


@pytest.mark.asyncio
async def test_driver_query_scopes_intermediate_nodes_and_projects_service_edges():
    pytest.importorskip("neo4j")
    repo = Neo4jGraphRepository(uri="bolt://localhost", username="test", password="")
    repo._driver = MagicMock()
    session = repo._driver.session.return_value.__aenter__.return_value
    await repo.query_entity_neighborhood(
        entity_name="Payments",
        max_hops=1,
        timeout_seconds=1.25,
        access_context=AccessContext(allowed_collection_ids=("a",), allowed_document_ids=("d",)),
    )
    query, params = session.run.await_args.args
    assert " AS edges" in str(query)
    assert "nodes(p)" in str(query)
    assert "*1..2" not in str(query)
    assert params["allowed_documents"] == ["d"]
    assert query.timeout == 1.25
