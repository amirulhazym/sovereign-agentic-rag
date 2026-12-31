"""Step 10 TDD tests: optional Neo4j GraphRAG adapter (default OFF), provenance & outage safety."""

from __future__ import annotations

import pytest

from app.agents.graph_augmentation import GraphAugmentationService, is_relationship_query
from app.core.access_context import build_access_context
from app.core.config import Settings
from app.repositories.neo4j_graph_repo import (
    GraphEdge,
    GraphEdgeProvenance,
    GraphEntity,
    InMemoryGraphRepository,
)


def test_graph_rag_disabled_by_default_and_planner_selects_relationship_tasks_only() -> None:
    cfg = Settings()
    assert cfg.graph_rag_enabled is False
    assert is_relationship_query("Who escalates incidents for the server managed by Aina's team?")
    assert not is_relationship_query("What is the public holiday overtime rate?")


@pytest.mark.asyncio
async def test_graphrag_multi_hop_provenance_disambiguation_revocation_and_outage() -> None:
    graph = InMemoryGraphRepository()

    # Synthetic company fixture (Step 10 RED):
    # Aina (emp_1) -> MEMBER_OF -> Platform Ops (team_ops) -> MANAGES -> prod-db-01 (srv_1)
    # -> CLASSIFIED_AS -> Tier-1 (tier_1) -> ESCALATES_TO -> VP Infra (esc_vp)
    # Plus same-name disambiguation: Aina (emp_2, Finance) in a separate team
    # Plus unrelated tenant org_other with identical names
    entities = [
        GraphEntity(
            entity_id="emp_1",
            name="Aina",
            entity_type="Employee",
            tenant_id="org_a",
            collection_id="it_ops",
            disambiguator="Platform Ops",
        ),
        GraphEntity(
            entity_id="emp_2",
            name="Aina",
            entity_type="Employee",
            tenant_id="org_a",
            collection_id="finance_docs",
            disambiguator="Finance",
        ),
        GraphEntity(
            entity_id="team_ops",
            name="Platform Ops",
            entity_type="Team",
            tenant_id="org_a",
            collection_id="it_ops",
        ),
        GraphEntity(
            entity_id="srv_1",
            name="prod-db-01",
            entity_type="Server",
            tenant_id="org_a",
            collection_id="it_ops",
        ),
        GraphEntity(
            entity_id="tier_1",
            name="Tier-1",
            entity_type="ServiceTier",
            tenant_id="org_a",
            collection_id="it_ops",
        ),
        GraphEntity(
            entity_id="esc_vp",
            name="VP Infrastructure",
            entity_type="EscalationAuthority",
            tenant_id="org_a",
            collection_id="dr_policy",
        ),
        GraphEntity(
            entity_id="other_emp",
            name="Aina",
            entity_type="Employee",
            tenant_id="org_other",
            collection_id="it_ops",
            disambiguator="External Corp",
        ),
    ]
    for e in entities:
        await graph.upsert_entity(e)

    edges = [
        GraphEdge(
            edge_id="e1",
            source_id="emp_1",
            target_id="team_ops",
            relation_type="MEMBER_OF",
            provenance=GraphEdgeProvenance(
                tenant_id="org_a",
                collection_id="it_ops",
                doc_id="doc_roster",
                revision="r1",
                page_number=2,
                chunk_id="p_roster_2",
                effective_date="2026-01-01",
            ),
        ),
        GraphEdge(
            edge_id="e2",
            source_id="team_ops",
            target_id="srv_1",
            relation_type="MANAGES",
            provenance=GraphEdgeProvenance(
                tenant_id="org_a",
                collection_id="it_ops",
                doc_id="doc_cmdb",
                revision="r1",
                page_number=4,
                chunk_id="p_cmdb_4",
                effective_date="2026-01-01",
            ),
        ),
        GraphEdge(
            edge_id="e3",
            source_id="srv_1",
            target_id="tier_1",
            relation_type="CLASSIFIED_AS",
            provenance=GraphEdgeProvenance(
                tenant_id="org_a",
                collection_id="it_ops",
                doc_id="doc_cmdb",
                revision="r1",
                page_number=5,
                chunk_id="p_cmdb_5",
                effective_date="2026-06-01",
            ),
        ),
        GraphEdge(
            edge_id="e4",
            source_id="tier_1",
            target_id="esc_vp",
            relation_type="ESCALATES_TO",
            provenance=GraphEdgeProvenance(
                tenant_id="org_a",
                collection_id="dr_policy",
                doc_id="doc_dr",
                revision="r1",
                page_number=7,
                chunk_id="p_dr_7",
                effective_date="2026-01-01",
            ),
        ),
        # Conflicting newer effective date on same relation
        GraphEdge(
            edge_id="e4_conflict",
            source_id="tier_1",
            target_id="esc_vp",
            relation_type="ESCALATES_TO",
            provenance=GraphEdgeProvenance(
                tenant_id="org_a",
                collection_id="dr_policy",
                doc_id="doc_dr_addendum",
                revision="r2",
                page_number=1,
                chunk_id="p_dr_add_1",
                effective_date="2026-09-01",
            ),
        ),
        # Unrelated tenant edge (must NEVER leak to org_a!)
        GraphEdge(
            edge_id="e_other",
            source_id="other_emp",
            target_id="team_ops",
            relation_type="MEMBER_OF",
            provenance=GraphEdgeProvenance(
                tenant_id="org_other",
                collection_id="it_ops",
                doc_id="doc_other",
                revision="r1",
                page_number=1,
                chunk_id="p_other_1",
            ),
        ),
    ]
    for ed in edges:
        await graph.upsert_edge(ed)

    ctx_ops_only = build_access_context(
        principal_id="u1",
        tenant_id="org_a",
        allowed_collection_ids=["it_ops"],
    )
    ctx_full = build_access_context(
        principal_id="u2",
        tenant_id="org_a",
        allowed_collection_ids=["it_ops", "dr_policy"],
    )

    # 1. Parameterized allowlist rejects arbitrary non-allowlisted relation types / Cypher
    with pytest.raises(ValueError):
        await graph.query_entity_neighborhood(
            entity_name="Aina",
            access_context=ctx_full,
            relation_types=["DROP_DATABASE; MATCH (n) DETACH DELETE n"],
        )

    # 2. 2-hop bound from Aina reaches Platform Ops -> prod-db-01, flags beyond-limit deeper chain
    res_2hop = await graph.query_entity_neighborhood(
        entity_name="Aina",
        access_context=ctx_full,
        max_hops=2,
        max_results=20,
    )
    assert res_2hop["paths"]
    assert all(p["tenant_id"] == "org_a" for p in res_2hop["paths"])
    assert res_2hop["truncated_by_hop_limit"] is True
    # Finance Aina (outside it_ops/dr_policy) never leaks
    assert all("Finance" not in str(p) for p in res_2hop["paths"])

    # 3. 2-hop traversal from prod-db-01 reaches Tier-1 -> VP Infrastructure with conflicting dates
    res_esc = await graph.query_entity_neighborhood(
        entity_name="prod-db-01",
        access_context=ctx_full,
        max_hops=2,
        max_results=20,
    )
    targets = {p["target_name"] for p in res_esc["paths"]}
    assert "VP Infrastructure" in targets
    assert res_esc["conflict_notes"]

    # 4. Restricted access (no dr_policy) MUST NOT leak escalation authority from dr_policy
    res_restricted = await graph.query_entity_neighborhood(
        entity_name="prod-db-01",
        access_context=ctx_ops_only,
        max_hops=2,
        max_results=20,
    )
    assert "VP Infrastructure" not in {p["target_name"] for p in res_restricted["paths"]}

    # 5. Deleted/revoked source reconciliation removes edges cleanly
    deleted_count = await graph.delete_document_edges(
        tenant_id="org_a", collection_id="dr_policy", doc_id="doc_dr"
    )
    assert deleted_count == 1

    # 6. Augmentation service degrades gracefully to text-only evidence when Neo4j is down
    svc = GraphAugmentationService(
        graph_repo=graph,
        enabled=True,
        max_hops=2,
        max_results=20,
    )
    graph.set_unavailable(True)
    aug = await svc.augment(
        query="Who escalates incidents for prod-db-01?",
        seed_entities=["prod-db-01"],
        access_context=ctx_full,
        active_doc_ids={"doc_cmdb", "doc_dr_addendum"},
    )
    assert aug.graph_available is False
    assert aug.incomplete_coverage is True
    assert aug.verified_paths == []
