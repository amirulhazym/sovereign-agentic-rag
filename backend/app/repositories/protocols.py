"""Narrow storage, lexical search, vector, queue, and graph repository protocols.

Decouples application services from concrete SQLite, Qdrant, Redis, and Neo4j adapters so
local single-node deployments and distributed enterprise profiles share identical contracts.
"""

from __future__ import annotations

from typing import Any, Protocol

from app.core.access_context import AccessContext
from app.repositories.fts_index import WorkspaceProbeResult
from app.repositories.qdrant_repo import HybridSearchHit, SparseVectorData, VectorChunkUpsert
from app.schemas.workspace import (
    CollectionCreate,
    CollectionRead,
    DocumentRead,
    DocumentStatus,
    ParentChunkRecord,
)


class MetadataRepositoryProtocol(Protocol):
    """Relational metadata store contract (implemented by SQLite; portable to PostgreSQL)."""

    async def init_schema(self) -> None: ...

    async def ping(self) -> bool: ...

    async def close(self) -> None: ...

    async def create_collection(self, payload: CollectionCreate) -> CollectionRead: ...

    async def get_collection(self, collection_id: str) -> CollectionRead: ...

    async def list_collections(self) -> list[CollectionRead]: ...

    async def get_document(self, doc_id: str) -> DocumentRead: ...

    async def list_collection_documents(self, collection_id: str) -> list[DocumentRead]: ...

    async def update_document_status(
        self,
        doc_id: str,
        status: DocumentStatus,
        *,
        language: str | None = None,
        page_count: int | None = None,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> DocumentRead: ...

    async def delete_document(self, collection_id: str, doc_id: str) -> None: ...

    async def get_parent_chunks_by_ids(
        self, parent_ids: list[str]
    ) -> list[ParentChunkRecord]: ...


class LexicalSearchProtocol(Protocol):
    """Authorized lexical/metadata relevance probe contract (FTS5 / LIKE / PG tsvector)."""

    async def probe_workspace_relevance(
        self,
        query: str,
        *,
        allowed_collection_ids: list[str] | None = None,
        limit: int = 5,
    ) -> WorkspaceProbeResult: ...


class VectorStoreProtocol(Protocol):
    """Tenant-isolated dense + sparse hybrid vector retrieval seam."""

    async def ensure_collection(self) -> None: ...

    async def ping(self) -> bool: ...

    async def upsert_chunks(self, items: list[VectorChunkUpsert]) -> None: ...

    async def hybrid_search(
        self,
        *,
        collection_id: str,
        dense_vector: list[float],
        sparse_vector: SparseVectorData,
        top_k: int = 12,
        language: str | None = None,
        doc_type: str | None = None,
    ) -> list[HybridSearchHit]: ...

    async def delete_document(self, collection_id: str, doc_id: str) -> None: ...


class JobQueueProtocol(Protocol):
    """Durable background job queue contract shared by SQLite local runner and Redis profile."""

    async def enqueue_job(
        self,
        *,
        tenant_id: str,
        collection_id: str,
        doc_id: str,
        revision: str,
        stage: str = "core_index",
        max_attempts: int = 3,
    ) -> Any: ...

    async def claim_next_job(
        self,
        *,
        worker_id: str,
        now_epoch: float,
        lease_seconds: float,
    ) -> Any: ...

    async def recover_stranded_jobs(self, *, now_epoch: float) -> int: ...


class GraphRepositoryProtocol(Protocol):
    """Optional read-only parameterized graph traversal & reconciliation contract."""

    async def ping(self) -> bool: ...

    async def query_entity_neighborhood(
        self,
        *,
        entity_name: str,
        access_context: AccessContext,
        relation_types: list[str] | None = None,
        max_hops: int = 2,
        max_results: int = 20,
        timeout_seconds: float = 3.0,
    ) -> list[dict[str, Any]]: ...

    async def delete_document_edges(
        self, *, tenant_id: str, collection_id: str, doc_id: str
    ) -> int: ...
