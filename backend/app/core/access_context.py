"""Server-derived AccessContext enforcing principal, tenant, workspace, and collection boundaries.

Every repository, lexical probe, vector search, graph traversal, trace projection, and
request-local cache accepts an `AccessContext` (or values derived directly from it) so
identical `(collection_id, doc_id)` identifiers across tenants or workspaces never collide
or leak data.
"""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field


class AccessContext(BaseModel):
    """Immutable server-derived authorization boundary for a single request or job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    principal_id: str = Field(default="anonymous", min_length=1, max_length=128)
    tenant_id: str = Field(default="default", min_length=1, max_length=128)
    workspace_id: str = Field(default="default", min_length=1, max_length=128)
    allowed_collection_ids: tuple[str, ...] = Field(default_factory=tuple)
    allowed_document_ids: tuple[str, ...] | None = None
    permission_revision: str = Field(default="v1", min_length=1, max_length=64)
    is_admin: bool = False

    def can_access_collection(self, collection_id: str) -> bool:
        """Return True only when `collection_id` is explicitly permitted in this context."""
        if not collection_id:
            return False
        return collection_id in self.allowed_collection_ids

    def can_access_document(self, collection_id: str, doc_id: str) -> bool:
        """Return True when both collection and optional document-level ACL permit access."""
        if not self.can_access_collection(collection_id) or not doc_id:
            return False
        if self.allowed_document_ids is None:
            return True
        return doc_id in self.allowed_document_ids

    def filter_collections(self, candidate_ids: Iterable[str]) -> list[str]:
        """Return candidate collection IDs preserving order while dropping unauthorized ones."""
        allowed = set(self.allowed_collection_ids)
        out: list[str] = []
        seen: set[str] = set()
        for cid in candidate_ids:
            if cid in allowed and cid not in seen:
                seen.add(cid)
                out.append(cid)
        return out

    def scoped_document_key(self, collection_id: str, doc_id: str) -> str:
        """Return a globally unique tenant+workspace+collection+doc key to prevent collisions."""
        return f"{self.tenant_id}::{self.workspace_id}::{collection_id}::{doc_id}"

    def scoped_cache_key(self, *parts: str) -> tuple[str, ...]:
        """Return a tenant/principal/permission-revision-scoped tuple key for local caches."""
        return (
            self.tenant_id,
            self.workspace_id,
            self.principal_id,
            self.permission_revision,
            *sorted(self.allowed_collection_ids),
            *parts,
        )


def build_access_context(
    *,
    principal_id: str,
    tenant_id: str = "default",
    workspace_id: str = "default",
    allowed_collection_ids: Iterable[str] = (),
    allowed_document_ids: Iterable[str] | None = None,
    permission_revision: str = "v1",
    is_admin: bool = False,
) -> AccessContext:
    """Construct a normalized, immutable `AccessContext` on the server boundary."""
    dedup_cols = tuple(dict.fromkeys(c.strip() for c in allowed_collection_ids if c and c.strip()))
    dedup_docs = (
        tuple(dict.fromkeys(d.strip() for d in allowed_document_ids if d and d.strip()))
        if allowed_document_ids is not None
        else None
    )
    return AccessContext(
        principal_id=(principal_id or "anonymous").strip()[:128],
        tenant_id=(tenant_id or "default").strip()[:128],
        workspace_id=(workspace_id or "default").strip()[:128],
        allowed_collection_ids=dedup_cols,
        allowed_document_ids=dedup_docs,
        permission_revision=(permission_revision or "v1").strip()[:64],
        is_admin=bool(is_admin),
    )
