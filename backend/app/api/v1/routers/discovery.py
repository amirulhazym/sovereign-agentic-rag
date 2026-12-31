"""Authorized dynamic workspace discovery REST router (`GET /api/v1/workspace/discovery`)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response

from app.core.dependencies import get_sqlite_repo
from app.repositories.sqlite_repo import SQLiteRepository
from app.services.discovery import WorkspaceDiscoveryResponse, build_workspace_discovery

router = APIRouter(prefix="/api/v1/workspace", tags=["discovery"])


@router.get(
    "/discovery",
    response_model=WorkspaceDiscoveryResponse,
    summary="Return authorized versioned collection summaries and dynamic starter questions",
)
async def get_workspace_discovery(
    response: Response,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    collection_id: Annotated[str | None, Query()] = None,
) -> WorkspaceDiscoveryResponse:
    """Serve dynamic workspace discovery strictly from READY authorized documents (zero LLM)."""
    response.headers["Cache-Control"] = "private, no-store"
    return await build_workspace_discovery(
        sqlite_repo=sqlite_repo,
        collection_id=collection_id,
    )
