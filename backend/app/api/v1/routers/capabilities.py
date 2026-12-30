"""Server-derived public capability discovery router (`GET /api/v1/capabilities`)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response

from app.agents.conversation_router import (
    AccessibleCollectionSummary,
    RuntimeCapabilities,
)
from app.agents.nodes import friendly_collection_name
from app.core.config import Settings
from app.core.dependencies import get_security_manager, get_settings, get_sqlite_repo
from app.core.security import SecurityManager
from app.repositories.sqlite_repo import SQLiteRepository

router = APIRouter(prefix="/api/v1", tags=["capabilities"])


async def build_runtime_capabilities(
    *,
    request: Request,
    settings: Settings,
    security: SecurityManager,
    sqlite_repo: SQLiteRepository,
) -> RuntimeCapabilities:
    """Resolve live server capabilities & caller permissions without leaking secrets."""
    studio_requires_auth = security.is_studio_auth_required()
    studio_authorized = (
        True if not studio_requires_auth else security.is_studio_request_authorized(request)
    )
    can_manage_kb = (
        not (settings.public_demo_mode and settings.public_demo_readonly_kb)
    ) or studio_authorized
    server_cloud_configured = bool(
        settings.cloud_llm_api_key.strip()
        or settings.deepseek_api_key.strip()
        or settings.anthropic_api_key.strip()
        or settings.gemini_api_key.strip()
    )
    server_local_configured = bool(getattr(request.app.state, "server_local_configured", True))

    cols = await sqlite_repo.list_collections()
    accessible_collections = [
        AccessibleCollectionSummary(
            id=c.id,
            name=friendly_collection_name(c.id, c.name),
            document_count=c.document_count,
        )
        for c in cols
    ]
    return RuntimeCapabilities(
        app_version=settings.app_version,
        public_demo_mode=settings.public_demo_mode,
        public_demo_readonly_kb=settings.public_demo_readonly_kb,
        can_upload_documents=can_manage_kb,
        can_manage_kb=can_manage_kb,
        studio_requires_auth=studio_requires_auth,
        studio_authorized=studio_authorized,
        server_local_configured=server_local_configured,
        server_cloud_configured=server_cloud_configured,
        default_inference_mode=settings.default_inference_mode,
        supported_languages=["en", "ms", "mixed"],
        byok_allowed_hosts_enforced=settings.public_demo_mode,
        accessible_collections=accessible_collections,
    )


@router.get(
    "/capabilities",
    response_model=RuntimeCapabilities,
    summary="Return safe server-derived runtime capabilities and caller permissions",
)
async def get_capabilities(
    request: Request,
    response: Response,
    settings: Annotated[Settings, Depends(get_settings)],
    security: Annotated[SecurityManager, Depends(get_security_manager)],
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
) -> RuntimeCapabilities:
    """Expose active modes, KB permissions, and accessible collections (zero secrets)."""
    response.headers["Cache-Control"] = "private, no-store"
    return await build_runtime_capabilities(
        request=request,
        settings=settings,
        security=security,
        sqlite_repo=sqlite_repo,
    )
