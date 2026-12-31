"""Developer Studio REST router: execution traces, eval reports, feedback export, and health."""

import json
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import BaseModel, ConfigDict

from app.core.config import Settings
from app.core.dependencies import (
    get_llm_providers,
    get_parser_registry,
    get_security_manager,
    get_settings,
    get_sqlite_repo,
    get_vector_repo,
    require_studio_auth,
)
from app.core.exceptions import DocumentNotFoundError, ForbiddenOperationError
from app.core.security import SecurityManager
from app.providers.base import LLMProvider
from app.repositories.qdrant_repo import VectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import DocumentStatus, ExecutionTraceRead, FeedbackExportItem
from app.services.parsers.registry import DocumentParserRegistry
from app.services.studio_projection import (
    PublicDocumentPreviewResponse,
    PublicStudioDocumentItem,
    PublicStudioOverviewResponse,
    PublicTraceSummary,
    project_public_document,
    project_public_page_snippets,
    project_public_trace,
    project_published_eval_summary,
)

router = APIRouter(prefix="/api/v1/studio", tags=["studio"])


class StudioEvalReportsResponse(BaseModel):
    """Envelope listing benchmark JSON reports discovered in `eval/reports/`."""

    model_config = ConfigDict(frozen=True)

    reports_dir: str
    reports: list[dict[str, Any]]


class StudioHealthResponse(BaseModel):
    """Detailed runtime health status for `/studio -> Runtime Health`."""

    model_config = ConfigDict(frozen=True)

    status: str
    app_version: str
    default_inference_mode: str
    checks: dict[str, str]
    runtime: dict[str, Any]


class StudioPinVerifyRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    pin: str = ""


class StudioPinVerifyResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    pin_required: bool
    authorized: bool
    auth_token: str | None = None


def _resolve_eval_reports_dir(configured: str) -> Path:
    if configured:
        return Path(configured)
    # backend/app/api/v1/routers/studio.py -> repo_root/eval/reports
    repo_root = Path(__file__).resolve().parents[5]
    return repo_root / "eval" / "reports"


@router.get(
    "/traces",
    response_model=list[ExecutionTraceRead],
    dependencies=[Depends(require_studio_auth)],
    summary="List rich multi-attempt execution traces for /studio",
)
async def list_studio_traces(
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    session_id: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[ExecutionTraceRead]:
    """Return recent execution traces including per-attempt reranker scores and latencies."""
    return await sqlite_repo.list_execution_traces(session_id=session_id, limit=limit)


@router.get(
    "/traces/{trace_id}",
    response_model=ExecutionTraceRead,
    dependencies=[Depends(require_studio_auth)],
    summary="Fetch a single execution trace by ID for /studio?trace=<id> deep-linking",
)
async def get_studio_trace(
    trace_id: str,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
) -> ExecutionTraceRead:
    """Return full execution trace metadata and attempt waterfall for one trace_id."""
    return await sqlite_repo.get_execution_trace(trace_id)


@router.get(
    "/feedback",
    response_model=list[FeedbackExportItem],
    dependencies=[Depends(require_studio_auth)],
    summary="List thumbs up/down feedback turns ready for golden_dataset.jsonl export",
)
async def list_studio_feedback(
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> list[FeedbackExportItem]:
    """Return rated user/assistant pairs for calibration review and JSONL dataset export."""
    return await sqlite_repo.list_feedback_with_context(limit=limit)


@router.get(
    "/eval/reports",
    response_model=StudioEvalReportsResponse,
    dependencies=[Depends(require_studio_auth)],
    summary="Serve latest JSON benchmark reports from eval/reports/*.json",
)
async def list_eval_reports(
    settings: Annotated[Settings, Depends(get_settings)],
) -> StudioEvalReportsResponse:
    """Read and return benchmark JSON reports sorted newest-first for the Eval Hub UI."""
    reports_dir = _resolve_eval_reports_dir(settings.eval_reports_dir)
    reports: list[dict[str, Any]] = []
    if reports_dir.is_dir():
        json_files = sorted(
            reports_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in json_files:
            try:
                parsed = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    parsed.setdefault("report_file", path.name)
                    reports.append(parsed)
            except Exception:
                continue
    return StudioEvalReportsResponse(
        reports_dir=str(reports_dir),
        reports=reports,
    )


@router.get(
    "/health",
    response_model=StudioHealthResponse,
    dependencies=[Depends(require_studio_auth)],
    summary="Detailed Runtime Health diagnostics for /studio",
)
async def get_studio_health(
    settings: Annotated[Settings, Depends(get_settings)],
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    vector_repo: Annotated[VectorRepository, Depends(get_vector_repo)],
    llm_providers: Annotated[dict[str, LLMProvider], Depends(get_llm_providers)],
    parser_registry: Annotated[DocumentParserRegistry, Depends(get_parser_registry)],
) -> StudioHealthResponse:
    """Inspect SQLite, Qdrant, Ollama, DeepSeek, and OpenRouter JEV configuration live."""
    sqlite_ok = False
    try:
        sqlite_ok = await sqlite_repo.ping()
    except Exception:
        sqlite_ok = False

    qdrant_ok = False
    try:
        qdrant_ok = await vector_repo.ping()
    except Exception:
        qdrant_ok = False

    local_llm = llm_providers.get("LOCAL_ONPREM")
    local_ok = False
    if local_llm is not None:
        try:
            local_ok = await local_llm.ping()
        except Exception:
            local_ok = False

    deepseek_configured = bool(settings.deepseek_api_key.strip())
    openrouter_configured = bool(settings.openrouter_api_key.strip())

    checks = {
        "sqlite": "ok" if sqlite_ok else "unavailable",
        "qdrant": "ok" if qdrant_ok else "unavailable",
        "ollama": "ok" if local_ok else "unavailable",
        "deepseek_api": "configured" if deepseek_configured else "not_configured",
        "openrouter_jev": "configured" if openrouter_configured else "not_configured",
    }
    overall_ready = sqlite_ok and qdrant_ok and (local_ok or deepseek_configured)
    return StudioHealthResponse(
        status="ready" if overall_ready else "degraded",
        app_version=settings.app_version,
        default_inference_mode=settings.default_inference_mode,
        checks=checks,
        runtime={
            "local_llm_model": settings.local_llm_model,
            "local_llm_base_url": settings.local_llm_base_url,
            "deepseek_model": settings.deepseek_model,
            "deepseek_configured": deepseek_configured,
            "openrouter_jev_configured": openrouter_configured,
            "jev_model_id": settings.jev_model_id,
            "embedding_dense_model": settings.embedding_dense_model,
            "embedding_sparse_model": settings.embedding_sparse_model,
            "reranker_model": settings.reranker_model,
            "reranker_tau_high": settings.reranker_tau_high,
            "reranker_tau_low": settings.reranker_tau_low,
            "qdrant_mode": "embedded_local" if settings.qdrant_local_path else "http_server",
            "qdrant_endpoint": settings.qdrant_local_path or settings.qdrant_url,
            "max_retries": settings.max_retries,
            "studio_pin_enabled": bool(settings.studio_dev_pin.strip()),
            "parser_engines": parser_registry.list_engines(),
        },
    )


@router.post(
    "/verify-pin",
    response_model=StudioPinVerifyResponse,
    summary="Verify Studio Admin PIN and issue a signed short-lived session token & cookie",
)
async def verify_studio_pin(
    payload: StudioPinVerifyRequest,
    request: Request,
    response: Response,
    security: Annotated[SecurityManager, Depends(get_security_manager)],
) -> StudioPinVerifyResponse:
    pin_required = security.is_studio_auth_required()
    if not pin_required:
        return StudioPinVerifyResponse(pin_required=False, authorized=True)

    # Allow resuming an existing valid Studio cookie or Bearer token when pin is omitted
    if not payload.pin.strip() and security.is_studio_request_authorized(request):
        return StudioPinVerifyResponse(pin_required=True, authorized=True)

    if security.verify_pin(payload.pin):
        token = security.issue_studio_token()
        security.set_studio_cookie(response, token)
        return StudioPinVerifyResponse(pin_required=True, authorized=True, auth_token=token)

    return StudioPinVerifyResponse(pin_required=True, authorized=False)


# --- Public Read-Only Studio Projection Endpoints (Step 6) ---
# Strictly visitor-scoped and allowlisted; never expose admin health, secrets,
# raw prompts, reasoning_content, or other visitors' sessions/traces.


@router.get(
    "/public/overview",
    response_model=PublicStudioOverviewResponse,
    summary="Visitor-safe read-only Studio overview without Admin PIN",
)
async def get_public_studio_overview(
    request: Request,
    response: Response,
    settings: Annotated[Settings, Depends(get_settings)],
    security: Annotated[SecurityManager, Depends(get_security_manager)],
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
) -> PublicStudioOverviewResponse:
    response.headers["Cache-Control"] = "private, no-store"
    is_admin = (
        not security.is_studio_auth_required()
        or security.is_studio_request_authorized(request)
    )
    cols = await sqlite_repo.list_collections()
    ready_count = 0
    for col in cols:
        docs = await sqlite_repo.list_collection_documents(col.id)
        ready_count += sum(1 for d in docs if d.status == DocumentStatus.READY)

    latest_report: dict[str, Any] | None = None
    reports_dir = _resolve_eval_reports_dir(settings.eval_reports_dir)
    if reports_dir.is_dir():
        json_files = sorted(
            reports_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in json_files[:1]:
            try:
                parsed = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    latest_report = parsed
            except Exception:
                latest_report = None

    return PublicStudioOverviewResponse(
        app_version=settings.app_version,
        public_demo_mode=settings.public_demo_mode,
        studio_mode="admin" if is_admin else "public_readonly",
        accessible_collection_count=len(cols),
        ready_document_count=ready_count,
        published_eval_summary=project_published_eval_summary(latest_report),
    )


@router.get(
    "/public/documents",
    response_model=list[PublicStudioDocumentItem],
    summary="List authorized READY documents for Public Read-Only Studio",
)
async def list_public_studio_documents(
    response: Response,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    collection_id: Annotated[str | None, Query()] = None,
) -> list[PublicStudioDocumentItem]:
    response.headers["Cache-Control"] = "private, no-store"
    cols = await sqlite_repo.list_collections()
    target_cols = (
        [c for c in cols if c.id == collection_id]
        if collection_id and collection_id not in {"auto", "all"}
        else cols
    )
    items: list[PublicStudioDocumentItem] = []
    for col in target_cols:
        docs = await sqlite_repo.list_collection_documents(col.id)
        for d in docs:
            if d.status == DocumentStatus.READY:
                items.append(project_public_document(d))
    return items


@router.get(
    "/public/documents/{doc_id}/preview",
    response_model=PublicDocumentPreviewResponse,
    summary="Return sanitized page-level snippets for a single READY document",
)
async def get_public_document_preview(
    doc_id: str,
    response: Response,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
) -> PublicDocumentPreviewResponse:
    response.headers["Cache-Control"] = "private, no-store"
    doc = await sqlite_repo.get_document(doc_id)
    if doc.status != DocumentStatus.READY:
        raise DocumentNotFoundError(doc_id)
    parents = await sqlite_repo.list_document_parent_chunks(doc_id)
    return PublicDocumentPreviewResponse(
        doc_id=doc.doc_id,
        collection_id=doc.collection_id,
        filename=doc.filename,
        page_count=doc.page_count,
        pages=project_public_page_snippets(parents),
    )


@router.get(
    "/public/traces",
    response_model=list[PublicTraceSummary],
    summary="List the caller's own sanitized execution traces (strict visitor isolation)",
)
async def list_public_studio_traces(
    request: Request,
    response: Response,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    security: Annotated[SecurityManager, Depends(get_security_manager)],
    session_id: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> list[PublicTraceSummary]:
    response.headers["Cache-Control"] = "private, no-store"
    visitor_id, _ = security.resolve_visitor(request, mint_if_missing=False)
    if not visitor_id:
        return []
    traces = await sqlite_repo.list_visitor_execution_traces(
        visitor_id=visitor_id,
        session_id=session_id,
        limit=limit,
    )
    return [project_public_trace(t) for t in traces]


@router.get(
    "/public/traces/{trace_id}",
    response_model=PublicTraceSummary,
    summary="Fetch a single visitor-owned sanitized trace projection",
)
async def get_public_studio_trace(
    trace_id: str,
    request: Request,
    response: Response,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    security: Annotated[SecurityManager, Depends(get_security_manager)],
) -> PublicTraceSummary:
    response.headers["Cache-Control"] = "private, no-store"
    visitor_id, _ = security.resolve_visitor(request, mint_if_missing=False)
    is_admin = (
        not security.is_studio_auth_required()
        or security.is_studio_request_authorized(request)
    )
    trace, owner_vid = await sqlite_repo.get_execution_trace_with_owner(trace_id)
    if not is_admin and (not visitor_id or owner_vid != visitor_id):
        raise ForbiddenOperationError(
            "You do not have access to this execution trace.",
            code="TRACE_ACCESS_DENIED",
        )
    return project_public_trace(trace)
