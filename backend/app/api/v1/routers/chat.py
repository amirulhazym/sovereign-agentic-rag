"""REST & SSE streaming routers for Agentic RAG chat, session CRUD, and message feedback."""

import asyncio
import contextlib
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse

from app.api.v1.routers.capabilities import build_runtime_capabilities
from app.core.config import Settings
from app.core.dependencies import (
    get_chat_service,
    get_rate_limiter,
    get_redis_quota_store,
    get_security_manager,
    get_settings,
    get_sqlite_repo,
)
from app.core.exceptions import QuotaStoreUnavailableHttpError, RateLimitExceededError
from app.core.rate_limiter import (
    DEFAULT_AGENTIC_RESERVE_USD,
    DEFAULT_FAST_RAG_RESERVE_USD,
    DEFAULT_SEMANTIC_CLASSIFIER_RESERVE_USD,
    InMemoryIPRateLimiter,
    RateLimitQuotaStatus,
    TurnUsageLedger,
    extract_client_ip,
)
from app.core.redis_rate_limiter import QuotaStoreUnavailableError
from app.core.security import VISITOR_HEADER_NAME, SecurityManager
from app.providers.registry import BYOKProviderOverride
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.chat import ChatStreamRequest
from app.schemas.workspace import (
    ChatMessageRead,
    ChatSessionRead,
    DeleteResourceResponse,
    MessageFeedbackCreate,
    MessageFeedbackRead,
    SessionRenameRequest,
)
from app.services.chat_service import ChatService

router = APIRouter(prefix="/api/v1", tags=["chat"])


async def _heartbeat(events, interval: float = 15.0):
    """Keep SSE transport alive without restarting or duplicating provider work."""
    pending = None
    try:
        async with asyncio.timeout(480):
            while True:
                pending = asyncio.create_task(anext(events))
                while not (await asyncio.wait({pending}, timeout=interval))[0]:
                    yield ": processing\n\n"
                try:
                    item = pending.result()
                except StopAsyncIteration:
                    return
                pending = None
                yield item
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
            with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration):
                await pending
        await events.aclose()


async def _reserve_paid_stage(
    *,
    redis_quota_store: Any | None,
    rate_limiter: InMemoryIPRateLimiter,
    settings: Settings,
    client_ip: str,
    usage_id: str,
    stage: str,
    reserve_cost_usd: float,
    has_byok_key: bool,
    is_local_mode: bool,
    charge_visible_query: bool,
) -> RateLimitQuotaStatus:
    """Route paid reservations to authoritative Redis when enabled (zero SQLite double-count)."""
    if not settings.rate_limit_enabled:
        return RateLimitQuotaStatus(
            enabled=False,
            hourly_limit=settings.rate_limit_queries_per_hour,
            hourly_used=0,
            hourly_remaining=settings.rate_limit_queries_per_hour,
            daily_limit=settings.rate_limit_queries_per_day,
            daily_used=0,
            daily_remaining=settings.rate_limit_queries_per_day,
            bypassed_byok=has_byok_key,
            reservation_id="",
        )
    if (
        redis_quota_store is not None
        and not has_byok_key
        and not is_local_mode
        and reserve_cost_usd > 0.0
    ):
        try:
            outcome = await redis_quota_store.reserve_stage_spend(
                client_ip=client_ip,
                usage_id=usage_id,
                stage=stage,
                estimated_cost_usd=reserve_cost_usd,
                count_visible_query=charge_visible_query,
            )
        except QuotaStoreUnavailableError as exc:
            raise QuotaStoreUnavailableHttpError(str(exc)) from exc
        if not outcome.allowed:
            raise RateLimitExceededError(
                message=(
                    "Hosted demo quota limit reached via distributed quota store "
                    f"({outcome.reason})."
                ),
                hourly_limit=settings.rate_limit_queries_per_hour,
                daily_limit=settings.rate_limit_queries_per_day,
                hourly_remaining=max(0, settings.rate_limit_queries_per_hour - outcome.hourly_used),
                daily_remaining=max(0, settings.rate_limit_queries_per_day - outcome.daily_used),
                retry_after_seconds=3600,
                byok_bypassable=True,
            )
        return RateLimitQuotaStatus(
            hourly_limit=settings.rate_limit_queries_per_hour,
            hourly_used=outcome.hourly_used,
            hourly_remaining=max(0, settings.rate_limit_queries_per_hour - outcome.hourly_used),
            daily_limit=settings.rate_limit_queries_per_day,
            daily_used=outcome.daily_used,
            daily_remaining=max(0, settings.rate_limit_queries_per_day - outcome.daily_used),
            bypassed_byok=False,
            reservation_id=f"redis:{usage_id}:{stage}",
        )
    return await rate_limiter.areserve_stage_spend(
        client_ip,
        usage_id=usage_id,
        stage=stage,
        reserve_cost_usd=reserve_cost_usd,
        has_byok_key=has_byok_key,
        is_local_mode=is_local_mode,
        charge_visible_query=charge_visible_query,
    )


@router.post(
    "/chat/stream",
    summary="Stream bounded LangGraph node transitions, answer tokens, and citations via SSE",
)
async def stream_chat(
    payload: ChatStreamRequest,
    request: Request,
    chat_service: Annotated[ChatService, Depends(get_chat_service)],
    rate_limiter: Annotated[InMemoryIPRateLimiter, Depends(get_rate_limiter)],
    redis_quota_store: Annotated[Any | None, Depends(get_redis_quota_store)],
    security: Annotated[SecurityManager, Depends(get_security_manager)],
    settings: Annotated[Settings, Depends(get_settings)],
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
) -> StreamingResponse:
    """Enforce abuse limits, visitor isolation, shared intent routing, and SSE streaming."""
    byok_key = request.headers.get("X-LLM-API-Key", "").strip()
    byok_provider = request.headers.get("X-LLM-Provider", "").strip()
    byok_base_url = request.headers.get("X-LLM-Base-URL", "").strip()
    byok_model = request.headers.get("X-LLM-Model", "").strip()
    has_byok_override = bool(byok_key or byok_provider or byok_base_url or byok_model)
    byok_override = (
        BYOKProviderOverride(
            api_key=byok_key,
            provider=byok_provider,
            base_url=byok_base_url,
            model=byok_model,
        )
        if has_byok_override
        else None
    )

    client_ip = extract_client_ip(
        request,
        trust_proxy_headers=settings.trust_proxy_headers,
        trusted_proxy_hops=settings.trusted_proxy_hops,
    )
    # 1. Always meter platform anti-abuse on EVERY request (including social, BYOK, and local)
    await rate_limiter.aconsume_abuse_guard(client_ip)

    visitor_id, minted_visitor_token = security.resolve_visitor(request, mint_if_missing=True)
    capabilities = await build_runtime_capabilities(
        request=request,
        settings=settings,
        security=security,
        sqlite_repo=sqlite_repo,
    )

    request_id = str(getattr(request.state, "request_id", "") or "")
    usage_id = request_id or f"turn_{id(request)}"
    usage_ledger = TurnUsageLedger(usage_id=usage_id)

    # 2. Pure preflight (ZERO paid model calls): BYOK/SSRF validation, visitor/session
    # ownership, collection auth, and narrow deterministic fast-path classification.
    prepared = await chat_service.prepare_preflight(
        payload,
        byok_override=byok_override,
        visitor_id=visitor_id,
        capabilities=capabilities,
        persist_user_message=False,
    )

    effective_mode = prepared.mode
    is_local_exempt = (
        effective_mode == "LOCAL_ONPREM"
        and settings.rate_limit_exempt_local_mode
        and not settings.public_demo_mode
    )

    # 3. Metered Semantic Interpretation (Step 2 + Step 3): reserve spend BEFORE invoking LLM!
    quota = None
    if prepared.requires_semantic_interpretation:
        sem_reserve = (
            0.0
            if (effective_mode != "CLOUD_API" or bool(byok_key))
            else DEFAULT_SEMANTIC_CLASSIFIER_RESERVE_USD
        )
        quota = await _reserve_paid_stage(
            redis_quota_store=redis_quota_store,
            rate_limiter=rate_limiter,
            settings=settings,
            client_ip=client_ip,
            usage_id=usage_id,
            stage="semantic_classifier",
            reserve_cost_usd=sem_reserve,
            has_byok_key=bool(byok_key),
            is_local_mode=is_local_exempt,
            charge_visible_query=True,
        )
        usage_ledger.record_stage_reservation(
            stage="semantic_classifier",
            reservation_id=quota.reservation_id,
            reserved_usd=sem_reserve,
        )
        try:
            prepared = await chat_service.run_semantic_interpretation(
                prepared,
                request=payload,
                byok_override=byok_override,
                pending_clarification_topic=(
                    prepared.pending_clarification.topic
                    if prepared.pending_clarification is not None
                    else None
                ),
            )

        except (asyncio.CancelledError, Exception):
            await asyncio.shield(
                usage_ledger.reconcile_once(rate_limiter, redis_quota_store=redis_quota_store)
            )
            raise

    # Decouple billing from `needs_evidence`: use validated backend policy decision!
    is_zero_llm_policy = (
        prepared.policy is not None
        and prepared.policy.billing_responsibility == "zero_deterministic"
        and not prepared.policy.semantic_classifier_used
        and settings.rate_limit_exempt_deterministic_replies
    )
    needs_generation_stage = (
        prepared.policy is not None and prepared.policy.inference_requirement != "none"
    )
    if is_zero_llm_policy and quota is None:
        if redis_quota_store is not None and settings.rate_limit_enabled and not byok_key:
            quota = await redis_quota_store.inspect_quota(client_ip)
        else:
            quota = await rate_limiter.ainspect(client_ip, has_byok_key=bool(byok_key))
    elif needs_generation_stage:
        is_effective_agentic = (
            prepared.policy is not None and prepared.policy.inference_requirement == "agentic_tools"
        )
        reserve_cost = (
            DEFAULT_AGENTIC_RESERVE_USD if is_effective_agentic else DEFAULT_FAST_RAG_RESERVE_USD
        )
        stage_name = "agentic_execution" if is_effective_agentic else "rag_generation"
        try:
            quota = await _reserve_paid_stage(
                redis_quota_store=redis_quota_store,
                rate_limiter=rate_limiter,
                settings=settings,
                client_ip=client_ip,
                usage_id=usage_id,
                stage=stage_name,
                reserve_cost_usd=(
                    0.0 if (effective_mode != "CLOUD_API" or bool(byok_key)) else reserve_cost
                ),
                has_byok_key=bool(byok_key),
                is_local_mode=is_local_exempt,
                charge_visible_query=True,
            )
        except (asyncio.CancelledError, Exception):
            await usage_ledger.settle_interrupted(rate_limiter, redis_quota_store=redis_quota_store)
            raise
        usage_ledger.record_stage_reservation(
            stage=stage_name,
            reservation_id=quota.reservation_id,
            reserved_usd=reserve_cost,
        )
    elif quota is None:
        if redis_quota_store is not None and settings.rate_limit_enabled and not byok_key:
            quota = await redis_quota_store.inspect_quota(client_ip)
        else:
            quota = await rate_limiter.ainspect(client_ip, has_byok_key=bool(byok_key))

    try:
        await chat_service.commit_user_turn(
            prepared,
            question=payload.question,
            visitor_id=visitor_id,
        )
    except (asyncio.CancelledError, Exception):
        # No generator has started yet. Release generation but retain classifier cost.
        await asyncio.shield(
            usage_ledger.reconcile_once(
                rate_limiter, redis_quota_store=redis_quota_store, release_unused=True
            )
        )
        raise

    response_headers = {
        "Cache-Control": "no-cache, no-transform",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
        "X-RateLimit-Limit-Hour": str(quota.hourly_limit),
        "X-RateLimit-Remaining-Hour": str(quota.hourly_remaining),
        "X-RateLimit-Limit-Day": str(quota.daily_limit),
        "X-RateLimit-Remaining-Day": str(quota.daily_remaining),
        "X-RateLimit-BYOK": "true" if quota.bypassed_byok else "false",
    }
    if minted_visitor_token:
        response_headers[VISITOR_HEADER_NAME] = minted_visitor_token

    stream_response = StreamingResponse(
        _heartbeat(
            chat_service.stream_events(
                request=payload,
                collection=prepared.collection,
                session_id=prepared.session_id,
                chat_history=prepared.chat_history,
                mode=prepared.mode,
                prior_ctx=prepared.prior_ctx,
                byok_override=byok_override,
                visitor_id=visitor_id,
                is_disconnected=request.is_disconnected,
                spend_reservation_id=quota.reservation_id,
                decision=prepared.decision,
                capabilities=capabilities,
                persist_session=prepared.persist_session,
                router_ms=prepared.router_ms,
                workspace_probe_ms=prepared.workspace_probe_ms,
                semantic_ms=prepared.semantic_ms,
                semantic_fallback_reason=prepared.semantic_fallback_reason,
                quota_consumed=(
                    False
                    if is_zero_llm_policy
                    else (effective_mode == "CLOUD_API" and not bool(byok_key))
                ),
                policy=prepared.policy,
                request_id=request_id,
                usage_ledger=usage_ledger,
            )
        ),
        media_type="text/event-stream",
        headers=response_headers,
    )
    if minted_visitor_token:
        security.set_visitor_cookie(stream_response, minted_visitor_token)
    return stream_response


@router.get(
    "/sessions",
    response_model=list[ChatSessionRead],
    summary="List recent chat sessions across all collections",
)
async def list_all_sessions(
    request: Request,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    security: Annotated[SecurityManager, Depends(get_security_manager)],
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> list[ChatSessionRead]:
    """Return recent conversation threads scoped to the active visitor in public demo mode."""
    visitor_id, _ = security.resolve_visitor(request, mint_if_missing=False)
    return await sqlite_repo.list_all_sessions(limit=limit, visitor_id=visitor_id)


@router.get(
    "/collections/{collection_id}/sessions",
    response_model=list[ChatSessionRead],
    summary="List chat sessions inside a collection",
)
async def list_collection_sessions(
    collection_id: str,
    request: Request,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    security: Annotated[SecurityManager, Depends(get_security_manager)],
) -> list[ChatSessionRead]:
    """Return all conversation threads belonging to `collection_id` for the active visitor."""
    visitor_id, _ = security.resolve_visitor(request, mint_if_missing=False)
    return await sqlite_repo.list_collection_sessions(collection_id, visitor_id=visitor_id)


@router.patch(
    "/sessions/{session_id}",
    response_model=ChatSessionRead,
    summary="Rename a chat session",
)
async def rename_session(
    session_id: str,
    payload: SessionRenameRequest,
    request: Request,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    security: Annotated[SecurityManager, Depends(get_security_manager)],
) -> ChatSessionRead:
    """Update the display title of a persisted conversation session owned by the caller."""
    visitor_id, _ = security.resolve_visitor(request, mint_if_missing=False)
    return await sqlite_repo.rename_session(session_id, payload.title, visitor_id=visitor_id)


@router.delete(
    "/sessions/{session_id}",
    response_model=DeleteResourceResponse,
    summary="Delete a chat session and all its messages",
)
async def delete_session(
    session_id: str,
    request: Request,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    security: Annotated[SecurityManager, Depends(get_security_manager)],
) -> DeleteResourceResponse:
    """Cascade-delete a chat session owned by the caller."""
    visitor_id, _ = security.resolve_visitor(request, mint_if_missing=False)
    await sqlite_repo.delete_session(session_id, visitor_id=visitor_id)
    return DeleteResourceResponse(deleted=True, resource_id=session_id)


@router.get(
    "/sessions/{session_id}/messages",
    response_model=list[ChatMessageRead],
    summary="List persisted messages for a chat session",
)
async def list_session_messages(
    session_id: str,
    request: Request,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    security: Annotated[SecurityManager, Depends(get_security_manager)],
) -> list[ChatMessageRead]:
    """Return chronological chat turns owned by the caller."""
    visitor_id, _ = security.resolve_visitor(request, mint_if_missing=False)
    return await sqlite_repo.list_session_messages(session_id, visitor_id=visitor_id)


@router.post(
    "/messages/{message_id}/feedback",
    response_model=MessageFeedbackRead,
    summary="Record thumbs up/down feedback on an assistant message",
)
async def submit_message_feedback(
    message_id: str,
    payload: MessageFeedbackCreate,
    request: Request,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    security: Annotated[SecurityManager, Depends(get_security_manager)],
) -> MessageFeedbackRead:
    """Store or update user thumbs feedback for a message owned by the caller."""
    visitor_id, _ = security.resolve_visitor(request, mint_if_missing=False)
    return await sqlite_repo.upsert_message_feedback(
        message_id=message_id,
        rating=payload.rating,
        comment=payload.comment,
        visitor_id=visitor_id,
    )
