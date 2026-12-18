"""REST & SSE streaming routers for Agentic RAG chat, session CRUD, and message feedback."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse

from app.core.dependencies import get_chat_service, get_rate_limiter, get_sqlite_repo
from app.core.rate_limiter import InMemoryIPRateLimiter, extract_client_ip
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


@router.post(
    "/chat/stream",
    summary="Stream bounded LangGraph node transitions, answer tokens, and citations via SSE",
)
async def stream_chat(
    payload: ChatStreamRequest,
    request: Request,
    chat_service: Annotated[ChatService, Depends(get_chat_service)],
    rate_limiter: Annotated[InMemoryIPRateLimiter, Depends(get_rate_limiter)],
) -> StreamingResponse:
    """Enforce global hosted rate limit (or BYOK bypass), validate workspace, and stream SSE."""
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

    client_ip = extract_client_ip(request)
    quota = rate_limiter.consume(client_ip, has_byok_key=bool(byok_key))

    collection, session_id, chat_history, mode, prior_ctx = (
        await chat_service.prepare_stream_with_context(
            payload,
            byok_override=byok_override,
        )
    )
    return StreamingResponse(
        chat_service.stream_events(
            request=payload,
            collection=collection,
            session_id=session_id,
            chat_history=chat_history,
            mode=mode,
            prior_ctx=prior_ctx,
            byok_override=byok_override,
            is_disconnected=request.is_disconnected,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
            "X-RateLimit-Limit-Hour": str(quota.hourly_limit),
            "X-RateLimit-Remaining-Hour": str(quota.hourly_remaining),
            "X-RateLimit-Limit-Day": str(quota.daily_limit),
            "X-RateLimit-Remaining-Day": str(quota.daily_remaining),
            "X-RateLimit-BYOK": "true" if quota.bypassed_byok else "false",
        },
    )


@router.get(
    "/sessions",
    response_model=list[ChatSessionRead],
    summary="List recent chat sessions across all collections",
)
async def list_all_sessions(
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> list[ChatSessionRead]:
    """Return recent conversation threads across every collection for the /chat sidebar."""
    return await sqlite_repo.list_all_sessions(limit=limit)


@router.get(
    "/collections/{collection_id}/sessions",
    response_model=list[ChatSessionRead],
    summary="List chat sessions inside a collection",
)
async def list_collection_sessions(
    collection_id: str,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
) -> list[ChatSessionRead]:
    """Return all conversation threads belonging to `collection_id`."""
    return await sqlite_repo.list_collection_sessions(collection_id)


@router.patch(
    "/sessions/{session_id}",
    response_model=ChatSessionRead,
    summary="Rename a chat session",
)
async def rename_session(
    session_id: str,
    payload: SessionRenameRequest,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
) -> ChatSessionRead:
    """Update the display title of a persisted conversation session."""
    return await sqlite_repo.rename_session(session_id, payload.title)


@router.delete(
    "/sessions/{session_id}",
    response_model=DeleteResourceResponse,
    summary="Delete a chat session and all its messages",
)
async def delete_session(
    session_id: str,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
) -> DeleteResourceResponse:
    """Cascade-delete a chat session and its persisted turns."""
    await sqlite_repo.delete_session(session_id)
    return DeleteResourceResponse(deleted=True, resource_id=session_id)


@router.get(
    "/sessions/{session_id}/messages",
    response_model=list[ChatMessageRead],
    summary="List persisted messages for a chat session",
)
async def list_session_messages(
    session_id: str,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
) -> list[ChatMessageRead]:
    """Return chronological chat turns including citations and cache telemetry."""
    return await sqlite_repo.list_session_messages(session_id)


@router.post(
    "/messages/{message_id}/feedback",
    response_model=MessageFeedbackRead,
    summary="Record thumbs up/down feedback on an assistant message",
)
async def submit_message_feedback(
    message_id: str,
    payload: MessageFeedbackCreate,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
) -> MessageFeedbackRead:
    """Store or update user 👍/👎 feedback for eval calibration and golden-dataset export."""
    return await sqlite_repo.upsert_message_feedback(
        message_id=message_id,
        rating=payload.rating,
        comment=payload.comment,
    )
