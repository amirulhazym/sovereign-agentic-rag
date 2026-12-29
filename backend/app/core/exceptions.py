"""Domain exceptions and FastAPI error envelope handlers."""

from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.schemas.errors import ErrorDetail, ErrorEnvelope


class AppError(Exception):
    """Base domain exception mapped to a consistent HTTP status and JSON envelope."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        detail: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.detail = detail


class CollectionNotFoundError(AppError):
    """Raised when a tenant collection_id does not exist."""

    def __init__(self, collection_id: str) -> None:
        super().__init__(
            code="COLLECTION_NOT_FOUND",
            message=f"Collection '{collection_id}' does not exist.",
            status_code=status.HTTP_404_NOT_FOUND,
        )


class CollectionConflictError(AppError):
    """Raised when attempting to create a collection with an existing id."""

    def __init__(self, collection_id: str) -> None:
        super().__init__(
            code="COLLECTION_ALREADY_EXISTS",
            message=f"Collection '{collection_id}' already exists.",
            status_code=status.HTTP_409_CONFLICT,
        )


class DocumentNotFoundError(AppError):
    """Raised when a document id cannot be found."""

    def __init__(self, doc_id: str) -> None:
        super().__init__(
            code="DOCUMENT_NOT_FOUND",
            message=f"Document '{doc_id}' does not exist.",
            status_code=status.HTTP_404_NOT_FOUND,
        )


class SessionNotFoundError(AppError):
    """Raised when a chat session_id cannot be found."""

    def __init__(self, session_id: str) -> None:
        super().__init__(
            code="SESSION_NOT_FOUND",
            message=f"Session '{session_id}' does not exist.",
            status_code=status.HTTP_404_NOT_FOUND,
        )


class MessageNotFoundError(AppError):
    """Raised when a chat message_id cannot be found."""

    def __init__(self, message_id: str) -> None:
        super().__init__(
            code="MESSAGE_NOT_FOUND",
            message=f"Message '{message_id}' does not exist.",
            status_code=status.HTTP_404_NOT_FOUND,
        )


class TraceNotFoundError(AppError):
    """Raised when an execution trace_id cannot be found."""

    def __init__(self, trace_id: str) -> None:
        super().__init__(
            code="TRACE_NOT_FOUND",
            message=f"Execution trace '{trace_id}' does not exist.",
            status_code=status.HTTP_404_NOT_FOUND,
        )


class QuotaStoreUnavailableHttpError(AppError):
    """Raised when an authoritative distributed quota store (e.g. Redis) is unreachable."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(
            code="QUOTA_STORE_UNAVAILABLE",
            message=message
            or "Authoritative quota store is temporarily unavailable; paid requests paused.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class AuthenticationRequiredError(AppError):
    """Raised when a protected Studio or admin endpoint is accessed without valid credentials."""

    def __init__(self, message: str = "Authentication required.") -> None:
        super().__init__(
            code="STUDIO_AUTH_REQUIRED",
            message=message,
            status_code=status.HTTP_401_UNAUTHORIZED,
        )


class ForbiddenOperationError(AppError):
    """Raised when an operation or outbound destination is blocked by public demo policy."""

    def __init__(
        self,
        message: str = "Operation forbidden.",
        *,
        code: str = "FORBIDDEN_OPERATION",
    ) -> None:
        super().__init__(
            code=code,
            message=message,
            status_code=status.HTTP_403_FORBIDDEN,
        )


class PayloadTooLargeError(AppError):
    """Raised when an uploaded file exceeds configured maximum byte size."""

    def __init__(self, max_bytes: int) -> None:
        max_mb = max_bytes / (1024 * 1024)
        super().__init__(
            code="PAYLOAD_TOO_LARGE",
            message=f"Uploaded file exceeds the maximum allowed size ({max_mb:.1f} MB).",
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
        )


class UnsupportedDocumentTypeError(AppError):
    """Raised when an uploaded file extension is outside supported enterprise formats."""

    def __init__(self, filename: str) -> None:
        super().__init__(
            code="UNSUPPORTED_MEDIA_TYPE",
            message=(
                f"Unsupported file type for '{filename}'. "
                "Allowed: .pdf, .md, .txt, .docx, .xlsx, .csv, .png, .jpg."
            ),
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        )


class ProviderUnavailableError(AppError):
    """Raised when an upstream LLM or vector provider cannot be reached."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = status.HTTP_503_SERVICE_UNAVAILABLE,
        detail: Any | None = None,
    ) -> None:
        super().__init__(
            code=code,
            message=message,
            status_code=status_code,
            detail=detail,
        )


class ProviderError(ProviderUnavailableError):
    """Uniform provider failure carrying provider_type, model, and upstream HTTP status."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        provider_type: str,
        model: str = "",
        upstream_status: int | None = None,
        status_code: int = status.HTTP_503_SERVICE_UNAVAILABLE,
    ) -> None:
        self.provider_type = provider_type
        self.model = model
        self.upstream_status = upstream_status
        super().__init__(
            code=code,
            message=message,
            status_code=status_code,
            detail={
                "provider": provider_type,
                "model": model,
                "upstream_status": upstream_status,
            },
        )


class RateLimitExceededError(AppError):
    """Raised when a client IP exhausts hosted query quotas or platform anti-abuse limits."""

    def __init__(
        self,
        *,
        message: str,
        hourly_limit: int,
        daily_limit: int,
        hourly_remaining: int,
        daily_remaining: int,
        retry_after_seconds: int,
        code: str = "RATE_LIMIT_EXCEEDED",
        byok_bypassable: bool = True,
    ) -> None:
        self.retry_after_seconds = max(int(retry_after_seconds), 1)
        self.byok_bypassable = byok_bypassable
        super().__init__(
            code=code,
            message=message,
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "hourly_limit": hourly_limit,
                "daily_limit": daily_limit,
                "hourly_remaining": hourly_remaining,
                "daily_remaining": daily_remaining,
                "retry_after_seconds": self.retry_after_seconds,
                "byok_bypassable": byok_bypassable,
            },
        )


def _get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


def _envelope_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    detail: Any | None = None,
) -> JSONResponse:
    from app.core.security import redact_sensitive_text

    request_id = _get_request_id(request)
    payload = ErrorEnvelope(
        error=ErrorDetail(
            code=code,
            message=redact_sensitive_text(message),
            detail=detail,
            request_id=request_id,
        )
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(),
        headers={"X-Request-ID": request_id},
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach uniform JSON error envelope handlers to the FastAPI instance."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        response = _envelope_response(
            request=request,
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            detail=exc.detail,
        )
        if isinstance(exc, RateLimitExceededError):
            response.headers["Retry-After"] = str(exc.retry_after_seconds)
        return response

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return _envelope_response(
            request=request,
            status_code=exc.status_code,
            code=f"HTTP_{exc.status_code}",
            message=str(exc.detail),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _envelope_response(
            request=request,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            code="VALIDATION_ERROR",
            message="Request validation failed.",
            detail=exc.errors(),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        return _envelope_response(
            request=request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
        )
