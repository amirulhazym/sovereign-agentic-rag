"""Provider presets, demo quota inspection, and session-only BYOK connection test router."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict

from app.core.config import Settings
from app.core.dependencies import (
    get_llm_registry,
    get_rate_limiter,
    get_security_manager,
    get_settings,
)
from app.core.rate_limiter import (
    InMemoryIPRateLimiter,
    RateLimitQuotaStatus,
    extract_client_ip,
)
from app.core.security import SecurityManager
from app.providers.registry import BYOKProviderOverride, LLMProviderRegistry, ProviderPreset

router = APIRouter(prefix="/api/v1/providers", tags=["providers"])


class ProviderPresetsResponse(BaseModel):
    """Catalog of supported LLM presets and server-configured defaults (never exposes keys)."""

    model_config = ConfigDict(frozen=True)

    default_inference_mode: str
    server_cloud_provider: str
    server_cloud_configured: bool
    presets: list[ProviderPreset]


class ProviderTestRequest(BaseModel):
    """Input payload for testing an ephemeral BYOK provider connection."""

    model_config = ConfigDict(frozen=True)

    provider: str
    base_url: str = ""
    model: str = ""


class ProviderTestResponse(BaseModel):
    """Result of probing a custom BYOK endpoint via adapter.ping()."""

    model_config = ConfigDict(frozen=True)

    ok: bool
    provider: str
    model: str
    detail: str


@router.get(
    "/presets",
    response_model=ProviderPresetsResponse,
    summary="List pluggable LLM provider presets and hosted default status",
)
async def list_provider_presets(
    settings: Annotated[Settings, Depends(get_settings)],
    registry: Annotated[LLMProviderRegistry, Depends(get_llm_registry)],
) -> ProviderPresetsResponse:
    """Return built-in OpenAI-compatible, Anthropic, Gemini, and Ollama presets."""
    cloud_configured = bool(
        settings.cloud_llm_api_key.strip()
        or settings.deepseek_api_key.strip()
        or settings.anthropic_api_key.strip()
        or settings.gemini_api_key.strip()
    )
    return ProviderPresetsResponse(
        default_inference_mode=settings.default_inference_mode,
        server_cloud_provider=settings.cloud_llm_provider_type,
        server_cloud_configured=cloud_configured,
        presets=registry.list_presets(),
    )


@router.get(
    "/quota",
    response_model=RateLimitQuotaStatus,
    summary="Inspect remaining hourly and daily hosted demo quota for the caller IP",
)
async def get_provider_quota(
    request: Request,
    rate_limiter: Annotated[InMemoryIPRateLimiter, Depends(get_rate_limiter)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> RateLimitQuotaStatus:
    """Return current IP hosted query quota without consuming a slot."""
    client_ip = extract_client_ip(
        request,
        trust_proxy_headers=settings.trust_proxy_headers,
        trusted_proxy_hops=settings.trusted_proxy_hops,
    )
    has_byok = bool(request.headers.get("X-LLM-API-Key", "").strip())
    return await rate_limiter.ainspect(client_ip, has_byok_key=has_byok)


@router.post(
    "/test",
    response_model=ProviderTestResponse,
    summary="Test an ephemeral session-only BYOK provider connection",
)
async def test_byok_provider(
    payload: ProviderTestRequest,
    request: Request,
    registry: Annotated[LLMProviderRegistry, Depends(get_llm_registry)],
    rate_limiter: Annotated[InMemoryIPRateLimiter, Depends(get_rate_limiter)],
    security: Annotated[SecurityManager, Depends(get_security_manager)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ProviderTestResponse:
    """Validate outbound policy, rate-limit probes, and ping a custom provider."""
    client_ip = extract_client_ip(
        request,
        trust_proxy_headers=settings.trust_proxy_headers,
        trusted_proxy_hops=settings.trusted_proxy_hops,
    )
    await rate_limiter.aconsume_abuse_guard(client_ip)
    api_key = request.headers.get("X-LLM-API-Key", "").strip()
    config = registry.resolve_override_config(
        BYOKProviderOverride(
            api_key=api_key,
            provider=payload.provider,
            base_url=payload.base_url,
            model=payload.model,
        )
    )
    security.validate_outbound_provider_url(config.base_url, provider_type=config.provider_type)
    adapter, temp_client = registry.build_ephemeral_adapter(config)
    try:
        reachable = await adapter.ping()
    finally:
        if temp_client is not None:
            await temp_client.aclose()
    return ProviderTestResponse(
        ok=reachable,
        provider=config.provider_id or config.provider_type,
        model=config.model,
        detail="Connection verified." if reachable else "Endpoint unreachable or key rejected.",
    )
