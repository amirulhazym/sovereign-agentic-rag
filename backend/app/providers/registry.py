"""Provider-agnostic LLMProviderRegistry with built-in presets and session-only BYOK builder."""

from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict

from app.core.exceptions import ProviderError
from app.providers.anthropic_adapter import AnthropicLLMAdapter
from app.providers.base import LLMProvider, LLMProviderConfig, LLMProviderType
from app.providers.gemini_adapter import GeminiLLMAdapter
from app.providers.local_onprem import LocalOnPremLLMAdapter
from app.providers.openai_compatible import OpenAICompatibleLLMAdapter

_LOCAL_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1", "host.docker.internal", "ollama"})


def is_local_endpoint_url(base_url: str) -> bool:
    """Return True iff `base_url` targets a loopback or local-network host."""
    raw = base_url.strip()
    if not raw:
        return False
    parsed = urlparse(raw)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host in _LOCAL_HOSTNAMES or host.endswith(".local"):
        return True
    return False


def is_local_provider_config(config: LLMProviderConfig) -> bool:
    """Return True iff a resolved BYOK provider config runs locally (never remote cloud)."""
    if config.provider_type in {"anthropic", "gemini"}:
        return False
    if config.provider_type == "ollama":
        return is_local_endpoint_url(config.base_url)
    return is_local_endpoint_url(config.base_url)


def validate_byok_mode_compatibility(
    config: LLMProviderConfig,
    mode: Literal["LOCAL_ONPREM", "CLOUD_API"],
) -> None:
    """Reject incompatible BYOK provider + inference_mode pairings fail-closed (HTTP 409)."""
    config_is_local = is_local_provider_config(config)
    if mode == "LOCAL_ONPREM" and not config_is_local:
        raise ProviderError(
            code="PROVIDER_MODE_CONFLICT",
            message=(
                f"Remote BYOK provider '{config.provider_id or config.provider_type}' cannot run "
                "under Private local (LOCAL_ONPREM) mode. Switch to Fast cloud (CLOUD_API) "
                "or disable your custom remote provider."
            ),
            provider_type=config.provider_id or config.provider_type,
            model=config.model,
            status_code=409,
        )
    if mode == "CLOUD_API" and config_is_local:
        raise ProviderError(
            code="PROVIDER_MODE_CONFLICT",
            message=(
                f"Local BYOK endpoint '{config.base_url}' cannot run under Fast cloud "
                "(CLOUD_API) mode. Switch to Private local (LOCAL_ONPREM) or disable your "
                "custom local provider."
            ),
            provider_type=config.provider_id or config.provider_type,
            model=config.model,
            status_code=409,
        )


class ProviderPreset(BaseModel):
    """Public preset metadata rendered in the frontend Custom Provider / BYOK settings drawer."""

    model_config = ConfigDict(frozen=True)

    id: str
    label: str
    provider_type: LLMProviderType
    default_base_url: str
    default_model: str
    requires_api_key: bool = True
    supports_tool_calling: bool = True


@dataclass(slots=True)
class BYOKProviderOverride:
    """Ephemeral session-only BYOK override extracted from HTTP headers (never persisted)."""

    api_key: str
    provider: str = ""
    base_url: str = ""
    model: str = ""


PROVIDER_PRESETS: tuple[ProviderPreset, ...] = (
    ProviderPreset(
        id="deepseek",
        label="DeepSeek API",
        provider_type="openai_compatible",
        default_base_url="https://api.deepseek.com",
        default_model="deepseek-flash",
    ),
    ProviderPreset(
        id="openai",
        label="OpenAI",
        provider_type="openai_compatible",
        default_base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
    ),
    ProviderPreset(
        id="openrouter",
        label="OpenRouter",
        provider_type="openai_compatible",
        default_base_url="https://openrouter.ai/api/v1",
        default_model="deepseek/deepseek-chat",
    ),
    ProviderPreset(
        id="anthropic",
        label="Anthropic Claude",
        provider_type="anthropic",
        default_base_url="https://api.anthropic.com",
        default_model="claude-3-5-haiku-latest",
    ),
    ProviderPreset(
        id="gemini",
        label="Google Gemini",
        provider_type="gemini",
        default_base_url="https://generativelanguage.googleapis.com",
        default_model="gemini-2.5-flash",
    ),
    ProviderPreset(
        id="groq",
        label="Groq",
        provider_type="openai_compatible",
        default_base_url="https://api.groq.com/openai/v1",
        default_model="llama-3.3-70b-versatile",
    ),
    ProviderPreset(
        id="together",
        label="Together AI",
        provider_type="openai_compatible",
        default_base_url="https://api.together.xyz/v1",
        default_model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
    ),
    ProviderPreset(
        id="vllm",
        label="vLLM (OpenAI-Compatible)",
        provider_type="openai_compatible",
        default_base_url="http://localhost:8001/v1",
        default_model="Qwen/Qwen2.5-7B-Instruct",
        requires_api_key=False,
    ),
    ProviderPreset(
        id="lmstudio",
        label="LM Studio (Local)",
        provider_type="openai_compatible",
        default_base_url="http://localhost:1234/v1",
        default_model="local-model",
        requires_api_key=False,
    ),
    ProviderPreset(
        id="ollama",
        label="Ollama (Local On-Prem)",
        provider_type="ollama",
        default_base_url="http://localhost:11434/v1",
        default_model="hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M",
        requires_api_key=False,
    ),
    ProviderPreset(
        id="custom",
        label="Custom OpenAI-Compatible Endpoint",
        provider_type="openai_compatible",
        default_base_url="",
        default_model="",
        requires_api_key=True,
    ),
)

_PRESETS_BY_ID: dict[str, ProviderPreset] = {p.id: p for p in PROVIDER_PRESETS}


class LLMProviderRegistry:
    """Central factory and resolver for server-hosted defaults and ephemeral BYOK overrides."""

    def __init__(self, *, default_providers: dict[str, LLMProvider]) -> None:
        self._defaults = dict(default_providers)

    @property
    def default_providers(self) -> dict[str, LLMProvider]:
        return self._defaults

    def list_presets(self) -> list[ProviderPreset]:
        return list(PROVIDER_PRESETS)

    def get_default(self, mode: Literal["LOCAL_ONPREM", "CLOUD_API"]) -> LLMProvider:
        if mode not in self._defaults:
            raise ProviderError(
                code="PROVIDER_NOT_CONFIGURED",
                message=f"Inference mode '{mode}' is not configured on this server.",
                provider_type=mode,
            )
        return self._defaults[mode]

    def resolve_override_config(self, override: BYOKProviderOverride) -> LLMProviderConfig:
        """Normalize header-based BYOK settings into a validated LLMProviderConfig."""
        raw_provider = (override.provider or "openai_compatible").strip().lower()
        preset = _PRESETS_BY_ID.get(raw_provider)

        if preset is not None:
            provider_type: LLMProviderType = preset.provider_type
            provider_id = preset.id
            base_url = override.base_url.strip() or preset.default_base_url
            model = override.model.strip() or preset.default_model
        elif raw_provider in {"openai_compatible", "anthropic", "gemini", "ollama"}:
            provider_type = raw_provider  # type: ignore[assignment]
            provider_id = raw_provider
            fallback_preset = _PRESETS_BY_ID.get(
                "deepseek" if raw_provider == "openai_compatible" else raw_provider
            )
            base_url = override.base_url.strip() or (
                fallback_preset.default_base_url if fallback_preset else ""
            )
            model = override.model.strip() or (
                fallback_preset.default_model if fallback_preset else ""
            )
        else:
            provider_type = "openai_compatible"
            provider_id = raw_provider
            base_url = override.base_url.strip()
            model = override.model.strip()

        if not base_url:
            raise ProviderError(
                code="INVALID_PROVIDER_CONFIG",
                message="A valid provider base URL is required for custom BYOK configuration.",
                provider_type=provider_id,
                model=model,
                status_code=400,
            )
        if not model:
            raise ProviderError(
                code="INVALID_PROVIDER_CONFIG",
                message="A valid model identifier is required for custom BYOK configuration.",
                provider_type=provider_id,
                status_code=400,
            )

        return LLMProviderConfig(
            provider_type=provider_type,
            provider_id=provider_id,
            base_url=base_url,
            model=model,
            api_key=override.api_key.strip(),
        )

    def build_adapter(
        self,
        config: LLMProviderConfig,
        *,
        client: httpx.AsyncClient,
    ) -> LLMProvider:
        """Instantiate the concrete adapter for any supported provider_type."""
        if config.provider_type == "anthropic":
            return AnthropicLLMAdapter(
                client=client,
                api_key=config.api_key,
                model=config.model,
                max_retries=config.max_retries,
                temperature=config.temperature,
            )
        if config.provider_type == "gemini":
            return GeminiLLMAdapter(
                client=client,
                api_key=config.api_key,
                model=config.model,
                max_retries=config.max_retries,
                temperature=config.temperature,
            )
        if config.provider_type == "ollama":
            return LocalOnPremLLMAdapter(
                client=client,
                model=config.model,
                api_key=config.api_key or "ollama",
            )
        preset = _PRESETS_BY_ID.get(config.provider_id)
        return OpenAICompatibleLLMAdapter(
            client=client,
            api_key=config.api_key,
            model=config.model,
            provider_id=config.provider_id or "openai_compatible",
            max_retries=config.max_retries,
            temperature=config.temperature,
            extra_headers=config.extra_headers,
            require_api_key=preset.requires_api_key if preset is not None else bool(config.api_key),
        )

    def build_ephemeral_adapter(
        self, config: LLMProviderConfig
    ) -> tuple[LLMProvider, httpx.AsyncClient | None]:
        """Build a short-lived adapter + httpx client for a single BYOK request."""
        client = httpx.AsyncClient(
            base_url=config.base_url,
            timeout=httpx.Timeout(
                connect=10.0,
                read=config.timeout_seconds,
                write=30.0,
                pool=10.0,
            ),
        )
        return self.build_adapter(config, client=client), client
