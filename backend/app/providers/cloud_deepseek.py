"""DeepSeek OpenAI-compatible specialization preserving Prefix Context Caching defaults."""

import httpx

from app.providers.openai_compatible import OpenAICompatibleLLMAdapter


class CloudDeepSeekLLMAdapter(OpenAICompatibleLLMAdapter):
    """DeepSeek API adapter built on the unified OpenAICompatibleLLMAdapter."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        api_key: str,
        model: str = "deepseek-flash",
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.25,
    ) -> None:
        super().__init__(
            client=client,
            api_key=api_key,
            model=model,
            provider_id="deepseek",
            max_retries=max_retries,
            retry_base_delay_seconds=retry_base_delay_seconds,
            missing_key_code="DEEPSEEK_API_KEY_MISSING",
            unavailable_code="DEEPSEEK_UNAVAILABLE",
            require_api_key=True,
        )
