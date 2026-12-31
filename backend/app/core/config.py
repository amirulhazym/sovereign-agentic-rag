"""Application configuration backed by Pydantic BaseSettings.

Centralizes environment variables so local vs. Docker Compose overrides
(`QDRANT_URL`, `LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MODEL`, `DEEPSEEK_API_KEY`)
never scatter `os.getenv()` calls across modules.
"""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for Sovereign Agentic RAG."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "sovereign-agentic-rag"
    app_version: str = "3.4.1"

    default_inference_mode: Literal["LOCAL_ONPREM", "CLOUD_API"] = "LOCAL_ONPREM"

    # LOCAL_ONPREM defaults tuned for 16GB RAM edge workstations
    # None resolves automatically to `not public_demo_mode`.
    server_local_llm_enabled: bool | None = None
    local_llm_base_url: str = "http://localhost:11434/v1"
    local_llm_model: str = "hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M"
    local_llm_api_key: str = "ollama"
    local_llm_timeout_seconds: float = 180.0

    # CLOUD_API (provider-agnostic default; falls back to DeepSeek vars if generic vars unset)
    cloud_llm_provider_type: Literal["openai_compatible", "anthropic", "gemini"] = (
        "openai_compatible"
    )
    cloud_llm_base_url: str = ""
    cloud_llm_api_key: str = ""
    cloud_llm_model: str = ""
    deepseek_api_base_url: str = "https://api.deepseek.com"
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-flash"
    anthropic_api_key: str = ""
    gemini_api_key: str = ""

    # Owner-funded cloud demo quota (per IP) + separate anti-abuse & global daily spend safeguards
    rate_limit_enabled: bool = True
    rate_limit_queries_per_hour: int = 10
    rate_limit_queries_per_day: int = 25
    rate_limit_exempt_local_mode: bool = True
    rate_limit_exempt_deterministic_replies: bool = True
    abuse_rate_limit_per_hour: int = 60
    global_daily_hosted_queries: int = 500
    global_daily_spend_cap_usd: float = 0.70

    # Evaluation / TypeSafe JEV (OpenRouter System-1 Judge)
    openrouter_api_key: str = ""
    jev_model_id: str = "typesafe/jev-1.16"

    # Local ONNX FastEmbed models
    embedding_dense_model: str = "BAAI/bge-m3"
    embedding_sparse_model: str = "Qdrant/bm25"
    embedding_dense_dim: int = 1024
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # Cross-Encoder confidence gate thresholds (normalized [0, 1] scores)
    reranker_tau_high: float = 0.65
    reranker_tau_low: float = 0.25
    crag_exhausted_score_threshold: float = 0.08

    # Persistence endpoints
    qdrant_url: str = "http://localhost:6333"
    # Required by Qdrant Cloud (HTTPS clusters reject unauthenticated calls); empty = no auth
    qdrant_api_key: str = ""
    qdrant_local_path: str = ""
    qdrant_collection_name: str = "sovereign_rag_chunks"
    fastembed_cache_dir: str = ""
    database_url: str = ""
    sqlite_url: str = "sqlite+aiosqlite:///./sovereign_rag.db"
    seed_collections_dir: str = ""
    eval_reports_dir: str = ""

    # Studio optional Dev PIN (empty = 1-click in local dev; required in public demo)
    studio_dev_pin: str = ""
    studio_session_secret: str = ""
    studio_token_ttl_seconds: int = 28800
    visitor_token_ttl_seconds: int = 30 * 24 * 3600

    # Public portfolio demonstration security controls (disabled by default for local dev)
    public_demo_mode: bool = False
    public_demo_readonly_kb: bool = True
    trust_proxy_headers: bool = False
    trusted_proxy_hops: int = 1
    max_upload_bytes: int = 15 * 1024 * 1024
    byok_allowed_hosts: list[str] = [
        "api.deepseek.com",
        "api.openai.com",
        "openrouter.ai",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
        "api.groq.com",
        "api.together.xyz",
    ]

    # Bounded agent loop invariant
    max_retries: int = 2

    # Switchable monotonic stage-span telemetry (Step 1)
    telemetry_spans_enabled: bool = True

    # Semantic intent routing mode (Step 3): deterministic | hybrid (default) | semantic_first
    semantic_routing_mode: Literal["deterministic", "hybrid", "semantic_first"] = "hybrid"

    # Adaptive reasoning policies (application-level, translated per provider)
    fast_rag_reasoning_mode: Literal["auto", "disabled", "enabled"] = "auto"
    agentic_reasoning_mode: Literal["auto", "disabled", "enabled"] = "auto"
    fast_rag_reasoning_max_effort: Literal["low", "high", "max"] = "high"
    agentic_reasoning_max_effort: Literal["low", "high", "max"] = "high"

    # Optional Redis distributed worker & authoritative quota profile (Step 9, default OFF)
    redis_enabled: bool = False
    redis_url: str = ""
    redis_worker_concurrency: int = 2
    redis_lease_seconds: float = 60.0

    # Optional Neo4j GraphRAG read-only traversal adapter (Step 10, default OFF)
    graph_rag_enabled: bool = False
    graph_extraction_enabled: bool = False
    graph_extraction_mode: Literal["deterministic"] = "deterministic"
    graph_llm_extraction_enabled: bool = False
    neo4j_uri: str = ""
    neo4j_username: str = ""
    neo4j_password: str = ""
    graph_rag_max_hops: int = 2
    graph_rag_max_results: int = 20
    graph_rag_timeout_seconds: float = 3.0

    # CORS origins for Next.js App Router UI
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
