"""FastAPI application factory with zero import-time side effects."""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from qdrant_client import AsyncQdrantClient

from app.api.v1.routers.capabilities import router as capabilities_router
from app.api.v1.routers.chat import router as chat_router
from app.api.v1.routers.collections import router as collections_router
from app.api.v1.routers.discovery import router as discovery_router
from app.api.v1.routers.documents import router as documents_router
from app.api.v1.routers.health import router as health_router
from app.api.v1.routers.providers import router as providers_router
from app.api.v1.routers.studio import router as studio_router
from app.core.config import Settings
from app.core.exceptions import register_exception_handlers
from app.core.rate_limiter import SQLiteRateLimiter
from app.core.security import SecurityManager
from app.providers.anthropic_adapter import AnthropicLLMAdapter
from app.providers.base import LLMProvider
from app.providers.cloud_deepseek import CloudDeepSeekLLMAdapter
from app.providers.embeddings import (
    EmbeddingProvider,
    FastEmbedProvider,
    ONNXRerankerProvider,
    RerankerProvider,
)
from app.providers.gemini_adapter import GeminiLLMAdapter
from app.providers.local_onprem import LocalOnPremLLMAdapter
from app.providers.openai_compatible import OpenAICompatibleLLMAdapter
from app.providers.registry import LLMProviderRegistry
from app.repositories.qdrant_repo import QdrantHybridRepository, VectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.services.chat_service import ChatService
from app.services.ingestion import DocumentIngestionService
from app.services.ingestion_jobs import DurableIngestionExecutor
from app.services.parsers.registry import DocumentParserRegistry
from app.services.seeder import SeederService, resolve_seed_dir

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    sqlite_repo: SQLiteRepository | None = None,
    vector_repo: VectorRepository | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    reranker_provider: RerankerProvider | None = None,
    llm_providers: dict[str, LLMProvider] | None = None,
    redis_quota_store: Any | None = None,
    graph_repo: Any | None = None,
) -> FastAPI:
    """Create and configure a FastAPI instance with uniform error handling and lifespan."""
    resolved_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Wire stateful storage and lazy providers inside lifespan (no import side effects)."""
        db_repo = sqlite_repo or SQLiteRepository(
            resolved_settings.database_url or resolved_settings.sqlite_url
        )
        await db_repo.init_schema()

        qdrant_client: AsyncQdrantClient | None = None
        if vector_repo is not None:
            resolved_vector_repo = vector_repo
        elif resolved_settings.qdrant_local_path:
            qdrant_client = AsyncQdrantClient(path=resolved_settings.qdrant_local_path)
            resolved_vector_repo = QdrantHybridRepository(
                client=qdrant_client,
                collection_name=resolved_settings.qdrant_collection_name,
                dense_dim=resolved_settings.embedding_dense_dim,
                is_local_path=True,
            )
            await resolved_vector_repo.ensure_collection()
        else:
            qdrant_client = AsyncQdrantClient(
                url=resolved_settings.qdrant_url,
                api_key=resolved_settings.qdrant_api_key or None,
                check_compatibility=False,
            )
            resolved_vector_repo = QdrantHybridRepository(
                client=qdrant_client,
                collection_name=resolved_settings.qdrant_collection_name,
                dense_dim=resolved_settings.embedding_dense_dim,
            )

        fastembed_cache = resolved_settings.fastembed_cache_dir or None
        resolved_embedder = embedding_provider or FastEmbedProvider(
            dense_model_name=resolved_settings.embedding_dense_model,
            sparse_model_name=resolved_settings.embedding_sparse_model,
            cache_dir=fastembed_cache,
        )
        resolved_reranker = reranker_provider or ONNXRerankerProvider(
            model_name=resolved_settings.reranker_model,
            cache_dir=fastembed_cache,
        )

        http_clients: list[httpx.AsyncClient] = []
        if llm_providers is not None:
            resolved_llms = llm_providers
        else:
            local_client = httpx.AsyncClient(
                base_url=resolved_settings.local_llm_base_url,
                timeout=httpx.Timeout(
                    connect=10.0,
                    read=resolved_settings.local_llm_timeout_seconds,
                    write=30.0,
                    pool=10.0,
                ),
            )
            cloud_type = resolved_settings.cloud_llm_provider_type
            if cloud_type == "anthropic":
                cloud_base = resolved_settings.cloud_llm_base_url or "https://api.anthropic.com"
                cloud_key = (
                    resolved_settings.cloud_llm_api_key or resolved_settings.anthropic_api_key
                )
                cloud_model = resolved_settings.cloud_llm_model or "claude-3-5-haiku-latest"
                cloud_client = httpx.AsyncClient(base_url=cloud_base, timeout=120.0)
                cloud_adapter: LLMProvider = AnthropicLLMAdapter(
                    client=cloud_client,
                    api_key=cloud_key,
                    model=cloud_model,
                )
            elif cloud_type == "gemini":
                cloud_base = (
                    resolved_settings.cloud_llm_base_url
                    or "https://generativelanguage.googleapis.com"
                )
                cloud_key = (
                    resolved_settings.cloud_llm_api_key or resolved_settings.gemini_api_key
                )
                cloud_model = resolved_settings.cloud_llm_model or "gemini-2.5-flash"
                cloud_client = httpx.AsyncClient(base_url=cloud_base, timeout=120.0)
                cloud_adapter = GeminiLLMAdapter(
                    client=cloud_client,
                    api_key=cloud_key,
                    model=cloud_model,
                )
            elif resolved_settings.cloud_llm_base_url or resolved_settings.cloud_llm_api_key:
                cloud_base = (
                    resolved_settings.cloud_llm_base_url
                    or resolved_settings.deepseek_api_base_url
                )
                cloud_key = (
                    resolved_settings.cloud_llm_api_key or resolved_settings.deepseek_api_key
                )
                cloud_model = (
                    resolved_settings.cloud_llm_model or resolved_settings.deepseek_model
                )
                cloud_client = httpx.AsyncClient(base_url=cloud_base, timeout=120.0)
                cloud_adapter = OpenAICompatibleLLMAdapter(
                    client=cloud_client,
                    api_key=cloud_key,
                    model=cloud_model,
                    provider_id="cloud_openai_compatible",
                )
            else:
                cloud_client = httpx.AsyncClient(
                    base_url=resolved_settings.deepseek_api_base_url,
                    timeout=120.0,
                )
                cloud_adapter = CloudDeepSeekLLMAdapter(
                    client=cloud_client,
                    api_key=resolved_settings.deepseek_api_key,
                    model=resolved_settings.deepseek_model,
                )
            http_clients.extend([local_client, cloud_client])
            local_enabled = (
                resolved_settings.server_local_llm_enabled
                if resolved_settings.server_local_llm_enabled is not None
                else not resolved_settings.public_demo_mode
            )
            resolved_llms = {"CLOUD_API": cloud_adapter}
            if local_enabled:
                resolved_llms["LOCAL_ONPREM"] = LocalOnPremLLMAdapter(
                    client=local_client,
                    model=resolved_settings.local_llm_model,
                    api_key=resolved_settings.local_llm_api_key,
                )

        llm_registry = LLMProviderRegistry(default_providers=resolved_llms)
        security_manager = SecurityManager(resolved_settings)
        rate_limiter = SQLiteRateLimiter(
            sqlite_repo=db_repo,
            hourly_limit=resolved_settings.rate_limit_queries_per_hour,
            daily_limit=resolved_settings.rate_limit_queries_per_day,
            abuse_hourly_limit=resolved_settings.abuse_rate_limit_per_hour,
            global_daily_limit=resolved_settings.global_daily_hosted_queries,
            global_daily_spend_cap_usd=resolved_settings.global_daily_spend_cap_usd,
            enabled=resolved_settings.rate_limit_enabled,
        )

        app.state.sqlite_repo = db_repo
        app.state.vector_repo = resolved_vector_repo
        app.state.embedding_provider = resolved_embedder
        app.state.reranker_provider = resolved_reranker
        app.state.llm_providers = resolved_llms
        app.state.server_local_configured = "LOCAL_ONPREM" in resolved_llms
        app.state.llm_registry = llm_registry
        app.state.security_manager = security_manager
        app.state.rate_limiter = rate_limiter

        parser_registry = DocumentParserRegistry()
        app.state.parser_registry = parser_registry

        ingestion_service = DocumentIngestionService(
            sqlite_repo=db_repo,
            vector_repo=resolved_vector_repo,
            embedding_provider=resolved_embedder,
            parser=parser_registry.get_parser(),
        )
        from app.repositories.payload_store import SQLitePayloadStore

        payload_store = SQLitePayloadStore(
            sqlite_repo=db_repo,
            max_payload_bytes=resolved_settings.max_upload_bytes,
        )
        ingestion_executor = DurableIngestionExecutor(
            sqlite_repo=db_repo,
            vector_repo=resolved_vector_repo,
            ingestion_service=ingestion_service,
            payload_store=payload_store,
        )
        # Optional Neo4j GraphRAG augmentation service (default OFF)
        owned_graph_repo: Any = None
        resolved_graph_aug: Any = None
        if graph_repo is not None:
            from app.agents.graph_augmentation import GraphAugmentationService

            resolved_graph_aug = GraphAugmentationService(
                graph_repo=graph_repo,
                enabled=True,
                max_hops=resolved_settings.graph_rag_max_hops,
                max_results=resolved_settings.graph_rag_max_results,
                timeout_seconds=resolved_settings.graph_rag_timeout_seconds,
            )
        elif resolved_settings.graph_rag_enabled or resolved_settings.graph_extraction_enabled:
            from app.agents.graph_augmentation import GraphAugmentationService
            from app.repositories.neo4j_graph_repo import Neo4jGraphRepository

            owned_graph_repo = Neo4jGraphRepository(
                uri=resolved_settings.neo4j_uri,
                username=resolved_settings.neo4j_username,
                password=resolved_settings.neo4j_password,
            )
            resolved_graph_aug = GraphAugmentationService(
                graph_repo=owned_graph_repo,
                enabled=resolved_settings.graph_rag_enabled,
                max_hops=resolved_settings.graph_rag_max_hops,
                max_results=resolved_settings.graph_rag_max_results,
                timeout_seconds=resolved_settings.graph_rag_timeout_seconds,
            )
        app.state.graph_augmentation_service = resolved_graph_aug

        if resolved_settings.graph_llm_extraction_enabled:
            raise ValueError("Only deterministic graph extraction is available")
        if resolved_settings.graph_extraction_enabled:
            ingestion_service.projection_repo = graph_repo or owned_graph_repo
        await ingestion_executor.recover_and_process_pending()
        ingestion_executor.start_background_recovery(interval_seconds=15.0)
        app.state.payload_store = payload_store
        app.state.ingestion_service = ingestion_service
        app.state.ingestion_executor = ingestion_executor

        # Optional Redis authoritative distributed quota store (default OFF)
        owned_redis_client: Any = None
        resolved_redis_quota = redis_quota_store
        if resolved_redis_quota is None and resolved_settings.redis_enabled:
            from app.core.redis_rate_limiter import RedisDistributedQuotaStore
            from app.workers.redis_queue import create_optional_redis_client

            owned_redis_client = create_optional_redis_client(resolved_settings.redis_url)
            resolved_redis_quota = RedisDistributedQuotaStore(
                redis_client=owned_redis_client,
                global_daily_limit=resolved_settings.global_daily_hosted_queries,
                daily_spend_cap_usd=resolved_settings.global_daily_spend_cap_usd,
                queries_per_hour=resolved_settings.rate_limit_queries_per_hour,
                queries_per_day=resolved_settings.rate_limit_queries_per_day,
            )
        app.state.redis_quota_store = resolved_redis_quota

        app.state.seeder_service = SeederService(
            sqlite_repo=db_repo,
            ingestion_service=ingestion_service,
            seed_dir=resolve_seed_dir(resolved_settings.seed_collections_dir),
        )
        app.state.chat_service = ChatService(
            sqlite_repo=db_repo,
            vector_repo=resolved_vector_repo,
            embedding_provider=resolved_embedder,
            reranker_provider=resolved_reranker,
            llm_providers=resolved_llms,
            llm_registry=llm_registry,
            security_manager=security_manager,
            rate_limiter=rate_limiter,
            cloud_model_name=(
                resolved_settings.cloud_llm_model or resolved_settings.deepseek_model
            ),
            default_inference_mode=resolved_settings.default_inference_mode,
            max_retries=resolved_settings.max_retries,
            reranker_tau_high=resolved_settings.reranker_tau_high,
            reranker_tau_low=resolved_settings.reranker_tau_low,
            fast_rag_reasoning_mode=resolved_settings.fast_rag_reasoning_mode,
            agentic_reasoning_mode=resolved_settings.agentic_reasoning_mode,
            fast_rag_reasoning_max_effort=resolved_settings.fast_rag_reasoning_max_effort,
            agentic_reasoning_max_effort=resolved_settings.agentic_reasoning_max_effort,
            telemetry_spans_enabled=resolved_settings.telemetry_spans_enabled,
            semantic_routing_mode=resolved_settings.semantic_routing_mode,
            graph_augmentation_service=resolved_graph_aug,
            redis_quota_store=resolved_redis_quota,
        )

        try:
            yield
        finally:
            await ingestion_executor.stop_background_recovery()
            if owned_graph_repo is not None:
                await owned_graph_repo.close()
            if owned_redis_client is not None and hasattr(owned_redis_client, "aclose"):
                await owned_redis_client.aclose()
            await db_repo.close()
            if qdrant_client is not None:
                await qdrant_client.close()
            for client in http_clients:
                await client.aclose()

    app = FastAPI(
        title="Sovereign Agentic RAG API",
        version=resolved_settings.app_version,
        description=(
            "Local-first, cost-optimized, dual-mode (LOCAL_ONPREM Qwen3.8 / CLOUD_API DeepSeek) "
            "Agentic RAG platform with Qdrant Hybrid RRF and typed SSE streaming."
        ),
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Visitor-Token",
            "X-RateLimit-Limit-Hour",
            "X-RateLimit-Remaining-Hour",
            "X-RateLimit-Limit-Day",
            "X-RateLimit-Remaining-Day",
            "X-RateLimit-BYOK",
        ],
    )

    @app.middleware("http")
    async def attach_request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or f"req_{uuid4().hex[:12]}"
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(capabilities_router)
    app.include_router(discovery_router)
    app.include_router(providers_router)
    app.include_router(collections_router)
    app.include_router(documents_router)
    app.include_router(chat_router)
    app.include_router(studio_router)
    return app


app = create_app()
