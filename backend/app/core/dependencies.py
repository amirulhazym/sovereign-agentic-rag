"""FastAPI Dependency Injection providers wired from app.state."""

from typing import Any

from fastapi import Request

from app.core.config import Settings
from app.core.rate_limiter import InMemoryIPRateLimiter
from app.core.security import SecurityManager
from app.providers.base import LLMProvider
from app.providers.embeddings import EmbeddingProvider, RerankerProvider
from app.providers.registry import LLMProviderRegistry
from app.repositories.qdrant_repo import VectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.services.chat_service import ChatService
from app.services.ingestion import DocumentIngestionService
from app.services.ingestion_jobs import DurableIngestionExecutor
from app.services.parsers.registry import DocumentParserRegistry
from app.services.seeder import SeederService


def get_settings(request: Request) -> Settings:
    """Return application Settings stored during create_app()."""
    return request.app.state.settings


def get_sqlite_repo(request: Request) -> SQLiteRepository:
    """Return initialized async SQLiteRepository from app.state."""
    return request.app.state.sqlite_repo


def get_vector_repo(request: Request) -> VectorRepository:
    """Return VectorRepository implementation (Qdrant or test fake)."""
    return request.app.state.vector_repo


def get_embedding_provider(request: Request) -> EmbeddingProvider:
    """Return EmbeddingProvider implementation (FastEmbed ONNX or test fake)."""
    return request.app.state.embedding_provider


def get_reranker_provider(request: Request) -> RerankerProvider:
    """Return RerankerProvider implementation (ONNX Cross-Encoder or test fake)."""
    return request.app.state.reranker_provider


def get_llm_providers(request: Request) -> dict[str, LLMProvider]:
    """Return dual-mode LLMProvider map (`LOCAL_ONPREM` & `CLOUD_API`)."""
    return request.app.state.llm_providers


def get_llm_registry(request: Request) -> LLMProviderRegistry:
    """Return provider-agnostic LLMProviderRegistry from app.state."""
    return request.app.state.llm_registry


def get_rate_limiter(request: Request) -> InMemoryIPRateLimiter:
    """Return global per-IP hosted LLM rate limiter from app.state."""
    return request.app.state.rate_limiter


def get_ingestion_service(request: Request) -> DocumentIngestionService:
    """Return DocumentIngestionService from app.state."""
    return request.app.state.ingestion_service


def get_ingestion_executor(request: Request) -> DurableIngestionExecutor:
    """Return restartable DurableIngestionExecutor from app.state."""
    return request.app.state.ingestion_executor


def get_redis_quota_store(request: Request) -> Any | None:
    """Return optional authoritative RedisDistributedQuotaStore (None when REDIS_ENABLED=false)."""
    return getattr(request.app.state, "redis_quota_store", None)


def get_seeder_service(request: Request) -> SeederService:
    """Return SeederService from app.state."""
    return request.app.state.seeder_service


def get_chat_service(request: Request) -> ChatService:
    """Return ChatService from app.state."""
    return request.app.state.chat_service


def get_parser_registry(request: Request) -> DocumentParserRegistry:
    """Return DocumentParserRegistry from app.state."""
    return request.app.state.parser_registry


def get_security_manager(request: Request) -> SecurityManager:
    """Return SecurityManager from app.state."""
    return request.app.state.security_manager


def require_studio_auth(request: Request) -> None:
    """Enforce server-side Studio authorization when PIN or public demo mode is active."""
    request.app.state.security_manager.require_studio_auth(request)


def require_kb_write_auth(request: Request) -> None:
    """Enforce read-only public demo KB protections unless authenticated as Studio Admin."""
    request.app.state.security_manager.require_kb_write_auth(request)
