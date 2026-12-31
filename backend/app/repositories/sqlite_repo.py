"""Async SQLite repository using SQLAlchemy 2.0 + aiosqlite.

Stores Collection workspaces, SHA-256 deduplicated DocumentRecords, full
ParentChunk payloads (preventing table/clause truncation in Qdrant), and chat history.
"""

import json
import time
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    delete,
    event,
    func,
    select,
    text,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.agents.routing.clarification_state import PendingClarificationRecord
from app.core.exceptions import (
    CollectionConflictError,
    CollectionNotFoundError,
    DocumentNotFoundError,
    MessageNotFoundError,
    SessionNotFoundError,
    TraceNotFoundError,
)
from app.repositories.fts_index import (
    WorkspaceProbeResult,
    delete_collection_fts,
    delete_document_fts,
    ensure_fts5_table,
    query_workspace_relevance,
    sync_document_fts,
)
from app.schemas.workspace import (
    ChatMessageRead,
    ChatSessionRead,
    CollectionCreate,
    CollectionRead,
    DocumentCreate,
    DocumentRead,
    DocumentStatus,
    ExecutionTraceRead,
    FeedbackExportItem,
    MessageFeedbackRead,
    ParentChunkRecord,
    TabularDatasetRecord,
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for async SQLite ORM models."""


class CollectionORM(Base):
    __tablename__ = "collections"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    is_seeded: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class DocumentORM(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("collection_id", "content_hash", name="uq_collection_content_hash"),
    )

    doc_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    collection_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("collections.id", ondelete="CASCADE"), index=True, nullable=False
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    doc_type: Mapped[str] = mapped_column(String(16), nullable=False)
    language: Mapped[str] = mapped_column(String(16), default="mixed", nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default=DocumentStatus.PENDING.value)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now
    )


class ParentChunkORM(Base):
    __tablename__ = "parent_chunks"

    parent_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    doc_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("documents.doc_id", ondelete="CASCADE"), index=True, nullable=False
    )
    collection_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    section_header: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    breadcrumb: Mapped[str] = mapped_column(String(512), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)


class TabularDatasetORM(Base):
    __tablename__ = "tabular_datasets"

    table_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    doc_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("documents.doc_id", ondelete="CASCADE"), index=True, nullable=False
    )
    collection_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    table_name: Mapped[str] = mapped_column(String(255), nullable=False)
    columns_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    rows_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class ChatSessionORM(Base):
    __tablename__ = "chat_sessions"

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    collection_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("collections.id", ondelete="SET NULL"), index=True, nullable=True
    )
    visitor_id: Mapped[str] = mapped_column(String(64), default="", index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(255), default="New Workspace Chat", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class ChatMessageORM(Base):
    __tablename__ = "chat_messages"

    message_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("chat_sessions.session_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    inference_mode: Mapped[str] = mapped_column(String(24), nullable=False)
    citations_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    agent_trace_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    cache_hit_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    response_provenance: Mapped[str] = mapped_column(
        String(32), default="legacy_unknown", nullable=False
    )
    source_message_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    segments_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class ExecutionTraceORM(Base):
    __tablename__ = "execution_traces"

    trace_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    message_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    session_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    collection_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    visitor_id: Mapped[str] = mapped_column(String(64), default="", index=True, nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    inference_mode: Mapped[str] = mapped_column(String(24), nullable=False)
    attempts_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    rewritten_queries_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    reranker_candidates_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    grader_verdict: Mapped[str] = mapped_column(Text, default="", nullable=False)
    ttft_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_latency_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cache_hit_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    refusal_triggered: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    citation_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    intent_route: Mapped[str] = mapped_column(
        String(32), default="single_collection", nullable=False
    )
    searched_collections_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    fallback_applied: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class MessageFeedbackORM(Base):
    __tablename__ = "message_feedback"

    feedback_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    message_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("chat_messages.message_id", ondelete="CASCADE"),
        index=True,
        unique=True,
        nullable=False,
    )
    session_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    rating: Mapped[str] = mapped_column(String(8), nullable=False)
    comment: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class RateLimitEventORM(Base):
    """Persistent sliding-window rate-limit, abuse-guard, and spend ledger row."""

    __tablename__ = "rate_limit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_type: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    client_ip: Mapped[str] = mapped_column(String(64), index=True, default="", nullable=False)
    created_at_epoch: Mapped[float] = mapped_column(Float, index=True, nullable=False)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    request_ref: Mapped[str] = mapped_column(String(64), index=True, default="", nullable=False)
    settled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class PendingClarificationORM(Base):
    """Bounded per-session clarification state keyed by (workspace_id, visitor_id, session_id)."""

    __tablename__ = "pending_clarifications"

    workspace_id: Mapped[str] = mapped_column(String(64), primary_key=True, default="default")
    visitor_id: Mapped[str] = mapped_column(String(64), primary_key=True, default="")
    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    topic: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    missing_detail: Mapped[str] = mapped_column(String(240), default="", nullable=False)
    origin_message_id: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    language: Mapped[str] = mapped_column(String(16), default="en", nullable=False)
    turn_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    collection_scope: Mapped[str] = mapped_column(String(64), default="auto", nullable=False)
    expires_at_epoch: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now
    )


class IngestionJobORM(Base):
    """Durable ingestion job state supporting leases, retries, quarantine, and idempotency."""

    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "collection_id",
            "doc_id",
            "revision",
            "stage",
            name="uq_ingestion_job_idempotency",
        ),
    )

    job_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), default="default", index=True)
    collection_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    doc_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    revision: Mapped[str] = mapped_column(String(128), nullable=False)
    stage: Mapped[str] = mapped_column(String(32), default="core_index", nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    lease_owner: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    lease_expires_at: Mapped[float] = mapped_column(Float, default=0.0, index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True, nullable=False)
    error_category: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    next_run_after: Mapped[float] = mapped_column(Float, default=0.0, index=True, nullable=False)
    created_at_epoch: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    updated_at_epoch: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)


class IngestionPayloadORM(Base):
    """Durable staged upload bytes keyed by ingestion job_id for crash-restart recovery."""

    __tablename__ = "ingestion_payloads"

    job_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    payload: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    byte_size: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at_epoch: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)


class SQLiteRepository:
    """Async persistence adapter for workspace state, parent chunks, traces, and chat history."""

    def __init__(self, sqlite_url: str) -> None:
        self._engine: AsyncEngine = create_async_engine(sqlite_url, future=True)

        self._pg = self._engine.dialect.name == "postgresql"
        if self._engine.dialect.name not in {"sqlite", "postgresql"}:
            raise ValueError("Unsupported storage dialect")

        def _set_sqlite_pragma(dbapi_conn: Any, _connection_record: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

        if not self._pg:
            event.listen(self._engine.sync_engine, "connect", _set_sqlite_pragma)
        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self._engine, expire_on_commit=False
        )
        self.fts5_enabled: bool = False

    async def init_schema(self) -> None:
        """Create tables and run versioned idempotent schema migrations (incl. v3.3.0 FTS5)."""
        if self._pg:
            from sqlalchemy import inspect

            async with self._engine.begin() as conn:
                await conn.execute(text("SELECT pg_advisory_xact_lock(34001)"))
                await conn.run_sync(Base.metadata.create_all)

                def check_schema(sync):
                    inspector = inspect(sync)
                    for table in Base.metadata.sorted_tables:
                        existing = {c["name"] for c in inspector.get_columns(table.name)}
                        if set(table.columns.keys()) - existing:
                            raise RuntimeError(f"Incompatible PostgreSQL schema: {table.name}")

                await conn.run_sync(check_schema)
                await conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS workspace_docs_fts (
                        doc_id text PRIMARY KEY REFERENCES documents(doc_id) ON DELETE CASCADE,
                        collection_id text NOT NULL, filename text NOT NULL,
                        section_headers text NOT NULL, content_preview text NOT NULL,
                        tokens tsvector GENERATED ALWAYS AS (to_tsvector('simple',
                          filename || ' ' || section_headers || ' ' || content_preview)) STORED)
                """))
                await conn.execute(text("CREATE INDEX IF NOT EXISTS workspace_tokens_idx "
                                        "ON workspace_docs_fts USING gin(tokens)"))
            self.fts5_enabled = True
            return
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            await conn.execute(
                text(
                    "CREATE TABLE IF NOT EXISTS schema_migrations ("
                    "version VARCHAR(64) PRIMARY KEY, "
                    "applied_at TEXT NOT NULL"
                    ")"
                )
            )
            rows = (await conn.execute(text("PRAGMA table_info(execution_traces)"))).all()
            existing_cols = {str(r[1]) for r in rows}
            migrations = [
                (
                    "intent_route",
                    "ALTER TABLE execution_traces ADD COLUMN intent_route "
                    "VARCHAR(32) NOT NULL DEFAULT 'single_collection'",
                ),
                (
                    "searched_collections_json",
                    "ALTER TABLE execution_traces ADD COLUMN searched_collections_json "
                    "TEXT NOT NULL DEFAULT '[]'",
                ),
                (
                    "fallback_applied",
                    "ALTER TABLE execution_traces ADD COLUMN fallback_applied "
                    "BOOLEAN NOT NULL DEFAULT 0",
                ),
                (
                    "visitor_id",
                    "ALTER TABLE execution_traces ADD COLUMN visitor_id "
                    "VARCHAR(64) NOT NULL DEFAULT ''",
                ),
            ]
            for col_name, ddl in migrations:
                if col_name not in existing_cols:
                    await conn.execute(text(ddl))

            sess_rows = (await conn.execute(text("PRAGMA table_info(chat_sessions)"))).all()
            sess_cols = {str(r[1]) for r in sess_rows}
            if "visitor_id" not in sess_cols:
                await conn.execute(
                    text(
                        "ALTER TABLE chat_sessions ADD COLUMN visitor_id "
                        "VARCHAR(64) NOT NULL DEFAULT ''"
                    )
                )

            # v3.3.0: add per-assistant-message provenance & source_message_id columns
            msg_rows = (await conn.execute(text("PRAGMA table_info(chat_messages)"))).all()
            msg_cols = {str(r[1]) for r in msg_rows}
            if "response_provenance" not in msg_cols:
                await conn.execute(
                    text(
                        "ALTER TABLE chat_messages ADD COLUMN response_provenance "
                        "VARCHAR(32) NOT NULL DEFAULT 'legacy_unknown'"
                    )
                )
            if "source_message_id" not in msg_cols:
                await conn.execute(
                    text(
                        "ALTER TABLE chat_messages ADD COLUMN source_message_id "
                        "VARCHAR(128) NULL"
                    )
                )
            if "segments_json" not in msg_cols:
                await conn.execute(
                    text(
                        "ALTER TABLE chat_messages ADD COLUMN segments_json "
                        "TEXT NOT NULL DEFAULT '[]'"
                    )
                )

            # v3.3.0: inspect whether chat_sessions.collection_id is still NOT NULL
            col_info = next((r for r in sess_rows if str(r[1]) == "collection_id"), None)
            needs_session_rebuild = col_info is not None and int(col_info[3] or 0) == 1

            await conn.execute(
                text(
                    "INSERT OR IGNORE INTO schema_migrations (version, applied_at) "
                    "VALUES (:ver, :ts)"
                ),
                {
                    "ver": "v330_sessions_nullable_provenance",
                    "ts": _utc_now().isoformat(),
                },
            )
            await conn.execute(
                text(
                    "INSERT OR IGNORE INTO schema_migrations (version, applied_at) "
                    "VALUES (:ver, :ts)"
                ),
                {
                    "ver": "v340_clarifications_and_ingestion_jobs",
                    "ts": _utc_now().isoformat(),
                },
            )
            await conn.execute(
                text(
                    "INSERT OR IGNORE INTO schema_migrations (version, applied_at) "
                    "VALUES (:ver, :ts)"
                ),
                {
                    "ver": "v340_durable_upload_payloads",
                    "ts": _utc_now().isoformat(),
                },
            )

            self.fts5_enabled = await ensure_fts5_table(conn)
            if self.fts5_enabled:
                await conn.execute(
                    text(
                        "INSERT OR IGNORE INTO schema_migrations (version, applied_at) "
                        "VALUES (:ver, :ts)"
                    ),
                    {"ver": "v330_workspace_fts5", "ts": _utc_now().isoformat()},
                )

        # Rebuild chat_sessions outside any outer transaction so SQLite honors PRAGMA foreign_keys
        if needs_session_rebuild:
            async with self._engine.connect() as raw_conn:
                ac_conn = await raw_conn.execution_options(isolation_level="AUTOCOMMIT")
                await ac_conn.execute(text("PRAGMA foreign_keys=OFF"))
                await ac_conn.execute(text("PRAGMA legacy_alter_table=ON"))
                try:
                    await ac_conn.execute(text("BEGIN"))
                    await ac_conn.execute(
                        text(
                            "CREATE TABLE chat_sessions_v330 ("
                            "session_id VARCHAR(128) PRIMARY KEY, "
                            "collection_id VARCHAR(64) NULL "
                            "REFERENCES collections(id) ON DELETE SET NULL, "
                            "visitor_id VARCHAR(64) NOT NULL DEFAULT '', "
                            "title VARCHAR(255) NOT NULL DEFAULT 'New Workspace Chat', "
                            "created_at DATETIME"
                            ")"
                        )
                    )
                    await ac_conn.execute(
                        text(
                            "INSERT INTO chat_sessions_v330 "
                            "(session_id, collection_id, visitor_id, title, created_at) "
                            "SELECT session_id, collection_id, visitor_id, title, created_at "
                            "FROM chat_sessions"
                        )
                    )
                    await ac_conn.execute(text("DROP TABLE chat_sessions"))
                    await ac_conn.execute(
                        text("ALTER TABLE chat_sessions_v330 RENAME TO chat_sessions")
                    )
                    await ac_conn.execute(
                        text(
                            "CREATE INDEX IF NOT EXISTS ix_chat_sessions_collection_id "
                            "ON chat_sessions (collection_id)"
                        )
                    )
                    await ac_conn.execute(
                        text(
                            "CREATE INDEX IF NOT EXISTS ix_chat_sessions_visitor_id "
                            "ON chat_sessions (visitor_id)"
                        )
                    )
                    await ac_conn.execute(text("COMMIT"))
                except Exception:
                    await ac_conn.execute(text("ROLLBACK"))
                    raise
                finally:
                    await ac_conn.execute(text("PRAGMA legacy_alter_table=OFF"))
                    await ac_conn.execute(text("PRAGMA foreign_keys=ON"))

        # Safe automatic FTS5 backfill when upgrading an existing DB with indexed documents
        if self.fts5_enabled:
            async with self._engine.connect() as conn:
                doc_count = int(
                    (await conn.execute(text("SELECT COUNT(*) FROM documents"))).scalar() or 0
                )
                fts_count = int(
                    (
                        await conn.execute(text("SELECT COUNT(*) FROM workspace_docs_fts"))
                    ).scalar()
                    or 0
                )
            if doc_count > 0 and fts_count == 0:
                await self.backfill_workspace_fts()

    async def ping(self) -> bool:
        """Verify SQLite database responsiveness for /ready probes."""
        async with self._engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True

    async def close(self) -> None:
        """Dispose connection pool during FastAPI lifespan shutdown."""
        await self._engine.dispose()

    async def create_collection(self, payload: CollectionCreate) -> CollectionRead:
        row = CollectionORM(
            id=payload.id,
            name=payload.name,
            description=payload.description,
            is_seeded=payload.is_seeded,
        )
        async with self._session_factory() as session:
            session.add(row)
            try:
                await session.commit()
            except IntegrityError as exc:
                await session.rollback()
                raise CollectionConflictError(payload.id) from exc
            await session.refresh(row)
        return CollectionRead(
            id=row.id,
            name=row.name,
            description=row.description,
            is_seeded=row.is_seeded,
            document_count=0,
            created_at=row.created_at,
        )

    async def get_collection(self, collection_id: str) -> CollectionRead:
        async with self._session_factory() as session:
            row = await session.get(CollectionORM, collection_id)
            if row is None:
                raise CollectionNotFoundError(collection_id)
            count_stmt = select(func.count(DocumentORM.doc_id)).where(
                DocumentORM.collection_id == collection_id
            )
            doc_count = (await session.execute(count_stmt)).scalar_one()
        return CollectionRead(
            id=row.id,
            name=row.name,
            description=row.description,
            is_seeded=row.is_seeded,
            document_count=doc_count,
            created_at=row.created_at,
        )

    async def list_collections(self) -> list[CollectionRead]:
        async with self._session_factory() as session:
            stmt = (
                select(CollectionORM, func.count(DocumentORM.doc_id))
                .outerjoin(DocumentORM, CollectionORM.id == DocumentORM.collection_id)
                .group_by(CollectionORM.id)
                .order_by(CollectionORM.created_at.asc())
            )
            results = (await session.execute(stmt)).all()
        return [
            CollectionRead(
                id=col.id,
                name=col.name,
                description=col.description,
                is_seeded=col.is_seeded,
                document_count=doc_count,
                created_at=col.created_at,
            )
            for col, doc_count in results
        ]

    async def create_document(self, payload: DocumentCreate) -> DocumentRead:
        await self.get_collection(payload.collection_id)
        row = DocumentORM(
            doc_id=payload.doc_id,
            collection_id=payload.collection_id,
            filename=payload.filename,
            doc_type=payload.doc_type,
            language=payload.language,
            content_hash=payload.content_hash,
            status=DocumentStatus.PENDING.value,
        )
        async with self._session_factory() as session:
            session.add(row)
            await session.commit()
            await session.refresh(row)
        return self._to_document_read(row)

    async def get_document(self, doc_id: str) -> DocumentRead:
        async with self._session_factory() as session:
            row = await session.get(DocumentORM, doc_id)
            if row is None:
                raise DocumentNotFoundError(doc_id)
        return self._to_document_read(row)

    async def get_document_by_hash(
        self, collection_id: str, content_hash: str
    ) -> DocumentRead | None:
        async with self._session_factory() as session:
            stmt = select(DocumentORM).where(
                DocumentORM.collection_id == collection_id,
                DocumentORM.content_hash == content_hash,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
        return self._to_document_read(row) if row is not None else None

    async def list_collection_documents(self, collection_id: str) -> list[DocumentRead]:
        await self.get_collection(collection_id)
        async with self._session_factory() as session:
            stmt = (
                select(DocumentORM)
                .where(DocumentORM.collection_id == collection_id)
                .order_by(DocumentORM.created_at.desc())
            )
            rows = (await session.execute(stmt)).scalars().all()
        return [self._to_document_read(row) for row in rows]

    async def update_document_status(
        self,
        doc_id: str,
        status: DocumentStatus,
        *,
        language: str | None = None,
        page_count: int | None = None,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> DocumentRead:
        async with self._session_factory() as session:
            row = await session.get(DocumentORM, doc_id)
            if row is None:
                raise DocumentNotFoundError(doc_id)
            row.status = status.value
            if language is not None:
                row.language = language
            if page_count is not None:
                row.page_count = page_count
            if chunk_count is not None:
                row.chunk_count = chunk_count
            if error_message is not None:
                row.error_message = error_message
            row.updated_at = _utc_now()
            await session.commit()
            await session.refresh(row)
        return self._to_document_read(row)

    async def upsert_parent_chunks(self, parents: list[ParentChunkRecord]) -> None:
        if not parents:
            return
        by_doc: dict[str, list[ParentChunkRecord]] = {}
        async with self._session_factory() as session:
            for item in parents:
                await session.merge(
                    ParentChunkORM(
                        parent_id=item.parent_id,
                        doc_id=item.doc_id,
                        collection_id=item.collection_id,
                        filename=item.filename,
                        page_number=item.page_number,
                        section_header=item.section_header,
                        breadcrumb=item.breadcrumb,
                        content=item.content,
                        token_count=item.token_count,
                    )
                )
                by_doc.setdefault(item.doc_id, []).append(item)
            await session.commit()

        if self.fts5_enabled:
            async with self._engine.begin() as conn:
                for doc_id, doc_parents in by_doc.items():
                    first = doc_parents[0]
                    headers = " ".join(
                        p.section_header for p in doc_parents if p.section_header
                    )
                    preview = " ".join(p.content[:500] for p in doc_parents[:4])
                    await sync_document_fts(
                        conn,
                        doc_id=doc_id,
                        collection_id=first.collection_id,
                        filename=first.filename,
                        section_headers=headers,
                        content_preview=preview,
                        fts_enabled=self.fts5_enabled,
                    )

    async def backfill_workspace_fts(self) -> int:
        """Rebuild the lightweight SQLite FTS5 metadata/headings index from existing docs."""
        if not self.fts5_enabled:
            return 0
        async with self._session_factory() as session:
            docs = (await session.execute(select(DocumentORM))).scalars().all()
            parents = (await session.execute(select(ParentChunkORM))).scalars().all()
        parents_by_doc: dict[str, list[ParentChunkORM]] = {}
        for p in parents:
            parents_by_doc.setdefault(p.doc_id, []).append(p)
        indexed = 0
        async with self._engine.begin() as conn:
            for doc in docs:
                doc_parents = parents_by_doc.get(doc.doc_id, [])
                headers = " ".join(
                    p.section_header for p in doc_parents if p.section_header
                )
                preview = " ".join(p.content[:500] for p in doc_parents[:4])
                await sync_document_fts(
                    conn,
                    doc_id=doc.doc_id,
                    collection_id=doc.collection_id,
                    filename=doc.filename,
                    section_headers=headers,
                    content_preview=preview,
                    fts_enabled=self.fts5_enabled,
                )
                indexed += 1
        return indexed

    async def probe_workspace_relevance(
        self,
        *,
        query: str,
        allowed_collection_ids: list[str] | None = None,
        limit: int = 5,
    ) -> WorkspaceProbeResult:
        """Run a fast authorized FTS5 relevance probe (falls back to SQL LIKE if unavailable)."""
        async with self._engine.connect() as conn:
            return await query_workspace_relevance(
                conn,
                query=query,
                allowed_collection_ids=allowed_collection_ids,
                limit=limit,
                fts_enabled=self.fts5_enabled,
            )

    async def get_parent_chunks_by_ids(self, parent_ids: list[str]) -> list[ParentChunkRecord]:
        """Hydrate unique ParentChunks deterministically sorted by (doc_id, page_number, parent_id).

        Deterministic ordering preserves DeepSeek Prefix Context Caching across turns.
        """
        unique_ids = list(dict.fromkeys(parent_ids))
        if not unique_ids:
            return []
        async with self._session_factory() as session:
            stmt = select(ParentChunkORM).where(ParentChunkORM.parent_id.in_(unique_ids))
            rows = (await session.execute(stmt)).scalars().all()
        records = [ParentChunkRecord.model_validate(row) for row in rows]
        records.sort(key=lambda r: (r.doc_id, r.page_number, r.parent_id))
        return records

    async def upsert_tabular_datasets(self, datasets: list[TabularDatasetRecord]) -> None:
        """Persist structured spreadsheet/CSV sheets linked to their parent document."""
        if not datasets:
            return
        async with self._session_factory() as session:
            for item in datasets:
                await session.merge(
                    TabularDatasetORM(
                        table_id=item.table_id,
                        doc_id=item.doc_id,
                        collection_id=item.collection_id,
                        table_name=item.table_name,
                        columns_json=json.dumps(item.columns),
                        rows_json=json.dumps(item.rows),
                        row_count=item.row_count,
                    )
                )
            await session.commit()

    async def list_document_tables(self, doc_id: str) -> list[TabularDatasetRecord]:
        """List all structured tabular datasets extracted from a document."""
        async with self._session_factory() as session:
            stmt = (
                select(TabularDatasetORM)
                .where(TabularDatasetORM.doc_id == doc_id)
                .order_by(TabularDatasetORM.table_id.asc())
            )
            rows = (await session.execute(stmt)).scalars().all()
        return [
            TabularDatasetRecord(
                table_id=r.table_id,
                doc_id=r.doc_id,
                collection_id=r.collection_id,
                table_name=r.table_name,
                columns=json.loads(r.columns_json or "[]"),
                rows=json.loads(r.rows_json or "[]"),
                row_count=r.row_count,
            )
            for r in rows
        ]

    async def list_collection_tables(self, collection_id: str) -> list[TabularDatasetRecord]:
        """List all structured tabular datasets stored within a Collection."""
        async with self._session_factory() as session:
            stmt = (
                select(TabularDatasetORM)
                .where(TabularDatasetORM.collection_id == collection_id)
                .order_by(TabularDatasetORM.doc_id.asc(), TabularDatasetORM.table_id.asc())
            )
            rows = (await session.execute(stmt)).scalars().all()
        return [
            TabularDatasetRecord(
                table_id=r.table_id,
                doc_id=r.doc_id,
                collection_id=r.collection_id,
                table_name=r.table_name,
                columns=json.loads(r.columns_json or "[]"),
                rows=json.loads(r.rows_json or "[]"),
                row_count=r.row_count,
            )
            for r in rows
        ]

    async def get_parent_chunks_by_doc_pages(
        self, doc_pages: list[tuple[str, int]]
    ) -> list[ParentChunkRecord]:
        """Hydrate ParentChunks matching cited `(doc_id, page_number)` pairs for reuse."""
        unique_pairs = list(dict.fromkeys(doc_pages))
        if not unique_pairs:
            return []
        doc_ids = list({doc_id for doc_id, _ in unique_pairs})
        pair_set = set(unique_pairs)
        async with self._session_factory() as session:
            stmt = select(ParentChunkORM).where(ParentChunkORM.doc_id.in_(doc_ids))
            rows = (await session.execute(stmt)).scalars().all()
        matched = [
            ParentChunkRecord.model_validate(row)
            for row in rows
            if (row.doc_id, row.page_number) in pair_set
        ]
        matched.sort(key=lambda r: (r.doc_id, r.page_number, r.parent_id))
        return matched

    async def get_chat_session(
        self, session_id: str, *, visitor_id: str | None = None
    ) -> ChatSessionRead | None:
        """Fetch an existing chat session by ID, enforcing visitor ownership when provided."""
        async with self._session_factory() as session:
            row = await session.get(ChatSessionORM, session_id)
        if row is None:
            return None
        if visitor_id is not None and row.visitor_id != visitor_id:
            return None
        return ChatSessionRead.model_validate(row)

    async def get_chat_session_owner(self, session_id: str) -> tuple[ChatSessionRead, str] | None:
        """Return `(session_read, visitor_id)` for ownership verification before reusing an ID."""
        async with self._session_factory() as session:
            row = await session.get(ChatSessionORM, session_id)
        if row is None:
            return None
        return ChatSessionRead.model_validate(row), row.visitor_id

    async def ensure_chat_session(
        self,
        session_id: str,
        collection_id: str | None = None,
        title: str = "New Workspace Chat",
        visitor_id: str = "",
    ) -> ChatSessionRead:
        if collection_id is not None:
            await self.get_collection(collection_id)
        async with self._session_factory() as session:
            row = await session.get(ChatSessionORM, session_id)
            if row is None:
                row = ChatSessionORM(
                    session_id=session_id,
                    collection_id=collection_id,
                    visitor_id=visitor_id,
                    title=title,
                )
                session.add(row)
                await session.commit()
                await session.refresh(row)
        return ChatSessionRead.model_validate(row)

    async def append_chat_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        inference_mode: str,
        citations: list[dict[str, Any]] | None = None,
        agent_trace: list[dict[str, Any]] | None = None,
        cache_hit_tokens: int = 0,
        latency_ms: int = 0,
        message_id: str | None = None,
        response_provenance: str = "legacy_unknown",
        source_message_id: str | None = None,
        segments: list[dict[str, Any]] | None = None,
    ) -> ChatMessageRead:
        resolved_id = message_id or f"msg_{uuid4().hex[:12]}"
        row = ChatMessageORM(
            message_id=resolved_id,
            session_id=session_id,
            role=role,
            content=content,
            inference_mode=inference_mode,
            citations_json=json.dumps(citations or []),
            agent_trace_json=json.dumps(agent_trace or []),
            cache_hit_tokens=cache_hit_tokens,
            latency_ms=latency_ms,
            response_provenance=response_provenance,
            source_message_id=source_message_id,
            segments_json=json.dumps(segments or []),
        )
        async with self._session_factory() as session:
            session.add(row)
            await session.commit()
            await session.refresh(row)
        return self._to_chat_message_read(row)

    async def list_collection_sessions(
        self, collection_id: str, *, visitor_id: str | None = None
    ) -> list[ChatSessionRead]:
        await self.get_collection(collection_id)
        if visitor_id == "":
            return []
        async with self._session_factory() as session:
            stmt = select(ChatSessionORM).where(ChatSessionORM.collection_id == collection_id)
            if visitor_id is not None:
                stmt = stmt.where(ChatSessionORM.visitor_id == visitor_id)
            stmt = stmt.order_by(ChatSessionORM.created_at.desc())
            rows = (await session.execute(stmt)).scalars().all()
        return [ChatSessionRead.model_validate(row) for row in rows]

    async def list_session_messages(
        self, session_id: str, *, visitor_id: str | None = None
    ) -> list[ChatMessageRead]:
        if visitor_id is not None:
            if not visitor_id:
                raise SessionNotFoundError(session_id)
            owned = await self.get_chat_session(session_id, visitor_id=visitor_id)
            if owned is None:
                raise SessionNotFoundError(session_id)
        async with self._session_factory() as session:
            stmt = (
                select(ChatMessageORM)
                .where(ChatMessageORM.session_id == session_id)
                .order_by(ChatMessageORM.created_at.asc())
            )
            rows = (await session.execute(stmt)).scalars().all()
        return [self._to_chat_message_read(row) for row in rows]

    async def delete_document(self, collection_id: str, doc_id: str) -> DocumentRead:
        """Delete a DocumentRecord (cascading ParentChunks & FTS5 entry) in collection scope."""
        async with self._session_factory() as session:
            row = await session.get(DocumentORM, doc_id)
            if row is None or row.collection_id != collection_id:
                raise DocumentNotFoundError(doc_id)
            deleted_read = self._to_document_read(row)
            await session.delete(row)
            await session.commit()
        if self.fts5_enabled:
            async with self._engine.begin() as conn:
                await delete_document_fts(conn, doc_id=doc_id, fts_enabled=self.fts5_enabled)
        return deleted_read

    async def delete_collection(self, collection_id: str) -> None:
        """Delete a collection while keeping unrelated chat sessions (collection_id -> NULL)."""
        async with self._session_factory() as session:
            row = await session.get(CollectionORM, collection_id)
            if row is None:
                raise CollectionNotFoundError(collection_id)
            await session.execute(
                text("UPDATE chat_sessions SET collection_id = NULL WHERE collection_id = :cid"),
                {"cid": collection_id},
            )
            await session.delete(row)
            await session.commit()
        if self.fts5_enabled:
            async with self._engine.begin() as conn:
                await delete_collection_fts(
                    conn, collection_id=collection_id, fts_enabled=self.fts5_enabled
                )

    async def list_document_parent_chunks(self, doc_id: str) -> list[ParentChunkRecord]:
        """List all persisted ParentChunks for a document sorted by page and section."""
        await self.get_document(doc_id)
        async with self._session_factory() as session:
            stmt = (
                select(ParentChunkORM)
                .where(ParentChunkORM.doc_id == doc_id)
                .order_by(ParentChunkORM.page_number.asc(), ParentChunkORM.parent_id.asc())
            )
            rows = (await session.execute(stmt)).scalars().all()
        return [ParentChunkRecord.model_validate(row) for row in rows]

    async def list_all_sessions(
        self, limit: int = 100, *, visitor_id: str | None = None
    ) -> list[ChatSessionRead]:
        """Return recent chat sessions ordered newest-first, scoped by visitor_id when set."""
        if visitor_id == "":
            return []
        async with self._session_factory() as session:
            stmt = select(ChatSessionORM)
            if visitor_id is not None:
                stmt = stmt.where(ChatSessionORM.visitor_id == visitor_id)
            stmt = stmt.order_by(ChatSessionORM.created_at.desc()).limit(limit)
            rows = (await session.execute(stmt)).scalars().all()
        return [ChatSessionRead.model_validate(row) for row in rows]

    async def get_session(
        self, session_id: str, *, visitor_id: str | None = None
    ) -> ChatSessionRead:
        async with self._session_factory() as session:
            row = await session.get(ChatSessionORM, session_id)
            if row is None or (visitor_id is not None and row.visitor_id != visitor_id):
                raise SessionNotFoundError(session_id)
        return ChatSessionRead.model_validate(row)

    async def rename_session(
        self, session_id: str, title: str, *, visitor_id: str | None = None
    ) -> ChatSessionRead:
        async with self._session_factory() as session:
            row = await session.get(ChatSessionORM, session_id)
            if row is None or (visitor_id is not None and row.visitor_id != visitor_id):
                raise SessionNotFoundError(session_id)
            row.title = title.strip()
            await session.commit()
            await session.refresh(row)
        return ChatSessionRead.model_validate(row)

    async def delete_session(
        self, session_id: str, *, visitor_id: str | None = None
    ) -> None:
        async with self._session_factory() as session:
            row = await session.get(ChatSessionORM, session_id)
            if row is None or (visitor_id is not None and row.visitor_id != visitor_id):
                raise SessionNotFoundError(session_id)
            await session.delete(row)
            await session.commit()

    async def save_execution_trace(
        self,
        *,
        trace_id: str | None = None,
        message_id: str,
        session_id: str,
        collection_id: str,
        question: str,
        inference_mode: str,
        attempts: list[dict[str, Any]],
        rewritten_queries: list[str],
        reranker_candidates: list[dict[str, Any]],
        grader_verdict: str,
        ttft_ms: int,
        total_latency_ms: int,
        prompt_tokens: int,
        completion_tokens: int,
        cache_hit_tokens: int,
        refusal_triggered: bool,
        citation_count: int,
        intent_route: str = "single_collection",
        searched_collections: list[str] | None = None,
        fallback_applied: bool = False,
        visitor_id: str = "",
    ) -> ExecutionTraceRead:
        resolved_id = trace_id or f"trace_{uuid4().hex[:12]}"
        row = ExecutionTraceORM(
            trace_id=resolved_id,
            message_id=message_id,
            session_id=session_id,
            collection_id=collection_id,
            visitor_id=visitor_id,
            question=question,
            inference_mode=inference_mode,
            attempts_json=json.dumps(attempts),
            rewritten_queries_json=json.dumps(rewritten_queries),
            reranker_candidates_json=json.dumps(reranker_candidates),
            grader_verdict=grader_verdict,
            ttft_ms=ttft_ms,
            total_latency_ms=total_latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_hit_tokens=cache_hit_tokens,
            refusal_triggered=refusal_triggered,
            citation_count=citation_count,
            intent_route=intent_route,
            searched_collections_json=json.dumps(searched_collections or []),
            fallback_applied=fallback_applied,
        )
        async with self._session_factory() as session:
            session.add(row)
            await session.commit()
            await session.refresh(row)
        return self._to_execution_trace_read(row)

    async def get_execution_trace(self, trace_id: str) -> ExecutionTraceRead:
        """Fetch a single execution trace by trace_id for `/studio?trace=<id>` deep-links."""
        async with self._session_factory() as session:
            row = await session.get(ExecutionTraceORM, trace_id)
            if row is None:
                raise TraceNotFoundError(trace_id)
        return self._to_execution_trace_read(row)

    async def list_execution_traces(
        self,
        *,
        session_id: str | None = None,
        limit: int = 50,
    ) -> list[ExecutionTraceRead]:
        async with self._session_factory() as session:
            stmt = select(ExecutionTraceORM)
            if session_id:
                stmt = stmt.where(ExecutionTraceORM.session_id == session_id)
            stmt = stmt.order_by(ExecutionTraceORM.created_at.desc()).limit(limit)
            rows = (await session.execute(stmt)).scalars().all()
        return [self._to_execution_trace_read(row) for row in rows]

    async def upsert_message_feedback(
        self,
        *,
        message_id: str,
        rating: str,
        comment: str = "",
        visitor_id: str | None = None,
    ) -> MessageFeedbackRead:
        async with self._session_factory() as session:
            msg = await session.get(ChatMessageORM, message_id)
            if msg is None:
                raise MessageNotFoundError(message_id)
            if visitor_id is not None:
                sess_row = await session.get(ChatSessionORM, msg.session_id)
                if sess_row is None or not visitor_id or sess_row.visitor_id != visitor_id:
                    raise MessageNotFoundError(message_id)

            stmt = select(MessageFeedbackORM).where(MessageFeedbackORM.message_id == message_id)
            existing = (await session.execute(stmt)).scalar_one_or_none()
            if existing is not None:
                existing.rating = rating
                existing.comment = comment
                existing.created_at = _utc_now()
                await session.commit()
                await session.refresh(existing)
                return MessageFeedbackRead.model_validate(existing)

            row = MessageFeedbackORM(
                feedback_id=f"fb_{uuid4().hex[:12]}",
                message_id=message_id,
                session_id=msg.session_id,
                rating=rating,
                comment=comment,
            )
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return MessageFeedbackRead.model_validate(row)

    async def list_feedback_with_context(self, limit: int = 100) -> list[FeedbackExportItem]:
        """Return thumbs up/down feedback paired with user question & assistant answer."""
        async with self._session_factory() as session:
            stmt = (
                select(MessageFeedbackORM, ChatMessageORM, ChatSessionORM)
                .join(ChatMessageORM, MessageFeedbackORM.message_id == ChatMessageORM.message_id)
                .join(ChatSessionORM, ChatMessageORM.session_id == ChatSessionORM.session_id)
                .order_by(MessageFeedbackORM.created_at.desc())
                .limit(limit)
            )
            joined = (await session.execute(stmt)).all()

            results: list[FeedbackExportItem] = []
            for fb, asst_msg, chat_sess in joined:
                # Find the immediately preceding user message in the same session
                q_stmt = (
                    select(ChatMessageORM)
                    .where(
                        ChatMessageORM.session_id == asst_msg.session_id,
                        ChatMessageORM.role == "user",
                        ChatMessageORM.created_at <= asst_msg.created_at,
                    )
                    .order_by(ChatMessageORM.created_at.desc())
                    .limit(1)
                )
                user_msg = (await session.execute(q_stmt)).scalar_one_or_none()
                results.append(
                    FeedbackExportItem(
                        feedback_id=fb.feedback_id,
                        message_id=fb.message_id,
                        session_id=fb.session_id,
                        collection_id=chat_sess.collection_id,
                        rating=fb.rating,  # type: ignore[arg-type]
                        comment=fb.comment,
                        question=user_msg.content if user_msg is not None else "",
                        answer=asst_msg.content,
                        citations=json.loads(asst_msg.citations_json),
                        inference_mode=asst_msg.inference_mode,
                        created_at=fb.created_at,
                    )
                )
        return results

    async def get_rate_limit_counts(
        self, client_ip: str, now_epoch: float
    ) -> tuple[int, int]:
        """Return `(hourly_used, daily_used)` for owner-funded hosted IP events."""
        day_cutoff = now_epoch - 86400.0
        hour_cutoff = now_epoch - 3600.0
        async with self._session_factory() as session:
            stmt = select(RateLimitEventORM.created_at_epoch).where(
                RateLimitEventORM.event_type == "hosted_ip",
                RateLimitEventORM.client_ip == client_ip,
                RateLimitEventORM.created_at_epoch > day_cutoff,
            )
            epochs = (await session.execute(stmt)).scalars().all()
        hourly_used = sum(1 for ts in epochs if ts > hour_cutoff)
        return hourly_used, len(epochs)

    async def get_global_daily_spend_usd(self, now_epoch: float) -> float:
        """Return rolling 24-hour estimated/reserved server-funded spend in USD."""
        day_cutoff = now_epoch - 86400.0
        async with self._session_factory() as session:
            stmt = select(func.coalesce(func.sum(RateLimitEventORM.cost_usd), 0.0)).where(
                RateLimitEventORM.event_type == "spend",
                RateLimitEventORM.created_at_epoch > day_cutoff,
            )
            total = float((await session.execute(stmt)).scalar_one() or 0.0)
        return round(total, 6)

    async def record_rate_limit_spend(
        self,
        *,
        cost_usd: float,
        now_epoch: float,
        request_ref: str = "",
        settled: bool = True,
        release_unused: bool = False,
    ) -> None:
        """Retain unknown usage and release only proven unused spend."""
        safe_cost = max(float(cost_usd), 0.0)
        async with self._session_factory() as session:
            async with session.begin():
                if request_ref:
                    existing_stmt = (
                        select(RateLimitEventORM)
                        .where(
                            RateLimitEventORM.event_type == "spend",
                            RateLimitEventORM.request_ref == request_ref,
                        )
                        .limit(1)
                    )
                    existing = (await session.execute(existing_stmt)).scalar_one_or_none()
                    if existing is not None:
                        if existing.settled:
                            return
                        if safe_cost > 0.0 or release_unused:
                            existing.cost_usd = round(safe_cost, 8)
                        existing.settled = settled
                        return
                if safe_cost <= 0.0:
                    return
                session.add(
                    RateLimitEventORM(
                        event_type="spend",
                        client_ip="",
                        created_at_epoch=now_epoch,
                        cost_usd=round(safe_cost, 8),
                        request_ref=request_ref,
                        settled=settled,
                    )
                )

    async def atomic_consume_abuse_event(
        self,
        *,
        client_ip: str,
        now_epoch: float,
        abuse_hourly_limit: int,
    ) -> tuple[bool, int]:
        """Prune and check/insert a platform anti-abuse event atomically.

        Returns `(allowed, retry_after_seconds)`.
        """
        hour_cutoff = now_epoch - 3600.0
        day_cutoff = now_epoch - 86400.0
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(
                    delete(RateLimitEventORM).where(
                        RateLimitEventORM.created_at_epoch <= day_cutoff
                    )
                )
                stmt = (
                    select(RateLimitEventORM.created_at_epoch)
                    .where(
                        RateLimitEventORM.event_type == "abuse",
                        RateLimitEventORM.client_ip == client_ip,
                        RateLimitEventORM.created_at_epoch > hour_cutoff,
                    )
                    .order_by(RateLimitEventORM.created_at_epoch.asc())
                )
                epochs = (await session.execute(stmt)).scalars().all()
                if len(epochs) >= abuse_hourly_limit:
                    oldest = epochs[0]
                    retry_after = max(int((oldest + 3600.0) - now_epoch) + 1, 1)
                    return False, retry_after
                session.add(
                    RateLimitEventORM(
                        event_type="abuse",
                        client_ip=client_ip,
                        created_at_epoch=now_epoch,
                        cost_usd=0.0,
                        request_ref="",
                        settled=True,
                    )
                )
                return True, 0

    async def atomic_consume_rate_limit(
        self,
        *,
        client_ip: str,
        now_epoch: float,
        hourly_limit: int,
        daily_limit: int,
        abuse_hourly_limit: int,
        global_daily_limit: int,
        global_daily_spend_cap_usd: float,
        has_byok_key: bool,
        is_local_mode: bool,
        reserve_cost_usd: float,
        request_ref: str,
        skip_abuse_check: bool = False,
    ) -> dict[str, Any]:
        """Atomically prune, validate, record, and reserve spend in one SQLite transaction."""
        hour_cutoff = now_epoch - 3600.0
        day_cutoff = now_epoch - 86400.0
        async with self._session_factory() as session:
            async with session.begin():
                if self._pg:
                    await session.execute(text("SELECT pg_advisory_xact_lock(34002)"))
                await session.execute(
                    delete(RateLimitEventORM).where(
                        RateLimitEventORM.created_at_epoch <= day_cutoff
                    )
                )

                # 1. General anti-abuse guard (applies to ALL requests including BYOK & local)
                if not skip_abuse_check:
                    abuse_stmt = (
                        select(RateLimitEventORM.created_at_epoch)
                        .where(
                            RateLimitEventORM.event_type == "abuse",
                            RateLimitEventORM.client_ip == client_ip,
                            RateLimitEventORM.created_at_epoch > hour_cutoff,
                        )
                        .order_by(RateLimitEventORM.created_at_epoch.asc())
                    )
                    abuse_epochs = (await session.execute(abuse_stmt)).scalars().all()
                    if len(abuse_epochs) >= abuse_hourly_limit:
                        retry_after = max(int((abuse_epochs[0] + 3600.0) - now_epoch) + 1, 1)
                        return {
                            "allowed": False,
                            "reason": "abuse",
                            "hourly_used": 0,
                            "daily_used": 0,
                            "retry_after_seconds": retry_after,
                        }

                ip_stmt = (
                    select(RateLimitEventORM.created_at_epoch)
                    .where(
                        RateLimitEventORM.event_type == "hosted_ip",
                        RateLimitEventORM.client_ip == client_ip,
                        RateLimitEventORM.created_at_epoch > day_cutoff,
                    )
                    .order_by(RateLimitEventORM.created_at_epoch.asc())
                )
                ip_epochs = (await session.execute(ip_stmt)).scalars().all()
                hourly_used = sum(1 for ts in ip_epochs if ts > hour_cutoff)
                daily_used = len(ip_epochs)

                if has_byok_key or is_local_mode:
                    if not skip_abuse_check:
                        session.add(
                            RateLimitEventORM(
                                event_type="abuse",
                                client_ip=client_ip,
                                created_at_epoch=now_epoch,
                                cost_usd=0.0,
                                request_ref="",
                                settled=True,
                            )
                        )
                    return {
                        "allowed": True,
                        "reason": "exempt",
                        "hourly_used": hourly_used,
                        "daily_used": daily_used,
                        "retry_after_seconds": 0,
                        "reservation_id": "",
                    }

                # 2. Global daily estimated/reserved USD spend cap
                if global_daily_spend_cap_usd > 0.0:
                    spend_stmt = (
                        select(
                            RateLimitEventORM.created_at_epoch,
                            RateLimitEventORM.cost_usd,
                        )
                        .where(
                            RateLimitEventORM.event_type == "spend",
                            RateLimitEventORM.created_at_epoch > day_cutoff,
                        )
                        .order_by(RateLimitEventORM.created_at_epoch.asc())
                    )
                    spend_rows = (await session.execute(spend_stmt)).all()
                    current_spend = sum(float(r[1]) for r in spend_rows)
                    projected_spend = current_spend + max(float(reserve_cost_usd), 0.0)
                    if (
                        current_spend >= global_daily_spend_cap_usd
                        or projected_spend > global_daily_spend_cap_usd + 1e-12
                    ):
                        oldest_spend = float(spend_rows[0][0]) if spend_rows else now_epoch
                        retry_after = max(int((oldest_spend + 86400.0) - now_epoch) + 1, 60)
                        return {
                            "allowed": False,
                            "reason": "global_spend",
                            "hourly_used": hourly_used,
                            "daily_used": daily_used,
                            "retry_after_seconds": retry_after,
                        }

                # 3. Global daily hosted query cap
                if global_daily_limit > 0:
                    global_stmt = (
                        select(RateLimitEventORM.created_at_epoch)
                        .where(
                            RateLimitEventORM.event_type == "global_query",
                            RateLimitEventORM.created_at_epoch > day_cutoff,
                        )
                        .order_by(RateLimitEventORM.created_at_epoch.asc())
                    )
                    global_epochs = (await session.execute(global_stmt)).scalars().all()
                    if len(global_epochs) >= global_daily_limit:
                        retry_after = max(int((global_epochs[0] + 86400.0) - now_epoch) + 1, 60)
                        return {
                            "allowed": False,
                            "reason": "global_query",
                            "hourly_used": hourly_used,
                            "daily_used": daily_used,
                            "retry_after_seconds": retry_after,
                        }

                # 4. Per-IP owner-funded hourly & daily quota
                if hourly_used >= hourly_limit:
                    oldest_in_hour = next((ts for ts in ip_epochs if ts > hour_cutoff), now_epoch)
                    retry_after = max(int((oldest_in_hour + 3600.0) - now_epoch) + 1, 1)
                    return {
                        "allowed": False,
                        "reason": "hourly",
                        "hourly_used": hourly_used,
                        "daily_used": daily_used,
                        "retry_after_seconds": retry_after,
                    }
                if daily_used >= daily_limit:
                    oldest_in_day = ip_epochs[0] if ip_epochs else now_epoch
                    retry_after = max(int((oldest_in_day + 86400.0) - now_epoch) + 1, 1)
                    return {
                        "allowed": False,
                        "reason": "daily",
                        "hourly_used": hourly_used,
                        "daily_used": daily_used,
                        "retry_after_seconds": retry_after,
                    }

                # All checks passed: record abuse + hosted_ip + global_query + spend reservation
                if not skip_abuse_check:
                    session.add(
                        RateLimitEventORM(
                            event_type="abuse",
                            client_ip=client_ip,
                            created_at_epoch=now_epoch,
                        )
                    )
                session.add(
                    RateLimitEventORM(
                        event_type="hosted_ip",
                        client_ip=client_ip,
                        created_at_epoch=now_epoch,
                    )
                )
                session.add(
                    RateLimitEventORM(
                        event_type="global_query",
                        client_ip="",
                        created_at_epoch=now_epoch,
                    )
                )
                reserved = max(float(reserve_cost_usd), 0.0)
                if reserved > 0.0 and request_ref:
                    session.add(
                        RateLimitEventORM(
                            event_type="spend",
                            client_ip="",
                            created_at_epoch=now_epoch,
                            cost_usd=round(reserved, 8),
                            request_ref=request_ref,
                            settled=False,
                        )
                    )
                return {
                    "allowed": True,
                    "reason": "ok",
                    "hourly_used": hourly_used + 1,
                    "daily_used": daily_used + 1,
                    "retry_after_seconds": 0,
                    "reservation_id": request_ref if reserved > 0.0 else "",
                }

    async def atomic_reserve_stage_spend(
        self,
        *,
        client_ip: str,
        now_epoch: float,
        usage_id: str,
        stage: str,
        hourly_limit: int,
        daily_limit: int,
        global_daily_limit: int,
        global_daily_spend_cap_usd: float,
        has_byok_key: bool,
        is_local_mode: bool,
        reserve_cost_usd: float,
        charge_visible_query: bool = False,
    ) -> dict[str, Any]:
        """Atomically reserve incremental spend for `(usage_id, stage)` with replay safety.

        Guarantees at most ONE visible hosted query (`hosted_ip` + `global_query`) is charged
        per logical `usage_id` even across multiple paid stages (e.g. semantic classifier +
        generation + agentic steps), and returns existing reservation on duplicate replay.
        """
        hour_cutoff = now_epoch - 3600.0
        day_cutoff = now_epoch - 86400.0
        stage_ref = f"{usage_id}:{stage}"[:64]
        query_ref = f"q:{usage_id}"[:64]
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(
                    delete(RateLimitEventORM).where(
                        RateLimitEventORM.created_at_epoch <= day_cutoff
                    )
                )

                ip_stmt = (
                    select(RateLimitEventORM.created_at_epoch)
                    .where(
                        RateLimitEventORM.event_type == "hosted_ip",
                        RateLimitEventORM.client_ip == client_ip,
                        RateLimitEventORM.created_at_epoch > day_cutoff,
                    )
                    .order_by(RateLimitEventORM.created_at_epoch.asc())
                )
                ip_epochs = (await session.execute(ip_stmt)).scalars().all()
                hourly_used = sum(1 for ts in ip_epochs if ts > hour_cutoff)
                daily_used = len(ip_epochs)

                if has_byok_key or is_local_mode:
                    return {
                        "allowed": True,
                        "reason": "exempt",
                        "hourly_used": hourly_used,
                        "daily_used": daily_used,
                        "retry_after_seconds": 0,
                        "reservation_id": "",
                        "replayed": False,
                    }

                # Idempotent replay check for the same logical (usage_id, stage)
                existing_stage = (
                    await session.execute(
                        select(RateLimitEventORM)
                        .where(
                            RateLimitEventORM.event_type == "spend",
                            RateLimitEventORM.request_ref == stage_ref,
                        )
                        .limit(1)
                    )
                ).scalar_one_or_none()
                if existing_stage is not None:
                    return {
                        "allowed": True,
                        "reason": "replayed",
                        "hourly_used": hourly_used,
                        "daily_used": daily_used,
                        "retry_after_seconds": 0,
                        "reservation_id": stage_ref,
                        "replayed": True,
                    }

                reserved = max(float(reserve_cost_usd), 0.0)
                if global_daily_spend_cap_usd > 0.0 and reserved > 0.0:
                    spend_stmt = (
                        select(
                            RateLimitEventORM.created_at_epoch,
                            RateLimitEventORM.cost_usd,
                        )
                        .where(
                            RateLimitEventORM.event_type == "spend",
                            RateLimitEventORM.created_at_epoch > day_cutoff,
                        )
                        .order_by(RateLimitEventORM.created_at_epoch.asc())
                    )
                    spend_rows = (await session.execute(spend_stmt)).all()
                    current_spend = sum(float(r[1]) for r in spend_rows)
                    projected_spend = current_spend + reserved
                    if (
                        current_spend >= global_daily_spend_cap_usd
                        or projected_spend > global_daily_spend_cap_usd + 1e-12
                    ):
                        oldest_spend = float(spend_rows[0][0]) if spend_rows else now_epoch
                        retry_after = max(int((oldest_spend + 86400.0) - now_epoch) + 1, 60)
                        return {
                            "allowed": False,
                            "reason": "global_spend",
                            "hourly_used": hourly_used,
                            "daily_used": daily_used,
                            "retry_after_seconds": retry_after,
                        }

                # Check whether this logical turn already consumed its single visible query slot
                already_charged_query = (
                    await session.execute(
                        select(RateLimitEventORM.id)
                        .where(
                            RateLimitEventORM.event_type == "hosted_ip",
                            RateLimitEventORM.request_ref == query_ref,
                        )
                        .limit(1)
                    )
                ).scalar_one_or_none() is not None

                need_visible_charge = charge_visible_query and not already_charged_query
                if need_visible_charge:
                    if global_daily_limit > 0:
                        global_stmt = (
                            select(RateLimitEventORM.created_at_epoch)
                            .where(
                                RateLimitEventORM.event_type == "global_query",
                                RateLimitEventORM.created_at_epoch > day_cutoff,
                            )
                            .order_by(RateLimitEventORM.created_at_epoch.asc())
                        )
                        global_epochs = (await session.execute(global_stmt)).scalars().all()
                        if len(global_epochs) >= global_daily_limit:
                            retry_after = max(int((global_epochs[0] + 86400.0) - now_epoch) + 1, 60)
                            return {
                                "allowed": False,
                                "reason": "global_query",
                                "hourly_used": hourly_used,
                                "daily_used": daily_used,
                                "retry_after_seconds": retry_after,
                            }
                    if hourly_used >= hourly_limit:
                        oldest_in_hour = next(
                            (ts for ts in ip_epochs if ts > hour_cutoff), now_epoch
                        )
                        retry_after = max(int((oldest_in_hour + 3600.0) - now_epoch) + 1, 1)
                        return {
                            "allowed": False,
                            "reason": "hourly",
                            "hourly_used": hourly_used,
                            "daily_used": daily_used,
                            "retry_after_seconds": retry_after,
                        }
                    if daily_used >= daily_limit:
                        oldest_in_day = ip_epochs[0] if ip_epochs else now_epoch
                        retry_after = max(int((oldest_in_day + 86400.0) - now_epoch) + 1, 1)
                        return {
                            "allowed": False,
                            "reason": "daily",
                            "hourly_used": hourly_used,
                            "daily_used": daily_used,
                            "retry_after_seconds": retry_after,
                        }
                    session.add(
                        RateLimitEventORM(
                            event_type="hosted_ip",
                            client_ip=client_ip,
                            created_at_epoch=now_epoch,
                            request_ref=query_ref,
                            settled=True,
                        )
                    )
                    session.add(
                        RateLimitEventORM(
                            event_type="global_query",
                            client_ip="",
                            created_at_epoch=now_epoch,
                            request_ref=query_ref,
                            settled=True,
                        )
                    )
                    hourly_used += 1
                    daily_used += 1

                if reserved > 0.0:
                    session.add(
                        RateLimitEventORM(
                            event_type="spend",
                            client_ip="",
                            created_at_epoch=now_epoch,
                            cost_usd=round(reserved, 8),
                            request_ref=stage_ref,
                            settled=False,
                        )
                    )
                return {
                    "allowed": True,
                    "reason": "ok",
                    "hourly_used": hourly_used,
                    "daily_used": daily_used,
                    "retry_after_seconds": 0,
                    "reservation_id": stage_ref if reserved > 0.0 else "",
                    "replayed": False,
                }

    async def get_pending_clarification(
        self,
        *,
        workspace_id: str = "default",
        visitor_id: str = "",
        session_id: str,
        now_epoch: float | None = None,
    ) -> PendingClarificationRecord | None:
        """Fetch active non-expired pending clarification for `(workspace, visitor, session)`."""
        import time as _time

        now = now_epoch if now_epoch is not None else _time.time()
        async with self._session_factory() as session:
            row = await session.get(
                PendingClarificationORM,
                (workspace_id, visitor_id, session_id),
            )
            if row is None or (row.expires_at_epoch > 0.0 and row.expires_at_epoch <= now):
                return None
            return PendingClarificationRecord(
                workspace_id=row.workspace_id,
                visitor_id=row.visitor_id,
                session_id=row.session_id,
                topic=row.topic,
                missing_detail=row.missing_detail,
                origin_message_id=row.origin_message_id,
                attempts=row.attempts,
                language=row.language,  # type: ignore[arg-type]
                turn_version=row.turn_version,
                collection_scope=row.collection_scope,
                expires_at_epoch=row.expires_at_epoch,
            )

    async def upsert_pending_clarification(
        self,
        record: PendingClarificationRecord,
        *,
        expected_turn_version: int | None = None,
    ) -> PendingClarificationRecord | None:
        """Upsert bounded clarification record with optional optimistic `turn_version` guard."""
        async with self._session_factory() as session:
            async with session.begin():
                row = await session.get(
                    PendingClarificationORM,
                    (record.workspace_id, record.visitor_id, record.session_id),
                )
                if row is None:
                    if expected_turn_version is not None and expected_turn_version != 0:
                        return None
                    session.add(
                        PendingClarificationORM(
                            workspace_id=record.workspace_id,
                            visitor_id=record.visitor_id,
                            session_id=record.session_id,
                            topic=record.topic[:120],
                            missing_detail=record.missing_detail[:240],
                            origin_message_id=record.origin_message_id[:128],
                            attempts=record.attempts,
                            language=record.language,
                            turn_version=record.turn_version,
                            collection_scope=record.collection_scope[:64],
                            expires_at_epoch=record.expires_at_epoch,
                        )
                    )
                    return record

                if (
                    expected_turn_version is not None
                    and row.turn_version != expected_turn_version
                ):
                    return None
                row.topic = record.topic[:120]
                row.missing_detail = record.missing_detail[:240]
                row.origin_message_id = record.origin_message_id[:128]
                row.attempts = record.attempts
                row.language = record.language
                row.turn_version = record.turn_version
                row.collection_scope = record.collection_scope[:64]
                row.expires_at_epoch = record.expires_at_epoch
                return record

    async def clear_pending_clarification(
        self,
        *,
        workspace_id: str = "default",
        visitor_id: str = "",
        session_id: str,
    ) -> None:
        """Remove any active pending clarification for `(workspace_id, visitor_id, session_id)`."""
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(
                    delete(PendingClarificationORM).where(
                        PendingClarificationORM.workspace_id == workspace_id,
                        PendingClarificationORM.visitor_id == visitor_id,
                        PendingClarificationORM.session_id == session_id,
                    )
                )

    async def list_visitor_execution_traces(
        self,
        *,
        visitor_id: str,
        session_id: str | None = None,
        limit: int = 30,
    ) -> list[ExecutionTraceRead]:
        """Return execution traces strictly owned by `visitor_id` (empty if visitor_id blank)."""
        if not visitor_id:
            return []
        async with self._session_factory() as session:
            stmt = (
                select(ExecutionTraceORM)
                .where(ExecutionTraceORM.visitor_id == visitor_id)
                .order_by(ExecutionTraceORM.created_at.desc())
                .limit(limit)
            )
            if session_id:
                stmt = stmt.where(ExecutionTraceORM.session_id == session_id)
            rows = (await session.execute(stmt)).scalars().all()
            return [self._to_execution_trace_read(r) for r in rows]

    async def get_execution_trace_with_owner(
        self, trace_id: str
    ) -> tuple[ExecutionTraceRead, str]:
        """Return `(ExecutionTraceRead, owner_visitor_id)` or raise TraceNotFoundError."""
        async with self._session_factory() as session:
            row = await session.get(ExecutionTraceORM, trace_id)
            if row is None:
                raise TraceNotFoundError(trace_id)
            return self._to_execution_trace_read(row), row.visitor_id

    async def enqueue_ingestion_job(
        self,
        *,
        tenant_id: str = "default",
        collection_id: str,
        doc_id: str,
        revision: str,
        staged: tuple[str, bytes, int, int] | None = None,
        stage: str = "core_index",
        max_attempts: int = 3,
        now_epoch: float = 0.0,
    ) -> Any:
        """Idempotently persist an ingestion job keyed by (tenant, collection, doc, rev, stage)."""
        from app.services.ingestion_jobs import IngestionJobRecord

        ts = float(now_epoch or _utc_now().timestamp())
        async with self._session_factory() as session:
            async with session.begin():
                if self._pg:
                    await session.execute(text("SELECT pg_advisory_xact_lock(34003)"))
                existing = (
                    await session.execute(
                        select(IngestionJobORM).where(
                            IngestionJobORM.tenant_id == tenant_id,
                            IngestionJobORM.collection_id == collection_id,
                            IngestionJobORM.doc_id == doc_id,
                            IngestionJobORM.revision == revision,
                            IngestionJobORM.stage == stage,
                        )
                    )
                ).scalar_one_or_none()
                if existing is not None:
                    return self._to_ingestion_job_record(existing, IngestionJobRecord)
                row = IngestionJobORM(
                    job_id=f"job_{uuid4().hex[:14]}",
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    doc_id=doc_id,
                    revision=revision,
                    stage=stage,
                    attempt=0,
                    max_attempts=max(1, int(max_attempts)),
                    lease_owner="",
                    lease_expires_at=0.0,
                    status="queued",
                    error_category="",
                    error_message="",
                    next_run_after=0.0,
                    created_at_epoch=ts,
                    updated_at_epoch=ts,
                )
                session.add(row)
                if staged is not None:
                    from app.repositories.payload_store import PayloadStorageLimitError

                    filename, data, per_file, aggregate = staged
                    if len(data) > per_file:
                        raise PayloadStorageLimitError("Per-file staging cap exceeded.")
                    # Flush first to serialize capacity checks under SQLite's writer lock.
                    await session.flush()
                    total = await session.scalar(
                        select(func.coalesce(func.sum(IngestionPayloadORM.byte_size), 0))
                    )
                    if int(total or 0) + len(data) > aggregate:
                        raise PayloadStorageLimitError("Aggregate staging cap exceeded.")
                    session.add(
                        IngestionPayloadORM(
                            job_id=row.job_id,
                            filename=filename[:255],
                            content_hash=revision,
                            payload=data,
                            byte_size=len(data),
                            created_at_epoch=ts,
                        )
                    )
                return self._to_ingestion_job_record(row, IngestionJobRecord)

    async def get_ingestion_job(self, job_id: str) -> Any:
        """Fetch an ingestion job by ID, or None if absent."""
        from app.services.ingestion_jobs import IngestionJobRecord

        async with self._session_factory() as session:
            row = await session.get(IngestionJobORM, job_id)
            if row is None:
                return None
            return self._to_ingestion_job_record(row, IngestionJobRecord)

    async def list_ingestion_jobs(
        self,
        *,
        doc_id: str | None = None,
        limit: int = 50,
    ) -> list[Any]:
        """List persisted durable ingestion jobs, optionally filtered by `doc_id`."""
        from app.services.ingestion_jobs import IngestionJobRecord

        async with self._session_factory() as session:
            stmt = (
                select(IngestionJobORM)
                .order_by(IngestionJobORM.created_at_epoch.desc())
                .limit(limit)
            )
            if doc_id is not None:
                stmt = stmt.where(IngestionJobORM.doc_id == doc_id)
            rows = (await session.execute(stmt)).scalars().all()
            return [self._to_ingestion_job_record(r, IngestionJobRecord) for r in rows]

    async def list_runnable_ingestion_jobs(
        self,
        *,
        now_epoch: float,
        limit: int = 20,
    ) -> list[Any]:
        """Return queued/retrying jobs eligible to execute at or before `now_epoch`."""
        from app.services.ingestion_jobs import IngestionJobRecord

        async with self._session_factory() as session:
            stmt = (
                select(IngestionJobORM)
                .where(
                    IngestionJobORM.status.in_(("queued", "retrying")),
                    IngestionJobORM.next_run_after <= now_epoch,
                )
                .order_by(IngestionJobORM.created_at_epoch.asc())
                .limit(limit)
            )
            rows = (await session.execute(stmt)).scalars().all()
            return [self._to_ingestion_job_record(r, IngestionJobRecord) for r in rows]

    async def get_total_ingestion_payload_bytes(self) -> int:
        async with self._session_factory() as session:
            res = await session.execute(
                select(func.coalesce(func.sum(IngestionPayloadORM.byte_size), 0))
            )
            return int(res.scalar() or 0)

    async def save_ingestion_payload(
        self,
        *,
        job_id: str,
        filename: str,
        content_hash: str,
        payload: bytes,
        now_epoch: float,
    ) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                existing = await session.get(IngestionPayloadORM, job_id)
                if existing is not None:
                    existing.filename = filename[:255]
                    existing.content_hash = content_hash[:128]
                    existing.payload = payload
                    existing.byte_size = len(payload)
                    existing.created_at_epoch = float(now_epoch)
                else:
                    session.add(
                        IngestionPayloadORM(
                            job_id=job_id,
                            filename=filename[:255],
                            content_hash=content_hash[:128],
                            payload=payload,
                            byte_size=len(payload),
                            created_at_epoch=float(now_epoch),
                        )
                    )

    async def load_ingestion_payload(self, job_id: str) -> dict[str, Any] | None:
        async with self._session_factory() as session:
            row = await session.get(IngestionPayloadORM, job_id)
            if row is None:
                return None
            return {
                "job_id": row.job_id,
                "filename": row.filename,
                "content_hash": row.content_hash,
                "payload": bytes(row.payload),
                "byte_size": int(row.byte_size),
                "created_at_epoch": float(row.created_at_epoch),
            }

    async def delete_ingestion_payload(self, job_id: str) -> bool:
        async with self._session_factory() as session:
            async with session.begin():
                row = await session.get(IngestionPayloadORM, job_id)
                if row is None:
                    return False
                await session.delete(row)
                return True

    async def cleanup_orphaned_ingestion_payloads(self) -> int:
        """Delete staged payloads whose job no longer exists or is completed/cancelled."""
        async with self._session_factory() as session:
            async with session.begin():
                active_ids = set(
                    (
                        await session.execute(
                            select(IngestionJobORM.job_id).where(
                                IngestionJobORM.status.in_(
                                    ("queued", "running", "retrying", "quarantined")
                                )
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                payload_ids = list(
                    (await session.execute(select(IngestionPayloadORM.job_id))).scalars().all()
                )
                removed = 0
                for pid in payload_ids:
                    if pid not in active_ids:
                        await session.execute(
                            delete(IngestionPayloadORM).where(IngestionPayloadORM.job_id == pid)
                        )
                        removed += 1
                return removed

    async def claim_ingestion_job(
        self,
        *,
        job_id: str,
        worker_id: str,
        lease_seconds: float,
        now_epoch: float,
    ) -> Any:
        """Atomically claim a specific job via single conditional SQL UPDATE (zero race)."""
        from sqlalchemy import or_, update

        from app.services.ingestion_jobs import IngestionJobRecord

        new_exp = float(now_epoch) + max(1.0, float(lease_seconds))
        async with self._session_factory() as session:
            async with session.begin():
                if self._pg:
                    locked = await session.scalar(
                        select(IngestionJobORM.job_id)
                        .where(IngestionJobORM.job_id == job_id)
                        .with_for_update(skip_locked=True)
                    )
                    if locked is None:
                        return None
                stmt = (
                    update(IngestionJobORM)
                    .where(
                        IngestionJobORM.job_id == job_id,
                        or_(
                            (IngestionJobORM.status.in_(("queued", "retrying")))
                            & (IngestionJobORM.next_run_after <= float(now_epoch)),
                            (IngestionJobORM.status == "running")
                            & (IngestionJobORM.lease_expires_at <= float(now_epoch)),
                        ),
                    )
                    .values(
                        status="running",
                        attempt=IngestionJobORM.attempt + 1,
                        lease_owner=worker_id,
                        lease_expires_at=new_exp,
                        updated_at_epoch=float(now_epoch),
                    )
                )
                row = (await session.execute(stmt.returning(IngestionJobORM))).scalar_one_or_none()
                return (
                    self._to_ingestion_job_record(row, IngestionJobRecord)
                    if row is not None
                    else None
                )

    async def renew_ingestion_job_lease(
        self,
        *,
        job_id: str,
        expected_lease_owner: str,
        expected_attempt: int,
        lease_seconds: float,
        now_epoch: float,
    ) -> bool:
        """Atomically extend lease_expires_at only if this worker still owns the active attempt."""
        from sqlalchemy import update

        new_exp = float(now_epoch) + max(1.0, float(lease_seconds))
        async with self._session_factory() as session:
            async with session.begin():
                res = await session.execute(
                    update(IngestionJobORM)
                    .where(
                        IngestionJobORM.job_id == job_id,
                        IngestionJobORM.status == "running",
                        IngestionJobORM.lease_expires_at > now_epoch,
                        IngestionJobORM.lease_owner == expected_lease_owner,
                        IngestionJobORM.attempt == int(expected_attempt),
                    )
                    .values(
                        lease_expires_at=new_exp,
                        updated_at_epoch=float(now_epoch),
                    )
                )
                return bool(res.rowcount)

    async def fenced_update_ingestion_job(
        self,
        job_id: str,
        *,
        expected_lease_owner: str,
        expected_attempt: int,
        status: str | None = None,
        lease_owner: str | None = None,
        lease_expires_at: float | None = None,
        error_category: str | None = None,
        error_message: str | None = None,
        next_run_after: float | None = None,
        now_epoch: float | None = None,
    ) -> Any:
        """Atomically update job state ONLY if lease_owner and attempt still match."""
        from sqlalchemy import update

        from app.services.ingestion_jobs import IngestionJobRecord

        values: dict[str, Any] = {}
        if status is not None:
            values["status"] = status
        if lease_owner is not None:
            values["lease_owner"] = lease_owner
        if lease_expires_at is not None:
            values["lease_expires_at"] = float(lease_expires_at)
        if error_category is not None:
            values["error_category"] = error_category[:128]
        if error_message is not None:
            values["error_message"] = error_message[:500]
        if next_run_after is not None:
            values["next_run_after"] = float(next_run_after)
        if now_epoch is not None:
            values["updated_at_epoch"] = float(now_epoch)
        if not values:
            return await self.get_ingestion_job(job_id)

        async with self._session_factory() as session:
            async with session.begin():
                res = await session.execute(
                    update(IngestionJobORM)
                    .where(
                        IngestionJobORM.job_id == job_id,
                        IngestionJobORM.status == "running",
                        IngestionJobORM.lease_expires_at > (
                            now_epoch if now_epoch is not None else time.time()
                        ),
                        IngestionJobORM.lease_owner == expected_lease_owner,
                        IngestionJobORM.attempt == int(expected_attempt),
                    )
                    .values(**values)
                )
                if not res.rowcount:
                    return None
                row = await session.get(IngestionJobORM, job_id)
                return (
                    self._to_ingestion_job_record(row, IngestionJobRecord)
                    if row is not None
                    else None
                )

    async def claim_next_ingestion_job(
        self,
        *,
        worker_id: str,
        now_epoch: float,
        lease_seconds: float = 60.0,
        job_id: str | None = None,
    ) -> Any:
        """Grant only one worker a due job, including when dispatch races replay."""
        from sqlalchemy import update

        from app.services.ingestion_jobs import IngestionJobRecord

        jobs = IngestionJobORM
        due = (jobs.status.in_(("queued", "retrying")), jobs.next_run_after <= now_epoch)
        if job_id is None:
            target = (
                select(jobs.job_id)
                .where(*due)
                .order_by(jobs.created_at_epoch, jobs.job_id)
                .limit(1)
                .scalar_subquery()
            )
        else:
            target = job_id
        statement = (
            update(jobs)
            .where(*due, jobs.job_id == target)
            .values(
                status="running",
                attempt=jobs.attempt + 1,
                lease_owner=worker_id,
                lease_expires_at=now_epoch + max(1.0, lease_seconds),
                updated_at_epoch=now_epoch,
            )
            .returning(jobs)
            .execution_options(synchronize_session=False)
        )
        async with self._session_factory() as session, session.begin():
            row = (await session.execute(statement)).scalar_one_or_none()
            return self._to_ingestion_job_record(row, IngestionJobRecord) if row else None

    async def recover_stranded_ingestion_jobs(self, *, now_epoch: float) -> int:
        """Recover running ingestion jobs whose lease expired at or before `now_epoch`."""
        recovered = 0
        async with self._session_factory() as session:
            async with session.begin():
                rows = (
                    await session.execute(
                        select(IngestionJobORM).where(
                            IngestionJobORM.status == "running",
                            IngestionJobORM.lease_expires_at > 0.0,
                            IngestionJobORM.lease_expires_at <= now_epoch,
                        )
                    )
                ).scalars().all()
                for row in rows:
                    row.lease_owner = ""
                    row.lease_expires_at = 0.0
                    row.updated_at_epoch = float(now_epoch)
                    if int(row.attempt) >= int(row.max_attempts):
                        row.status = "quarantined"
                        row.error_category = "lease_expired_exhausted"
                    else:
                        row.status = "queued"
                        row.next_run_after = float(now_epoch)
                    recovered += 1
        return recovered

    async def update_ingestion_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        attempt: int | None = None,
        lease_owner: str | None = None,
        lease_expires_at: float | None = None,
        next_run_after: float | None = None,
        error_category: str | None = None,
        error_message: str | None = None,
        now_epoch: float | None = None,
    ) -> Any:
        """Update fields on an existing durable ingestion job."""
        from app.services.ingestion_jobs import IngestionJobRecord

        ts = float(now_epoch if now_epoch is not None else _utc_now().timestamp())
        async with self._session_factory() as session:
            async with session.begin():
                row = await session.get(IngestionJobORM, job_id)
                if row is None:
                    raise ValueError(f"Unknown ingestion job: {job_id}")
                if status is not None:
                    row.status = status
                if attempt is not None:
                    row.attempt = int(attempt)
                if lease_owner is not None:
                    row.lease_owner = lease_owner
                if lease_expires_at is not None:
                    row.lease_expires_at = float(lease_expires_at)
                if next_run_after is not None:
                    row.next_run_after = float(next_run_after)
                if error_category is not None:
                    row.error_category = error_category
                if error_message is not None:
                    row.error_message = error_message
                row.updated_at_epoch = ts
                return self._to_ingestion_job_record(row, IngestionJobRecord)

    @staticmethod
    def _to_ingestion_job_record(row: IngestionJobORM, cls: type[Any]) -> Any:
        return cls(
            job_id=row.job_id,
            tenant_id=row.tenant_id,
            collection_id=row.collection_id,
            doc_id=row.doc_id,
            revision=row.revision,
            stage=row.stage,
            attempt=row.attempt,
            max_attempts=row.max_attempts,
            lease_owner=row.lease_owner,
            lease_expires_at=row.lease_expires_at,
            status=row.status,
            error_category=row.error_category,
            error_message=row.error_message,
            next_run_after=row.next_run_after,
            created_at_epoch=row.created_at_epoch,
            updated_at_epoch=row.updated_at_epoch,
        )

    @staticmethod
    def _to_execution_trace_read(row: ExecutionTraceORM) -> ExecutionTraceRead:
        return ExecutionTraceRead(
            trace_id=row.trace_id,
            message_id=row.message_id,
            session_id=row.session_id,
            collection_id=row.collection_id,
            question=row.question,
            inference_mode=row.inference_mode,
            attempts=json.loads(row.attempts_json),
            rewritten_queries=json.loads(row.rewritten_queries_json),
            reranker_candidates=json.loads(row.reranker_candidates_json),
            grader_verdict=row.grader_verdict,
            ttft_ms=row.ttft_ms,
            total_latency_ms=row.total_latency_ms,
            prompt_tokens=row.prompt_tokens,
            completion_tokens=row.completion_tokens,
            cache_hit_tokens=row.cache_hit_tokens,
            refusal_triggered=row.refusal_triggered,
            citation_count=row.citation_count,
            intent_route=row.intent_route,
            searched_collections=json.loads(row.searched_collections_json or "[]"),
            fallback_applied=bool(row.fallback_applied),
            created_at=row.created_at,
        )

    @staticmethod
    def _to_document_read(row: DocumentORM) -> DocumentRead:
        return DocumentRead(
            doc_id=row.doc_id,
            collection_id=row.collection_id,
            filename=row.filename,
            doc_type=row.doc_type,  # type: ignore[arg-type]
            language=row.language,  # type: ignore[arg-type]
            content_hash=row.content_hash,
            page_count=row.page_count,
            chunk_count=row.chunk_count,
            status=DocumentStatus(row.status),
            error_message=row.error_message,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    @staticmethod
    def _to_chat_message_read(row: ChatMessageORM) -> ChatMessageRead:
        return ChatMessageRead(
            message_id=row.message_id,
            session_id=row.session_id,
            role=row.role,  # type: ignore[arg-type]
            content=row.content,
            inference_mode=row.inference_mode,  # type: ignore[arg-type]
            citations=json.loads(row.citations_json),
            agent_trace=json.loads(row.agent_trace_json),
            cache_hit_tokens=row.cache_hit_tokens,
            latency_ms=row.latency_ms,
            response_provenance=getattr(row, "response_provenance", "legacy_unknown"),
            source_message_id=getattr(row, "source_message_id", None),
            segments=json.loads(getattr(row, "segments_json", "[]") or "[]"),
            created_at=row.created_at,
        )
