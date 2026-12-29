# PostgreSQL Portability Plan (`v3.4.0`)

> **Status:** Architecture and contract portability plan only. **A PostgreSQL database adapter is NOT shipped or live-tested in `v3.4.0`.** Production and reference demo deployments continue running async SQLite WAL (`aiosqlite`) plus embedded or server Qdrant. Claiming live PostgreSQL support requires dedicated PostgreSQL migration, concurrency, and restore verification against a real PostgreSQL instance.

## 1. Repository Protocol Boundaries Prepared in `v3.4.0`

`backend/app/repositories/protocols.py` isolates storage callers behind five narrow protocols:

- `MetadataRepositoryProtocol` (collections, documents, parent chunks, sessions, traces, clarifications, durable ingestion jobs)
- `LexicalSearchProtocol` (authorized workspace metadata and heading relevance probe)
- `VectorStoreProtocol` (Qdrant dense + sparse RRF hybrid retrieval)
- `JobQueueProtocol` (durable ingestion job queue shared by SQLite local worker and optional Redis worker)
- `GraphRepositoryProtocol` (optional read-only parameterized graph traversal)

Server-derived tenant, workspace, and collection authorization is centralized in `AccessContext` (`backend/app/core/access_context.py`).

## 2. SQLite to PostgreSQL Mapping Matrix

| Capability | Current SQLite (`v3.4.0`) | Target PostgreSQL Equivalent | Migration / Concurrency Notes |
| --- | --- | --- | --- |
| Async driver | `sqlite+aiosqlite` | `postgresql+asyncpg` | Replace SQLite `PRAGMA foreign_keys=ON` and `PRAGMA journal_mode=WAL` hooks with connection pool settings (`pool_size`, `max_overflow`, `pool_pre_ping`). |
| Schema migrations | Idempotent additive DDL + `schema_migrations` table in `init_schema()` | Alembic versioned migrations (`alembic upgrade head`) | Keep all v3.3.0 / v3.4.0 additive columns (`nullable chat_sessions.collection_id`, `response_provenance`, `segments_json`, `pending_clarifications`, `ingestion_jobs`) forward-compatible. |
| Unique constraints | `uq_collection_content_hash`, `uq_ingestion_job_idempotency` | Identical PostgreSQL `UNIQUE` constraints + `INSERT ... ON CONFLICT DO NOTHING/UPDATE` | Use `ON CONFLICT` for atomic idempotent enqueueing and deduplication under concurrent workers. |
| Lexical metadata search | SQLite `FTS5` virtual table (`workspace_docs_fts`) with SQL `LIKE` fallback | Generated `tsvector` column + `GIN` index (`to_tsvector('simple', ...)`) with `ILIKE` fallback | Use `'simple'` dictionary to preserve English, Bahasa Melayu, and technical acronyms (`OPR`, `RPO`, `RTO`) without English-only stemming distortion. |
| Multi-tenant row isolation | `visitor_id` + `tenant_id` / `collection_id` predicates enforced via `AccessContext` | Indexed `(tenant_id, collection_id)` composite B-trees + optional Row-Level Security (RLS) | Company deployments must establish authenticated org membership and ACLs before enabling shared multi-tenant tables. |
| Durable ingestion job claims | SQLite transaction selecting oldest ready `queued`/`retrying` row | `SELECT ... FROM ingestion_jobs WHERE status IN ('queued','retrying') AND next_run_after <= :now ORDER BY created_at_epoch ASC FOR UPDATE SKIP LOCKED LIMIT 1` | `SKIP LOCKED` eliminates contention across parallel worker replicas when Redis is not used. |
| Atomic quota & spend reservations | SQLite `BEGIN IMMEDIATE` transaction (or optional Redis `RedisDistributedQuotaStore`) | Advisory lock / `SERIALIZABLE` or atomic `UPDATE` ledger row per `(tenant_id, day_bucket)` (or authoritative Redis when `REDIS_ENABLED=true`) | Never double-count between PostgreSQL and Redis; pick exactly one authoritative quota ledger. |
| JSON columns | `TEXT` (`citations_json`, `segments_json`, `attempts_json`) | `JSONB` with GIN indexes where queried | Enables indexed filtering on `segments` or `searched_collections` without full table scans. |

## 3. Prerequisites Before Shipping a PostgreSQL Adapter

1. Stand up disposable PostgreSQL 16+ container in CI and local verification.
2. Verify Alembic fresh install, populated upgrade, repeated invocation, and rollback rehearsal.
3. Run the full `backend/tests` suite (including concurrent reservation boundary tests, `pending_clarifications` optimistic `turn_version` guards, and `DurableIngestionExecutor` crash/lease recovery) against `postgresql+asyncpg`.
4. Verify `pg_dump` / `pg_restore` backup integrity on an isolated copy before promoting any production cutover.
