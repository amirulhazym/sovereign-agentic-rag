# System architecture of Sovereign Agentic RAG

## Follow one request

Start with [conversation routing](../backend/app/agents/conversation_router.py). “Hi, who are you?” reaches Rara’s localized help. “Hi, what is the overtime rate?” keeps the policy question after the greeting. The latter follows the selected retrieval workflow. Inspect the terminal SSE event and citations together when diagnosing a refusal.

The evaluation process consumes recorded outputs or HTTP events. The returned source list describes the evidence surfaced to the reader. Only a separately recorded candidate list can establish retrieval recall. [Measurement boundaries](Benchmark-Notes.md)

> **Audience:** Engineers implementing, reviewing, auditing, or debugging any layer.
> **Vocabulary:** Canonical terms follow [GLOSSARY.md](../GLOSSARY.md). Product scope lives in [PRD.md](PRD.md).
> **Release scope.** The deployed production release is `v3.4.1` (`1a3c331`, tree `5c17b09a`, GHCR `sha256:c076917d...`). See [v3.4.1 verification and limitations](Release-v341.md). Optional Redis, Neo4j, and PostgreSQL adapters are disabled by default.

### Evidence and billing in v3.4.1

1. The turn registry binds each exposed alias to a collection, document, page and parent. Reordering candidates preserves the original binding. Both execution modes use the snapshot for citation resolution.
2. Fast RAG holds a sentence or Markdown line before emitting it. The Agentic runner checks its assembled answer before sending it. A rejected sentence can lose valid detail if claims cannot be separated. The guard discards oversized units above 4,096 characters.
3. Deterministic checks compare recognized values, units, local polarity and attribute associations. A unique verbatim sentence may appear as an unverified reference when an inline citation is absent. Provenance replay skips retrieved references and checks stored revisions when available.
4. The usage ledger tracks one logical turn. A Stop before provider dispatch can release unused generation spend while retaining classifier costs. An interrupted generation without a final usage receipt keeps a conservative reservation. Visible query counters and reserved spend are separate.

---

## 1. System Overview

```mermaid
flowchart TD
    subgraph UI["1. Next.js 15 App Router UI"]
        Chat["/chat<br/>Private local / Fast cloud | Fast RAG / Agentic Tools<br/>BYOK drawer | quota pill | Verified Source drawer"]
        Studio["/studio<br/>PIN Auth Gate -> Playground | Knowledge Base<br/>Evaluation Hub | Runtime Health"]
    end

    subgraph Edge["2. Security & Quota Edge (FastAPI)"]
        Sec["SecurityManager<br/>Studio HMAC Auth | Visitor Isolation (visitor_id)<br/>Public Read-Only KB | Outbound BYOK SSRF Guard | Secret Redaction"]
        Limiter["InMemoryIPRateLimiter<br/>Anti-Abuse (60/hr all traffic) + Owner-Funded Cloud Quota (10/hr, 25/day)<br/>Global Daily Caps ($0.70/day, 500 queries) | Local Ollama Exempt | BYOK Bypasses Cloud Quota"]
    end

    subgraph API["3. Core FastAPI Services (lifespan-wired, Depends-injected)"]
        ChatSvc["ChatService<br/>visitor-scoped session memory | trace persistence | SSE framing"]
        Fast["AgenticRAGWorkflow<br/>(LangGraph, max_retries=2)"]
        Tools["AgenticToolRunner<br/>(max_steps=5, 4 read-only tools)"]
        Registry["LLMProviderRegistry<br/>presets + per-request ephemeral BYOK adapter"]
        Ingest["DocumentIngestionService<br/>DocumentParserRegistry -> chunker -> FastEmbed"]
    end

    subgraph Store["4. Persistence"]
        SQLite[("SQLite WAL (aiosqlite)<br/>collections | documents | parent_chunks | tabular_datasets<br/>chat_sessions (visitor_id) | chat_messages | execution_traces | message_feedback")]
        Qdrant[("Qdrant<br/>named dense + sparse vectors<br/>RRF fusion | collection_id payload index")]
    end

    subgraph LLM["5. Inference Providers"]
        Local["LOCAL_ONPREM (Private local)<br/>Ollama /api/chat (think: false)"]
        Cloud["CLOUD_API (Fast cloud)<br/>OpenAI-compatible | Anthropic | Gemini"]
    end

    subgraph Eval["6. eval/ (Separate Process, HTTP Only)"]
        Runner["eval_harness.runner<br/>LLMAsAJudge | DecisionModelAsJudge | LocalNLIVerifier | ConfidenceCascade"]
    end

    Chat -->|"POST /api/v1/chat/stream"| Edge --> ChatSvc
    Studio -->|"/api/v1/studio/* (Bearer/Cookie)"| Sec --> SQLite
    ChatSvc -->|"rag_mode=fast"| Fast
    ChatSvc -->|"rag_mode=agentic"| Tools
    Fast <--> Qdrant
    Fast <--> SQLite
    Tools <--> Qdrant
    Tools <--> SQLite
    Fast <--> Registry
    Tools <--> Registry
    Registry --> Local
    Registry --> Cloud
    Chat -->|"POST /collections/{id}/documents (202 / 403 / 413)"| Sec --> Ingest
    Ingest --> SQLite
    Ingest --> Qdrant
    Runner -->|"HTTP SSE contract"| Edge
```

### 1.1 Request Lifecycle (`POST /api/v1/chat/stream`)

1. The router reads optional BYOK headers (`X-LLM-API-Key`, `X-LLM-Provider`, `X-LLM-Base-URL`, `X-LLM-Model`), builds the caller's live `RuntimeCapabilities` (`build_runtime_capabilities()`), and resolves the caller's signed `visitor_id` via `SecurityManager.resolve_visitor()` (`HttpOnly` cookie + `X-Visitor-Token`).
2. `extract_client_ip()` resolves the caller IP (ignoring spoofed `X-Forwarded-For` when `TRUST_PROXY_HEADERS=false`, or taking the right-most untrusted hop per `TRUSTED_PROXY_HOPS`). The `60/hr` per-IP anti-abuse check executes on EVERY request first and emits HTTP `429` with distinct code `ABUSE_RATE_LIMIT_EXCEEDED` (`byok_bypassable=false`, never suggesting BYOK).
3. `ChatService.prepare_turn()` verifies `session_id` ownership against `visitor_id` (`403 SESSION_ACCESS_DENIED` on cross-visitor reuse), isolates explicit `Collection A -> Collection B` switches into a fresh session, loads prior grounded context (strictly requiring `citations` so greeting turns never supply fake evidence), and runs the shared deterministic `decide_conversation_action()` (`conversation_router.py`) BEFORE any embedding, Qdrant search, reranker, or LLM call.
4. For deterministic zero-LLM turns (`social`, `identity`, `product_help`, `workspace_metadata`, `clarify`, `out_of_scope`), `ChatService` skips provider checks, auto-collection embeddings, vector search, and paid cloud quota/spend reservation (`RATE_LIMIT_EXEMPT_DETERMINISTIC_REPLIES=true`), streaming localized replies grounded strictly in live `RuntimeCapabilities` and authorized SQLite metadata with zero fake search steps (works even with zero collections).
5. For evidence-requiring turns (`retrieve`, `followup`, `explain_previous`, `retry_previous`, `mixed`), the router atomically enforces the per-IP `10/hr, 25/day` owner-funded cloud quota and SQLite-persisted global daily safeguards (`$0.70/day`, `500` hosted queries/day) with `skip_abuse_check=True` (avoiding double-counting abuse events), exempting BYOK and local Ollama modes. Follow-ups and translations under `auto` scope stick to the prior grounded collection.
6. `ChatService.stream_events()` runs `AgenticRAGWorkflow` (`rag_mode=fast`, with safe whole-word acronym expansion in `retrieval_query.py` and conditional `< tau_high` reranker recovery) or `AgenticToolRunner` (`rag_mode=agentic`, sharing the same acronym expansion and prior-parent preservation for translations), checks `is_disconnected()`, redacts secrets in error frames, persists messages/traces, records hosted spend, and emits `done` with optional `conversation_action` and `refusal_reason` fields (ignored safely by older clients).

---

## 2. Authorization & Security Boundaries (`R2` Hardening)

```mermaid
flowchart LR
    Anon["Anonymous Public Visitor"] -->|"GET /collections, /documents, /providers/presets"| ReadOK["200 OK (Public Read)"]
    Anon -->|"POST /chat/stream"| VisitorScope["Signed visitor_id Cookie + X-Visitor-Token<br/>Scoped /sessions, /messages, /feedback"]
    Anon -->|"POST /collections, /seed, /documents, DELETE, /chunks"| KBGuard{"PUBLIC_DEMO_MODE &<br/>PUBLIC_DEMO_READONLY_KB?"}
    KBGuard -->|"true"| Deny403["403 FORBIDDEN_OPERATION"]
    KBGuard -->|"false (local dev)"| AllowLocal["Allowed"]
    Anon -->|"GET /studio/* without token"| Deny401["401 STUDIO_AUTH_REQUIRED"]

    Admin["Studio Admin"] -->|"POST /studio/verify-pin (constant-time compare)"| Mint["HMAC-SHA256 Token<br/>HttpOnly Cookie + auth_token Bearer"]
    Mint -->|"GET /studio/* & KB writes"| AdminOK["200 / 201 / 202 Authorized"]

    BYOK["BYOK Custom Base URL"] --> SSRF{"validate_outbound_provider_url()<br/>(when PUBLIC_DEMO_MODE=true)"}
    SSRF -->|"Non-HTTPS / Ollama / Literal IP / Unlisted Host / Private DNS"| DenySSRF["403 SSRF_URL_BLOCKED"]
    SSRF -->|"Approved HTTPS Public Host"| Ephemeral["Ephemeral httpx.AsyncClient<br/>Closed in finally; zero persistence"]
```

- **Studio Authentication (`backend/app/core/security.py`):** Uses constant-time `hmac.compare_digest` for PIN verification and stdlib RFC 2104 HMAC-SHA256 timed tokens (`STUDIO_TOKEN_TTL_SECONDS`, default 8h). When `PUBLIC_DEMO_MODE=true` and `STUDIO_DEV_PIN` is empty, Studio fails closed (`401`). When `PUBLIC_DEMO_MODE=false` and `STUDIO_DEV_PIN` is empty, local dev retains 1-click access.
- **Frontend Auth Gating (`frontend/src/components/StudioApp.tsx`):** `StudioApp` checks `POST /api/v1/studio/verify-pin` first and fires ZERO protected `/api/v1/studio/*` requests or polling intervals until authorized. Studio Bearer tokens live strictly in JS module memory (`api-client.ts`).
- **Visitor Session Isolation:** Every `chat_sessions` and `execution_traces` row stores `visitor_id`. All session list/read/rename/delete, message history, and feedback routes scope queries to the caller's signed `visitor_id`.
- **Upload Size Cap & Secret Redaction:** Uploads exceeding `MAX_UPLOAD_BYTES` (default 15 MB) return `413 PAYLOAD_TOO_LARGE`. Error envelopes (`exceptions.py`) and SSE error frames apply `redact_sensitive_text()` to scrub Bearer tokens, `sk-*`, `AIza*`, and key-value secrets.

---

## 2.2 `v3.4.0` semantic routing, discovery, Public Studio & deployment seams

- **Monotonic Stage Spans & Atomic Preflight (`Step 1`–`Step 2`):** `StageSpan` and `TelemetryRecorder` (`backend/app/schemas/telemetry.py`) record non-overlapping monotonic timings (`compute_non_overlapping_wall_ms`), single terminal SSE guarantees, and `asyncio.shield` disconnect settlement. `prepare_preflight()` separates pure auth/SSRF/deterministic checks from metered `TurnUsageLedger` reservations (`areserve_stage_spend`) with one logical `usage_id` per turn and zero `zero_deterministic` bypass for paid semantic classifier calls.
- **Provider-Neutral Semantic Interpreter & Clarification Continuity (`Step 3`–`Step 4`):** `SemanticIntentInterpreter` (`backend/app/agents/routing/semantic_interpreter.py`) supports `deterministic`, `hybrid` (default), and `semantic_first` modes with strict `extra="forbid"` schemas, untrusted user-role XML delimiting, zero tools, and strict `LOCAL_ONPREM` isolation. Persistent `pending_clarifications` (`clarification_state.py`) plus the reviewed acronym glossary (`OPR`, `BNM`, `SBR`) advance repeated clarification turns cleanly and separate live external limits from dated document lookups. Provenance (`T15`) resolves across brief thank-you turns while refusing stale citations after refusals or deleted documents.
- **Dynamic Workspace Discovery & Role-Aware Public Studio (`Step 5`–`Step 6`):** `GET /api/v1/workspace/discovery` (`backend/app/services/discovery.py`) builds revision-hashed beginner and technical examples strictly from authorized `READY` documents (zero LLM calls on page load). `/api/v1/studio/public/*` (`backend/app/services/studio_projection.py`) serves read-only documents, snippets, published evaluation summaries, and visitor-owned sanitized traces without exposing Admin PIN routes, raw prompts, secrets, or hidden reasoning.
- **Fair Multi-Collection Retrieval & Honest Traces (`Step 7`):** `AgenticToolBox._hybrid_search` interleaves hits round-robin across collections before the 20-parent cap, reuses a single dense+sparse embedding across collections, memoizes identical authorized queries per request, runs a conditional 2nd rerank pass only below `tau_high`, and flags per-collection timeouts (`search_incomplete`). `buildCollapsedTraceSummary()` (`frontend/src/lib/turn-outcome.ts`) renders `"Fallback applied"` strictly when `fallbackApplied === true`.
- **Deployment Portability & Optional Profiles (`Step 8`–`Step 10`):** `AccessContext` (`backend/app/core/access_context.py`), `backend/app/repositories/protocols.py`, and `DurableIngestionExecutor` (`ingestion_jobs` SQLite table) isolate storage contracts and prevent stale jobs from resurrecting deleted documents. Optional `RedisJobQueue` + fail-closed `RedisDistributedQuotaStore` (`REDIS_ENABLED=false`) and parameterized `Neo4jGraphRepository` with [independent extraction switch](Release-v340.md) + `GraphAugmentationService` (`GRAPH_RAG_ENABLED=false`) remain disabled by default; see [Deployment-PostgreSQL-Plan.md](Deployment-PostgreSQL-Plan.md) for PostgreSQL portability contracts.

## 2.1 `v3.3.0` conversation and evidence flow

Check `/health`, `/ready` and `/api/v1/capabilities` to distinguish running and source versions.

- Both modes resolve introductions like “hai. introduce sikit pasal kau” locally. A short introduction needs no paid request or document search. A separate policy question can still reach retrieval.
- The displayed transcript preserves original wording. Inference uses supported clauses and removes scope refusals before history compression. Only the relevant question should reach a later tool call.
- A mixed answer can include an uncited `partial_refusal` alongside a cited claim or an `insufficient_evidence` segment. A `budget_exhausted` segment means generation stopped. A search with no verified results requires a completed evidence search.
- Agentic input estimates include tool definitions and continuation data. Estimates can differ from provider counts. When prompt or completion usage is missing, the ledger retains that component’s reservation. Observed overruns stop further attempts.

- **Modular Pre-Retrieval Routing (`backend/app/agents/routing/`):** Splits language/script safety (`language.py`), full-utterance social matching before greeting-wrapper stripping (`social.py`), task-aware out-of-scope screening with exact EN/BM deterministic refusal templates and indirect bypass guards (`scope.py`), and validated `ConversationPolicyDecision` enforcement (`decision_contract.py`). Quote-aware bounded clause decomposition separates mixed-scope turns in either order (EN/BM/rojak) while keeping shared noun phrases (e.g., `RPO and RTO`) intact. There is no unrestricted `direct_general` route.
- **Single Execution Authority & Untrusted-History Isolation:** Execution route (`fast` vs `agentic`), bound tool allowlist, billing reservation, and telemetry all read from one backend `ConversationPolicyDecision` (`use_agentic = inference_requirement == "agentic_tools" and bool(allowed_tools)`). Prior conversation turns stay strictly inside lower-privilege `role="user"` `<untrusted_conversation_history>` data blocks with closing-tag sanitization; `role="system"` remains exclusively server-controlled. Prior mixed turns are filtered before inference so excluded out-of-scope text is not reintroduced via history compression.
- **Cumulative Token Budget Ledger (`backend/app/agents/token_budget.py`):** Computes conservative serialized input bounds (messages + tool schemas + framing + safety margin) BEFORE every Agentic Tools provider attempt including forced final synthesis. Never coerces negative allowance to `1`, retains conservative reservations for missing or partial usage components, counts cached input toward total token volume, halts on overrun, fails closed if output cap is unsupported, and labels empty final text after evidence collection as `execution_budget_exhausted` (never `no_evidence`).
- **Decoupled Sessions, Provenance & Lazy Hydration:** `chat_sessions.collection_id` is nullable (`ON DELETE SET NULL`) so empty-KB threads persist cleanly and deleting a collection preserves unrelated conversation history. `chat_messages` persists `response_provenance` (default `'legacy_unknown'` for pre-v3.3.0 rows), `source_message_id`, and `segments_json` (9 typed `ResponseSegment` variants: `social_text`, `verified_claim`, `retrieved_reference`, `product_metadata`, `grounded_transform`, `partial_refusal`, `insufficient_evidence`, `budget_exhausted`, `technical_error`). Provenance lookups target the immediately preceding assistant message first, follow `source_message_id` for grounded transforms, refuse stale citations after social/refusal turns, and re-verify `DocumentStatus.READY` authorization at response time. `ChatService` skips `ParentChunk` hydration before intent classification.
- **SQLite FTS5 Authorized Workspace Probe (`backend/app/repositories/fts_index.py`):** Maintains a lightweight metadata/headings index (`workspace_docs_fts`) synced on ingest, delete, and collection delete with `allowed_collection_ids` scoping, safe parameterized query sanitization, startup auto-backfill inside `init_schema()`, and automatic SQL `LIKE` fallback when FTS5 is unavailable.
- **Adaptive Reasoning & Output Token Budgets (`backend/app/providers/reasoning_policy.py`):** Application-level policies (`FAST_RAG_REASONING_MODE=auto`, `AGENTIC_REASONING_MODE=auto`, max effort `high`) translate per provider without leaking DeepSeek fields to generic OpenAI-compatible hosts. Adapters emit actual applied `effective_reasoning_mode`, `effective_reasoning_effort`, `reasoning_downgrade_reason`, and `usage_reported` per call on `StreamChunk(is_final=True)`. DeepSeek thinking-enabled tool calls preserve transient `reasoning_content` across active tool chains only (never persisted or exposed).
- **Projected Spend Reservations & Stage Telemetry:** `sqlite_repo.atomic_consume_rate_limit()` checks `current_spend + reserve_cost_usd > global_daily_spend_cap_usd` atomically inside one SQLite transaction. Billing is decoupled from `needs_evidence` via `policy.billing_responsibility`. SSE `done` events include optional `StageTelemetry` (`null` when unmeasurable) and `ResponseSegment` arrays preserving citation boundaries across mixed requests. BYOK outbound URL validation runs fail-closed (`403`) at the start of `ChatService.prepare_turn()` regardless of conversation intent.

---

## 3. Repository Layout

```text
sovereign-agentic-rag/
├── AGENTS.md                     # Engineering & security invariants, TDD loop, verification commands
├── GLOSSARY.md                   # Canonical vocabulary
├── README.md                     # Overview, v3.2 screenshots, benchmarks, quickstart
├── Dockerfile.altare             # Active Altare Free Singapore image (port 8000, /data volume, single worker)
├── Dockerfile.hf                 # Optional HF PRO / remote Qdrant image (port 7860, non-root user)
├── docker-compose.yml            # frontend, backend, qdrant, optional ollama profile
├── .env.example                  # Local development environment template (zero secrets)
├── .env.production.example       # Hardened public-demo deployment template (zero secrets)
├── data/
│   ├── seed_collections/         # Two demo collections (it_infra_sops, malaysian_enterprise_policy)
│   └── real_kb_manifest.json     # 21 curated real public documents (download-on-demand)
├── scripts/curate_real_kb.py     # Downloads, checksum-verifies, and optionally seeds the manifest
├── docs/                         # PRD, Architecture, Design-System, Eval-Subproject, Deployment-Zero-Cost
├── backend/
│   ├── app/
│   │   ├── main.py               # create_app(): lifespan wiring, CORS expose_headers, request-id
│   │   ├── core/                 # config.py, security.py, dependencies.py, exceptions.py, rate_limiter.py
│   │   ├── schemas/              # Pydantic v2 contracts (chat, workspace, errors)
│   │   ├── repositories/         # sqlite_repo.py, qdrant_repo.py (+ InMemoryVectorRepository)
│   │   ├── providers/            # base, registry, local_onprem, cloud_deepseek, openai_compatible,
│   │   │                         #   anthropic_adapter, gemini_adapter, embeddings, prompts
│   │   ├── services/             # chat_service, ingestion, chunking, seeder, parsers/
│   │   ├── agents/               # conversation_router, retrieval_query, graph, nodes, state, validators, agentic_runner, tools
│   │   └── api/v1/routers/       # health, capabilities, providers, collections, documents, chat, studio
│   └── tests/                    # Backend unit, integration and regression tests
├── frontend/                     # Next.js 15 App Router, strict TypeScript, Vitest (44 tests across 13 files)
└── eval/
    ├── eval_harness/             # Standalone Python package (pyproject.toml, rag-eval CLI, zero backend imports)
    │   ├── schemas.py | target_adapter.py | metrics.py | runner.py | v322_suite.py
    │   └── judges/               # base, openrouter_decisions_client, llm_as_judge, decision_model_judge,
    │                             #   local_nli_verifier, cascade_judge, deepseek_llm_judge, typesafe_jev_judge
    ├── datasets/                 # golden_dataset.jsonl (36), golden_dataset_v32_multiformat.jsonl (18),
    │                             #   v322_conversation_scenarios.jsonl (300), v322_control_fixtures.jsonl (12)
    ├── examples/                 # Domain-neutral standalone smoke fixtures
    ├── reports/                  # Historical v3.1 benchmark Markdown/JSON and recorded traces
    └── tests/                    # 53 tests (OpenRouter Decisions v1, metric integrity, L1-L6, isolation, 300-scenario validation)
```

---

## 4. Seams and Adapters

| `Seam` | `Interface` | `Adapter` Implementations |
| :--- | :--- | :--- |
| **`LLMProvider`** | `generate_structured(messages, schema)`, `stream_answer(messages, ...)`, `ping()` | `LocalOnPremLLMAdapter` (Ollama), `CloudDeepSeekLLMAdapter`, `OpenAICompatibleLLMAdapter`, `AnthropicLLMAdapter`, `GeminiLLMAdapter`, `FakeLLMProvider` |
| **`LLMProviderRegistry`** | `list_presets()`, `resolve_override_config(BYOKProviderOverride)`, `build_ephemeral_adapter(config)` | Server defaults (`LOCAL_ONPREM` / `CLOUD_API`) + ephemeral per-request BYOK adapter & `httpx.AsyncClient` |
| **`EmbeddingProvider` / `RerankerProvider`** | `embed_dense`, `embed_sparse` / `rerank` | `FastEmbedProvider`, `ONNXRerankerProvider`, `FakeEmbeddingProvider`, `FakeRerankerProvider` |
| **`VectorRepository`** | `upsert_chunks`, `hybrid_search`, `delete_document` | `QdrantHybridRepository`, `InMemoryVectorRepository` |
| **`DocumentParser`** | `parse(file_bytes, filename) -> ParsedDocumentResult` | `DoclingRapidOCRParser` (active); `paddleocr_vl` and `cloud_vision` listed as optional seams |
| **`RAGTargetAdapter`** (`eval/`) | `evaluate_sample(sample) -> RAGOutput` | `HTTPTargetAdapter`, `RecordedTraceTargetAdapter` |
| **`BaseJudgeEvaluator`** (`eval/`) | `evaluate(sample, output) -> JudgeVerdict` | `LLMAsAJudge`, `DecisionModelAsJudge`, `LocalNLIVerifier`, `ConfidenceCascadeEvaluator` |

**Zero Import-Time Side Effects:** `create_app()` constructs only the FastAPI instance. SQLite, Qdrant, ONNX sessions, `SecurityManager`, and `httpx` clients initialize inside `lifespan` on `app.state` and inject via `Depends(...)`.

---

## 5. Ingestion Pipeline (`R2`)

```mermaid
flowchart LR
    Upload["POST /collections/{id}/documents"] --> AuthCap{"KB Write Auth &<br/>Size <= MAX_UPLOAD_BYTES?"}
    AuthCap -->|"Denied / Oversized"| Err4xx["403 Forbidden / 413 Payload Too Large"]
    AuthCap -->|"Allowed"| Dedup{"sha256 seen in<br/>this collection?"}
    Dedup -->|"yes, READY"| Existing["return existing record (200)"]
    Dedup -->|"no"| Accept["create PENDING record -> 202 Accepted"]
    Accept --> BG["BackgroundTasks -> asyncio.to_thread"]
    BG --> Parse["DoclingRapidOCRParser.parse()"]
    Parse --> Chunk["HierarchicalChunker<br/>ParentChunk + ChildChunk + Breadcrumb"]
    Parse --> Tab["ParsedTable (xlsx, csv)"]
    Chunk --> Embed["FastEmbed ONNX<br/>dense bge-m3 + sparse bm25"]
    Embed --> Qdr[("Qdrant upsert ChildChunks")]
    Chunk --> Sql[("SQLite parent_chunks")]
    Tab --> Sql2[("SQLite tabular_datasets")]
    Qdr --> Ready["status READY (or FAILED + error_message)"]
```

- **Supported types:** `.pdf`, `.md`, `.txt`, `.docx`, `.xlsx`, `.csv`, `.png`, `.jpg` (HTTP `415` otherwise). Public Google Docs/Sheets share links rewrite to `export?format=docx` / `export?format=xlsx`.
- **Parser stack:** Uses IBM Docling + `RapidOcrOptions` when `backend/requirements-ocr.txt` is installed; default `backend/requirements.txt` uses PyMuPDF4LLM, `python-docx`, `openpyxl`, and RapidOCR ONNX so containers stay lightweight inside 16 GB RAM.
- **Chunking & Tabular Storage:** `ParentChunk` up to `1,350` tokens; `ChildChunk` `350` tokens (`50`-token overlap) prefixed with `Breadcrumb`. Spreadsheets persist in SQLite `tabular_datasets` for exact Python aggregations (`sum`, `avg`, `min`, `max`, `count`, `rows`, `group_by`, equality filters).

---

## 6. Data Stores

### 6.1 SQLite (`aiosqlite` + SQLAlchemy 2.0 async)

```mermaid
erDiagram
    collections ||--o{ documents : contains
    collections ||--o{ chat_sessions : scopes
    documents ||--o{ parent_chunks : "ON DELETE CASCADE"
    documents ||--o{ tabular_datasets : "ON DELETE CASCADE"
    chat_sessions ||--o{ chat_messages : has
    chat_messages ||--o| message_feedback : "rating (unique per message)"
    chat_messages ||--o| execution_traces : "trace per answer"

    collections { string id PK }
    documents { string doc_id PK
                string collection_id FK
                string doc_type
                string content_hash "UNIQUE with collection_id"
                string status "PENDING INDEXING READY FAILED" }
    parent_chunks { string parent_id PK
                    int page_number
                    string breadcrumb
                    int token_count }
    tabular_datasets { string table_id PK
                       string table_name
                       text columns_json
                       text rows_json
                       int row_count }
    chat_sessions { string session_id PK
                    string collection_id FK
                    string visitor_id "indexed per-visitor owner"
                    string title }
    execution_traces { string trace_id PK
                       string visitor_id
                       text attempts_json
                       text reranker_candidates_json
                       int ttft_ms
                       int cache_hit_tokens
                       bool fallback_applied }
```

`init_schema()` creates missing tables and runs idempotent `PRAGMA table_info` column migrations (including `visitor_id` on existing databases) at startup.

### 6.2 Qdrant (`sovereign_rag_chunks`)

- **Connection:** Embedded disk storage via `QDRANT_LOCAL_PATH` (default `/data/qdrant` on Altare Free Singapore) or external `QDRANT_URL` (plus optional `QDRANT_API_KEY` for Qdrant Cloud HTTPS clusters).
- **Vectors:** Named `dense` (`BAAI/bge-m3`, `1024`-dim, cosine; quantized `Xenova/bge-m3` ONNX `0.54 GB` on FastEmbed `0.9+`) and `sparse` (`Qdrant/bm25`, IDF modifier), reranked with `BAAI/bge-reranker-v2-m3-int8` (`0.57 GB`).
- **Payload Indexes:** Keyword indexes for `collection_id`, `doc_id`, `parent_id`, `language`, `doc_type`; integer index for `page_number`.
- **Hybrid RRF Fusion:** Single `query_points` call with two `Prefetch` branches (`dense` + `sparse`, both filtered by `collection_id`) fused server-side via Reciprocal Rank Fusion:

$$\mathrm{RRF}(d) = \sum_{r \in \{\text{dense},\,\text{sparse}\}} \frac{1}{k + \mathrm{rank}_r(d)}$$

---

## 7. Level 2 `Fast RAG` & Level 3 `Agentic Tools`

### 7.1 Level 2: `Fast RAG` (Bounded LangGraph, `max_retries=2`)

```mermaid
stateDiagram-v2
    [*] --> QueryRouter
    QueryRouter --> GroundedGenerator: direct | explain_previous
    QueryRouter --> QueryRewriter: followup_lookup
    QueryRouter --> HybridRetriever: single_collection | multi_doc_compare (attempt 0 fast path)
    QueryRewriter --> HybridRetriever
    HybridRetriever --> CrossEncoderReranker
    CrossEncoderReranker --> RelevanceGrader
    RelevanceGrader --> GroundedGenerator: top score >= tau_high or LLM approved
    RelevanceGrader --> QueryRewriter: insufficient and retry_count < 2
    RelevanceGrader --> HybridRetriever: auto-scope fallback to next collection
    RelevanceGrader --> GracefulRefusal: retries exhausted
    GroundedGenerator --> [*]
    GracefulRefusal --> [*]
```

### 7.2 Level 3: `Agentic Tools` (`max_steps=5`)

```mermaid
sequenceDiagram
    participant UI as /chat or /studio
    participant CS as ChatService
    participant R as AgenticToolRunner
    participant L as LLMProvider
    participant T as AgenticToolBox
    UI->>CS: POST /chat/stream (rag_mode=agentic)
    CS->>R: astream_run(question, allowed_collection_ids)
    R-->>UI: node_status AgentPlanner (max_steps, scope)
    loop step 1..max_steps (hard cap 5)
        R->>L: stream_answer(messages, tools=4 read-only definitions)
        L-->>R: aggregated ToolCallChunk[] (index-reconstructed once in adapter) or final answer
        R->>R: append structured assistant tool_calls (no text substitute; transient reasoning only if enabled)
        R->>T: execute(name, validated JSON args) after allowlist check
        T-->>R: JSON result with source_alias [S1], [S2], ... (or protocol-safe error)
        R->>R: append matching role=tool message (identical tool_call_id)
        R-->>UI: node_status Tool:<name>
    end
    R-->>UI: token (final answer), citations, done
```

**`v3.2.3` Agentic Tool Protocol & Diagnostics:**
- `ChatMessage` supports structured `tool_calls: list[ToolCallChunk] | None` and transient `reasoning_content` (`repr=False`, never emitted to SSE/UI/SQLite/logs).
- `ToolCallStreamAccumulator` reconstructs fragmented and interleaved `delta.tool_calls` once inside `OpenAICompatibleLLMAdapter`, failing closed on missing IDs/names, duplicate/conflicting IDs, or truncated/interrupted streams.
- `validate_tool_message_sequence()` verifies zero orphan `role="tool"` entries and balanced call/result IDs before every outbound request.
- Official DeepSeek targets (`provider_id == "deepseek"` or `api.deepseek.com`) send `thinking: {"type": "disabled"}` on tool turns by default (`deepseek_thinking="auto"`). Unrelated OpenAI-compatible BYOK endpoints never receive `thinking` or `reasoning_content`.
- Non-2xx provider responses capture bounded (`<=1024B`), redacted error metadata without retrying deterministic `400` responses.

---

## 8. API & SSE Contract Summary

| Method & Path | Purpose | Auth / Policy |
| :--- | :--- | :--- |
| `GET /health`, `GET /ready` | Liveness and readiness probes (`version: 3.2.3`) | Public |
| `GET /api/v1/capabilities` | Safe live runtime permissions, modes, & accessible collections (zero secrets) | Public (reflects Studio auth when signed in) |
| `GET /api/v1/collections`, `GET /api/v1/collections/{id}/documents` | List collections & documents | Public |
| `POST /api/v1/collections`, `POST /api/v1/collections/seed` | Create collection; idempotent demo seed | `require_kb_write_auth` (`403` in public read-only demo) |
| `POST /api/v1/collections/{id}/documents`, `DELETE .../documents/{doc_id}` | Upload (multi-format, `413` cap, SHA-256 dedup) & delete | `require_kb_write_auth` |
| `GET /api/v1/documents/{doc_id}/status` | Poll ingestion lifecycle | Public |
| `GET /api/v1/documents/{doc_id}/chunks` | Inspect full parent/child chunk splits | `require_kb_write_auth` |
| `POST /api/v1/chat/stream` | Stream `Fast RAG` or `Agentic Tools` via SSE | Per-IP rate limit (BYOK bypass), SSRF guard, `visitor_id` scoping |
| `GET /api/v1/sessions`, `PATCH`/`DELETE /api/v1/sessions/{id}`, `GET .../messages`, `POST /api/v1/messages/{id}/feedback` | Conversation history & feedback | Scoped strictly to caller `visitor_id` |
| `GET /api/v1/providers/presets`, `GET .../quota`, `POST .../test` | Presets, quota inspection, BYOK ping | `/test` rate-limited + SSRF guarded |
| `POST /api/v1/studio/verify-pin` | Verify Studio PIN & mint HMAC cookie + Bearer token | Public (constant-time compare) |
| `GET /api/v1/studio/{traces,traces/{id},feedback,eval/reports,health}` | Developer Studio observability routes | `require_studio_auth` (`401` if unauthorized) |

All non-streaming errors use `{"error": {"code", "message", "detail", "request_id"}}` with automatic secret redaction and `X-Request-ID` header. SSE frames emit typed `node_status`, `token`, `citations`, `done`, and `error` events matching `frontend/src/types/api.ts`.

## 9. Diagnose a failed answer

Use the [three architecture maps](diagrams/README.md) alongside the trace. Keep collection scope and sample ID fixed across comparisons.

| Observation | First check | Avoid conflating |
| --- | --- | --- |
| “Hi” changes the answer | Compare the normalized question and conversation action before search | Intent error and retrieval error |
| Correct file, wrong paragraph | Inspect ranked child hits, parent IDs and the page breadcrumb | File presence and page match |
| Passage found but no answer | Compare raw and expanded reranker scores and the refusal reason | Confidence rejection and absent documents |
| Numbers reversed | Compare the original line, units and inequality with the final answer | Valid source key and factual support |
| High p95 | Count repeated query and parent pairs within a turn before changing retry limits | Cold model load and repeat work |
| Citations disappear on reload | Compare terminal events, persisted history and the UI restoration path | Transport loss and missing retrieval |
