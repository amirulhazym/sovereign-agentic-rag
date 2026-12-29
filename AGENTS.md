# Agent Instructions (`sovereign-agentic-rag`)

## Release evidence

Keep the serving revision, evaluator revision and deployed image digest separate. Preserve historical reports. For new comparisons include the fixture count, repetitions, raw versus policy decisions, evidence provenance and reported versus estimated costs. Validate the [offline example](eval/README.md) before running paid evaluations. Never commit API keys, personal traces or unredacted request logs.

Authoritative engineering guide for AI coding agents working in this repository.

## 1. Context Pointers (Read Before Acting)

- **Vocabulary:** Read [GLOSSARY.md](GLOSSARY.md) whenever naming or modifying domain entities, seams, or adapters; enforce exact canonical terms (`Collection`, `ParentChunk`, `ChildChunk`, `Breadcrumb`, `CitationKey`, `InferenceMode`, `ConversationDecision`, `SemanticIntentInterpreter`, `PendingClarification`, `AccessContext`, `RuntimeCapabilities`, `GracefulRefusal`, `JudgeVerdict`).
- **Product Scope & User Stories:** Read [docs/PRD.md](docs/PRD.md) before adding endpoints, features, or UI workflows.
- **Backend, Qdrant, LangGraph, Security & SSE Contracts:** Read [docs/Architecture.md](docs/Architecture.md) before modifying `backend/` modules, SQLite tables, Qdrant schemas, security middleware, prompt prefix ordering, or SSE events.
- **Frontend UI & Tokens:** Read [docs/Design-System.md](docs/Design-System.md) before building or editing `frontend/` components.
- **Evaluation Pipeline (`eval/`):** Read [docs/Eval-Subproject.md](docs/Eval-Subproject.md) before modifying `eval/` judges, dataset schemas, or benchmark reports. (Note: the Python package folder remains `eval/eval_harness/` for import stability, while all prose, docs, and CI labels use **evaluation pipeline** or **evaluation suite**.)
- **Zero-Cost Public Deployment:** Read [docs/Deployment-Altare.md](docs/Deployment-Altare.md), [docs/Deployment-Zero-Cost.md](docs/Deployment-Zero-Cost.md), and [docs/Deployment-PostgreSQL-Plan.md](docs/Deployment-PostgreSQL-Plan.md) before modifying `Dockerfile.altare`, `Dockerfile.hf`, `frontend/vercel.json`, `docker-compose.yml`, `.env.altare.example`, or `.env.production.example`.

---

## 2. Architectural & Security Invariants

1. **Zero Import-Time Side Effects:** Never instantiate ML models, Ollama/cloud LLM clients, or Qdrant/SQLite connections at Python module import time. Wire resources inside FastAPI `lifespan` and inject via `Depends()`.
2. **Strict Package Decoupling (`eval/` vs `backend/`):** `eval/` communicates with `backend/` exclusively via `RAGTargetAdapter` over HTTP (or recorded JSONL outputs). Keep verifier weights inside `eval/` so they never enter `backend/` RAM.
3. **16 GB RAM Protection (`LOCAL_ONPREM`):** Use FastEmbed (`ONNX`) rather than PyTorch `sentence-transformers` inside `backend/`. Default `LOCAL_LLM_MODEL` to `hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M` (`2.78 GB`), with `hf.co/empero-ai/Qwen3.8-9B-Distill-GGUF:Q4_K_M` (`5.78 GB`) supported as a high-precision option.
4. **Fast Control Nodes & Cache-Friendly Generation:**
   - Run the shared deterministic `decide_conversation_action()` (`backend/app/agents/conversation_router.py`, backed by `backend/app/agents/routing/{language,social,scope,decision_contract}.py`) before embeddings, vector search, reranking, or LLM calls in BOTH `Fast RAG` and `Agentic Tools`. Evaluate full utterances before stripping greeting wrappers, enforce task-aware out-of-scope refusals with exact EN/BM templates (zero `direct_general` route), serve live runtime facts from `GET /api/v1/capabilities`, and keep `QueryRouter` deterministic Python (zero LLM call).
   - Apply application-level adaptive reasoning (`FAST_RAG_REASONING_MODE=auto`, `AGENTIC_REASONING_MODE=auto`, max effort `high`) strictly per provider (`reasoning_policy.py`), keeping DeepSeek `reasoning_content` transient only (never persisted or exposed in SSE/UI/SQLite/logs).
   - Keep historical user and assistant turns strictly inside lower-privilege `role="user"` `<untrusted_conversation_history>` data blocks with closing-tag sanitization; `role="system"` remains exclusively server-controlled. Filter prior mixed-scope turns before inference so excluded clauses are not reintroduced via compressed history.
   - Enforce cumulative input-aware `TokenBudgetLedger` preflight checks (`backend/app/agents/token_budget.py`) before every Agentic Tools provider call including forced final synthesis, retaining conservative reservations for missing or partial usage components.
   - Enforce projected spend reservations (`current_spend + reserve_cost_usd <= cap`), nullable `chat_sessions.collection_id` (`ON DELETE SET NULL`), `response_provenance`, `source_message_id`, and `segments_json` (9 `ResponseSegment` variants). Use `resolveTurnOutcome()` (`frontend/src/lib/turn-outcome.ts`) across live SSE, final events, and reloaded history.
   - Split pure `prepare_preflight()` from metered cost-bearing execution (`TurnUsageLedger` + atomic `areserve_stage_spend`), enforcing one logical `usage_id` per turn and never granting `zero_deterministic` exemptions to paid semantic classifier calls (`backend/app/agents/routing/semantic_interpreter.py`, `SEMANTIC_ROUTING_MODE=hybrid`).
   - Persist bounded clarification state in `pending_clarifications` (`backend/app/agents/routing/clarification_state.py`), derive dynamic workspace discovery from authorized `READY` documents (`GET /api/v1/workspace/discovery`), expose visitor-safe Public Studio reads strictly under `/api/v1/studio/public/*` (`studio_projection.py`) while keeping admin `/api/v1/studio/*` PIN-gated, and enforce server-derived `AccessContext` (`backend/app/core/access_context.py`) plus durable SQLite `ingestion_jobs` (`backend/app/services/ingestion_jobs.py`). Keep optional Redis (`REDIS_ENABLED=false`) and Neo4j GraphRAG (`GRAPH_RAG_ENABLED=false`) disabled by default.
   - Expand domain acronyms safely (`backend/app/agents/retrieval_query.py`) for hybrid search and reranker recovery when raw query scores fall below `tau_high`, keeping default `0.25`/`0.65` gates and explicit collection scope strictly intact.
   - Strip `<think>...</think>` spans on `empero-ai/Qwen3.8-*-Distill-GGUF` outputs and enforce `temperature=0.0` + `"think": false` / JSON mode on `QueryRewriter` and `RelevanceGrader`.
   - Order `GroundedGenerator` messages strictly static-to-dynamic (Static System Prompt + Rules `>= 1,024` tokens for cloud -> Collection Descriptor -> Prior History -> Sorted `ParentChunk` blocks -> Current Question) for DeepSeek Prefix Context Caching (`deepseek-flash`, resolving to `DeepSeek-V4.1-Flash-1214`).
5. **Bounded Agent Loops, Quotas & Sovereignty:** Cap `Fast RAG` retries at `max_retries=2` and `Agentic Tools` iterations at `max_steps=5`. Enforce `60/hr` per-IP anti-abuse throttling (`ABUSE_RATE_LIMIT_EXCEEDED`, `byok_bypassable=false`, never suggesting BYOK) on every request, while allowing zero-LLM deterministic turns to bypass owner-funded `10/hr, 25/day` DeepSeek quotas when `RATE_LIMIT_EXEMPT_DETERMINISTIC_REPLIES=true`. When retries exhaust with no relevant evidence, emit deterministic bilingual `GracefulRefusal` (`citations: []`, never suggesting uploads in read-only mode). Keep all retrieval and tool calls strictly inside the active `collection_id` scope; never call external web search.
6. **Non-Blocking Ingestion & Streaming:** Run CPU-bound document parsing (`DoclingRapidOCRParser`) and embedding inside `asyncio.to_thread()` via FastAPI `BackgroundTasks`. Check `await request.is_disconnected()` inside SSE generators.
7. **Server-Enforced Security (`SecurityManager`):**
   - Protect all `/api/v1/studio/*` data routes with `Depends(require_studio_auth)` (HMAC-SHA256 signed `HttpOnly` cookie or `Authorization: Bearer` token, fail-closed when `PUBLIC_DEMO_MODE=true` and `STUDIO_DEV_PIN` is empty).
   - Scope chat sessions and feedback per visitor via signed `visitor_id` (`HttpOnly` cookie + `X-Visitor-Token` header).
   - Enforce `Depends(require_kb_write_auth)` on collection creation, seeding, document upload/delete, and chunk dumps when `PUBLIC_DEMO_MODE=true` and `PUBLIC_DEMO_READONLY_KB=true`.
   - Enforce `validate_outbound_provider_url()` on BYOK overrides (`/api/v1/chat/stream` and `/api/v1/providers/test`) in public demo mode (HTTPS only, approved host allowlist, no literal or private/metadata IPs).
   - Never persist BYOK keys to `localStorage`, `sessionStorage`, cookies, SQLite, or logs; redact sensitive tokens in all error envelopes.
8. **Locked UI Design & Writing Standards:**
   - Preserve the approved warm white / soft gray / `#f5611b` orange UI design, `Inter` + `Lora` typography, and exact user-facing labels (`Private local`, `Fast cloud`, `Fast RAG`, `Agentic Tools`).
   - Keep documentation free of em-dashes, everyday analogies, employer-specific names, and reserve "harness" strictly for agent runtimes (always say **evaluation pipeline** or **evaluation suite** for `eval/`).
9. **Standalone Evaluation Pipeline & Rara Persona (`eval/` `v0.2.0`):**
   - `eval/` is independently versioned (`0.2.0` in `eval/pyproject.toml`, `rag-eval` CLI, optional `[local]` extra) with zero `backend/` imports. Both `google/gemini-decision-2` and `typesafe/jev-1.16` route through native OpenRouter Decisions API v1 (`POST https://openrouter.ai/api/v1/decisions`, `OPENROUTER_API_KEY`) strictly as **evaluation-only** System-1 judges (never production chat routing).
   - Deterministic identity and introduction turns introduce the assistant as **`Rara`**, bilingual (`en`/`ms`/code-switching) and concise.
10. **Worktree & Public-Demo Separation:**
    - Use isolated Git worktrees for feature or documentation branches; never mutate unrelated worktrees or production `/data` volumes.
    - Keep public-demo quotas (`10/hr`, `25/day`, `60/hr` abuse, `500/day` & `$0.70/day` global) documented strictly as configurable owner demo safeguards, not universal enterprise requirements.

---

## 3. Coding Standards & Deep-Module Style

- **Python (`backend/`, `eval/`):** Python 3.11+, explicit type annotations on every function signature, Pydantic v2 (`ConfigDict`), async I/O (`aiosqlite`, `httpx.AsyncClient`, `AsyncQdrantClient`). Write concise docstrings explaining **why** a seam or invariant exists.
- **TypeScript (`frontend/`):** Next.js 15 App Router, strict TypeScript (`strict: true`), typed discriminated unions mirroring FastAPI SSE envelopes (`node_status`, `token`, `citations`, `done`, `error`).
- **Deep Modules:** Keep interfaces narrow and hide orchestration details inside cohesive modules rather than shallow wrappers.

---

## 4. Mandatory TDD & Verification Discipline

Every code change follows **Red -> Verify Red -> Green -> Verify Green -> Refactor -> Commit**:

1. Write a failing test targeting the module's public `Interface` first (using in-memory fakes for external LLM/Qdrant seams).
2. Run the targeted test command and confirm it fails for the expected missing behavior.
3. Write the minimal implementation to make the test pass.
4. Re-run the full relevant suite (`pytest`, `npm test` / `tsc` / `lint` / `build`, `ruff`) and read actual output before claiming completion or committing.

---

## 5. Verification Commands (`v3.4.0` RC Baseline: `463` Tests)

```bash
# Backend unit, contract, v3.2.2-v3.4.0 routing/semantic/budget/studio/retrieval/ingestion/security tests (366 tests, run inside backend/)
ruff check app tests
pytest tests -q

# Standalone evaluation pipeline, OpenRouter Decisions v1, L1-L6 & 300-scenario validation tests (53 tests, run inside eval/)
ruff check eval_harness tests
pytest tests -q
python -m eval_harness.runner --dataset datasets/golden_dataset.jsonl --runs 3

# Frontend typecheck, lint, Vitest (44 tests across 13 files) & production build (run inside frontend/)
npm run typecheck
npm run lint
npm test -- --run
npm run build

# Full containerized stack
docker compose up --build -d
```

---

## 6. Release Documentation Checklist

Before closing any application release PR, confirm every item below is reconciled:

- [ ] **Application version:** `backend/app/core/config.py`, `/health`, and `/api/v1/capabilities` match; standalone `eval/pyproject.toml` stays independently versioned unless `eval/` changed.
- [ ] **README.md:** Main H1 remains `Sovereign Agentic RAG` (no version suffix); release notes stay in `## What's changed`, not above `## Overview`.
- [ ] **CHANGELOG.md:** Newest release added under Keep a Changelog categories with verified Git dates/PR links; `## [Unreleased]` clean.
- [ ] **Architecture & Glossary:** `docs/Architecture.md` and `GLOSSARY.md` match current code paths, migrations, and contracts (remove stale `RC` labels).
- [ ] **Diagrams:** `docs/diagrams/architecture.svg` updated and visually inspected (no clipping, overlap, or stale release label).
- [ ] **PRD & Design System:** `docs/PRD.md`, `docs/Design-System.md`, and `frontend/README.md` reflect current scope, test counts, and UI outcome contracts.
- [ ] **Deployment & Rollback:** `docs/Deployment-Altare.md` and `docs/Deployment-Zero-Cost.md` list active digest, preserved rollback digests, backup restore status, and SQLite migration rollback cautions (zero private snapshot names/secrets).
- [ ] **Test & Benchmark Honesty:** Separate automated software test totals from historical benchmarks, targeted live checks, and formal evaluation; never reuse older benchmark numbers as new release results.
- [ ] **Screenshot Provenance:** Preserve original release labels on historical images in `docs/Visual-Evidence.md`; never relabel older screenshots.
- [ ] **Known Limitations:** Document open defects, latency observations, and untested hardware/provider paths honestly.
