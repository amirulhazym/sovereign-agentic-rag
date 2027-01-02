# Changelog

All notable changes to `sovereign-agentic-rag` are documented in this file.

This project uses a Keep a Changelog-inspired structure. The standalone evaluation package in [`eval/`](eval/) maintains its own independent version (`0.2.0` in [`eval/pyproject.toml`](eval/pyproject.toml)). Release dates reflect verified Git merge or commit history on `main`.

## [Unreleased]

## [3.4.1] - Deployed 2027-01-02

[PR #17](https://github.com/amirulhazym/sovereign-agentic-rag/pull/17) merged into `main` at `1a3c331` (source tree `5c17b09a4a2cb804e9e84ea684cbb48cc163c7b0`). Published backend image: `ghcr.io/amirulhazym/sovereign-agentic-rag-backend@sha256:c076917d615665993e8622010b95c52df1dbdbe6a01159312d9acec0d7e55803` (`v3.4.1-d5e7883`). Verified with **675 combined automated software tests** (`578` backend including disposable Docker Redis/PostgreSQL/Neo4j, `53` eval software, `44` frontend). The standalone evaluation package stays at `0.2.0`, and formal Phase G evaluation remains pending.

### Added
- Turn-scoped immutable `EvidenceRegistry` and `EvidenceSnapshot` (`backend/app/agents/evidence_registry.py`): binds each exposed passage to a stable alias (`S1..SN` or `1..N`) once at first exposure, deduplicates by stable `(collection_id, doc_id, page_number, parent_id)` identity, keeps ranking independent from citation identity, and rejects unauthorized, non-READY, or stale-revision documents.
- Deterministic, domain-agnostic claim-to-evidence support validator (`backend/app/agents/claim_support.py`): validates multipliers, percentages, durations, currencies, technical units, clause/section IDs, product/error codes, inequality direction, and negation polarity with English/Bahasa Melayu equivalents (`2.0x` / `dua kali ganda`, `72 hours` / `3 days` / `tiga hari`, `15 minutes` / `suku jam`) without an extra LLM call, while preserving valid qualitative paraphrases and independent supported claims.
- Reusable scenario acceptance framework (`backend/app/services/acceptance.py`) with configurable document, page-range, inline/structured agreement, claim, tool, route, provider-usage, and latency expectations plus an 11-state outcome taxonomy (`PASS`, `FAIL_CITATION`, `FAIL_FACTUAL`, `FAIL_LATENCY_TIMEOUT`, `FAIL_ROUTING`, `FAIL_SCOPE`, `BLOCKED_RATE_LIMIT`, `BLOCKED_DEPENDENCY`, `EXPECTED_REJECTION`, `PARTIAL`, `SKIPPED`).
- Portable regression suites (`test_v341_citation_integrity.py`, `test_v341_claim_support_and_provenance.py`, `test_v341_acceptance_framework.py`, `test_v341_retrieval_efficiency.py`, `test_v341_cancellation_settlement.py`).

### Changed
- Wired immutable `EvidenceSnapshot` across `AgenticToolBox`, `AgenticToolRunner`, Fast RAG `prompts.py`, `StreamingCitationGuard`, and `validate_and_normalize_citations` with pre-emit claim-support parity so streamed, final, persisted, and replayed citations agree.
- Added turn-scoped query-embedding and reranker-batch deduplication caches plus configurable exhausted-search early stopping (`CRAG_EXHAUSTED_SCORE_THRESHOLD`, default `0.08`) in `RAGAgentNodes` (`backend/app/agents/nodes.py`), cutting unsupported-query CRAG work while preserving borderline cross-lingual/technical rewrite recovery.
- Added additive `citation_verified` and `doc_revision` fields on `CitationItem` (stored inside existing JSON without destructive DB migrations) so historical unverified `v3.4.0` Agentic citations are reported honestly as unverified during provenance replay instead of reconstructed or presented as verified.
- Updated `.github/workflows/build-altare-image.yml` default tag and smoke assertions to `v3.4.1` / `3.4.1`.

### Fixed
- **V341-F01 (Agentic Citation Alias Remapping):** Eliminated silent corruption where Agentic `[S1]` aliases (assigned in insertion/reranker order) were stripped to `[1]` and re-resolved against alphabetically re-sorted `validators.py` lookup maps (which remapped HR overtime citations to `disaster_recovery_failover_runbook:p1`).
- Stop redundant retries on exhausted searches while preserving bounded recovery for exact equipment codes.
- Separate retrieved references from verified inline citations. Suppress detected contradictions before emission, including numeric, attribute and polarity mismatches.
- Release unused generation reservations on pre-dispatch cancellation. Preserve conservative reservations for interrupted streams without usage receipts.

### Known Limitations
- Claim-to-evidence support validation is deterministic and zero-LLM; it catches quantitative, unit, clause, code, inequality, and explicit negation mismatches but is not a full semantic NLI entailment model for subtle purely qualitative misstatements.
- On local 4B `qwen3.5:4b`, `treasury_agentic` (BM query) returned a safe abstention rather than a grounded answer (zero fabricated claims or wrong citations); hosted `deepseek-flash` answered grounded.
- An isolated initial `collection_id="auto"` Fast RAG abstention did not reproduce across `3/3` subsequent fresh sessions (inconclusive root cause); Agentic Tools OT 2.0x HR p2, Fast RAG OT 2.0x HR p2 (`3/3` repeat), DR Tier-1/Tier-2/BM translation, live OPR boundary, coding refusal, mixed grounded+refusal, and missing-evidence queries passed with 100% inline/SSE/SQLite-reload citation parity.
- Optional Redis, Neo4j, and PostgreSQL adapters remain disabled by default in production (`SQLite WAL + embedded Qdrant`). Formal Phase G evaluation remains pending.

## [3.4.0] - Deployed 2026-12-31

[PR #16](https://github.com/amirulhazym/sovereign-agentic-rag/pull/16) merged at `5cdd87c`. The published backend was built from `6702b75` with the same source tree. The production review later identified a citation mismatch and an unsupported-query timeout.

### Added
- Monotonic `StageSpan` instrumentation (`TelemetryRecorder`, `compute_non_overlapping_wall_ms`, switchable `TELEMETRY_SPANS_ENABLED`), single terminal SSE guarantee, `asyncio.shield` disconnect/cancel budget reconciliation, and frontend stream timing helper (`frontend/src/lib/stream-metrics.ts`).
- Provider-neutral structured `SemanticIntentInterpreter` (`backend/app/agents/routing/semantic_interpreter.py`) supporting `SEMANTIC_ROUTING_MODE` (`deterministic`, `hybrid` [default], `semantic_first`) with explicit 9-key JSON schema prompt, Ollama JSON schema `format`, strict `extra="forbid"` output schema, untrusted `<untrusted_*>` user-role delimiting, zero bound tools, foreign `refers_to_turn` stripping, and strict `LOCAL_ONPREM` cloud-fallback prohibition.
- Bounded persistent clarification state (`pending_clarifications` table + `backend/app/agents/routing/clarification_state.py`) keyed by `(workspace_id, visitor_id, session_id)` with optimistic `turn_version` guard, TTL expiry, and reviewed acronym glossary (`OPR`, `BNM`, `SBR`) preventing repeated OPR clarification loops and fabricated external contacts.
- Dynamic authorized workspace discovery endpoint `GET /api/v1/workspace/discovery` (`backend/app/services/discovery.py`) with `Cache-Control: private, no-store`, revision-hashed beginner and technical starter questions gated strictly on active `READY` documents (never surfacing PDPA starters when no PDPA doc is `READY`), zero LLM calls on page load, plus `"Explore documents"` and `"Show me examples"` UI actions.
- Role-aware Public Read-Only Studio projection (`backend/app/services/studio_projection.py` + 5 `/api/v1/studio/public/*` routes with `Cache-Control: private, no-store`) exposing authorized `READY` documents, page previews, published evaluation summaries, and strictly visitor-isolated sanitized traces without requiring Admin PIN.
- Server-derived immutable `AccessContext` (`backend/app/core/access_context.py`), narrow storage protocols (`backend/app/repositories/protocols.py`), replaceable `PayloadStoreProtocol` + `SQLitePayloadStore` (`backend/app/repositories/payload_store.py`, additive `ingestion_payloads` table), additive SQLite `ingestion_jobs` table, and restartable `DurableIngestionExecutor` (`backend/app/services/ingestion_jobs.py`) with atomic SQLite job claim, stale-worker attempt fencing, periodic lease renewal, >20 job pagination, bounded background recovery loop with graceful lifespan shutdown, bounded retry quarantine, and delete/revise cancellation.
- Optional feature-flagged adapters (both `OFF` by default; standard SQLite+Qdrant deployments do not require them):
  - `RedisJobQueue` + fail-closed `RedisDistributedQuotaStore` (`REDIS_ENABLED=false`) with atomic Lua `EVAL` hourly & daily per-IP limits, global spend cap, `TurnUsageLedger` settlement, and `RATE_LIMIT_ENABLED=false` enterprise bypass.
  - Optional Neo4j traversal and deterministic relation projection with source checks in both retrieval modes. Graph reads and writes are disabled by default.
- Optional [PostgreSQL profile](docs/Deployment-PostgreSQL-Plan.md) for isolated trials. SQLite WAL remains the default.

### Changed
- Split pure `prepare_preflight()` from cost-bearing stage reservations (`TurnUsageLedger` + atomic `areserve_stage_spend`), enforcing one logical `usage_id` per turn, idempotent replays, concurrency cap enforcement, and rejecting `zero_deterministic` exemptions whenever a paid semantic classifier runs.
- Improved multi-collection `AgenticToolBox._hybrid_search` with fair round-robin interleaving before the 20-parent cap, single dense+sparse embedding reuse across collections, request-local memoization, conditional 2nd rerank pass (`top_pass1_score < tau_high`), re-verified authorization before hydration, and per-collection timeout reporting (`search_incomplete`, `timed_out_collections`).
- Upgraded provenance resolution (`T15`) so `"where did you get that?"` resolves the prior substantive grounded answer across brief thank-you turns while refusing stale citations after out-of-scope refusals or deleted/revoked documents.
- Expanded Malay workspace metadata detection (`"ada dokumen apa"`) and FTS5 stopword filtering with verified `LIKE` fallback.

### Fixed
- Fixed `V331-F02` in `frontend/src/lib/turn-outcome.ts` and `ChatApp.tsx`: `"Fallback applied"` now renders strictly when `fallbackApplied === true`, showing searched collection count and tool count independently.
- Prevented repeated generic clarification loops on OPR follow-ups (`T04`/`T05`) and prevented stale or deleted ingestion jobs from resurrecting removed documents (`T20`).

### Security
- Preserved `require_studio_auth` on all admin `/api/v1/studio/*` management routes; Public Studio enforces visitor-only trace ownership (`403` on foreign/anonymous trace IDs) and explicit field allowlists excluding prompts, hidden reasoning, raw tool payloads, and secrets.
- Enforced strict parameterized read-only Cypher templates and `ALLOWED_RELATION_TYPES` on the optional GraphRAG adapter (never executing model-authored Cypher) and credential redaction (`redact_redis_url`) on Redis URIs.

## [3.3.0] - 2026-12-28

Consolidated through [PR #7](https://github.com/amirulhazym/sovereign-agentic-rag/pull/7) and [PR #9](https://github.com/amirulhazym/sovereign-agentic-rag/pull/9) (`main` merge commit [`0d0f860`](https://github.com/amirulhazym/sovereign-agentic-rag/commit/0d0f860e05925fc042e2a5b12886eacb9df9d706)). Serving version `3.3.0` (`backend/app/core/config.py`).

### Added
- Modular pre-retrieval routing package under `backend/app/agents/routing/` (`language.py`, `social.py`, `scope.py`, `decision_contract.py`) with typed `ConversationPolicyDecision` validation and zero unrestricted `direct_general` route.
- Quote-aware, bounded mixed-intent clause decomposition supporting English, Bahasa Melayu, Malaysian code-switching, reversed clause order, and multi-clause requests (keeping shared noun phrases such as `RPO and RTO` intact).
- Authorized SQLite FTS5 workspace metadata/heading index (`workspace_docs_fts`) with startup auto-backfill and automatic SQL `LIKE` fallback.
- Cumulative input-aware `TokenBudgetLedger` (`backend/app/agents/token_budget.py`) running preflight checks before every Agentic Tools provider attempt including forced final synthesis, with conservative reservation retention for missing or partial usage components.
- Provider-agnostic adaptive reasoning translation (`backend/app/providers/reasoning_policy.py`) with per-call effective reasoning telemetry (`effective_reasoning_mode`, `effective_reasoning_effort`, `reasoning_downgrade_reason`).
- Sanitized per-turn `StageTelemetry` and 9 typed `ResponseSegment` variants (`social_text`, `verified_claim`, `retrieved_reference`, `product_metadata`, `grounded_transform`, `partial_refusal`, `insufficient_evidence`, `budget_exhausted`, `technical_error`).
- Shared frontend outcome selector (`frontend/src/lib/turn-outcome.ts`) aligning live SSE, final `done` events, and reloaded message history.
- Idempotent SQLite migrations adding nullable `chat_sessions.collection_id` (`ON DELETE SET NULL`) plus `chat_messages.response_provenance`, `source_message_id`, and `segments_json`.

### Changed
- Social, identity, product-help, wellbeing, gratitude, and farewell routing now evaluate full utterances (including Unicode normalization and common BM contractions) before stripping greeting prefixes, returning concise context-aware zero-LLM replies without repetitive document pitches.
- Execution routing, tool binding, billing reservations, and telemetry now read from one authoritative backend `ConversationPolicyDecision` rather than raw `request.rag_mode`.
- `retrieved_reference` citations (returned when no inline citation tag is present) are labelled separately from inline `verified_claim` citations across SSE, persistence, and UI.
- Response provenance questions inspect the immediately preceding assistant message first, follow `source_message_id` for grounded transformations, avoid leaking stale citations after social or refusal turns, and re-verify source existence/authorization at response time.
- Container build workflow (`.github/workflows/build-altare-image.yml`) updated to verify `3.3.0` before publishing pinned `linux/amd64` GHCR images.

### Fixed
- Eliminated false `0 verified matches` refusal cards and flashes on deterministic `social`, `product_help`, `clarify`, `out_of_scope`, `security_refusal`, and `budget_exhausted` turns.
- Fixed clarification reason-code mismatch where an empty-probe ambiguous question previously returned wording meant for missing prior answers.
- Fixed DeepSeek thinking-enabled tool continuation downgrades after ordinary prior assistant messages without promoting untrusted history into `role="system"`.
- Fixed empty final Agentic Tools responses after evidence collection under budget exhaustion so they report `execution_budget_exhausted` instead of `no_evidence`.
- Fixed duplicate notices and missing separation between `insufficient_evidence` and `partial_refusal` segments on mixed-scope turns.
- Filtered prior mixed-scope turns before inference so excluded out-of-scope text is not reintroduced via history compression.

### Security
- Kept historical user and assistant conversation turns strictly inside lower-privilege `role="user"` `<untrusted_conversation_history>` data blocks with closing-tag sanitization; `role="system"` remains exclusively server-controlled.
- Moved BYOK outbound URL SSRF validation (`validate_byok_mode_compatibility()`) to run fail-closed (`403`) at the start of `ChatService.prepare_turn()` regardless of conversation intent.
- Enforced atomic projected spend reservations (`current_spend + reserve_cost_usd <= cap`) inside SQLite transactions while keeping deterministic zero-LLM turns exempt from paid hosted quotas (`60/hr` anti-abuse still applies to every request).

## [3.2.3] - 2026-12-21

Merged in [PR #5](https://github.com/amirulhazym/sovereign-agentic-rag/pull/5) (`b573c0e`); live screenshots and backup provenance added in [PR #6](https://github.com/amirulhazym/sovereign-agentic-rag/pull/6) (`aff34c2`, 2026-12-22).

### Changed
- Refined Rara capability-help routing (`R4`) with bounded end-anchored EN/BM intent patterns and dynamic singular/plural workspace counts without BYOK or infrastructure clutter.

### Fixed
- Restored structured `assistant.tool_calls` paired with matching `role="tool"` IDs and fragmented SSE delta accumulation (`A1`) to eliminate HTTP 400 errors on DeepSeek Agentic Tools turns.
- Scoped DeepSeek `thinking: {"type": "disabled"}` strictly to official DeepSeek endpoints on tool turns while rejecting unknown tools, malformed JSON arguments, and interrupted streams fail-closed.

## [3.2.2] - 2026-12-21

Merged in [PR #1](https://github.com/amirulhazym/sovereign-agentic-rag/pull/1) (`774a201`), release workflow in [PR #2](https://github.com/amirulhazym/sovereign-agentic-rag/pull/2) (`c523309`), CI cleanup in [PR #3](https://github.com/amirulhazym/sovereign-agentic-rag/pull/3) (`33dcd1b`), and light-mode docs/diagrams in [PR #4](https://github.com/amirulhazym/sovereign-agentic-rag/pull/4) (`f632578`).

### Added
- Shared pre-retrieval conversation router (`decide_conversation_action()`), `GET /api/v1/capabilities` live permission endpoint, and whole-word domain acronym expansion (`retrieval_query.py`).
- `Rara` assistant persona for deterministic EN/BM introductions.
- Standalone `eval/` updates supporting OpenRouter Decisions API v1 (`google/gemini-decision-2` and `typesafe/jev-1.16`), explicit cascade selectors, L1-L6 reporting fixes, and the 300-scenario `v322_conversation_scenarios.jsonl` dataset.
- Manual `linux/amd64` GHCR build and disposable container smoke workflow (`.github/workflows/build-altare-image.yml`).

### Fixed
- Prevented greeting prefixes from swallowing factual queries, stopped advising read-only visitors to upload files, separated `60/hr` anti-abuse throttling (`ABUSE_RATE_LIMIT_EXCEEDED`) from owner-funded quotas, and improved mobile table scrolling and keyboard viewport ergonomics.

## [3.2.0] - 2026-12-19

Landed via commits `2cee7d1` through `5bda048` on `main`.

### Added
- Provider-agnostic `LLMProviderRegistry` (OpenAI-compatible, Anthropic, Google Gemini, Ollama), session-only BYOK drawer, per-IP rate limiting, and global daily spend/query caps.
- Unified `DoclingRapidOCRParser` behind `DocumentParserRegistry`, SQLite `tabular_datasets` deterministic aggregation, and 21-document `data/real_kb_manifest.json`.
- Level 3 bounded `AgenticToolRunner` (`max_steps=5`, 4 read-only collection-scoped tools) with `/chat` toggle.
- Standalone `LLMAsAJudge`, `DecisionModelAsJudge`, and `ConfidenceCascadeEvaluator` in `eval/`.
- Altare Singapore `Dockerfile.altare` (embedded Qdrant + SQLite WAL on `/data`, port `8000`) and Vercel deployment configuration.

### Security
- Added `SecurityManager` enforcing HMAC-signed Studio Admin PIN auth, signed per-visitor `visitor_id` isolation, read-only public demo KB guards, outbound BYOK SSRF allowlists, `413` upload caps, and secret redaction.

## [3.1.1] - 2026-12-09

Commit `65ab6c0`.

### Added
- Multi-turn intent routing, `Auto` cross-collection fallback, SSE recovery card, collapsible 1-line trace pill, bilingual refusal alignment, and live `/chat` <-> `/studio` `BroadcastChannel` sync.

## [3.1.0] - 2026-12-09

Commit `3e82719`.

### Added
- Dual-surface Next.js UI split (`/chat` and `/studio`), adaptive latency/citation improvements (prefix context caching for DeepSeek), decoupled 3-judge cascade evaluation pipeline, and GitHub Actions CI.

## [3.0.0] - 2026-11-16 to 2026-11-19

Initial repository foundation commits (`acc9bb9` through `1bc10a2`).

### Added
- FastAPI factory with lifespan-wired async SQLite (`parent_chunks`) and Qdrant hybrid Dense + Sparse RRF repositories.
- FastEmbed ONNX (`BAAI/bge-m3`, `Qdrant/bm25`) embeddings and ONNX cross-encoder reranker.
- Dual-mode `LLMProvider` seam supporting local Ollama (`Qwen3.8-4B-Distill`) and hosted DeepSeek.
- Bounded 6-node LangGraph `StateGraph` (`max_retries=2`), `CitationValidator`, bilingual `GracefulRefusal`, and SSE streaming API.
