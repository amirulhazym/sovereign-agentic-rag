# Changelog

All notable changes to `sovereign-agentic-rag` are documented in this file.

This project uses a Keep a Changelog-inspired structure. The standalone evaluation package in [`eval/`](eval/) maintains its own independent version (`0.2.0` in [`eval/pyproject.toml`](eval/pyproject.toml)). Release dates reflect verified Git merge or commit history on `main`.

## [Unreleased]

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
