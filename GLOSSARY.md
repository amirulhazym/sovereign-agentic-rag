# Domain & Architecture Glossary (`sovereign-agentic-rag`)

## Reading the results

| Term | Meaning |
| --- | --- |
| Rara | The assistant persona in the chat interface. The selected provider supplies model inference. |
| Model choice | The provider’s structured verdict before framework rules. |
| Pipeline verdict | The decision after metric aggregation and any policy override. |
| Citation hit | An expected source appears among the returned citations. |
| Entailment | The cited passage supports the actual claim, including its numbers and qualifiers. |
| Replay | A judge scores a saved answer without generating a new answer. |

See [benchmark notes](docs/Benchmark-Notes.md) for examples.

Canonical vocabulary used across `docs/`, `AGENTS.md`, `backend/`, `frontend/`, and `eval/`. Every module and specification uses these terms consistently without inventing synonyms.

---

## 1. Domain Terms

### `Collection`
An isolated tenant knowledge workspace containing uploaded or pre-seeded enterprise documents (`collection_id`). Every vector query, SQLite tabular lookup, and chat turn is strictly scoped to the selected `Collection` (or all collections when `auto` is explicitly selected) so data never leaks across explicit workspace boundaries.
- Pre-seeded demos (`data/seed_collections/`):
  - Collection A (`it_infra_sops`): Enterprise IT & Server Infrastructure SOPs.
  - Collection B (`malaysian_enterprise_policy`): Malaysian Enterprise Policy & Compliance (English, Bahasa Melayu, and BM-EN code-switching).
- Curated real public manifest (`data/real_kb_manifest.json`): 21 official public documents across regulatory/employment, AI engineering reference, and structured tabular/OCR collections.

### `DocumentRecord`
The persistent lifecycle metadata record for an uploaded or seeded file (`.pdf`, `.md`, `.txt`, `.docx`, `.xlsx`, `.csv`, `.png`, `.jpg`) stored in SQLite (`documents`). Tracks `doc_id`, `collection_id`, `filename`, `content_hash` (SHA-256), `language`, `doc_type`, `status` (`PENDING` | `INDEXING` | `READY` | `FAILED`), and optional `error_message`.

### `ParentChunk`
A large, structure-preserving knowledge unit (up to ~1,350 tokens) split along Markdown heading or page boundaries and persisted in SQLite (`parent_chunks`). Preserves full hardware tables, numbered statutory clauses, and exact `page_number` provenance so the LLM never reasons over truncated fragments.

### `ChildChunk`
A compact, search-optimized text unit (~350 tokens, 50-token overlap) derived from a `ParentChunk`, prefixed with a `Breadcrumb`, and indexed in Qdrant with both Dense and Sparse vectors plus `parent_id` metadata. Retrieval matches `ChildChunk` vectors and hydrates their deduplicated `ParentChunk` records.

### `Breadcrumb`
A deterministic structural prefix prepended to every `ChildChunk` prior to embedding and indexing (for example, `[SOP_Server_2026.pdf | Page 4 > Storage Maintenance > NVMe Hot-Swap]`). Anchors section hierarchy and document context directly inside the vector representation.

### `TabularDataset`
Structured table rows extracted from uploaded `.xlsx` or `.csv` files and persisted in SQLite (`tabular_datasets`). Queried deterministically (`sum`, `avg`, `min`, `max`, `count`, `group_by`, equality filters) by `query_tabular_data` so numerical answers never depend on LLM arithmetic.

### `CitationKey`
The canonical inline citation token `[doc_id:pX]` (for example, `[hr_policy_my:p4]`) normalized from short prompt aliases (`[1]`, `[S1]`) via `StreamingCitationGuard` and `validate_and_normalize_citations()` and matched against retrieved `ParentChunk` metadata to render clickable Verified Source pills in the UI.

### `InferenceMode`
The runtime sovereignty toggle selecting which `LLMProvider` slot handles a request:
- `LOCAL_ONPREM` (UI label: **`Private local`**): Air-gapped self-hosted execution via Ollama (`hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M` default or `Qwen3.8-9B-Distill-GGUF:Q4_K_M` option via `LOCAL_LLM_MODEL`) + FastEmbed (`BAAI/bge-m3` / `Qdrant/bm25`) + ONNX Cross-Encoder.
- `CLOUD_API` (UI label: **`Fast cloud`**): Cloud inference via `LLMProviderRegistry` (OpenAI-compatible, Anthropic, or Google Gemini; defaults to DeepSeek alias `deepseek-flash`, resolving to `DeepSeek-V4.1-Flash-1214`, arranged for Prefix Context Caching).

### `RagMode`
The per-request retrieval strategy selectable in `/chat` and `/studio`:
- `fast` (UI label: **`Fast RAG`**): Level 2 bounded LangGraph state machine (`max_retries=2`) with deterministic routing and ONNX cross-encoder 3-band confidence gating.
- `agentic` (UI label: **`Agentic Tools`**): Level 3 bounded native tool-calling loop (`max_steps=5`) executing up to 4 strictly read-only, collection-scoped tools.

### `ConversationDecision` (`v3.2.2`) & `ConversationPolicyDecision` (`v3.3.0`)
Typed pre-retrieval routing record produced by `decide_conversation_action()` (`backend/app/agents/conversation_router.py`, modularized under `backend/app/agents/routing/`) and validated into `ConversationPolicyDecision` (`backend/app/agents/routing/decision_contract.py`). Shared by both `Fast RAG` and `Agentic Tools`. Separates `action`, `scope_decision`, `evidence_requirement`, `context_requirement`, `inference_requirement`, `allowed_tools`, `response_budget`, `reasoning_policy`, and `billing_responsibility` so zero-LLM social/help/metadata/out-of-scope turns skip embeddings, Qdrant search, reranking, and owner-funded model billing while rejecting contradictory policy states. No unrestricted `direct_general` action exists.

### `StageTelemetry` (`v3.3.0`)
Sanitized per-turn observability payload (`backend/app/schemas/telemetry.py`) emitted on SSE `done` events. Separates `provider_ttft_ms` from `user_visible_ttft_ms`, records `None` for unmeasurable stages (never fabricating zeros), and excludes secrets, document text, and private `reasoning_content`.

### `ResponseSegment` (`v3.3.0`)
Typed answer segment (`social_text`, `verified_claim`, `retrieved_reference`, `product_metadata`, `grounded_transform`, `partial_refusal`, `insufficient_evidence`, `budget_exhausted`, `technical_error`) attached to SSE `done` events and persisted in `chat_messages.segments_json` to preserve citation boundaries across mixed requests.

### `TokenBudgetLedger` (`v3.3.0`)
Per-request cumulative token reservation ledger (`backend/app/agents/token_budget.py`) running conservative serialized input preflight checks (messages + tool schemas + framing + safety margin) before every Agentic Tools provider call including forced final synthesis, retaining conservative reservations when usage is missing or partial.

### `TurnOutcome` (`v3.3.0` / `v3.4.0`)
Unified frontend classification (`frontend/src/lib/turn-outcome.ts`) shared across live SSE, final `done` events, and reloaded chat history so `no_verified_matches` renders strictly after a completed evidence search returns zero verified matches, and `buildCollapsedTraceSummary()` displays `"Fallback applied"` strictly when `fallbackApplied === true`.

### `SemanticIntentInterpreter` (`v3.4.0`)
Provider-neutral structured LLM intent classifier (`backend/app/agents/routing/semantic_interpreter.py`) configurable via `SEMANTIC_ROUTING_MODE` (`deterministic`, `hybrid` [default], `semantic_first`). Runs metered under Step 2 spend reservations with untrusted `<untrusted_*>` user-role delimiting, strict `extra="forbid"` schema validation, and zero bound tools.

### `PendingClarification` (`v3.4.0`)
Bounded per-session clarification record persisted in SQLite `pending_clarifications` (`backend/app/agents/routing/clarification_state.py`), keyed by `(workspace_id, visitor_id, session_id)` with optimistic `turn_version` protection and TTL expiry so follow-up turns advance cleanly without repeating identical prompts.

### `AccessContext` (`v3.4.0`)
Immutable server-derived authorization boundary (`backend/app/core/access_context.py`) carrying `principal_id`, `tenant_id`, `workspace_id`, `allowed_collection_ids`, optional `allowed_document_ids`, `permission_revision`, and `is_admin` across lexical, vector, durable ingestion, graph, and cache operations.

### `DurableIngestionExecutor` (`v3.4.0`)
Restartable local ingestion runner (`backend/app/services/ingestion_jobs.py`) backed by SQLite `ingestion_jobs` (and compatible with optional `RedisJobQueue` when `REDIS_ENABLED=true`) providing idempotent `(tenant_id, collection_id, doc_id, revision, stage)` keys, lease recovery, retry quarantine, and delete/revise cancellation.

### `RuntimeCapabilities` (`v3.2.2`)
Safe, secret-free JSON view returned by `GET /api/v1/capabilities` reflecting live runtime configuration and caller permissions (`app_version`, `public_demo_mode`, `public_demo_readonly_kb`, `can_upload_documents`, `can_manage_kb`, `studio_requires_auth`, `studio_authorized`, `server_local_configured`, `server_cloud_configured`, `default_inference_mode`, `supported_languages`, `byok_allowed_hosts_enforced`, and `accessible_collections`). Drives both deterministic backend help replies and permission-aware frontend controls with safe fallback when talking to older backends.

### `GracefulRefusal`
A deterministic, polite refusal response emitted in the user's detected language (`ms` or `en`) with `citations: []` and a granular `refusal_reason` (`empty_collection`, `low_confidence`, `no_evidence`) whenever retrieval retries exhaust without finding sufficient grounded evidence. Never suggests uploading documents to read-only public visitors and never falls back to external web search.

### `VisitorScope` (`visitor_id`)
An anonymous, HMAC-signed browser session identity issued on chat requests (`HttpOnly` cookie + `X-Visitor-Token` response header) and persisted on `chat_sessions` and `execution_traces` so independent public visitors cannot list, read, rename, delete, or inject turns into another visitor's conversations.

### `EvalSample` & `V322Scenario`
Benchmark test cases in `eval/datasets/golden_dataset.jsonl` (36 bilingual rows), `eval/datasets/golden_dataset_v32_multiformat.jsonl` (18 multi-format rows), and `eval/datasets/v322_conversation_scenarios.jsonl` (300 reviewed bilingual conversational, retrieval, quota, isolation, and mobile/accessibility scenarios across 14 categories with frozen semantic-group `dev` and `held_out` splits).

### `JudgeVerdict`
The uniform Pydantic v2 output contract returned by every `BaseJudgeEvaluator` implementation, containing normalized `[0.0, 1.0]` scores (`faithfulness`, `answer_relevancy`, `context_recall`, optional `context_precision` and `refusal_accuracy`), a binary threshold decision (`PASS` | `FAIL`), confidence/escalation metadata, and latency/token/cost telemetry.

### `LLMAsAJudge` (`LLM-as-a-Judge`)
Provider-agnostic generative evaluator (`eval/eval_harness/judges/llm_as_judge.py`) supporting OpenAI-compatible (DeepSeek, OpenAI, OpenRouter, Groq), Anthropic, Google Gemini, and local Ollama backends with structured JSON output.

### `DecisionModelAsJudge` (`DecisionModel-as-a-Judge`)
Provider-agnostic discriminative / System-1 evaluator (`eval/eval_harness/judges/decision_model_judge.py`) supporting OpenRouter's native Decisions API v1 (`POST https://openrouter.ai/api/v1/decisions`, `OPENROUTER_API_KEY`) for both `typesafe/jev-1.16` and evaluation-only `google/gemini-decision-2`, air-gapped local ONNX NLI (`LocalNLIVerifier`, `Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`), and explicit legacy opt-in `google_gemini_direct`. Runs two isolated calls per sample (evidence-only vs reference-grounded), fails closed on `type: "refusal"`, and pairs with `LLMAsAJudge` inside `ConfidenceCascadeEvaluator` (`arXiv:2609.26550`) with a provisional confidence gate.

### `InterJudgeAgreement`
The statistical alignment between judge binary `PASS`/`FAIL` decisions across a dataset, reported as raw percentage agreement and chance-corrected Cohen's Kappa ($\kappa$).

---

## 2. Architecture Terms

### `Module`
A cohesive unit exposing a small `Interface` over a rich implementation (a class, package, or vertical slice).

### `Interface`
Everything a caller or test must know to use a `Module` correctly: type signatures, invariants, ordering constraints, error modes, configuration requirements, and performance bounds.

### `Depth`
Leverage at the `Interface`: a deep module hides substantial orchestration (for example, hybrid vector search + RRF + parent hydration) behind a concise `Interface`, whereas a shallow module merely forwards calls.

### `Seam`
A deliberate boundary where behavior swaps via an `Adapter` without modifying callers (`LLMProvider`, `VectorRepository`, `DocumentParser`, `BaseJudgeEvaluator`, `RAGTargetAdapter`). Every `Seam` has at least two real `Adapter` implementations (or a production adapter plus a deterministic fake).

### `Adapter`
A concrete implementation satisfying a `Seam`'s `Interface` (for example, `LocalOnPremLLMAdapter`, `OpenAICompatibleLLMAdapter`, `AnthropicLLMAdapter`, and `GeminiLLMAdapter` satisfying `LLMProvider`).

### `Locality`
Keeping related rules, state transitions, and bug fixes concentrated inside one `Module` so changes do not scatter across callers.

## Citation terms in v3.4.1 RC2

- **EvidenceRegistry** assigns stable source aliases within a single turn.
- **EvidenceSnapshot** freezes the lookup used to resolve a citation even if ranking changes.
- **Verified inline citation** means the reference resolved and passed the implemented checks. This flag alone cannot establish factual entailment.
- **Retrieved reference** identifies an unverified fallback source. It cannot establish the provenance of a later answer.
- **Exhausted search** describes low scores after searching the available collections. The [retrieval policy](docs/Release-v341.md) permits limited recovery.
