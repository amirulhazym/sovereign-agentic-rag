# Product Requirements Document: `sovereign-agentic-rag` (`v3.4.0`)

> **v3.4.0 RC** (stacked PRs `#11`-`#14` off `main @ 6f9463b`) adds monotonic stage-span telemetry, split preflight/metered billing, provider-neutral hybrid semantic intent routing, persistent clarification continuity and OPR/contact guardrails, dynamic authorized workspace discovery, role-aware Public Read-Only Studio, fair multi-collection interleaving with honest fallback badges, `AccessContext`, durable SQLite ingestion jobs, and feature-flagged optional Redis and Neo4j adapters (both `OFF` by default). Confirm live deployed behavior against `/health` and `/api/v1/capabilities`. See [benchmark limitations](Benchmark-Notes.md).
> Owner: [Amirulhazym](https://github.com/amirulhazym) · [Earlier prototype](https://github.com/amirulhazym/malay-qa-bot-rag)

---

## 1. Executive Summary

`sovereign-agentic-rag` is a collection-scoped **Agentic Retrieval-Augmented Generation** platform that uses a free hosting allocation for the reference demo and scopes retrieval to permitted collections.

- **Two inference modes:** `LOCAL_ONPREM` (**Private local**: Ollama, air-gapped, sized for a 16 GB RAM CPU workstation) and `CLOUD_API` (**Fast cloud**: any OpenAI-compatible, Anthropic, or Google Gemini endpoint; default `deepseek-flash`).
- **Two retrieval modes:** **Fast RAG** (Level 2 bounded LangGraph state machine) and **Agentic Tools** (Level 3 bounded native tool-calling loop, `max_steps=5`).
- **Multi-format ingestion:** PDF, DOCX, XLSX, CSV, Markdown, plain text, PNG, and JPG, with exact deterministic SQLite aggregation for spreadsheets.
- **Observable and secure for public hosting:** Every request streams typed SSE events driving `/chat` and `/studio`, while server-enforced Studio auth (`STUDIO_DEV_PIN`), signed per-visitor session isolation, read-only public demo KB controls, per-IP rate limiting, and outbound BYOK SSRF allowlists protect live demos.
- **Measured, not claimed:** A standalone evaluation pipeline in `eval/` grades the system with independent generative and decision-model judges and reports latency, cost, variance, and inter-judge agreement.

### 1.1 Goals

1. Demonstrate production-grade AI engineering across FastAPI, Pydantic v2, Qdrant hybrid search, LangGraph, Next.js 15 App Router, Docker, security controls, and scientific RAG evaluation.
2. Keep every module small and traceable: one narrow `Interface` per `Seam`, zero black-box orchestration that cannot be stepped through and unit-tested deterministically.
3. Make a public portfolio demo safe to host at `$0/mo`: per-IP rate limiting bounds server-side LLM spend, session-only BYOK lets visitors use their own key, read-only KB enforcement prevents vandalism, and per-visitor isolation protects anonymous conversations.

---

## 2. Problem Statement

Auditing `malay-qa-bot-rag` (`v1`/`v2`) and early `v3` prototypes surfaced five production flaws:

| # | Flaw | Observed Impact |
| :-- | :--- | :--- |
| 1 | **Linear one-shot control flow.** `encode -> query -> rerank -> generate` ran unconditionally, and early `v3` fell back to external web search (Tavily). | Poor retrieval passed straight to generation; sensitive tenant queries leaked outside the perimeter. |
| 2 | **Dense-only retrieval with fixed-width chunking.** `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)` sliced tables and statutory clauses. | Exact codes and clause numbers were lost; `Context Precision` plateaued at `0.336` in `v2`. |
| 3 | **Blocking monolith.** Models instantiated at import time, synchronous 3 to 15s requests, backend and UI coupled via `sleep 20`. | Slow tests, no token streaming, duplicated endpoint code for evaluation. |
| 4 | **Cloud lock-in versus tiny local models.** `v1` used `flan-t5-small` (`0.037` Answer Relevancy on Malay synthesis); `v2` hardcoded Gemini and Pinecone. | Could not run on-premises without rewriting the application. |
| 5 | **Brittle notebook evaluation.** Unthrottled upstream RAGAs calls on free-tier APIs hit RPM/TPM limits and produced `NaN` scores and `IndexError` failures. | No repeatable CI regression gate or cost/latency/variance observability. |

---

## 3. Solution Overview

| Pillar | `v3.2` Implementation |
| :--- | :--- |
| **Isolated `Collection` Workspaces** | Every Qdrant query and SQLite tool call filters by `collection_id`. Two demo collections ship in `data/seed_collections/` (`it_infra_sops`, `malaysian_enterprise_policy`), plus a 21-document real public manifest in `data/real_kb_manifest.json`. |
| **Provider-Agnostic Inference (`R1`)** | `LLMProviderRegistry` resolves presets for OpenAI-compatible endpoints (DeepSeek, OpenAI, OpenRouter, Groq, Together AI, vLLM, LM Studio), Anthropic (`/v1/messages`), Google Gemini (`v1beta`), and Ollama. |
| **Shared Pre-Retrieval Policy Router (`v3.2.2`–`v3.3.0`)** | `decide_conversation_action()` and `ConversationPolicyDecision` (`backend/app/agents/routing/`) run before embeddings, Qdrant search, reranking, or paid LLM calls in BOTH `Fast RAG` and `Agentic Tools`. Evaluates full utterances before stripping greeting wrappers (with Unicode normalization and BM contractions), enforces task-aware out-of-scope refusals with exact EN/BM templates (zero `direct_general` route), performs quote-aware mixed-intent splitting in either order (isolating only supported spans for downstream probing/retrieval/inference), uses authorized FTS5 metadata probing as a supporting signal, keeps prior history in lower-privilege `role="user"` `<untrusted_conversation_history>` data blocks, and handles provenance lookups against the immediately preceding assistant message with live source revalidation. |
| **Safe Acronym Retrieval Recovery (`v3.2.2`)** | `expand_retrieval_query()` (`retrieval_query.py`) expands domain acronyms (`DR`, `RTO`, `RPO`, `OT`, `WFH`, `PDPA`, `travel claim`) using whole-word boundaries across both `Fast RAG` and `Agentic Tools` and feeds expanded/rewritten queries into `CrossEncoderReranker` whenever raw scores fall below `tau_high=0.65`, keeping default `0.25`/`0.65` gates and explicit collection filters strictly intact. |
| **Owner-Funded Cost & Anti-Abuse Safeguards (`R1` + `v3.2.2`)** | Public demo uses owner-funded DeepSeek (`deepseek-flash`) so recruiters test immediately without keys or accounts. Protected by three independent layers: (1) `10/hr, 25/day` per-IP cloud quota (`1` question = `1` quota across `Fast RAG` and `Agentic Tools`, exempting local Ollama dev mode and zero-LLM deterministic turns via `RATE_LIMIT_EXEMPT_DETERMINISTIC_REPLIES=true`) with friendly `429` wait guidance and a 1-click BYOK recovery button; (2) configurable SQLite-persisted global daily spend & query caps (`GLOBAL_DAILY_SPEND_CAP_USD=0.70`, `GLOBAL_DAILY_HOSTED_QUERIES=500`); and (3) separate `60/hr` per-IP anti-abuse throttling (`ABUSE_RATE_LIMIT_EXCEEDED`, `byok_bypassable=false`, never suggesting BYOK) metered on every request. |
| **Public-Demo Security Controls (`R2` Hardening)** | `SecurityManager` enforces HMAC-SHA256 Studio Admin authentication (`HttpOnly` cookie + Bearer token, fail-closed in public demo), per-visitor `visitor_id` session scoping, read-only public demo KB (`403` on anonymous mutations/chunk dumps), outbound HTTPS + host-allowlist + DNS/IP SSRF guard on BYOK overrides, proxy-aware client IP extraction, `413` upload caps, and secret redaction in error envelopes. |
| **Multi-Format Ingestion (`R2`)** | `DoclingRapidOCRParser` behind `DocumentParserRegistry` supporting PDF, DOCX, XLSX, CSV, MD, TXT, PNG, JPG. `.xlsx` and `.csv` tables also persist in SQLite `tabular_datasets` for exact deterministic aggregation. |
| **Level 2 `Fast RAG`** | Bounded LangGraph graph (`max_retries=2`) with deterministic Python `QueryRouter`, hybrid Dense + Sparse RRF retrieval, ONNX cross-encoder 3-band confidence gate (`tau_high=0.65`, `tau_low=0.25`), LLM grader only on the ambiguous band, pre-emit `StreamingCitationGuard`, and bilingual `GracefulRefusal`. |
| **Level 3 `Agentic Tools` (`R3` + `v3.2.3`)** | `AgenticToolRunner` (`max_steps=5`) with four strictly read-only, collection-scoped tools (`list_kb_documents`, `hybrid_search`, `read_document_section`, `query_tabular_data`). Preserves structured `assistant.tool_calls` paired with matching `role="tool"` IDs, reconstructs fragmented SSE tool deltas once in the adapter, scopes DeepSeek `thinking: {"type": "disabled"}` strictly to official DeepSeek endpoints on tool turns, validates allowlisted tool names and JSON arguments before execution, and reports bounded redacted provider errors without blind `400` retries. |
| **Dual-Surface Responsive UI** | Approved warm white / soft gray / `#f5611b` orange Next.js 15 interface (`/chat` and `/studio`), verified across 14 viewports (`320px` to `1920px`, landscape, `200%` text scaling). |
| **Live Capabilities & Permission-Aware UI (`v3.2.2`)** | `GET /api/v1/capabilities` exposes a safe runtime permission view (zero secrets). `/chat` hides unavailable upload paperclip/empty-KB CTAs in read-only public demos, omits fake `Steps` pills on zero-LLM replies, keeps the post-turn-1 mobile composer compact with `visualViewport` resize and safe-area padding, and falls back gracefully when talking to older `v3.2` backends returning `404` on `/api/v1/capabilities`. |
| **Evaluation Pipeline (`R4` + `v3.2.2`)** | Standalone `eval/` CLI (zero `backend/` imports) with `LLMAsAJudge`, `DecisionModelAsJudge`, `LocalNLIVerifier`, `ConfidenceCascadeEvaluator`, plus `eval/datasets/v322_conversation_scenarios.jsonl` (300 reviewed bilingual scenarios across 14 categories with frozen semantic-group `dev` and `held_out` splits) and `eval/eval_harness/v322_suite.py`. |
| **`$0/mo` Hosting (`R5`)** | Vercel Free (frontend) + Altare Free Singapore (`linux/amd64`, `Dockerfile.altare`, embedded Qdrant + SQLite WAL on `/data`). See [Deployment-Altare.md](Deployment-Altare.md) and [Deployment-Zero-Cost.md](Deployment-Zero-Cost.md). |

### 3.1 Inference Modes & Model Provenance

- **`LOCAL_ONPREM` (`Private local`):** Ollama running `hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M` (`2.78 GB`, default) or `hf.co/empero-ai/Qwen3.8-9B-Distill-GGUF:Q4_K_M` (`5.78 GB`, high precision), selected via `LOCAL_LLM_MODEL`. Embeddings and reranking run in-process on ONNX via FastEmbed.
- **`CLOUD_API` (`Fast cloud`):** Defaults to the DeepSeek API with rolling alias `deepseek-flash`, arranged for Prefix Context Caching. Provider, base URL, and model are configurable through `CLOUD_LLM_*`.

> **Model Provenance Note:** Backend and evaluation code reference only the rolling alias `deepseek-flash`. As of Dec 2026, `deepseek-flash` resolves to **`DeepSeek-V4.1-Flash-1214`**. The historical `v3.1` 12-sample benchmark in `README.md` was recorded on `2026-12-09` when `deepseek-flash` resolved to `DeepSeek-V4.1-Flash-1017` and has not been re-run on `1214`.

---

## 4. User Stories

### Knowledge Worker & End User (`/chat`)
1. Select an isolated `Collection` (or `All collections`) before chatting, isolating explicit `Collection A -> Collection B` switches into fresh sessions while preserving unsent drafts.
2. Retrieve exact technical codes (`ERR_NVME_0x04`, `RAID-10`, `Seksyen 60D`) and conceptual answers through hybrid Dense + Sparse RRF retrieval.
3. Ask questions in English, Bahasa Melayu, or mixed BM-EN code-switching and receive grounded answers in the matching language.
4. See live agent progress and a collapsed one-line trace linking to `/studio?trace=<id>`.
5. Stream tokens in real time and press **Stop** to abort both client fetch and backend generator.
6. Click inline Verified Source pills to open the exact `ParentChunk`, `Breadcrumb`, page number, and reranker score in a desktop drawer or mobile bottom sheet.
7. Receive a deterministic bilingual `GracefulRefusal` when no supporting evidence exists in scope.
8. Compute exact sums, averages, minimums, maximums, counts, and group-by aggregations over `.xlsx`/`.csv` spreadsheets via SQLite rather than LLM arithmetic estimation.
9. Switch cleanly between **Fast RAG** and **Agentic Tools** per question.

### Workspace Owner & Public Demo Operator
10. Upload `.pdf`, `.docx`, `.xlsx`, `.csv`, `.md`, `.txt`, `.png`, or `.jpg` files with immediate `202 Accepted` tracking and SHA-256 deduplication.
11. Lock public demos into read-only KB mode (`PUBLIC_DEMO_READONLY_KB=true`) so anonymous visitors cannot upload, seed, delete, or dump raw chunks while authenticated Studio Admins retain full control.
12. Isolate anonymous public visitors so Visitor B can never list, read, rename, delete, or inject messages into Visitor A's conversations.
13. Protect `/studio` behind server-enforced HMAC-signed `STUDIO_DEV_PIN` authentication that fails closed when `PUBLIC_DEMO_MODE=true`.
14. Prevent outbound SSRF on BYOK overrides via strict HTTPS, approved host allowlists, and private/metadata IP blocking.

### Evaluation Engineer (`eval/`)
15. Benchmark `sovereign-agentic-rag` or any HTTP RAG service through `RAGTargetAdapter` without importing `backend/` code.
16. Compare generative (`LLMAsAJudge`) and discriminative (`DecisionModelAsJudge`, `LocalNLIVerifier`) judges under `BaseJudgeEvaluator -> JudgeVerdict`.
17. Measure hallucination resistance via `unanswerable_refusal` trap queries and export latency, cost, variance ($\sigma$), and Cohen's Kappa ($\kappa$) reports.

---

## 5. Non-Functional Requirements & Verified Status

| Requirement | Target | Status |
| :--- | :--- | :--- |
| Infrastructure hosting cost | `$0/mo` | Vercel Free + Altare Free Singapore + embedded Qdrant (free GHCR image builds via GitHub Actions) |
| Local memory footprint | Stable on 16 GB RAM CPU-only host | Verified (`Qwen3.8-4B-Distill` Q4_K_M + ONNX FastEmbed) |
| Hosted LLM spend protection | Bounded per visitor IP | Configured at 10/hour and 25/day. Verify deployed proxy behavior separately. |
| Public demo security controls | Studio auth, visitor isolation, read-only KB, SSRF block, 413 cap | Verified (`backend/tests/test_r2_security_hardening.py`) |
| Responsive UI/UX | Zero horizontal overflow across phone, tablet, desktop | Verified across 14 Playwright viewports (`320px` to `1920px` + landscape + `200%` zoom) |
| Automated test coverage | Green across backend, eval, and frontend | `428/428` passing on `main @ 0d0f860` (`335` backend, `53` eval, `40` frontend; CI run `52309009324`) |

---

## 6. Out of Scope & Deferred

- Paid managed vector databases beyond optional Qdrant Cloud Free Forever or local Docker/embedded Qdrant.
- External web-search fallbacks that would send tenant queries outside the workspace perimeter.
- Default GPU vision OCR (`PaddleOCR-VL-1.6` remains an optional GPU seam in `DocumentParserRegistry`).
- Enterprise OAuth2/OIDC SSO and multi-organization RBAC (public demos use signed anonymous visitor isolation + Studio Admin PIN auth).
- Multi-replica horizontal scaling (PostgreSQL, Redis-backed rate limits, external worker queues).
- Live paid benchmark execution of `DecisionModelAsJudge` on `golden_dataset_v32_multiformat.jsonl` (contract-verified via mocked HTTP transports; requires user API keys at runtime).

## Acceptance scenarios for v3.2.2 / v3.2.3

| User | Task | Observable outcome |
| --- | --- | --- |
| First-time visitor | Ask Rara `"What can you help me with?"` or `"hello. tell me about your definitive capabilities."` | Return a concise bilingual introduction with accurate dynamic counts and workspace examples, 0 retrieval/LLM calls, 0 hosted quota, and no upload prompt |
| Analyst | Run `Agentic Tools` on DeepSeek with single or multi-tool calls (`list_kb_documents` + `hybrid_search`) | Complete without HTTP `400`, emit verified citations, and charge exactly 1 hosted query quota while settling total tokens across turns |
| Policy reader | Add a greeting to an overtime question | Preserve the factual intent and cite permitted evidence or ask for missing context |
| Operator | Compare a wrong answer with its source | Inspect the trace and identify the stage where evidence was lost |
| Evaluator | Replay two saved examples offline | Produce a report without a server or provider key |

A browser preview proves frontend compatibility only. Record backend revision and a physical-device check separately. [Capture guide](Visual-Evidence.md)
