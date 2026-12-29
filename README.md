<h1 align="center">Sovereign Agentic RAG</h1>
<p align="center"><strong>Bilingual document search with answers you can check against the source.</strong></p>

<p align="center">
  <a href="https://github.com/amirulhazym/sovereign-agentic-rag/actions/workflows/ci.yml"><img alt="Main CI" src="https://img.shields.io/github/actions/workflow/status/amirulhazym/sovereign-agentic-rag/ci.yml?branch=main&amp;label=CI" /></a>
  <a href="#how-it-works"><img alt="FastAPI and Next.js" src="https://img.shields.io/badge/FastAPI-Next.js-183153" /></a>
  <a href="#product-tour"><img alt="English and Bahasa Melayu" src="https://img.shields.io/badge/English-Bahasa%20Melayu-C24B14" /></a>
  <a href="eval/"><img alt="Evaluation CLI" src="https://img.shields.io/badge/Evaluation-rag--eval-116860" /></a>
</p>

<p align="center">
  <strong><a href="https://sovereign-agentic-rag.vercel.app/chat">Try the demo ↗</a></strong> ·
  <a href="#overview">Overview</a> · <a href="#product-tour">Product tour</a> ·
  <a href="#how-it-works">Architecture</a> · <a href="#engineering-results">Benchmarks</a> ·
  <a href="#run-locally">Quickstart</a> · <a href="#whats-changed">What's changed</a> ·
  <a href="#explore-the-repository">Docs</a>
</p>

## Overview

**How much data can we afford to lose, and how quickly must service return?** The disaster recovery runbook gives two different time limits. Ask in English, Bahasa Melayu or both, then open the citation to see which limit applies. A follow-up like "What about Tier-3?" tests whether the assistant keeps the right context.

**Rara** is a specialized bilingual workspace document assistant with bounded Agentic RAG capabilities. It supports natural conversation within strict scope (greetings, introductions, wellbeing, gratitude, capability help, clarification, source follow-ups, grounded transformations, and document-grounded questions) while deterministically refusing unrelated general-purpose tasks such as trivia, creative writing, birthday wishes, unrelated coding, or personal interview coaching.

I built the chat interface, retrieval workflows, and evaluation tools around verifiable enterprise answers. **Fast RAG** searches and ranks passages. **Agentic Tools** can also read sections or calculate results from tables. Operators can inspect execution traces in **Developer Studio**. The same application runs local inference via Ollama and hosted inference via DeepSeek or approved BYOK keys. The separate [evaluation CLI](eval/) replays saved answers across independent judges.

![Agentic RAG showing a document answer alongside its original source passage (v3.2 interface)](docs/screenshots/chat-evidence-drawer-v32.png)

| What I built | What I measured |
| --- | --- |
| A shared pre-retrieval policy router for both retrieval modes | Handles EN/BM/rojak social turns and mixed-scope requests locally with zero LLM calls, isolating only supported document clauses for retrieval. |
| A local inference path alongside hosted DeepSeek | Historical `v3.0` -> `v3.1` local median answer time fell from 310.56 s to 24.63 s; cloud inference measured 4.23 s on the same historical study. |
| A bounded Agentic Tools runner with cumulative token budgets | Enforces input-aware preflight checks (messages, tool schemas, safety margin) before every call including final synthesis, and tracks partial/missing usage conservatively. |
| A separate evaluation CLI (`rag-eval`, `v0.2.0`) | Historical `cba6ae6` pilot: two decision pipelines matched 36/36 control labels after policy rules (33/36 raw model choices each). |
| A mobile chat workspace and PIN-gated Studio console | 14 viewport sizes checked in `v3.2.2` Chromium emulation; physical handheld keyboard testing remains open. |

## Product tour

### Start with a question you can verify

The public workspace includes four sample documents across IT infrastructure and Malaysian enterprise policy. No account or personal API key is required for the hosted path while quota is available. The sample policies are illustrative.

> **What are the RPO and RTO targets for Tier-1 Critical workloads?**

Open page 1 of the [disaster recovery runbook](data/seed_collections/it_infra_sops/disaster_recovery_failover_runbook.md). The recovery point objective limits acceptable data loss to **<= 5 minutes**. The recovery time objective limits recovery time to **<= 15 minutes**. Tier-3 Cold Archive specifies **7 days** RPO and **24 hours** RTO. Reversing either inequality changes the meaning.

| Then try | What to inspect |
| --- | --- |
| "hai. introduce sikit pasal kau" | Rara gives a concise bilingual introduction with zero document search, zero LLM calls, and zero hosted quota consumption. |
| "What about Tier-3?" | Does the follow-up retain the runbook and the comparison context? |
| "Terangkan perbezaan RPO dan RTO dalam Bahasa Melayu." | Do the units and limits survive translation? |
| "What's the capital of Japan and what is our public holiday overtime rate?" | Answers the supported OT question with HR Policy citations and separately refuses the trivia request without answering it. |
| "Where did you get that?" | Targets the immediately preceding turn instead of leaking stale citations after a social or refusal reply. |

![Chat home with collection picker, inference selector and example questions (v3.2 interface)](docs/screenshots/chat-workspace-v32.png)

### Choose how to search and where to run the model

| Control | Use it for | Trade-off |
| --- | --- | --- |
| **Fast RAG** | Direct lookup, summary, translation, or follow-up | Bounded LangGraph workflow with up to two rewrite retries. |
| **Agentic Tools** | Inspecting several sections or aggregating a table | Up to five bounded tool steps with cumulative input-aware token preflight. Requires a tool-capable provider. |
| **Private local** | Processing documents on your own host with Ollama | Requires local model weights, memory, and compute. The hosted public demo does not run Qwen. |
| **Fast cloud** | Trying the demo with managed DeepSeek or an approved user key | Relevant text goes to the chosen provider. Provider charges and limits may apply. |

Fast RAG and Agentic Tools control the search strategy. Private local and Fast cloud control inference. For confidential data, verify the entire local configuration (including OCR and provider settings) before ingestion.

### Mobile and Developer Studio

| Start a conversation (v3.2) | Compare recovery targets (v3.2.2) |
| :---: | :---: |
| ![Mobile home](docs/screenshots/chat-mobile-v32.png) | ![Mobile comparison of recovery targets](docs/screenshots/chat-mobile-v322-dr-matrix.png) |

Wide tables scroll inside the answer. On mobile, citations open in a bottom sheet so the reader can return to the same line of conversation. Screenshots carry their original release labels because newer live captures are tracked separately in [Visual-Evidence.md](docs/Visual-Evidence.md).

**Inside Studio**, an authorized operator can reproduce a question, inspect its retrieval attempts, and compare the result with original chunks. Public visitors do not need Studio access.

![Developer Studio playground and execution timeline (v3.2 interface)](docs/screenshots/studio-playground-v32.png)

| Knowledge base (v3.2) | Runtime health (v3.2) |
| --- | --- |
| ![Documents, ingestion state and chunk inspector](docs/screenshots/studio-kb-v32.png) | ![Provider and parser health](docs/screenshots/studio-runtime-health-v32.png) |

[Interface guide](docs/Design-System.md) · [Frontend development](frontend/README.md) · [Screenshot coverage](docs/Visual-Evidence.md)

## From the first prototype to this system

The [earlier Malay QA prototype](https://github.com/amirulhazym/malay-qa-bot-rag) used a linear search-and-generate flow. Its limitations shaped the current design.

| Problem I encountered | Engineering decision | How to check it |
| --- | --- | --- |
| Paragraphs matched topics while dropping headings or table rows. | Search smaller child chunks, then recover the parent section and breadcrumb. | Compare a hit in Studio with the cited page. |
| Dense similarity alone struggled with exact codes and acronyms. | Fuse semantic and sparse rankings, rerank parents, and expand acronyms safely below confidence thresholds. | Compare raw and expanded queries in the trace. |
| Greetings triggered search while factual questions with greetings could skip it. | Evaluate full utterances before stripping wrappers, enforce task-aware scope checks, and split mixed requests. | Inspect [conversation_router.py](backend/app/agents/conversation_router.py) and [routing/](backend/app/agents/routing/). |
| Out-of-scope refusals or budget stops flashed misleading "0 verified matches" UI cards. | Use one shared outcome selector across live SSE, final events, and reloaded history. | Inspect [turn-outcome.ts](frontend/src/lib/turn-outcome.ts). |
| Generating fresh answers during each judge run made comparisons unreliable. | Record answers once and replay identical inputs across independent evaluators. | Run the [offline example](eval/README.md). |

## How it works

### Technology stack

| Layer | Implementation | Responsibility |
| --- | --- | --- |
| Browser | Next.js 15 App Router, React, TypeScript, Tailwind CSS | Chat, typed response segments, citations, Studio, and streamed updates |
| API | Python 3.11, FastAPI, Pydantic v2, server-sent events | Validation, visitor ownership, quota enforcement, and response streaming |
| Orchestration | LangGraph and bounded `AgenticToolRunner` | Single policy routing, retrieve, inspect, retry, token ledger, generate, or refuse |
| Ingestion | Docling, RapidOCR, spreadsheet and text parsers | Read PDF, DOCX, XLSX, CSV, Markdown, TXT, PNG, and JPEG |
| Search | FastEmbed, ONNX Runtime, BGE-M3, BM25, Qdrant, BGE reranker, SQLite FTS5 | Hybrid retrieval, RRF fusion, reranking, and metadata lexical probing |
| Persistence | SQLite WAL and embedded Qdrant | Nullable sessions, provenance, typed segments, tables, traces, spend ledger, and vectors |
| Inference | Ollama, DeepSeek, and provider adapters | Local Qwen, owner-funded cloud, adaptive reasoning, and approved BYOK |
| Evaluation | Independent Python CLI (`rag-eval` `v0.2.0`) | Replay or HTTP comparisons outside the serving process |
| Delivery | Docker, GHCR, Altare Singapore, Vercel, and GitHub Actions | Pinned `linux/amd64` API image, frontend build, and CI checks |

### System map

[![System architecture from chat to sources, Studio and evaluation (v3.4.0)](docs/diagrams/architecture.svg)](docs/diagrams/architecture.svg)

[Compact Eraser source](docs/diagrams/compact.eraser.txt) · [Detailed Eraser source](docs/diagrams/system.eraser.txt)

<details>
<summary>Expand the numbered walkthrough (historical v3.2 overview map)</summary>

[![Query routing, indexing, tool execution, Studio and offline evaluation](docs/diagrams/system.svg)](docs/diagrams/system.svg)

[Open full size](docs/diagrams/system.svg) · [Editable Eraser architecture](docs/diagrams/system.eraser.txt) · [Explore the three detailed maps](docs/diagrams/README.md)

</details>

### 1. Turn documents into searchable evidence

![Ingestion path from authorized upload through parsing to SQLite and Qdrant](docs/diagrams/ingest.svg)

Accepted uploads enter background processing with SHA-256 deduplication. Parsers preserve page and section hierarchy, linking compact searchable children to full parent passages. SQLite also keeps structured spreadsheet rows for exact read-only calculations and maintains a lightweight FTS5 metadata/heading index (`workspace_docs_fts`) with automatic `LIKE` fallback. Qdrant indexes dense (`BAAI/bge-m3`) and sparse (`Qdrant/bm25`) vectors scoped by `collection_id`.

### 2. Route, enforce policy, retrieve, and answer

![Main factual path through the conversation router, evidence checks and streamed citations](docs/diagrams/answer.svg)

1. **Access and validation.** Resolve signed `visitor_id`, enforce abuse throttling (`60/hr` per IP), and fail closed on invalid BYOK outbound URLs before routing.
2. **Pre-retrieval policy.** `decide_conversation_action()` and `ConversationPolicyDecision` handle EN/BM/rojak social replies, identity, capability help, workspace metadata, out-of-scope refusals, security blocks, and quote-aware mixed-intent splitting with zero LLM calls when no evidence is needed.
3. **Evidence and execution.** One backend decision selects `Fast RAG` (`max_retries=2`), `Agentic Tools` (`max_steps=5`, 4 read-only tools), or grounded transformation. Excluded mixed clauses and prior scope refusals are filtered out before history compression and inference.
4. **Budget, reasoning, and citations.** `TokenBudgetLedger` reserves estimated input (including tool schemas and continuation data) plus capped output before every Agentic call including final synthesis. Historical conversation stays in lower-privilege `role="user"` `<untrusted_conversation_history>` data blocks so `role="system"` stays server-controlled while keeping provider reasoning continuation safe. Adaptive reasoning applies per provider (`reasoning_policy.py`) without persisting or exposing hidden `reasoning_content`.
5. **Typed outcomes.** Streamed and reloaded UI share `resolveTurnOutcome()`, distinguishing `verified_claim`, `retrieved_reference`, `grounded_transform`, `social_text`, `product_metadata`, `partial_refusal`, `insufficient_evidence`, `budget_exhausted`, and `technical_error`.

[Routing code](backend/app/agents/conversation_router.py) · [Policy contract](backend/app/agents/routing/decision_contract.py) · [Token ledger](backend/app/agents/token_budget.py) · [Tool runner](backend/app/agents/agentic_runner.py) · [Full architecture](docs/Architecture.md)

### 3. Evaluate saved answers independently

![Evaluation path from a frozen sample through two decision calls to a verdict and optional escalation](docs/diagrams/evaluate.svg)

The standalone [evaluation package](eval/) (`v0.2.0`) replays recorded traces or calls HTTP endpoints without importing `backend/`. Formal `v3.3.0` evaluation has **not** been executed yet and remains on hold pending separate owner authorization.

[Explore the three maps offline](docs/diagrams/Explore.html) · [Diagram sources and rendering guide](docs/diagrams/README.md)

## Engineering results

> **Provenance note:** All benchmark tables below are **historical runs** preserved on their original revisions (`v3.2.2`, `v3.0`->`v3.1`, and `cba6ae6`). They are **not** `v3.3.0` benchmark results. Automated unit/integration tests are reported separately under [Verification and open work](#verification-and-open-work).

### Historical local conversation regression study (`v3.2.2`)

The same Windows workstation ran both revisions with real ONNX retrieval, embedded Qdrant, and a stubbed language model (68 cases, 25 held-out).

| Measurement | Earlier release | v3.2.2 |
| --- | ---: | ---: |
| Correct routing decisions | 26/68 | **59/68** |
| Held-out routing decisions | 14/25 | **24/25** |
| Factual questions sent to a direct reply | 6/33 | **0/33** |
| Answerable questions refused | 10/33 | 8/33 |
| Read-only visitors advised to upload | 29 | **0** |
| Median latency, 67 timed cases | 8.83 s | **3.59 s** |
| 95th percentile latency | 13.78 s | **32.41 s** |
| Peak process RSS | 2,533 MiB | 2,563 MiB |

<details>
<summary><strong>Historical local and cloud inference study · v3.0 to v3.1</strong></summary>

Recorded on a 16 GB CPU workstation against an earlier DeepSeek Flash snapshot.

| Metric | `v3.0` Baseline (`LOCAL_ONPREM` CPU) | `v3.1` Upgraded (`LOCAL_ONPREM` CPU) | `v3.1` Upgraded (`CLOUD_API` `deepseek-flash`) |
| :--- | :---: | :---: | :---: |
| **Median Answerable Latency** | `310.56s` | **`24.63s`** (**`12.6x` faster**) | **`4.23s`** (**`73.4x` faster**) |
| **Headline BM-EN OT Query (`auto`)** | `310.56s` (`0` citations) | **`38.69s`** (`1` verified citation) | **`5.79s`** (`1` inline citation, **`72.0%` prefix cache hit**) |
| **Direct Greeting (`Hai, apa khabar?`)** | `~25s+` (LLM router) | **`5.29s`** (`0ms` deterministic router) | **`0.67s`** (`TTFT 579ms`, `0` retrieval calls) |
| **DeepSeek Prefix Context Cache Hit** | Not verified live | Local Ollama KV prefix cache | **`1,536 to 2,176` tokens/req (`72% to 84%` hit rate)** |

[Cloud evaluation](eval/reports/benchmark_report_v31_cloud.md) · [Local evaluation](eval/reports/benchmark_report_v31_local.md) · [NLI evaluation](eval/reports/benchmark_report_v31_nli.md)

</details>

### Historical decision-judge pilot (`cba6ae6`, 21 Dec 2026)

12 EN/BM/mixed control fixtures (3 positive, 9 negative) repeated three times. Both decision models caught the reversed inequality (`<=` vs `>=`) that lexical overlap missed.

| Evaluator | Correct final decisions by run | Total | Median | USD for 36 decisions |
| --- | --- | ---: | ---: | ---: |
| Local lexical baseline | 11 / 11 / 11 | 33/36 | <1 ms | 0 |
| Gemini Decision 2 | 12 / 12 / 12 | **36/36** | 1.12 s | 0.004475 reported |
| TypeSafe JEV-1.16 | 12 / 12 / 12 | **36/36** | 1.11 s | 0.001238 reported |
| DeepSeek Flash | 11 / 11 / 12 | 34/36 | 2.02 s | 0.025183 estimated |
| Gemini then DeepSeek | 12 / 12 / 11 | 35/36 | 3.02 s | 0.026526 mixed |
| JEV then DeepSeek | 11 / 11 / 11 | 33/36 | 2.84 s | 0.020209 mixed |

[Detailed results and limitations](docs/Benchmark-Notes.md) · [Evaluation design](docs/Eval-Subproject.md) · [Recalculate from exported results](eval/analysis/README.md)

## Deployment and data boundaries

| | Public demo (reference configuration) | Local / enterprise installation |
| --- | --- | --- |
| Interface | Vercel Hobby | Next.js on your host |
| API and storage | Altare Singapore, single worker, embedded Qdrant + SQLite WAL (`/data`) | Docker Compose or configured local services |
| Inference | DeepSeek or approved BYOK hosts | Ollama Qwen or configured cloud provider |
| Documents | Read-only for anonymous visitors | Writable when authorized |
| Limits | Configurable demo limits: `10/hr`, `25/day` per IP; `60/hr` abuse; `500/day` & `$0.70/day` global | Configurable per deployment policy |

These public-demo quotas are owner-specific cost safeguards rather than universal enterprise requirements. Signed visitor sessions isolate anonymous conversations, Studio routes require HMAC-signed server auth, and public BYOK destinations enforce HTTPS host allowlists. These controls do not provide organizational SSO or multi-tenant RBAC. [Hosting costs](docs/Deployment-Zero-Cost.md) · [Deployment and rollback](docs/Deployment-Altare.md)

## Run locally

The `v3.4.0` release candidate builds on `v3.3.0` (`main` @ `6f9463b`) with monotonic stage-span telemetry, split preflight/metered billing, provider-neutral hybrid semantic intent interpretation, bounded pending clarification state (fixing repeated OPR clarification loops), dynamic authorized workspace discovery, role-aware Public Read-Only Studio, fair multi-collection interleaving with honest fallback traces, server-derived `AccessContext`, durable SQLite ingestion jobs, and feature-flagged optional Redis and Neo4j adapters (both `OFF` by default).

```bash
git clone https://github.com/amirulhazym/sovereign-agentic-rag.git
cd sovereign-agentic-rag
cp .env.example .env
```

For local Ollama inference, pull the configured model (cloud-only users can configure server-side API keys in `.env` instead):

```bash
ollama pull hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M
docker compose up --build -d
curl -fsS http://localhost:8000/ready
```

Seed the built-in sample documents on a writable local installation:

```bash
curl -fsS -X POST http://localhost:8000/api/v1/collections/seed
```

Open [Chat](http://localhost:3000/chat), [Developer Studio](http://localhost:3000/studio), or the [API reference](http://localhost:8000/docs).

### Evaluate without a server or API key

```bash
cd eval
python -m pip install -e .
rag-eval --dataset examples/generic_dataset.jsonl --trace-file examples/generic_recorded_trace.jsonl --judges local_nli --jev-backend lexical --runs 2
```

[Setup, tests and provider selection](eval/README.md)

## Verification and open work

Automated software tests verify code behavior and contracts on **`v3.4.0` RC** (stacked draft PRs `#11`-`#14`, not yet merged to `main`). They are **not** 463 RAG answer-quality evaluations.

| Check | Evidence | Result |
| --- | --- | --- |
| Automated local suite (`v3.4.0` RC) | Full Backend, Eval software, Frontend & Playwright checks | **463 tests passed**: backend (`366`, `ruff` clean), eval (`53`, `ruff` clean), frontend (`44` across 13 files, `tsc` + `eslint` + `next build` clean) |
| Responsive & accessibility UI (`v3.4.0` RC) | Headless Chromium Playwright across 6 viewports/zooms (`320`, `390`, `768`, `1440`, `844x390`, `200%` text zoom) | `0px` horizontal overflow, `0` console errors, `0` failed network requests; verified dynamic discovery, grounded SSE, honest trace badge, and Public Read-Only Studio without Admin PIN |
| Zero-cost local Ollama Qwen smoke (`v3.4.0` RC) | `http://localhost:11434/v1` (`Qwen3.8-4B-Distill-GGUF`, `$0.00` cloud spend) | Probe `ok=True` (`295.8 ms`), grounded streaming synthesis verified (`2.0x` + citation), strict semantic schema safely degraded on extra-key output without crashing |
| Active production deployment (`v3.3.0`, unchanged) | [`/health`](https://agentic-rag-api.go.altare.global/health) · [`/ready`](https://agentic-rag-api.go.altare.global/ready) · [`/api/v1/capabilities`](https://agentic-rag-api.go.altare.global/api/v1/capabilities) | Currently serves `3.3.0` (`sha256:b9f406925350`); `v3.4.0` deployment awaits separate owner approval |

**Open work and honest limitations:**
- **Live Redis & Neo4j containers:** `UNVERIFIED` on the development workstation (Docker absent on host); all queue, distributed quota fail-closed, provenance traversal, revocation, and outage contracts were verified via deterministic in-process fakes (`REDIS_ENABLED=false` and `GRAPH_RAG_ENABLED=false` by default).
- **PostgreSQL adapter:** Portability plan documented in [Deployment-PostgreSQL-Plan.md](docs/Deployment-PostgreSQL-Plan.md); NOT shipped or live-tested against PostgreSQL yet.
- **Production wall-clock retrieval latency:** Step 7's 10-repetition warm local benchmark verified single-embed reuse, conditional 2nd-pass reranking, round-robin fairness, and memoization under synthetic latencies; real Altare container ONNX wall-clock timings require post-merge measurement.
- **Formal evaluation & physical handheld testing:** Formal `v3.4.0` evaluation remains on hold pending separate owner authorization, and physical iOS/Android virtual-keyboard checks remain open alongside isolated backup restore rehearsal before rollout.

## What's changed

Detailed release notes live in [CHANGELOG.md](CHANGELOG.md).

| Version | Milestone | Key improvements |
| :--- | :--- | :--- |
| **`3.4.0` (RC)** | Conversational intelligence, Public Studio, fair retrieval & durable ingestion ([PR #11](https://github.com/amirulhazym/sovereign-agentic-rag/pull/11)-[PR #14](https://github.com/amirulhazym/sovereign-agentic-rag/pull/14)) | Monotonic `StageSpan` telemetry, atomic metered preflight (`usage_id`), hybrid `SemanticIntentInterpreter`, persistent `pending_clarifications` & OPR/contact guardrails, dynamic `/api/v1/workspace/discovery`, visitor-safe `/api/v1/studio/public/*`, fair round-robin multi-collection retrieval & honest fallback UI (`V331-F02`), `AccessContext`, durable SQLite `ingestion_jobs`, and optional default-OFF Redis & Neo4j adapters (`463` automated tests). |
| **`3.3.0`** | Conversational policy, bounded budget, typed outcomes ([PR #7](https://github.com/amirulhazym/sovereign-agentic-rag/pull/7), [PR #9](https://github.com/amirulhazym/sovereign-agentic-rag/pull/9)) | Modular EN/BM/rojak routing, quote-aware mixed-intent splitting, FTS5 metadata probe, untrusted-history isolation, cumulative `TokenBudgetLedger`, adaptive reasoning, 9 typed `ResponseSegment`s, unified `turn-outcome.ts`, nullable sessions & provenance (`428` automated tests). |
| **`3.2.3`** | Agentic Tools protocol & capability routing ([PR #5](https://github.com/amirulhazym/sovereign-agentic-rag/pull/5), [PR #6](https://github.com/amirulhazym/sovereign-agentic-rag/pull/6)) | Structured `assistant.tool_calls` / `role="tool"` replay, fragmented SSE tool delta accumulation, DeepSeek thinking scoping, bounded EN/BM capability help routing (`277` tests). |
| **`3.2.2`** | Conversational reliability & public demo UX ([PR #1](https://github.com/amirulhazym/sovereign-agentic-rag/pull/1)–[PR #4](https://github.com/amirulhazym/sovereign-agentic-rag/pull/4)) | Shared pre-retrieval router, `Rara` persona, `/api/v1/capabilities`, acronym expansion, `60/hr` anti-abuse split, OpenRouter Decisions v1 in `eval/`, GHCR build workflow. |
| **`3.2.0`** | Multi-format ingestion, Agentic Tools & hosting | `LLMProviderRegistry`, BYOK + SSRF guard, Studio PIN auth, visitor isolation, Docling/RapidOCR, SQLite tabular queries, Level 3 `AgenticToolRunner`, Altare Singapore deployment. |
| **`3.1.1`** | Multi-turn intent & stream recovery | `Auto` cross-collection fallback, SSE recovery card, collapsed trace pill, live `/chat` <-> `/studio` sync. |
| **`3.1.0`** | Dual-surface UI & decoupled eval | `/chat` + `/studio` split, DeepSeek prefix context caching, 3-judge cascade evaluation pipeline, GitHub Actions CI. |
| **`3.0.0`** | Initial foundation | FastAPI lifespan wiring, async SQLite parent-child store, Qdrant hybrid RRF, FastEmbed ONNX, LangGraph `StateGraph`, bilingual `GracefulRefusal`. |

## Explore the repository

| Goal | Guide |
| --- | --- |
| Release history | [CHANGELOG.md](CHANGELOG.md) |
| Understand product boundaries | [Requirements](docs/PRD.md) · [Glossary](GLOSSARY.md) |
| Trace a request or inspect storage | [Architecture](docs/Architecture.md) |
| Work on chat and Studio | [Frontend setup](frontend/README.md) · [Design system](docs/Design-System.md) · [Visual evidence](docs/Visual-Evidence.md) |
| Replay an evaluation without API keys | [Evaluation quickstart](eval/README.md) · [Metric definitions](docs/Eval-Subproject.md) · [Pilot notes](docs/Benchmark-Notes.md) |
| Operate the demo | [Hosting and costs](docs/Deployment-Zero-Cost.md) · [Altare rollout & rollback](docs/Deployment-Altare.md) · [PostgreSQL portability plan](docs/Deployment-PostgreSQL-Plan.md) |
| Contribute and run checks | [Engineering guide](AGENTS.md) |

Built by [Amirulhazym](https://github.com/amirulhazym) · [Earlier Malay QA prototype](https://github.com/amirulhazym/malay-qa-bot-rag)
