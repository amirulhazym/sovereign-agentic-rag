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
  <a href="#run-locally">Quickstart</a> · <a href="#explore-the-repository">Docs</a>
</p>

## v3.3.0 release notes

Rara handles greetings and workspace help locally in English and Bahasa Melayu. When a request mixes a document question with an unrelated task, the supported question goes to retrieval. The conversation still displays the original request. Follow-up inference uses the supported context.

Agentic Tools reserves estimated input and capped output before each model call, including final synthesis. When a provider omits part of its usage report, the corresponding estimate stays charged to the request budget. The UI distinguishes a scope decision from insufficient evidence and budget exhaustion.

Check the deployed backend version via `/health` and `/api/v1/capabilities`. The v3.2.3 evidence below describes the earlier release. Before upgrading an existing database, back up the entire persistent volume, including SQLite and Qdrant. Verify the new schema, document counts and session isolation before accepting traffic.

## Overview

**How much data can we afford to lose, and how quickly must service return?** The disaster recovery runbook gives two different time limits. Ask in English, Bahasa Melayu or both, then open the citation to see which limit applies. A follow-up like “What about Tier-3?” tests whether the assistant keeps the right context.

I built the chat interface, retrieval workflows and evaluation tools around that kind of question. **Fast RAG** searches and ranks passages. **Agentic Tools** can also read a section or calculate a result from a table. Rara handles questions about the workspace directly. Operators can inspect the retrieval trace in **Developer Studio**.

The same application supports local inference with Ollama and hosted inference with DeepSeek. The [evaluation CLI](eval/) replays saved answers so I can test whether a judge catches errors as small as a reversed inequality.

![Agentic RAG showing a document answer alongside its original source passage](docs/screenshots/chat-evidence-drawer-v32.png)

| What I built | What I measured |
| --- | --- |
| A shared conversation router for two retrieval modes | On 12 paired prompts, adding “Hi” incorrectly bypassed search in 9 cases before the fix and 0 after. |
| A local inference path alongside hosted DeepSeek | Historical local median answer time fell from 310.56 s to 24.63 s on the project benchmark. Cloud inference took 4.23 s on the later comparison. |
| A separate evaluation CLI that replays the same answers across judges | Two decision pipelines matched all 36 control labels after policy checks. Raw model choices matched 33/36 each. |
| A mobile chat workspace and an authenticated diagnostic console | 14 viewport sizes checked in browser emulation. Physical keyboard testing remains open. |



## Product tour

### Start with a question you can verify

The public workspace includes four sample documents across IT infrastructure and Malaysian enterprise policy. No account or personal API key is required for the hosted path while quota is available. The sample policies are illustrative.

> **What are the RPO and RTO targets for Tier-1 Critical workloads?**

Open page 1 of the [disaster recovery runbook](data/seed_collections/it_infra_sops/disaster_recovery_failover_runbook.md). The recovery point objective limits acceptable data loss to **5 minutes**. The recovery time objective limits recovery time to **15 minutes**. Reversing either inequality changes the meaning.

| Then try | What to inspect |
| --- | --- |
| “What about Tier-3?” | Does the follow-up retain the runbook and the comparison context? |
| “Terangkan perbezaan RPO dan RTO dalam Bahasa Melayu.” | Do the units and limits survive translation? |
| “Berapa kadar OT pada cuti umum?” | Open the [employment policy](data/seed_collections/malaysian_enterprise_policy/hr_employment_and_overtime_policy_my.md) and check the relevant conditions. |
| “What can you do?” / “What can you help me with?” | On v3.2.3, Rara gives a bilingual workspace introduction with dynamic counts without searching documents, calling a model, or consuming hosted quota. |

![Chat home with collection picker, inference selector and example questions](docs/screenshots/chat-workspace-v32.png)

### Choose how to search and where to run the model

| Control | Use it for | Trade-off |
| --- | --- | --- |
| **Fast RAG** | A direct lookup, summary or follow-up | Bounded LangGraph workflow with up to two retries. A difficult query can still take longer than a direct hit. |
| **Agentic Tools** | Inspecting several sections or aggregating a table | Up to five steps. Requires a provider that can use the available tools. |
| **Private local** | Processing documents on your own host with Ollama | Requires local model weights, memory and compute. The hosted demo does not run Qwen. |
| **Fast cloud** | Trying the demo with managed DeepSeek or a supported user key | Relevant text goes to the chosen provider. Provider charges and limits may apply. |

Fast RAG and Agentic Tools control the search strategy. Private local and Fast cloud control inference. For confidential data, verify the entire local configuration, including OCR and provider settings, before ingestion.

### Mobile and Developer Studio

| Start a conversation | Compare recovery targets |
| :---: | :---: |
| ![Mobile home](docs/screenshots/chat-mobile-v32.png) | ![Mobile comparison of recovery targets](docs/screenshots/chat-mobile-v322-dr-matrix.png) |

Wide tables scroll inside the answer. On mobile, citations open in a bottom sheet so the reader can return to the same line of conversation. The desktop and welcome screenshots show the v3.2 interface.

**Inside Studio** an authorized operator can reproduce a question, inspect its retrieval attempts and compare the result with the original chunks. The public visitor does not need Studio access.

![Developer Studio playground and execution timeline](docs/screenshots/studio-playground-v32.png)

| Knowledge base | Runtime health |
| --- | --- |
| ![Documents, ingestion state and chunk inspector](docs/screenshots/studio-kb-v32.png) | ![Provider and parser health](docs/screenshots/studio-runtime-health-v32.png) |

[Interface guide](docs/Design-System.md) · [Frontend development](frontend/README.md) · [Screenshot coverage](docs/Visual-Evidence.md)

## From the first prototype to this system

The [earlier Malay QA prototype](https://github.com/amirulhazym/malay-qa-bot-rag) used a linear search-and-generate flow. Its limitations shaped the current design.

| Problem I encountered | Engineering decision | How to check it |
| --- | --- | --- |
| A paragraph could match the topic and still omit the relevant heading or table row. | Search smaller child chunks, then recover the parent section and breadcrumb. | Compare a hit in Studio with the cited page. |
| Dense similarity alone struggled with exact identifiers and acronyms. | Fuse semantic and keyword rankings, rerank parents and expand ambiguous terms when confidence is low. | Compare the raw and expanded DR queries in the trace. |
| “Hello bot” triggered search while “Hi, what is overtime?” could skip it. | Strip greeting wrappers, classify the remaining intent, and consult actual workspace permissions. | Run the [conversation suite](eval/datasets/v322_conversation_scenarios.jsonl). |
| A generated answer could cite a real document yet reverse its numeric condition. | Evaluate the claim against evidence separately from checking the filename. | Inspect the [reversed inequality control](eval/datasets/v322_control_fixtures.jsonl). |
| Generating fresh answers during each judge run made comparisons difficult. | Record answers once and replay the same inputs across evaluators. | Run the [offline example](eval/README.md). |

## How it works

### Technology stack

| Layer | Implementation | Responsibility |
| --- | --- | --- |
| Browser | Next.js 15 App Router, React, TypeScript, Tailwind CSS | Chat, Markdown tables, citations, Studio and streamed updates |
| API | Python 3.11, FastAPI, Pydantic v2, server-sent events | Validation, visitor ownership, quota enforcement and response streaming |
| Orchestration | LangGraph and a bounded tool runner | Route, retrieve, inspect, retry, generate or decline |
| Ingestion | Docling, RapidOCR, spreadsheet and text parsing | Read PDF, DOCX, XLSX, CSV, Markdown, TXT, PNG and JPEG |
| Search | FastEmbed, ONNX Runtime, BGE-M3, BM25, Qdrant, BGE reranker | Hybrid retrieval, reciprocal rank fusion and passage scoring |
| Persistence | SQLite WAL and Qdrant | Parent text, tables, chats, traces, spending ledger and vector indexes |
| Inference | Ollama, DeepSeek and provider adapters | Local Qwen, owner-funded cloud and optional BYOK |
| Evaluation | Python CLI, HTTP or JSONL adapters, OpenRouter Decisions, DeepSeek and local verifiers | Reproducible comparisons outside the serving process |
| Delivery | Docker, GHCR, Altare Singapore, Vercel and GitHub Actions | Independently versioned API image, frontend build and CI checks |

### System map

[![System architecture from chat to sources, Studio and evaluation](docs/diagrams/architecture.svg)](docs/diagrams/architecture.svg)

[Compact Eraser source](docs/diagrams/compact.eraser.txt) · [Detailed Eraser source](docs/diagrams/system.eraser.txt)

<details>
<summary>Expand the numbered walkthrough</summary>


Start at **01**. A question about Rara takes the direct route to **04b**. A document question follows **07a** or **07b**. Both routes return to the reader at **11**. The evaluation runner works separately, so judging a stored answer adds no latency to the original chat.

[![Query routing, indexing, tool execution, Studio and offline evaluation](docs/diagrams/system.svg)](docs/diagrams/system.svg)

[Open full size](docs/diagrams/system.svg) · [Editable Eraser architecture](docs/diagrams/system.eraser.txt) · [Explore the three detailed maps](docs/diagrams/README.md)

</details>

### 1. Turn documents into searchable evidence

![Ingestion path from authorized upload through parsing to SQLite and Qdrant](docs/diagrams/ingest.svg)

An accepted upload enters background processing. A content digest identifies duplicates. The parser preserves page and section information, and the chunker links each searchable child to its parent. SQLite also retains structured rows for exact calculations. Qdrant indexes semantic and sparse representations under the collection scope.

**Why this split matters.** Search can find a short phrase without sacrificing the surrounding policy conditions. A total over spreadsheet rows can use a read-only database operation instead of relying on a model to add numbers from prose. The CPU path uses Docling and RapidOCR. GPU vision parsing and external vision OCR are optional extension points.

### 2. Route, retrieve and answer

![Main factual path through the conversation router, evidence checks and streamed citations](docs/diagrams/answer.svg)

1. **Access and context.** The server resolves the visitor, checks ownership and abuse limits, and loads permitted history. A new explicit collection scope cannot silently reuse another collection’s evidence.
2. **Direct replies.** Identity, help and workspace discovery use server capabilities or permitted metadata. A greeting does not become evidence for the next question.
3. **Factual requests.** Hosted calls reserve capacity. The fast workflow fuses rankings and reranks parent passages. At the reviewed defaults, scores below 0.25 can trigger rejection or retry, scores at least 0.65 can bypass model grading, and the middle band uses the grader. These scores are relevance signals, not probabilities of correctness.
4. **Alternative tool path.** The agent can call `list_kb_documents`, `hybrid_search`, `read_document_section` and `query_tabular_data`. A structured query need not traverse every vector-search step in the diagram.
5. **Response.** Stream progress, text and citation events. When evidence remains insufficient, return a scoped refusal. The reader can inspect a source and an operator can review the trace.

[Routing code](backend/app/agents/conversation_router.py) · [Retrieval recovery](backend/app/agents/retrieval_query.py) · [Fast workflow](backend/app/agents/graph.py) · [Tool runner](backend/app/agents/agentic_runner.py) · [Full architecture and failure paths](docs/Architecture.md)

### 3. Evaluate the saved answer

![Evaluation path from a frozen sample through two decision calls to a verdict and optional escalation](docs/diagrams/evaluate.svg)

The [evaluation package](eval/) accepts recorded traces or HTTP responses. For Gemini Decision 2 and JEV, an evidence-only call scores support, relevance and citation entailment without seeing the reference answer. A second call compares evidence and answer with reference material. The framework stores the model choice separately from its composite verdict and deterministic refusal policy.

The default verdict threshold is 0.70 on the mean of faithfulness, answer relevance and context recall. A cascade can ask DeepSeek for a second opinion when stage-one confidence falls below 0.85. The experiment below measures the price of that extra call.

[Explore the three maps offline](docs/diagrams/Explore.html) · [Archify source files and rendering guide](docs/diagrams/README.md)

## Engineering results

### Local conversation regression study

The same Windows workstation ran both revisions with real ONNX retrieval, embedded Qdrant and a stubbed language model. The 68 cases include 25 held-out cases. These timings describe the test environment.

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

The common case got faster, but difficult questions became slower. Repeated reranking during retries is a candidate for request-local caching. The next measurement should compare the same difficult cases with and without caching.

<details>
<summary><strong>Earlier local and cloud inference study · v3.0 to v3.1</strong></summary>

These historical runs used a 16 GB CPU workstation. The cloud baseline used a previous DeepSeek Flash revision. Model aliases can change over time.

| Metric | `v3.0` Baseline (`LOCAL_ONPREM` CPU) | `v3.1` Upgraded (`LOCAL_ONPREM` CPU) | `v3.1` Upgraded (`CLOUD_API` `deepseek-flash`) |
| :--- | :---: | :---: | :---: |
| **Median Answerable Latency** | `310.56s` | **`24.63s`** (**`12.6x` faster**) | **`4.23s`** (**`73.4x` faster**) |
| **Headline BM-EN OT Query (`auto`)** | `310.56s` (`0` citations) | **`38.69s`** (`1` verified citation) | **`5.79s`** (`1` inline citation, **`72.0%` prefix cache hit**) |
| **Direct Greeting (`Hai, apa khabar?`)** | `~25s+` (LLM router) | **`5.29s`** (`0ms` deterministic router) | **`0.67s`** (`TTFT 579ms`, `0` retrieval calls) |
| **DeepSeek Prefix Context Cache Hit** | Not verified live | Local Ollama KV prefix cache | **`1,536 to 2,176` tokens/req (`72% to 84%` hit rate)** |

The cloud and local paths have different privacy and compute requirements. The measured speedup combines model and pipeline changes. It cannot be attributed to one optimization.

[Cloud evaluation](eval/reports/benchmark_report_v31_cloud.md) · [Local evaluation](eval/reports/benchmark_report_v31_local.md) · [NLI evaluation](eval/reports/benchmark_report_v31_nli.md)

</details>

### Can a cheaper judge catch a reversed inequality?

On the same 12 controls repeated three times, a lexical baseline scored the correct and reversed inequalities identically. Gemini Decision 2 and JEV rejected the reversed claim. Both raw models also accepted one inappropriate refusal on every run. The framework’s refusal rule corrected those three verdicts per model.

| Evaluator | Correct final decisions by run | Total | Median | USD for 36 decisions |
| --- | --- | ---: | ---: | ---: |
| Local lexical baseline | 11 / 11 / 11 | 33/36 | <1 ms | 0 |
| Gemini Decision 2 | 12 / 12 / 12 | **36/36** | 1.12 s | 0.004475 reported |
| TypeSafe JEV-1.16 | 12 / 12 / 12 | **36/36** | 1.11 s | 0.001238 reported |
| DeepSeek Flash | 11 / 11 / 12 | 34/36 | 2.02 s | 0.025183 estimated |
| Gemini then DeepSeek | 12 / 12 / 11 | 35/36 | 3.02 s | 0.026526 mixed |
| JEV then DeepSeek | 11 / 11 / 11 | 33/36 | 2.84 s | 0.020209 mixed |

Standalone Gemini and JEV cost approximately **82% and 95% less** than the estimated DeepSeek control total in this pilot. The result depends on the test set and pricing at the time. On 12 recorded application answers, both cascades cost more than DeepSeek alone. The gate sent 33 of 36 decisions to the second judge in each case.

[Detailed results and limitations](docs/Benchmark-Notes.md) · [Evaluation design](docs/Eval-Subproject.md) · [Recalculate from the exported results](eval/analysis/README.md)

## Deployment and data boundaries

| | Public demo | Local installation |
| --- | --- | --- |
| Interface | Vercel | Next.js on your machine |
| API and storage | Altare Singapore, single worker, embedded Qdrant and SQLite under /data | Docker Compose or configured local services |
| Inference | DeepSeek or supported BYOK | Ollama Qwen or configured cloud provider |
| Documents | Read-only for visitors | Writable when authorized |
| Costs | Free hosting allocation plus metered inference | Hardware, electricity and any chosen API usage |

The reference deployment has 4 GiB RAM, 1.25 CPU cores and 15 GiB disk. The application limits hosted usage to 10 questions per hour and 25 per day per IP, with a separate abuse limit of 60 per hour. Global settings target 500 questions and USD 0.70 per rolling day. Provider billing remains authoritative.

Signed visitor sessions isolate conversations. Studio uses server-side authorization. Public BYOK destinations are restricted to approved HTTPS hosts. These controls do not provide organizational SSO or enterprise tenant administration. [Hosting costs](docs/Deployment-Zero-Cost.md) · [Deployment and rollback](docs/Deployment-Altare.md)

## Run locally

Use Docker with Compose, Git and a configured model provider. For local inference, start Ollama and make it reachable from the backend container. The first model download can take time.

```bash
git clone https://github.com/amirulhazym/sovereign-agentic-rag.git
cd sovereign-agentic-rag
cp .env.example .env
```

The default `main` branch includes the **v3.2.3** reliability hotfix on top of v3.2.2 (structured OpenAI-compatible tool-call lifecycle, streaming tool-delta aggregation, DeepSeek thinking-mode scoping, bounded EN/BM capability routing, and refined Rara introductions). Choose a provider in the private `.env` file. For the local path, pull the configured model. Cloud users can skip this command and configure their server-side credentials instead.

```bash
ollama pull hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M
```

```bash
docker compose up --build -d
curl -fsS http://localhost:8000/ready
```

Once ready, seed the built-in examples on a writable local installation.

```bash
curl -fsS -X POST http://localhost:8000/api/v1/collections/seed
```

Open [Chat](http://localhost:3000/chat), [Developer Studio](http://localhost:3000/studio) or the [API reference](http://localhost:8000/docs). For a read-only public instance use the [authenticated deployment procedure](docs/Deployment-Altare.md).

### Evaluate without a server or API key

From an activated Python 3.11 environment at the repository root, run the small recorded example.

```bash
cd eval
python -m pip install -e .
rag-eval --dataset examples/generic_dataset.jsonl --trace-file examples/generic_recorded_trace.jsonl --judges local_nli --jev-backend lexical --runs 2
```

This checks the CLI and reporting path using two examples. The lexical scorer differs from the optional multilingual ONNX verifier. [Setup, tests and provider selection](eval/README.md)

## Verification and open work

**Version scope** · This historical verification describes **v3.2.3** (focused reliability hotfix for `A1` Agentic Tools protocol parity and `R4` capability-intent routing on top of merged **v3.2.2** [PR #1](https://github.com/amirulhazym/sovereign-agentic-rag/pull/1); `v3.2.3` merged in [PR #5](https://github.com/amirulhazym/sovereign-agentic-rag/pull/5) at `b573c0e` and live-verified on Altare Singapore at `sha256:c0f433c9e651`). Historical benchmark results above preserve their original evaluated revisions (`cba6ae6` for the Dec 2026 decision-judge pilot). Check the live demo backend version independently at [`/health`](https://agentic-rag-api.go.altare.global/health).

The **v3.2.3** branch verifies **277 automated tests** across the backend (190, including 48 new `A1` + `R4` regressions), evaluation suite (53, including L1-L6 regressions), and frontend (34). The separate 300-scenario dataset spans 14 categories. These counts describe different checks.

**What v3.2.3 fixes (discovered during v3.2.2 live verification):**
- **`A1` (Agentic Tools HTTP 400 on DeepSeek):** Preserves structured `assistant.tool_calls` with matching `role="tool"` IDs (replacing the prior plain-text `"Calling tools: ..."` summary), aggregates fragmented/interleaved `delta.tool_calls` once by `(choice_index, index)` inside `OpenAICompatibleLLMAdapter`, disables thinking strictly on official DeepSeek tool turns (with transient non-persisted `reasoning_content` replay when thinking is explicitly enabled), rejects malformed JSON args / unknown tools / interrupted streams fail-closed, and captures bounded redacted HTTP error bodies without retrying deterministic `400`s.
- **`R4` (Capability-question routing & Rara copy):** Replaces unanchored matching with bounded EN/BM capability-intent patterns covering paraphrases such as `"What can you help me with?"` and `"hello. tell me about your definitive capabilities."` across both Fast RAG and Agentic Tools without capturing domain or mixed questions. Refines Rara's default greeting with dynamic singular/plural counts, workspace-derived examples, empty-collection honesty, and read-only clarity without BYOK/infrastructure clutter.

| Remaining issue | Next verification |
| --- | --- |
| Slow retries and cross-language refusals | Replay the slowest queries with a real rewriter and measure duplicate reranking. |
| Confidence gate held-out validation | L1-L6 reporting fixes (`--cascade-gate`, unified refusal denominators, signed savings, provenance) are merged; fresh held-out paid validation of `choice_margin_policy` remains optional. |
| Large PDF ingestion on a small server | Test a disposable Linux volume under the same resource limits. Keep heavy OCR offline meanwhile. |
| Mobile keyboard and accessibility | Repeat table, drawer and last-message checks on physical Android and iOS devices. |
| Reusable evaluation package | Isolated wheel build and clean-venv CLI smoke passed on v3.2.2; standalone repo extraction and PyPI publication remain separate future steps. |

### Build and deployment evidence

| Check | Evidence | What it establishes |
| --- | --- | --- |
| Application tests | [CI on b573c0e](https://github.com/amirulhazym/sovereign-agentic-rag/actions/runs/50797362677) | Backend (190), evaluation (53) and frontend (34) checks on the v3.2.3 merge commit |
| Backend image | [Container smoke run](https://github.com/amirulhazym/sovereign-agentic-rag/actions/runs/50797374954) | linux/amd64 image (`sha256:c0f433c9e651`) starts on disposable `/data`, serves `3.2.3`, and enforces Studio `401` and read-only KB `403` |
| Public service | [Chat](https://sovereign-agentic-rag.vercel.app/chat) · [API version](https://agentic-rag-api.go.altare.global/health) · [Readiness](https://agentic-rag-api.go.altare.global/ready) | Live v3.2.3 acceptance verified R4 zero-quota routing and multi-step DeepSeek Agentic Tools ([trace](docs/screenshots/chat-agentic-tools-v323.png) · [citations](docs/screenshots/chat-agentic-tools-v323-citations.png)) |
| Judge costs | [Pilot methodology and results](docs/Benchmark-Notes.md) | Separates reported usage from estimated pricing (historical revision `cba6ae6`) |

## Explore the repository

| Goal | Guide |
| --- | --- |
| Understand product boundaries | [Requirements](docs/PRD.md) · [Glossary](GLOSSARY.md) |
| Trace a request or inspect storage | [Architecture](docs/Architecture.md) |
| Work on chat and Studio | [Frontend setup](frontend/README.md) · [Design system](docs/Design-System.md) |
| Replay an evaluation without API keys | [Evaluation quickstart](eval/README.md) · [Metric definitions](docs/Eval-Subproject.md) |
| Operate the demo | [Hosting and costs](docs/Deployment-Zero-Cost.md) · [Altare rollout](docs/Deployment-Altare.md) |
| Contribute and run checks | [Engineering guide](AGENTS.md) |

Built by [Amirulhazym](https://github.com/amirulhazym) · [Earlier Malay QA prototype](https://github.com/amirulhazym/malay-qa-bot-rag)
