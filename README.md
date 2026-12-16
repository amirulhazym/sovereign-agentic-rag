# Sovereign Agentic RAG (`sovereign-agentic-rag` v3.1)

**A zero-infrastructure-cost (`$0`), containerized, bilingual (EN / BM / BM-EN Code-Switching) Agentic RAG platform built for air-gapped on-premises sovereignty, DeepSeek V4 prefix-cached cloud inference, dual-audience `/chat` + `/studio` UX, and 3-Judge Hybrid Confidence-Cascading evaluation.**

> **Project Status (`v3.1` Production Release):** Complete end-to-end across **Backend (`backend/`)**, **Dual-Surface Next.js UI (`frontend/`: `/chat` Executive Workspace + `/studio` Developer Glass-Box Console)**, **3-Judge Hybrid Evaluation & Confidence Cascade Pipeline (`eval/`)**, and **Multi-Stage Docker Compose + Zero-Docker Workstation Launcher**.

---

## Verified `v3.0 -> v3.1` Live Benchmark Results

All metrics below were measured live on a **16GB RAM CPU-only Windows workstation** (`Ollama Qwen3.8-4B-Distill-GGUF:Q4_K_M` + FastEmbed ONNX `BAAI/bge-m3` / `bge-reranker-v2-m3-int8`) and live **DeepSeek V4 (`deepseek-flash` / `DeepSeek-V4.1-Flash-1017`)** across a 12-sample stratified EN/BM/BM-EN subset (10 answerables + 2 unanswerable refusal traps):

| Metric | `v3.0` Baseline (`LOCAL_ONPREM` CPU) | `v3.1` Upgraded (`LOCAL_ONPREM` CPU) | `v3.1` Upgraded (`CLOUD_API` `deepseek-flash`) |
| :--- | :---: | :---: | :---: |
| **Median Answerable Latency** | `310.56s` | **`24.63s`** (**`12.6x` faster**) | **`4.23s`** (**`73.4x` faster**) |
| **Headline BM-EN OT Query (`auto`)** | `310.56s` (`0` citations) | **`38.69s`** (`1` verified citation) | **`5.79s`** (`1` inline citation, **`72.0%` prefix cache hit**) |
| **Direct Greeting (`Hai, apa khabar?`)** | `~25s+` (LLM router) | **`5.29s`** (`0ms` deterministic router) | **`0.67s`** (`TTFT 579ms`, `0` retrieval calls) |
| **DeepSeek Prefix Context Cache Hit** | Not verified live | Local Ollama KV prefix cache | **`1,536–2,176` tokens/req (`72%–84%` hit rate)** |
| **Answerable Citation Reliability** | `0%` on 4B OT query | **`100%` (10/10)** verified citations | **`100%` (10/10)** verified inline citations |
| **Unanswerable Trap Refusal Accuracy** | `100%` | **`100%` (2/2)** (`0` hallucinations) | **`100%` (2/2)** (`0` hallucinations, `10.8–16.3s`) |

### 3-Judge Hybrid Evaluation & Confidence Cascade (`arXiv:2609.26550`)

Measured live via `python -m eval_harness.runner` across **12 stratified samples** (`benchmark_report_v31.md` / `benchmark_report_v31_local.md`):

| Benchmark Suite & Judge | Composite | Faithfulness | Relevancy | Context Prec / Recall | Refusal Acc | Pass Rate | Escalation % | P50 Latency | Total Cost | Score StdDev ($\sigma$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CLOUD_API` (`deepseek-flash`, 12 × 3 runs = 36 verdicts/judge)** | | | | | | | | | | |
| `LocalNLIVerifier` (`mDeBERTa-v3` ONNX) | `0.8670` | `0.7870` | `0.9414` | `1.000 / 0.873` | `1.000` | **`100.0%`** | - | `1,818 ms` | **`$0.000000`** | **`0.000000`** |
| `DeepSeekLLMJudge` (`deepseek-flash`) | `0.9995` | `0.9986` | `1.0000` | `0.972 / 1.000` | `1.000` | **`100.0%`** | - | `1,892 ms` | `$0.033362` | `0.000803` |
| **`ConfidenceCascade` (`LocalNLI -> deepseek-flash @ 0.85`)** | **`0.9824`** | **`0.9744`** | **`0.9913`** | **`0.986 / 0.982`** | **`1.000`** | **`100.0%`** | **`66.7%`** | `4,093 ms` | **`$0.026804`** (`-19.7%`) | **`0.000000`** |
| **`LOCAL_ONPREM` (`Qwen3.8-4B-Distill`, air-gapped 3-way)** | | | | | | | | | | |
| `LocalNLIVerifier` (`mDeBERTa-v3` ONNX, 3 runs) | `0.8542` | `0.7598` | `0.9302` | `1.000 / 0.873` | `1.000` | **`100.0%`** | - | `1,579 ms` | **`$0.000000`** | **`0.000000`** |
| `DeepSeekLLMJudge` (`ollama:Qwen3.8-4B`) | `1.0000` | `1.0000` | `1.0000` | `1.000 / 1.000` | `1.000` | **`100.0%`** | - | `23,779 ms` | `$0.000000` | `0.000000` |
| **`ConfidenceCascade` (`LocalNLI -> ollama @ 0.85`)** | **`0.9790`** | **`0.9720`** | **`0.9825`** | **`1.000 / 0.982`** | **`1.000`** | **`100.0%`** | **`58.3%`** | **`1.80x` speedup** | **`$0.000000`** (`-41.7%` compute) | **`0.000000`** |

- **Inter-Judge Agreement (Cohen's Kappa):** **`1.0000`** (`100.00%` raw `PASS`/`FAIL` agreement across all judge pairs).
- **Metric Implementation Scope (`v3.1`):** `Faithfulness`, `Answer Relevancy`, `Context Precision`, and `Refusal Accuracy` are computed via direct structured-JSON prompts (`DeepSeekLLMJudge`, `LocalNLIVerifier`, `TypeSafeJEVEvaluator`) rather than importing the upstream `ragas` Python library (see `Known Limitations & Production Roadmap` below for technical rationale and planned adapter).
- **TypeSafe JEV (`typesafe/jev-1.14` via OpenRouter):** First-class `TypeSafeJEVEvaluator` implemented and unit-tested (`--judges all_cloud` when `OPENROUTER_API_KEY` is configured).

---

## Dual-Surface Modular Monolith UI (`/chat` + `/studio`)

### 1. Executive & End-User Chat Workspace (`/chat`)
Clean ChatGPT / Claude / Gemini layout with **zero internal telemetry noise**: full Markdown + GFM tables (`react-markdown` + `remark-gfm`), Auto-Collection Routing (`All Collections (Auto)`), collapsible session history with Search/Rename/Delete + auto-restore, Slash Command Palette (`/hr`, `/it`, `/auto`, `/local`, `/cloud`, `/compare`), Copy / Regenerate / 👍👎 feedback, and an **auto-hiding `Verified Source` Evidence Drawer** rendering full un-truncated Markdown source excerpts on citation click.

| Clean Executive `/chat` Workspace | Clickable Citation Pill -> Rendered Markdown Evidence Drawer |
| :---: | :---: |
| ![Executive /chat Workspace](docs/screenshots/chat-workspace-v31.png) | ![Verified Source Evidence Drawer](docs/screenshots/chat-evidence-drawer-v31.png) |

### 2. Developer Glass-Box Observability Console (`/studio`)
Dedicated 4-tab engineering surface for inspecting every LangGraph attempt (`0 -> 1 -> 2`), sigmoid-normalized Cross-Encoder reranker score bars, `PyMuPDF4LLM` `ParentChunk`/`ChildChunk` + `Breadcrumb` trees, document deletion (SQLite + Qdrant), 3-Judge Hybrid Eval reports + 👍👎 feedback export (`golden_dataset.jsonl`), and live Runtime Health.

| Tab 1: Attempt Waterfall & Reranker Scores | Tab 2: ParentChunk & ChildChunk Inspector |
| :---: | :---: |
| ![Studio Attempt Trace Waterfall](docs/screenshots/studio-trace-waterfall-v31.png) | ![Studio Parent/Child Chunk Inspector](docs/screenshots/studio-chunk-inspector-v31.png) |

| Tab 3: 3-Judge Eval & Calibration Hub | Tab 4: Runtime Health & Guardrail Parameters |
| :---: | :---: |
| ![Studio Eval and Calibration Hub](docs/screenshots/studio-eval-hub-v31.png) | ![Studio Runtime Health](docs/screenshots/studio-runtime-health-v31.png) |

---

## Key Capabilities (`v3.1` Architecture)

- **Adaptive Confidence-Gated LangGraph State Machine (`max_retries=2`):**
  - Deterministic `<5ms` `QueryRouter` (language detection EN/BM/Mixed, direct greeting bypass, and `collection_id="auto"` cross-collection routing).
  - Attempt-0 fast-path skips `QueryRewriter` (`retry_count > 0` only) and applies a 3-band sigmoid-normalized Cross-Encoder gate (`tau_high=0.65` bypasses `RelevanceGrader` LLM call; `tau_low=0.25` fast-rejects traps; middle band invokes LLM `RelevanceGrader`).
- **Dual-Mode Inference Adapter (`LOCAL_ONPREM` $\leftrightarrow$ `CLOUD_API`):**
  - `LOCAL_ONPREM`: 100% air-gapped execution on 16GB RAM workstations using **Ollama native `/api/chat` with `"think": false`** (`hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M` [2.78 GB] default or `9B` via `LOCAL_LLM_MODEL`), compact local system prompt, **FastEmbed ONNX (`BAAI/bge-m3` + `Qdrant/bm25`)**, and ONNX Cross-Encoder reranker (`bge-reranker-v2-m3-int8`) with breadcrumb prepending.
  - `CLOUD_API`: **DeepSeek V4 (`deepseek-flash` / `DeepSeek-V4.1-Flash-1017`)** ordered strictly static-to-dynamic ($\ge 1,024$-token static prefix) delivering **72–84% live Prefix Context Cache hits**.
- **Pre-Emit Citation Guard & Full-Content Provenance:** Short numeric `[1]`/`[2]` source aliases mapped deterministically back to `[doc_id:pX]` pre-emit via `StreamingCitationGuard`, phantom citations stripped before reaching the client, retrieved-sources fallback for zero-tag edge cases, and full `CitationItem.content` preserved for both the Evidence Drawer and evaluation judges.
- **Sliding-Window Memory & SQLite WAL Observability:** Conversations over 10 turns compress older turns into a single grounded summary while retaining the 6 most recent verbatim turns; SQLite runs in `WAL` mode storing `execution_traces` and `message_feedback` alongside `collections`, `documents`, `parent_chunks`, and `chat_history`.
- **Decoupled 3-Judge Hybrid Evaluation Sub-Project (`eval/`):** Compares air-gapped **`LocalNLIVerifier`** (`mDeBERTa-v3` ONNX, `$0`, `0.000` variance), **`TypeSafeJEVEvaluator`** (`typesafe/jev-1.14` via OpenRouter), **`DeepSeekLLMJudge`** (`deepseek-flash` or local Ollama), and **`ConfidenceCascadeEvaluator`** (*Accept When Confident, Escalate When Unsure*) with pairwise Cohen's Kappa.

---

## Engineering Progression: From `v1`/`v2` (`malay-qa-bot-rag`) to `v3.1`

This repository evolves the 2025 prototype [`amirulhazym/malay-qa-bot-rag`](https://github.com/amirulhazym/malay-qa-bot-rag) (`v1_malay_selfhosted` and `v2_multilingual_api`) into a production-ready enterprise architecture:

| Engineering Dimension | `v1_malay_selfhosted` (2025) | `v2_multilingual_api` (2025) | `sovereign-agentic-rag` (`v3.1`) |
| :--- | :--- | :--- | :--- |
| **Control Flow** | Linear `RetrievalQA` chain | Linear 1-shot `encode -> retrieve -> rerank -> generate` | **Adaptive Confidence-Gated LangGraph (`max_retries=2`)** with `<5ms` router, Auto-Collection Routing, Attempt-0 fast-path & bilingual `GracefulRefusal` |
| **Retrieval & Chunking** | Local FAISS + `MiniLM-L12-v2` + 300-char split | Cloud Pinecone (pure dense) + 1,000-char split (`Context Precision: 0.336`) | **Qdrant Hybrid Search (Dense + Sparse BM25 via RRF)** + **`PyMuPDF4LLM` `ParentChunk`/`ChildChunk` + `Breadcrumb`** + sigmoid Cross-Encoder reranker (`1.000` Context Precision) |
| **Backend & Transport** | Monolithic Streamlit script | Single-file FastAPI `main.py` | **Layered FastAPI** (`routers -> services -> agents -> repositories/providers`), SQLite WAL (`execution_traces`, `message_feedback`), **typed SSE**, pre-emit `StreamingCitationGuard` |
| **Frontend UI** | Streamlit | Streamlit polling `requests.post` | **Dual-Surface Next.js 15 (`/chat` + `/studio`)** with Markdown+GFM, Slash Commands, Auto-Hide Evidence Drawer, Attempt Waterfall & Chunk Inspector |
| **Sovereignty & Cost** | Broken local `flan-t5-small` (`0.037` relevancy) | Cloud lock-in (Pinecone + Gemini) | **`$0` Infra Dual-Mode Adapter:** `LOCAL_ONPREM` (`Qwen3.8-4B` native `/api/chat` `think: false`, `24.6s` median) $\leftrightarrow$ `CLOUD_API` (`deepseek-flash`, `4.2s` median, `72–84%` cache hits) |
| **Evaluation** | Manual / Qualitative | Jupyter Notebook with RAGAs (`IndexError` / `NaN`) | **3-Judge Hybrid `eval/` CLI** (`LocalNLIVerifier` vs `TypeSafeJEV` vs `DeepSeekLLMJudge` vs `ConfidenceCascade`) with Cohen's Kappa (`1.0000`) & `/studio` Eval Hub |

---

## Unified End-to-End Agentic RAG System Architecture (`v3.1`)

```mermaid
flowchart TD
    subgraph UI_Tier["1. Dual-Surface Next.js 15 App Router UI (/chat + /studio)"]
        ChatUI["/chat Executive Workspace<br/>Auto-Route | Markdown+GFM | Slash Commands | Auto-Hide Evidence Drawer"]
        StudioUI["/studio Developer Glass-Box Console<br/>Attempt Waterfall | Parent/Child Chunk Inspector | Eval Hub | Health"]
    end

    subgraph Ingest_Track["2. Async Structure-Aware Ingestion Pipeline (FastAPI BackgroundTasks)"]
        Hash["SHA-256 Deduplicator<br/>(HTTP 202 Accepted -> asyncio.to_thread)"]
        Parser["PyMuPDF4LLM Layout Parser<br/>(Preserve Headings, Tables & Page Numbers)"]
        Chunker["Two-Tier Hierarchical Chunker<br/>Parent (1,200-1,500 tok) + Child (300-400 tok + Breadcrumb)"]
        FastEmbedIngest["FastEmbed ONNX<br/>Dense (bge-m3) + Sparse (bm25)"]
        Hash --> Parser --> Chunker --> FastEmbedIngest
    end

    subgraph Storage_Tier["3. Shared Sovereign Persistence Layer"]
        SQLite[("SQLite WAL Async (aiosqlite)<br/>collections | documents | parent_chunks | chat_history<br/>execution_traces | message_feedback")]
        Qdrant[("Qdrant Vector DB<br/>Named Dense + Sparse BM25 Vectors<br/>Server-Side RRF + collection_id Payload Index")]
    end

    subgraph Agentic_Loop["4. Adaptive Confidence-Gated LangGraph State Machine (max_retries = 2)"]
        N1["Node 1: Deterministic QueryRouter (<5ms)<br/>Detect EN/BM/Mixed | Auto-Route Collection | Direct Bypass"]
        N2["Node 2: QueryRewriter (retry_count > 0 only)<br/>Expand Acronyms & Bilingual BM<->EN Terms"]
        N3["Node 3: HybridRetriever<br/>Dense+Sparse RRF Search -> SQLite ParentChunk Hydration"]
        N4["Node 4: CrossEncoderReranker<br/>ONNX bge-reranker-v2-m3 + Breadcrumb + Sigmoid Normalization"]
        N5{"Node 5: 3-Band Confidence Gate / RelevanceGrader<br/>top >= 0.65 Bypass | top < 0.25 Fast-Reject | Middle -> LLM Grader"}
        Refusal["Deterministic GracefulRefusal<br/>(Bilingual Polite Refusal, citations: [])"]
        N6["Node 6: GroundedGenerator + StreamingCitationGuard<br/>[1]/[2] Alias Mapping -> [doc_id:pX] + Retrieved Fallback"]

        N1 -->|"Attempt 0 (Fast-Path)"| N3
        N1 -->|"route: direct"| N6
        N2 --> N3 --> N4 --> N5
        N5 -->|"Insufficient & retry_count < 2"| N2
        N5 -->|"Insufficient & retry_count == 2"| Refusal
        N5 -->|"Evidence Approved"| N6
    end

    subgraph Inference_Seam["5. Dual-Mode Inference Provider Seam ($0 Infra)"]
        LocalLLM["LOCAL_ONPREM (Air-Gapped 16GB RAM)<br/>Ollama Native /api/chat (think: false)<br/>Qwen3.8-4B-Distill (2.78GB) | Compact Local Prompt"]
        CloudLLM["CLOUD_API (Cache-Optimized)<br/>DeepSeek V4 (deepseek-flash)<br/>Static >=1,024-tok Prefix Context Caching"]
    end

    subgraph Eval_Tier["6. Decoupled 3-Judge Hybrid Evaluation Pipeline (eval/ CLI)"]
        EvalRunner["golden_dataset.jsonl (36 EN/BM/Mixed + Refusal Traps)<br/>LocalNLIVerifier ($0 ONNX) | TypeSafeJEV (OpenRouter)<br/>DeepSeekLLMJudge (deepseek-flash/Ollama) | ConfidenceCascade"]
    end

    StudioUI -->|"POST/DELETE /api/v1/collections/{id}/documents"| Hash
    Chunker -->|"Store Full ParentChunks"| SQLite
    FastEmbedIngest -->|"Upsert ChildChunks + Metadata"| Qdrant

    ChatUI -->|"POST /api/v1/chat/stream"| N1
    StudioUI -->|"POST /api/v1/chat/stream + GET /api/v1/studio/*"| N1
    N3 <-->|"1. Child RRF Match"| Qdrant
    N3 <-->|"2. Hydrate Unique Parents"| SQLite

    N6 <-->|"Stream Tokens (LOCAL_ONPREM)"| LocalLLM
    N6 <-->|"Stream Tokens (CLOUD_API)"| CloudLLM

    N6 -->|"Typed SSE Stream:<br/>node_status | token | citations | done | error"| ChatUI
    EvalRunner -->|"HTTP SSE Contract"| N1
```

---

## Quickstart (`LOCAL_ONPREM` & `CLOUD_API`)

### Option A: Containerized Stack (`Docker Compose`)

```bash
# 1. Configure runtime environment
cp .env.example .env

# 2a. Launch with host Ollama (recommended for 16GB RAM edge workstations)
ollama pull hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M
docker compose up --build -d

# 2b. Or launch fully containerized including bundled Ollama service
docker compose --profile local-ollama up --build -d

# 3. Seed Collection A (IT Infra SOPs) & Collection B (Malaysian Policy EN/BM/BM-EN)
curl -X POST http://localhost:8000/api/v1/collections/seed

# Open Executive Chat Workspace:  http://localhost:3000/chat
# Open Developer Studio Console:  http://localhost:3000/studio
# Open FastAPI Swagger Docs:      http://localhost:8000/docs
```

### Option B: Native Workstation Launch (`100% Zero-Docker`, Drive-Pinned Caching)

```powershell
# 1. Pull local quantized Qwen3.8 model via Ollama (with OLLAMA_MODELS pinned to secondary drive)
ollama pull hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M

# 2. Launch Ollama + FastAPI (embedded persistent Qdrant + SQLite WAL) + Next.js
.\start-local-f-drive.ps1

# 3. Seed Collection A & Collection B demos
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/collections/seed"
```

To enable **`CLOUD_API`** (DeepSeek V4 `deepseek-flash` with Prefix Context Caching), set `DEEPSEEK_API_KEY` and `DEEPSEEK_MODEL=deepseek-flash` in `.env` and switch to **Fast Cloud** in `/chat` or **`CLOUD_API`** in `/studio`.

---

## Documentation Index

- **[Product Requirements Document (`docs/PRD.md`)](docs/PRD.md)** — Problem statement, 22 user stories, locked specs, and edge-case mitigations.
- **[System Architecture & Reverse-Engineering Guide (`docs/Architecture.md`)](docs/Architecture.md)** — Component seams, SQLite & Qdrant schemas, LangGraph workflow, SSE contract, and *"Under the Hood"* deep dives.
- **[Design System (`docs/Design-System.md`)](docs/Design-System.md)** — UI tokens, dual-surface layout, Agent Execution Stepper, and Evidence Drawer specs.
- **[Evaluation Sub-Project (`docs/Eval-Subproject.md`)](docs/Eval-Subproject.md)** — `BaseJudgeEvaluator` seam, 3-Judge Hybrid scoring algorithms, Confidence Cascade, and Cohen's Kappa reporting.
- **[Standalone Evaluation Pipeline Guide (`eval/README.md`)](eval/README.md)** - Setup and CLI benchmark commands (`--judges all_local`, `local_nli,deepseek,cascade`, `all_cloud`).
- **[Next.js Frontend Workspace Guide (`frontend/README.md`)](frontend/README.md)** — `/chat` + `/studio` components, typed `ReadableStream` SSE client, and Vitest/build commands.
- **[Domain & Architecture Glossary (`GLOSSARY.md`)](GLOSSARY.md)** — Canonical project vocabulary.
- **[Agent Engineering Rules (`AGENTS.md`)](AGENTS.md)** — Architectural invariants, TDD discipline, and verification commands.

---

## Verified Test Suites & Evaluation Commands

```bash
# Backend unit, ingestion, LangGraph, v3.1 Studio & SSE contract tests (62 tests, ruff clean)
cd backend && .venv/Scripts/ruff.exe check app tests && .venv/Scripts/pytest.exe tests -v

# Standalone 3-Judge Hybrid evaluation pipeline tests & lint (21 tests, ruff clean)
cd eval && .venv/Scripts/ruff.exe check eval_harness tests && .venv/Scripts/pytest.exe tests -v

# Run 3-way air-gapped local benchmark (LocalNLI vs Ollama vs Cascade)
cd eval && .venv/Scripts/python.exe -m eval_harness.runner \
  --dataset datasets/golden_dataset.jsonl --limit 12 --runs 1 \
  --judges all_local --llm-backend ollama --jev-backend onnx \
  --report-name benchmark_report_v31_local

# Run 3-way CLOUD_API benchmark (LocalNLI vs DeepSeek-V4 Flash vs Cascade, 3 runs)
cd eval && .venv/Scripts/python.exe -m eval_harness.runner \
  --dataset datasets/golden_dataset.jsonl --limit 12 --runs 3 \
  --inference-mode CLOUD_API --judges local_nli,deepseek,cascade \
  --llm-backend deepseek --llm-model deepseek-flash --jev-backend onnx \
  --report-name benchmark_report_v31

# Next.js workspace typecheck, ESLint, Vitest (16 tests) & production build (exFAT-safe on Windows)
cd frontend && npm run typecheck && npm run lint && npm test -- --run && npm run build
```

---

## Known Limitations & Production Roadmap

This `v3.1` release prioritizes local-first sovereignty, deterministic retrieval/citation verification, and clean modular seams on single-node hardware. Known operational boundaries and planned production upgrades:

- **Single-Tenant Local Auth Scope:** `collection_id` payload isolation is enforced strictly at the Qdrant query layer, while multi-tenant JWT/RBAC authentication and `/studio` admin role separation are planned for enterprise multi-user deployment.
- **Native PDF Extraction (No OCR Yet):** `PyMuPDF4LLM` preserves headings, tables, and page numbers cleanly on text-based PDFs; scanned image-only PDFs require a dedicated OCR preprocessing stage (e.g., PaddleOCR / Tesseract / Cloud Vision) before chunking.
- **Benchmark Suite Scope & Live Judge Coverage:** Live `v3.1` metrics are measured on `N=12` stratified EN/BM/BM-EN queries (`10` answerable + `2` unanswerable traps) running live `LocalNLIVerifier` -> `DeepSeekLLMJudge` (`deepseek-flash` / local Ollama), while `TypeSafeJEVEvaluator` (`typesafe/jev-1.14` via OpenRouter) is unit-tested and ready for live `--judges all_cloud` runs once `OPENROUTER_API_KEY` is configured.
- **Provider-Agnostic Evaluator Interfaces (Planned):** Refactor vendor-specific judge class names (`DeepSeekLLMJudge`, `TypeSafeJEVEvaluator`) into provider-agnostic **`LLM-as-a-Judge` (`LLMAsAJudge`)** and **`DecisionModel-as-a-Judge` (`DecisionModelAsJudge`)** interfaces so evaluator backends (such as JEV 1.14, SubQ Snap 1.3, Gemini Decision 2, or open-source LLMs) can be swapped via configuration without vendor lock-in.
- **Upstream `ragas` Adapter Integration (Planned):** `v3.1` implements custom RAGAs-style metrics (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Refusal Accuracy`) via direct structured-JSON prompts rather than importing the upstream `ragas` package. In the 2025 RAG pipeline (`malay-qa-bot-rag`), running upstream `ragas` across full knowledge bases on free-tier APIs hit RPM/TPM rate limits across both generator and evaluator calls alongside unthrottled batch setup constraints, causing partial call failures that surfaced as `NaN` scores and `IndexError` on empty parsed lists. Direct structured-JSON scoring was prioritized first in `v3.1` for deterministic schema control and rate-limit resilience, with a rate-limited, retry-aware upstream `ragas` adapter planned next for standardized cross-framework comparison.
- **Single-Node Persistence & Background Workers:** SQLite WAL + FastAPI `BackgroundTasks` ingestion is tailored for single-workstation deployment; multi-replica production scaling transitions to PostgreSQL + Redis/ARQ background queues and distributed Qdrant.

---

## Author

**Amirulhazym** | [GitHub](https://github.com/amirulhazym) · [Previous Prototype (`malay-qa-bot-rag`)](https://github.com/amirulhazym/malay-qa-bot-rag)
