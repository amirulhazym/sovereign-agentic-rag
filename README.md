# Sovereign Agentic RAG (`sovereign-agentic-rag` v3.2)

**A zero-infrastructure-cost (`$0/mo`), provider-agnostic, multi-format, bilingual (EN / BM / BM-EN Code-Switching) Agentic RAG platform featuring Level 2 `Fast RAG` and Level 3 tool-calling `Agentic Mode`, IBM Docling + RapidOCR ingestion with deterministic SQL tabular queries, dual-surface `/chat` + `/studio` UX, and a provider-agnostic 3-Judge Hybrid evaluation pipeline.**

> **Project Status (`v3.2` Release):** Complete end-to-end across **Backend (`backend/`)**, **Dual-Surface Next.js UI (`frontend/`: `/chat` Workspace + `/studio` Developer Glass-Box Console)**, **Provider-Agnostic Evaluation Pipeline (`eval/`)**, **21 Curated Real Public KB Manifest (`data/real_kb_manifest.json`)**, and **`$0/mo` Deployment Configs (`Dockerfile.hf`, `frontend/vercel.json`, `docker-compose.yml`)**.

---

## What Changed in `v3.2` (Workstreams R1 through R5)

| Workstream | Delivered Capabilities |
| :--- | :--- |
| **R1: Provider-Agnostic LLM Registry, Global Rate Limiting & Session-Only BYOK** | Unified `LLMProviderRegistry` supporting **OpenAI-compatible** (DeepSeek, OpenAI, OpenRouter, Groq, Together, vLLM, LM Studio), **Anthropic** (`/v1/messages`), **Google Gemini** (`v1beta` with `x-goog-api-key` header), and **Local Ollama** (`/api/chat` with `think: false`). Global **`10/hr, 25/day` per-IP rate limiter** protects ANY server-hosted LLM, bypassed only when a user provides a memory-only session **BYOK** key (`ProviderSettingsDrawer`, never stored in `localStorage` or DB). |
| **R2: Multi-Format Docling + RapidOCR Parser, Tabular SQL & 21 Real Public Docs** | Unified `DocumentParser` seam (`DoclingRapidOCRParser` + `DocumentParserRegistry`) supporting **`.pdf`, `.md`, `.txt`, `.docx`, `.xlsx`, `.csv`, `.png`, `.jpg`**, Google Docs/Sheets export URL normalization, and SQLite `tabular_datasets` storage for exact deterministic aggregations (`sum`, `avg`, `min`, `max`, `count`, `group_by`) without LLM arithmetic guessing. Includes `scripts/curate_real_kb.py` and `data/real_kb_manifest.json` referencing 21 verified official public documents (zero synthetic or AI-generated files). |
| **R3: Level 3 Tool-Calling `Agentic Mode` + `Fast RAG` Toggle** | Added bounded **`AgenticToolRunner` (`max_steps=5`)** with 4 strictly read-only, tenant-isolated tools (`list_kb_documents`, `hybrid_search`, `read_document_section`, `query_tabular_data`), a **`Fast RAG` vs `Agentic Tools`** mode toggle in `/chat` and `/studio`, and a live collapsible tool-call stepper persisted into `execution_traces`. |
| **R4: Provider-Agnostic `LLMAsAJudge` + `DecisionModelAsJudge` & Multi-Format Dataset** | Refactored the evaluation pipeline to expose vendor-agnostic **`LLMAsAJudge`** (OpenAI-compat, Anthropic, Gemini, Ollama) and **`DecisionModelAsJudge`** supporting OpenRouter's native Decisions endpoint (`POST https://openrouter.ai/api/v1/decisions` with `typesafe/jev-1.16`), Google Gemini `v1beta` (`gemini-decision-2`), and air-gapped local ONNX NLI (`mDeBERTa-v3`, `$0`), plus `eval/datasets/golden_dataset_v32_multiformat.jsonl`. |
| **R5: `$0/mo` Public Hosting & Honest Engineering Trade-Offs** | Added `Dockerfile.hf` (Hugging Face Spaces Free `16 GB RAM, 2 vCPU` Docker SDK), `frontend/vercel.json`, and `docs/Deployment-Zero-Cost.md` covering Vercel Free + HF Spaces Free + Qdrant Cloud Free Forever (`1 GB RAM, 4 GB Disk`). |

---

## RAG Architecture Progression: Level 1 -> Level 2 (`Fast RAG`) -> Level 3 (`Agentic Tools`)

1. **Level 1 (Linear RetrievalQA, `malay-qa-bot-rag` 2025 baseline):** Single-shot query -> top-k vector search -> prompt stuffing -> generation. No routing, no reranker confidence check, no retries, and brittle numeric table lookups.
2. **Level 2 (`Fast RAG`, Default in `/chat` & `/studio`):** Adaptive confidence-gated LangGraph state machine (`max_retries=2`). Runs `<5ms` history-aware `QueryRouter` (handling `direct`, `explain_previous`, `retry_previous`, `followup_lookup`, `single_collection`, `multi_doc_compare`), Attempt-0 fast-path hybrid Dense+Sparse RRF retrieval with cross-collection fallback in `auto` mode, ONNX Cross-Encoder 3-band confidence gating (`tau_high=0.65`, `tau_low=0.25`), pre-emit `StreamingCitationGuard`, and bilingual `GracefulRefusal`.
3. **Level 3 (`Agentic Tools`, Opt-In Toggle in `/chat` & `/studio`):** Bounded native tool-calling loop (`max_steps=5`) where the LLM dynamically plans multi-step research across 4 read-only, collection-scoped tools:
   - `list_kb_documents`: Inspects indexed documents and spreadsheet table schemas inside the allowed collection scope.
   - `hybrid_search`: Runs Qdrant Dense+Sparse RRF + ONNX Cross-Encoder reranking on targeted sub-queries.
   - `read_document_section`: Hydrates full parent chunks for exact clause verification across specified pages.
   - `query_tabular_data`: Executes deterministic Python/SQLite aggregations (`sum`, `avg`, `min`, `max`, `count`, `group_by`, equality filters) over `.xlsx`/`.csv` datasets and attaches verified citation provenance.

---

## OCR & Document Parsing Trade-Off (`Docling + RapidOCR` vs `PaddleOCR-VL-1.6`)

| Parser Engine | Hardware Tier | Memory Footprint | CPU Speed | Role in `v3.2` |
| :--- | :--- | :---: | :---: | :--- |
| **IBM Docling + RapidOCR ONNX** (`docling_rapidocr`) | 16 GB CPU workstation / `$0` HF Space | `~1.5 to 3.0 GB RAM` | `~1 to 2s / page` | **Active Default.** Unified layout-aware parsing across PDF, DOCX, XLSX, CSV, MD, TXT, PNG, and JPG without requiring a GPU. |
| **PaddleOCR-VL-1.6 (0.9B VLM)** (`paddleocr_vl`) | GPU (`>= 16 GB VRAM`) | `~8 to 10 GB RAM/VRAM` | Slow on CPU (OOM risk) | **Documented Pluggable Extension Seam.** Registered in `DocumentParserRegistry` for GPU deployments requiring dense chart, formula, or handwritten VLM OCR; intentionally excluded from CPU defaults to keep 16 GB RAM hosts stable. |
| **Cloud Vision OCR** (`cloud_vision`) | External Vision API (BYOK) | Minimal local RAM | API-bound | **Optional BYOK Extension Seam** for complex scanned layouts. |

---

## Verified `v3.0 -> v3.1` Live Benchmark Results

All metrics below were measured live on a **16 GB RAM CPU-only Windows workstation** (`Ollama Qwen3.8-4B-Distill-GGUF:Q4_K_M` + FastEmbed ONNX `BAAI/bge-m3` / `bge-reranker-v2-m3-int8`) and live **DeepSeek V4 (`deepseek-flash` / `DeepSeek-V4.1-Flash-1017`)** across a 12-sample stratified EN/BM/BM-EN subset (10 answerables + 2 unanswerable refusal traps):

| Metric | `v3.0` Baseline (`LOCAL_ONPREM` CPU) | `v3.1` Upgraded (`LOCAL_ONPREM` CPU) | `v3.1` Upgraded (`CLOUD_API` `deepseek-flash`) |
| :--- | :---: | :---: | :---: |
| **Median Answerable Latency** | `310.56s` | **`24.63s`** (**`12.6x` faster**) | **`4.23s`** (**`73.4x` faster**) |
| **Headline BM-EN OT Query (`auto`)** | `310.56s` (`0` citations) | **`38.69s`** (`1` verified citation) | **`5.79s`** (`1` inline citation, **`72.0%` prefix cache hit**) |
| **Direct Greeting (`Hai, apa khabar?`)** | `~25s+` (LLM router) | **`5.29s`** (`0ms` deterministic router) | **`0.67s`** (`TTFT 579ms`, `0` retrieval calls) |
| **DeepSeek Prefix Context Cache Hit** | Not verified live | Local Ollama KV prefix cache | **`1,536 to 2,176` tokens/req (`72% to 84%` hit rate)** |
| **Answerable Citation Reliability** | `0%` on 4B OT query | **`100%` (10/10)** verified citations | **`100%` (10/10)** verified inline citations |
| **Unanswerable Trap Refusal Accuracy** | `100%` | **`100%` (2/2)** (`0` hallucinations) | **`100%` (2/2)** (`0` hallucinations, `10.8 to 16.3s`) |

### 3-Judge Hybrid Evaluation Pipeline & Confidence Cascade (`arXiv:2609.26550`)

Measured live via `python -m eval_harness.runner` across **12 stratified samples** (`benchmark_report_v31.md` / `benchmark_report_v31_local.md`):

| Benchmark Suite & Judge | Composite | Faithfulness | Relevancy | Context Prec / Recall | Refusal Acc | Pass Rate | Escalation % | P50 Latency | Total Cost | Score StdDev ($\sigma$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CLOUD_API` (`deepseek-flash`, 12 x 3 runs = 36 verdicts/judge)** | | | | | | | | | | |
| `LocalNLIVerifier` (`mDeBERTa-v3` ONNX) | `0.8670` | `0.7870` | `0.9414` | `1.000 / 0.873` | `1.000` | **`100.0%`** | - | `1,818 ms` | **`$0.000000`** | **`0.000000`** |
| `DeepSeekLLMJudge` (`deepseek-flash`) | `0.9995` | `0.9986` | `1.0000` | `0.972 / 1.000` | `1.000` | **`100.0%`** | - | `1,892 ms` | `$0.033362` | `0.000803` |
| **`ConfidenceCascade` (`LocalNLI -> deepseek-flash @ 0.85`)** | **`0.9824`** | **`0.9744`** | **`0.9913`** | **`0.986 / 0.982`** | **`1.000`** | **`100.0%`** | **`66.7%`** | `4,093 ms` | **`$0.026804`** (`-19.7%`) | **`0.000000`** |
| **`LOCAL_ONPREM` (`Qwen3.8-4B-Distill`, air-gapped 3-way)** | | | | | | | | | | |
| `LocalNLIVerifier` (`mDeBERTa-v3` ONNX, 3 runs) | `0.8542` | `0.7598` | `0.9302` | `1.000 / 0.873` | `1.000` | **`100.0%`** | - | `1,579 ms` | **`$0.000000`** | **`0.000000`** |
| `DeepSeekLLMJudge` (`ollama:Qwen3.8-4B`) | `1.0000` | `1.0000` | `1.0000` | `1.000 / 1.000` | `1.000` | **`100.0%`** | - | `23,779 ms` | `$0.000000` | `0.000000` |
| **`ConfidenceCascade` (`LocalNLI -> ollama @ 0.85`)** | **`0.9790`** | **`0.9720`** | **`0.9825`** | **`1.000 / 0.982`** | **`1.000`** | **`100.0%`** | **`58.3%`** | **`1.80x` speedup** | **`$0.000000`** (`-41.7%` compute) | **`0.000000`** |

- **Inter-Judge Agreement (Cohen's Kappa):** **`1.0000`** (`100.00%` raw `PASS`/`FAIL` agreement across all judge pairs).
- **`v3.2` Decision & LLM Judge Expansion:** `DecisionModelAsJudge` targets OpenRouter's native `POST https://openrouter.ai/api/v1/decisions` (`typesafe/jev-1.16`), Google Gemini `v1beta` (`gemini-decision-2`), and air-gapped local ONNX NLI; `LLMAsAJudge` supports OpenAI-compatible, Anthropic, Gemini, and Ollama backends uniformly.

---

## Dual-Surface Modular Monolith UI (`/chat` + `/studio`)

### 1. Executive & End-User Chat Workspace (`/chat`)
Clean layout with full Markdown + GFM tables (`react-markdown` + `remark-gfm`), **`Fast RAG` vs `Agentic Tools`** mode toggle, **Provider / BYOK Settings Drawer** + live hosted demo quota pill (`Quota: X/10 hr · Y/25 day`), Auto-Collection Routing (`All Collections (Auto)`), collapsible 1-line Agent Trace & Tool-Call Stepper linking to `/studio?trace=<id>`, Slash Commands (`/hr`, `/it`, `/auto`, `/local`, `/cloud`, `/compare`), Copy / Regenerate / feedback, and an **auto-hiding `Verified Source` Evidence Drawer**.

| Clean Executive `/chat` Workspace | Clickable Citation Pill -> Rendered Markdown Evidence Drawer |
| :---: | :---: |
| ![Executive /chat Workspace](docs/screenshots/chat-workspace-v31.png) | ![Verified Source Evidence Drawer](docs/screenshots/chat-evidence-drawer-v31.png) |

### 2. Developer Glass-Box Observability Console (`/studio`)
Dedicated 4-tab engineering console synced live with `/chat` via `BroadcastChannel`: Live Playground (`Fast RAG` & `Agentic Tools`) + Attempt/Tool Waterfall, Multi-Format Knowledge Base & Chunk Inspector (with `PDF`, `DOCX`, `XLSX`, `CSV`, `PNG/OCR`, `JPG/OCR` badges and doc-type filters), Evaluation & Calibration Hub + feedback JSONL export, and Runtime Health diagnostics (including `parser_engines`).

| Tab 1: Attempt Waterfall & Reranker Scores | Tab 2: ParentChunk & ChildChunk Inspector |
| :---: | :---: |
| ![Studio Attempt Trace Waterfall](docs/screenshots/studio-trace-waterfall-v31.png) | ![Studio Parent/Child Chunk Inspector](docs/screenshots/studio-chunk-inspector-v31.png) |

| Tab 3: Eval & Calibration Hub | Tab 4: Runtime Health & Guardrail Parameters |
| :---: | :---: |
| ![Studio Eval and Calibration Hub](docs/screenshots/studio-eval-hub-v31.png) | ![Studio Runtime Health](docs/screenshots/studio-runtime-health-v31.png) |

---

## Unified End-to-End System Architecture (`v3.2`)

```mermaid
flowchart TD
    subgraph UI_Tier["1. Dual-Surface Next.js 15 App Router UI (/chat + /studio)"]
        ChatUI["/chat Workspace<br/>Fast RAG / Agentic Tools Toggle | BYOK Drawer | Quota Pill | Evidence Drawer"]
        StudioUI["/studio Developer Console<br/>Live BroadcastChannel Sync | Trace Waterfall | Multi-Format KB | Eval Hub"]
    end

    subgraph Ingest_Track["2. Multi-Format Ingestion Pipeline (Docling + RapidOCR + Tabular SQL)"]
        Hash["SHA-256 Deduplicator (HTTP 202 -> asyncio.to_thread)"]
        Parser["DoclingRapidOCRParser<br/>PDF, DOCX, XLSX, CSV, MD, TXT, PNG/JPG OCR"]
        Chunker["Two-Tier Hierarchical Chunker + Tabular Extractor<br/>ParentChunks + Breadcrumb ChildChunks + SQLite Tables"]
        FastEmbedIngest["FastEmbed ONNX<br/>Dense (bge-m3) + Sparse (bm25)"]
        Hash --> Parser --> Chunker --> FastEmbedIngest
    end

    subgraph Storage_Tier["3. Shared Sovereign Persistence Layer"]
        SQLite[("SQLite WAL Async (aiosqlite)<br/>collections | documents | parent_chunks | tabular_datasets<br/>chat_history | execution_traces | message_feedback")]
        Qdrant[("Qdrant Vector DB (Local or Cloud Free 1GB)<br/>Dense + Sparse BM25 RRF + collection_id Payload Index")]
    end

    subgraph Retrieval_Modes["4. Dual Retrieval Engine (Global 10/hr, 25/day IP Rate Limit)"]
        FastMode["Level 2: Fast RAG (Bounded LangGraph, max_retries=2)<br/>History-Aware Router -> Hybrid RRF -> Cross-Encoder Gate -> Grader -> Citations"]
        AgenticMode["Level 3: Agentic Tools (max_steps=5)<br/>list_kb_documents | hybrid_search | read_document_section | query_tabular_data"]
    end

    subgraph Provider_Seam["5. Provider-Agnostic LLMProviderRegistry + Session-Only BYOK"]
        Providers["OpenAI-Compatible (DeepSeek, OpenAI, OpenRouter, Groq, Together, vLLM)<br/>Anthropic (/v1/messages) | Google Gemini (v1beta) | Local Ollama (/api/chat)"]
    end

    subgraph Eval_Tier["6. Decoupled Provider-Agnostic Evaluation Pipeline (eval/ CLI)"]
        EvalRunner["golden_dataset.jsonl (36) + golden_dataset_v32_multiformat.jsonl (18)<br/>LLMAsAJudge | DecisionModelAsJudge (OpenRouter JEV-1.16, Gemini Decision 2, Local NLI)"]
    end

    StudioUI --> Hash
    Chunker --> SQLite
    FastEmbedIngest --> Qdrant
    ChatUI -->|"POST /api/v1/chat/stream (rag_mode=fast|agentic)"| FastMode
    ChatUI -->|"POST /api/v1/chat/stream (rag_mode=agentic)"| AgenticMode
    FastMode <--> Qdrant
    FastMode <--> SQLite
    AgenticMode <--> Qdrant
    AgenticMode <--> SQLite
    FastMode <--> Providers
    AgenticMode <--> Providers
    EvalRunner -->|"HTTP SSE Contract"| FastMode
```

---

## Quickstart (`LOCAL_ONPREM`, `CLOUD_API`, & `$0/mo` Public Hosting)

### Option A: Containerized Stack (`Docker Compose`)

```bash
# 1. Configure runtime environment
cp .env.example .env

# 2. Launch with host Ollama or cloud provider
ollama pull hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M
docker compose up --build -d

# 3. Seed demo collections OR download and seed the 21 real public KB documents
curl -X POST http://localhost:8000/api/v1/collections/seed
python scripts/curate_real_kb.py --seed-api http://localhost:8000

# Open Chat Workspace:       http://localhost:3000/chat
# Open Developer Studio:     http://localhost:3000/studio
# Open FastAPI Swagger Docs: http://localhost:8000/docs
```

### Option B: Zero-Cost (`$0/mo`) Public Cloud Hosting

Follow **[docs/Deployment-Zero-Cost.md](docs/Deployment-Zero-Cost.md)** to deploy `frontend/` to Vercel Free, `backend/` (`Dockerfile.hf`) to Hugging Face Spaces Free (`16 GB RAM, 2 vCPU`), and hybrid vectors to Qdrant Cloud Free Forever (`1 GB RAM, 4 GB Disk`).

---

## Documentation Index

- **[Zero-Cost (`$0/mo`) Deployment Guide (`docs/Deployment-Zero-Cost.md`)](docs/Deployment-Zero-Cost.md)** - Vercel Free + HF Spaces Free 16GB CPU Docker + Qdrant Cloud Free Forever + BYOK & rate-limit setup.
- **[Product Requirements Document (`docs/PRD.md`)](docs/PRD.md)** - Problem statement, user stories, locked specifications, and edge-case mitigations.
- **[System Architecture Guide (`docs/Architecture.md`)](docs/Architecture.md)** - Component seams, SQLite & Qdrant schemas, LangGraph workflow, and SSE contracts.
- **[Design System (`docs/Design-System.md`)](docs/Design-System.md)** - UI tokens, dual-surface layout, Agent Execution Stepper, and Evidence Drawer specs.
- **[Evaluation Pipeline Sub-Project (`docs/Eval-Subproject.md`)](docs/Eval-Subproject.md)** - `BaseJudgeEvaluator` seam, 3-Judge Hybrid scoring, Confidence Cascade, and Cohen's Kappa reporting.
- **[Standalone Evaluation Pipeline Guide (`eval/README.md`)](eval/README.md)** - Setup and CLI benchmark commands.
- **[Next.js Frontend Workspace Guide (`frontend/README.md`)](frontend/README.md)** - `/chat` + `/studio` components, typed `ReadableStream` SSE client, and Vitest/build commands.
- **[Domain & Architecture Glossary (`GLOSSARY.md`)](GLOSSARY.md)** - Canonical project vocabulary.
- **[Agent Engineering Rules (`AGENTS.md`)](AGENTS.md)** - Architectural invariants, TDD discipline, and verification commands.

---

## Verified Test Suites & Evaluation Commands (`125` Automated Tests)

```bash
# Backend unit, ingestion, Docling/RapidOCR, tabular SQL, LangGraph, Agentic Tools & SSE tests (82 tests, ruff clean)
cd backend && .venv/Scripts/ruff.exe check app tests && .venv/Scripts/pytest.exe tests -v

# Standalone provider-agnostic evaluation pipeline tests & lint (25 tests, ruff clean)
cd eval && .venv/Scripts/ruff.exe check eval_harness tests && .venv/Scripts/pytest.exe tests -v

# Next.js workspace typecheck, ESLint, Vitest (18 tests) & production build
cd frontend && npm run typecheck && npm run lint && npm test -- --run && npm run build

# Download and checksum-verify all 21 real public KB documents (into gitignored data/real_kb/)
python scripts/curate_real_kb.py --output-dir data/real_kb
```

---

## Known Limitations & Honest Deferred Production Roadmap

This `v3.2` release prioritizes `$0/mo` infrastructure, provider agnosticism, multi-format CPU parsing with deterministic tabular queries, and strict test verification. Operational boundaries and intentionally deferred future work:

- **Single-Tenant Auth Scope:** `collection_id` payload isolation is enforced strictly at both Qdrant and SQLite tool query boundaries, while multi-tenant JWT/RBAC authentication and `/studio` admin role separation remain deferred for enterprise multi-user deployments.
- **GPU Multimodal VLM OCR (`PaddleOCR-VL-1.6`):** `DoclingRapidOCRParser` runs reliably inside 16 GB CPU RAM; `PaddleOCR-VL-1.6` (0.9B VLM) is intentionally kept as an optional GPU extension seam in `DocumentParserRegistry` to avoid 8 to 10 GB RAM OOM failures on free CPU tiers.
- **Single-Node Persistence & In-Memory Rate Limiter:** SQLite WAL + FastAPI `BackgroundTasks` + `InMemoryIPRateLimiter` are designed for single-container deployment (local workstation or single HF Space). Multi-replica production scaling transitions to PostgreSQL + Redis rate-limit counters + ARQ/Celery ingestion workers.
- **Upstream `ragas` Adapter Integration:** `v3.2` uses direct structured-JSON prompts (`LLMAsAJudge`) and calibrated decision endpoints (`DecisionModelAsJudge`) for deterministic schema compliance and rate-limit resilience; a retry-aware upstream `ragas` adapter remains planned for cross-framework benchmarking.
- **Live Cloud Decision Benchmarks:** `DecisionModelAsJudge` (OpenRouter `POST /api/v1/decisions` `typesafe/jev-1.16` and Google Gemini `v1beta` `gemini-decision-2`) and `LLMAsAJudge` (OpenAI-compat, Anthropic, Gemini, Ollama) are fully unit-tested via HTTP contract mocks; live paid API benchmark runs over the 18-item `golden_dataset_v32_multiformat.jsonl` require user-supplied API keys at runtime.

---

## Author

**Amirulhazym** | [GitHub](https://github.com/amirulhazym) · [Previous Prototype (`malay-qa-bot-rag`)](https://github.com/amirulhazym/malay-qa-bot-rag)
