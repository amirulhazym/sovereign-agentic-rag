# Sovereign Agentic RAG (`sovereign-agentic-rag` v3.2.2)

**A bilingual (EN / BM / BM-EN Code-Switching), provider-agnostic Agentic RAG platform built for `$0/mo` hosting infrastructure paired with controlled owner-funded DeepSeek cloud inference (zero signup, zero API key required for first-time visitors), local Ollama Qwen on-prem sovereignty, optional session-only BYOK (free or paid models), shared pre-retrieval conversational routing (`Fast RAG` + `Agentic Tools`), safe domain acronym retrieval recovery, Docling + RapidOCR ingestion with deterministic SQL tabular aggregation, server-enforced public-demo security, and a 3-Judge Hybrid + 300-scenario bilingual evaluation pipeline.**

> **Release Status (`v3.2.2`):** End-to-end across **Backend (`backend/`)**, **Dual-Surface Next.js UI (`frontend/`: `/chat` Workspace + `/studio` Developer Console)**, **Standalone Evaluation Pipeline (`eval/` including 300 reviewed bilingual scenarios)**, **Shared Pre-Retrieval Conversational Routing & Live Capabilities (`GET /api/v1/capabilities`)**, **21 Curated Real Public KB Manifest (`data/real_kb_manifest.json`)**, **Server-Enforced Public Demo Security**, **SQLite-Persisted Rate/Spend Safeguards**, and **`$0/mo` Altare Singapore Deployment Templates (`Dockerfile.altare`, `.env.altare.example`, `docs/Deployment-Altare.md`, `frontend/vercel.json`)**. Docker `linux/amd64` container image build and manual Altare backend rollout remain separate owner-authorized steps (Docker CLI is absent on the local Windows workstation).

---

## Architecture & Cost Model (Hosting vs Inference)

| Dimension | Implemented Strategy |
| :--- | :--- |
| **Hosting Infrastructure (`$0/mo` Target)** | **Vercel Free** (`frontend/`), **Altare Free Singapore** (`linux/amd64`, `4096 MiB` RAM, ~`1.25` CPU, `15360 MiB` disk, `Dockerfile.altare`), and **Embedded Qdrant** on persistent `/data` volume (replaces HF Spaces Free Docker, which now requires paid PRO, and distant Qdrant Cloud free regions). |
| **Public Default Cloud Inference (`Fast cloud`)** | **Server-managed DeepSeek (`deepseek-flash` -> `DeepSeek-V4.1-Flash-1214`)** funded by the project owner with Prefix Context Caching (`72% to 84%` measured hit rate). Recruiters and hiring teams open the site and get real grounded answers, citations, and multi-turn chat **immediately without an account or API key**. |
| **Local / On-Prem Inference (`Private local`)** | **Ollama Qwen3.8 (`Qwen3.8-4B-Distill` / `9B`)** + local FastEmbed ONNX (`bge-m3` + `bge-reranker-v2-m3-int8`) preserved for air-gapped local development and on-premises deployments; exempt from paid cloud quotas (`RATE_LIMIT_EXEMPT_LOCAL_MODE=true`). |
| **3-Layer Cost & Abuse Safeguards** | (1) **Per-IP Cloud Quota:** `10/hr, 25/day` (`1` question = `1` quota for both `Fast RAG` and `Agentic Tools`; zero-LLM deterministic turns exempt via `RATE_LIMIT_EXEMPT_DETERMINISTIC_REPLIES=true`) with friendly `429` wait guidance + 1-click **`Use your own API key (BYOK)`** recovery button. (2) **Global Daily Safeguards (SQLite-Persisted):** `GLOBAL_DAILY_SPEND_CAP_USD=0.70` (~RM 3/day) with pre-execution conservative reservation and `GLOBAL_DAILY_HOSTED_QUERIES=500` (up to `20` users hitting `25/day` each). (3) **Separate Anti-Abuse Guard:** `60 req/hr` per IP (`ABUSE_RATE_LIMIT_EXCEEDED`, `byok_bypassable=false`, never suggesting BYOK) metered on every request including deterministic replies, BYOK, and `/providers/test`. |
| **First-Class Optional BYOK (Free & Paid Models)** | Visitors, developers, and reviewers can supply any compatible free-tier or paid provider key (DeepSeek, OpenAI, Anthropic, Google Gemini, OpenRouter free/paid, Groq, Together AI, Ollama, or custom OpenAI-compatible) in React memory only (never stored in `localStorage`, cookies, or SQLite). BYOK bypasses owner-funded DeepSeek quotas while remaining under platform anti-abuse and SSRF controls. |

---

## Core Capabilities (`v3.2.2`)

| Area | Implemented Capabilities |
| :--- | :--- |
| **Shared Pre-Retrieval Conversation Router & Live Capabilities (`v3.2.2`)** | `decide_conversation_action()` (`conversation_router.py`) runs before embeddings, vector search, reranking, or LLM billing across both `Fast RAG` and `Agentic Tools`. Introduces the assistant persona **`Rara`** (`"I am Rara, your Agentic RAG, ..."` / BM `"Saya Rara, pembantu Agentic RAG ..."`), strips standalone greeting wrappers without losing factual subqueries, uses whole-word matching, serves accurate read-only/local/collection facts via `GET /api/v1/capabilities` (zero secrets, backward-compatible `404` fallback), clarifies ambiguous requests without inventing prior context, and prepends brief intros on mixed social+factual turns. |
| **Safe Acronym Retrieval Recovery (`v3.2.2`)** | `expand_retrieval_query()` (`retrieval_query.py`) expands domain acronyms (`DR`, `RTO`, `RPO`, `OT`, `WFH`, `PDPA`, `travel claim`) using whole-word boundaries across both `Fast RAG` and `Agentic Tools`, scoring expanded/rewritten queries in `CrossEncoderReranker` only when raw scores fall below `tau_high=0.65`, while preserving default `0.25`/`0.65` gates and explicit collection scope. |
| **Provider-Agnostic LLM Registry & BYOK (`R1`)** | Unified `LLMProviderRegistry` supporting **OpenAI-compatible** (DeepSeek, OpenAI, OpenRouter, Groq, Together AI, vLLM, LM Studio), **Anthropic** (`/v1/messages`), **Google Gemini** (`v1beta` with `x-goog-api-key`), and **Local Ollama** (`/api/chat` with `think: false`). |
| **Multi-Format Ingestion & Deterministic Tabular SQL (`R2`)** | Unified `DocumentParser` seam (`DoclingRapidOCRParser` behind `DocumentParserRegistry`) supporting **`.pdf`, `.md`, `.txt`, `.docx`, `.xlsx`, `.csv`, `.png`, `.jpg`**, Google Docs/Sheets export URL normalization, and SQLite `tabular_datasets` storage for exact deterministic aggregations (`sum`, `avg`, `min`, `max`, `count`, `group_by`) without LLM arithmetic guessing. Includes `scripts/curate_real_kb.py` and `data/real_kb_manifest.json` referencing 21 official public documents. |
| **Dual Retrieval: `Fast RAG` vs `Agentic Tools` (`R3`)** | **Level 2 `Fast RAG`** (bounded LangGraph state machine, `max_retries=2`, `<5ms` deterministic router, ONNX cross-encoder 3-band confidence gate) and **Level 3 `Agentic Tools`** (opt-in bounded native tool-calling loop, `max_steps=5`, with 4 strictly read-only, collection-scoped tools: `list_kb_documents`, `hybrid_search`, `read_document_section`, `query_tabular_data`). |
| **Public-Demo Security Controls (`R2` Hardening)** | Server-enforced Studio Admin authentication (`HttpOnly` HMAC-SHA256 signed cookies + Bearer tokens via `POST /api/v1/studio/verify-pin`, fail-closed when `PUBLIC_DEMO_MODE=true`), per-visitor chat session isolation (`visitor_id` scoping via signed cookie + `X-Visitor-Token`), read-only public demo KB protection (`403` for anonymous KB mutations), strict outbound HTTPS + host allowlist + IP/DNS SSRF guard on BYOK overrides, proxy-aware rate limiting (`TRUST_PROXY_HEADERS`), `413` upload size caps, and automatic secret redaction in error envelopes. |
| **Provider-Agnostic Evaluation Pipeline (`R4` & `v3.2.2` Extension)** | Decoupled `eval/` package (`pyproject.toml` + `rag-eval` CLI, zero `backend/` coupling) exposing **`LLM-as-a-Judge` (`LLMAsAJudge`)** (OpenAI-compat, Anthropic, Gemini, Ollama) and **`DecisionModel-as-a-Judge` (`DecisionModelAsJudge`)** (native **OpenRouter Decisions API v1** `POST https://openrouter.ai/api/v1/decisions` using `OPENROUTER_API_KEY` for `typesafe/jev-1.16` and **evaluation-only `google/gemini-decision-2`**, plus air-gapped local ONNX NLI `mDeBERTa-v3`). Uses two isolated calls per sample (evidence-only vs reference-grounded), fails closed on refusals, gates `ConfidenceCascadeEvaluator` strictly on calibrated `model_confidence`, and includes 36 bilingual + 18 multi-format + 300 conversational + 12 adversarial control fixtures. |
| **Zero-Cost (`$0/mo`) Deployment Templates (`R5`)** | Active target templates for **Altare Free Singapore** (`Dockerfile.altare`, `.env.altare.example`, `docs/Deployment-Altare.md`) with embedded Qdrant on `/data` and **Vercel Free** (`frontend/vercel.json`). Optional `Dockerfile.hf` retained for paid HF PRO / remote Qdrant setups. |

---

## Dual-Surface Interface (`/chat` and `/studio`)

### 1. End-User Chat Workspace (`/chat`)
Warm white and soft gray layout with orange primary controls (`#f5611b`), `Inter` and `Lora` local fonts, **Private local** (`LOCAL_ONPREM`) vs **Fast cloud** (`CLOUD_API`) inference selector, **Fast RAG** vs **Agentic Tools** retrieval toggle, isolated **Collection** switcher, **Provider Settings** drawer + hosted demo quota badge, clickable verified source citations opening an auto-hiding **Verified Source** drawer (side panel on desktop, bottom sheet on mobile), and slash commands (`/hr`, `/it`, `/auto`, `/local`, `/cloud`, `/compare`).

| Desktop `/chat` Welcome Workspace (`1440x900`) | Active Markdown Table + Verified Source Drawer (`1440x900`) |
| :---: | :---: |
| ![Agentic RAG Desktop Chat Workspace](docs/screenshots/chat-workspace-v32.png) | ![Agentic RAG Verified Source Drawer](docs/screenshots/chat-evidence-drawer-v32.png) |

### 2. Developer Studio (`/studio`) & Mobile Experience (`390x844`)
Server-authenticated 4-tab console (`Playground`, `Knowledge base`, `Evaluation`, `Health`) synced live with `/chat` via `BroadcastChannel`, plus responsive mobile navigation drawer and bottom sheets verified across `320px` to `1920px`.

| Developer Studio Playground & Live Traces | Developer Studio Runtime Health & Parameters |
| :---: | :---: |
| ![Developer Studio Playground](docs/screenshots/studio-playground-v32.png) | ![Developer Studio Runtime Health](docs/screenshots/studio-runtime-health-v32.png) |

| Studio Multi-Format Knowledge Base & Chunks | Mobile `/chat` Read-Only Help (`390x844`, `v3.2.2`) |
| :---: | :---: |
| ![Developer Studio Knowledge Base](docs/screenshots/studio-kb-v32.png) | ![Agentic RAG Mobile Read-Only Help](docs/screenshots/chat-mobile-v322-readonly-help.png) |

| Mobile `/chat` Grounded DR Matrix (`390x844`, `v3.2.2`) | Mobile `/chat` Welcome Workspace (`390x844`) |
| :---: | :---: |
| ![Agentic RAG Mobile DR Matrix](docs/screenshots/chat-mobile-v322-dr-matrix.png) | ![Agentic RAG Mobile Workspace](docs/screenshots/chat-mobile-v32.png) |

---

## Unified System Architecture (`v3.2`)

```mermaid
flowchart TD
    subgraph UI_Tier["1. Dual-Surface Next.js 15 App Router UI (/chat + /studio)"]
        ChatUI["/chat Workspace<br/>Private local / Fast cloud | Fast RAG / Agentic Tools | BYOK Drawer | Verified Source Sheet"]
        StudioUI["/studio Developer Console<br/>Server-Enforced PIN Auth | Trace Waterfall | Multi-Format KB | Eval Hub | Health"]
    end

    subgraph Security_Edge["2. Security & Policy Enforcement Layer (FastAPI)"]
        Sec["SecurityManager + SQLiteRateLimiter<br/>Studio HMAC Auth | Visitor Session Scoping | Public Read-Only KB Guard<br/>BYOK Outbound HTTPS + SSRF Allowlist | Persisted 10/hr, 25/day & Spend Caps | 413 Upload Cap"]
    end

    subgraph Ingest_Track["3. Multi-Format Ingestion Pipeline (BackgroundTasks -> asyncio.to_thread)"]
        Hash["SHA-256 Deduplicator (HTTP 202 Accepted)"]
        Parser["DoclingRapidOCRParser<br/>PDF, DOCX, XLSX, CSV, MD, TXT, PNG/JPG OCR"]
        Chunker["Two-Tier Hierarchical Chunker + Tabular Extractor<br/>ParentChunks + Breadcrumb ChildChunks + SQLite Tables"]
        FastEmbedIngest["FastEmbed ONNX<br/>Dense (bge-m3) + Sparse (bm25)"]
        Hash --> Parser --> Chunker --> FastEmbedIngest
    end

    subgraph Storage_Tier["4. Persistence Layer"]
        SQLite[("SQLite WAL Async (aiosqlite)<br/>collections | documents | parent_chunks | tabular_datasets<br/>chat_sessions (visitor_id) | chat_messages | execution_traces | message_feedback")]
        Qdrant[("Qdrant Vector DB (Local or Cloud Free 1GB)<br/>Dense + Sparse BM25 RRF + collection_id Payload Index")]
    end

    subgraph Retrieval_Modes["5. Dual Retrieval Engine"]
        FastMode["Level 2: Fast RAG (Bounded LangGraph, max_retries=2)<br/>Deterministic Router -> Hybrid RRF -> ONNX 3-Band Gate -> Grader -> Citations / Refusal"]
        AgenticMode["Level 3: Agentic Tools (max_steps=5)<br/>list_kb_documents | hybrid_search | read_document_section | query_tabular_data"]
    end

    subgraph Provider_Seam["6. Provider-Agnostic LLMProviderRegistry + Session-Only BYOK"]
        Providers["OpenAI-Compatible (DeepSeek, OpenAI, OpenRouter, Groq, Together, vLLM)<br/>Anthropic (/v1/messages) | Google Gemini (v1beta) | Local Ollama (/api/chat)"]
    end

    subgraph Eval_Tier["7. Standalone Evaluation Pipeline (eval/ CLI)"]
        EvalRunner["golden_dataset.jsonl (36) + golden_dataset_v32_multiformat.jsonl (18)<br/>LLMAsAJudge | DecisionModelAsJudge (OpenRouter JEV-1.16, Gemini Decision 2, Local NLI)"]
    end

    ChatUI --> Sec
    StudioUI --> Sec
    Sec --> Hash
    Chunker --> SQLite
    FastEmbedIngest --> Qdrant
    Sec -->|"rag_mode=fast"| FastMode
    Sec -->|"rag_mode=agentic"| AgenticMode
    FastMode <--> Qdrant
    FastMode <--> SQLite
    AgenticMode <--> Qdrant
    AgenticMode <--> SQLite
    FastMode <--> Providers
    AgenticMode <--> Providers
    EvalRunner -->|"HTTP SSE Contract"| Sec
```

---

## RAG Architecture Progression: Level 1 -> Level 2 (`Fast RAG`) -> Level 3 (`Agentic Tools`)

1. **Level 1 (Linear RetrievalQA, `malay-qa-bot-rag` 2025 baseline):** Single-shot query -> top-k vector search -> prompt stuffing -> generation. No intent routing, no reranker confidence gate, no retries, and unreliable numeric lookups over tables.
2. **Level 2 (`Fast RAG`, Default):** Bounded LangGraph state machine (`max_retries=2`). Runs deterministic Python `QueryRouter` (`direct`, `explain_previous`, `retry_previous`, `followup_lookup`, `single_collection`, `multi_doc_compare`), Attempt-0 hybrid Dense+Sparse RRF retrieval with automatic cross-collection fallback in `auto` mode, ONNX Cross-Encoder 3-band confidence gating (`tau_high=0.65`, `tau_low=0.25`), pre-emit `StreamingCitationGuard`, and bilingual `GracefulRefusal`.
3. **Level 3 (`Agentic Tools`, Opt-In):** Bounded native tool-calling loop (`max_steps=5`) where the LLM plans multi-step research across 4 strictly read-only, collection-scoped tools (`list_kb_documents`, `hybrid_search`, `read_document_section`, `query_tabular_data`).

---

## OCR & Document Parsing Trade-Off (`Docling + RapidOCR` vs `PaddleOCR-VL-1.6`)

| Parser Engine | Hardware Tier | Memory Footprint | CPU Speed | Role in `v3.2` |
| :--- | :--- | :---: | :---: | :--- |
| **Docling + RapidOCR ONNX** (`docling_rapidocr`) | 16 GB CPU workstation / `$0` HF Space | `~1.5 to 3.0 GB RAM` | `~1 to 2s / page` | **Active Default.** Unified layout-aware parsing across PDF, DOCX, XLSX, CSV, MD, TXT, PNG, and JPG without requiring a GPU. Falls back cleanly to PyMuPDF4LLM, `python-docx`, `openpyxl`, and RapidOCR when optional `docling` (`requirements-ocr.txt`) is not installed. |
| **PaddleOCR-VL-1.6 (0.9B VLM)** (`paddleocr_vl`) | GPU (`>= 16 GB VRAM`) | `~8 to 10 GB RAM/VRAM` | Slow on CPU (OOM risk) | **Documented Optional Seam.** Listed in `DocumentParserRegistry` for GPU deployments needing dense chart or formula VLM OCR; excluded from CPU defaults to keep 16 GB hosts stable. |
| **Cloud Vision OCR** (`cloud_vision`) | External Vision API (BYOK) | Minimal local RAM | API-bound | **Documented Optional Seam** for scanned pages requiring remote VLM OCR. |

---

## Verified Benchmark Results (`v3.0` -> `v3.1` Historical Baseline)

> **Model Provenance Note:** Backend and evaluation code reference the rolling model alias `deepseek-flash`. As of Dec 2026, `deepseek-flash` resolves to **`DeepSeek-V4.1-Flash-1214`**. The live 12-sample benchmark numbers below were recorded on `2026-12-09` when `deepseek-flash` resolved to `DeepSeek-V4.1-Flash-1017` on a **16 GB RAM CPU-only Windows workstation** (`Ollama Qwen3.8-4B-Distill-GGUF:Q4_K_M` + FastEmbed ONNX `BAAI/bge-m3` / `bge-reranker-v2-m3-int8`); they are preserved as an honest historical baseline and have not been re-run on `1214`.

| Metric | `v3.0` Baseline (`LOCAL_ONPREM` CPU) | `v3.1` Upgraded (`LOCAL_ONPREM` CPU) | `v3.1` Upgraded (`CLOUD_API` `deepseek-flash`) |
| :--- | :---: | :---: | :---: |
| **Median Answerable Latency** | `310.56s` | **`24.63s`** (**`12.6x` faster**) | **`4.23s`** (**`73.4x` faster**) |
| **Headline BM-EN OT Query (`auto`)** | `310.56s` (`0` citations) | **`38.69s`** (`1` verified citation) | **`5.79s`** (`1` inline citation, **`72.0%` prefix cache hit**) |
| **Direct Greeting (`Hai, apa khabar?`)** | `~25s+` (LLM router) | **`5.29s`** (`0ms` deterministic router) | **`0.67s`** (`TTFT 579ms`, `0` retrieval calls) |
| **DeepSeek Prefix Context Cache Hit** | Not verified live | Local Ollama KV prefix cache | **`1,536 to 2,176` tokens/req (`72% to 84%` hit rate)** |
| **Answerable Citation Reliability** | `0%` on 4B OT query | **`100%` (10/10)** verified citations | **`100%` (10/10)** verified inline citations |
| **Unanswerable Trap Refusal Accuracy** | `100%` | **`100%` (2/2)** (`0` hallucinations) | **`100%` (2/2)** (`0` hallucinations, `10.8 to 16.3s`) |

### 3-Judge Hybrid Evaluation Pipeline & Confidence Cascade (`arXiv:2609.26550`)

Measured live via `python -m eval_harness.runner` across **12 stratified samples** (`eval/reports/benchmark_report_v31.md` and `benchmark_report_v31_local.md`):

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

- **Honest Interpretation:** Raw agreement was `100%` (`Cohen's Kappa = 1.0000`) because every judge marked all 12 baseline outputs `PASS`; measuring true disagreement discrimination requires adding intentionally degraded outputs. In the cloud run, the cascade cut cost by `19.7%` while adding wall-clock latency (`0.53x`) on escalated items because both stages ran sequentially.
- **Why Custom Structured-JSON Scoring Came Before Upstream `ragas`:** In the 2025 `malay-qa-bot-rag` pipeline, running upstream `ragas` across full knowledge bases on free-tier APIs hit RPM/TPM limits across generator and evaluator calls alongside unthrottled batch execution, causing partial failures that surfaced as `NaN` scores and `IndexError` on empty parsed lists. Direct structured-JSON scoring (`LLMAsAJudge`) and decision endpoints (`DecisionModelAsJudge`) were prioritized first for deterministic schema control and rate-limit resilience; a rate-limited upstream `ragas` adapter remains planned.

### `v3.2.2` Local Conversational Reliability & Real ONNX Retrieval Benchmark (`5bda048` vs `v3.2.2`)

Measured like-for-like on Windows 11 (`12` CPU cores, real cached ONNX `BAAI/bge-m3` + `Qdrant/bm25` + `BAAI/bge-reranker-v2-m3`, `tau_low=0.25`, `tau_high=0.65`, disposable SQLite + embedded Qdrant with the 4 built-in seed Markdown documents, zero-cost stubbed LLM generation -> **`$0.00` billed**; NOT live production DeepSeek traffic):

| Metric | Baseline `5bda048` (Real ONNX, `n=68`) | Candidate `v3.2.2` (Real ONNX, `n=68`) | Held-Out `v3.2.2` (`n=25`) | Full HTTP Routing Matrix (`n=265`, fake embed) |
| :--- | :---: | :---: | :---: | :---: |
| **Action Accuracy** | `38.24%` (`26/68`) | **`86.76%` (`59/68`)** | **`96.00%` (`24/25`)** | `54.72%` -> **`89.43%`** |
| **False-Direct Rate (over factual prompts)** | `18.18%` (`6/33`) | **`0.00%` (`0/33`)** | **`0.00%` (`0/12`)** | `7/166` -> **`1/166` (`0/109` dev)** |
| **Paired `"Hi, "` Short-Prompt Flips to `direct`** | `9/12` (`75.0%`) | **`0/12` (`0.0%`)** | - | `9/12` -> **`0/12`** |
| **False-Refusal Rate (over answerable prompts)** | `30.30%` (`10/33`) | **`24.24%` (`8/33`)** | **`0.00%` (`0/12`)** | - |
| **Recall@3 (historical label: final `citation_hit_at_k`)** | `42.42%` (`14/33`) | **`51.52%` (`17/33`)** | `66.67%` (`8/12`) | - |
| **Citation Support (historical label: filename presence)** | `51.52%` (`17/33`) | **`72.73%` (`24/33`)** | **`91.67%` (`11/12`)** | - |
| **Read-Only Upload-CTA Violations** | `29` | **`0`** | **`0`** | **`0`** |
| **Warm Latency `p50` / `p95` (`n=67`)** | `8,829 ms` / `13,776 ms` | **`3,591 ms`** / `32,410 ms` | **`3,368 ms`** / `14,762 ms` | `443 ms` / `1,068 ms` |
| **Peak Process RSS** | `2,533.2 MiB` | `2,562.9 MiB` | - | `192.5 MiB` |

- **Key Verified Prompts:** `"Hi, can you tell me about you, and what can you do?"` (`R001`: `refusal` `22.7s` w/ upload CTA -> deterministic `product_help` `306ms`, `0` LLM/search calls), `"What is the DR failover target?"` (`R038`: `refusal` `13.3s` -> `retrieve` `6.1s` citing `disaster_recovery_failover_runbook.md` p.1), `"What are the RPO and RTO targets for Tier-1 Critical workloads?"` (`R039` -> `R040` `"What about Tier-3?"` -> `R041` `"Terangkan dalam BM"`), and `"Can I upload files?"` (`R033` read-only vs `R034` local admin).
- **Metric Integrity Note:** In the stubbed-LLM run above, the historical labels `Recall@3` and `Citation Support` measured final SSE returned citation hits (`citation_hit_at_k`) and filename presence (`citation_filename_match`), not raw retriever candidate recall or semantic entailment. The updated `eval/eval_harness/v322_suite.py` now separates `citation_hit_at_k`, `doc_page_exact_match` (preventing cross-document page mismatch), `citation_filename_match`, `citation_identifier_valid`, `citation_coverage`, and explicitly reports `retrieval_recall_at_k=None`, `rerank_recall_at_k=None`, `citation_entailment=None`, and `billed_cost_usd=None` unless raw candidate lists or provider-reported billing exist.
- **Honest Remaining Gaps:** The `8` dev refusals in the stubbed-LLM run are English-to-BM HR queries (e.g., `"What is the leave entitlement?"` against a Bahasa Melayu document) where the benchmark stub `QueryRewriter` returned raw English without live LLM translation; retry-exhausted turns also raised `p95` to `32.4s` when expanded reranking ran across retries. Live production validation on Altare + DeepSeek remains a separate post-rollout check.

---

## Quickstart (`LOCAL_ONPREM`, `CLOUD_API`, & `$0/mo` Public Hosting)

### Option A: Local Containerized Stack (`Docker Compose`)

```bash
# 1. Configure runtime environment
cp .env.example .env

# 2. Optional: pull local quantized Qwen model for Private local mode
ollama pull hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M

# 3. Start Qdrant, FastAPI backend, and Next.js frontend
docker compose up --build -d

# 4. Seed demo collections OR download and upload the 21 curated real public documents
curl -X POST http://localhost:8000/api/v1/collections/seed
python scripts/curate_real_kb.py --seed-api http://localhost:8000

# Chat Workspace:       http://localhost:3000/chat
# Developer Studio:     http://localhost:3000/studio
# FastAPI OpenAPI Docs: http://localhost:8000/docs
```

### Option B: Zero-Cost (`$0/mo`) Public Cloud Hosting (Altare Singapore + Vercel)

Follow **[docs/Deployment-Altare.md](docs/Deployment-Altare.md)** and **[.env.altare.example](.env.altare.example)** to deploy `backend/` (`Dockerfile.altare` with embedded Qdrant + SQLite WAL on persistent `/data`) to Altare Free Singapore (`4096 MiB` RAM, `linux/amd64`) and `frontend/` to Vercel Free with `PUBLIC_DEMO_MODE=true`, `PUBLIC_DEMO_READONLY_KB=true`, `SERVER_LOCAL_LLM_ENABLED=false`, and `STUDIO_DEV_PIN` enabled. (Optional Hugging Face PRO / Qdrant Cloud reference remains in **[docs/Deployment-Zero-Cost.md](docs/Deployment-Zero-Cost.md)**.)

---

## Documentation Index

- **[Altare Free Singapore Deployment Guide (`docs/Deployment-Altare.md`)](docs/Deployment-Altare.md)** - Active `$0/mo` target: Altare `linux/amd64` + embedded Qdrant on `/data` + Vercel Free + beginner checklist.
- **[Optional HF/Qdrant Cloud Reference (`docs/Deployment-Zero-Cost.md`)](docs/Deployment-Zero-Cost.md)** - Legacy alternative when a paid HF PRO Space or remote Qdrant cluster is used.
- **[Product Requirements Document (`docs/PRD.md`)](docs/PRD.md)** - Problem statement, user stories, locked specifications, and non-functional requirements.
- **[System Architecture Guide (`docs/Architecture.md`)](docs/Architecture.md)** - Component seams, SQLite & Qdrant schemas, LangGraph workflow, Agentic Tools, security boundaries, and SSE contracts.
- **[Design System (`docs/Design-System.md`)](docs/Design-System.md)** - Approved warm-orange visual identity, dual-surface layout, responsive rules, and accessibility coverage.
- **[Evaluation Pipeline Specification (`docs/Eval-Subproject.md`)](docs/Eval-Subproject.md)** - `BaseJudgeEvaluator` seam, `LLMAsAJudge`, `DecisionModelAsJudge`, `ConfidenceCascadeEvaluator`, and Cohen's Kappa reporting.
- **[Standalone Evaluation Pipeline Guide (`eval/README.md`)](eval/README.md)** - Setup and CLI benchmark commands.
- **[Next.js Frontend Workspace Guide (`frontend/README.md`)](frontend/README.md)** - `/chat` + `/studio` components, auth/visitor headers, typed SSE client, and verification commands.
- **[Domain & Architecture Glossary (`GLOSSARY.md`)](GLOSSARY.md)** - Canonical project vocabulary.
- **[Agent Engineering Rules (`AGENTS.md`)](AGENTS.md)** - Architectural invariants, TDD discipline, and verification commands.

---

## Verified Test Suites (`218` Automated Tests)

```bash
# Backend unit, v3.2.2 conversational routing/quotas (Rara persona), ingestion, Docling/RapidOCR, tabular SQL, LangGraph, Agentic Tools, SSE & security tests (142 tests, ruff clean)
cd backend && ruff check app tests && pytest tests -q

# Standalone provider-agnostic evaluation pipeline, OpenRouter Decisions v1, metric integrity & 300-scenario validation tests (42 tests, ruff clean, zero backend imports)
cd eval && ruff check eval_harness tests && pytest tests -q

# Next.js workspace typecheck, ESLint, Vitest (34 tests) & production build
cd frontend && npm run typecheck && npm run lint && npm test -- --run && npm run build

# Download and checksum-verify all 21 real public KB documents (into gitignored data/real_kb/)
python scripts/curate_real_kb.py --output-dir data/real_kb
```

---

## Known Limitations & Production Roadmap

- **Public Local LLM Feasibility & In-Process Ingestion RAM (`4,096 MiB` Free Container):** Serving-only (`bge-m3` + `bm25` + `bge-reranker-v2-m3`) measured `1,998.2 MB` RSS idle-loaded and `2,625.9 MB` RSS under `N=3` concurrent queries on Native Windows 11 (`OMP_NUM_THREADS=1`, `ORT_NUM_THREADS=1`). Heavy PDF/RapidOCR ingestion inside the same live serving process spiked to `4,154.7 MB` RSS (exceeding `4,096 MiB`), so production containers should serve pre-indexed knowledge bases or restart cleanly after admin uploads. Option A (co-hosting Ollama `Qwen3.8-4B-Distill`) is unsuitable inside `4,096 MiB` RAM.
- **Single-Node Persistence & SQLite Rate Limiter:** SQLite WAL (now backing `collections`, `parent_chunks`, `tabular_datasets`, sessions, traces, AND persistent rate-limit/spend events) and FastAPI `BackgroundTasks` are designed for single-container deployment. Multi-replica horizontal scaling requires PostgreSQL, Redis-backed rate-limit counters, and an external worker queue (ARQ/Celery).
- **Public Local LLM Feasibility (Option A vs Option B):** Option B (`Fast cloud` DeepSeek + optional BYOK, `SERVER_LOCAL_LLM_ENABLED=false`) is the active public launch configuration. Option A (co-hosting Ollama `Qwen3.8-4B-Distill` inside a public free container alongside FastEmbed ONNX) requires dedicated Linux AMD64 container RAM validation and currently exceeds free `4096 MiB` container memory budgets comfortably.
- **Visitor Identity vs Full Enterprise SSO:** Public demonstration mode enforces signed per-visitor session isolation (`visitor_id` cookie + `X-Visitor-Token`) and HMAC-signed Studio Admin auth (`STUDIO_DEV_PIN`), which protects anonymous portfolio visitors from reading each other's chats or mutating the shared KB. Full multi-tenant enterprise SaaS requires OAuth2/OIDC SSO and per-organization RBAC.
- **GPU Multimodal VLM OCR (`PaddleOCR-VL-1.6`):** `DoclingRapidOCRParser` runs reliably inside 16 GB CPU RAM; `PaddleOCR-VL-1.6` (0.9B VLM) remains an optional GPU extension seam in `DocumentParserRegistry` to prevent 8 to 10 GB RAM OOM failures on free CPU tiers.
- **Upstream `ragas` Adapter & Live Paid Decision Benchmarks:** `DecisionModelAsJudge` (`google/gemini-decision-2` and `typesafe/jev-1.16` via native OpenRouter Decisions API v1 using `OPENROUTER_API_KEY`, evaluation-only) and non-DeepSeek `LLMAsAJudge` adapters are verified via mocked HTTP contract tests; live paid runs over `v322_control_fixtures.jsonl` and `golden_dataset_v32_multiformat.jsonl` require explicit owner API budget approval. A rate-limited upstream `ragas` adapter remains planned.
- **Container Build & Physical Device Verification:** Responsive layouts across all `14` viewports (`320x640` through `1920x1080`, mobile landscape `844x390`, `390x520` keyboard height, and `200%` text scaling) are verified in Chromium Playwright emulation; physical iOS Safari / Android Chrome virtual-keyboard testing and Linux AMD64 `Dockerfile.altare` container builds remain manual post-PR checks (Docker CLI is not installed on the local Windows workstation).

---

## Author

**Amirulhazym** | [GitHub](https://github.com/amirulhazym) · [Previous Prototype (`malay-qa-bot-rag`)](https://github.com/amirulhazym/malay-qa-bot-rag)
