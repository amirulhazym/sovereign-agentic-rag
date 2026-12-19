# Zero-Cost (`$0/mo`) Public Deployment Guide

This guide deploys **Sovereign Agentic RAG (`v3.2`)** publicly at `$0/mo` infrastructure cost while protecting hosted LLM spend via global per-IP rate limiting and session-only BYOK overrides.

## Architecture Overview (`$0/mo` Infrastructure)

| Tier | Service | Free Tier Limits | Role |
| :--- | :--- | :--- | :--- |
| **Frontend UI** | **Vercel Free (Hobby)** | Static + SSR Next.js 15 App Router | Serves `/chat` and `/studio` from `frontend/` |
| **Backend API & ML** | **Hugging Face Spaces (CPU Basic Docker)** | `16 GB RAM`, `2 vCPU`, `50 GB Disk`, port `7860` | Runs FastAPI, LangGraph, Level 3 Agentic Tools, FastEmbed ONNX (`bge-m3` + `bge-reranker-v2-m3`), and Docling+RapidOCR CPU parser |
| **Vector Database** | **Qdrant Cloud Free Forever** | `1 GB RAM`, `4 GB Disk` (persistent cluster) | Stores Dense + Sparse BM25 hybrid vectors with `collection_id` payload filtering |
| **Metadata & Tabular Store** | **SQLite WAL** (Space persistent storage or ephemeral + seed script) | Built-in | Stores `collections`, `documents`, `parent_chunks`, `tabular_datasets`, `chat_history`, `execution_traces`, and `message_feedback` |

> **Operational Notice (HF Spaces Sleep):** Free Hugging Face CPU Spaces sleep automatically after 48 hours of inactivity. The first HTTP request after sleep takes approximately 20 to 45 seconds to warm up the container and load ONNX embeddings lazily.

---

## Step 1: Provision Qdrant Cloud Free Forever (`$0/mo`)

1. Sign up at [cloud.qdrant.io](https://cloud.qdrant.io) and create a **Free Forever** cluster (`1 GB RAM / 4 GB Disk`).
2. Copy the cluster HTTPS endpoint (for example, `https://<cluster-id>.cloud.qdrant.io:6333`) and generate an API key.
3. Note: Qdrant Cloud handles persistence independently of HF Space restarts.

---

## Step 2: Deploy Backend to Hugging Face Spaces (`16 GB RAM` CPU Docker)

1. Create a new Space on Hugging Face using **Docker SDK** (`Blank` template) on **CPU basic (16 GB RAM, free)**.
2. Push this repository with `Dockerfile.hf` renamed or linked as `Dockerfile` at the Space root (or point the Space repo at this repository and copy `Dockerfile.hf` to `Dockerfile`).
3. Configure **Space Secrets** (never commit keys to git):
   - `DEFAULT_INFERENCE_MODE=CLOUD_API`
   - `CLOUD_LLM_PROVIDER_TYPE=openai_compatible` (or `anthropic` / `gemini`)
   - `CLOUD_LLM_BASE_URL=https://api.deepseek.com/v1` (or OpenAI / OpenRouter / Groq URL)
   - `CLOUD_LLM_MODEL=deepseek-flash`
   - `CLOUD_LLM_API_KEY=<your_server_api_key>` (optional: leave blank if running BYOK-only mode)
   - `QDRANT_URL=https://<cluster-id>.cloud.qdrant.io:6333`
   - `QDRANT_API_KEY=<your_qdrant_api_key>` (if required by your Qdrant Cloud client config)
   - `QDRANT_LOCAL_PATH=` (leave empty when using Qdrant Cloud)
   - `RATE_LIMIT_ENABLED=true`
   - `RATE_LIMIT_QUERIES_PER_HOUR=10`
   - `RATE_LIMIT_QUERIES_PER_DAY=25`
   - `CORS_ORIGINS=["https://<your-vercel-domain>.vercel.app"]`
4. Wait for the build to complete and confirm `GET https://<space-slug>.hf.space/health` returns `{"status":"ok"}`.
5. Seed the demo collections or download the 21 curated real public documents:
   ```bash
   curl -X POST https://<space-slug>.hf.space/api/v1/collections/seed
   # Or run the reproducible 21-document real public KB uploader locally pointing at the Space:
   python scripts/curate_real_kb.py --seed-api https://<space-slug>.hf.space
   ```

---

## Step 3: Deploy Frontend to Vercel Free (`frontend/`)

1. Import `amirulhazym/sovereign-agentic-rag` into Vercel and set **Root Directory** to `frontend`.
2. Add the environment variables (build-time `NEXT_PUBLIC_*` settings):
   - `NEXT_PUBLIC_API_URL=https://<space-slug>.hf.space` *(must match the exact variable read by `frontend/src/lib/api-client.ts`)*
   - `NEXT_PUBLIC_DEFAULT_INFERENCE_MODE=CLOUD_API` *(optional fallback so hosted public visitors default to **Fast cloud** even before the backend preset response returns)*
   - `NEXT_PUBLIC_SIGNUP_URL=https://<your-registration-or-waitlist-form>` *(optional public external link; when unset, the header offers GitHub release updates)*
3. Verify the Space's `CORS_ORIGINS` includes the exact Vercel origin (`https://<your-vercel-domain>.vercel.app`), without wildcard credentials.
4. Deploy. Vercel reads `frontend/vercel.json`, runs `npm ci` and `npm run build`, and serves `/chat` and `/studio`.

---

## Cost Guardrails & Session-Only BYOK Security

- **Global Server Quota (`10/hr`, `25/day` per IP):** Enforced uniformly on `POST /api/v1/chat/stream` across every server-hosted LLM (DeepSeek, OpenAI, Anthropic, Gemini, OpenRouter, or server Ollama). Exceeding either window returns HTTP `429` with `Retry-After` and `X-RateLimit-*` headers.
- **Session-Only BYOK Override:** Visitors who click **Provider / BYOK** in `/chat` or `/studio` can supply their own OpenAI, Anthropic, Gemini, DeepSeek, OpenRouter, Groq, Together, or Ollama-compatible endpoint and API key.
  - Keys live strictly in React component memory (`useState`) and are NEVER written to `localStorage`, `sessionStorage`, cookies, SQLite, or backend logs.
  - Requests carrying `X-LLM-API-Key` construct a short-lived `httpx.AsyncClient` for that single request, close it in `finally`, and bypass the server IP quota because the visitor pays their own provider directly.
