# Altare Free Singapore Deployment Guide (`docs/Deployment-Altare.md`)

> **Deployment & Rollout Status (`v3.2.2`):** Code, tests, and deployment templates are prepared on `fix/v3.2.2-conversation-reliability`; Docker `linux/amd64` container image build (`Dockerfile.altare`), GHCR image push, and live Altare backend rollout remain manual owner-authorized steps (Docker CLI is not installed on the local Windows workstation). Never assume a GitHub branch push or Vercel frontend preview automatically updates the Altare backend container.

This guide deploys **Sovereign Agentic RAG (`v3.2.2`)** with **`$0/mo` hosting infrastructure** (Altare Free Singapore backend + embedded Qdrant on `/data` + SQLite WAL on `/data` + Vercel Free frontend) paired with **controlled, owner-funded DeepSeek cloud inference** (**Option B** public launch). Recruiters open your URL and chat immediately without signing up or supplying an API key.

---

## 1. Why Altare Free Singapore + Embedded Qdrant (Replacing HF Spaces Free & Qdrant Cloud)

| Earlier Draft Assumption | Actual Dec 2026 Reality | Updated Plan (`v3.2`) |
| :--- | :--- | :--- |
| Hugging Face Spaces Free Docker (`16 GB RAM`) | Docker SDK now requires paid Hugging Face PRO (`$9/mo`). | **Altare Free Singapore** (`linux/amd64`, `4096 MiB` RAM, ~`1.25` CPU, `15360 MiB` disk, persistent `/data`). |
| Qdrant Cloud Free Forever | Free regions are distant for Malaysia (`Seoul`/`Sydney`/US/EU) and require billing/account friction. | **Embedded Qdrant (`QDRANT_LOCAL_PATH=/data/qdrant`)** inside the same Singapore container: zero external vector latency, zero extra account, persistent on `/data`. |
| Oracle Cloud Free Tier | Requires a credit card for verification. | Not used. |

---

## 2. Target Architecture (Option B Public Launch)

```mermaid
flowchart LR
    Visitor["Public Visitor Browser"] -->|"HTTPS"| Vercel["Vercel Free (Hobby)<br/>Next.js 15 App Router (/chat, /studio)"]
    Vercel -->|"HTTPS REST + SSE<br/>X-Visitor-Token / Cookie / Bearer"| Altare["Altare Free Singapore (linux/amd64)<br/>4096 MiB RAM | ~1.25 vCPU | 15360 MiB Disk<br/>Dockerfile.altare (single uvicorn worker)"]
    Altare --> DataVol[("/data Persistent Volume<br/>/data/sqlite | /data/qdrant | /data/models")]
    Altare -->|"HTTPS (Server Key or BYOK Allowlist)"| LLM["DeepSeek (deepseek-flash)<br/>or Visitor BYOK Provider"]
```

- **Option B (Recommended Public Launch):** Server-managed `Fast cloud` (`DeepSeek`) + optional visitor BYOK (free or paid models). `Private local` (Ollama `Qwen3.8-4B-Distill`) stays preserved for local/on-prem development; `SERVER_LOCAL_LLM_ENABLED=false` ensures the public UI honestly tells visitors that local inference is not hosted on this container instead of failing against a missing `localhost:11434`.
- **Option A (Future Target: Public Self-Hosted LLM + DeepSeek):** Measured **unsuitable** under `4096 MiB` Free Altare RAM (retrieval/reranker serving peaks at `2,625.9 MB` RSS before adding ~`2.8 GB` Qwen3.8-4B weights + KV cache + Ollama runtime).

---

## 2.5 Measured Local Memory & Latency Sizing (`Native Windows 11`, NOT Linux AMD64 Container RSS)

Measured with real cached FastEmbed ONNX models (`BAAI/bge-m3`, `Qdrant/bm25`, `bge-reranker-v2-m3`), embedded Qdrant, SQLite WAL, and `OMP_NUM_THREADS=1` / `ORT_NUM_THREADS=1` (zero downloads, zero paid API calls):

| Stage | Serving-Only RSS | Combined w/ PDF/OCR Ingest RSS | Measured Latency |
| :--- | :---: | :---: | :---: |
| After Python/FastAPI imports | `169.6 MB` | `169.6 MB` | - |
| After startup (lazy providers) | `173.1 MB` | `173.5 MB` | - |
| After `bge-m3` + `bm25` + 4 seed docs | `1,060.6 MB` | `1,060.0 MB` | `15.5s` cold seed |
| After real KB sample ingest (`csv`, `docx`, `jpg`, `md`, `pdf` OCR, `png`, `txt`, `xlsx`) | *(skipped)* | **`3,222.2 MB`** | - |
| After first hybrid search (embedded Qdrant) | `1,061.0 MB` | `3,223.2 MB` | **`31.2 ms`** warm |
| After `bge-reranker-v2-m3` cold load + GC | **`1,998.2 MB`** | **`4,154.7 MB`** *(exceeds 4,096 MiB!)* | **`12.9s`** cold / **`1.74s`** warm |
| After concurrent `N=2` retrieval + rerank | `2,358.0 MB` | - | `3.92s` wall |
| After concurrent `N=3` retrieval + rerank | **`2,625.9 MB`** | - | `5.80s` wall |

> [!WARNING]
> **Critical 4 GiB Container Rule:** Run **serving-only** in the live Altare container (pre-index heavy PDF/RapidOCR documents offline onto `/data` or restart the container cleanly after admin ingestion). Running live PDF/RapidOCR parsing inside the same Python serving process spiked to **`4,154.7 MB` RSS**, exceeding Altare Free's `4,096 MiB` RAM ceiling. Linux AMD64 container RSS still requires live validation on Altare.

---

## 3. One-Minute Preparation (Run on Your PC)

1. Generate a random 64-character `STUDIO_SESSION_SECRET`:
   ```powershell
   python -c "import secrets; print(secrets.token_hex(32))"
   ```
   Copy the output string somewhere private (NOT into Git or screenshots).
2. Choose a strong **`STUDIO_DEV_PIN`** (example: 8+ alphanumeric characters, NOT `1234`). You will use this PIN to open `/studio` and seed documents into the live server.
3. Have your **DeepSeek API key** ready (starts with `sk-...`). Set a low spending limit or balance in your DeepSeek dashboard as an external safety net.

---

## 4. Step-by-Step: Create the Altare Backend Service

1. Sign in to Altare and create a new **Container / Docker App** in **Singapore** (`linux/amd64`, Free plan: `4096 MiB` RAM, `125%` CPU, `15360 MiB` disk).
2. **Source Repository:** Select `amirulhazym/sovereign-agentic-rag`, branch `main`.
3. **Dockerfile Path:** Set **`Dockerfile.altare`** (NOT `Dockerfile` or `Dockerfile.hf`).
4. **Build Context:** Repository root (`.`).
5. **Port:** **`8000`** (matches `PORT=8000` and `/health` check).
6. **Persistent Volume / Storage:** Mount persistent storage at **`/data`**.
   - Startup automatically creates `/data/sqlite`, `/data/qdrant`, `/data/models/fastembed`, `/data/models/huggingface`, `/data/documents`, and `/data/cache`.
   - `Dockerfile.altare` runs as non-root `appuser` (`uid 1000`). If Altare mounts `/data` owned by `root` and logs `[ERROR] Persistent directory /data is not writable by uid=1000`, verify volume UID/permissions in Altare settings before retrying.
7. **Environment Variables (paste into Altare UI; copy template from `.env.altare.example`):**
   - `PORT` = `8000`
   - `DATA_DIR` = `/data`
   - `SQLITE_URL` = `sqlite+aiosqlite:////data/sqlite/sovereign_rag.db`
   - `QDRANT_LOCAL_PATH` = `/data/qdrant`
   - `FASTEMBED_CACHE_DIR` = `/data/models/fastembed`
   - `FASTEMBED_CACHE_PATH` = `/data/models/fastembed`
   - `HF_HOME` = `/data/models/huggingface`
   - `OMP_NUM_THREADS` = `1`, `OPENBLAS_NUM_THREADS` = `1`, `MKL_NUM_THREADS` = `1`, `ORT_NUM_THREADS` = `1`
   - `PUBLIC_DEMO_MODE` = `true`
   - `PUBLIC_DEMO_READONLY_KB` = `true`
   - `STUDIO_SESSION_SECRET` = *(paste your 64-char secret from Step 3)*
   - `STUDIO_DEV_PIN` = *(paste your strong admin PIN from Step 3)*
   - `TRUST_PROXY_HEADERS` = `false` *(leave `false` until you verify Altare's exact reverse-proxy hop count live in request logs!)*
   - `TRUSTED_PROXY_HOPS` = `1`
   - `DEFAULT_INFERENCE_MODE` = `CLOUD_API`
   - `SERVER_LOCAL_LLM_ENABLED` = `false`
   - `CLOUD_LLM_PROVIDER_TYPE` = `openai_compatible`
   - `CLOUD_LLM_BASE_URL` = `https://api.deepseek.com`
   - `CLOUD_LLM_MODEL` = `deepseek-flash`
   - `DEEPSEEK_API_BASE_URL` = `https://api.deepseek.com`
   - `DEEPSEEK_MODEL` = `deepseek-flash`
   - `DEEPSEEK_API_KEY` = *(paste your DeepSeek API key)*
   - `RATE_LIMIT_ENABLED` = `true`
   - `RATE_LIMIT_QUERIES_PER_HOUR` = `10`
   - `RATE_LIMIT_QUERIES_PER_DAY` = `25`
   - `RATE_LIMIT_EXEMPT_DETERMINISTIC_REPLIES` = `true` *(exempts zero-LLM social/help/metadata turns from paid cloud quota while still enforcing `60/hr` anti-abuse on every request)*
   - `ABUSE_RATE_LIMIT_PER_HOUR` = `60`
   - `GLOBAL_DAILY_HOSTED_QUERIES` = `500` *(supports up to 20 users hitting 25/day each, or more visitors sending fewer queries)*
   - `GLOBAL_DAILY_SPEND_CAP_USD` = `0.70` *(hard rolling 24h cap persisted in SQLite)*
   - `CORS_ORIGINS` = `["https://PLACEHOLDER.vercel.app"]` *(you will update this right after Vercel gives you the real URL!)*
8. Deploy the container and copy your Altare HTTPS URL (example: `https://my-rag.altare.example`).
9. Check `/health` in a browser: `https://<your-altare-url>/health` should return `{"status":"ok",...}`.

### 4.1 GHCR Image Flow, Manual Backend Rollout & Frontend Compatibility (`v3.2.2`)

- **GHCR Image & Manual Altare Rollout:** When Altare pulls a prebuilt `linux/amd64` image from GitHub Container Registry (`ghcr.io/<owner>/sovereign-agentic-rag:<tag>`), build and push the `Dockerfile.altare` image explicitly on a Linux AMD64 builder, record the previous working image digest for rollback, and trigger the Altare redeploy manually while preserving the persistent `/data` mount (`/data/sqlite`, `/data/qdrant`, `/data/models`). Merging a PR to GitHub `main` does **not** automatically publish a GHCR image or redeploy Altare.
- **Zero-Downtime Bidirectional Compatibility (`5bda048` <-> `v3.2.2`):** If Vercel deploys the `v3.2.2` frontend while Altare still runs `5bda048`, `fetchRuntimeCapabilities()` treats `404` or missing boolean fields on `GET /api/v1/capabilities` safely as `null` without crashing. Conversely, if Altare upgrades to `v3.2.2` before Vercel redeploys, all new SSE `done` metadata fields (`conversation_action`, `refusal_reason`) are additive and optional, preserving every legacy `v3.2` contract field.

---

## 5. Step-by-Step: Deploy the Frontend on Vercel Free

1. Sign in to [vercel.com](https://vercel.com) -> **Add New -> Project**.
2. Import `amirulhazym/sovereign-agentic-rag`.
3. **Root Directory:** Click **Edit** and select **`frontend`**.
4. **Framework Preset:** Leave as **Next.js**.
5. **Environment Variables** (add BOTH before clicking Deploy):
   - `NEXT_PUBLIC_API_URL` = `https://<your-altare-url>` *(no trailing slash!)*
   - `NEXT_PUBLIC_DEFAULT_INFERENCE_MODE` = `CLOUD_API`
6. Click **Deploy** and copy your live Vercel URL (example: `https://sovereign-rag-xyz.vercel.app`).
7. **Go back to Altare** -> update `CORS_ORIGINS` to:
   ```json
   ["https://sovereign-rag-xyz.vercel.app"]
   ```
   Save/restart the Altare app so the browser allows requests from Vercel.

---

## 6. Seed the Knowledge Base (Authenticated)

Wait until Altare `/ready` returns `"status": "ready"`, then run from your PC (inside repo root, using your downloaded `data/real_kb/` files):

```powershell
# Prompt safely for STUDIO_DEV_PIN without echoing or storing it in history
python scripts/curate_real_kb.py --skip-download --seed-api https://<your-altare-url> --prompt-pin
```

Or seed the lightweight built-in markdown demo collections first:
```powershell
# Replace <PIN> interactively or via PowerShell Read-Host
$pin = Read-Host -Prompt "Studio Admin PIN" -AsSecureString
$plain = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($pin))
$token = (Invoke-RestMethod -Method Post -Uri "https://<your-altare-url>/api/v1/studio/verify-pin" -ContentType "application/json" -Body (@{ pin = $plain } | ConvertTo-Json)).auth_token
Invoke-RestMethod -Method Post -Uri "https://<your-altare-url>/api/v1/collections/seed" -Headers @{ Authorization = "Bearer $token" }
```

---

## 7. Post-Deployment Smoke Checks & Emergency Controls

1. **Liveness & Readiness:** Open `https://<your-altare-url>/health` and `/ready` (both HTTP `200`).
2. **Anonymous Studio Blocked:** `https://<your-altare-url>/api/v1/studio/health` returns HTTP `401`.
3. **Anonymous KB Write Blocked:** `POST https://<your-altare-url>/api/v1/collections/seed` without token returns HTTP `403`.
4. **Two-Turn Public Chat Test:** Open your Vercel URL, ask Question 1, wait for citations, ask a follow-up Question 2 in the same thread (confirms visitor cookie/token session continuity).
5. **Emergency `$0` Spend Cutoff:** Remove `DEEPSEEK_API_KEY` in Altare Environment Variables and restart. Server-funded calls stop immediately while BYOK continues working.
6. **Verify `TRUST_PROXY_HEADERS` Live:** Before switching `TRUST_PROXY_HEADERS=true`, test two separate IPs (e.g. Wi-Fi vs mobile hotspot) and verify whether your Altare reverse proxy appends `X-Forwarded-For` cleanly with 1 hop or multiple hops.
