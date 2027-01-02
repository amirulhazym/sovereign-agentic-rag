# Deploy the API on Altare Singapore

[Cost boundaries](Deployment-Zero-Cost.md) · [Architecture](Architecture.md)

The reference installation runs the UI on Vercel and the API in an Altare Docker app. For an existing installation, preserve the volume and credentials. Skip account creation and seeding. Record the running image digest and verify a restorable backup before changing the image.

## 1. Prepare a release image

Use a reviewed revision and a clean build context. Inspect .dockerignore and the final layers for credentials, databases and personal documents. Build from the repository root on an approved builder.

```bash
REV=$(git rev-parse HEAD)
IMAGE=ghcr.io/amirulhazym/sovereign-agentic-rag-backend
docker buildx build --platform linux/amd64 -f Dockerfile.altare -t "$IMAGE:$REV" --load .
```

Test against a disposable writable /data volume with the intended limits. Publish only the tested image through the authorized registry workflow. Record the registry digest. Use your own namespace for forks. A successful frontend preview cannot verify an API image.

## 2. Target Architecture (Option B Public Launch)

```mermaid
flowchart LR
    Visitor["Public Visitor Browser"] -->|"HTTPS"| Vercel["Vercel Free (Hobby)<br/>Next.js 15 App Router (/chat, /studio)"]
    Visitor -->|"HTTPS REST + SSE<br/>X-Visitor-Token / Cookie / Bearer"| Altare["Altare Free Singapore (linux/amd64)<br/>4096 MiB RAM | ~1.25 vCPU | 15360 MiB Disk<br/>Dockerfile.altare (single uvicorn worker)"]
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
| After `bge-reranker-v2-m3` cold load + GC | **`1,998.2 MB`** | **`4,154.7 MB`** *(near the memory limit, verify units)* | **`12.9s`** cold / **`1.74s`** warm |
| After concurrent `N=2` retrieval + rerank | `2,358.0 MB` | - | `3.92s` wall |
| After concurrent `N=3` retrieval + rerank | **`2,625.9 MB`** | - | `5.80s` wall |

> [!WARNING]
> **Critical 4 GiB Container Rule:** Run **serving-only** in the live Altare container (pre-index heavy PDF/RapidOCR documents offline onto `/data` or restart the container cleanly after admin ingestion). Running live PDF/RapidOCR parsing inside the same Python serving process spiked to **`4,154.7 MB` RSS**, leaving little headroom under a 4 GiB limit if MB denotes decimal units. Linux AMD64 container RSS still requires live validation on Altare.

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
2. Choose **Docker image** and enter the published GHCR image reference from step 1.
3. Verify the digest and linux/amd64 compatibility.
4. Keep updates manual. For an existing service, change its image while retaining its configuration and /data.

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

### 4.1 GHCR Image Flow, Manual Backend Rollout & Rollback References

- **GHCR Image & Manual Altare Rollout:** When Altare pulls a prebuilt `linux/amd64` image from GitHub Container Registry (`ghcr.io/<owner>/sovereign-agentic-rag-backend:<tag>`), build and push the `Dockerfile.altare` image explicitly via `.github/workflows/build-altare-image.yml`, record the previous working image digest for rollback, and swap the Altare image manually while preserving the persistent `/data` mount (`/data/sqlite`, `/data/qdrant`, `/data/models`). Always use collection-scoped document checks (`GET /api/v1/collections/{collection_id}/documents`); the unscoped `/api/v1/documents` path returns HTTP `404`.
- **Recorded images as of 2027-01-02:**
  - **Active production `v3.4.1` (source `d5e7883` / `main` `1a3c331`, GHCR run `53255651589`):** `ghcr.io/amirulhazym/sovereign-agentic-rag-backend@sha256:c076917d615665993e8622010b95c52df1dbdbe6a01159312d9acec0d7e55803` (`:v3.4.1-d5e7883`)
  - **Previous `v3.4.0` rollback (source `6702b75` / `main` `5cdd87c`, GHCR run `52898574225`):** `ghcr.io/amirulhazym/sovereign-agentic-rag-backend@sha256:739ce4b7d7eb8f61855e1eed5b56aef9c02f996ab99fa8bc51d3f7369a64a9dc`
  - **Previous `v3.3.0` (source `0d0f860`, GHCR run `52309097011`):** `ghcr.io/amirulhazym/sovereign-agentic-rag-backend@sha256:b9f4069253508904691c552ff1b9693d22abe0fc42e1ab7b581701aca5b0b37a`
  - **Historical `v3.2.3` (source `b573c0e`):** `ghcr.io/amirulhazym/sovereign-agentic-rag-backend@sha256:c0f433c9e651cb5a82996c3228d6ccacdc47f445ec417330da339b75a6fb758c` (`:v3.2.3-b573c0e`)
  - **Historical `v3.2.2` (source `33dcd1b`):** `ghcr.io/amirulhazym/sovereign-agentic-rag-backend@sha256:5d1661208658ae7d76aaa0381eef638b205667a2f52bcb7c0c2f9d805d1d7e74` (`:v3.2.2-33dcd1b`)
  - **Historical `v3.2.0` (source `5bda048`):** `ghcr.io/amirulhazym/sovereign-agentic-rag-backend:5bda048` (`sha256:94fdd8a055773e2107e33b0950d6d0fa4574032779f30ffa5da5aee7d7e0b003`)
- **Backup & SQLite Forward Migration Rollback Considerations (`v3.3.0` -> `v3.4.0`):**
  - Always stop writes gracefully and capture a fresh consistent `/data` backup (SQLite + WAL/SHM + Qdrant) and verify an isolated restore rehearsal BEFORE rolling out `v3.4.0` (which adds additive `pending_clarifications` and `ingestion_jobs` tables). Private snapshot identifiers and restore logs belong in private operator records (not public documentation). Leave optional `REDIS_ENABLED=false` and `GRAPH_RAG_ENABLED=false` off on single-container Altare deployments unless external services are provisioned and verified separately.
  - **`v3.3.0` introduces forward SQLite migrations inside `init_schema()` (`backend/app/repositories/sqlite_repo.py`):**
    1. Rebuilds `chat_sessions` so `collection_id` becomes **nullable** with `ON DELETE SET NULL` (preserving existing rows and indexes).
    2. Adds `chat_messages.response_provenance` (default `'legacy_unknown'`), `source_message_id` (`NULL`), and `segments_json` (default `'[]'`).
    3. Creates and auto-backfills the `workspace_docs_fts` FTS5 metadata/headings virtual table.
  - **Image-only rollback caution:** Because older `v3.2.3` code assumes non-null `chat_sessions.collection_id` and predates `response_provenance`/`source_message_id`/`segments_json`/`workspace_docs_fts`, **an image-only rollback from `v3.3.0` to `v3.2.3` is not verified sufficient alone** once new `collection_id=NULL` sessions or migrated columns exist. Keep a compatible pre-`v3.3.0` backup alongside the rollback digest before executing a downgrade.
- **Cross-version compatibility notes:** `fetchRuntimeCapabilities()` degrades safely if talking to older backends lacking `GET /api/v1/capabilities`. All new `v3.3.0` SSE `done` fields (`conversation_action`, `refusal_reason`, `telemetry`, `segments`) and `ChatMessageRead.segments` are additive, but clients should be paired with the matching backend version for accurate outcome classification.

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

## 6. Seed a new workspace

Check /ready first. Sign in to Developer Studio with the administrator PIN and open Knowledge base. Choose **Load demos** once. Verify that both collections contain two ready documents each. Skip seeding when the documents already exist.

For a large corpus, index offline in an isolated environment before migrating a validated snapshot. Avoid live OCR workloads on the 4 GiB instance. Keep the public workspace read-only.

## 7. Post-Deployment Smoke Checks & Emergency Controls

1. **Liveness & Readiness:** Open `https://<your-altare-url>/health` and `/ready` (both HTTP `200`).
2. **Anonymous Studio Blocked:** `https://<your-altare-url>/api/v1/studio/health` returns HTTP `401`.
3. **Anonymous KB Write Blocked:** `POST https://<your-altare-url>/api/v1/collections/seed` without token returns HTTP `403`.
4. **Two-Turn Public Chat Test:** Open your Vercel URL, ask Question 1, wait for citations, ask a follow-up Question 2 in the same thread (confirms visitor cookie/token session continuity).
5. Verify quota handling with distinct authorized test clients. Keep proxy trust disabled until the real hop chain and sanitized forwarded headers are confirmed.
6. Verify the selected image version via `/health`, `/ready`, `/api/v1/capabilities`, and collection-scoped `GET /api/v1/collections/{collection_id}/documents` (note: unscoped `/api/v1/documents` returns `404`). Check conversation continuity and a citation. If readiness or schema checks fail across a migration boundary, stop writes and restore a compatible backup alongside the previous digest rather than relying on an image-only rollback.

### Production rollout record for v3.4.1 (`2027-01-02`)

`v3.4.1` was built from verified candidate `d5e7883` (merged to `main` at `1a3c331`, tree `5c17b09a`) and pinned on Altare at `ghcr.io/amirulhazym/sovereign-agentic-rag-backend@sha256:c076917d615665993e8622010b95c52df1dbdbe6a01159312d9acec0d7e55803` while preserving `/data` and all existing environment variables (optional Redis, Neo4j, and PostgreSQL remain disabled). If a rollback is ever required, pin the previous `v3.4.0` digest (`sha256:739ce4b7d7eb8f61855e1eed5b56aef9c02f996ab99fa8bc51d3f7369a64a9dc`) and keep private backups and receipts outside Git.
