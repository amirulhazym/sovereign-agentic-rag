# Zero-Cost Hosting (`$0/mo`) & Controlled Cloud Inference Deployment Guide

> **Dec 2026 Hosting Update:** Hugging Face Spaces Docker SDK now requires a paid PRO plan (`$9/mo`), and Qdrant Cloud Free clusters are distant for Malaysia (`Seoul`/`Sydney`/US/EU) with account friction. **Use [Deployment-Altare.md](Deployment-Altare.md) as the active `$0/mo` deployment target** (Altare Free Singapore `linux/amd64` with embedded Qdrant on `/data` + Vercel Free frontend). The HF Spaces / Qdrant Cloud steps below are retained strictly as an optional alternative when a paid PRO Space or remote Qdrant cluster is available.

This guide documents **Sovereign Agentic RAG (`v3.2.2`)** on **`$0/mo` hosting infrastructure** paired with **controlled, owner-funded DeepSeek cloud inference** so recruiters and visitors can test immediately without accounts or API keys, backed by server-enforced public-demo security, SQLite-persisted per-IP + global spend caps (`RATE_LIMIT_EXEMPT_DETERMINISTIC_REPLIES=true` for zero-LLM social/help turns, separate `60/hr` `ABUSE_RATE_LIMIT_EXCEEDED` guard), live capability discovery (`GET /api/v1/capabilities` with backward-compatible `404` fallback across mixed frontend/backend rollouts), and first-class optional BYOK (free or paid models).

---

## 1. Deployment Topology (`$0/mo` Infrastructure)

```mermaid
flowchart LR
    Visitor["Public Browser Visitor"] -->|"HTTPS"| Vercel["Vercel Free (Hobby)<br/>Next.js 15 App Router (/chat, /studio)"]
    Vercel -->|"HTTPS REST + SSE<br/>X-Visitor-Token / Cookie / Bearer"| HF["Hugging Face Spaces Free<br/>16 GB RAM, 2 vCPU, Port 7860<br/>FastAPI + SecurityManager + FastEmbed ONNX"]
    HF -->|"HTTPS + QDRANT_API_KEY"| Qdrant["Qdrant Cloud Free Forever<br/>1 GB RAM, 4 GB Disk<br/>Dense + Sparse BM25 RRF"]
    HF -->|"Local Volume"| SQLite[("SQLite WAL<br/>collections | parent_chunks<br/>tabular_datasets | visitor sessions")]
    HF -->|"HTTPS (Server Key or BYOK Allowlist)"| LLM["Cloud LLM Provider<br/>DeepSeek / OpenAI / Anthropic / Gemini"]
```

| Tier | Service | Free Tier Spec | Role |
| :--- | :--- | :--- | :--- |
| **Frontend UI** | **Vercel Free (Hobby)** | Static + SSR Next.js 15 App Router | Serves `/chat` and `/studio` from `frontend/` |
| **Backend API & ML** | **Hugging Face Spaces (CPU Basic Docker)** | `16 GB RAM`, `2 vCPU`, `50 GB Disk`, port `7860` | Runs FastAPI (`Dockerfile.hf`), `SecurityManager`, LangGraph, Agentic Tools, FastEmbed ONNX, and parser stack |
| **Vector Database** | **Qdrant Cloud Free Forever** | `1 GB RAM`, `4 GB Disk` | Stores Dense + Sparse BM25 hybrid vectors with `collection_id` payload filtering |
| **Metadata & Tabular Store** | **SQLite WAL** | Built-in container storage | Stores `collections`, `documents`, `parent_chunks`, `tabular_datasets`, visitor-scoped `chat_sessions`, `execution_traces`, and feedback |

> **Operational Notice (HF Spaces Sleep):** Free Hugging Face CPU Spaces sleep after 48 hours of inactivity. The first request after sleep takes roughly `20` to `45` seconds to warm up the container and lazily load ONNX embeddings.

---

## 2. Mandatory Public-Demo Security Settings (`R2`)

Before exposing the backend publicly, verify EVERY setting below (see [.env.production.example](../.env.production.example)):

1. **`PUBLIC_DEMO_MODE=true`:** Activates fail-closed Studio authentication, HTTPS + host-allowlist + DNS/IP SSRF blocking on BYOK overrides, and `Secure; SameSite=None` cookies.
2. **`PUBLIC_DEMO_READONLY_KB=true`:** Blocks anonymous visitors (`403`) from creating collections, seeding, uploading/deleting documents, or dumping raw chunks. Authenticated Studio Admins retain full KB access.
3. **`STUDIO_DEV_PIN=<strong-random-pin>` & `STUDIO_SESSION_SECRET=<32+-byte-random-hex>`:** Never leave `STUDIO_DEV_PIN` blank in public demo mode (empty PIN fails closed with `401`). Generate a strong `STUDIO_SESSION_SECRET` (for example, `python -c "import secrets; print(secrets.token_hex(32))"`).
4. **`TRUST_PROXY_HEADERS=false` initially (verify hops live before enabling):** Keep `false` until you verify your reverse proxy's exact `X-Forwarded-For` hop count, then set `TRUST_PROXY_HEADERS=true` and `TRUSTED_PROXY_HOPS=<exact_hops>` so per-IP rate limiting extracts the real client IP safely without allowing spoofed prefixes.
5. **`CORS_ORIGINS=["https://<your-vercel-domain>.vercel.app"]`:** Exact HTTPS origin only (never `*` with credentials).
6. **`MAX_UPLOAD_BYTES=15728640`:** Enforces a 15 MB upload cap (`413 PAYLOAD_TOO_LARGE`).

---

## 3. Step-by-Step Deployment

### Step 1: Provision Qdrant Cloud Free Forever (`$0/mo`)
1. Sign up at [cloud.qdrant.io](https://cloud.qdrant.io) and create a **Free Forever** cluster (`1 GB RAM / 4 GB Disk`).
2. Copy the cluster HTTPS endpoint (`https://<cluster-id>.cloud.qdrant.io:6333`) and generate an API key (`QDRANT_API_KEY`).

### Step 2: Deploy Backend to Hugging Face Spaces (`16 GB RAM` CPU Docker)
1. Create a Space on Hugging Face using **Docker SDK** (`Blank`) on **CPU basic (16 GB RAM, free)**.
2. Use `Dockerfile.hf` as the Space `Dockerfile` (runs as non-root `USER user`, listens on port `7860`, includes `/health` check).
3. Configure **Space Secrets** matching `.env.production.example`:
   - `PUBLIC_DEMO_MODE=true`
   - `PUBLIC_DEMO_READONLY_KB=true`
   - `STUDIO_DEV_PIN=<strong_pin>`
   - `STUDIO_SESSION_SECRET=<64_hex_chars>`
   - `TRUST_PROXY_HEADERS=true`
   - `TRUSTED_PROXY_HOPS=1`
   - `DEFAULT_INFERENCE_MODE=CLOUD_API`
   - `CLOUD_LLM_PROVIDER_TYPE=openai_compatible`
   - `CLOUD_LLM_BASE_URL=https://api.deepseek.com/v1`
   - `CLOUD_LLM_MODEL=deepseek-flash`
   - `CLOUD_LLM_API_KEY=<your_owner_deepseek_api_key>` *(recommended: enables instant recruiter testing without requiring a visitor API key; protected by the per-IP and global spend caps below)*
   - `QDRANT_URL=https://<cluster-id>.cloud.qdrant.io:6333`
   - `QDRANT_API_KEY=<your_qdrant_api_key>`
   - `QDRANT_LOCAL_PATH=`
   - `RATE_LIMIT_ENABLED=true`
   - `RATE_LIMIT_QUERIES_PER_HOUR=10`
   - `RATE_LIMIT_QUERIES_PER_DAY=25`
   - `ABUSE_RATE_LIMIT_PER_HOUR=60`
   - `GLOBAL_DAILY_HOSTED_QUERIES=500` *(supports up to 20 users hitting 25/day each, or more visitors sending fewer queries)*
   - `GLOBAL_DAILY_SPEND_CAP_USD=0.70` *(approx. RM 3.00/day across all public visitors combined; automatically halts server-paid spend while keeping BYOK operational)*
   - `CORS_ORIGINS=["https://<your-vercel-domain>.vercel.app"]`
4. Verify health and seed collections as authenticated Studio Admin:
   ```bash
   # 1. Verify liveness & readiness
   curl -s https://<space-slug>.hf.space/health
   curl -s https://<space-slug>.hf.space/ready

   # 2. Obtain Studio Admin Bearer token
   TOKEN=$(curl -s -X POST https://<space-slug>.hf.space/api/v1/studio/verify-pin \
     -H "Content-Type: application/json" \
     -d '{"pin":"<your_studio_pin>"}' | python -c "import sys,json; print(json.load(sys.stdin)['auth_token'])")

   # 3. Seed demo collections (authenticated)
   curl -s -X POST https://<space-slug>.hf.space/api/v1/collections/seed \
     -H "Authorization: Bearer $TOKEN"
   ```

### Step 3: Deploy Frontend to Vercel Free (`frontend/`)
1. Import the repository into Vercel and set **Root Directory** to `frontend`.
2. Set build-time `NEXT_PUBLIC_*` environment variables:
   - `NEXT_PUBLIC_API_URL=https://<space-slug>.hf.space`
   - `NEXT_PUBLIC_DEFAULT_INFERENCE_MODE=CLOUD_API`
   - `NEXT_PUBLIC_SIGNUP_URL=` (optional public registration/waitlist URL)
3. Deploy. Vercel uses `frontend/vercel.json` (`npm ci`, `npm run build`, and security headers `X-Content-Type-Options`, `Referrer-Policy`, `X-Frame-Options`).

---

## 4. Post-Deployment Smoke Checks & Rollback

```bash
# 1. Confirm anonymous Studio access is blocked (expect HTTP 401)
curl -i https://<space-slug>.hf.space/api/v1/studio/health

# 2. Confirm anonymous KB mutation is blocked (expect HTTP 403)
curl -i -X POST https://<space-slug>.hf.space/api/v1/collections/seed

# 3. Confirm SSRF target is blocked on BYOK test (expect HTTP 403)
curl -i -X POST https://<space-slug>.hf.space/api/v1/providers/test \
  -H "Content-Type: application/json" \
  -H "X-LLM-Provider: openai_compatible" \
  -H "X-LLM-Base-URL: http://169.254.169.254/latest/meta-data" \
  -H "X-LLM-Model: gpt-4o-mini" \
  -d '{"provider":"openai_compatible","base_url":"http://169.254.169.254/latest/meta-data","model":"gpt-4o-mini"}'
```

**Rollback Procedure:**
- **Vercel Frontend:** Instant 1-click rollback to the previous immutable deployment in Vercel Dashboard -> Deployments -> Promote to Production.
- **HF Spaces Backend:** Revert the Space Git commit (`git revert` or reset Space mirror to previous known-good commit); Qdrant Cloud vectors remain intact across container rebuilds.
- **Emergency Spend Cut-Off:** Clear `CLOUD_LLM_API_KEY` / `DEEPSEEK_API_KEY` in Space Secrets to drop server-paid inference to `$0` immediately while keeping BYOK operational.
