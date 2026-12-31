# Hosting and inference costs

[Rollout instructions](Deployment-Altare.md) · [PostgreSQL portability plan](Deployment-PostgreSQL-Plan.md) · [Evaluation costs](Benchmark-Notes.md) · [Local setup](../README.md#run-locally)

The reference deployment uses an existing free allocation on Altare Singapore and Vercel Hobby. Optional distributed Redis (`REDIS_ENABLED=false`) and Neo4j GraphRAG (`GRAPH_RAG_ENABLED=false`) profiles stay disabled by default so single-node reference deployments incur zero external database or queue hosting cost. Check current account eligibility and capacity before creating resources. A zero hosting bill depends on staying within the provider limits.

| Component | Where it runs | Cost boundary |
| --- | --- | --- |
| Chat and Studio | Vercel, frontend/ | Public configuration only |
| FastAPI, embeddings and reranker | Altare, one worker | 4 GiB RAM, 125% CPU and 15 GiB disk in the reference configuration |
| SQLite and embedded Qdrant | Persistent /data | Back up both stores together |
| Hosted text generation | DeepSeek | Owner-funded API requests |
| Optional BYOK | Supported visitor provider | Provider terms and visitor balance apply |
| Decision judges | Separate evaluation process | Independent credentials and budget |

## Operating limits

The owner-configured reference public demo sets 10 hosted questions per hour and 25 per day per IP, 60 requests per hour for abuse protection, 500 hosted questions per day globally, and a USD 0.70 rolling spend setting (deterministic zero-LLM social/help/refusal turns bypass hosted question quotas when enabled). These limits are public-demo cost safeguards, not universal enterprise requirements; configure policies per deployment. Verify the effective proxy configuration before interpreting per-IP limits. A shared proxy can pool visitors. BYOK still has abuse limits.

An application estimate cannot guarantee a provider invoice. Monitor provider usage, keep automatic top-ups disabled when a fixed balance is intended, and check retries and tool calls separately. Removing the owner key requires restarting the service and verifying the resulting behavior.

## Capacity and recovery

Keep heavy OCR out of the serving process. Validate Linux memory with representative queries before raising concurrency. Model file size alone cannot predict runtime RAM. For local Qwen, use a separate local installation.

A GitHub merge, Vercel build, container publication and Altare rollout are separate events. Keep the last working image digest, back up the volume and check both frontend and API revisions after a rollout. Do not replace the persistent volume when rolling back the image.

## Investigate a usage spike

Check the time window, visitor counts, retries and tool calls before attributing a spike to traffic. Match provider records to sanitized server aggregates. Keep evaluation credentials and billing separate from hosted chat. A cascade can add cost even when it skips some second-stage calls. See [the measured pilot](Benchmark-Notes.md).

| Symptom | Check |
| --- | --- |
| All visitors share a limit | Confirm the trusted proxy boundary before changing header handling |
| Database looks empty after redeploy | Verify the mount, database path and previous image before seeding |
| Warm requests succeed but first request stalls | Separate download time and model initialization from query latency |
| Frontend loads but chat fails | Compare the compiled API URL, allowed origin, readiness and streaming response |
