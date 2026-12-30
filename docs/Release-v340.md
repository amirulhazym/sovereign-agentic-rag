# v3.4.0 controlled release

## Verification before publication

Apply one cumulative patch series on the clean reconciled branch feat/v340-reconciled-rc (ec5d82b). Compare the resulting tree with TREE in the private handoff. Record the actual Windows HEAD separately. Recheck the tree after any local corrections. Do not push a reconstructed sandbox history.

On Windows, verify the installed model identity and digest with Ollama. Exercise fresh Fast and Agentic sessions on the same public holiday overtime query. Require both to cite the relevant source, plus actual search events on Agentic. Check a subsequent thanks and source follow-up, the two OPR questions, a coding refusal and document discovery. Record calls, quotas, TTFT, retrieval and reranking, model load, prompt evaluation, generation and total elapsed times. Compare a known unloaded model and repeated warm calls. Do not infer cold start from elapsed time alone. Check Stop, unsupported models and private trace isolation. Never record hidden reasoning.

## Approval gates

1. State C requires owner approval before push or PR edits. Use a single draft against main. Cross-link #11 through #15 and retain all branches until replacement CI passes. Resolve any branch drift in a separate integration checkout.
2. Before State D, verify frontend compatibility against the previous API and inspect Vercel promotion settings. Require separate approval for merge, publication and cutover. Hold automatic frontend promotion or defer merge until compatible backend is ready. Smoke-test the approved image before a maintenance window. Record exact source SHA, linux/amd64 digest, prior Vercel deployment and old backend digest from the console.
3. Freeze writes, stop the old backend and capture a fresh /data backup. Verify the full archive, then restore into an isolated directory with external calls disabled. Require SQLite integrity_check ok, four READY documents, matching Qdrant evidence and a successful trial upgrade. Abort and resume old service if any check fails.
4. Pin the smoke-tested image by digest. Preserve /data, SQLite WAL, hybrid routing and disabled Redis and graph flags. Check health, ready, capabilities, all collections and expected documents before promoting the frontend. Verify browser chat, admin controls, visitor isolation and citations. Run bounded provider acceptance only within the authorized scope.
5. On failure stop writes, preserve failure evidence, revert the frontend and backend digests and restore the verified snapshot if incompatible changes occurred. Recheck readiness, document counts and retrieval before reopening traffic.

## Phase G

Keep the formal 350-case evaluation locked until the owner has reviewed the live deployment and explicitly authorized it. Software tests are separate.

## Optional graph projection

GRAPH_EXTRACTION_ENABLED controls writes separately from GRAPH_RAG_ENABLED reads.
Leave both off on Altare. Set GRAPH_EXTRACTION_MODE=deterministic.
Only explicit one-line relations in the supported vocabulary are projected.
The default workspace uses the document content hash as revision.
Enable writes only on a dedicated graph. A successful replacement removes managed
edges for the document in the projection transaction. Reads still check the SQL
document and parent revision. Failed projection can leave stale physical records.
Rebuild from current authorized text after an outage. No automatic backfill,
general entity resolution or model-assisted extraction. Leave GRAPH_LLM_EXTRACTION_ENABLED=false.
