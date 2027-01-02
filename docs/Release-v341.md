# v3.4.1 release verification and limitations

**Deployed production release (`2027-01-02`).** Merged into `main` via [PR #17](https://github.com/amirulhazym/sovereign-agentic-rag/pull/17) at `1a3c33177c5b1e7489deee3362eed7f7ec154b67` (source tree `5c17b09a4a2cb804e9e84ea684cbb48cc163c7b0`), published at `ghcr.io/amirulhazym/sovereign-agentic-rag-backend@sha256:c076917d615665993e8622010b95c52df1dbdbe6a01159312d9acec0d7e55803` (`v3.4.1-d5e7883`). Formal Phase G 350-case evaluation remains pending.

## Acceptance criteria

- Verify the document, page and relevant claim for each inline reference. Compare the SSE output, final answer, saved message and provenance after a thank-you. An overtime answer must never cite a recovery runbook merely because it ranked highly.
- Exercise wrong amounts, reversed eligibility and swapped time limits. Check split tokens, multiple sources, unsupported bonus claims, missing references and historical messages. Inspect the text itself as well as citation metadata.
- Abort before generation and during an active tool. Verify settlement before invoking any manual cleanup, then check idempotency, visitor isolation and recovery. A browser disconnect alone cannot establish upstream cancellation.
- Record model identity and actual tool calls for both execution modes. Treat unavailable services, quota blocks and timeouts separately from passes.

The checks use deterministic rules. Unrecognized paraphrases, complex tables and ambiguous relationships can still produce missed contradictions or false refusals. Review the source page for consequential decisions.

## Local retrieval comparison

Run the [same probe](../backend/scripts/r08_retrieval.py) against each backend with the same local model files. From the candidate repository root, set BACKEND to the backend directory of the revision under test and CACHE to the model root. The cache needs Xenova/bge-m3, Qdrant/bm25 and onnx-community/bge-reranker-v2-m3-ONNX in their repository layouts.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$BACKEND" \
  taskset -c 0 python backend/scripts/r08_retrieval.py "$CACHE"
```

Linux CPU affinity was restricted to one logical CPU. The probe used SQLite, in-memory local Qdrant, quantized BGE-M3, BM25 and the INT8 ONNX reranker. Two collections held one document each. Rewrite, grading and answer generation were scripted. Each cell shows the median workflow time in milliseconds for three warm repetitions after one excluded pass. Indexing loaded embeddings before the first query.

| Query | v3.4.0 | RC2 before R08 | RC2 after R08 |
|---|---:|---:|---:|
| Space tourism reimbursement | 1122 | 528 | 489 |
| Missing leave policy | 945 | 533 | 472 |
| English overtime | 345 | 359 | 322 |
| Malay overtime | 1223 | 1189 | 1030 |
| Technical identifier | 411 | 458 | 351 |
| Malay thermal cutoff | 385 | 677 | 353 |
| Indirect Malay switch question | 1293 | 1048 (false refusal) | 1013 |

The original candidate missed all four repetitions of the switch question. The raw score of 0.0169 fell below the configurable exhausted-search threshold of 0.08. An exact alphanumeric identifier in a candidate now allows a bounded rewrite. The identifier cannot by itself justify an answer. All 28 final runs selected the expected source or refused as expected. This tiny fixture cannot establish hosted latency, general retrieval recall or answer quality.

## Verification scope

- **Final automated software suite (`675` combined tests passing):** `578` backend tests (including disposable Docker `redis:6.2`, `postgres:16`, and `neo4j:5.26-community`), `53` evaluation software tests (`eval/` v0.2.0), and `44` frontend tests (`typecheck`, `lint`, `next build`, `0px` Studio reflow). Historical intermediate RC2 runs (`R07`: 511 backend tests; `R08`: 23 targeted tests) are preserved above for provenance.
- **Live model & production qualification:** Verified against local Ollama `qwen3.5:4b`, hosted `deepseek-flash` (including active-token SSE cancellation and exact quota settlement), and live Altare + Vercel production (`v3.4.1`, Agentic OT `2.0x` citing `hr_employment_and_overtime_policy_my:p2` with zero DR citation drift, DR Tier-1/Tier-2/BM translation, and `403` write-protection on public Studio).
- **Remaining limitations:** On local 4B `qwen3.5:4b`, `treasury_agentic` (BM) returned a safe abstention; optional Redis, Neo4j, and PostgreSQL adapters remain disabled by default in production (`SQLite WAL + embedded Qdrant`); physical handheld keyboard checks and formal Phase G evaluation remain pending. See the [rollout guide](Deployment-Altare.md) and [architecture](Architecture.md).
