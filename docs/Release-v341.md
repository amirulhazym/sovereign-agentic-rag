# v3.4.1 RC2 verification and limitations

**Local candidate.** The last recorded production rollout was v3.4.0. No RC2 deployment, paid provider acceptance or formal evaluation is claimed here.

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

R07 ran 507 backend tests with four optional skips. A separate disposable-service run covered those four cases plus one overlapping test. There were also 53 evaluation software tests and 44 frontend tests. R08 subsequently ran 23 targeted tests. Keep the final full-suite receipt separate from these intermediate results.

Windows model acceptance, physical keyboard checks, hosted timing and production screenshots remain pending. See the [rollout guide](Deployment-Altare.md) and [architecture](Architecture.md).
