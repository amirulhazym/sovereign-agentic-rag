# Architecture maps

- **Deployment overview (`v3.4.0`):** [`architecture.svg`](architecture.svg) (updated for `v3.4.0`: policy router, untrusted-history isolation, cumulative token ledger, 9 typed SSE segments, FTS5 metadata probe, and independent `rag-eval v0.2.0`).

The three detailed walkthrough maps below use the [Archify architecture format](https://github.com/tt-a1i/archify/blob/main/archify/schemas/architecture.schema.json). The paired architecture and common schemas were used to validate each source. GitHub displays the SVGs. Download [Explore.html](Explore.html) and open it locally for a self-contained walkthrough with expandable steps. This viewer and the SVG exports are custom renderings. They do not require an Archify installation.

| Path | Editable source | Static rendering | Related implementation |
| --- | --- | --- | --- |
| Authorized document ingestion | [JSON](ingest.architecture.json) | [SVG](ingest.svg) | [Storage and ingestion](../Architecture.md) |
| Factual question | [JSON](answer.architecture.json) | [SVG](answer.svg) | [Chat service](../../backend/app/services/chat_service.py) |
| Decision evaluation | [JSON](evaluate.architecture.json) | [SVG](evaluate.svg) | [Decision judge](../../eval/eval_harness/judges/decision_model_judge.py) |

Each map follows a representative successful path. The parent record and child embeddings share structured inputs. Help can bypass search, tools can use SQL directly, refusal can bypass generation and the second judge is conditional. See the [architecture reference](../Architecture.md) for branches.

To use the upstream viewer, point ARCHIFY at the archify subdirectory of a reviewed [Archify checkout](https://github.com/tt-a1i/archify) and run from this folder.

```bash
for name in ingest answer evaluate
do
  node "$ARCHIFY/bin/archify.mjs" validate architecture "$name.architecture.json" --json
  node "$ARCHIFY/bin/archify.mjs" preview architecture "$name.architecture.json" "$name.html"
done
```

Check labels at narrow widths, regenerate static exports after edits and keep the scope of the overview consistent with the code.
