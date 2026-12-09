# Evaluation Benchmark Report (`v3.1`): Hybrid 3-Judge & Confidence Cascade

- **Generated At (UTC):** `2026-12-09T03:15:01.660153+00:00`
- **Dataset:** `datasets\golden_dataset.jsonl` (`12` samples)
- **Iterations per Sample (`--runs`):** `3`
- **Pass Threshold:** `0.70`

## 1. Side-by-Side Judge Performance & Reliability

| Judge | Composite | Faithfulness | Relevancy | Context Prec / Recall | Refusal Acc | Pass Rate | Escalation % | P50 / P95 (ms) | Total Cost ($) | Score StdDev (sigma) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LocalNLIVerifier(Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7)` | 0.8542 | 0.7598 | 0.9302 | 1.000 / 0.873 | 1.000 | 100.0% | - | 1579.2 / 8256.3 | $0.000000 | `0.000000` |

## 3. Inter-Judge Agreement (Cohen's Kappa)

- Single-judge run; pairwise Cohen's Kappa requires at least 2 judges.

## 4. Binary Decision Disagreements

No `PASS` / `FAIL` disagreements observed across evaluated runs.
