# Evaluation Benchmark Report (`v3.1`): Hybrid 3-Judge & Confidence Cascade

- **Generated At (UTC):** `2026-12-09T04:24:55.742711+00:00`
- **Dataset:** `datasets\golden_dataset.jsonl` (`12` samples)
- **Iterations per Sample (`--runs`):** `3`
- **Pass Threshold:** `0.70`

## 1. Side-by-Side Judge Performance & Reliability

| Judge | Composite | Faithfulness | Relevancy | Context Prec / Recall | Refusal Acc | Pass Rate | Escalation % | P50 / P95 (ms) | Total Cost ($) | Score StdDev (sigma) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LocalNLIVerifier(Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7)` | 0.8670 | 0.7870 | 0.9414 | 1.000 / 0.873 | 1.000 | 100.0% | - | 1818.0 / 14254.9 | $0.000000 | `0.000000` |
| `DeepSeekLLMJudge(deepseek:deepseek-flash)` | 0.9995 | 0.9986 | 1.0000 | 0.972 / 1.000 | 1.000 | 100.0% | - | 1892.4 / 9508.5 | $0.033362 | `0.000803` |
| `ConfidenceCascade(LocalNLIVerifier(Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) -> DeepSeekLLMJudge(deepseek:deepseek-flash) @ 0.85)` | 0.9824 | 0.9744 | 0.9913 | 0.986 / 0.982 | 1.000 | 100.0% | 66.7% | 4092.8 / 27906.0 | $0.026804 | `0.000000` |

## 2. Confidence Cascade Efficiency (`arXiv:2609.26550`)

- **Cascade Judge:** `ConfidenceCascade(LocalNLIVerifier(Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) -> DeepSeekLLMJudge(deepseek:deepseek-flash) @ 0.85)`
- **Escalation Rate:** `66.7%`
- **Cost Savings vs. Always-System-2:** `19.7%`
- **Latency Speedup vs. Always-System-2:** `0.53x`
- **Cohen's Kappa vs. System-2 ($\kappa$):** `1.0000`

## 3. Inter-Judge Agreement (Cohen's Kappa)

- **Primary Pair Raw Agreement Rate:** `100.00%`
- **Primary Pair Cohen's Kappa ($\kappa$):** `1.0000`

| Judge Pair | Raw Agreement | Cohen's Kappa ($\kappa$) |
| :--- | :---: | :---: |
| LocalNLIVerifier(Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) vs DeepSeekLLMJudge(deepseek:deepseek-flash) | 100.00% | `1.0000` |
| LocalNLIVerifier(Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) vs ConfidenceCascade(LocalNLIVerifier(Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) -> DeepSeekLLMJudge(deepseek:deepseek-flash) @ 0.85) | 100.00% | `1.0000` |
| DeepSeekLLMJudge(deepseek:deepseek-flash) vs ConfidenceCascade(LocalNLIVerifier(Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) -> DeepSeekLLMJudge(deepseek:deepseek-flash) @ 0.85) | 100.00% | `1.0000` |

## 4. Binary Decision Disagreements

No `PASS` / `FAIL` disagreements observed across evaluated runs.
