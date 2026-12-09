# Evaluation Benchmark Report (`v3.1`): Hybrid 3-Judge & Confidence Cascade

- **Generated At (UTC):** `2026-12-09T04:13:55.363572+00:00`
- **Dataset:** `datasets\golden_dataset.jsonl` (`12` samples)
- **Iterations per Sample (`--runs`):** `1`
- **Pass Threshold:** `0.70`

## 1. Side-by-Side Judge Performance & Reliability

| Judge | Composite | Faithfulness | Relevancy | Context Prec / Recall | Refusal Acc | Pass Rate | Escalation % | P50 / P95 (ms) | Total Cost ($) | Score StdDev (sigma) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LocalNLIVerifier(Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7)` | 0.8542 | 0.7598 | 0.9302 | 1.000 / 0.873 | 1.000 | 100.0% | - | 1019.8 / 12128.8 | $0.000000 | `0.000000` |
| `DeepSeekLLMJudge(ollama:hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M)` | 1.0000 | 1.0000 | 1.0000 | 1.000 / 1.000 | 1.000 | 100.0% | - | 23778.5 / 67564.5 | $0.000000 | `0.000000` |
| `ConfidenceCascade(LocalNLI -> ollama)` | 0.9790 | 0.9720 | 0.9825 | 1.000 / 0.982 | 1.000 | 100.0% | 58.3% | 24491.2 / 36205.8 | $0.000000 | `0.000000` |

## 2. Confidence Cascade Efficiency (`arXiv:2609.26550`)

- **Cascade Judge:** `ConfidenceCascade(LocalNLI -> ollama)`
- **Escalation Rate:** `58.3%`
- **Cost Savings vs. Always-System-2:** `41.7%`
- **Latency Speedup vs. Always-System-2:** `1.80x`
- **Cohen's Kappa vs. System-2 ($\kappa$):** `1.0000`

## 3. Inter-Judge Agreement (Cohen's Kappa)

- **Primary Pair Raw Agreement Rate:** `100.00%`
- **Primary Pair Cohen's Kappa ($\kappa$):** `1.0000`

| Judge Pair | Raw Agreement | Cohen's Kappa ($\kappa$) |
| :--- | :---: | :---: |
| LocalNLIVerifier(Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) vs DeepSeekLLMJudge(ollama:hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M) | 100.00% | `1.0000` |
| LocalNLIVerifier(Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) vs ConfidenceCascade(LocalNLI -> ollama) | 100.00% | `1.0000` |
| DeepSeekLLMJudge(ollama:hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M) vs ConfidenceCascade(LocalNLI -> ollama) | 100.00% | `1.0000` |

## 4. Binary Decision Disagreements

No `PASS` / `FAIL` disagreements observed across evaluated runs.
