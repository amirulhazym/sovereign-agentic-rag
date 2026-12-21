# Standalone Evaluation Pipeline (`eval/`)

Decoupled evaluation sub-project comparing **generative `LLM-as-a-Judge` (`LLMAsAJudge`)** against **discriminative `DecisionModel-as-a-Judge` (`DecisionModelAsJudge`)** and **air-gapped ONNX NLI (`LocalNLIVerifier`)** via a confidence-gated cascade (`ConfidenceCascadeEvaluator`) across latency, API token cost (`$`), multi-run variance ($\sigma$), raw agreement rate, and **Cohen's Kappa ($\kappa$)**.

> **Naming Note:** The Python import package remains `eval/eval_harness/` so module paths and `python -m eval_harness.runner` stay backward-compatible; all prose, CLI labels, and documentation refer to this subsystem as the **evaluation pipeline** or **evaluation suite**.

---

## 1. Standalone Setup (Zero Backend Coupling)

```bash
cd eval
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

> Keeping verifier weights (`onnxruntime`, `tokenizers`, and `mDeBERTa-v3` ONNX) inside `eval/.venv` guarantees they never consume RAM inside the live `backend/` API container on 16 GB workstations or `$0` CPU Spaces.

---

## 2. Package Architecture

- **[`eval_harness/schemas.py`](eval_harness/schemas.py):** Pydantic v2 contracts (`ExpectedCitation`, `EvalSample`, `RAGOutput`, `JudgeVerdict`) and `load_golden_dataset()`.
- **[`eval_harness/target_adapter.py`](eval_harness/target_adapter.py):** `RAGTargetAdapter` seam with two concrete adapters:
  - `HTTPTargetAdapter`: streams `POST /api/v1/chat/stream` over SSE (`token`, `citations`, `done`, `error`).
  - `RecordedTraceTargetAdapter`: replays saved JSONL `RAGOutput` traces for deterministic offline comparisons.
- **[`eval_harness/judges/base.py`](eval_harness/judges/base.py):** `BaseJudgeEvaluator` seam, `[doc_id:pX]` stripping, multilingual claim splitting, and bilingual refusal detection.
- **[`eval_harness/judges/llm_as_judge.py`](eval_harness/judges/llm_as_judge.py):** Provider-agnostic `LLMAsAJudge` supporting OpenAI-compatible (DeepSeek `deepseek-flash` -> `DeepSeek-V4.1-Flash-1214`, OpenAI, OpenRouter, Groq), Anthropic (`/v1/messages`), Google Gemini (`v1beta`), and local Ollama (`empero-ai/Qwen3.8-*-Distill-GGUF` with `"think": false` + `<think>` stripping).
- **[`eval_harness/judges/decision_model_judge.py`](eval_harness/judges/decision_model_judge.py):** Provider-agnostic `DecisionModelAsJudge` supporting OpenRouter's native Decisions API (`POST https://openrouter.ai/api/v1/decisions` with `typesafe/jev-1.16`), Google Gemini `v1beta` (`gemini-decision-2`), and local ONNX NLI (`local_nli`).
- **[`eval_harness/judges/local_nli_verifier.py`](eval_harness/judges/local_nli_verifier.py):** Air-gapped `$0` discriminative NLI verifier (`ONNXMultilingualNLIBackend` using `Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, plus `LexicalDiscriminativeBackend` for offline smoke checks).
- **[`eval_harness/judges/cascade_judge.py`](eval_harness/judges/cascade_judge.py):** `ConfidenceCascadeEvaluator` (`arXiv:2609.26550`) accepting confident System-1 verdicts (`confidence >= cascade_threshold`) and escalating uncertain items to System-2.
- **[`eval_harness/metrics.py`](eval_harness/metrics.py) & [`eval_harness/runner.py`](eval_harness/runner.py):** Computes percentiles (`p50`/`p95`), per-sample StdDev across `--runs N`, cascade cost/latency savings, and Cohen's Kappa ($\kappa$), exporting Markdown and JSON reports.
- **[`eval_harness/v322_suite.py`](eval_harness/v322_suite.py):** HTTP-only conversational reliability & retrieval runner (`execute_http_scenarios`, `validate_v322_dataset`, `compute_v322_metrics`) reporting per-intent confusion matrix, false-direct rate, false-refusal rate, Recall@k, citation support, p50/p95 latency, peak RAM, and billed vs estimated USD cost with zero `backend/` imports.
- **Datasets:**
  - [`datasets/golden_dataset.jsonl`](datasets/golden_dataset.jsonl): 36 curated bilingual samples (`15` `it_infra_sops`, `21` `malaysian_enterprise_policy`, including `6` `unanswerable_refusal` traps).
  - [`datasets/golden_dataset_v32_multiformat.jsonl`](datasets/golden_dataset_v32_multiformat.jsonl): 18 multi-format samples covering regulatory PDFs, tabular numeric queries, OCR visual docs, and refusal traps aligned with `data/real_kb_manifest.json`.
  - [`datasets/v322_conversation_scenarios.jsonl`](datasets/v322_conversation_scenarios.jsonl): 300 human-reviewed bilingual scenarios across 14 categories (`198` `dev`, `102` `held_out`, `260` unique semantic groups with zero cross-split paraphrase leakage, covering all `R001` to `R051` regression cases).

---

## 3. Running Tests & Benchmarks

```bash
# Unit, contract & 300-scenario dataset validation suite (30 tests, zero external downloads or paid keys)
pytest tests -q
ruff check eval_harness tests

# Air-gapped 3-way local evaluation (Local NLI + Ollama Qwen3.8 + Confidence Cascade)
python -m eval_harness.runner \
  --dataset datasets/golden_dataset.jsonl \
  --runs 3 \
  --target-url http://localhost:8000 \
  --inference-mode LOCAL_ONPREM \
  --judges all_local

# Cloud evaluation with DecisionModelAsJudge (OpenRouter JEV-1.16) + LLMAsAJudge (DeepSeek) + Cascade
python -m eval_harness.runner \
  --dataset datasets/golden_dataset_v32_multiformat.jsonl \
  --runs 3 \
  --target-url http://localhost:8000 \
  --inference-mode CLOUD_API \
  --judges decision_model,llm_as_judge,cascade \
  --decision-backend openrouter_decisions \
  --decision-model typesafe/jev-1.16 \
  --llm-backend deepseek
```
