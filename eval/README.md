# Standalone Evaluation Pipeline (`eval/`)

Decoupled evaluation sub-project comparing **generative `LLM-as-a-Judge` (`LLMAsAJudge`)** against **discriminative `DecisionModel-as-a-Judge` (`DecisionModelAsJudge`)** and **air-gapped ONNX NLI (`LocalNLIVerifier`)** via a confidence-gated cascade (`ConfidenceCascadeEvaluator`) across latency, API token cost (`$`), multi-run variance ($\sigma$), raw agreement rate, and **Cohen's Kappa ($\kappa$)**.

> **Naming Note:** The Python import package remains `eval/eval_harness/` so module paths and `python -m eval_harness.runner` stay backward-compatible; all prose, CLI labels, and documentation refer to this subsystem as the **evaluation pipeline** or **evaluation suite**.

---

## 1. Standalone Setup (Zero Backend Coupling)

`eval/` ships a proper `[build-system]` and console script (`rag-eval = "eval_harness.runner:main"`) in `pyproject.toml`. Cloud-only evaluation requires only `pydantic` and `httpx` (no `numpy`, `onnxruntime`, or `backend/` imports).

```bash
cd eval
uv venv .venv --python 3.11

# Minimal cloud-only + lexical smoke install (no ML/ONNX dependencies)
uv pip install --python .venv/Scripts/python.exe -e .

# Optional local ONNX NLI dependencies (mDeBERTa-v3)
uv pip install --python .venv/Scripts/python.exe -e ".[local]"

# Development & test tooling (pytest, pytest-asyncio, ruff)
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"

# Generic standalone smoke test (zero API keys, zero backend required)
rag-eval \
  --dataset examples/generic_dataset.jsonl \
  --trace-file examples/generic_recorded_trace.jsonl \
  --judges local_nli \
  --jev-backend lexical \
  --runs 2
```

> Keeping verifier weights (`onnxruntime`, `tokenizers`, and `mDeBERTa-v3` ONNX) inside the optional `[local]` extra guarantees they never consume RAM inside the live `backend/` API container on 16 GB workstations or `4096 MiB` CPU containers.

### Authentication (`OPENROUTER_API_KEY`)

- Both `google/gemini-decision-2` (`gemini_decisions`) and `typesafe/jev-1.16` (`openrouter_decisions`) route through **OpenRouter Decisions API v1** (`POST https://openrouter.ai/api/v1/decisions`) and authenticate strictly with **`OPENROUTER_API_KEY`**.
- `GEMINI_API_KEY` is **NOT** required for OpenRouter `gemini_decisions`; it is only used when explicitly selecting the legacy `--decision-backend google_gemini_direct` path.
- Set keys only in your local shell environment (`$env:OPENROUTER_API_KEY = "..."` in PowerShell) or an uncommitted gitignored `.env` file. Never commit API keys to Git.

---

## 2. Package Architecture

- **[`eval_harness/schemas.py`](eval_harness/schemas.py):** Pydantic v2 contracts (`ExpectedCitation`, `EvalSample`, `RAGOutput`, `JudgeVerdict`) and `load_golden_dataset()`. Includes optional backward-compatible fields separating `evidence_source`, `retrieval_candidates`, `reranked_candidates`, `citation_records`, `model_confidence`, `policy_override_applied`, `answer_correctness`, `citation_entailment`, `provider_reported_cost_usd`, `cost_source`, and cascade telemetry (`stage1_confidence`, `stage1_cost_usd`, `stage2_cost_usd`, `escalation_reason`).
- **[`eval_harness/target_adapter.py`](eval_harness/target_adapter.py):** `RAGTargetAdapter` seam with two concrete adapters:
  - `HTTPTargetAdapter`: streams `POST /api/v1/chat/stream` over SSE (`token`, `citations`, `done`, `error`), explicitly marking `evidence_source="cited_sources"` and populating `citation_records` without fabricating raw retrieval candidate lists.
  - `RecordedTraceTargetAdapter`: replays saved JSONL `RAGOutput` traces for deterministic offline comparisons.
- **[`eval_harness/judges/openrouter_decisions_client.py`](eval_harness/judges/openrouter_decisions_client.py):** Typed async client for OpenRouter Decisions API v1 (`POST https://openrouter.ai/api/v1/decisions`). Parses `usage.input_tokens`, `usage.output_tokens`, and `usage.cost`, verifies unit-interval and probability-sum invariants, retries only transient statuses (`429, 502, 503, 504, 524, 529`), redacts API keys in errors, and fails closed on `type: "refusal"`, missing answers, or malformed envelopes.
- **[`eval_harness/judges/base.py`](eval_harness/judges/base.py):** `BaseJudgeEvaluator` seam, `[doc_id:pX]` stripping, multilingual claim splitting, and bilingual refusal detection.
- **[`eval_harness/judges/llm_as_judge.py`](eval_harness/judges/llm_as_judge.py):** Provider-agnostic `LLMAsAJudge` supporting OpenAI-compatible (DeepSeek `deepseek-flash` -> `DeepSeek-V4.1-Flash-1214`, OpenAI, OpenRouter, Groq), Anthropic (`/v1/messages`), Google Gemini (`v1beta`), and local Ollama (`empero-ai/Qwen3.8-*-Distill-GGUF` with `"think": false` + `<think>` stripping) with zero silent context truncation.
- **[`eval_harness/judges/decision_model_judge.py`](eval_harness/judges/decision_model_judge.py):** Provider-agnostic `DecisionModelAsJudge` supporting `openrouter_decisions` (`typesafe/jev-1.16`), `gemini_decisions` (`google/gemini-decision-2` via OpenRouter), `local_nli`, and explicit opt-in legacy `google_gemini_direct`. Executes **two isolated calls per sample** on OpenRouter Decisions API v1:
  1. **Evidence-only call** (`faithfulness`, `answer_relevancy`, `citation_entailment`, `overall_verdict`) excluding `ground_truth_answer` and `ground_truth_contexts` so reference text cannot mask missing retrieved evidence.
  2. **Reference-grounded call** (`context_recall`, `context_precision`, `answer_correctness`) including ground-truth references.
- **[`eval_harness/judges/local_nli_verifier.py`](eval_harness/judges/local_nli_verifier.py):** Air-gapped `$0` discriminative NLI verifier (`ONNXMultilingualNLIBackend` with lazy `numpy`/`onnxruntime` import inside the backend, plus `LexicalDiscriminativeBackend` for offline smoke checks). Marks deterministic refusal overrides explicitly (`policy_override_applied=True`, `model_confidence=None`).
- **[`eval_harness/judges/cascade_judge.py`](eval_harness/judges/cascade_judge.py):** `ConfidenceCascadeEvaluator` (`arXiv:2609.26550`) gating strictly on calibrated `model_confidence` (never policy-inflated scores), tracking `stage1_confidence`, `stage1_cost_usd`, `stage2_cost_usd`, and `escalation_reason`, and propagating Stage-1 errors without billing Stage-2.
- **[`eval_harness/metrics.py`](eval_harness/metrics.py) & [`eval_harness/runner.py`](eval_harness/runner.py):** Computes percentiles (`p50`/`p95`), per-sample StdDev across `--runs N`, cascade cost/latency savings, cost-source attribution, and Cohen's Kappa ($\kappa$). Explicit cascade selectors (`cascade_gemini_deepseek`, `cascade_jev_deepseek`, `cascade_nli_deepseek`) and `--decision-backend` are honored strictly with zero env-var hijacking.
- **[`eval_harness/v322_suite.py`](eval_harness/v322_suite.py):** HTTP-only conversational reliability & retrieval runner (`execute_http_scenarios`, `validate_v322_dataset`, `compute_v322_metrics`) with exact per-citation `doc_id:page` pair matching (`match_exact_doc_page_pairs()`). Reports `citation_hit_at_k`, `doc_page_exact_match`, `citation_filename_match`, `citation_identifier_valid`, `citation_coverage`, and preserves `retrieval_recall_at_k=None`, `rerank_recall_at_k=None`, `citation_entailment=None`, and `billed_cost_usd=None` whenever raw candidates or provider billing are absent.
- **Datasets & Examples:**
  - [`datasets/golden_dataset.jsonl`](datasets/golden_dataset.jsonl): 36 curated bilingual samples (`15` `it_infra_sops`, `21` `malaysian_enterprise_policy`, including `6` `unanswerable_refusal` traps).
  - [`datasets/golden_dataset_v32_multiformat.jsonl`](datasets/golden_dataset_v32_multiformat.jsonl): 18 multi-format samples covering regulatory PDFs, tabular numeric queries, OCR visual docs, and refusal traps aligned with `data/real_kb_manifest.json`.
  - [`datasets/v322_conversation_scenarios.jsonl`](datasets/v322_conversation_scenarios.jsonl): 300 human-reviewed bilingual scenarios across 14 categories (`198` `dev`, `102` `held_out`, `260` unique semantic groups with zero cross-split paraphrase leakage, covering all `R001` to `R051` regression cases).
  - [`datasets/v322_control_fixtures.jsonl`](datasets/v322_control_fixtures.jsonl): 12 balanced EN/BM/mixed positive and adversarial negative control fixtures (wrong citation, wrong answer with right filename, wrong page, cross-doc page mismatch, reversed inequality `<=` vs `>=`, missing context, appropriate refusal, false refusal, contradictory evidence, hallucinated trap).
  - [`examples/generic_dataset.jsonl`](examples/generic_dataset.jsonl) & [`examples/generic_recorded_trace.jsonl`](examples/generic_recorded_trace.jsonl): Domain-neutral standalone smoke fixtures.

---

## 3. Verified OpenRouter Decision Model Pricing (`2026-12-21`)

| Model ID | Dated Snapshot | Accepted Types | Input USD / 1M | Output USD / 1M | Context Window |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `google/gemini-decision-2` | `google/gemini-decision-2-20261215` | `noul`, `choice`, `score` | `$0.10` | `$0.00` | `262,144` |
| `typesafe/jev-1.16` | `typesafe/jev-1.16-20261216` | `noul`, `choice`, `score`, `box` | `$0.021` (50% promo off `$0.042`) | `$0.00` | `262,144` |
| `typesafe/jev-1.14` | `typesafe/jev-1.14-20261014` | `noul`, `choice`, `score`, `box` | `$0.042` | `$0.00` | `262,144` |

*(Source: live public `GET https://openrouter.ai/api/v1/models?output_modalities=all` on `2026-12-21`. Billing prefers provider-reported `usage.cost` when returned; otherwise reports `cost_source="estimated_pricing"`.)*

---

## 4. Running Tests & Benchmarks

```bash
# Unit, contract, OpenRouter v1, metric-integrity & 300-scenario validation suite (42 tests, zero paid keys)
ruff check eval_harness tests
pytest tests -q

# Air-gapped 3-way local evaluation (Local NLI + Ollama Qwen3.8 + Confidence Cascade)
python -m eval_harness.runner \
  --dataset datasets/golden_dataset.jsonl \
  --runs 3 \
  --target-url http://localhost:8000 \
  --inference-mode LOCAL_ONPREM \
  --judges all_local

# Explicit cloud comparisons via OpenRouter Decisions API v1 (requires OPENROUTER_API_KEY + DEEPSEEK_API_KEY)
python -m eval_harness.runner \
  --dataset datasets/golden_dataset_v32_multiformat.jsonl \
  --runs 3 \
  --trace-file path/to/recorded_traces.jsonl \
  --judges gemini_decision_2,jev_1_16,cascade_gemini_deepseek,cascade_jev_deepseek \
  --llm-backend deepseek
```

Available explicit `--judges` selectors: `local_nli`, `jev_1_16` (`typesafe_jev_1_16`), `gemini_decision_2` (`gemini_decisions`), `decision_model`, `llm_as_judge` (`deepseek`), `cascade`, `cascade_gemini_deepseek`, `cascade_jev_deepseek`, `cascade_nli_deepseek`, `typesafe_jev` (legacy `/chat/completions`), `google_gemini_direct` (legacy direct Google opt-in), `all_local`, `all_cloud`, and `legacy`.
