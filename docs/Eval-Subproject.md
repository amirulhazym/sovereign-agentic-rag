# Evaluation Pipeline Specification (`eval/`)

> **Design Goal:** A standalone, reproducible **evaluation pipeline** that replaces the brittle 2025 Jupyter RAGAs notebook from `malay-qa-bot-rag` and measures, with empirical metrics, whether a fast discriminative decision model can replace or reduce calls to an expensive generative LLM judge.
> **Vocabulary:** Canonical terms follow [GLOSSARY.md](../GLOSSARY.md). Setup and CLI recipes live in [eval/README.md](../eval/README.md).
> **Naming Note:** The Python import package remains `eval/eval_harness/` so imports and `python -m eval_harness.runner` stay stable; all prose, CI labels, and docs say **evaluation pipeline**, **evaluation cascade**, or **evaluation suite**.

---

## 1. Standalone Decoupled Architecture

`eval/` maintains its own `pyproject.toml` and `requirements.txt` and runs as an independent CLI process:

1. **Memory Isolation:** Verifier weights (`onnxruntime`, `tokenizers`, and `mDeBERTa-v3` ONNX) load only inside `eval/.venv`, never inside the live `backend/` API container on 16 GB hosts.
2. **Target Independence:** The pipeline reaches the system under test exclusively through `RAGTargetAdapter` (`HTTPTargetAdapter` or `RecordedTraceTargetAdapter`), so any HTTP RAG service can be benchmarked without importing `backend/`.

```mermaid
flowchart TD
    DS["datasets/*.jsonl<br/>EvalSample rows"] --> Runner["eval_harness.runner (CLI)"]
    Runner --> TA{"RAGTargetAdapter"}
    TA -->|"HTTPTargetAdapter<br/>POST /api/v1/chat/stream"| API["sovereign-agentic-rag API"]
    TA -->|"RecordedTraceTargetAdapter<br/>JSONL replay"| Trace["saved RAGOutput traces"]
    TA -->|"RAGOutput"| Judges

    subgraph Judges["BaseJudgeEvaluator.evaluate(sample, output) -> JudgeVerdict"]
        S1["System 1 (Fast / Cheap)<br/>DecisionModelAsJudge (OpenRouter JEV-1.16 | Gemini Decision 2 | Local ONNX NLI)"]
        S2["System 2 (Generative)<br/>LLMAsAJudge (OpenAI-compat | Anthropic | Gemini | Ollama)"]
        Casc["ConfidenceCascadeEvaluator<br/>accept System 1 if confidence >= threshold, else escalate to System 2"]
        S1 --> Casc
        S2 --> Casc
    end

    Judges --> Metrics["metrics.py<br/>p50/p95 latency | cost | per-sample StdDev | Cohen's Kappa"]
    Metrics --> Reports["reports/*.md + *.json"]
```

---

## 2. Core Data Contracts (`eval_harness/schemas.py`)

```python
class EvalSample(BaseModel):
    id: str
    collection: str
    language: Literal["en", "ms", "mixed"]
    query_type: Literal[
        "factual", "table_lookup", "tabular_numeric", "ocr_visual",
        "multi_doc_compare", "acronym_clause", "unanswerable_refusal",
    ]
    question: str
    ground_truth_answer: str
    expected_citations: list[ExpectedCitation]   # doc_id + page
    ground_truth_contexts: list[str]

class RAGOutput(BaseModel):
    sample_id: str
    answer: str
    retrieved_contexts: list[str]
    citations: list[str]
    refusal_triggered: bool
    target_latency_ms: float
    cache_hit_tokens: int = 0

class JudgeVerdict(BaseModel):
    sample_id: str
    judge_name: str
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    context_precision: float | None = None
    refusal_accuracy: float | None = None
    composite_score: float
    decision: Literal["PASS", "FAIL"]
    confidence: float = 1.0
    escalated: bool = False
    stage1_judge: str | None = None
    stage2_judge: str | None = None
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    rationale: str | None = None
```

- **Composite & Decision (`build_verdict()`):** `composite_score = (faithfulness + answer_relevancy + context_recall) / 3`; `decision = PASS` when `composite_score >= pass_threshold` (default `0.70`).
- **`unanswerable_refusal` Handling:** Correct refusal on a trap scores `1.0` across dimensions; fabricating an answer on a trap scores `0.0`.

---

## 3. Provider-Agnostic Judge Implementations (`R4`)

| Judge Class | Stage | Backends | Notes |
| :--- | :--- | :--- | :--- |
| **`LLMAsAJudge`** (`LLM-as-a-Judge`) | System 2 | `openai_compatible`, `anthropic`, `gemini`, `ollama` | Structured JSON output. Defaults: DeepSeek `deepseek-flash` (resolves to `DeepSeek-V4.1-Flash-1214`), `claude-3-5-haiku-latest`, `gemini-2.5-flash`, and local Ollama `Qwen3.8-4B-Distill`. |
| **`DecisionModelAsJudge`** (`DecisionModel-as-a-Judge`) | System 1 | `openrouter_decisions`, `gemini_decisions`, `local_nli` | OpenRouter native Decisions API (`POST https://openrouter.ai/api/v1/decisions` with `typesafe/jev-1.16`), Google Gemini `v1beta` (`gemini-decision-2`), or air-gapped local ONNX NLI (`local_nli`). |
| **`LocalNLIVerifier`** | System 1 (Air-Gapped) | ONNX `Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (or `lexical` smoke backend) | `$0` API cost, zero token generation, deterministic (`StdDev 0.000`). Re-exported in `jev_judge.py` for backward compatibility. |
| **`ConfidenceCascadeEvaluator`** | Cascade | Any System 1 + Any System 2 | Accepts System 1 when `confidence >= cascade_threshold` (default `0.85`); escalates only uncertain items to System 2 (`arXiv:2609.26550`). |
| **`DeepSeekLLMJudge` / `TypeSafeJEVEvaluator`** | Legacy `v3.1` | DeepSeek / Ollama / OpenRouter | Kept for reproducing historical `v3.1` reports (`v3.2` prefers `LLMAsAJudge` and `DecisionModelAsJudge`). |

### 3.1 Why Direct Structured-JSON Scoring Came Before Upstream `ragas`

In the 2025 `malay-qa-bot-rag` project, running upstream `ragas` across full knowledge bases on free-tier APIs hit RPM/TPM limits across both generator and evaluator calls alongside unthrottled batch execution, causing partial call failures that surfaced as `NaN` scores and `IndexError` on empty parsed lists. Direct structured-JSON scoring (`LLMAsAJudge`) and decision endpoints (`DecisionModelAsJudge`) were built first for deterministic schema control, token/cost telemetry, and rate-limit resilience; a retry-aware upstream `ragas` adapter remains planned.

### 3.2 Local NLI Algorithm (Zero Token Generation)

1. **Faithfulness:** Split the answer into sentences (stripping citation tags); for each sentence, take the maximum entailment probability over retrieved contexts (entailment vs contradiction); average across sentences.
2. **Answer Relevancy:** Score `(question, answer)` as `1 - P(contradiction)`.
3. **Context Recall:** Split `ground_truth_answer` into reference clauses; take max entailment over retrieved contexts; average across clauses.

---

## 4. Datasets & Honest Baseline Interpretation

| Dataset | Rows | Coverage |
| :--- | :---: | :--- |
| `datasets/golden_dataset.jsonl` | `36` | `it_infra_sops` (`15`) + `malaysian_enterprise_policy` (`21`); `18` en, `9` ms, `9` mixed; includes `6` `unanswerable_refusal` traps. |
| `datasets/golden_dataset_v32_multiformat.jsonl` | `18` | `my_regulatory_employment`, `ai_engineering_reference`, `structured_data_visual_ocr` (`6` each) targeting `data/real_kb_manifest.json` including `tabular_numeric` and `ocr_visual`. |
| `datasets/v322_conversation_scenarios.jsonl` | `300` | 14 categories (`198` `dev`, `102` `held_out`, `260` unique semantic groups with zero cross-split paraphrase leakage, covering all `R001` to `R051` regression cases) evaluated over HTTP via `eval_harness/v322_suite.py` (zero `backend/` imports). |

- **Historical `v3.1` Reports (`eval/reports/benchmark_report_v31*.{md,json}`):** Generated `2026-12-09` (12 stratified samples, 3 runs, threshold `0.70`) when `deepseek-flash` resolved to `DeepSeek-V4.1-Flash-1017`. They have not been regenerated on `DeepSeek-V4.1-Flash-1214`.
- **Kappa Caveat:** `Cohen's Kappa = 1.0000` occurred because all 12 baseline outputs passed under every judge; measuring true disagreement sensitivity requires adding intentionally failing outputs.
- **`v3.2.2` Local Conversational & Real ONNX Benchmark (`n=68` real ONNX + `n=265` HTTP routing):** Evaluated like-for-like (`5bda048` vs `v3.2.2`, `$0.00` billed with stubbed LLM generation). Real ONNX action accuracy improved from `38.24%` to `86.76%` (`96.00%` on `n=25` held-out), false-direct rate dropped from `18.18%` (`6/33`) to `0.00%` (`0/33`), paired `"Hi, "` flips dropped from `9/12` to `0/12`, Recall@3 improved from `42.42%` to `51.52%`, citation support rose from `51.52%` to `72.73%`, read-only upload-CTA violations dropped from `29` to `0`, and warm `p50` latency dropped from `8,829 ms` to `3,591 ms`.
- **Contract-Verified `v3.2.2` Suite:** `DecisionModelAsJudge`, non-DeepSeek `LLMAsAJudge` adapters, and the 300-scenario dataset validator + HTTP metrics engine are verified via `30/30` unit/HTTP-contract tests (`eval/tests/`); live paid runs require user API keys.
