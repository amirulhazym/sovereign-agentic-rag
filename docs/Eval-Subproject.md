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
    evidence_source: Literal[
        "cited_sources", "retrieval_candidates", "reranked_candidates",
        "ground_truth_fixture", "mixed", "unknown",
    ] = "unknown"
    retrieval_candidates: list[dict[str, Any]] = Field(default_factory=list)
    reranked_candidates: list[dict[str, Any]] = Field(default_factory=list)
    citation_records: list[dict[str, Any]] = Field(default_factory=list)
    cost_source: Literal["provider_reported", "estimated_pricing", "zero_local", "unknown"] = "unknown"

class JudgeVerdict(BaseModel):
    sample_id: str
    judge_name: str
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    context_precision: float | None = None
    refusal_accuracy: float | None = None
    answer_correctness: float | None = None
    citation_entailment: float | None = None
    composite_score: float
    decision: Literal["PASS", "FAIL"]
    model_decision: Literal["PASS", "FAIL"] | None = None
    overall_pass_prob: float | None = None
    confidence: float = 1.0
    model_confidence: float | None = None
    policy_override_applied: bool = False
    escalated: bool = False
    stage1_judge: str | None = None
    stage2_judge: str | None = None
    stage1_confidence: float | None = None
    stage1_cost_usd: float | None = None
    stage2_cost_usd: float | None = None
    escalation_reason: str | None = None
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    provider_reported_cost_usd: float | None = None
    cost_source: Literal["provider_reported", "estimated_pricing", "zero_local", "unknown"] = "unknown"
    model_id_returned: str | None = None
    rationale: str | None = None
    decision_details: dict[str, Any] = Field(default_factory=dict)
```

- **Composite & Decision (`build_verdict()`):** `composite_score = (faithfulness + answer_relevancy + context_recall) / 3`; `decision = PASS` when `composite_score >= pass_threshold` (default `0.70`).
- **`unanswerable_refusal` Handling:** Correct refusal on a trap scores `1.0` across dimensions with `policy_override_applied=True` and `model_confidence=None` (never inventing a synthetic calibrated model confidence); fabricating an answer on a trap forces `FAIL` (`0.0`).

---

## 3. Provider-Agnostic Judge Implementations (`R4` & `v3.2.2` Extension)

| Judge Class | Stage | Backends | Notes |
| :--- | :--- | :--- | :--- |
| **`LLMAsAJudge`** (`LLM-as-a-Judge`) | System 2 | `openai_compatible`, `anthropic`, `gemini`, `ollama` | Structured JSON output with zero silent context truncation. Defaults: DeepSeek `deepseek-flash` (`DeepSeek-V4.1-Flash-1214`), `claude-3-5-haiku-latest`, `gemini-2.5-flash`, and local Ollama `Qwen3.8-4B-Distill`. |
| **`DecisionModelAsJudge`** (`DecisionModel-as-a-Judge`) | System 1 | `openrouter_decisions`, `gemini_decisions`, `local_nli`, `google_gemini_direct` (legacy opt-in) | Uses native OpenRouter Decisions API v1 (`POST https://openrouter.ai/api/v1/decisions`, `OPENROUTER_API_KEY`) for both `typesafe/jev-1.16` (`$0.021/1M` promo, `$0.042/1M` regular) and `google/gemini-decision-2` (`$0.10/1M` in, `$0.00` out). Two isolated calls per sample separate evidence-only faithfulness from reference-grounded recall/precision/correctness. Fails closed on `type: "refusal"` or malformed envelopes. |
| **`LocalNLIVerifier`** | System 1 (Air-Gapped) | ONNX `Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (or `lexical` smoke backend) | `$0` API cost (`cost_source="zero_local"`), zero token generation, lazy `numpy`/`onnxruntime` import so cloud-only installs stay slim, deterministic (`StdDev 0.000`). |
| **`ConfidenceCascadeEvaluator`** | Cascade | Any System 1 + Any System 2 | Gates strictly on calibrated `model_confidence` (never policy-inflated scores); tracks `stage1_confidence`, `stage1_cost_usd`, `stage2_cost_usd`, and `escalation_reason`; propagates Stage-1 errors without billing Stage-2. |
| **`DeepSeekLLMJudge` / `TypeSafeJEVEvaluator`** | Legacy `v3.1` | DeepSeek / Ollama / OpenRouter `/chat/completions` | Kept strictly for reproducing historical `v3.1` reports (`v3.2.2` uses `LLMAsAJudge` and `DecisionModelAsJudge`). |

### 3.0 OpenRouter Decisions API v1 Contract (Verified `2026-12-21`)

- **Endpoint:** `POST https://openrouter.ai/api/v1/decisions` with `Authorization: Bearer $OPENROUTER_API_KEY`
- **Request:** `{"model": "google/gemini-decision-2" | "typesafe/jev-1.16", "state": {...}, "questions": {"<key>": {"type": "noul" | "choice" | "score", "instructions": "...", "criteria": ...}}}`
- **Response:** `{"id", "model", "provider", "answers": {"<key>": {...}}, "usage": {"input_tokens", "output_tokens", "cost"}}` (reads `input_tokens`/`output_tokens`, NOT `prompt_tokens`/`completion_tokens`).
- **Two-Call Isolation:**
  - Call 1 (`evidence_only`): passes `question`, `answer`, `retrieved_contexts`, `citations`, `refusal_triggered` (NO ground truth) to grade `faithfulness`, `answer_relevancy`, `citation_entailment`, and `overall_verdict`.
  - Call 2 (`reference_grounded`): adds `ground_truth_answer` and `ground_truth_contexts` to grade `context_recall`, `context_precision`, and `answer_correctness`.

### 3.1 Why Direct Structured-JSON Scoring Came Before Upstream `ragas`

In the 2025 `malay-qa-bot-rag` project, running upstream `ragas` across full knowledge bases on free-tier APIs hit RPM/TPM limits across both generator and evaluator calls alongside unthrottled batch execution, causing partial call failures that surfaced as `NaN` scores and `IndexError` on empty parsed lists. Direct structured-JSON scoring (`LLMAsAJudge`) and decision endpoints (`DecisionModelAsJudge`) were built first for deterministic schema control, token/cost telemetry, and rate-limit resilience; a retry-aware upstream `ragas` adapter remains planned.

### 3.2 Local NLI Algorithm (Zero Token Generation)

1. **Faithfulness:** Split the answer into sentences (stripping citation tags); for each sentence, take the maximum entailment probability over retrieved contexts (entailment vs contradiction); average across sentences.
2. **Answer Relevancy:** Score `(question, answer)` as `1 - P(contradiction)`.
3. **Context Recall:** Split `ground_truth_answer` into reference clauses; take max entailment over retrieved contexts; average across clauses.

---

## 4. Datasets, Control Fixtures & Honest Baseline Interpretation

| Dataset | Rows | Coverage |
| :--- | :---: | :--- |
| `datasets/golden_dataset.jsonl` | `36` | `it_infra_sops` (`15`) + `malaysian_enterprise_policy` (`21`); `18` en, `9` ms, `9` mixed; includes `6` `unanswerable_refusal` traps. |
| `datasets/golden_dataset_v32_multiformat.jsonl` | `18` | `my_regulatory_employment`, `ai_engineering_reference`, `structured_data_visual_ocr` (`6` each) targeting `data/real_kb_manifest.json` including `tabular_numeric` and `ocr_visual`. |
| `datasets/v322_conversation_scenarios.jsonl` | `300` | 14 categories (`198` `dev`, `102` `held_out`, `260` unique semantic groups with zero cross-split paraphrase leakage, covering all `R001` to `R051` regression cases) evaluated over HTTP via `eval_harness/v322_suite.py` (zero `backend/` imports). |
| `datasets/v322_control_fixtures.jsonl` | `12` | Balanced EN/BM/mixed positive and adversarial negative fixtures testing unrelated citations, wrong answer with correct filename, wrong page, cross-doc page mismatch, reversed inequality (`<=` vs `>=`), missing context, appropriate refusal, false refusal, contradictory evidence, and hallucinated traps. |
| `examples/generic_dataset.jsonl` + `examples/generic_recorded_trace.jsonl` | `2` | Domain-neutral recorded-trace fixtures verifying standalone portability outside the repository. |

- **Metric Integrity Note on Earlier `v3.2.2` Reports:** In the initial `v3.2.2` stubbed-LLM benchmark (`5bda048` vs `v3.2.2`), labels reported as `Recall@3` (`42.42%` -> `51.52%`) and `Citation Support` (`51.52%` -> `72.73%`) actually measured **final returned citation hits** (`citation_hit_at_k`) and **expected filename presence** (`citation_filename_match`) from SSE `citations` frames (`evidence_source="cited_sources"`). Those historical figures are preserved unchanged, while `v322_suite.py` now reports `citation_hit_at_k`, `doc_page_exact_match` (fixing cross-document page pairing), `citation_filename_match`, `citation_identifier_valid`, `citation_coverage`, and sets `retrieval_recall_at_k=None`, `rerank_recall_at_k=None`, `citation_entailment=None`, and `billed_cost_usd=None` unless raw candidate lists or provider-reported costs are supplied.
- **Historical `v3.1` Reports (`eval/reports/benchmark_report_v31*.{md,json}`):** Generated `2026-12-09` (12 stratified samples, 3 runs, threshold `0.70`) when `deepseek-flash` resolved to `DeepSeek-V4.1-Flash-1017`. They have not been regenerated on `DeepSeek-V4.1-Flash-1214`.
- **Kappa Caveat:** `Cohen's Kappa = 1.0000` occurred because all 12 baseline outputs passed under every judge; measuring true disagreement sensitivity requires running decision models over the new adversarial `v322_control_fixtures.jsonl`.
- **Offline Lexical Control Baseline (`12` Fixtures):** `LocalNLIVerifier(lexical-deterministic)` matched `11/12` expected PASS/FAIL outcomes; `ctrl_pos_en` (`RPO <= 5`, `RTO <= 15`) and `ctrl_neg_reversed_ineq` (`RPO >= 5`, `RTO >= 15`) scored identically (`0.676`), demonstrating empirically why semantic/decision models are needed to detect reversed inequalities and subtle numeric contradictions.
- **Standalone & Contract Verification (`42/42` Tests):** `DecisionModelAsJudge` (native OpenRouter Decisions API v1, 2-call isolation, refusal fail-closed, no synthetic fallbacks), `ConfidenceCascadeEvaluator` (strict `--decision-backend` selection, calibrated confidence gating), metric attribution, standalone copy execution (`eval/` only, zero `backend/`), and the 300-scenario validator are verified offline via `42/42` tests (`eval/tests/`). Live paid OpenRouter benchmarks remain pending explicit owner API budget approval.
