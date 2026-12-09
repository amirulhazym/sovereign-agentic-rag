# Evaluation Sub-Project Specification (`eval/`): `LLM-as-a-Judge` vs. `JEV-as-a-Judge`

> **Design Goal:** A standalone-capable, reproducible evaluation harness that replaces `malay-qa-bot-rag`'s brittle Jupyter RAGAs notebook (`03-Evaluation-Framework.ipynb`) and empirically tests whether a fast, `$0`, deterministic discriminative verifier (**`JEVJudge`**) can rival or augment a generative **`LLMJudge`**.  
> **Vocabulary:** Canonical terms follow [GLOSSARY.md](../GLOSSARY.md).

---

## 1. Standalone Decoupled Architecture

The `eval/` package maintains its own `eval/pyproject.toml` and executes as an independent CLI process. Keeping `eval/` decoupled from `backend/` delivers two architectural guarantees:
1. **16GB RAM Protection:** Local `JEVJudge` verifier weights load only during offline evaluation runs and never compete with Ollama or FastEmbed inside the live `backend/` API container.
2. **Universal `RAGTargetAdapter` Seam:** Evaluators interact with the RAG system solely through `RAGTargetAdapter` (`HTTPTargetAdapter` calling `POST /api/v1/chat/stream` or a replayable JSONL trace adapter), making `eval/` portable to `v1`/`v2` baselines or any external RAG service.

```text
eval/datasets/golden_dataset.jsonl
        │
        ▼
┌───────────────────┐     HTTP SSE / Trace     ┌────────────────────────────┐
│  RAGTargetAdapter │ ◄──────────────────────► │  sovereign-agentic-rag API │
└─────────┬─────────┘                          └────────────────────────────┘
          │ produces RAGOutput (answer, retrieved_contexts, citations, latency)
          ▼
┌──────────────────────────────────────────┐
│     BaseJudgeEvaluator (Unified Seam)    │
│  evaluate(sample, output) -> JudgeVerdict│
└──────────────┬──────────────┬────────────┘
               │              │
      ┌────────▼──────┐  ┌────▼─────────────┐
      │   LLMJudge    │  │     JEVJudge     │
      │ (DeepSeek /   │  │ (Local NLI /     │
      │ Qwen3.8 JSON) │  │  Cross-Encoder)  │
      └────────┬──────┘  └────┬─────────────┘
               └──────┬───────┘
                      ▼
       eval/reports/benchmark_report.{md,json}
   (Latency, Cost $, Variance StdDev, Cohen's Kappa)
```

---

## 2. Core Data Contracts & `BaseJudgeEvaluator` Seam

### 2.1 `EvalSample` (`golden_dataset.jsonl` Row Schema)
```python
class ExpectedCitation(BaseModel):
    doc_id: str
    page: int

class EvalSample(BaseModel):
    id: str
    collection: Literal["it_infra_sops", "malaysian_enterprise_policy"]
    language: Literal["en", "ms", "mixed"]
    query_type: Literal[
        "factual",
        "table_lookup",
        "multi_doc_compare",
        "acronym_clause",
        "unanswerable_refusal",
    ]
    question: str
    ground_truth_answer: str
    expected_citations: list[ExpectedCitation]
    ground_truth_contexts: list[str]
```

### 2.2 `RAGOutput` (Collected by `RAGTargetAdapter`)
```python
class RAGOutput(BaseModel):
    sample_id: str
    answer: str
    retrieved_contexts: list[str]
    citations: list[str]
    refusal_triggered: bool
    target_latency_ms: float
    cache_hit_tokens: int = 0
```

### 2.3 `JudgeVerdict` & `BaseJudgeEvaluator`
```python
class JudgeVerdict(BaseModel):
    sample_id: str
    judge_name: str
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0)
    context_recall: float = Field(ge=0.0, le=1.0)
    composite_score: float = Field(ge=0.0, le=1.0)
    decision: Literal["PASS", "FAIL"]
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    rationale: str | None = None

class BaseJudgeEvaluator(ABC):
    name: str

    @abstractmethod
    async def evaluate(
        self,
        sample: EvalSample,
        output: RAGOutput,
        pass_threshold: float = 0.70,
    ) -> JudgeVerdict:
        """Grade a single RAG output across the 3 standardized metrics."""
```

- **Composite Score & Binary Decision:**
  `composite_score = (faithfulness + answer_relevancy + context_recall) / 3.0`  
  `decision = "PASS" if composite_score >= pass_threshold else "FAIL"`
- **`unanswerable_refusal` Trap Handling:** When `sample.query_type == "unanswerable_refusal"`, faithful behavior requires `output.refusal_triggered == True` (or explicit refusal semantics with zero fabricated claims) rather than guessing; hallucinations on trap queries score `faithfulness = 0.0`.

---

## 3. Judge Implementations

### 3.1 Judge 1: `LLMJudgeEvaluator` (`LLM-as-a-Judge`)
- **Backends:** OpenAI-compatible client targeting DeepSeek (`deepseek-flash` / `DeepSeek-V4.1-Flash-1017`, `temperature=0.0`, `response_format={"type": "json_object"}`) or local Ollama (`hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M` / `Qwen3.8-9B-Distill-GGUF:Q4_K_M` via `LOCAL_LLM_MODEL` with `"think": false` + `<think>` stripping).
- **Prompt Structure:** Static system grading rubric ($\ge 1,024$ tokens for DeepSeek prefix caching) followed by dynamic `(question, ground_truth_answer, retrieved_contexts, answer)` payload.
- **Metrics Scored:**
  1. **Faithfulness:** Fraction of factual claims in `output.answer` strictly supported by `output.retrieved_contexts`.
  2. **Answer Relevancy:** Degree to which `output.answer` directly and completely addresses `sample.question` in the expected language.
  3. **Context Recall:** Fraction of statements in `sample.ground_truth_answer` / `ground_truth_contexts` present within `output.retrieved_contexts`.
- **Telemetry:** Extracts exact `prompt_tokens`, `completion_tokens`, and `prompt_cache_hit_tokens` from API usage metadata to compute `estimated_cost_usd`.

### 3.2 Judge 2: `JEVJudgeEvaluator` (Local ONNX NLI Proxy vs. True TypeSafe JEV)
- **Architectural Clarification (Air-Gapped Proxy vs. 2026 Literature):**
  - **Current `v3.0` Implementation (`eval/eval_harness/judges/jev_judge.py`):** Runs a lazy-loaded, 100% air-gapped discriminative NLI verifier via `onnxruntime` + `tokenizers` (`ONNXMultilingualNLIBackend`, default `Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, `max_length=512`, plus `LexicalDiscriminativeBackend` for offline smoke checks). It generates zero tokens (`$0.00` cost, `StdDev == 0.000`, `293 ms` median on CPU vs. `20,051 ms` for `LLMJudge(ollama)`).
  - **Comparison to True TypeSafe **Jev** (*"JEV-as-a-Judge: Accept When Confident, Escalate When Unsure"*, [`arXiv:2609.26550`](https://arxiv.org/abs/2609.26550), OpenRouter Decisions API, Langfuse):** True Jev is a non-autoregressive **"System One"** decision model (`ModernBERT-large` + RLCD) that evaluates structured `state` against typed `Noul` / `Choice` / `Score` / `Box` questions in one parallel forward pass (`~152 ms`, calibrated probability distributions), enabling a **confidence-gated cascade** (accept confident verdicts cheaply; escalate only low-confidence edge cases to frontier LLM judges). Our local `mDeBERTa-v3` NLI backend intentionally serves as the air-gapped `$0` on-prem proxy under the same `BaseJudgeEvaluator` seam, while **`v3.1`** plans to split `LocalNLIVerifier` cleanly from a cloud/hybrid `TypeSafeJEVEvaluator` + `CascadingJudgeEvaluator`.
- **Deterministic Local NLI Algorithm (Zero Token Generation):**
  1. **Faithfulness (Sentence-Level Entailment):** Split `output.answer` (stripping `[doc_id:pX]` citation tags) into atomic sentences $S = [s_1, \dots, s_m]$. For each sentence $s_i$, compute NLI probability $P(\text{entailment} \mid \text{premise}=\text{contexts}, \text{hypothesis}=s_i)$ normalized over $\{\text{entailment}, \text{contradiction}\}$ (max across individual context chunks). Average across all claims.
  2. **Answer Relevancy (Discriminative Query-Answer Scoring):** Score $(sample.question, output.answer)$ via `1 - P(contradiction)` (or sigmoid for 1-logit cross-encoders).
  3. **Context Recall (Reference Coverage):** Split `sample.ground_truth_answer` into reference clauses $R = [r_1, \dots, r_k]$; for each $r_j$, compute $\max_{c \in \text{retrieved\_contexts}} P(\text{entailment} \mid c, r_j)$ and average across $R$.
- **Measured CPU Properties:** `$0.00` API cost, deterministic (`StdDev == 0.000` across repeated runs), and ~`293 ms` P50 post-load latency (`100%` agreement / `Kappa: 1.0000` on stratified 6×3 live smoke benchmark).

---

## 4. Golden Dataset Specification (`eval/datasets/golden_dataset.jsonl`)

The curated golden dataset contains **36 bilingual samples** covering:
- **Collection A (`it_infra_sops`, 15 samples):** Hardware specs (`table_lookup`), NVMe/RAID error codes (`acronym_clause`), multi-step maintenance SOPs (`factual`), cross-runbook comparisons (`multi_doc_compare`), and out-of-scope traps (`unanswerable_refusal`).
- **Collection B (`malaysian_enterprise_policy`, 21 samples):** Balanced across pure English (`en`), Bahasa Melayu (`ms`), and Malaysian workplace code-switching (`mixed`, e.g., *"Apa prosedur tuntutan OT kalau kerja public holiday?"*), plus `unanswerable_refusal` traps.

### Sample JSONL Line
```json
{"id":"pol_mix_001","collection":"malaysian_enterprise_policy","language":"mixed","query_type":"acronym_clause","question":"Apa prosedur tuntutan OT kalau non-executive staf kerja pada public holiday?","ground_truth_answer":"Pekerja bukan eksekutif yang bertugas pada hari kelepasan am layak menuntut bayaran 2.0x gaji sejam atau cuti gantian tertakluk kepada kelulusan bertulis pengurus bahagian dalam tempoh 7 hari bekerja melalui portal HRIS.","expected_citations":[{"doc_id":"hr_employment_and_overtime_policy_my","page":2}],"ground_truth_contexts":["Kerja Pada Hari Kelepasan Am (Public Holiday): Pekerja kategori bukan eksekutif yang diarahkan bertugas pada hari kelepasan am layak menuntut sama ada bayaran pada kadar 2.0x gaji sejam atau memilih cuti gantian (replacement leave), tertakluk kepada kelulusan bertulis pengurus bahagian dalam tempoh 7 hari bekerja melalui portal HRIS."]}
```

---

## 5. Side-by-Side Benchmark Report & Formulas

Running `python -m eval_harness.runner --dataset datasets/golden_dataset.jsonl --runs 3` executes both judges across `N=3` iterations per sample and produces `eval/reports/benchmark_report.md` and `.json`:

| Benchmark Dimension | Metric Definition |
| :--- | :--- |
| **Judge Latency (ms)** | `mean`, `p50`, and `p95` evaluation duration per sample in milliseconds |
| **API Token Cost ($)** | Sum of `(prompt_tokens * input_rate + completion_tokens * output_rate)` minus cache-hit savings (`$0.00` for `JEVJudge`) |
| **Score Variance / Determinism** | Mean sample standard deviation $\sigma$ of `composite_score` across `--runs 3` iterations (`0.000` expected for `JEVJudge`) |
| **Raw Agreement Rate (%)** | Fraction of samples where `LLMJudge.decision == JEVJudge.decision` (`PASS`/`FAIL`) |
| **Cohen's Kappa ($\kappa$)** | Chance-corrected agreement: $\kappa = \frac{p_o - p_e}{1 - p_e}$, where $p_o$ is observed agreement and $p_e$ is expected chance agreement |

### Under the Hood: Mengapa Perbandingan Ini Penting?
Dalam projek `v2`, `03-Evaluation-Framework.ipynb` hanya mengira purata markah RAGAs tanpa menyedari dua kelemahan besar *Generative Judge*: (1) lambat & berisiko pulangkan `NaN`/`IndexError`, dan (2) markah boleh berubah bila diulang. Dengan membandingkan **`LLMJudge`** menentang **`JEVJudge`** di bawah satu *interface* `BaseJudgeEvaluator`, anda membuktikan secara saintifik bila model pengesah pantas berharga `$0` boleh menggantikan LLM dalam *CI/CD regression gate*.
