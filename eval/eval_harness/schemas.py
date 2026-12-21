"""Pydantic v2 contracts and JSONL loader for the decoupled evaluation pipeline."""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ExpectedCitation(BaseModel):
    """Ground-truth source citation expected for an answerable EvalSample."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(min_length=1)
    page: int = Field(ge=1)


class EvalSample(BaseModel):
    """Single curated bilingual benchmark case in golden_dataset.jsonl."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    collection: str = Field(min_length=2)
    language: Literal["en", "ms", "mixed"]
    query_type: Literal[
        "factual",
        "table_lookup",
        "tabular_numeric",
        "ocr_visual",
        "multi_doc_compare",
        "acronym_clause",
        "unanswerable_refusal",
    ]
    question: str = Field(min_length=1)
    ground_truth_answer: str = Field(min_length=1)
    expected_citations: list[ExpectedCitation]
    ground_truth_contexts: list[str]


class RAGOutput(BaseModel):
    """Normalized response collected from any RAGTargetAdapter."""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    answer: str
    retrieved_contexts: list[str]
    citations: list[str]
    refusal_triggered: bool
    target_latency_ms: float = Field(ge=0.0)
    cache_hit_tokens: int = Field(default=0, ge=0)
    evidence_source: Literal[
        "cited_sources",
        "retrieval_candidates",
        "reranked_candidates",
        "ground_truth_fixture",
        "mixed",
        "unknown",
    ] = "unknown"
    retrieval_candidates: list[dict[str, Any]] = Field(default_factory=list)
    reranked_candidates: list[dict[str, Any]] = Field(default_factory=list)
    citation_records: list[dict[str, Any]] = Field(default_factory=list)
    cost_source: Literal["provider_reported", "estimated_pricing", "zero_local", "unknown"] = (
        "unknown"
    )


class JudgeVerdict(BaseModel):
    """Standardized verdict produced by every BaseJudgeEvaluator (v3.1/v3.2.2 + Cascade)."""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    judge_name: str
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0)
    context_recall: float = Field(ge=0.0, le=1.0)
    context_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    refusal_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_correctness: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_entailment: float | None = Field(default=None, ge=0.0, le=1.0)
    composite_score: float = Field(ge=0.0, le=1.0)
    decision: Literal["PASS", "FAIL"]
    model_decision: Literal["PASS", "FAIL"] | None = None
    overall_pass_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    model_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    policy_override_applied: bool = False
    policy_reason: str | None = None
    gate_mode: str | None = None
    gate_score: float | None = Field(default=None, ge=0.0, le=1.0)
    escalated: bool = False
    stage1_judge: str | None = None
    stage2_judge: str | None = None
    stage1_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    stage1_cost_usd: float | None = Field(default=None, ge=0.0)
    stage2_cost_usd: float | None = Field(default=None, ge=0.0)
    escalation_reason: str | None = None
    latency_ms: float = Field(ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    provider_reported_cost_usd: float | None = Field(default=None, ge=0.0)
    cost_source: Literal["provider_reported", "estimated_pricing", "zero_local", "unknown"] = (
        "unknown"
    )
    model_id_returned: str | None = None
    rationale: str | None = None
    decision_details: dict[str, Any] = Field(default_factory=dict)


def load_golden_dataset(path: Path) -> list[EvalSample]:
    """Read and validate JSONL evaluation samples, rejecting duplicate IDs."""
    if not path.is_file():
        raise FileNotFoundError(f"Golden dataset not found: {path}")

    samples: list[EvalSample] = []
    seen_ids: set[str] = set()
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            sample = EvalSample.model_validate_json(stripped)
        except Exception as exc:
            raise ValueError(f"Invalid EvalSample on line {line_no} of {path}: {exc}") from exc
        if sample.id in seen_ids:
            raise ValueError(f"Duplicate sample id '{sample.id}' on line {line_no}")
        seen_ids.add(sample.id)
        samples.append(sample)
    return samples
