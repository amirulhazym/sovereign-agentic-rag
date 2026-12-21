"""BaseJudgeEvaluator seam and canonical verdict/text normalization helpers."""

import re
from abc import ABC, abstractmethod
from typing import Any, Literal

from eval_harness.schemas import EvalSample, JudgeVerdict, RAGOutput

_CITATION_TAG_RE = re.compile(
    r"\[[A-Za-z0-9_.\-]+\s*(?:[:,]\s*(?:page|p\.?|)\s*|page\s+)\d+\]"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+|\n+")
_REFUSAL_MARKERS = (
    "do not contain sufficient verified evidence",
    "do not contain sufficient evidence",
    "cannot verify",
    "insufficient evidence",
    "not contain information",
    "tidak mengandungi bukti",
    "tiada bukti yang mencukupi",
    "tiada maklumat yang mencukupi",
    "tidak dapat disahkan",
    "maaf, dokumen",
)


def clamp_unit(value: float) -> float:
    """Clamp numeric scores strictly inside [0.0, 1.0]."""
    return round(min(1.0, max(0.0, float(value))), 4)


def strip_citation_tags(text: str) -> str:
    """Remove inline `[doc_id:pX]` citation tags prior to semantic/entailment grading."""
    return re.sub(r"\s+", " ", _CITATION_TAG_RE.sub("", text)).strip()


def split_claims(text: str) -> list[str]:
    """Split text into non-trivial atomic sentences/clauses across EN and BM."""
    cleaned = strip_citation_tags(text)
    if not cleaned:
        return []
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned)]
    return [part for part in parts if len(part) >= 4]


def is_refusal_response(output: RAGOutput) -> bool:
    """Return True when the target emitted GracefulRefusal or explicit refusal wording."""
    if output.refusal_triggered:
        return True
    lowered = output.answer.strip().lower()
    if not lowered:
        return False
    return any(marker in lowered for marker in _REFUSAL_MARKERS) and not output.citations


def calibrate_decision_confidence(composite_score: float, pass_threshold: float = 0.70) -> float:
    """Estimate boundary-distance confidence in [0.50, 1.0] for Confidence Cascade gating.

    Scores sitting near `pass_threshold` receive lower confidence (< 0.85) so the cascade
    escalates ambiguous borderline cases to System-2, while clear passes/fails (>= +0.18
    or <= -0.18 margin) achieve high confidence (>= 0.86) and accept directly at Stage 1.
    """
    margin = abs(float(composite_score) - float(pass_threshold))
    return clamp_unit(0.5 + min(0.5, (margin / 0.25) * 0.5))


def build_verdict(
    *,
    sample_id: str,
    judge_name: str,
    faithfulness: float,
    answer_relevancy: float,
    context_recall: float,
    pass_threshold: float,
    latency_ms: float,
    context_precision: float | None = None,
    refusal_accuracy: float | None = None,
    answer_correctness: float | None = None,
    citation_entailment: float | None = None,
    confidence: float | None = None,
    model_confidence: float | None = None,
    model_decision: Literal["PASS", "FAIL"] | None = None,
    overall_pass_prob: float | None = None,
    policy_override_applied: bool = False,
    policy_reason: str | None = None,
    gate_mode: str | None = None,
    gate_score: float | None = None,
    escalated: bool = False,
    stage1_judge: str | None = None,
    stage2_judge: str | None = None,
    stage1_confidence: float | None = None,
    stage1_cost_usd: float | None = None,
    stage2_cost_usd: float | None = None,
    escalation_reason: str | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
    provider_reported_cost_usd: float | None = None,
    cost_source: Literal["provider_reported", "estimated_pricing", "zero_local", "unknown"] = (
        "unknown"
    ),
    model_id_returned: str | None = None,
    rationale: str | None = None,
    decision_details: dict[str, Any] | None = None,
) -> JudgeVerdict:
    """Compute canonical composite_score, binary PASS/FAIL decision, and construct JudgeVerdict."""
    f = clamp_unit(faithfulness)
    a = clamp_unit(answer_relevancy)
    c = clamp_unit(context_recall)
    cp = clamp_unit(context_precision) if context_precision is not None else None
    ra = clamp_unit(refusal_accuracy) if refusal_accuracy is not None else None
    ac = clamp_unit(answer_correctness) if answer_correctness is not None else None
    ce = clamp_unit(citation_entailment) if citation_entailment is not None else None
    composite = clamp_unit((f + a + c) / 3.0)
    decision: Literal["PASS", "FAIL"] = "PASS" if composite >= pass_threshold else "FAIL"
    resolved_conf = (
        clamp_unit(confidence)
        if confidence is not None
        else calibrate_decision_confidence(composite, pass_threshold)
    )
    resolved_model_conf = clamp_unit(model_confidence) if model_confidence is not None else None
    resolved_pass_prob = clamp_unit(overall_pass_prob) if overall_pass_prob is not None else None
    resolved_s1_conf = clamp_unit(stage1_confidence) if stage1_confidence is not None else None
    resolved_gate_score = clamp_unit(gate_score) if gate_score is not None else None
    return JudgeVerdict(
        sample_id=sample_id,
        judge_name=judge_name,
        faithfulness=f,
        answer_relevancy=a,
        context_recall=c,
        context_precision=cp,
        refusal_accuracy=ra,
        answer_correctness=ac,
        citation_entailment=ce,
        composite_score=composite,
        decision=decision,
        model_decision=model_decision,
        overall_pass_prob=resolved_pass_prob,
        confidence=resolved_conf,
        model_confidence=resolved_model_conf,
        policy_override_applied=policy_override_applied,
        policy_reason=policy_reason,
        gate_mode=gate_mode,
        gate_score=resolved_gate_score,
        escalated=escalated,
        stage1_judge=stage1_judge,
        stage2_judge=stage2_judge,
        stage1_confidence=resolved_s1_conf,
        stage1_cost_usd=round(max(0.0, stage1_cost_usd), 8)
        if stage1_cost_usd is not None
        else None,
        stage2_cost_usd=round(max(0.0, stage2_cost_usd), 8)
        if stage2_cost_usd is not None
        else None,
        escalation_reason=escalation_reason,
        latency_ms=round(max(0.0, latency_ms), 3),
        input_tokens=max(0, input_tokens),
        output_tokens=max(0, output_tokens),
        estimated_cost_usd=round(max(0.0, estimated_cost_usd), 8),
        provider_reported_cost_usd=(
            round(max(0.0, provider_reported_cost_usd), 8)
            if provider_reported_cost_usd is not None
            else None
        ),
        cost_source=cost_source,
        model_id_returned=model_id_returned,
        rationale=rationale,
        decision_details=dict(decision_details or {}),
    )


class BaseJudgeEvaluator(ABC):
    """Unified evaluator seam shared by LocalNLI, TypeSafeJEV, DeepSeekLLM, and Cascade judges."""

    name: str

    @abstractmethod
    async def evaluate(
        self,
        sample: EvalSample,
        output: RAGOutput,
        pass_threshold: float = 0.70,
    ) -> JudgeVerdict:
        """Grade a single RAG output across Faithfulness, Relevancy, Context, and Refusal."""
