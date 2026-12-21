"""Confidence-Cascade Evaluator ("Accept When Confident, Escalate When Unsure").

Implements the System-1 -> System-2 decision cascade (`arXiv:2609.26550`) with strict separation
between calibrated Stage-1 model confidence, policy overrides, per-stage costs, and escalation
reasons. Propagates Stage-1 API failures instead of silently billing Stage-2.
"""

from eval_harness.judges.base import BaseJudgeEvaluator, build_verdict
from eval_harness.schemas import EvalSample, JudgeVerdict, RAGOutput


class ConfidenceCascadeEvaluator(BaseJudgeEvaluator):
    """Two-stage System-1 -> System-2 cascade minimizing cost & latency at high agreement."""

    def __init__(
        self,
        *,
        stage1_judge: BaseJudgeEvaluator,
        stage2_judge: BaseJudgeEvaluator,
        cascade_threshold: float = 0.85,
        name: str | None = None,
    ) -> None:
        if not 0.0 <= cascade_threshold <= 1.0:
            raise ValueError(
                f"cascade_threshold must be in [0.0, 1.0], got {cascade_threshold}"
            )
        self._stage1 = stage1_judge
        self._stage2 = stage2_judge
        self._threshold = cascade_threshold
        self.name = name or (
            f"ConfidenceCascade({stage1_judge.name} -> {stage2_judge.name} "
            f"@ {cascade_threshold:.2f})"
        )

    @property
    def cascade_threshold(self) -> float:
        return self._threshold

    async def evaluate(
        self,
        sample: EvalSample,
        output: RAGOutput,
        pass_threshold: float = 0.70,
    ) -> JudgeVerdict:
        """Accept Stage-1 verdict when confident; escalate ambiguous cases to Stage-2.

        Stage-1 errors propagate directly without calling Stage-2 to prevent unintended billing.
        """
        v1 = await self._stage1.evaluate(
            sample=sample,
            output=output,
            pass_threshold=pass_threshold,
        )

        # Gate on genuine model_confidence when supplied; avoid trusting policy-inflated values.
        gate_conf = v1.model_confidence if v1.model_confidence is not None else v1.confidence
        if v1.policy_override_applied and v1.model_confidence is None:
            accept_stage1 = False
            escalation_reason = "stage1_policy_override_no_model_confidence"
        elif gate_conf >= self._threshold:
            accept_stage1 = True
            escalation_reason = ""
        else:
            accept_stage1 = False
            escalation_reason = (
                f"stage1_confidence_below_threshold ({gate_conf:.3f} < {self._threshold:.2f})"
            )

        if accept_stage1:
            return build_verdict(
                sample_id=sample.id,
                judge_name=self.name,
                faithfulness=v1.faithfulness,
                answer_relevancy=v1.answer_relevancy,
                context_recall=v1.context_recall,
                context_precision=v1.context_precision,
                refusal_accuracy=v1.refusal_accuracy,
                answer_correctness=v1.answer_correctness,
                citation_entailment=v1.citation_entailment,
                model_decision=v1.model_decision,
                overall_pass_prob=v1.overall_pass_prob,
                confidence=v1.confidence,
                model_confidence=v1.model_confidence,
                policy_override_applied=v1.policy_override_applied,
                escalated=False,
                stage1_judge=self._stage1.name,
                stage2_judge=None,
                stage1_confidence=gate_conf,
                stage1_cost_usd=v1.estimated_cost_usd,
                stage2_cost_usd=0.0,
                escalation_reason=None,
                pass_threshold=pass_threshold,
                latency_ms=v1.latency_ms,
                input_tokens=v1.input_tokens,
                output_tokens=v1.output_tokens,
                estimated_cost_usd=v1.estimated_cost_usd,
                provider_reported_cost_usd=v1.provider_reported_cost_usd,
                cost_source=v1.cost_source,
                model_id_returned=v1.model_id_returned,
                rationale=(
                    f"[Stage-1 Accepted conf={gate_conf:.2f} >= {self._threshold:.2f}] "
                    f"{v1.rationale or ''}"
                ).strip(),
                decision_details=v1.decision_details,
            )

        v2 = await self._stage2.evaluate(
            sample=sample,
            output=output,
            pass_threshold=pass_threshold,
        )
        combined_cost = round(v1.estimated_cost_usd + v2.estimated_cost_usd, 8)
        combined_source = (
            "provider_reported"
            if v1.cost_source == "provider_reported" and v2.cost_source == "provider_reported"
            else "zero_local"
            if v1.cost_source == "zero_local" and v2.cost_source == "zero_local"
            else "estimated_pricing"
            if "estimated_pricing" in {v1.cost_source, v2.cost_source}
            else "unknown"
        )
        return build_verdict(
            sample_id=sample.id,
            judge_name=self.name,
            faithfulness=v2.faithfulness,
            answer_relevancy=v2.answer_relevancy,
            context_recall=v2.context_recall,
            context_precision=v2.context_precision,
            refusal_accuracy=v2.refusal_accuracy,
            answer_correctness=v2.answer_correctness,
            citation_entailment=v2.citation_entailment,
            model_decision=v2.model_decision,
            overall_pass_prob=v2.overall_pass_prob,
            confidence=v2.confidence,
            model_confidence=v2.model_confidence,
            policy_override_applied=v2.policy_override_applied,
            escalated=True,
            stage1_judge=self._stage1.name,
            stage2_judge=self._stage2.name,
            stage1_confidence=gate_conf,
            stage1_cost_usd=v1.estimated_cost_usd,
            stage2_cost_usd=v2.estimated_cost_usd,
            escalation_reason=escalation_reason,
            pass_threshold=pass_threshold,
            latency_ms=v1.latency_ms + v2.latency_ms,
            input_tokens=v1.input_tokens + v2.input_tokens,
            output_tokens=v1.output_tokens + v2.output_tokens,
            estimated_cost_usd=combined_cost,
            provider_reported_cost_usd=None,
            cost_source=combined_source,  # type: ignore[arg-type]
            model_id_returned=v2.model_id_returned or v1.model_id_returned,
            rationale=(
                f"[Escalated {escalation_reason} -> {self._stage2.name}] "
                f"{v2.rationale or ''}"
            ).strip(),
            decision_details={
                "stage1": v1.decision_details,
                "stage2": v2.decision_details,
            },
        )
