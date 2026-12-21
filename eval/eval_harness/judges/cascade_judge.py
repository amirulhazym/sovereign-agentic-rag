"""Confidence-Cascade Evaluator ("Accept When Confident, Escalate When Unsure").

Implements the System-1 -> System-2 decision cascade (`arXiv:2609.26550`) with explicit
selectable gate modes (`legacy_min` default for backward compatibility, plus opt-in
`symmetric_noul` and `choice_margin_policy`), strict separation between calibrated Stage-1
model confidence, policy overrides, per-stage costs, and escalation reasons. Propagates
Stage-1 API failures instead of silently billing Stage-2.
"""

from typing import Literal

from eval_harness.judges.base import BaseJudgeEvaluator, build_verdict
from eval_harness.schemas import EvalSample, JudgeVerdict, RAGOutput

CascadeGateMode = Literal["legacy_min", "symmetric_noul", "choice_margin_policy"]

_VERIFIED_DETERMINISTIC_REASONS: frozenset[str] = frozenset(
    {
        "unanswerable_trap_refused",
        "unanswerable_trap_hallucinated",
        "answerable_false_refusal",
    }
)


def _evaluate_gate(
    v1: JudgeVerdict,
    *,
    gate_mode: CascadeGateMode,
    threshold: float,
) -> tuple[bool, float | None, str]:
    """Return `(accept_stage1, gate_score, escalation_reason)` for the chosen gate mode."""
    if gate_mode == "symmetric_noul":
        answers = (v1.decision_details or {}).get("answers")
        if isinstance(answers, dict) and answers:
            vals: list[float] = []
            for key, ans in answers.items():
                if key == "citation_entailment" or not isinstance(ans, dict):
                    continue
                if ans.get("type") == "noul" and isinstance(ans.get("noul"), int | float):
                    p = float(ans["noul"])
                    vals.append(max(p, 1.0 - p))
                elif isinstance(ans.get("confidence"), int | float):
                    vals.append(float(ans["confidence"]))
            if vals:
                gate_score = round(min(vals), 4)
                if gate_score >= threshold:
                    return True, gate_score, ""
                return (
                    False,
                    gate_score,
                    f"symmetric_noul_below_threshold ({gate_score:.3f} < {threshold:.2f})",
                )
        # Fallback if no OpenRouter answers metadata is attached
        gate_score = v1.model_confidence if v1.model_confidence is not None else v1.confidence
        if gate_score >= threshold:
            return True, gate_score, ""
        return (
            False,
            gate_score,
            f"symmetric_noul_fallback_below_threshold ({gate_score:.3f} < {threshold:.2f})",
        )

    if gate_mode == "choice_margin_policy":
        # Opt-in deterministic policy shortcut ONLY for explicitly verified refusal reasons.
        if v1.policy_override_applied and v1.policy_reason in _VERIFIED_DETERMINISTIC_REASONS:
            return True, None, ""
        if v1.overall_pass_prob is None:
            return False, None, "missing_overall_pass_prob"
        margin = round(max(v1.overall_pass_prob, 1.0 - v1.overall_pass_prob), 4)
        if v1.model_decision is not None and v1.model_decision != v1.decision:
            return (
                False,
                margin,
                f"model_vs_composite_disagreement ({v1.model_decision}!={v1.decision})",
            )
        if margin >= threshold:
            return True, margin, ""
        return (
            False,
            margin,
            f"choice_margin_below_threshold ({margin:.3f} < {threshold:.2f})",
        )

    # Default compatibility gate: legacy_min
    gate_conf = v1.model_confidence if v1.model_confidence is not None else v1.confidence
    if v1.policy_override_applied and v1.model_confidence is None:
        return False, gate_conf, "stage1_policy_override_no_model_confidence"
    if gate_conf >= threshold:
        return True, gate_conf, ""
    return (
        False,
        gate_conf,
        f"stage1_confidence_below_threshold ({gate_conf:.3f} < {threshold:.2f})",
    )


class ConfidenceCascadeEvaluator(BaseJudgeEvaluator):
    """Two-stage System-1 -> System-2 cascade minimizing cost & latency at high agreement."""

    def __init__(
        self,
        *,
        stage1_judge: BaseJudgeEvaluator,
        stage2_judge: BaseJudgeEvaluator,
        cascade_threshold: float = 0.85,
        gate_mode: CascadeGateMode = "legacy_min",
        name: str | None = None,
    ) -> None:
        if not 0.0 <= cascade_threshold <= 1.0:
            raise ValueError(
                f"cascade_threshold must be in [0.0, 1.0], got {cascade_threshold}"
            )
        self._stage1 = stage1_judge
        self._stage2 = stage2_judge
        self._threshold = cascade_threshold
        self._gate_mode: CascadeGateMode = gate_mode
        self.name = name or (
            f"ConfidenceCascade({stage1_judge.name} -> {stage2_judge.name} "
            f"@ {cascade_threshold:.2f})"
        )

    @property
    def cascade_threshold(self) -> float:
        return self._threshold

    @property
    def gate_mode(self) -> CascadeGateMode:
        return self._gate_mode

    async def evaluate(
        self,
        sample: EvalSample,
        output: RAGOutput,
        pass_threshold: float = 0.70,
    ) -> JudgeVerdict:
        """Accept Stage-1 verdict when gate allows; escalate uncertain cases to Stage-2.

        Stage-1 errors propagate directly without calling Stage-2 to prevent unintended billing.
        """
        v1 = await self._stage1.evaluate(
            sample=sample,
            output=output,
            pass_threshold=pass_threshold,
        )

        accept_stage1, gate_score, escalation_reason = _evaluate_gate(
            v1,
            gate_mode=self._gate_mode,
            threshold=self._threshold,
        )

        if accept_stage1:
            gate_str = f"{gate_score:.2f}" if gate_score is not None else "policy"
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
                policy_reason=v1.policy_reason,
                gate_mode=self._gate_mode,
                gate_score=gate_score,
                escalated=False,
                stage1_judge=self._stage1.name,
                stage2_judge=None,
                stage1_confidence=gate_score,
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
                    f"[Stage-1 Accepted gate={self._gate_mode} score={gate_str}] "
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
            policy_reason=v2.policy_reason,
            gate_mode=self._gate_mode,
            gate_score=gate_score,
            escalated=True,
            stage1_judge=self._stage1.name,
            stage2_judge=self._stage2.name,
            stage1_confidence=gate_score,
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
                f"[Escalated gate={self._gate_mode} {escalation_reason} -> {self._stage2.name}] "
                f"{v2.rationale or ''}"
            ).strip(),
            decision_details={
                "stage1": v1.decision_details,
                "stage2": v2.decision_details,
            },
        )
