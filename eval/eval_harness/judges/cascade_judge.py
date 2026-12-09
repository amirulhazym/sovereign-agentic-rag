"""Confidence-Cascade Evaluator ("Accept When Confident, Escalate When Unsure").

Implements the System-1 -> System-2 decision cascade from TypeSafe AI (`arXiv:2609.26550`):
- Stage 1 (Fast Gatekeeper): runs `TypeSafeJEVEvaluator` (hybrid/cloud) or
  `LocalNLIVerifier` (air-gapped `$0`).
- Gate Rule: if `stage1.confidence >= cascade_threshold` (default `0.85`), ACCEPT
  immediately with zero System-2 call!
- Stage 2 (Escalation): if `stage1.confidence < cascade_threshold`, escalate ONLY that
  ambiguous sample to `DeepSeekLLMJudge` and combine latency/cost telemetry cleanly.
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
        """Accept Stage-1 verdict when confident; escalate ambiguous cases to Stage-2."""
        v1 = await self._stage1.evaluate(
            sample=sample,
            output=output,
            pass_threshold=pass_threshold,
        )

        if v1.confidence >= self._threshold:
            return build_verdict(
                sample_id=sample.id,
                judge_name=self.name,
                faithfulness=v1.faithfulness,
                answer_relevancy=v1.answer_relevancy,
                context_recall=v1.context_recall,
                context_precision=v1.context_precision,
                refusal_accuracy=v1.refusal_accuracy,
                confidence=v1.confidence,
                escalated=False,
                stage1_judge=self._stage1.name,
                stage2_judge=None,
                pass_threshold=pass_threshold,
                latency_ms=v1.latency_ms,
                input_tokens=v1.input_tokens,
                output_tokens=v1.output_tokens,
                estimated_cost_usd=v1.estimated_cost_usd,
                rationale=(
                    f"[Stage-1 Accepted conf={v1.confidence:.2f} >= {self._threshold:.2f}] "
                    f"{v1.rationale or ''}"
                ).strip(),
            )

        v2 = await self._stage2.evaluate(
            sample=sample,
            output=output,
            pass_threshold=pass_threshold,
        )
        return build_verdict(
            sample_id=sample.id,
            judge_name=self.name,
            faithfulness=v2.faithfulness,
            answer_relevancy=v2.answer_relevancy,
            context_recall=v2.context_recall,
            context_precision=v2.context_precision,
            refusal_accuracy=v2.refusal_accuracy,
            confidence=v2.confidence,
            escalated=True,
            stage1_judge=self._stage1.name,
            stage2_judge=self._stage2.name,
            pass_threshold=pass_threshold,
            latency_ms=v1.latency_ms + v2.latency_ms,
            input_tokens=v1.input_tokens + v2.input_tokens,
            output_tokens=v1.output_tokens + v2.output_tokens,
            estimated_cost_usd=v1.estimated_cost_usd + v2.estimated_cost_usd,
            rationale=(
                f"[Escalated Stage-1 conf={v1.confidence:.2f} < {self._threshold:.2f} -> "
                f"{self._stage2.name}] {v2.rationale or ''}"
            ).strip(),
        )
