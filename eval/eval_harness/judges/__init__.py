"""Pluggable judge implementations satisfying BaseJudgeEvaluator (v3.1 3-Judge + Cascade)."""

from eval_harness.judges.base import BaseJudgeEvaluator
from eval_harness.judges.cascade_judge import ConfidenceCascadeEvaluator
from eval_harness.judges.decision_model_judge import (
    DEFAULT_GEMINI_DECISION_MODEL,
    DEFAULT_GEMINI_DECISION_MODEL_OPENROUTER,
    DEFAULT_OPENROUTER_DECISION_MODEL,
    DecisionAPIError,
    DecisionModelAsJudge,
    DecisionRefusalError,
    DecisionResponseValidationError,
)
from eval_harness.judges.deepseek_llm_judge import DeepSeekLLMJudge
from eval_harness.judges.jev_judge import JEVJudgeEvaluator
from eval_harness.judges.llm_as_judge import LLMAsAJudge
from eval_harness.judges.llm_judge import LLMJudgeEvaluator
from eval_harness.judges.local_nli_verifier import (
    LexicalDiscriminativeBackend,
    LocalNLIVerifier,
    NLIScorerBackend,
    ONNXMultilingualNLIBackend,
)
from eval_harness.judges.typesafe_jev_judge import TypeSafeJEVEvaluator

__all__ = [
    "BaseJudgeEvaluator",
    "ConfidenceCascadeEvaluator",
    "DEFAULT_GEMINI_DECISION_MODEL",
    "DEFAULT_GEMINI_DECISION_MODEL_OPENROUTER",
    "DEFAULT_OPENROUTER_DECISION_MODEL",
    "DecisionAPIError",
    "DecisionModelAsJudge",
    "DecisionRefusalError",
    "DecisionResponseValidationError",
    "DeepSeekLLMJudge",
    "JEVJudgeEvaluator",
    "LLMAsAJudge",
    "LLMJudgeEvaluator",
    "LexicalDiscriminativeBackend",
    "LocalNLIVerifier",
    "NLIScorerBackend",
    "ONNXMultilingualNLIBackend",
    "TypeSafeJEVEvaluator",
]
