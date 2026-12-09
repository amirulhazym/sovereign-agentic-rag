"""Backwards-compatible re-export of LocalNLIVerifier (formerly JEVJudgeEvaluator).

In v3.1, the local air-gapped ONNX `mDeBERTa-v3` verifier is cleanly named `LocalNLIVerifier`
in `local_nli_verifier.py`, distinct from real TypeSafe JEV (`typesafe_jev_judge.py`,
`arXiv:2609.26550`). This module retains the `JEVJudgeEvaluator` alias so older callers
and tests remain 100% compatible.
"""

from eval_harness.judges.local_nli_verifier import (
    DEFAULT_NLI_MODEL_REPO,
    LexicalDiscriminativeBackend,
    LocalNLIVerifier,
    NLIScorerBackend,
    ONNXMultilingualNLIBackend,
    chunk_context_windows,
)

JEVJudgeEvaluator = LocalNLIVerifier

__all__ = [
    "DEFAULT_NLI_MODEL_REPO",
    "JEVJudgeEvaluator",
    "LexicalDiscriminativeBackend",
    "LocalNLIVerifier",
    "NLIScorerBackend",
    "ONNXMultilingualNLIBackend",
    "chunk_context_windows",
]
