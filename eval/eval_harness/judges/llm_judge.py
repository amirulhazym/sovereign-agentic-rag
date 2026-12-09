"""Backwards-compatible LLMJudgeEvaluator wrapper backed by DeepSeekLLMJudge."""

from typing import Literal

import httpx

from eval_harness.judges.deepseek_llm_judge import (
    STATIC_JUDGE_RUBRIC,
    DeepSeekLLMJudge,
    _parse_judge_json,
    strip_think_tags,
)


class LLMJudgeEvaluator(DeepSeekLLMJudge):
    """Generative LLM-as-a-Judge preserving legacy `LLMJudge(...)` naming contract."""

    def __init__(
        self,
        *,
        backend: Literal["deepseek", "ollama"] = "deepseek",
        model: str = "deepseek-flash",
        base_url: str | None = None,
        api_key: str = "",
        timeout_seconds: float = 300.0,
        input_miss_cost_per_1m: float = 0.27,
        input_hit_cost_per_1m: float = 0.07,
        output_cost_per_1m: float = 1.10,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            backend=backend,
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            input_miss_cost_per_1m=input_miss_cost_per_1m,
            input_hit_cost_per_1m=input_hit_cost_per_1m,
            output_cost_per_1m=output_cost_per_1m,
            http_client=http_client,
            name=f"LLMJudge({backend}:{model})",
        )


__all__ = [
    "DeepSeekLLMJudge",
    "LLMJudgeEvaluator",
    "STATIC_JUDGE_RUBRIC",
    "_parse_judge_json",
    "strip_think_tags",
]
