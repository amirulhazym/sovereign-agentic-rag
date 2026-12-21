"""Provider-agnostic generative LLMAsAJudge supporting OpenAI-compat, Anthropic, Gemini, Ollama."""

from __future__ import annotations

import os
import time
from typing import Any, Literal

import httpx

from eval_harness.judges.base import (
    BaseJudgeEvaluator,
    build_verdict,
    is_refusal_response,
)
from eval_harness.judges.deepseek_llm_judge import (
    STATIC_JUDGE_RUBRIC,
    _parse_judge_json,
    strip_think_tags,
)
from eval_harness.schemas import EvalSample, JudgeVerdict, RAGOutput

LLMJudgeProviderType = Literal["openai_compatible", "anthropic", "gemini", "ollama"]

_DEFAULT_BASE_URLS: dict[LLMJudgeProviderType, str] = {
    "openai_compatible": "https://api.deepseek.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
    "ollama": "http://localhost:11434",
}

_DEFAULT_MODELS: dict[LLMJudgeProviderType, str] = {
    "openai_compatible": "deepseek-flash",
    "anthropic": "claude-3-5-haiku-latest",
    "gemini": "gemini-2.5-flash",
    "ollama": "hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M",
}


class LLMAsAJudge(BaseJudgeEvaluator):
    """Provider-agnostic generative System-2 judge (OpenAI-compat, Anthropic, Gemini, Ollama)."""

    def __init__(
        self,
        *,
        provider_type: LLMJudgeProviderType = "openai_compatible",
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 180.0,
        input_cost_per_1m: float = 0.27,
        output_cost_per_1m: float = 1.10,
        http_client: httpx.AsyncClient | None = None,
        name: str | None = None,
    ) -> None:
        self._provider_type: LLMJudgeProviderType = provider_type
        self._model = (model or _DEFAULT_MODELS[provider_type]).strip()
        self._base_url = (base_url or _DEFAULT_BASE_URLS[provider_type]).rstrip("/")
        self._api_key = (
            api_key
            if api_key is not None
            else os.getenv("EVAL_LLM_API_KEY")
            or os.getenv("CLOUD_LLM_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY", "")
        ).strip()
        self._timeout = timeout_seconds
        self._in_cost = 0.0 if provider_type == "ollama" else input_cost_per_1m
        self._out_cost = 0.0 if provider_type == "ollama" else output_cost_per_1m
        self._injected_client = http_client
        self.name = name or f"LLMAsAJudge({provider_type}:{self._model})"

    @staticmethod
    def _build_user_prompt(sample: EvalSample, output: RAGOutput) -> str:
        contexts = "\n\n".join(
            f"[Context {idx}] {ctx}"
            for idx, ctx in enumerate(output.retrieved_contexts, start=1)
        )
        return (
            f"query_type: {sample.query_type}\n"
            f"language: {sample.language}\n"
            f"refusal_triggered: {str(output.refusal_triggered).lower()}\n"
            f"question: {sample.question}\n"
            f"ground_truth_answer: {sample.ground_truth_answer}\n"
            f"retrieved_contexts:\n{contexts or '(none)'}\n"
            f"candidate_answer: {output.answer}"
        )

    async def _invoke(
        self, client: httpx.AsyncClient, user_prompt: str
    ) -> tuple[dict[str, Any], int, int]:
        if self._provider_type == "anthropic":
            headers = {
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            }
            if self._api_key:
                headers["x-api-key"] = self._api_key
            resp = await client.post(
                f"{self._base_url}/v1/messages",
                headers=headers,
                json={
                    "model": self._model,
                    "max_tokens": 512,
                    "temperature": 0.0,
                    "system": STATIC_JUDGE_RUBRIC,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = "".join(
                block.get("text", "")
                for block in data.get("content", [])
                if block.get("type") == "text"
            )
            usage = data.get("usage") or {}
            return (
                _parse_judge_json(strip_think_tags(text)),
                int(usage.get("input_tokens", 0) or 0),
                int(usage.get("output_tokens", 0) or 0),
            )

        if self._provider_type == "gemini":
            headers = {"Content-Type": "application/json"}
            if self._api_key:
                headers["x-goog-api-key"] = self._api_key
            resp = await client.post(
                f"{self._base_url}/v1beta/models/{self._model}:generateContent",
                headers=headers,
                json={
                    "systemInstruction": {"parts": [{"text": STATIC_JUDGE_RUBRIC}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {
                        "temperature": 0.0,
                        "responseMimeType": "application/json",
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(str(p.get("text", "")) for p in parts)
            usage = data.get("usageMetadata") or {}
            return (
                _parse_judge_json(strip_think_tags(text)),
                int(usage.get("promptTokenCount", 0) or 0),
                int(usage.get("candidatesTokenCount", 0) or 0),
            )

        if self._provider_type == "ollama":
            resp = await client.post(
                f"{self._base_url}/api/chat",
                json={
                    "model": self._model,
                    "stream": False,
                    "think": False,
                    "format": "json",
                    "options": {"temperature": 0.0},
                    "messages": [
                        {"role": "system", "content": STATIC_JUDGE_RUBRIC},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data.get("message", {}).get("content", ""))
            return (
                _parse_judge_json(strip_think_tags(text)),
                int(data.get("prompt_eval_count", 0) or 0),
                int(data.get("eval_count", 0) or 0),
            )

        # Default: OpenAI-compatible (/chat/completions)
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        endpoint = (
            f"{self._base_url}/chat/completions"
            if self._base_url.endswith("/v1")
            else f"{self._base_url}/v1/chat/completions"
        )
        resp = await client.post(
            endpoint,
            headers=headers,
            json={
                "model": self._model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": STATIC_JUDGE_RUBRIC},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        resp.raise_for_status()
        data = resp.json()
        text = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage") or {}
        return (
            _parse_judge_json(strip_think_tags(text)),
            int(usage.get("prompt_tokens", 0) or 0),
            int(usage.get("completion_tokens", 0) or 0),
        )

    async def evaluate(
        self,
        sample: EvalSample,
        output: RAGOutput,
        pass_threshold: float = 0.70,
    ) -> JudgeVerdict:
        started = time.perf_counter()
        user_prompt = self._build_user_prompt(sample, output)

        if self._injected_client is not None:
            parsed, in_tok, out_tok = await self._invoke(self._injected_client, user_prompt)
        else:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                parsed, in_tok, out_tok = await self._invoke(client, user_prompt)

        latency_ms = (time.perf_counter() - started) * 1000.0
        faithfulness = float(parsed.get("faithfulness", 0.0))
        relevancy = float(parsed.get("answer_relevancy", 0.0))
        recall = float(parsed.get("context_recall", 0.0))
        precision = float(parsed.get("context_precision", recall))
        refusal_acc = float(parsed.get("refusal_accuracy", 1.0))
        rationale = str(parsed.get("rationale", "")) or None

        refused = is_refusal_response(output)
        if sample.query_type == "unanswerable_refusal":
            score = 1.0 if refused else 0.0
            faithfulness = relevancy = recall = precision = refusal_acc = score

        cost_usd = (in_tok / 1_000_000.0) * self._in_cost + (
            out_tok / 1_000_000.0
        ) * self._out_cost
        if self._provider_type == "ollama":
            cost_source = "zero_local"
        elif cost_usd > 0.0 and (in_tok > 0 or out_tok > 0):
            cost_source = "estimated_pricing"
        else:
            cost_source = "unknown"

        return build_verdict(
            sample_id=sample.id,
            judge_name=self.name,
            faithfulness=faithfulness,
            answer_relevancy=relevancy,
            context_recall=recall,
            context_precision=precision,
            refusal_accuracy=refusal_acc,
            pass_threshold=pass_threshold,
            latency_ms=latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=cost_usd,
            cost_source=cost_source,  # type: ignore[arg-type]
            model_id_returned=self._model,
            rationale=rationale,
        )
