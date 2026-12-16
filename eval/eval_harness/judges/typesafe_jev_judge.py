"""Real TypeSafe JEV "System One" Decision Model Evaluator via OpenRouter (arXiv:2609.26550).

Calls TypeSafe AI's lightweight calibrated decision model (`typesafe/jev-1.14`, configurable
via `JEV_MODEL_ID` and `OPENROUTER_API_KEY`) returning calibrated probability & confidence
scores (~$0.044 / 1k decisions) for direct grading or Stage-1 Confidence Cascade gating.
"""

import json
import os
import re
import time
from typing import Any

import httpx

from eval_harness.judges.base import (
    BaseJudgeEvaluator,
    build_verdict,
    clamp_unit,
    is_refusal_response,
)
from eval_harness.schemas import EvalSample, JudgeVerdict, RAGOutput

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_JEV_MODEL_ID = "typesafe/jev-1.14"
# Reference TypeSafe JEV System-1 cost (~$0.044 per 1,000 calibrated decisions)
DEFAULT_COST_PER_DECISION_USD = 0.000044

_JSON_OBJ_RE = re.compile(r"\{.*\}", flags=re.DOTALL)

_JEV_SYSTEM_PROMPT = """You are TypeSafe JEV, a calibrated System-1 RAG quality decision verifier.
Evaluate whether the candidate RAG answer is strictly grounded in retrieved contexts,
directly answers the bilingual (EN/BM/BM-EN) user question, and respects refusal traps.

Return ONLY a compact JSON object with keys:
- "decision": "PASS" or "FAIL"
- "confidence": calibrated probability in [0.0, 1.0] that your PASS/FAIL decision is correct
- "faithfulness": float in [0.0, 1.0]
- "answer_relevancy": float in [0.0, 1.0]
- "context_precision": float in [0.0, 1.0]
- "context_recall": float in [0.0, 1.0]
- "refusal_accuracy": float in [0.0, 1.0]
- "rationale": one crisp sentence."""


def _parse_jev_response(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        match = _JSON_OBJ_RE.search(cleaned)
        if match:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
    raise ValueError(f"TypeSafeJEVEvaluator received non-JSON payload: {raw_text[:200]!r}")


class TypeSafeJEVEvaluator(BaseJudgeEvaluator):
    """System-1 calibrated decision judge targeting OpenRouter (`typesafe/jev-1.14`)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_id: str | None = None,
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        timeout_seconds: float = 60.0,
        cost_per_decision_usd: float = DEFAULT_COST_PER_DECISION_USD,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = (
            api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        ).strip()
        self._model_id = (
            model_id or os.getenv("JEV_MODEL_ID", DEFAULT_JEV_MODEL_ID)
        ).strip() or DEFAULT_JEV_MODEL_ID
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._cost_per_decision = cost_per_decision_usd
        self._injected_client = http_client
        self.name = f"TypeSafeJEVEvaluator({self._model_id})"

    def _build_user_prompt(self, sample: EvalSample, output: RAGOutput) -> str:
        contexts = "\n".join(
            f"[{idx}] {ctx[:600]}" for idx, ctx in enumerate(output.retrieved_contexts, start=1)
        )
        return (
            f"query_type: {sample.query_type}\n"
            f"language: {sample.language}\n"
            f"refusal_triggered: {str(output.refusal_triggered).lower()}\n"
            f"question: {sample.question}\n"
            f"ground_truth: {sample.ground_truth_answer}\n"
            f"retrieved_contexts:\n{contexts or '(none)'}\n"
            f"candidate_answer: {output.answer}"
        )

    async def _call_openrouter(
        self, client: httpx.AsyncClient, user_prompt: str
    ) -> tuple[dict[str, Any], int, int, float]:
        if not self._api_key and self._injected_client is None:
            raise RuntimeError(
                "OPENROUTER_API_KEY is required to run live TypeSafeJEVEvaluator requests."
            )
        headers = {
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/amirulhazym/sovereign-agentic-rag",
            "X-Title": "Sovereign Agentic RAG Evaluation Pipeline",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        resp = await client.post(
            f"{self._base_url}/chat/completions",
            headers=headers,
            json={
                "model": self._model_id,
                "messages": [
                    {"role": "system", "content": _JEV_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
            },
        )
        resp.raise_for_status()
        data = resp.json()
        content = str(data["choices"][0]["message"]["content"])
        parsed = _parse_jev_response(content)

        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0) or 0)
        out_tok = int(usage.get("completion_tokens", 0) or 0)
        reported_cost = usage.get("cost")
        cost_usd = (
            float(reported_cost)
            if isinstance(reported_cost, int | float) and reported_cost >= 0
            else self._cost_per_decision
        )
        return parsed, in_tok, out_tok, round(cost_usd, 8)

    async def evaluate(
        self,
        sample: EvalSample,
        output: RAGOutput,
        pass_threshold: float = 0.70,
    ) -> JudgeVerdict:
        """Query TypeSafe JEV for calibrated System-1 scores and decision confidence."""
        started_at = time.perf_counter()
        user_prompt = self._build_user_prompt(sample, output)

        if self._injected_client is not None:
            parsed, in_tok, out_tok, cost_usd = await self._call_openrouter(
                self._injected_client, user_prompt
            )
        else:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                parsed, in_tok, out_tok, cost_usd = await self._call_openrouter(
                    client, user_prompt
                )

        latency_ms = (time.perf_counter() - started_at) * 1000.0
        # Support either fine-grained scores or pure calibrated probability output
        prob_pass = float(parsed.get("probability", parsed.get("score", 0.5)))
        faithfulness = float(parsed.get("faithfulness", prob_pass))
        relevancy = float(parsed.get("answer_relevancy", prob_pass))
        recall = float(
            parsed.get("context_recall", parsed.get("context_precision", prob_pass))
        )
        precision = float(parsed.get("context_precision", recall))
        refusal_acc = float(parsed.get("refusal_accuracy", 1.0))
        confidence = clamp_unit(
            float(parsed.get("confidence", max(prob_pass, 1.0 - prob_pass)))
        )
        rationale = str(parsed.get("rationale", "")) or None

        refused = is_refusal_response(output)
        if sample.query_type == "unanswerable_refusal":
            if refused:
                faithfulness, relevancy, recall, precision, refusal_acc = 1.0, 1.0, 1.0, 1.0, 1.0
                confidence = max(confidence, 0.98)
            else:
                faithfulness, relevancy, recall, precision, refusal_acc = 0.0, 0.0, 0.0, 0.0, 0.0
                confidence = max(confidence, 0.98)
        elif output.refusal_triggered:
            faithfulness, relevancy, recall, precision, refusal_acc = 1.0, 0.0, 0.0, 0.0, 0.0
            confidence = max(confidence, 0.95)

        return build_verdict(
            sample_id=sample.id,
            judge_name=self.name,
            faithfulness=faithfulness,
            answer_relevancy=relevancy,
            context_recall=recall,
            context_precision=precision,
            refusal_accuracy=refusal_acc,
            confidence=confidence,
            pass_threshold=pass_threshold,
            latency_ms=latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=cost_usd,
            rationale=rationale,
        )
