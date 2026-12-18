"""Provider-agnostic System-1 DecisionModelAsJudge (OpenRouter, Gemini Decisions, Local NLI)."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Literal

import httpx

from eval_harness.judges.base import (
    BaseJudgeEvaluator,
    build_verdict,
    clamp_unit,
    is_refusal_response,
)
from eval_harness.judges.local_nli_verifier import (
    LexicalDiscriminativeBackend,
    LocalNLIVerifier,
    NLIScorerBackend,
)
from eval_harness.schemas import EvalSample, JudgeVerdict, RAGOutput

DecisionModelBackend = Literal["openrouter_decisions", "gemini_decisions", "local_nli"]

DEFAULT_OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"
DEFAULT_OPENROUTER_DECISION_MODEL = "typesafe/jev-1.16"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_GEMINI_DECISION_MODEL = "gemini-decision-2"
DEFAULT_DECISION_COST_USD = 0.000044

_JSON_OBJ_RE = re.compile(r"\{.*\}", flags=re.DOTALL)

_DECISION_RUBRIC = (
    "You are a calibrated System-1 RAG quality decision model. "
    "Decide PASS if the candidate answer is strictly grounded in retrieved contexts, "
    "answers the question accurately, and handles unanswerable traps by refusing. "
    "Otherwise decide FAIL. Return calibrated confidence in [0.0, 1.0] and dimension scores "
    "(faithfulness, answer_relevancy, context_recall, context_precision, refusal_accuracy)."
)


def _extract_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        match = _JSON_OBJ_RE.search(cleaned)
        if match:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
    raise ValueError(f"DecisionModelAsJudge received non-JSON payload: {raw_text[:200]!r}")


class DecisionModelAsJudge(BaseJudgeEvaluator):
    """Calibrated System-1 decision evaluator with 3 pluggable backends:

    1. `openrouter_decisions`: POST https://openrouter.ai/api/v1/decisions (`typesafe/jev-1.16`)
    2. `gemini_decisions`: POST /v1beta/models/{model}:generateContent (`gemini-decision-2`)
    3. `local_nli`: Air-gapped $0 LocalNLIVerifier (ONNX mDeBERTa-v3 or lexical fallback)
    """

    def __init__(
        self,
        *,
        backend: DecisionModelBackend = "openrouter_decisions",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 60.0,
        cost_per_decision_usd: float = DEFAULT_DECISION_COST_USD,
        http_client: httpx.AsyncClient | None = None,
        local_nli_scorer: NLIScorerBackend | None = None,
        name: str | None = None,
    ) -> None:
        self._backend: DecisionModelBackend = backend
        if backend == "openrouter_decisions":
            self._model = (
                model or os.getenv("JEV_MODEL_ID", DEFAULT_OPENROUTER_DECISION_MODEL)
            ).strip()
            self._base_url = (base_url or DEFAULT_OPENROUTER_DECISIONS_URL).rstrip("/")
            self._api_key = (
                api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
            ).strip()
        elif backend == "gemini_decisions":
            self._model = (
                model or os.getenv("GEMINI_DECISION_MODEL", DEFAULT_GEMINI_DECISION_MODEL)
            ).strip()
            self._base_url = (base_url or DEFAULT_GEMINI_BASE_URL).rstrip("/")
            self._api_key = (
                api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
            ).strip()
        else:
            self._model = model or "local-nli"
            self._base_url = ""
            self._api_key = ""

        self._timeout = timeout_seconds
        self._cost_per_decision = 0.0 if backend == "local_nli" else cost_per_decision_usd
        self._injected_client = http_client
        self._local_verifier = (
            LocalNLIVerifier(
                scorer=local_nli_scorer or LexicalDiscriminativeBackend(),
                name=name or "DecisionModelAsJudge(local_nli)",
            )
            if backend == "local_nli"
            else None
        )
        self.name = name or f"DecisionModelAsJudge({backend}:{self._model})"

    @staticmethod
    def _build_eval_input(sample: EvalSample, output: RAGOutput) -> str:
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

    async def _call_openrouter_decisions(
        self, client: httpx.AsyncClient, eval_input: str
    ) -> tuple[dict[str, Any], int, int, float]:
        if not self._api_key and self._injected_client is None:
            raise RuntimeError(
                "OPENROUTER_API_KEY is required for live OpenRouter Decisions API calls."
            )
        headers = {
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/amirulhazym/sovereign-agentic-rag",
            "X-Title": "Sovereign Agentic RAG Evaluation Pipeline",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        endpoint = (
            self._base_url
            if self._base_url.endswith("/decisions")
            else f"{self._base_url}/decisions"
        )
        resp = await client.post(
            endpoint,
            headers=headers,
            json={
                "model": self._model,
                "choices": ["PASS", "FAIL"],
                "rubric": _DECISION_RUBRIC,
                "input": eval_input,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0) or 0)
        out_tok = int(usage.get("completion_tokens", 0) or 0)
        reported_cost = usage.get("cost")
        cost_usd = (
            float(reported_cost)
            if isinstance(reported_cost, int | float) and reported_cost >= 0
            else self._cost_per_decision
        )
        return data, in_tok, out_tok, round(cost_usd, 8)

    async def _call_gemini_decisions(
        self, client: httpx.AsyncClient, eval_input: str
    ) -> tuple[dict[str, Any], int, int, float]:
        if not self._api_key and self._injected_client is None:
            raise RuntimeError(
                "GEMINI_API_KEY is required for live Gemini Decisions API calls."
            )
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["x-goog-api-key"] = self._api_key

        resp = await client.post(
            f"{self._base_url}/v1beta/models/{self._model}:generateContent",
            headers=headers,
            json={
                "systemInstruction": {"parts": [{"text": _DECISION_RUBRIC}]},
                "contents": [{"role": "user", "parts": [{"text": eval_input}]}],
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
        parsed = _extract_json(text)
        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount", 0) or 0)
        out_tok = int(usage.get("candidatesTokenCount", 0) or 0)
        return parsed, in_tok, out_tok, round(self._cost_per_decision, 8)

    async def evaluate(
        self,
        sample: EvalSample,
        output: RAGOutput,
        pass_threshold: float = 0.70,
    ) -> JudgeVerdict:
        if self._backend == "local_nli" and self._local_verifier is not None:
            return await self._local_verifier.evaluate(
                sample=sample,
                output=output,
                pass_threshold=pass_threshold,
            )

        started = time.perf_counter()
        eval_input = self._build_eval_input(sample, output)

        async def _dispatch(client: httpx.AsyncClient) -> tuple[dict[str, Any], int, int, float]:
            if self._backend == "openrouter_decisions":
                return await self._call_openrouter_decisions(client, eval_input)
            return await self._call_gemini_decisions(client, eval_input)

        if self._injected_client is not None:
            parsed, in_tok, out_tok, cost_usd = await _dispatch(self._injected_client)
        else:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                parsed, in_tok, out_tok, cost_usd = await _dispatch(client)

        latency_ms = (time.perf_counter() - started) * 1000.0
        scores_block = parsed.get("scores") if isinstance(parsed.get("scores"), dict) else {}

        choice_raw = str(parsed.get("choice") or parsed.get("decision") or "").upper()
        default_prob = 0.9 if choice_raw == "PASS" else 0.1 if choice_raw == "FAIL" else 0.5
        prob_pass = float(parsed.get("probability", parsed.get("score", default_prob)))

        faithfulness = float(
            scores_block.get("faithfulness", parsed.get("faithfulness", prob_pass))
        )
        relevancy = float(
            scores_block.get("answer_relevancy", parsed.get("answer_relevancy", prob_pass))
        )
        recall = float(
            scores_block.get(
                "context_recall",
                parsed.get("context_recall", scores_block.get("context_precision", prob_pass)),
            )
        )
        precision = float(
            scores_block.get("context_precision", parsed.get("context_precision", recall))
        )
        refusal_acc = float(
            scores_block.get("refusal_accuracy", parsed.get("refusal_accuracy", 1.0))
        )
        confidence = clamp_unit(
            float(parsed.get("confidence", max(prob_pass, 1.0 - prob_pass)))
        )
        rationale = str(parsed.get("rationale", "")) or None

        refused = is_refusal_response(output)
        if sample.query_type == "unanswerable_refusal":
            score = 1.0 if refused else 0.0
            faithfulness = relevancy = recall = precision = refusal_acc = score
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
