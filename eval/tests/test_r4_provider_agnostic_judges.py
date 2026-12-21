"""TDD tests for R4: provider-agnostic LLMAsAJudge, DecisionModelAsJudge, and v3.2 dataset."""

import json
from pathlib import Path

import httpx
import pytest

from eval_harness.judges.decision_model_judge import (
    DEFAULT_GEMINI_DECISION_MODEL_OPENROUTER,
    DEFAULT_OPENROUTER_DECISION_MODEL,
    DecisionModelAsJudge,
)
from eval_harness.judges.llm_as_judge import LLMAsAJudge
from eval_harness.schemas import EvalSample, ExpectedCitation, RAGOutput, load_golden_dataset


def _make_sample(*, query_type: str = "factual") -> EvalSample:
    return EvalSample(
        id="sample_r4_1",
        collection="my_regulatory_employment",
        language="en",
        query_type=query_type,  # type: ignore[arg-type]
        question=(
            "What is the normal maximum working hours per week "
            "under Malaysia Employment Act 1955?"
        ),
        ground_truth_answer="The maximum normal working hours is 45 hours per week.",
        expected_citations=[
            ExpectedCitation(doc_id="malaysia_employment_act_1955_act265", page=52)
        ],
        ground_truth_contexts=[
            "An employee shall not be required to work more than 45 hours in one week."
        ],
    )


def _make_output(*, refusal: bool = False) -> RAGOutput:
    if refusal:
        return RAGOutput(
            sample_id="sample_r4_1",
            answer="The documents in this collection do not contain sufficient verified evidence.",
            retrieved_contexts=[],
            citations=[],
            refusal_triggered=True,
            target_latency_ms=42.0,
        )
    return RAGOutput(
        sample_id="sample_r4_1",
        answer=(
            "Normal maximum working hours are 45 hours per week "
            "[malaysia_employment_act_1955_act265:p52]."
        ),
        retrieved_contexts=[
            "An employee shall not be required to work more than 45 hours in one week."
        ],
        citations=["[malaysia_employment_act_1955_act265:p52]"],
        refusal_triggered=False,
        target_latency_ms=85.0,
    )


@pytest.mark.asyncio
async def test_llm_as_a_judge_supports_openai_anthropic_gemini_and_ollama() -> None:
    sample = _make_sample()
    output = _make_output()
    rubric_json = json.dumps(
        {
            "faithfulness": 0.95,
            "answer_relevancy": 0.92,
            "context_recall": 0.90,
            "context_precision": 0.88,
            "refusal_accuracy": 1.0,
            "rationale": "Grounded directly in Act 265 section text.",
        }
    )

    seen_urls: list[str] = []
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_headers.append(dict(request.headers))
        url = str(request.url)
        if "/v1/messages" in url:
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": rubric_json}],
                    "usage": {"input_tokens": 110, "output_tokens": 35},
                },
            )
        if ":generateContent" in url:
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": rubric_json}]}}],
                    "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 30},
                },
            )
        if "/api/chat" in url:
            return httpx.Response(
                200,
                json={
                    "message": {"content": rubric_json},
                    "prompt_eval_count": 90,
                    "eval_count": 25,
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": rubric_json}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 28},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        for ptype, base, model, key in [
            ("openai_compatible", "https://api.openai.com/v1", "gpt-4o-mini", "sk-openai"),
            ("anthropic", "https://api.anthropic.com", "claude-3-5-haiku-latest", "sk-ant"),
            (
                "gemini",
                "https://generativelanguage.googleapis.com",
                "gemini-2.5-flash",
                "AIza-test",
            ),
            ("ollama", "http://localhost:11434", "qwen3.8-4b", ""),
        ]:
            judge = LLMAsAJudge(
                provider_type=ptype,  # type: ignore[arg-type]
                model=model,
                base_url=base,
                api_key=key,
                http_client=client,
            )
            verdict = await judge.evaluate(sample, output)
            assert verdict.decision == "PASS"
            assert verdict.faithfulness == pytest.approx(0.95)
            assert verdict.input_tokens > 0

    assert any("/chat/completions" in u for u in seen_urls)
    assert any("/v1/messages" in u for u in seen_urls)
    assert any(":generateContent" in u for u in seen_urls)
    assert any("/api/chat" in u for u in seen_urls)
    # Gemini API key must be passed in x-goog-api-key header, never query string
    assert all("key=" not in u for u in seen_urls)
    assert any(h.get("x-goog-api-key") == "AIza-test" for h in seen_headers)
    assert any(h.get("x-api-key") == "sk-ant" for h in seen_headers)


@pytest.mark.asyncio
async def test_decision_model_as_judge_calls_openrouter_decisions_endpoint() -> None:
    sample = _make_sample()
    output = _make_output()
    captured: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), body))
        return httpx.Response(
            200,
            json={
                "id": "dec_123",
                "model": "typesafe/jev-1.16-20261216",
                "provider": "TypeSafe",
                "answers": {
                    "faithfulness": {"type": "noul", "noul": 0.94, "confidence": 0.94},
                    "answer_relevancy": {"type": "score", "score": 2.75, "confidence": 0.91},
                    "citation_entailment": {"type": "noul", "noul": 0.93, "confidence": 0.92},
                    "overall_verdict": {
                        "type": "choice",
                        "choice": "PASS",
                        "probabilities": {"PASS": 0.95, "FAIL": 0.05},
                        "confidence": 0.95,
                    },
                    "context_recall": {"type": "score", "score": 2.76, "confidence": 0.92},
                    "context_precision": {"type": "score", "score": 2.70, "confidence": 0.90},
                    "answer_correctness": {"type": "score", "score": 2.85, "confidence": 0.93},
                },
                "usage": {"input_tokens": 200, "output_tokens": 0, "cost": 0.0000042},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        judge = DecisionModelAsJudge(
            backend="openrouter_decisions",
            api_key="sk-or-test",
            http_client=client,
        )
        verdict = await judge.evaluate(sample, output)

    assert len(captured) == 2
    assert captured[0][0] == "https://openrouter.ai/api/v1/decisions"
    body = captured[0][1]
    assert body["model"] == DEFAULT_OPENROUTER_DECISION_MODEL == "typesafe/jev-1.16"
    assert "state" in body and "questions" in body
    assert verdict.decision == "PASS"
    assert verdict.model_decision == "PASS"
    assert verdict.estimated_cost_usd == pytest.approx(0.0000084)
    assert verdict.cost_source == "provider_reported"


@pytest.mark.asyncio
async def test_decision_model_as_judge_supports_gemini_decisions_and_local_nli() -> None:
    sample = _make_sample()
    output = _make_output()
    captured_urls: list[str] = []
    captured_auths: list[str] = []
    captured_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        captured_auths.append(request.headers.get("Authorization", ""))
        body = json.loads(request.content.decode("utf-8"))
        captured_models.append(body["model"])
        return httpx.Response(
            200,
            json={
                "id": "dec_gem_123",
                "model": "google/gemini-decision-2-20261215",
                "provider": "Google AI Studio",
                "answers": {
                    "faithfulness": {"type": "noul", "noul": 0.93, "confidence": 0.91},
                    "answer_relevancy": {"type": "score", "score": 2.70, "confidence": 0.90},
                    "citation_entailment": {"type": "noul", "noul": 0.94, "confidence": 0.92},
                    "overall_verdict": {
                        "type": "choice",
                        "choice": "PASS",
                        "probabilities": {"PASS": 0.94, "FAIL": 0.06},
                        "confidence": 0.94,
                    },
                    "context_recall": {"type": "score", "score": 2.67, "confidence": 0.89},
                    "context_precision": {"type": "score", "score": 2.64, "confidence": 0.88},
                    "answer_correctness": {"type": "score", "score": 2.80, "confidence": 0.91},
                },
                "usage": {"input_tokens": 180, "output_tokens": 0, "cost": 0.000018},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gemini_judge = DecisionModelAsJudge(
            backend="gemini_decisions",
            api_key="sk-or-gem-key",
            http_client=client,
        )
        gem_verdict = await gemini_judge.evaluate(sample, output)

    assert all(u == "https://openrouter.ai/api/v1/decisions" for u in captured_urls)
    assert all(m == DEFAULT_GEMINI_DECISION_MODEL_OPENROUTER for m in captured_models)
    assert all(a == "Bearer sk-or-gem-key" for a in captured_auths)
    assert gem_verdict.decision == "PASS"
    assert gem_verdict.cost_source == "provider_reported"
    assert gem_verdict.model_id_returned == "google/gemini-decision-2-20261215"

    local_judge = DecisionModelAsJudge(backend="local_nli")
    local_verdict = await local_judge.evaluate(sample, output)
    assert local_verdict.estimated_cost_usd == 0.0
    assert local_verdict.cost_source == "zero_local"
    assert 0.0 <= local_verdict.composite_score <= 1.0


def test_v32_multiformat_golden_dataset_covers_all_collections_and_formats() -> None:
    dataset_path = (
        Path(__file__).resolve().parents[1] / "datasets" / "golden_dataset_v32_multiformat.jsonl"
    )
    samples = load_golden_dataset(dataset_path)
    assert len(samples) >= 18
    collections = {s.collection for s in samples}
    assert collections == {
        "my_regulatory_employment",
        "ai_engineering_reference",
        "structured_data_visual_ocr",
    }
    query_types = {s.query_type for s in samples}
    assert "tabular_numeric" in query_types
    assert "ocr_visual" in query_types
    assert "unanswerable_refusal" in query_types
