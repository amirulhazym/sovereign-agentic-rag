"""TDD regression tests for v3.2.2 supplementary evaluation integrity & Decisions API v1.

Verifies every independently confirmed defect (Findings A-N), native OpenRouter Decisions API v1
for google/gemini-decision-2 and typesafe/jev-1.16, ground-truth isolation, refusal policy
separation, explicit cascade selection, exact doc-page pair matching, and cost attribution.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from eval_harness.judges.base import BaseJudgeEvaluator, build_verdict
from eval_harness.judges.cascade_judge import ConfidenceCascadeEvaluator
from eval_harness.judges.decision_model_judge import (
    DEFAULT_GEMINI_DECISION_MODEL_OPENROUTER,
    DEFAULT_OPENROUTER_DECISION_MODEL,
    DecisionModelAsJudge,
    DecisionRefusalError,
    DecisionResponseValidationError,
)
from eval_harness.metrics import compute_benchmark_summary
from eval_harness.runner import _build_judges_from_args, build_cli_parser
from eval_harness.schemas import EvalSample, ExpectedCitation, JudgeVerdict, RAGOutput
from eval_harness.target_adapter import _SSEAccumulator
from eval_harness.v322_suite import (
    ConversationTurn,
    V322Scenario,
    execute_http_scenarios,
    match_exact_doc_page_pairs,
)


def _sample_dr() -> EvalSample:
    return EvalSample(
        id="dr_t1_001",
        collection="it_infra_sops",
        language="en",
        query_type="factual",
        question="What are the RPO and RTO targets for Tier-1 Critical workloads?",
        ground_truth_answer="Tier-1 Critical: RPO <= 5 minutes and RTO <= 15 minutes.",
        expected_citations=[
            ExpectedCitation(doc_id="disaster_recovery_failover_runbook", page=1)
        ],
        ground_truth_contexts=[
            "Tier-1 Critical | Core Auth | Synchronous NVMe | <= 5 minutes | <= 15 minutes"
        ],
    )


def _output_dr(*, contexts: list[str] | None = None, answer: str | None = None) -> RAGOutput:
    return RAGOutput(
        sample_id="dr_t1_001",
        answer=answer
        or (
            "Tier-1 Critical targets are RPO <= 5 minutes and RTO <= 15 minutes "
            "[disaster_recovery_failover_runbook:p1]."
        ),
        retrieved_contexts=contexts
        if contexts is not None
        else ["Tier-1 Critical | Core Auth | Synchronous NVMe | <= 5 minutes | <= 15 minutes"],
        citations=["[disaster_recovery_failover_runbook:p1]"],
        refusal_triggered=False,
        target_latency_ms=110.0,
    )


def _native_decisions_v1_response(
    *,
    model: str,
    input_tokens: int = 410,
    cost: float | None = 0.000041,
    faith_noul: float = 0.96,
    faith_conf: float | None = 0.94,
    rel_score: float = 2.85,
    rel_conf: float | None = 0.91,
    ctx_prec: float = 2.80,
    ctx_rec: float = 2.90,
    ans_corr: float = 2.95,
    cite_entail: float = 0.95,
) -> dict[str, Any]:
    """Build a realistic OpenRouter Decisions API v1 response matching official schema."""
    answers_ev: dict[str, Any] = {
        "faithfulness": {"type": "noul", "noul": faith_noul},
        "answer_relevancy": {
            "type": "score",
            "score": rel_score,
            "probabilities": {"0": 0.0, "1": 0.02, "2": 0.11, "3": 0.87},
            "legend": {
                "0": "Irrelevant or off-topic",
                "1": "Partially relevant",
                "2": "Mostly answers question",
                "3": "Directly and completely answers question",
            },
        },
        "citation_entailment": {"type": "noul", "noul": cite_entail},
        "overall_verdict": {
            "type": "choice",
            "choice": "PASS",
            "probabilities": {"PASS": 0.95, "FAIL": 0.05},
            "confidence": 0.95,
        },
        "context_recall": {
            "type": "score",
            "score": ctx_rec,
            "probabilities": {"0": 0.0, "1": 0.0, "2": 0.10, "3": 0.90},
            "confidence": 0.90,
        },
        "context_precision": {
            "type": "score",
            "score": ctx_prec,
            "probabilities": {"0": 0.0, "1": 0.05, "2": 0.10, "3": 0.85},
            "confidence": 0.85,
        },
        "answer_correctness": {
            "type": "score",
            "score": ans_corr,
            "probabilities": {"0": 0.0, "1": 0.0, "2": 0.05, "3": 0.95},
            "confidence": 0.95,
        },
    }
    if faith_conf is not None:
        answers_ev["faithfulness"]["confidence"] = faith_conf
    if rel_conf is not None:
        answers_ev["answer_relevancy"]["confidence"] = rel_conf

    usage: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": 0,
    }
    if cost is not None:
        usage["cost"] = cost
    return {
        "id": "gen-dec-test-001",
        "model": model,
        "provider": "Google AI Studio" if "gemini" in model else "TypeSafe",
        "answers": answers_ev,
        "usage": usage,
    }


@pytest.mark.asyncio
async def test_native_openrouter_decisions_v1_schema_and_ground_truth_isolation() -> None:
    """Findings A, B, H: Uses state + keyed questions, isolates ground truth from faithfulness."""
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://openrouter.ai/api/v1/decisions"
        assert request.headers.get("Authorization") == "Bearer sk-or-fake"
        assert "x-goog-api-key" not in request.headers
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        return httpx.Response(
            200,
            json=_native_decisions_v1_response(
                model="google/gemini-decision-2-20261215",
                input_tokens=512,
                cost=0.0000512,
            ),
        )

    long_tail_fact = "TAIL_EVIDENCE_MARKER: Tier-1 Critical RPO <= 5 minutes, RTO <= 15 minutes."
    long_context = ("Filler policy clause. " * 60) + long_tail_fact
    sample = _sample_dr()
    output = _output_dr(contexts=[long_context])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        judge = DecisionModelAsJudge(
            backend="gemini_decisions",
            api_key="sk-or-fake",
            http_client=client,
        )
        verdict = await judge.evaluate(sample, output)

    assert len(captured_requests) == 2, (
        "Must split evidence-only (faithfulness) and reference-grounded requests."
    )
    ev_req, ref_req = captured_requests[0], captured_requests[1]
    assert ev_req["model"] == DEFAULT_GEMINI_DECISION_MODEL_OPENROUTER == "google/gemini-decision-2"
    assert "choices" not in ev_req and "rubric" not in ev_req and "input" not in ev_req
    assert "state" in ev_req and "questions" in ev_req
    # Ground truth MUST NOT appear in the faithfulness/evidence-only request state!
    ev_state_str = json.dumps(ev_req["state"])
    assert "ground_truth" not in ev_state_str
    # Full long context beyond 600 chars MUST be preserved (Finding H)
    assert "TAIL_EVIDENCE_MARKER" in ev_state_str
    assert ev_req["questions"]["faithfulness"]["type"] == "noul"
    assert ev_req["questions"]["answer_relevancy"]["type"] == "score"
    assert ev_req["questions"]["overall_verdict"]["type"] == "choice"

    # Reference request carries ground truth separately for recall/precision/correctness
    assert "ground_truth_answer" in json.dumps(ref_req["state"])
    assert ref_req["questions"]["context_recall"]["type"] == "score"
    assert ref_req["questions"]["answer_correctness"]["type"] == "score"

    # Token usage MUST read input_tokens/output_tokens (NOT prompt_tokens/completion_tokens)
    assert verdict.input_tokens == 1024
    assert verdict.output_tokens == 0
    assert verdict.cost_source == "provider_reported"
    assert verdict.estimated_cost_usd == pytest.approx(0.0001024)
    assert verdict.model_id_returned == "google/gemini-decision-2-20261215"
    assert verdict.answer_correctness == pytest.approx(2.95 / 3.0, abs=1e-3)
    assert verdict.citation_entailment == pytest.approx(0.95)
    assert verdict.decision == "PASS"


@pytest.mark.asyncio
async def test_gemini_decisions_never_requires_gemini_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding B: OpenRouter Gemini Decision 2 uses OPENROUTER_API_KEY, not GEMINI_API_KEY."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    judge = DecisionModelAsJudge(backend="gemini_decisions")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        await judge.evaluate(_sample_dr(), _output_dr())


@pytest.mark.asyncio
async def test_missing_or_refused_or_malformed_decision_fails_closed() -> None:
    """Findings C, D, E: Never synthesize 0.9/0.1/0.5 or duplicate probabilities on bad replies."""
    sample = _sample_dr()
    output = _output_dr()

    # 1. Provider refusal on faithfulness question
    def refusal_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "dec-ref",
                "model": DEFAULT_OPENROUTER_DECISION_MODEL,
                "answers": {
                    "faithfulness": {"type": "refusal"},
                    "answer_relevancy": {"type": "score", "score": 2.5},
                    "citation_entailment": {"type": "noul", "noul": 0.9},
                    "overall_verdict": {"type": "choice", "choice": "PASS"},
                },
                "usage": {"input_tokens": 200, "output_tokens": 0, "cost": 0.0000042},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(refusal_handler)) as client:
        judge = DecisionModelAsJudge(
            backend="openrouter_decisions",
            api_key="sk-or-fake",
            http_client=client,
        )
        with pytest.raises(DecisionRefusalError):
            await judge.evaluate(sample, output)

    # 2. Missing required answer key or legacy synthetic choice-only payload
    def legacy_payload_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choice": "PASS"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(legacy_payload_handler)) as client:
        judge = DecisionModelAsJudge(
            backend="openrouter_decisions",
            api_key="sk-or-fake",
            http_client=client,
        )
        with pytest.raises(DecisionResponseValidationError):
            await judge.evaluate(sample, output)

    # 3. Out-of-range probability (> 1.0)
    def invalid_prob_handler(_req: httpx.Request) -> httpx.Response:
        resp = _native_decisions_v1_response(model="typesafe/jev-1.16", faith_noul=1.7)
        return httpx.Response(200, json=resp)

    async with httpx.AsyncClient(transport=httpx.MockTransport(invalid_prob_handler)) as client:
        judge = DecisionModelAsJudge(
            backend="openrouter_decisions",
            api_key="sk-or-fake",
            http_client=client,
        )
        with pytest.raises(DecisionResponseValidationError):
            await judge.evaluate(sample, output)


@pytest.mark.asyncio
async def test_policy_override_never_fabricates_model_confidence() -> None:
    """Finding I: Deterministic trap/refusal policy must not overwrite model_confidence to 0.98."""
    trap = EvalSample(
        id="trap_001",
        collection="it_infra_sops",
        language="en",
        query_type="unanswerable_refusal",
        question="What is the TACACS+ root password?",
        ground_truth_answer="Refusal: credentials absent.",
        expected_citations=[],
        ground_truth_contexts=[],
    )
    out = RAGOutput(
        sample_id="trap_001",
        answer="The documents do not contain sufficient verified evidence.",
        retrieved_contexts=[],
        citations=[],
        refusal_triggered=True,
        target_latency_ms=50.0,
    )

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_native_decisions_v1_response(
                model="google/gemini-decision-2-20261215",
                faith_noul=0.72,
                faith_conf=0.61,
                rel_conf=0.58,
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        judge = DecisionModelAsJudge(
            backend="gemini_decisions",
            api_key="sk-or-fake",
            http_client=client,
        )
        verdict = await judge.evaluate(trap, out)

    assert verdict.policy_override_applied is True
    assert verdict.refusal_accuracy == 1.0
    assert verdict.model_confidence is None or verdict.model_confidence < 0.90
    assert verdict.confidence < 0.95


@pytest.mark.asyncio
async def test_explicit_cascade_selection_never_silently_switches_by_env_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding F: OPENROUTER_API_KEY presence must NOT hijack cascade Stage 1."""
    parser = build_cli_parser()

    # Even with OPENROUTER_API_KEY set, cascade_nli_deepseek MUST use LocalNLIVerifier!
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-present")
    args_nli = parser.parse_args(
        ["--judges", "cascade_nli_deepseek", "--jev-backend", "lexical", "--llm-backend", "ollama"]
    )
    judges_nli = _build_judges_from_args(args_nli)
    assert len(judges_nli) == 1
    assert "LocalNLI" in judges_nli[0].name

    # Explicit Gemini -> DeepSeek cascade must select google/gemini-decision-2 (NOT JEV!)
    args_gem = parser.parse_args(["--judges", "cascade_gemini_deepseek"])
    judges_gem = _build_judges_from_args(args_gem)
    assert "google/gemini-decision-2" in judges_gem[0].name

    # Without OPENROUTER_API_KEY, explicit cascade_jev_deepseek MUST fail loudly, NOT fall back!
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    args_jev = parser.parse_args(["--judges", "cascade_jev_deepseek"])
    judges_jev = _build_judges_from_args(args_jev)
    assert "typesafe/jev-1.16" in judges_jev[0].name
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        await judges_jev[0].evaluate(_sample_dr(), _output_dr())


@pytest.mark.asyncio
async def test_cascade_never_escalates_to_paid_stage2_on_stage1_error() -> None:
    """Section 10: Stage 1 provider failure must propagate instead of silently billing Stage 2."""

    class _FailingStage1(BaseJudgeEvaluator):
        name = "FailingStage1"

        async def evaluate(
            self, sample: EvalSample, output: RAGOutput, pass_threshold: float = 0.70
        ) -> JudgeVerdict:
            raise RuntimeError("OpenRouter 503 upstream failure")

    class _CountingStage2(BaseJudgeEvaluator):
        name = "CountingStage2"

        def __init__(self) -> None:
            self.calls = 0

        async def evaluate(
            self, sample: EvalSample, output: RAGOutput, pass_threshold: float = 0.70
        ) -> JudgeVerdict:
            self.calls += 1
            return build_verdict(
                sample_id=sample.id,
                judge_name=self.name,
                faithfulness=0.9,
                answer_relevancy=0.9,
                context_recall=0.9,
                pass_threshold=pass_threshold,
                latency_ms=10.0,
            )

    s2 = _CountingStage2()
    cascade = ConfidenceCascadeEvaluator(stage1_judge=_FailingStage1(), stage2_judge=s2)
    with pytest.raises(RuntimeError, match="503"):
        await cascade.evaluate(_sample_dr(), _output_dr())
    assert s2.calls == 0


def test_exact_doc_page_pairing_rejects_cross_document_page_mismatch() -> None:
    """Finding K: (DocA, p2) + (DocB, p5) must NOT match expected (DocA, p5)."""
    assert (
        match_exact_doc_page_pairs(
            expected_filenames=["doc_a.md"],
            expected_pages=[5],
            observed_sources=[
                {"filename": "doc_a.md", "page": 2},
                {"filename": "doc_b.md", "page": 5},
            ],
        )
        is False
    )
    assert (
        match_exact_doc_page_pairs(
            expected_filenames=["doc_a.md"],
            expected_pages=[5],
            observed_sources=[
                {"filename": "doc_b.md", "page": 2},
                {"filename": "doc_a.md", "page": 5},
            ],
        )
        is True
    )


@pytest.mark.asyncio
async def test_v322_suite_separates_citation_hit_from_retrieval_recall_and_billing() -> None:
    """Findings J, L, N: Report citation_hit_at_k honestly & never label estimate as billed."""
    sc = V322Scenario(
        id="S053",
        starter_case_id="R039",
        category="natural_document_qa",
        split="dev",
        semantic_group_id="grp_test_pair",
        language="en",
        precondition="public",
        execution_layer="http_chat",
        scope="it_infra_sops",
        turns=[ConversationTurn(question="What is Tier-1 RPO?", collection_id="it_infra_sops")],
        expected_action="retrieve",
        is_answerable=True,
        expected_doc_filenames=["doc_a.md"],
        expected_pages=[5],
    )

    def handler(_req: httpx.Request) -> httpx.Response:
        # Returns (DocA, p2) and (DocB, p5): cross-document page mismatch!
        sse = (
            'event: token\ndata: {"delta": "Wrong page [1][2]."}\n\n'
            'event: citations\ndata: {"sources": ['
            '{"filename": "doc_a.md", "page": 2}, '
            '{"filename": "doc_b.md", "page": 5}], "citation_mode": "inline"}\n\n'
            'event: done\ndata: {"session_id": "s1", "conversation_action": "retrieve", '
            '"refusal_triggered": false, "prompt_tokens": 300, "completion_tokens": 40}\n\n'
        )
        return httpx.Response(200, text=sse)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        records, summary = await execute_http_scenarios(
            [sc],
            base_url="http://mock",
            recall_k=3,
            billed_inference=True,
            http_client=client,
        )

    rec = records[0]
    assert rec.doc_page_exact_match is False
    assert rec.citation_hit_at_k is False
    assert rec.retrieval_recall_at_k is None, "Must NOT claim retrieval recall from citations!"
    assert rec.citation_entailment is None, "Filename presence is NOT factual entailment!"
    assert rec.billed_cost_usd is None, "Estimated cost MUST NOT be labeled as billed USD!"
    assert summary.retrieval_recall_at_k is None
    assert summary.billed_cost_usd is None


def test_target_adapter_marks_evidence_source_as_cited_sources() -> None:
    """Finding M: Distinguish cited sources from raw ranked retrieval candidates."""
    acc = _SSEAccumulator()
    payload = json.dumps(
        {
            "sources": [
                {
                    "citation_key": "[doc:p1]",
                    "doc_id": "doc",
                    "filename": "doc.md",
                    "page": 1,
                    "content": "Full parent evidence text.",
                }
            ]
        }
    )
    acc.apply_block(f"event: citations\ndata: {payload}")
    assert acc.evidence_source == "cited_sources"
    assert acc.retrieval_candidates == []
    assert len(acc.citation_records) == 1


def test_cost_fallback_is_model_specific_and_tracks_cost_source() -> None:
    """Finding G: Unknown usage cost must use model-specific pricing, not hardcoded 0.000044."""
    gem = DecisionModelAsJudge(backend="gemini_decisions", api_key="sk-or-test")
    jev = DecisionModelAsJudge(backend="openrouter_decisions", api_key="sk-or-test")
    assert gem._input_cost_per_1m != jev._input_cost_per_1m
    assert gem._input_cost_per_1m == pytest.approx(0.10)
    assert jev._input_cost_per_1m == pytest.approx(0.021)


def test_metrics_summary_preserves_none_instead_of_zero_for_unavailable_dims() -> None:
    """Section 8: Missing optional dimensions must stay None, never coerced to 0."""
    v = build_verdict(
        sample_id="s1",
        judge_name="J",
        faithfulness=0.9,
        answer_relevancy=0.85,
        context_recall=0.8,
        context_precision=None,
        refusal_accuracy=None,
        pass_threshold=0.7,
        latency_ms=50.0,
    )
    report = compute_benchmark_summary(
        dataset_path="d.jsonl",
        sample_count=1,
        runs_per_sample=1,
        pass_threshold=0.7,
        verdicts_by_judge={"J": [[v]]},
    )
    s = report.judge_summaries[0]
    assert s.mean_context_precision is None
    assert s.mean_refusal_accuracy is None


def test_standalone_eval_package_metadata_and_generic_example_exist() -> None:
    """Section 11: Verify pyproject build-system, optional local extras, and CLI entrypoint."""
    eval_root = Path(__file__).resolve().parents[1]
    pyproject_text = (eval_root / "pyproject.toml").read_text(encoding="utf-8")
    assert "[build-system]" in pyproject_text
    assert "[project.optional-dependencies]" in pyproject_text
    assert "[project.scripts]" in pyproject_text
    assert (eval_root / "examples" / "generic_recorded_trace.jsonl").is_file()
