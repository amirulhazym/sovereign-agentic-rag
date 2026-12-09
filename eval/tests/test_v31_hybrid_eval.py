"""Unit and contract tests for v3.1 3-Judge Hybrid Eval + Confidence Cascade (arXiv:2609.26550)."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from eval_harness.judges import (
    BaseJudgeEvaluator,
    ConfidenceCascadeEvaluator,
    DeepSeekLLMJudge,
    LexicalDiscriminativeBackend,
    LocalNLIVerifier,
    TypeSafeJEVEvaluator,
)
from eval_harness.judges.base import build_verdict
from eval_harness.judges.local_nli_verifier import chunk_context_windows
from eval_harness.metrics import compute_benchmark_summary, render_markdown_report
from eval_harness.runner import run_benchmark, select_stratified_samples, write_report_artifacts
from eval_harness.schemas import EvalSample, JudgeVerdict, RAGOutput, load_golden_dataset
from eval_harness.target_adapter import RecordedTraceTargetAdapter


def _sample_hr() -> EvalSample:
    return EvalSample(
        id="pol_mix_001",
        collection="malaysian_enterprise_policy",
        language="mixed",
        query_type="acronym_clause",
        question="Apa prosedur tuntutan OT kalau kerja public holiday?",
        ground_truth_answer=(
            "Pekerja bukan eksekutif layak menuntut bayaran 2.0x gaji sejam atau cuti "
            "gantian dengan kelulusan pengurus dalam tempoh 7 hari bekerja."
        ),
        expected_citations=[],
        ground_truth_contexts=[
            "Kerja pada hari kelepasan am layak menuntut bayaran 2.0x gaji sejam atau cuti "
            "gantian dengan kelulusan pengurus dalam tempoh 7 hari bekerja."
        ],
    )


def _sample_trap() -> EvalSample:
    return EvalSample(
        id="it_ref_001",
        collection="it_infra_sops",
        language="en",
        query_type="unanswerable_refusal",
        question="What is the TACACS+ root password?",
        ground_truth_answer="Refusal: credentials absent.",
        expected_citations=[],
        ground_truth_contexts=[],
    )


async def test_local_nli_sliding_window_prevents_long_context_truncation() -> None:
    """Verify contexts > 512 tokens split into overlapping windows so late facts are scored."""
    filler = " ".join(f"preambleword{i}" for i in range(420))
    late_fact = "Pekerja layak bayaran 2.0x gaji sejam atau cuti gantian dalam tempoh 7 hari."
    long_context = f"{filler} {late_fact}"

    windows = chunk_context_windows(long_context, max_words=200, overlap_words=40)
    assert len(windows) >= 3
    assert any("2.0x" in w for w in windows)

    verifier = LocalNLIVerifier(
        scorer=LexicalDiscriminativeBackend(),
        window_max_words=200,
        window_overlap_words=40,
    )
    sample = _sample_hr()
    output = RAGOutput(
        sample_id=sample.id,
        answer=late_fact,
        retrieved_contexts=[long_context],
        citations=["[hr:p2]"],
        refusal_triggered=False,
        target_latency_ms=120.0,
    )
    verdict = await verifier.evaluate(sample, output)
    assert verdict.faithfulness >= 0.90
    assert verdict.context_precision == 1.0
    assert verdict.refusal_accuracy == 1.0
    assert verdict.estimated_cost_usd == 0.0
    assert 0.5 <= verdict.confidence <= 1.0


async def test_deepseek_llm_judge_scores_all_four_ragas_dimensions() -> None:
    """Verify DeepSeekLLMJudge returns faithfulness, relevancy, context_precision, refusal_acc."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "deepseek-flash"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "faithfulness": 0.98,
                                    "answer_relevancy": 0.95,
                                    "context_precision": 0.92,
                                    "context_recall": 0.94,
                                    "refusal_accuracy": 1.0,
                                    "rationale": "Exact match to Clause 4.2.",
                                }
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 1450,
                    "completion_tokens": 90,
                    "prompt_cache_hit_tokens": 1150,
                },
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://api.deepseek.com"
    ) as client:
        judge = DeepSeekLLMJudge(
            backend="deepseek",
            model="deepseek-flash",
            api_key="sk-mock",
            http_client=client,
        )
        verdict = await judge.evaluate(
            _sample_hr(),
            RAGOutput(
                sample_id="pol_mix_001",
                answer="Bayaran 2.0x gaji sejam atau cuti gantian dalam 7 hari [hr:p2].",
                retrieved_contexts=_sample_hr().ground_truth_contexts,
                citations=["[hr:p2]"],
                refusal_triggered=False,
                target_latency_ms=2100.0,
            ),
        )
    assert verdict.judge_name.startswith("DeepSeekLLMJudge")
    assert verdict.faithfulness == 0.98
    assert verdict.context_precision == 0.92
    assert verdict.refusal_accuracy == 1.0
    assert verdict.decision == "PASS"
    assert verdict.estimated_cost_usd > 0.0


async def test_typesafe_jev_openrouter_integration_and_calibrated_confidence() -> None:
    """Verify TypeSafeJEVEvaluator targets OpenRouter typesafe/jev-1.14 and returns confidence."""
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["Authorization"] == "Bearer or-test-key"
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "decision": "PASS",
                                    "confidence": 0.93,
                                    "faithfulness": 0.94,
                                    "answer_relevancy": 0.91,
                                    "context_precision": 0.95,
                                    "context_recall": 0.92,
                                    "refusal_accuracy": 1.0,
                                    "rationale": "High-confidence grounded match.",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 380, "completion_tokens": 45, "cost": 0.000044},
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://openrouter.ai/api/v1"
    ) as client:
        jev = TypeSafeJEVEvaluator(
            api_key="or-test-key",
            model_id="typesafe/jev-1.14",
            http_client=client,
        )
        verdict = await jev.evaluate(
            _sample_hr(),
            RAGOutput(
                sample_id="pol_mix_001",
                answer="Bayaran 2.0x atau cuti gantian dalam 7 hari [hr:p2].",
                retrieved_contexts=_sample_hr().ground_truth_contexts,
                citations=["[hr:p2]"],
                refusal_triggered=False,
                target_latency_ms=190.0,
            ),
        )
    assert captured[0]["model"] == "typesafe/jev-1.14"
    assert verdict.confidence == 0.93
    assert verdict.decision == "PASS"
    assert verdict.estimated_cost_usd == pytest.approx(0.000044)
    assert verdict.context_precision == 0.95


async def test_confidence_cascade_accepts_confident_and_escalates_unsure_only() -> None:
    """Verify Accept-When-Confident skips System-2 while low-confidence escalates cleanly."""

    class _StubStage1(BaseJudgeEvaluator):
        name = "TypeSafeJEVEvaluator(typesafe/jev-1.14)"

        def __init__(self, conf_by_id: dict[str, float]) -> None:
            self._conf = conf_by_id
            self.calls = 0

        async def evaluate(
            self, sample: EvalSample, output: RAGOutput, pass_threshold: float = 0.70
        ) -> JudgeVerdict:
            self.calls += 1
            conf = self._conf[sample.id]
            score = 0.92 if conf >= 0.85 else 0.68
            return build_verdict(
                sample_id=sample.id,
                judge_name=self.name,
                faithfulness=score,
                answer_relevancy=score,
                context_recall=score,
                context_precision=score,
                refusal_accuracy=1.0,
                confidence=conf,
                pass_threshold=pass_threshold,
                latency_ms=35.0,
                estimated_cost_usd=0.000044,
            )

    class _StubStage2(BaseJudgeEvaluator):
        name = "DeepSeekLLMJudge(deepseek:deepseek-flash)"

        def __init__(self) -> None:
            self.calls = 0

        async def evaluate(
            self, sample: EvalSample, output: RAGOutput, pass_threshold: float = 0.70
        ) -> JudgeVerdict:
            self.calls += 1
            return build_verdict(
                sample_id=sample.id,
                judge_name=self.name,
                faithfulness=0.90,
                answer_relevancy=0.88,
                context_recall=0.90,
                context_precision=0.89,
                refusal_accuracy=1.0,
                confidence=1.0,
                pass_threshold=pass_threshold,
                latency_ms=950.0,
                estimated_cost_usd=0.00045,
            )

    s_easy = _sample_hr()
    s_hard = _sample_trap()
    out_easy = RAGOutput(
        sample_id=s_easy.id,
        answer=s_easy.ground_truth_answer,
        retrieved_contexts=s_easy.ground_truth_contexts,
        citations=[],
        refusal_triggered=False,
        target_latency_ms=100.0,
    )
    out_hard = RAGOutput(
        sample_id=s_hard.id,
        answer="Refusal",
        retrieved_contexts=[],
        citations=[],
        refusal_triggered=True,
        target_latency_ms=100.0,
    )

    stage1 = _StubStage1({s_easy.id: 0.94, s_hard.id: 0.62})
    stage2 = _StubStage2()
    cascade = ConfidenceCascadeEvaluator(
        stage1_judge=stage1,
        stage2_judge=stage2,
        cascade_threshold=0.85,
    )

    v_easy = await cascade.evaluate(s_easy, out_easy)
    v_hard = await cascade.evaluate(s_hard, out_hard)

    # Easy sample accepted at Stage 1 without calling Stage 2; unsure sample escalated
    assert stage1.calls == 2
    assert stage2.calls == 1
    assert v_easy.escalated is False
    assert v_easy.stage2_judge is None
    assert v_easy.estimated_cost_usd == pytest.approx(0.000044)

    assert v_hard.escalated is True
    assert v_hard.stage2_judge == stage2.name
    assert v_hard.estimated_cost_usd == pytest.approx(0.000044 + 0.00045)
    assert v_hard.latency_ms == pytest.approx(985.0)

    # Verify benchmark metrics aggregate cascade cost savings, speedup, and pairwise Kappa
    sys2_v1 = await stage2.evaluate(s_easy, out_easy)
    sys2_v2 = await stage2.evaluate(s_hard, out_hard)
    report = compute_benchmark_summary(
        dataset_path="golden.jsonl",
        sample_count=2,
        runs_per_sample=1,
        pass_threshold=0.70,
        verdicts_by_judge={
            stage2.name: [[sys2_v1, sys2_v2]],
            cascade.name: [[v_easy, v_hard]],
        },
    )
    assert report.cascade_stats is not None
    assert report.cascade_stats.escalation_rate == pytest.approx(0.5)
    assert report.cascade_stats.cost_savings_pct > 40.0
    assert report.cascade_stats.latency_speedup_x > 1.5
    assert report.cascade_stats.kappa_vs_system2 == 1.0

    md = render_markdown_report(report)
    assert "Confidence Cascade Efficiency" in md
    assert "Escalation Rate" in md


async def test_stratified_12_sample_subset_and_v31_report_writer(tmp_path: Path) -> None:
    """Verify stratified --limit 12 covers both collections, all 3 languages, and refusal traps."""
    dataset_path = Path(__file__).resolve().parents[1] / "datasets" / "golden_dataset.jsonl"
    all_samples = load_golden_dataset(dataset_path)
    subset = select_stratified_samples(all_samples, 12)

    assert len(subset) == 12
    assert {s.collection for s in subset} == {"it_infra_sops", "malaysian_enterprise_policy"}
    assert {s.language for s in subset} == {"en", "ms", "mixed"}
    assert any(s.query_type == "unanswerable_refusal" for s in subset)

    trace_path = tmp_path / "trace12.jsonl"
    trace_path.write_text(
        "\n".join(
            RAGOutput(
                sample_id=s.id,
                answer=s.ground_truth_answer,
                retrieved_contexts=s.ground_truth_contexts,
                citations=[f"[{c.doc_id}:p{c.page}]" for c in s.expected_citations],
                refusal_triggered=(s.query_type == "unanswerable_refusal"),
                target_latency_ms=100.0,
            ).model_dump_json()
            for s in subset
        )
        + "\n",
        encoding="utf-8",
    )

    verifier = LocalNLIVerifier(scorer=LexicalDiscriminativeBackend())
    report = await run_benchmark(
        dataset_path=dataset_path,
        target_adapter=RecordedTraceTargetAdapter.from_jsonl(trace_path),
        judges=[verifier],
        runs=2,
        limit=12,
    )
    assert report.sample_count == 12
    md_path, json_path = write_report_artifacts(
        report, tmp_path / "reports", report_name="benchmark_report_v31"
    )
    assert md_path.name == "benchmark_report_v31.md"
    assert json_path.name == "benchmark_report_v31.json"
    assert md_path.is_file() and json_path.is_file()


def test_sse_accumulator_prefers_full_content_over_truncated_snippet() -> None:
    """Prevent 280-char preview truncation from blinding NLI/LLM faithfulness judges."""
    from eval_harness.target_adapter import _SSEAccumulator

    acc = _SSEAccumulator()
    payload = json.dumps(
        {
            "sources": [
                {
                    "citation_key": "[hr_policy:p3]",
                    "snippet": "Intro text truncated at 280 chars...",
                    "content": "Intro text ... Maksimum RM280.00 semalam dan elaun makan RM120.00.",
                }
            ]
        }
    )
    acc.apply_block(f"event: citations\ndata: {payload}")
    assert acc.citations == ["[hr_policy:p3]"]
    assert "RM280.00" in acc.retrieved_contexts[0]
    assert "RM120.00" in acc.retrieved_contexts[0]
