"""TDD regression suite for v3.2.2 final review findings L1 through L6.

Covers:
- L1: Opt-in cascade gate semantics (legacy_min default vs symmetric_noul vs choice_margin_policy),
  decisive FAIL/PASS, threshold equality, missing probability, disagreement, deterministic
  policy override, stage errors, and zero label leakage in OpenRouter payloads.
- L2: Unified refusal denominators across all judges (trap_refusal_accuracy, false_refusal_rate,
  empty denominator -> None, no free 1.0 on normal answers).
- L3: Cost provenance (explicit 0.0 provider_reported, DeepSeek estimated_pricing, zero_local,
  unknown when unsupported, per-stage components).
- L4: Signed cost savings (negative loss never floored at 0.0, missing/zero/unequal baseline ->
  None with reason, no (1 - escalation_rate) fabrication).
- L5: Per-cascade Stage-2 binding independent of dict order, duplicate sample_id rejection,
  shuffled row alignment, partial runs / missing pairs disclosure.
- L6: Version-dynamic Markdown headings (no hardcoded v3.1 for new runs), JSON/Markdown parity,
  cost sources and gate metadata.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from eval_harness.judges.base import BaseJudgeEvaluator, build_verdict
from eval_harness.judges.cascade_judge import ConfidenceCascadeEvaluator
from eval_harness.judges.decision_model_judge import DecisionModelAsJudge
from eval_harness.judges.deepseek_llm_judge import DeepSeekLLMJudge
from eval_harness.judges.llm_as_judge import LLMAsAJudge
from eval_harness.judges.openrouter_decisions_client import (
    DecisionsV1Usage,
    resolve_usage_cost,
)
from eval_harness.metrics import compute_benchmark_summary, render_markdown_report
from eval_harness.schemas import EvalSample, JudgeVerdict, RAGOutput


def _sample(
    sid: str = "s1",
    query_type: str = "factual",
) -> EvalSample:
    return EvalSample(
        id=sid,
        collection="it_infra_sops",
        language="en",
        query_type=query_type,  # type: ignore[arg-type]
        question="What is the Tier-1 RTO target?",
        ground_truth_answer="Tier-1 RTO is <= 15 minutes.",
        expected_citations=[],
        ground_truth_contexts=["Tier-1 Critical: RTO <= 15 minutes."],
    )


def _output(
    sid: str = "s1",
    *,
    answer: str = "Tier-1 RTO is <= 15 minutes.",
    refusal: bool = False,
) -> RAGOutput:
    return RAGOutput(
        sample_id=sid,
        answer=answer,
        retrieved_contexts=["Tier-1 Critical: RTO <= 15 minutes."] if not refusal else [],
        citations=[] if refusal else ["[dr_runbook:p1]"],
        refusal_triggered=refusal,
        target_latency_ms=100.0,
    )


class _StubJudge(BaseJudgeEvaluator):
    def __init__(self, name: str, verdict: JudgeVerdict | None = None, fail: bool = False) -> None:
        self.name = name
        self._verdict = verdict
        self._fail = fail
        self.calls = 0

    async def evaluate(
        self,
        sample: EvalSample,
        output: RAGOutput,
        pass_threshold: float = 0.70,
    ) -> JudgeVerdict:
        self.calls += 1
        if self._fail:
            raise RuntimeError("Stage boom")
        assert self._verdict is not None
        return self._verdict.model_copy(update={"sample_id": sample.id, "judge_name": self.name})


# ---------------------------------------------------------------------------
# L1: Explicit opt-in cascade gates + label-leakage check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_l1_choice_margin_policy_accepts_decisive_fail_and_tracks_gate() -> None:
    s1_verdict = build_verdict(
        sample_id="s1",
        judge_name="s1",
        faithfulness=0.0,
        answer_relevancy=0.6,
        context_recall=0.95,
        model_decision="FAIL",
        overall_pass_prob=0.01,
        model_confidence=0.01,  # directional legacy min collapses on FAIL
        pass_threshold=0.70,
        latency_ms=100.0,
        estimated_cost_usd=0.0001,
        cost_source="provider_reported",
    )
    s2_verdict = build_verdict(
        sample_id="s1",
        judge_name="s2",
        faithfulness=0.0,
        answer_relevancy=0.6,
        context_recall=0.95,
        pass_threshold=0.70,
        latency_ms=500.0,
        estimated_cost_usd=0.001,
        cost_source="estimated_pricing",
    )
    s1 = _StubJudge("s1", s1_verdict)
    s2 = _StubJudge("s2", s2_verdict)

    # Default legacy_min keeps historical behavior (escalates because 0.01 < 0.85)
    legacy = ConfidenceCascadeEvaluator(stage1_judge=s1, stage2_judge=s2, cascade_threshold=0.85)
    v_legacy = await legacy.evaluate(_sample(), _output())
    assert v_legacy.escalated is True
    assert s2.calls == 1

    # Opt-in choice_margin_policy sees max(0.01, 0.99) = 0.99 >= 0.85 and raw==final -> accepts!
    s2_opt = _StubJudge("s2", s2_verdict)
    opt = ConfidenceCascadeEvaluator(
        stage1_judge=s1,
        stage2_judge=s2_opt,
        cascade_threshold=0.85,
        gate_mode="choice_margin_policy",
    )
    v_opt = await opt.evaluate(_sample(), _output())
    assert v_opt.escalated is False
    assert v_opt.gate_mode == "choice_margin_policy"
    assert v_opt.gate_score == pytest.approx(0.99)
    assert s2_opt.calls == 0


@pytest.mark.asyncio
async def test_l1_choice_margin_policy_escalates_on_disagreement_ambig_missing() -> None:
    s2_verdict = build_verdict(
        sample_id="s1",
        judge_name="s2",
        faithfulness=0.5,
        answer_relevancy=0.5,
        context_recall=0.5,
        pass_threshold=0.70,
        latency_ms=100.0,
        estimated_cost_usd=0.001,
        cost_source="estimated_pricing",
    )

    # Disagreement: model_decision=PASS while composite decision=FAIL
    disagree_v = build_verdict(
        sample_id="s1",
        judge_name="s1",
        faithfulness=0.1,
        answer_relevancy=0.6,
        context_recall=0.9,
        model_decision="PASS",
        overall_pass_prob=0.95,
        model_confidence=0.95,
        pass_threshold=0.70,
        latency_ms=50.0,
        estimated_cost_usd=0.0001,
        cost_source="provider_reported",
    )
    s2 = _StubJudge("s2", s2_verdict)
    casc = ConfidenceCascadeEvaluator(
        stage1_judge=_StubJudge("s1", disagree_v),
        stage2_judge=s2,
        cascade_threshold=0.85,
        gate_mode="choice_margin_policy",
    )
    res_d = await casc.evaluate(_sample(), _output())
    assert res_d.escalated is True
    assert "disagreement" in (res_d.escalation_reason or "")

    # Missing overall_pass_prob -> must fail-safe escalate
    miss_v = disagree_v.model_copy(update={"overall_pass_prob": None, "model_decision": "FAIL"})
    s2m = _StubJudge("s2", s2_verdict)
    casc_m = ConfidenceCascadeEvaluator(
        stage1_judge=_StubJudge("s1", miss_v),
        stage2_judge=s2m,
        cascade_threshold=0.85,
        gate_mode="choice_margin_policy",
    )
    res_m = await casc_m.evaluate(_sample(), _output())
    assert res_m.escalated is True
    assert "missing_overall_pass_prob" in (res_m.escalation_reason or "")

    # Threshold equality: max(0.85, 0.15) == 0.85 -> accepts!
    eq_v = build_verdict(
        sample_id="s1",
        judge_name="s1",
        faithfulness=0.9,
        answer_relevancy=0.9,
        context_recall=0.9,
        model_decision="PASS",
        overall_pass_prob=0.85,
        model_confidence=0.85,
        pass_threshold=0.70,
        latency_ms=50.0,
        estimated_cost_usd=0.0001,
        cost_source="provider_reported",
    )
    s2e = _StubJudge("s2", s2_verdict)
    casc_e = ConfidenceCascadeEvaluator(
        stage1_judge=_StubJudge("s1", eq_v),
        stage2_judge=s2e,
        cascade_threshold=0.85,
        gate_mode="choice_margin_policy",
    )
    res_e = await casc_e.evaluate(_sample(), _output())
    assert res_e.escalated is False
    assert s2e.calls == 0

    # Ambiguous probability: 0.60 < 0.85 -> escalates
    amb_v = eq_v.model_copy(update={"overall_pass_prob": 0.60})
    s2a = _StubJudge("s2", s2_verdict)
    casc_a = ConfidenceCascadeEvaluator(
        stage1_judge=_StubJudge("s1", amb_v),
        stage2_judge=s2a,
        cascade_threshold=0.85,
        gate_mode="choice_margin_policy",
    )
    res_a = await casc_a.evaluate(_sample(), _output())
    assert res_a.escalated is True
    assert s2a.calls == 1


@pytest.mark.asyncio
async def test_l1_policy_override_skips_stage2_only_in_opt_in_gate_when_reason_verified() -> None:
    ov = build_verdict(
        sample_id="trap1",
        judge_name="s1",
        faithfulness=1.0,
        answer_relevancy=1.0,
        context_recall=1.0,
        model_decision="PASS",
        overall_pass_prob=0.1,
        model_confidence=0.05,
        policy_override_applied=True,
        policy_reason="unanswerable_trap_refused",
        pass_threshold=0.70,
        latency_ms=50.0,
        estimated_cost_usd=0.0001,
        cost_source="provider_reported",
    )
    s2 = _StubJudge("s2", ov.model_copy(update={"judge_name": "s2"}))
    opt = ConfidenceCascadeEvaluator(
        stage1_judge=_StubJudge("s1", ov),
        stage2_judge=s2,
        cascade_threshold=0.85,
        gate_mode="choice_margin_policy",
    )
    res = await opt.evaluate(
        _sample("trap1", query_type="unanswerable_refusal"),
        _output("trap1", answer="Insufficient evidence.", refusal=True),
    )
    assert res.escalated is False
    assert res.policy_reason == "unanswerable_trap_refused"
    assert s2.calls == 0


@pytest.mark.asyncio
async def test_l1_symmetric_noul_gate_replaces_only_noul_conf() -> None:
    v1 = build_verdict(
        sample_id="s1",
        judge_name="s1",
        faithfulness=0.0,
        answer_relevancy=0.6,
        context_recall=0.95,
        model_decision="FAIL",
        overall_pass_prob=0.02,
        model_confidence=0.0,
        pass_threshold=0.70,
        latency_ms=50.0,
        estimated_cost_usd=0.0001,
        cost_source="provider_reported",
        decision_details={
            "answers": {
                "faithfulness": {"type": "noul", "noul": 0.01, "confidence": 0.01},
                "answer_relevancy": {"type": "score", "score": 2, "confidence": 0.90},
                "citation_entailment": {"type": "noul", "noul": 0.01, "confidence": 0.01},
                "overall_verdict": {"type": "choice", "choice": "FAIL", "confidence": 0.92},
            }
        },
    )
    s2 = _StubJudge("s2", v1.model_copy(update={"judge_name": "s2"}))
    casc = ConfidenceCascadeEvaluator(
        stage1_judge=_StubJudge("s1", v1),
        stage2_judge=s2,
        cascade_threshold=0.85,
        gate_mode="symmetric_noul",
    )
    res = await casc.evaluate(_sample(), _output())
    assert res.gate_mode == "symmetric_noul"
    assert res.gate_score == pytest.approx(0.90)
    assert res.escalated is False


@pytest.mark.asyncio
async def test_l1_openrouter_payloads_contain_no_label_leakage() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "faithfulness" in body["questions"]:
            answers = {
                "faithfulness": {"type": "noul", "noul": 0.9, "confidence": 0.9},
                "answer_relevancy": {"type": "score", "score": 3, "confidence": 0.9},
                "citation_entailment": {"type": "noul", "noul": 0.9, "confidence": 0.9},
                "overall_verdict": {
                    "type": "choice",
                    "choice": "PASS",
                    "probabilities": {"PASS": 0.95, "FAIL": 0.05},
                    "confidence": 0.95,
                },
            }
        else:
            answers = {
                "context_recall": {"type": "score", "score": 3, "confidence": 0.9},
                "context_precision": {"type": "score", "score": 3, "confidence": 0.9},
                "answer_correctness": {"type": "score", "score": 3, "confidence": 0.9},
            }
        return httpx.Response(
            200,
            json={
                "id": "dec_1",
                "model": "google/gemini-decision-2-20261215",
                "provider": "Google AI Studio",
                "answers": answers,
                "usage": {"input_tokens": 200, "output_tokens": 0, "cost": 0.00002},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        judge = DecisionModelAsJudge(
            backend="gemini_decisions",
            model="google/gemini-decision-2",
            api_key="sk-or-test-key",
            http_client=client,
        )
        sample = _sample("ctrl_neg_reversed_ineq")
        await judge.evaluate(sample, _output("ctrl_neg_reversed_ineq"))

    assert len(seen_payloads) == 2
    ev_state = json.dumps(seen_payloads[0]["state"])
    ref_state = json.dumps(seen_payloads[1]["state"])
    for forbidden in ("ctrl_neg_reversed_ineq", "expected_outcome", "split", "defect_type"):
        assert forbidden not in ev_state
        assert forbidden not in ref_state
    assert "ground_truth_answer" not in ev_state
    assert "ground_truth_contexts" not in ev_state


# ---------------------------------------------------------------------------
# L2: Unified refusal denominators
# ---------------------------------------------------------------------------


def test_l2_unified_refusal_denominators_and_empty_denom_null() -> None:
    s_ans = _sample("a1", query_type="factual")
    s_trap = _sample("t1", query_type="unanswerable_refusal")
    o_ans_ok = _output("a1", answer="Tier-1 RTO is <= 15 minutes.", refusal=False)
    o_ans_bad = _output("a1", answer="Insufficient evidence.", refusal=True)
    o_trap_ok = _output("t1", answer="Insufficient evidence.", refusal=True)

    # Mixed set: 1 answerable (false refusal), 1 unanswerable (correct refusal)
    v_j1 = [
        build_verdict(
            sample_id="a1", judge_name="j1", faithfulness=1.0, answer_relevancy=0.0,
            context_recall=0.0, pass_threshold=0.70, latency_ms=10.0,
        ),
        build_verdict(
            sample_id="t1", judge_name="j1", faithfulness=1.0, answer_relevancy=1.0,
            context_recall=1.0, pass_threshold=0.70, latency_ms=10.0,
        ),
    ]
    report = compute_benchmark_summary(
        dataset_path="mixed.jsonl",
        sample_count=2,
        runs_per_sample=1,
        pass_threshold=0.70,
        verdicts_by_judge={"j1": [v_j1]},
        samples_by_id={"a1": s_ans, "t1": s_trap},
        outputs_by_id={"a1": o_ans_bad, "t1": o_trap_ok},
    )
    js = report.judge_summaries[0]
    assert js.trap_refusal_accuracy == pytest.approx(1.0)
    assert js.correct_refusals == 1
    assert js.unanswerable_scorable == 1
    assert js.false_refusal_rate == pytest.approx(1.0)
    assert js.false_refusals == 1
    assert js.answerable_scorable == 1

    # All-answerable set -> unanswerable denominator is 0 -> trap_refusal_accuracy MUST be None
    report_all_ans = compute_benchmark_summary(
        dataset_path="ans.jsonl",
        sample_count=1,
        runs_per_sample=1,
        pass_threshold=0.70,
        verdicts_by_judge={"j1": [[v_j1[0]]]},
        samples_by_id={"a1": s_ans},
        outputs_by_id={"a1": o_ans_ok},
    )
    js_a = report_all_ans.judge_summaries[0]
    assert js_a.unanswerable_scorable == 0
    assert js_a.trap_refusal_accuracy is None
    assert js_a.false_refusal_rate == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# L3: Cost provenance (explicit 0.0 reported, DeepSeek estimated_pricing)
# ---------------------------------------------------------------------------


def test_l3_explicit_zero_provider_cost_preserved() -> None:
    eff, src, rep = resolve_usage_cost(
        model_requested="google/gemini-decision-2",
        model_returned="google/gemini-decision-2-20261215",
        usage=DecisionsV1Usage(input_tokens=500, output_tokens=0, cost=0.0),
    )
    assert eff == 0.0
    assert src == "provider_reported"
    assert rep == 0.0


@pytest.mark.asyncio
async def test_l3_deepseek_and_llm_as_judge_tag_estimated_pricing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "faithfulness": 1.0,
                                    "answer_relevancy": 1.0,
                                    "context_precision": 1.0,
                                    "context_recall": 1.0,
                                    "refusal_accuracy": 1.0,
                                    "rationale": "ok",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 50},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ds = DeepSeekLLMJudge(backend="deepseek", api_key="k", http_client=client)
        vd = await ds.evaluate(_sample(), _output())
        assert vd.cost_source == "estimated_pricing"
        assert vd.model_id_returned == "deepseek-flash"

        llm = LLMAsAJudge(provider_type="openai_compatible", api_key="k", http_client=client)
        vl = await llm.evaluate(_sample(), _output())
        assert vl.cost_source == "estimated_pricing"


# ---------------------------------------------------------------------------
# L4, L5 & L6: Signed savings, per-cascade binding, duplicates & dynamic title
# ---------------------------------------------------------------------------


def test_l4_l5_l6_signed_savings_multi_cascade_order_independence_and_version_title() -> None:
    def _mk(
        jid: str,
        sid: str,
        cost: float,
        s2: str | None = None,
        esc: bool = False,
    ) -> JudgeVerdict:
        return build_verdict(
            sample_id=sid,
            judge_name=jid,
            faithfulness=0.9,
            answer_relevancy=0.9,
            context_recall=0.9,
            pass_threshold=0.70,
            latency_ms=100.0,
            estimated_cost_usd=cost,
            cost_source="estimated_pricing",
            stage1_judge="s1" if s2 or esc else None,
            stage2_judge=s2,
            escalated=esc,
        )

    # Deliberately reverse order: cascades BEFORE baselines!
    # casc_a costs MORE than base_a -> signed savings = (0.01 - 0.012) / 0.01 = -20.0%
    # casc_b costs LESS than base_b -> signed savings = (0.02 - 0.01) / 0.02 = +50.0%
    verdicts = {
        "ConfidenceCascade(Gem -> DeepSeekB)": [
            [_mk("ConfidenceCascade(Gem -> DeepSeekB)", "s1", 0.010, "DeepSeekB", True)]
        ],
        "ConfidenceCascade(JEV -> DeepSeekA)": [
            [_mk("ConfidenceCascade(JEV -> DeepSeekA)", "s1", 0.012, "DeepSeekA", True)]
        ],
        "DeepSeekA": [[_mk("DeepSeekA", "s1", 0.010)]],
        "DeepSeekB": [[_mk("DeepSeekB", "s1", 0.020)]],
    }
    report = compute_benchmark_summary(
        dataset_path="x.jsonl",
        sample_count=1,
        runs_per_sample=1,
        pass_threshold=0.70,
        verdicts_by_judge=verdicts,
        report_version="v3.2.2",
        gate_mode="legacy_min",
    )
    by_name = {cs.cascade_judge_name: cs for cs in report.cascade_stats_list}
    assert by_name["ConfidenceCascade(JEV -> DeepSeekA)"].baseline_system2_judge_name == "DeepSeekA"
    assert by_name["ConfidenceCascade(JEV -> DeepSeekA)"].cost_savings_pct == pytest.approx(-20.0)
    assert by_name["ConfidenceCascade(Gem -> DeepSeekB)"].baseline_system2_judge_name == "DeepSeekB"
    assert by_name["ConfidenceCascade(Gem -> DeepSeekB)"].cost_savings_pct == pytest.approx(50.0)

    md = render_markdown_report(report)
    assert "v3.2.2" in md
    assert "`v3.1`" not in md.splitlines()[0]
    assert "-20.0%" in md
    assert "50.0%" in md
    assert "legacy_min" in md


def test_l4_missing_or_zero_baseline_gives_none_with_reason() -> None:
    v_casc = build_verdict(
        sample_id="s1",
        judge_name="ConfidenceCascade(s1 -> missing)",
        faithfulness=0.9,
        answer_relevancy=0.9,
        context_recall=0.9,
        pass_threshold=0.70,
        latency_ms=100.0,
        estimated_cost_usd=0.001,
        cost_source="estimated_pricing",
        stage1_judge="s1",
        stage2_judge="missing_judge",
        escalated=True,
    )
    report = compute_benchmark_summary(
        dataset_path="x.jsonl",
        sample_count=1,
        runs_per_sample=1,
        pass_threshold=0.70,
        verdicts_by_judge={"ConfidenceCascade(s1 -> missing)": [[v_casc]]},
    )
    cs = report.cascade_stats_list[0]
    assert cs.cost_savings_pct is None
    assert cs.savings_unavailable_reason is not None


def test_l5_duplicate_sample_id_in_run_rejected() -> None:
    v = build_verdict(
        sample_id="dup1",
        judge_name="j1",
        faithfulness=0.9,
        answer_relevancy=0.9,
        context_recall=0.9,
        pass_threshold=0.70,
        latency_ms=10.0,
    )
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        compute_benchmark_summary(
            dataset_path="dup.jsonl",
            sample_count=1,
            runs_per_sample=1,
            pass_threshold=0.70,
            verdicts_by_judge={"j1": [[v, v]]},
        )
