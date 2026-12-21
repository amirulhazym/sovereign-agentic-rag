"""Benchmark statistics: latency percentiles, variance, pairwise Kappa, and Cascade savings."""

import math
import statistics
from datetime import UTC, datetime
from itertools import combinations
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from eval_harness.judges.base import is_refusal_response
from eval_harness.schemas import EvalSample, JudgeVerdict, RAGOutput


def percentile(values: list[float], q: float) -> float:
    """Compute linear-interpolated q-th percentile in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    clamped_q = min(100.0, max(0.0, q))
    rank = (clamped_q / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 3)
    frac = rank - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 3)


def compute_cohens_kappa(
    decisions_a: list[Literal["PASS", "FAIL"]],
    decisions_b: list[Literal["PASS", "FAIL"]],
) -> float:
    """Compute chance-corrected inter-judge agreement Cohen's Kappa for binary decisions."""
    if len(decisions_a) != len(decisions_b):
        raise ValueError(
            f"Decision sequences must have identical length ({len(decisions_a)} vs "
            f"{len(decisions_b)})."
        )
    total = len(decisions_a)
    if total == 0:
        return 0.0

    matches = sum(1 for a, b in zip(decisions_a, decisions_b, strict=True) if a == b)
    p_o = matches / total

    pass_a = sum(1 for a in decisions_a if a == "PASS") / total
    fail_a = 1.0 - pass_a
    pass_b = sum(1 for b in decisions_b if b == "PASS") / total
    fail_b = 1.0 - pass_b
    p_e = (pass_a * pass_b) + (fail_a * fail_b)

    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round((p_o - p_e) / denom, 4)


class JudgeSummary(BaseModel):
    """Aggregated performance, cost, refusal-denominator, escalation, and variance statistics."""

    model_config = ConfigDict(frozen=True)

    judge_name: str
    sample_count: int
    runs_per_sample: int
    mean_faithfulness: float
    mean_answer_relevancy: float
    mean_context_recall: float
    mean_context_precision: float | None = None
    mean_refusal_accuracy: float | None = None  # Legacy field preserved for old readers
    mean_answer_correctness: float | None = None
    mean_citation_entailment: float | None = None
    mean_composite_score: float
    pass_rate: float
    escalation_rate: float | None = None
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    cost_sources: dict[str, int] = Field(default_factory=dict)
    total_input_tokens: int
    total_output_tokens: int
    mean_score_stddev: float
    # L2: Unified refusal denominators (nullable when denominator is 0 or metadata absent)
    unanswerable_total: int = 0
    unanswerable_scorable: int = 0
    correct_refusals: int = 0
    trap_refusal_accuracy: float | None = None
    answerable_total: int = 0
    answerable_scorable: int = 0
    false_refusals: int = 0
    false_refusal_rate: float | None = None
    missing_refusal_label_count: int = 0


class CascadeStats(BaseModel):
    """Signed cost savings, latency speedup, escalation rate, and System-2 agreement."""

    model_config = ConfigDict(frozen=True)

    cascade_judge_name: str
    baseline_system2_judge_name: str | None = None
    escalation_rate: float
    cost_savings_pct: float | None = None
    savings_unavailable_reason: str | None = None
    aligned_pair_count: int = 0
    missing_pair_count: int = 0
    latency_speedup_x: float | None = None
    kappa_vs_system2: float | None = None


class BenchmarkReport(BaseModel):
    """Complete multi-judge + Confidence Cascade benchmark comparison payload."""

    model_config = ConfigDict(frozen=True)

    report_version: str = "v3.2.2"
    gate_mode: str | None = None
    generated_at: str
    dataset_path: str
    sample_count: int
    runs_per_sample: int
    pass_threshold: float
    judge_summaries: list[JudgeSummary]
    raw_agreement_rate: float | None = None
    cohens_kappa: float | None = None
    pairwise_kappa: dict[str, dict[str, float]] = Field(default_factory=dict)
    cascade_stats: CascadeStats | None = None
    cascade_stats_list: list[CascadeStats] = Field(default_factory=list)
    disagreements: list[dict[str, Any]]
    verdicts_by_judge: dict[str, list[list[JudgeVerdict]]]


def _validate_no_duplicate_ids(judge_name: str, runs: list[list[JudgeVerdict]]) -> None:
    """Reject duplicate sample_id entries within any single repetition for a judge."""
    for run_idx, run_verdicts in enumerate(runs, start=1):
        seen: set[str] = set()
        for verdict in run_verdicts:
            if verdict.sample_id in seen:
                raise ValueError(
                    f"Duplicate sample_id '{verdict.sample_id}' in judge '{judge_name}' "
                    f"run {run_idx}."
                )
            seen.add(verdict.sample_id)


def _compute_refusal_denominators(
    flat: list[JudgeVerdict],
    samples_by_id: dict[str, EvalSample] | None,
    outputs_by_id: dict[str, RAGOutput] | None,
) -> dict[str, int | float | None]:
    if not samples_by_id or not outputs_by_id:
        return {
            "unanswerable_total": 0,
            "unanswerable_scorable": 0,
            "correct_refusals": 0,
            "trap_refusal_accuracy": None,
            "answerable_total": 0,
            "answerable_scorable": 0,
            "false_refusals": 0,
            "false_refusal_rate": None,
            "missing_refusal_label_count": len(flat),
        }

    unans_total = unans_scorable = correct_ref = 0
    ans_total = ans_scorable = false_ref = 0
    missing = 0

    for verdict in flat:
        sample = samples_by_id.get(verdict.sample_id)
        out = outputs_by_id.get(verdict.sample_id)
        if sample is None or out is None:
            missing += 1
            continue
        refused = is_refusal_response(out)
        if sample.query_type == "unanswerable_refusal":
            unans_total += 1
            unans_scorable += 1
            if refused:
                correct_ref += 1
        else:
            ans_total += 1
            ans_scorable += 1
            if refused:
                false_ref += 1

    return {
        "unanswerable_total": unans_total,
        "unanswerable_scorable": unans_scorable,
        "correct_refusals": correct_ref,
        "trap_refusal_accuracy": (
            round(correct_ref / unans_scorable, 4) if unans_scorable > 0 else None
        ),
        "answerable_total": ans_total,
        "answerable_scorable": ans_scorable,
        "false_refusals": false_ref,
        "false_refusal_rate": round(false_ref / ans_scorable, 4) if ans_scorable > 0 else None,
        "missing_refusal_label_count": missing,
    }


def _summarize_judge(
    judge_name: str,
    runs: list[list[JudgeVerdict]],
    sample_count: int,
    *,
    samples_by_id: dict[str, EvalSample] | None = None,
    outputs_by_id: dict[str, RAGOutput] | None = None,
) -> JudgeSummary:
    _validate_no_duplicate_ids(judge_name, runs)
    flat = [verdict for run in runs for verdict in run]
    if not flat:
        return JudgeSummary(
            judge_name=judge_name,
            sample_count=sample_count,
            runs_per_sample=len(runs),
            mean_faithfulness=0.0,
            mean_answer_relevancy=0.0,
            mean_context_recall=0.0,
            mean_context_precision=None,
            mean_refusal_accuracy=None,
            mean_composite_score=0.0,
            pass_rate=0.0,
            escalation_rate=None,
            mean_latency_ms=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            total_cost_usd=0.0,
            total_input_tokens=0,
            total_output_tokens=0,
            mean_score_stddev=0.0,
        )

    by_sample: dict[str, list[float]] = {}
    for verdict in flat:
        by_sample.setdefault(verdict.sample_id, []).append(verdict.composite_score)

    sample_stddevs = [
        statistics.stdev(scores) if len(scores) >= 2 else 0.0 for scores in by_sample.values()
    ]
    latencies = [v.latency_ms for v in flat]
    pass_count = sum(1 for v in flat if v.decision == "PASS")

    cp_vals = [v.context_precision for v in flat if v.context_precision is not None]
    ra_vals = [v.refusal_accuracy for v in flat if v.refusal_accuracy is not None]
    ac_vals = [v.answer_correctness for v in flat if v.answer_correctness is not None]
    ce_vals = [v.citation_entailment for v in flat if v.citation_entailment is not None]
    cost_src_counts: dict[str, int] = {}
    for v in flat:
        cost_src_counts[v.cost_source] = cost_src_counts.get(v.cost_source, 0) + 1
    is_cascade = any(v.stage1_judge is not None for v in flat) or "cascade" in judge_name.lower()
    escalation_rate = (
        round(sum(1 for v in flat if v.escalated) / len(flat), 4) if is_cascade else None
    )
    ref_stats = _compute_refusal_denominators(flat, samples_by_id, outputs_by_id)

    return JudgeSummary(
        judge_name=judge_name,
        sample_count=sample_count,
        runs_per_sample=len(runs),
        mean_faithfulness=round(statistics.mean(v.faithfulness for v in flat), 4),
        mean_answer_relevancy=round(statistics.mean(v.answer_relevancy for v in flat), 4),
        mean_context_recall=round(statistics.mean(v.context_recall for v in flat), 4),
        mean_context_precision=round(statistics.mean(cp_vals), 4) if cp_vals else None,
        mean_refusal_accuracy=round(statistics.mean(ra_vals), 4) if ra_vals else None,
        mean_answer_correctness=round(statistics.mean(ac_vals), 4) if ac_vals else None,
        mean_citation_entailment=round(statistics.mean(ce_vals), 4) if ce_vals else None,
        mean_composite_score=round(statistics.mean(v.composite_score for v in flat), 4),
        pass_rate=round(pass_count / len(flat), 4),
        escalation_rate=escalation_rate,
        mean_latency_ms=round(statistics.mean(latencies), 3),
        p50_latency_ms=percentile(latencies, 50.0),
        p95_latency_ms=percentile(latencies, 95.0),
        total_cost_usd=round(sum(v.estimated_cost_usd for v in flat), 8),
        cost_sources=cost_src_counts,
        total_input_tokens=sum(v.input_tokens for v in flat),
        total_output_tokens=sum(v.output_tokens for v in flat),
        mean_score_stddev=round(statistics.mean(sample_stddevs), 6) if sample_stddevs else 0.0,
        **ref_stats,  # type: ignore[arg-type]
    )


def _align_pair_decisions(
    runs_a: list[list[JudgeVerdict]],
    runs_b: list[list[JudgeVerdict]],
    name_a: str,
    name_b: str,
) -> tuple[
    list[Literal["PASS", "FAIL"]],
    list[Literal["PASS", "FAIL"]],
    list[dict[str, Any]],
    int,
]:
    decisions_a: list[Literal["PASS", "FAIL"]] = []
    decisions_b: list[Literal["PASS", "FAIL"]] = []
    disagreements: list[dict[str, Any]] = []
    missing_pairs = 0

    for run_idx, (verdicts_run_a, verdicts_run_b) in enumerate(
        zip(runs_a, runs_b, strict=True), start=1
    ):
        map_b = {v.sample_id: v for v in verdicts_run_b}
        seen_in_a: set[str] = set()
        for va in verdicts_run_a:
            seen_in_a.add(va.sample_id)
            vb = map_b.get(va.sample_id)
            if vb is None:
                missing_pairs += 1
                continue
            decisions_a.append(va.decision)
            decisions_b.append(vb.decision)
            if va.decision != vb.decision:
                disagreements.append(
                    {
                        "run": run_idx,
                        "sample_id": va.sample_id,
                        name_a: {
                            "decision": va.decision,
                            "composite_score": va.composite_score,
                        },
                        name_b: {
                            "decision": vb.decision,
                            "composite_score": vb.composite_score,
                        },
                    }
                )
        for sid in map_b:
            if sid not in seen_in_a:
                missing_pairs += 1
    return decisions_a, decisions_b, disagreements, missing_pairs


def _resolve_baseline_for_cascade(
    cascade_summary: JudgeSummary,
    all_summaries: list[JudgeSummary],
    verdicts_by_judge: dict[str, list[list[JudgeVerdict]]],
) -> JudgeSummary | None:
    """Bind a cascade strictly to its actual Stage-2 judge, independent of list order."""
    flat = [v for run in verdicts_by_judge[cascade_summary.judge_name] for v in run]
    stage2_names = {v.stage2_judge for v in flat if v.stage2_judge}
    candidates = [s for s in all_summaries if s.judge_name != cascade_summary.judge_name]

    # Exact match on recorded stage2_judge
    if stage2_names:
        for name in sorted(stage2_names):
            exact = next((s for s in candidates if s.judge_name == name), None)
            if exact is not None:
                return exact
        # Recorded stage2_judge is NOT present in summaries -> do NOT guess another baseline!
        return None

    # Fallback when zero escalations recorded: match System-2 judge label
    return next(
        (
            s
            for s in candidates
            if s.escalation_rate is None
            and (
                "deepseek" in s.judge_name.lower()
                or "llmjudge" in s.judge_name.lower()
                or "llmasajudge" in s.judge_name.lower()
            )
        ),
        None,
    )


def _compute_all_cascade_stats(
    summaries: list[JudgeSummary],
    verdicts_by_judge: dict[str, list[list[JudgeVerdict]]],
) -> list[CascadeStats]:
    results: list[CascadeStats] = []
    for cascade_summary in summaries:
        if cascade_summary.escalation_rate is None:
            continue
        esc_rate = cascade_summary.escalation_rate
        sys2_summary = _resolve_baseline_for_cascade(cascade_summary, summaries, verdicts_by_judge)

        cost_savings_pct: float | None = None
        unavailable_reason: str | None = None
        latency_speedup_x: float | None = None
        kappa_vs_sys2: float | None = None
        aligned_count = 0
        missing_count = 0

        if sys2_summary is None:
            unavailable_reason = "missing_stage2_baseline"
        else:
            c_runs = verdicts_by_judge[cascade_summary.judge_name]
            b_runs = verdicts_by_judge[sys2_summary.judge_name]
            if len(c_runs) != len(b_runs):
                unavailable_reason = "unequal_run_counts"
            else:
                dec_c, dec_s2, _, missing_count = _align_pair_decisions(
                    c_runs, b_runs, cascade_summary.judge_name, sys2_summary.judge_name
                )
                aligned_count = len(dec_c)
                if aligned_count == 0:
                    unavailable_reason = "no_aligned_pairs"
                elif missing_count > 0:
                    unavailable_reason = f"incomplete_alignment ({missing_count} missing)"
                elif sys2_summary.total_cost_usd <= 0.0:
                    unavailable_reason = "zero_baseline_cost"
                else:
                    # Signed savings: negative means cascade cost MORE than always-System-2!
                    saved = (
                        (sys2_summary.total_cost_usd - cascade_summary.total_cost_usd)
                        / sys2_summary.total_cost_usd
                    )
                    cost_savings_pct = round(saved * 100.0, 2)

                if cascade_summary.mean_latency_ms > 0.0 and sys2_summary.mean_latency_ms > 0.0:
                    latency_speedup_x = round(
                        sys2_summary.mean_latency_ms / cascade_summary.mean_latency_ms, 2
                    )
                if dec_c:
                    kappa_vs_sys2 = compute_cohens_kappa(dec_c, dec_s2)

        results.append(
            CascadeStats(
                cascade_judge_name=cascade_summary.judge_name,
                baseline_system2_judge_name=sys2_summary.judge_name if sys2_summary else None,
                escalation_rate=esc_rate,
                cost_savings_pct=cost_savings_pct,
                savings_unavailable_reason=unavailable_reason,
                aligned_pair_count=aligned_count,
                missing_pair_count=missing_count,
                latency_speedup_x=latency_speedup_x,
                kappa_vs_system2=kappa_vs_sys2,
            )
        )
    return results


def compute_benchmark_summary(
    *,
    dataset_path: str,
    sample_count: int,
    runs_per_sample: int,
    pass_threshold: float,
    verdicts_by_judge: dict[str, list[list[JudgeVerdict]]],
    samples_by_id: dict[str, EvalSample] | None = None,
    outputs_by_id: dict[str, RAGOutput] | None = None,
    report_version: str = "v3.2.2",
    gate_mode: str | None = None,
) -> BenchmarkReport:
    """Aggregate multi-run verdicts into per-judge summaries, pairwise Kappa, & cascade stats."""
    summaries = [
        _summarize_judge(
            name,
            runs,
            sample_count,
            samples_by_id=samples_by_id,
            outputs_by_id=outputs_by_id,
        )
        for name, runs in verdicts_by_judge.items()
    ]

    raw_agreement: float | None = None
    kappa: float | None = None
    disagreements: list[dict[str, Any]] = []
    pairwise_kappa: dict[str, dict[str, float]] = {}

    judge_names = list(verdicts_by_judge.keys())
    for idx, (name_a, name_b) in enumerate(combinations(judge_names, 2)):
        dec_a, dec_b, pair_dis, _ = _align_pair_decisions(
            verdicts_by_judge[name_a],
            verdicts_by_judge[name_b],
            name_a,
            name_b,
        )
        if not dec_a:
            continue
        matches = sum(1 for da, db in zip(dec_a, dec_b, strict=True) if da == db)
        pair_raw = round(matches / len(dec_a), 4)
        pair_k = compute_cohens_kappa(dec_a, dec_b)
        pairwise_kappa[f"{name_a} vs {name_b}"] = {
            "raw_agreement": pair_raw,
            "cohens_kappa": pair_k,
        }
        if idx == 0:
            raw_agreement = pair_raw
            kappa = pair_k
            disagreements = pair_dis

    cascade_stats_list = _compute_all_cascade_stats(summaries, verdicts_by_judge)
    primary_cascade = cascade_stats_list[0] if cascade_stats_list else None

    return BenchmarkReport(
        report_version=report_version,
        gate_mode=gate_mode,
        generated_at=datetime.now(UTC).isoformat(),
        dataset_path=dataset_path,
        sample_count=sample_count,
        runs_per_sample=runs_per_sample,
        pass_threshold=pass_threshold,
        judge_summaries=summaries,
        raw_agreement_rate=raw_agreement,
        cohens_kappa=kappa,
        pairwise_kappa=pairwise_kappa,
        cascade_stats=primary_cascade,
        cascade_stats_list=cascade_stats_list,
        disagreements=disagreements,
        verdicts_by_judge=verdicts_by_judge,
    )


def render_markdown_report(report: BenchmarkReport) -> str:
    """Format a publication-ready Markdown benchmark report derived from report aggregates."""
    gate_line = f"- **Cascade Gate Mode:** `{report.gate_mode}`" if report.gate_mode else None
    lines = [
        f"# Evaluation Benchmark Report (`{report.report_version}`): "
        "Hybrid Judges & Confidence Cascade",
        "",
        f"- **Generated At (UTC):** `{report.generated_at}`",
        f"- **Dataset:** `{report.dataset_path}` (`{report.sample_count}` samples)",
        f"- **Iterations per Sample (`--runs`):** `{report.runs_per_sample}`",
        f"- **Pass Threshold:** `{report.pass_threshold:.2f}`",
    ]
    if gate_line:
        lines.append(gate_line)
    lines.extend(
        [
            "",
            "## 1. Side-by-Side Judge Performance & Reliability",
            "",
            "| Judge | Composite | Faithfulness | Relevancy | Context Prec / Recall | "
            "Trap Ref / False Ref | Pass Rate | Escalation % | P50 / P95 (ms) | Total Cost ($) | "
            "Cost Sources | Score StdDev (sigma) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | "
            ":--- | :---: |",
        ]
    )
    for s in report.judge_summaries:
        ctx_prec = (
            f"{s.mean_context_precision:.3f}" if s.mean_context_precision is not None else "-"
        )
        trap_str = (
            f"{s.correct_refusals}/{s.unanswerable_scorable} ({s.trap_refusal_accuracy:.2f})"
            if s.trap_refusal_accuracy is not None
            else (
                f"{s.mean_refusal_accuracy:.3f} (legacy)"
                if s.mean_refusal_accuracy is not None
                else "-"
            )
        )
        false_str = (
            f"{s.false_refusals}/{s.answerable_scorable} ({s.false_refusal_rate:.2f})"
            if s.false_refusal_rate is not None
            else "-"
        )
        esc_str = (
            f"{s.escalation_rate * 100:.1f}%" if s.escalation_rate is not None else "-"
        )
        src_str = (
            ", ".join(f"{k}:{v}" for k, v in sorted(s.cost_sources.items()))
            if s.cost_sources
            else "-"
        )
        lines.append(
            f"| `{s.judge_name}` | {s.mean_composite_score:.4f} | {s.mean_faithfulness:.4f} | "
            f"{s.mean_answer_relevancy:.4f} | {ctx_prec} / {s.mean_context_recall:.3f} | "
            f"{trap_str} / {false_str} | {s.pass_rate * 100:.1f}% | {esc_str} | "
            f"{s.p50_latency_ms:.1f} / {s.p95_latency_ms:.1f} | "
            f"${s.total_cost_usd:.6f} | {src_str} | `{s.mean_score_stddev:.6f}` |"
        )

    cascades = report.cascade_stats_list or (
        [report.cascade_stats] if report.cascade_stats is not None else []
    )
    if cascades:
        lines.extend(["", "## 2. Confidence Cascade Efficiency (`arXiv:2609.26550`)", ""])
        for cs in cascades:
            sav_str = (
                f"{cs.cost_savings_pct:.1f}%"
                if cs.cost_savings_pct is not None
                else f"N/A ({cs.savings_unavailable_reason or 'unavailable'})"
            )
            spd_str = f"{cs.latency_speedup_x:.2f}x" if cs.latency_speedup_x is not None else "N/A"
            lines.extend(
                [
                    f"- **Cascade Judge:** `{cs.cascade_judge_name}` "
                    f"(baseline: `{cs.baseline_system2_judge_name or 'none'}`)",
                    f"  - Escalation Rate: `{cs.escalation_rate * 100:.1f}%` "
                    f"| Aligned Pairs: `{cs.aligned_pair_count}` "
                    f"| Missing Pairs: `{cs.missing_pair_count}`",
                    f"  - Signed Cost Savings vs. Baseline: `{sav_str}` "
                    f"| Latency Speedup: `{spd_str}`",
                ]
            )
            if cs.kappa_vs_system2 is not None:
                lines.append(
                    f"  - Cohen's Kappa vs. Baseline ($\\kappa$): `{cs.kappa_vs_system2:.4f}`"
                )

    lines.extend(["", "## 3. Inter-Judge Agreement (Cohen's Kappa)", ""])
    if report.raw_agreement_rate is not None and report.cohens_kappa is not None:
        lines.append(
            f"- **Primary Pair Raw Agreement Rate:** `{report.raw_agreement_rate * 100:.2f}%`"
        )
        lines.append(f"- **Primary Pair Cohen's Kappa ($\\kappa$):** `{report.cohens_kappa:.4f}`")
        if len(report.pairwise_kappa) > 1:
            lines.append("")
            lines.append("| Judge Pair | Raw Agreement | Cohen's Kappa ($\\kappa$) |")
            lines.append("| :--- | :---: | :---: |")
            for pair_label, stats in report.pairwise_kappa.items():
                lines.append(
                    f"| {pair_label} | {stats['raw_agreement'] * 100:.2f}% | "
                    f"`{stats['cohens_kappa']:.4f}` |"
                )
    else:
        lines.append("- Single-judge run; pairwise Cohen's Kappa requires at least 2 judges.")

    lines.extend(["", "## 4. Binary Decision Disagreements", ""])
    if not report.disagreements:
        lines.append("No `PASS` / `FAIL` disagreements observed across evaluated runs.")
    else:
        lines.append(f"Detected `{len(report.disagreements)}` disagreement(s):")
        lines.append("")
        for item in report.disagreements[:20]:
            keys = [k for k in item if k not in {"run", "sample_id"}]
            summary_parts = [
                f"{k}={item[k]['decision']} ({item[k]['composite_score']:.3f})" for k in keys
            ]
            lines.append(
                f"- Run {item['run']} · `{item['sample_id']}`: " + ", ".join(summary_parts)
            )
    lines.append("")
    return "\n".join(lines)
