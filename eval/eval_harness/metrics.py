"""Benchmark statistics: latency percentiles, variance, pairwise Kappa, and Cascade savings."""

import math
import statistics
from datetime import UTC, datetime
from itertools import combinations
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from eval_harness.schemas import JudgeVerdict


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
    """Aggregated performance, cost, escalation, and variance statistics for one judge."""

    model_config = ConfigDict(frozen=True)

    judge_name: str
    sample_count: int
    runs_per_sample: int
    mean_faithfulness: float
    mean_answer_relevancy: float
    mean_context_recall: float
    mean_context_precision: float | None = None
    mean_refusal_accuracy: float | None = None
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


class CascadeStats(BaseModel):
    """Cost savings, latency speedup, escalation rate, and System-2 agreement for Cascade."""

    model_config = ConfigDict(frozen=True)

    cascade_judge_name: str
    baseline_system2_judge_name: str | None = None
    escalation_rate: float
    cost_savings_pct: float
    latency_speedup_x: float
    kappa_vs_system2: float | None = None


class BenchmarkReport(BaseModel):
    """Complete multi-judge + Confidence Cascade benchmark comparison payload."""

    model_config = ConfigDict(frozen=True)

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
    disagreements: list[dict[str, Any]]
    verdicts_by_judge: dict[str, list[list[JudgeVerdict]]]


def _summarize_judge(
    judge_name: str,
    runs: list[list[JudgeVerdict]],
    sample_count: int,
) -> JudgeSummary:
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
]:
    decisions_a: list[Literal["PASS", "FAIL"]] = []
    decisions_b: list[Literal["PASS", "FAIL"]] = []
    disagreements: list[dict[str, Any]] = []

    for run_idx, (verdicts_run_a, verdicts_run_b) in enumerate(
        zip(runs_a, runs_b, strict=True), start=1
    ):
        map_b = {v.sample_id: v for v in verdicts_run_b}
        for va in verdicts_run_a:
            vb = map_b.get(va.sample_id)
            if vb is None:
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
    return decisions_a, decisions_b, disagreements


def _compute_cascade_stats(
    summaries: list[JudgeSummary],
    verdicts_by_judge: dict[str, list[list[JudgeVerdict]]],
) -> CascadeStats | None:
    cascade_summary = next((s for s in summaries if s.escalation_rate is not None), None)
    if cascade_summary is None:
        return None

    sys2_summary = next(
        (
            s
            for s in summaries
            if s.judge_name != cascade_summary.judge_name
            and (
                "deepseek" in s.judge_name.lower()
                or "llmjudge" in s.judge_name.lower()
                or "llmasajudge" in s.judge_name.lower()
            )
        ),
        None,
    )

    esc_rate = cascade_summary.escalation_rate or 0.0
    cost_savings_pct = round((1.0 - esc_rate) * 100.0, 2)
    latency_speedup_x = 1.0
    kappa_vs_sys2: float | None = None

    if sys2_summary is not None:
        if sys2_summary.total_cost_usd > 0.0:
            saved = (
                (sys2_summary.total_cost_usd - cascade_summary.total_cost_usd)
                / sys2_summary.total_cost_usd
            )
            cost_savings_pct = round(max(0.0, saved * 100.0), 2)
        if cascade_summary.mean_latency_ms > 0.0 and sys2_summary.mean_latency_ms > 0.0:
            latency_speedup_x = round(
                sys2_summary.mean_latency_ms / cascade_summary.mean_latency_ms, 2
            )
        dec_c, dec_s2, _ = _align_pair_decisions(
            verdicts_by_judge[cascade_summary.judge_name],
            verdicts_by_judge[sys2_summary.judge_name],
            cascade_summary.judge_name,
            sys2_summary.judge_name,
        )
        if dec_c:
            kappa_vs_sys2 = compute_cohens_kappa(dec_c, dec_s2)

    return CascadeStats(
        cascade_judge_name=cascade_summary.judge_name,
        baseline_system2_judge_name=sys2_summary.judge_name if sys2_summary else None,
        escalation_rate=esc_rate,
        cost_savings_pct=cost_savings_pct,
        latency_speedup_x=latency_speedup_x,
        kappa_vs_system2=kappa_vs_sys2,
    )


def compute_benchmark_summary(
    *,
    dataset_path: str,
    sample_count: int,
    runs_per_sample: int,
    pass_threshold: float,
    verdicts_by_judge: dict[str, list[list[JudgeVerdict]]],
) -> BenchmarkReport:
    """Aggregate multi-run verdicts into per-judge summaries, pairwise Kappa, & cascade stats."""
    summaries = [
        _summarize_judge(name, runs, sample_count) for name, runs in verdicts_by_judge.items()
    ]

    raw_agreement: float | None = None
    kappa: float | None = None
    disagreements: list[dict[str, Any]] = []
    pairwise_kappa: dict[str, dict[str, float]] = {}

    judge_names = list(verdicts_by_judge.keys())
    for idx, (name_a, name_b) in enumerate(combinations(judge_names, 2)):
        dec_a, dec_b, pair_dis = _align_pair_decisions(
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

    cascade_stats = _compute_cascade_stats(summaries, verdicts_by_judge)

    return BenchmarkReport(
        generated_at=datetime.now(UTC).isoformat(),
        dataset_path=dataset_path,
        sample_count=sample_count,
        runs_per_sample=runs_per_sample,
        pass_threshold=pass_threshold,
        judge_summaries=summaries,
        raw_agreement_rate=raw_agreement,
        cohens_kappa=kappa,
        pairwise_kappa=pairwise_kappa,
        cascade_stats=cascade_stats,
        disagreements=disagreements,
        verdicts_by_judge=verdicts_by_judge,
    )


def render_markdown_report(report: BenchmarkReport) -> str:
    """Format a publication-ready v3.1 Markdown benchmark report across all judges & Cascade."""
    lines = [
        "# Evaluation Benchmark Report (`v3.1`): Hybrid 3-Judge & Confidence Cascade",
        "",
        f"- **Generated At (UTC):** `{report.generated_at}`",
        f"- **Dataset:** `{report.dataset_path}` (`{report.sample_count}` samples)",
        f"- **Iterations per Sample (`--runs`):** `{report.runs_per_sample}`",
        f"- **Pass Threshold:** `{report.pass_threshold:.2f}`",
        "",
        "## 1. Side-by-Side Judge Performance & Reliability",
        "",
        "| Judge | Composite | Faithfulness | Relevancy | Context Prec / Recall | Refusal Acc | "
        "Pass Rate | Escalation % | P50 / P95 (ms) | Total Cost ($) | Score StdDev (sigma) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in report.judge_summaries:
        ctx_prec = (
            f"{s.mean_context_precision:.3f}" if s.mean_context_precision is not None else "-"
        )
        ref_acc = (
            f"{s.mean_refusal_accuracy:.3f}" if s.mean_refusal_accuracy is not None else "-"
        )
        esc_str = (
            f"{s.escalation_rate * 100:.1f}%" if s.escalation_rate is not None else "-"
        )
        lines.append(
            f"| `{s.judge_name}` | {s.mean_composite_score:.4f} | {s.mean_faithfulness:.4f} | "
            f"{s.mean_answer_relevancy:.4f} | {ctx_prec} / {s.mean_context_recall:.3f} | "
            f"{ref_acc} | {s.pass_rate * 100:.1f}% | {esc_str} | "
            f"{s.p50_latency_ms:.1f} / {s.p95_latency_ms:.1f} | "
            f"${s.total_cost_usd:.6f} | `{s.mean_score_stddev:.6f}` |"
        )

    if report.cascade_stats is not None:
        cs = report.cascade_stats
        lines.extend(
            [
                "",
                "## 2. Confidence Cascade Efficiency (`arXiv:2609.26550`)",
                "",
                f"- **Cascade Judge:** `{cs.cascade_judge_name}`",
                f"- **Escalation Rate:** `{cs.escalation_rate * 100:.1f}%`",
                f"- **Cost Savings vs. Always-System-2:** `{cs.cost_savings_pct:.1f}%`",
                f"- **Latency Speedup vs. Always-System-2:** `{cs.latency_speedup_x:.2f}x`",
            ]
        )
        if cs.kappa_vs_system2 is not None:
            lines.append(
                f"- **Cohen's Kappa vs. System-2 ($\\kappa$):** `{cs.kappa_vs_system2:.4f}`"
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
