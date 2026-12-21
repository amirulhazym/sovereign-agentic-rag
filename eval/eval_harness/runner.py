"""CLI benchmark runner orchestrating RAGTargetAdapter and 3-Judge + Cascade evaluations."""

import argparse
import asyncio
import os
from pathlib import Path
from typing import Literal

from eval_harness.judges.base import BaseJudgeEvaluator
from eval_harness.judges.cascade_judge import ConfidenceCascadeEvaluator
from eval_harness.judges.decision_model_judge import (
    DEFAULT_GEMINI_DECISION_MODEL,
    DEFAULT_GEMINI_DECISION_MODEL_OPENROUTER,
    DEFAULT_OPENROUTER_DECISION_MODEL,
    DecisionModelAsJudge,
)
from eval_harness.judges.deepseek_llm_judge import DeepSeekLLMJudge
from eval_harness.judges.llm_as_judge import LLMAsAJudge
from eval_harness.judges.llm_judge import LLMJudgeEvaluator
from eval_harness.judges.local_nli_verifier import (
    DEFAULT_NLI_MODEL_REPO,
    LexicalDiscriminativeBackend,
    LocalNLIVerifier,
    NLIScorerBackend,
    ONNXMultilingualNLIBackend,
)
from eval_harness.judges.typesafe_jev_judge import (
    DEFAULT_JEV_MODEL_ID,
    TypeSafeJEVEvaluator,
)
from eval_harness.metrics import (
    BenchmarkReport,
    compute_benchmark_summary,
    render_markdown_report,
)
from eval_harness.schemas import EvalSample, JudgeVerdict, RAGOutput, load_golden_dataset
from eval_harness.target_adapter import (
    HTTPTargetAdapter,
    RAGTargetAdapter,
    RecordedTraceTargetAdapter,
)


def select_stratified_samples(samples: list[EvalSample], limit: int) -> list[EvalSample]:
    """Select a proportionally balanced subset across collections, languages, and query types."""
    if limit <= 0 or limit >= len(samples):
        return list(samples)

    # Preserve approximate trap ratio (e.g. 6/36 ~= 17% -> 2 traps in a 12-sample run)
    traps = [s for s in samples if s.query_type == "unanswerable_refusal"]
    answerable = [s for s in samples if s.query_type != "unanswerable_refusal"]

    trap_target = max(1, round(limit * (len(traps) / len(samples)))) if traps else 0
    trap_target = min(trap_target, len(traps), limit)
    ans_target = limit - trap_target

    def _round_robin(items: list[EvalSample], target: int) -> list[EvalSample]:
        buckets: dict[tuple[str, str, str], list[EvalSample]] = {}
        for item in items:
            key = (item.collection, item.language, item.query_type)
            buckets.setdefault(key, []).append(item)
        picked: list[EvalSample] = []
        keys = sorted(buckets.keys())
        while len(picked) < target:
            added = False
            for k in keys:
                if buckets[k]:
                    picked.append(buckets[k].pop(0))
                    added = True
                    if len(picked) >= target:
                        break
            if not added:
                break
        return picked

    selected = _round_robin(answerable, ans_target) + _round_robin(traps, trap_target)
    return selected[:limit]


async def run_benchmark(
    *,
    dataset_path: Path,
    target_adapter: RAGTargetAdapter,
    judges: list[BaseJudgeEvaluator],
    runs: int = 3,
    pass_threshold: float = 0.70,
    limit: int = 0,
    save_trace_path: Path | None = None,
) -> BenchmarkReport:
    """Fetch RAGOutput once per sample, then evaluate each judge across `runs` iterations."""
    if runs < 1:
        raise ValueError(f"--runs must be >= 1, got {runs}")
    if not judges:
        raise ValueError("At least one judge evaluator must be provided.")

    all_samples = load_golden_dataset(dataset_path)
    samples = select_stratified_samples(all_samples, limit) if limit > 0 else all_samples

    outputs: list[RAGOutput] = []
    for sample in samples:
        outputs.append(await target_adapter.evaluate_sample(sample))

    if save_trace_path is not None:
        save_trace_path.parent.mkdir(parents=True, exist_ok=True)
        save_trace_path.write_text(
            "\n".join(out.model_dump_json() for out in outputs) + "\n",
            encoding="utf-8",
        )

    verdicts_by_judge: dict[str, list[list[JudgeVerdict]]] = {}
    for judge in judges:
        judge_runs: list[list[JudgeVerdict]] = []
        for _run_idx in range(runs):
            run_verdicts: list[JudgeVerdict] = []
            for sample, output in zip(samples, outputs, strict=True):
                verdict = await judge.evaluate(
                    sample=sample,
                    output=output,
                    pass_threshold=pass_threshold,
                )
                run_verdicts.append(verdict)
            judge_runs.append(run_verdicts)
        verdicts_by_judge[judge.name] = judge_runs

    return compute_benchmark_summary(
        dataset_path=str(dataset_path),
        sample_count=len(samples),
        runs_per_sample=runs,
        pass_threshold=pass_threshold,
        verdicts_by_judge=verdicts_by_judge,
        samples_by_id={s.id: s for s in samples},
        outputs_by_id={o.sample_id: o for o in outputs},
        report_version="v3.2.2",
        gate_mode=next(
            (getattr(j, "gate_mode", None) for j in judges if getattr(j, "gate_mode", None)),
            None,
        ),
    )


def write_report_artifacts(
    report: BenchmarkReport,
    output_dir: Path,
    *,
    report_name: str = "benchmark_report",
) -> tuple[Path, Path]:
    """Persist `{report_name}.md` and `{report_name}.json` to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{report_name}.md"
    json_path = output_dir / f"{report_name}.json"
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return md_path, json_path


def build_cli_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for `python -m eval_harness.runner`."""
    parser = argparse.ArgumentParser(
        prog="eval_harness.runner",
        description="Benchmark 3-Judge Hybrid Eval + Confidence Cascade on sovereign-agentic-rag.",
    )
    parser.add_argument(
        "--dataset",
        default="datasets/golden_dataset.jsonl",
        help="Path to JSONL golden dataset (default: datasets/golden_dataset.jsonl).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional stratified sample cap (e.g. 12 for quick CPU runs; 0 = full 36).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of repeated judge evaluations per sample to measure StdDev variance.",
    )
    parser.add_argument(
        "--pass-threshold",
        type=float,
        default=0.70,
        help="Minimum composite score in [0, 1] required for PASS verdict.",
    )
    parser.add_argument(
        "--target-url",
        default="http://localhost:8000",
        help="FastAPI backend base URL for HTTPTargetAdapter.",
    )
    parser.add_argument(
        "--trace-file",
        default="",
        help="Optional pre-recorded RAGOutput JSONL trace file (bypasses live HTTP target).",
    )
    parser.add_argument(
        "--save-trace",
        default="",
        help="Optional output JSONL path to save collected live RAGOutput responses.",
    )
    parser.add_argument(
        "--inference-mode",
        choices=["LOCAL_ONPREM", "CLOUD_API"],
        default="LOCAL_ONPREM",
        help="Inference mode sent to backend /api/v1/chat/stream when querying live.",
    )
    parser.add_argument(
        "--judges",
        default="legacy",
        help=(
            "Comma-separated judges or preset: legacy | local_nli | deepseek | typesafe_jev | "
            "jev_1_16 | gemini_decision_2 | decision_model | cascade | cascade_gemini_deepseek | "
            "cascade_jev_deepseek | cascade_nli_deepseek | all_local | all_cloud"
        ),
    )
    parser.add_argument(
        "--cascade-threshold",
        type=float,
        default=float(os.getenv("CASCADE_THRESHOLD", "0.85")),
        help="Confidence threshold for ConfidenceCascadeEvaluator (default: 0.85).",
    )
    parser.add_argument(
        "--cascade-gate",
        choices=["legacy_min", "symmetric_noul", "choice_margin_policy"],
        default="legacy_min",
        help="Cascade acceptance gate mode (default: legacy_min for compatibility).",
    )
    parser.add_argument(
        "--llm-backend",
        choices=["ollama", "deepseek", "openai_compatible", "anthropic", "gemini"],
        default="ollama",
        help="Generative System-2 LLMAsAJudge backend.",
    )
    parser.add_argument(
        "--decision-backend",
        choices=[
            "openrouter_decisions",
            "gemini_decisions",
            "local_nli",
            "google_gemini_direct",
        ],
        default="openrouter_decisions",
        help="System-1 DecisionModelAsJudge backend (default: openrouter_decisions).",
    )
    parser.add_argument(
        "--decision-model",
        default="",
        help=(
            "Optional override decision model ID "
            "(defaults per backend: typesafe/jev-1.16 or google/gemini-decision-2)."
        ),
    )
    parser.add_argument(
        "--llm-model",
        default="",
        help="Override System-2 LLMJudge model name (defaults cleanly per --llm-backend).",
    )
    parser.add_argument(
        "--llm-base-url",
        default="",
        help="Override base URL for System-2 LLMJudge backend.",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip generative LLMJudge (useful for quick local LocalNLIVerifier-only runs).",
    )
    parser.add_argument(
        "--jev-backend",
        choices=["onnx", "lexical"],
        default="onnx",
        help="Local air-gapped NLI verifier backend.",
    )
    parser.add_argument(
        "--jev-model",
        default=DEFAULT_NLI_MODEL_REPO,
        help="Hugging Face ONNX repo ID for LocalNLIVerifier when --jev-backend=onnx.",
    )
    parser.add_argument(
        "--jev-model-id",
        default=os.getenv("JEV_MODEL_ID", DEFAULT_JEV_MODEL_ID),
        help="OpenRouter model ID for TypeSafeJEVEvaluator (default: typesafe/jev-1.14).",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory where Markdown and JSON benchmark reports are saved.",
    )
    parser.add_argument(
        "--report-name",
        default="benchmark_report",
        help="Base filename stem for reports (e.g. benchmark_report_v31).",
    )
    return parser


def _build_local_nli(args: argparse.Namespace) -> LocalNLIVerifier:
    scorer: NLIScorerBackend
    if args.jev_backend == "lexical":
        scorer = LexicalDiscriminativeBackend()
        nli_name = "LocalNLIVerifier(lexical-deterministic)"
    else:
        scorer = ONNXMultilingualNLIBackend(repo_id=args.jev_model)
        nli_name = f"LocalNLIVerifier({args.jev_model})"
    return LocalNLIVerifier(scorer=scorer, name=nli_name)


def _build_system2(args: argparse.Namespace) -> BaseJudgeEvaluator:
    backend = str(args.llm_backend)
    if backend in {"openai_compatible", "anthropic", "gemini"}:
        return LLMAsAJudge(
            provider_type=backend,  # type: ignore[arg-type]
            model=args.llm_model or None,
            base_url=args.llm_base_url or None,
        )
    resolved_backend: Literal["ollama", "deepseek"] = (
        "deepseek" if backend == "deepseek" else "ollama"
    )
    default_model = (
        os.getenv("LOCAL_LLM_MODEL", "hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M")
        if resolved_backend == "ollama"
        else os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
    )
    return DeepSeekLLMJudge(
        backend=resolved_backend,
        model=args.llm_model or default_model,
        base_url=args.llm_base_url or None,
        api_key=os.getenv("DEEPSEEK_API_KEY", ""),
    )


def _build_judges_from_args(args: argparse.Namespace) -> list[BaseJudgeEvaluator]:
    mode = str(args.judges).strip().lower()

    if mode == "legacy":
        judges: list[BaseJudgeEvaluator] = []
        if not args.skip_llm:
            backend: Literal["ollama", "deepseek"] = args.llm_backend
            default_model = (
                os.getenv("LOCAL_LLM_MODEL", "hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M")
                if backend == "ollama"
                else os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
            )
            judges.append(
                LLMJudgeEvaluator(
                    backend=backend,
                    model=args.llm_model or default_model,
                    base_url=args.llm_base_url or None,
                    api_key=os.getenv("DEEPSEEK_API_KEY", ""),
                )
            )
        judges.append(_build_local_nli(args))
        return judges

    if mode == "all_local":
        nli = _build_local_nli(args)
        sys2 = _build_system2(args)
        cascade = ConfidenceCascadeEvaluator(
            stage1_judge=nli,
            stage2_judge=sys2,
            cascade_threshold=args.cascade_threshold,
            name=f"ConfidenceCascade(LocalNLI -> {args.llm_backend})",
        )
        return [nli, sys2, cascade]

    if mode == "all_cloud":
        nli = _build_local_nli(args)
        jev = TypeSafeJEVEvaluator(model_id=args.jev_model_id)
        sys2 = _build_system2(args)
        cascade = ConfidenceCascadeEvaluator(
            stage1_judge=jev,
            stage2_judge=sys2,
            cascade_threshold=args.cascade_threshold,
            name=f"ConfidenceCascade(TypeSafeJEV -> {args.llm_backend})",
        )
        return [nli, jev, sys2, cascade]

    selected_tokens = [tok.strip() for tok in mode.split(",") if tok.strip()]
    judges = []
    nli_cached: LocalNLIVerifier | None = None
    jev_cached: TypeSafeJEVEvaluator | None = None
    sys2_cached: DeepSeekLLMJudge | None = None

    for tok in selected_tokens:
        if tok == "local_nli":
            nli_cached = nli_cached or _build_local_nli(args)
            judges.append(nli_cached)
        elif tok == "typesafe_jev":
            jev_cached = jev_cached or TypeSafeJEVEvaluator(model_id=args.jev_model_id)
            judges.append(jev_cached)
        elif tok in {"jev_1_16", "typesafe_jev_1_16"}:
            judges.append(
                DecisionModelAsJudge(
                    backend="openrouter_decisions",
                    model=args.decision_model or DEFAULT_OPENROUTER_DECISION_MODEL,
                )
            )
        elif tok in {"gemini_decision_2", "gemini_decisions"}:
            judges.append(
                DecisionModelAsJudge(
                    backend="gemini_decisions",
                    model=args.decision_model or DEFAULT_GEMINI_DECISION_MODEL_OPENROUTER,
                )
            )
        elif tok in {"decision_model", "openrouter_decisions", "google_gemini_direct"}:
            dec_backend = args.decision_backend if tok == "decision_model" else tok
            default_dec_model = (
                DEFAULT_GEMINI_DECISION_MODEL
                if dec_backend in {"gemini_decisions", "google_gemini_direct"}
                else DEFAULT_OPENROUTER_DECISION_MODEL
                if dec_backend == "openrouter_decisions"
                else None
            )
            judges.append(
                DecisionModelAsJudge(
                    backend=dec_backend,  # type: ignore[arg-type]
                    model=args.decision_model or default_dec_model,
                )
            )
        elif tok in {"deepseek", "llm", "llm_as_judge"}:
            sys2_cached = sys2_cached or _build_system2(args)
            judges.append(sys2_cached)
        elif tok == "cascade_gemini_deepseek":
            stage1_gem = DecisionModelAsJudge(
                backend="gemini_decisions",
                model=args.decision_model or DEFAULT_GEMINI_DECISION_MODEL_OPENROUTER,
            )
            sys2_cached = sys2_cached or _build_system2(args)
            judges.append(
                ConfidenceCascadeEvaluator(
                    stage1_judge=stage1_gem,
                    stage2_judge=sys2_cached,
                    cascade_threshold=args.cascade_threshold,
                    gate_mode=args.cascade_gate,
                )
            )
        elif tok == "cascade_jev_deepseek":
            stage1_jev = DecisionModelAsJudge(
                backend="openrouter_decisions",
                model=args.decision_model or DEFAULT_OPENROUTER_DECISION_MODEL,
            )
            sys2_cached = sys2_cached or _build_system2(args)
            judges.append(
                ConfidenceCascadeEvaluator(
                    stage1_judge=stage1_jev,
                    stage2_judge=sys2_cached,
                    cascade_threshold=args.cascade_threshold,
                    gate_mode=args.cascade_gate,
                )
            )
        elif tok == "cascade_nli_deepseek":
            nli_cached = nli_cached or _build_local_nli(args)
            sys2_cached = sys2_cached or _build_system2(args)
            judges.append(
                ConfidenceCascadeEvaluator(
                    stage1_judge=nli_cached,
                    stage2_judge=sys2_cached,
                    cascade_threshold=args.cascade_threshold,
                    gate_mode=args.cascade_gate,
                )
            )
        elif tok == "cascade":
            # Strictly honor explicit --decision-backend; NEVER hijack by env key presence!
            dec_backend = str(args.decision_backend)
            if dec_backend == "local_nli":
                nli_cached = nli_cached or _build_local_nli(args)
                stage1: BaseJudgeEvaluator = nli_cached
            else:
                stage1 = DecisionModelAsJudge(
                    backend=dec_backend,  # type: ignore[arg-type]
                    model=args.decision_model
                    or (
                        DEFAULT_GEMINI_DECISION_MODEL_OPENROUTER
                        if dec_backend == "gemini_decisions"
                        else DEFAULT_OPENROUTER_DECISION_MODEL
                    ),
                )
            sys2_cached = sys2_cached or _build_system2(args)
            judges.append(
                ConfidenceCascadeEvaluator(
                    stage1_judge=stage1,
                    stage2_judge=sys2_cached,
                    cascade_threshold=args.cascade_threshold,
                    gate_mode=args.cascade_gate,
                )
            )
        else:
            raise ValueError(f"Unknown judge selector '{tok}'.")
    return judges


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint running benchmark and writing comparison artifacts."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    dataset_path = Path(args.dataset)
    target_adapter: RAGTargetAdapter
    if args.trace_file:
        target_adapter = RecordedTraceTargetAdapter.from_jsonl(Path(args.trace_file))
    else:
        target_adapter = HTTPTargetAdapter(
            base_url=args.target_url,
            inference_mode=args.inference_mode,
        )

    judges = _build_judges_from_args(args)
    report = asyncio.run(
        run_benchmark(
            dataset_path=dataset_path,
            target_adapter=target_adapter,
            judges=judges,
            runs=args.runs,
            pass_threshold=args.pass_threshold,
            limit=args.limit,
            save_trace_path=Path(args.save_trace) if args.save_trace else None,
        )
    )
    md_path, json_path = write_report_artifacts(
        report,
        Path(args.output_dir),
        report_name=args.report_name,
    )
    print(f"Benchmark complete ({report.sample_count} samples x {report.runs_per_sample} runs).")
    print(f"Markdown report: {md_path}")
    print(f"JSON report:     {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
