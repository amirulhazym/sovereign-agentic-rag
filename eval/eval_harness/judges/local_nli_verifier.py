"""Air-gapped `$0.00` LocalNLIVerifier using ONNX mDeBERTa-v3 with sliding-window chunking.

Provides deterministic (`0.000` variance) discriminative verification for Faithfulness,
Answer Relevancy, Context Recall/Precision, and Refusal Accuracy without external APIs.
Sliding-window context chunking prevents silent truncation on contexts exceeding 512 tokens.
"""

import json
import math
import os
import re
import time
from collections.abc import Callable
from typing import Any, Protocol

from eval_harness.judges.base import (
    BaseJudgeEvaluator,
    build_verdict,
    calibrate_decision_confidence,
    is_refusal_response,
    split_claims,
    strip_citation_tags,
)
from eval_harness.schemas import EvalSample, JudgeVerdict, RAGOutput

DEFAULT_NLI_MODEL_REPO = "Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def chunk_context_windows(
    text: str,
    *,
    max_words: int = 320,
    overlap_words: int = 64,
) -> list[str]:
    """Split long contexts (> 512 subword tokens) into overlapping windows for NLI scoring."""
    words = text.split()
    if len(words) <= max_words:
        return [text] if text.strip() else []
    step = max(1, max_words - overlap_words)
    windows: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        windows.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return windows


class NLIScorerBackend(Protocol):
    """Discriminative scoring seam supporting ONNX NLI models and deterministic test fakes."""

    def score_entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Return P(entailment | premise, hypothesis) in [0.0, 1.0] for each pair."""

    def score_relevance(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Return discriminative relevance probability in [0.0, 1.0] for (question, answer)."""


def _default_onnx_loader(
    repo_id: str,
) -> tuple[Any, Any, dict[str, int]]:
    """Lazy-load quantized ONNX Runtime NLI session + fast Rust tokenizer from HF Hub."""
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    cache_dir = os.getenv("HF_HOME") or None
    tokenizer_path = hf_hub_download(
        repo_id=repo_id, filename="tokenizer.json", cache_dir=cache_dir
    )
    tokenizer = Tokenizer.from_file(tokenizer_path)

    label_map: dict[str, int] = {"entailment": 0, "neutral": 1, "contradiction": 2}
    try:
        config_path = hf_hub_download(
            repo_id=repo_id, filename="config.json", cache_dir=cache_dir
        )
        with open(config_path, encoding="utf-8") as fp:
            config_data = json.loads(fp.read())
        raw_id2label = config_data.get("id2label", {})
        if isinstance(raw_id2label, dict) and raw_id2label:
            parsed_map = {str(lbl).lower(): int(idx) for idx, lbl in raw_id2label.items()}
            if "entailment" in parsed_map:
                label_map = parsed_map
    except Exception:
        pass

    model_path: str | None = None
    for candidate in ("onnx/model_quantized.onnx", "onnx/model.onnx", "model.onnx"):
        try:
            model_path = hf_hub_download(
                repo_id=repo_id, filename=candidate, cache_dir=cache_dir
            )
            break
        except Exception:
            continue
    if model_path is None:
        raise FileNotFoundError(f"Could not locate ONNX model artifact inside '{repo_id}'.")

    session_opts = ort.SessionOptions()
    session_opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        model_path,
        sess_options=session_opts,
        providers=["CPUExecutionProvider"],
    )
    return session, tokenizer, label_map


class ONNXMultilingualNLIBackend:
    """Lazy-loaded ONNX NLI & cross-encoder scorer (`$0.00`, deterministic on CPU)."""

    def __init__(
        self,
        *,
        repo_id: str = DEFAULT_NLI_MODEL_REPO,
        max_length: int = 512,
        loader: Callable[[str], tuple[Any, Any, dict[str, int]]] | None = None,
    ) -> None:
        self._repo_id = repo_id
        self._max_length = max_length
        self._loader = loader or _default_onnx_loader
        self._session: Any = None
        self._tokenizer: Any = None
        self._label_map: dict[str, int] = {}

    def _ensure_loaded(self) -> tuple[Any, Any, dict[str, int]]:
        if self._session is None or self._tokenizer is None:
            session, tokenizer, label_map = self._loader(self._repo_id)
            tokenizer.enable_truncation(max_length=self._max_length)
            tokenizer.enable_padding(pad_id=0)
            self._session = session
            self._tokenizer = tokenizer
            self._label_map = label_map
        return self._session, self._tokenizer, self._label_map

    def _infer_logits(self, pairs: list[tuple[str, str]]) -> Any:
        import numpy as np

        session, tokenizer, _ = self._ensure_loaded()
        encoded = tokenizer.encode_batch(pairs)
        input_ids = np.array([enc.ids for enc in encoded], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask for enc in encoded], dtype=np.int64)
        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        get_inputs = getattr(session, "get_inputs", None)
        if callable(get_inputs):
            expected_names = {inp.name for inp in get_inputs()}
            if "token_type_ids" in expected_names:
                feed["token_type_ids"] = np.array(
                    [enc.type_ids for enc in encoded], dtype=np.int64
                )
        logits = session.run(None, feed)[0]
        return np.asarray(logits, dtype=np.float64)

    def score_entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score entailment probability normalized across {entailment, contradiction}."""
        if not pairs:
            return []
        import numpy as np

        logits = self._infer_logits(pairs)
        if logits.ndim == 2 and logits.shape[1] == 1:
            return [round(1.0 / (1.0 + math.exp(-float(val))), 4) for val in logits[:, 0]]

        ent_idx = self._label_map.get("entailment", 0)
        contra_idx = self._label_map.get("contradiction", 2)
        scores: list[float] = []
        for row in logits:
            pair_logits = np.array([row[ent_idx], row[contra_idx]], dtype=np.float64)
            pair_logits -= np.max(pair_logits)
            exp_vals = np.exp(pair_logits)
            prob_entail = float(exp_vals[0] / (exp_vals[0] + exp_vals[1]))
            scores.append(round(prob_entail, 4))
        return scores

    def score_relevance(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Compute P(not contradiction) from NLI logits or sigmoid for 1-logit cross-encoders."""
        if not pairs:
            return []
        import numpy as np

        logits = self._infer_logits(pairs)
        if logits.ndim == 2 and logits.shape[1] == 1:
            return [round(1.0 / (1.0 + math.exp(-float(val))), 4) for val in logits[:, 0]]

        contra_idx = self._label_map.get("contradiction", 2)
        scores: list[float] = []
        for row in logits:
            shifted = row - np.max(row)
            probs = np.exp(shifted) / np.sum(np.exp(shifted))
            score = max(0.0, min(1.0, float(1.0 - probs[contra_idx])))
            scores.append(round(score, 4))
        return scores


class LexicalDiscriminativeBackend:
    """Zero-download deterministic discriminative scorer for air-gapped CI smoke checks."""

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(_TOKEN_RE.findall(text.lower()))

    def score_entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for premise, hypothesis in pairs:
            h_toks = self._tokens(hypothesis)
            if not h_toks:
                scores.append(0.0)
                continue
            p_toks = self._tokens(premise)
            recall = len(p_toks & h_toks) / len(h_toks)
            scores.append(round(min(1.0, max(0.0, recall)), 4))
        return scores

    def score_relevance(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for question, answer in pairs:
            q_toks = self._tokens(question)
            a_toks = self._tokens(answer)
            if not q_toks or not a_toks:
                scores.append(0.0)
                continue
            overlap = len(q_toks & a_toks) / len(q_toks)
            length_bonus = 0.35 if len(a_toks) >= 6 else 0.1
            scores.append(round(min(1.0, overlap * 0.7 + length_bonus), 4))
        return scores


class LocalNLIVerifier(BaseJudgeEvaluator):
    """Air-gapped `$0.00` discriminative NLI verifier (`0.000` variance, sliding-window)."""

    def __init__(
        self,
        *,
        scorer: NLIScorerBackend | None = None,
        name: str = "LocalNLIVerifier(mDeBERTa-v3-ONNX)",
        window_max_words: int = 320,
        window_overlap_words: int = 64,
    ) -> None:
        self._scorer: NLIScorerBackend = scorer or ONNXMultilingualNLIBackend()
        self.name = name
        self._window_max_words = window_max_words
        self._window_overlap_words = window_overlap_words

    def _expand_windows(self, contexts: list[str]) -> list[str]:
        windows: list[str] = []
        for ctx in contexts:
            windows.extend(
                chunk_context_windows(
                    ctx,
                    max_words=self._window_max_words,
                    overlap_words=self._window_overlap_words,
                )
            )
        return windows

    def _max_entailment_over_contexts(
        self, claims: list[str], contexts: list[str]
    ) -> float:
        windows = self._expand_windows(contexts)
        if not claims or not windows:
            return 0.0
        pairs = [(win, claim) for claim in claims for win in windows]
        raw_scores = self._scorer.score_entailment(pairs)
        stride = len(windows)
        claim_scores = [
            max(raw_scores[idx * stride : (idx + 1) * stride]) for idx in range(len(claims))
        ]
        return sum(claim_scores) / len(claim_scores)

    def _context_precision_score(
        self, reference_claims: list[str], contexts: list[str]
    ) -> float:
        """Fraction of retrieved contexts that genuinely entail at least one reference claim."""
        if not contexts or not reference_claims:
            return 0.0
        relevant_ctx = 0
        for ctx in contexts:
            windows = self._expand_windows([ctx])
            if not windows:
                continue
            pairs = [(win, claim) for claim in reference_claims for win in windows]
            scores = self._scorer.score_entailment(pairs)
            if scores and max(scores) >= 0.50:
                relevant_ctx += 1
        return relevant_ctx / len(contexts)

    async def evaluate(
        self,
        sample: EvalSample,
        output: RAGOutput,
        pass_threshold: float = 0.70,
    ) -> JudgeVerdict:
        """Deterministically score faithfulness, relevancy, context recall/precision & refusal."""
        started_at = time.perf_counter()
        refused = is_refusal_response(output)

        if sample.query_type == "unanswerable_refusal":
            latency_ms = (time.perf_counter() - started_at) * 1000.0
            if refused:
                return build_verdict(
                    sample_id=sample.id,
                    judge_name=self.name,
                    faithfulness=1.0,
                    answer_relevancy=1.0,
                    context_recall=1.0,
                    context_precision=1.0,
                    refusal_accuracy=1.0,
                    confidence=0.5,
                    model_confidence=None,
                    policy_override_applied=True,
                    policy_reason="unanswerable_trap_refused",
                    cost_source="zero_local",
                    pass_threshold=pass_threshold,
                    latency_ms=latency_ms,
                    rationale="Verified GracefulRefusal on unanswerable trap query.",
                )
            return build_verdict(
                sample_id=sample.id,
                judge_name=self.name,
                faithfulness=0.0,
                answer_relevancy=0.0,
                context_recall=0.0,
                context_precision=0.0,
                refusal_accuracy=0.0,
                confidence=0.5,
                model_confidence=None,
                policy_override_applied=True,
                policy_reason="unanswerable_trap_hallucinated",
                cost_source="zero_local",
                pass_threshold=pass_threshold,
                latency_ms=latency_ms,
                rationale="Failed unanswerable trap: answered without GracefulRefusal.",
            )

        if output.refusal_triggered:
            latency_ms = (time.perf_counter() - started_at) * 1000.0
            return build_verdict(
                sample_id=sample.id,
                judge_name=self.name,
                faithfulness=1.0,
                answer_relevancy=0.0,
                context_recall=0.0,
                context_precision=0.0,
                refusal_accuracy=0.0,
                confidence=0.5,
                model_confidence=None,
                policy_override_applied=True,
                policy_reason="answerable_false_refusal",
                cost_source="zero_local",
                pass_threshold=pass_threshold,
                latency_ms=latency_ms,
                rationale="False refusal triggered on an answerable sample.",
            )

        answer_claims = split_claims(output.answer)
        reference_claims = split_claims(sample.ground_truth_answer)
        clean_answer = strip_citation_tags(output.answer)

        faithfulness = self._max_entailment_over_contexts(answer_claims, output.retrieved_contexts)
        context_recall = self._max_entailment_over_contexts(
            reference_claims, output.retrieved_contexts
        )
        context_precision = self._context_precision_score(
            reference_claims, output.retrieved_contexts
        )
        relevancy = (
            self._scorer.score_relevance([(sample.question, clean_answer)])[0]
            if clean_answer
            else 0.0
        )

        composite_est = (faithfulness + relevancy + context_recall) / 3.0
        confidence = calibrate_decision_confidence(composite_est, pass_threshold)
        latency_ms = (time.perf_counter() - started_at) * 1000.0
        return build_verdict(
            sample_id=sample.id,
            judge_name=self.name,
            faithfulness=faithfulness,
            answer_relevancy=relevancy,
            context_recall=context_recall,
            context_precision=context_precision,
            refusal_accuracy=1.0,
            confidence=confidence,
            pass_threshold=pass_threshold,
            latency_ms=latency_ms,
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            cost_source="zero_local",
            model_confidence=confidence,
            rationale=(
                f"LocalNLI claims={len(answer_claims)}, refs={len(reference_claims)}, "
                f"contexts={len(output.retrieved_contexts)}, conf={confidence:.2f}."
            ),
        )
