"""Native OpenRouter Decisions API v1 transport, typed schemas, pricing, and strict validation.

Implements the official `POST https://openrouter.ai/api/v1/decisions` contract verified on
2026-12-21 against https://openrouter.ai/docs/guides/features/decisions and
https://openrouter.ai/api/v1/models?output_modalities=all.

Strictly independent of any application backend so this module can be reused standalone.
"""

from __future__ import annotations

import asyncio
import math
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

OPENROUTER_DECISIONS_ENDPOINT = "https://openrouter.ai/api/v1/decisions"

# Verified 2026-12-21 from GET https://openrouter.ai/api/v1/models?output_modalities=all
# Prices are USD per 1M input tokens; output tokens are $0.00 on decision endpoints.
OPENROUTER_DECISION_INPUT_COST_PER_1M: dict[str, float] = {
    "google/gemini-decision-2": 0.10,
    "google/gemini-decision-2-20261215": 0.10,
    "google/gemini-decision-1": 0.10,
    "~google/gemini-decision-latest": 0.10,
    "typesafe/jev-1.16": 0.021,  # 50% promo off $0.042 reported by OpenRouter endpoint metadata
    "typesafe/jev-1.16-20261216": 0.021,
    "typesafe/jev-1.14": 0.042,
    "typesafe/jev-1.14-20261014": 0.042,
    "typesafe/jev-1.13": 0.042,
    "~typesafe/jev-latest": 0.021,
}

RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504, 524, 529})

CostSource = Literal["provider_reported", "estimated_pricing", "zero_local", "unknown"]


class DecisionAPIError(RuntimeError):
    """Raised when an OpenRouter Decisions API request fails with an HTTP or transport error."""

    def __init__(self, status_code: int | None, message: str) -> None:
        self.status_code = status_code
        super().__init__(message)


class DecisionRefusalError(RuntimeError):
    """Raised when a provider returns `type: 'refusal'` for a required evaluation question."""

    def __init__(self, question_key: str, model: str) -> None:
        self.question_key = question_key
        self.model = model
        super().__init__(
            f"Decision model '{model}' refused to answer required question '{question_key}'."
        )


class DecisionResponseValidationError(ValueError):
    """Raised when a Decisions API response is missing keys, malformed, or out of range."""


class DecisionsV1Usage(BaseModel):
    """Normalized usage block matching OpenRouter Decisions API v1 (`input_tokens`, `cost`)."""

    model_config = ConfigDict(extra="allow")

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost: float | None = Field(default=None, ge=0.0)
    is_byok: bool | None = None
    input_tokens_details: dict[str, Any] = Field(default_factory=dict)
    cost_details: dict[str, Any] = Field(default_factory=dict)


class DecisionsV1Answer(BaseModel):
    """Single typed answer inside `DecisionsV1Response.answers`."""

    model_config = ConfigDict(extra="allow")

    type: str
    noul: float | None = None
    choice: str | None = None
    choices: list[str] | None = None
    score: float | None = None
    probabilities: dict[str, float] | None = None
    legend: dict[str, str] | None = None
    confidence: float | None = None


class DecisionsV1Response(BaseModel):
    """Top-level typed response envelope returned by `POST /api/v1/decisions`."""

    model_config = ConfigDict(extra="allow")

    id: str = ""
    model: str = ""
    provider: str = ""
    answers: dict[str, DecisionsV1Answer]
    usage: DecisionsV1Usage = Field(default_factory=DecisionsV1Usage)


def lookup_input_cost_per_1m(model_id: str) -> float | None:
    """Return verified OpenRouter USD/1M input token rate or None when model is unknown."""
    normalized = model_id.strip().lower()
    if normalized in OPENROUTER_DECISION_INPUT_COST_PER_1M:
        return OPENROUTER_DECISION_INPUT_COST_PER_1M[normalized]
    for slug, rate in OPENROUTER_DECISION_INPUT_COST_PER_1M.items():
        if normalized.startswith(slug + "-"):
            return rate
    return None


def resolve_usage_cost(
    *,
    model_requested: str,
    model_returned: str,
    usage: DecisionsV1Usage,
) -> tuple[float, CostSource, float | None]:
    """Resolve `(effective_cost_usd, cost_source, provider_reported_cost_usd)` transparently."""
    if usage.cost is not None and math.isfinite(usage.cost) and usage.cost >= 0.0:
        reported = round(float(usage.cost), 8)
        return reported, "provider_reported", reported

    rate = lookup_input_cost_per_1m(model_returned) or lookup_input_cost_per_1m(model_requested)
    if rate is not None and usage.input_tokens > 0:
        est = round((usage.input_tokens / 1_000_000.0) * rate, 8)
        return est, "estimated_pricing", None

    return 0.0, "unknown", None


def _require_unit_float(value: Any, label: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise DecisionResponseValidationError(f"Expected numeric value for {label}, got {value!r}.")
    num = float(value)
    if not math.isfinite(num) or num < 0.0 or num > 1.0:
        raise DecisionResponseValidationError(f"{label} out of [0.0, 1.0]: {num!r}.")
    return round(num, 6)


def _validate_probability_map(prob_map: dict[str, float] | None, label: str) -> None:
    if prob_map is None:
        return
    if not isinstance(prob_map, dict) or not prob_map:
        raise DecisionResponseValidationError(f"Invalid probabilities map for {label}.")
    total = 0.0
    for k, v in prob_map.items():
        total += _require_unit_float(v, f"{label}.probabilities[{k!r}]")
    if total > 1.05 or total < 0.95:
        raise DecisionResponseValidationError(
            f"{label}.probabilities sum must be ~1.0, got {total:.4f}."
        )


def validate_typed_answers(
    response: DecisionsV1Response,
    expected_questions: dict[str, dict[str, Any]],
) -> dict[str, DecisionsV1Answer]:
    """Validate every requested question key strictly (fail closed on refusal/missing/invalid)."""
    if not isinstance(response.answers, dict):
        raise DecisionResponseValidationError("Decisions response 'answers' must be an object.")

    validated: dict[str, DecisionsV1Answer] = {}
    for q_key, q_spec in expected_questions.items():
        ans = response.answers.get(q_key)
        if ans is None:
            raise DecisionResponseValidationError(
                f"Missing required answer for question '{q_key}'."
            )
        if ans.type == "refusal":
            raise DecisionRefusalError(q_key, response.model or "unknown")

        expected_type = "noul" if q_spec.get("type") == "predicate" else q_spec.get("type")
        if ans.type != expected_type:
            raise DecisionResponseValidationError(
                f"Question '{q_key}' expected type '{expected_type}', got '{ans.type}'."
            )

        if ans.confidence is not None:
            _require_unit_float(ans.confidence, f"{q_key}.confidence")

        if expected_type == "noul":
            if ans.noul is None:
                raise DecisionResponseValidationError(
                    f"Question '{q_key}' of type 'noul' missing numeric 'noul' field."
                )
            _require_unit_float(ans.noul, f"{q_key}.noul")
        elif expected_type == "choice":
            criteria = q_spec.get("criteria")
            if not ans.choice or not isinstance(ans.choice, str):
                raise DecisionResponseValidationError(
                    f"Question '{q_key}' of type 'choice' missing string 'choice'."
                )
            if isinstance(criteria, dict) and ans.choice not in criteria:
                raise DecisionResponseValidationError(
                    f"Question '{q_key}' returned unknown choice '{ans.choice}'."
                )
            _validate_probability_map(ans.probabilities, q_key)
        elif expected_type == "score":
            criteria = q_spec.get("criteria")
            if not isinstance(criteria, list) or len(criteria) < 2:
                raise DecisionResponseValidationError(
                    f"Question '{q_key}' must declare at least 2 ordered score levels."
                )
            if not isinstance(ans.score, int | float) or isinstance(ans.score, bool):
                raise DecisionResponseValidationError(
                    f"Question '{q_key}' of type 'score' missing numeric 'score'."
                )
            max_idx = float(len(criteria) - 1)
            if not math.isfinite(ans.score) or ans.score < 0.0 or ans.score > max_idx:
                raise DecisionResponseValidationError(
                    f"Question '{q_key}' score {ans.score!r} outside [0.0, {max_idx}]."
                )
            _validate_probability_map(ans.probabilities, q_key)

        validated[q_key] = ans
    return validated


def _sanitize_error_text(raw: str, api_key: str) -> str:
    cleaned = raw[:400]
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    return cleaned


class OpenRouterDecisionsClient:
    """Async client for `POST https://openrouter.ai/api/v1/decisions` with bounded retries."""

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str = OPENROUTER_DECISIONS_ENDPOINT,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        referer: str = "https://github.com/amirulhazym/sovereign-agentic-rag",
        app_title: str = "Sovereign Agentic RAG Evaluation Pipeline",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        clean_ep = endpoint.rstrip("/")
        self._endpoint = clean_ep if clean_ep.endswith("/decisions") else f"{clean_ep}/decisions"
        self._timeout = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._referer = referer
        self._app_title = app_title
        self._injected_client = http_client

    async def submit(
        self,
        *,
        model: str,
        state: str | dict[str, Any] | list[Any],
        questions: dict[str, dict[str, Any]],
    ) -> tuple[DecisionsV1Response, dict[str, DecisionsV1Answer]]:
        """Submit one native Decisions API v1 request and return validated typed answers."""
        if not self._api_key and self._injected_client is None:
            raise RuntimeError(
                "OPENROUTER_API_KEY is required for live OpenRouter Decisions API v1 calls."
            )

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "HTTP-Referer": self._referer,
            "X-Title": self._app_title,
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, Any] = {
            "model": model,
            "state": state,
            "questions": questions,
        }

        async def _send(client: httpx.AsyncClient) -> DecisionsV1Response:
            last_exc: Exception | None = None
            for attempt in range(self._max_retries + 1):
                try:
                    resp = await client.post(self._endpoint, headers=headers, json=payload)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_exc = exc
                    if attempt < self._max_retries:
                        await asyncio.sleep(0.25 * (2**attempt))
                        continue
                    raise DecisionAPIError(
                        None,
                        f"OpenRouter Decisions transport failure for '{model}': {exc}",
                    ) from exc

                if resp.status_code in RETRYABLE_HTTP_STATUSES and attempt < self._max_retries:
                    await asyncio.sleep(0.25 * (2**attempt))
                    continue

                if resp.status_code >= 400:
                    safe_msg = _sanitize_error_text(resp.text, self._api_key)
                    raise DecisionAPIError(
                        resp.status_code,
                        f"OpenRouter Decisions HTTP {resp.status_code} for '{model}': {safe_msg}",
                    )

                try:
                    raw_json = resp.json()
                except ValueError as exc:
                    raise DecisionResponseValidationError(
                        f"Non-JSON response from OpenRouter Decisions API: {exc}"
                    ) from exc

                if not isinstance(raw_json, dict) or "answers" not in raw_json:
                    raise DecisionResponseValidationError(
                        "Decisions API v1 response missing required 'answers' object."
                    )
                try:
                    return DecisionsV1Response.model_validate(raw_json)
                except Exception as exc:
                    raise DecisionResponseValidationError(
                        f"Invalid Decisions API v1 response schema: {exc}"
                    ) from exc

            raise DecisionAPIError(
                None,
                f"OpenRouter Decisions retries exhausted for '{model}': {last_exc}",
            )

        if self._injected_client is not None:
            parsed = await _send(self._injected_client)
        else:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                parsed = await _send(client)

        validated = validate_typed_answers(parsed, questions)
        return parsed, validated
