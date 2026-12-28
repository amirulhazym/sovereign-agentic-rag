"""Cumulative per-request token allowance preflight and reservation ledger (R4 F04).

Computes a conservative serialized input upper bound (messages + tool schemas + framing +
safety margin) BEFORE every provider call, never coerces negative allowance to 1, enforces
`min_viable_output`, retains conservative reservations when usage is missing/interrupted,
and prevents double-counting cached input or reasoning tokens included in completion usage.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from app.providers.base import ChatMessage

ESTIMATOR_ID = "conservative_utf8_json_bytes_div3_plus15pct_v1"


def estimate_serialized_input_bound(
    messages: list[ChatMessage],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[int, int]:
    """Return `(input_bound_tokens, safety_margin_tokens)` for the exact outbound payload.

    Clearly labelled conservative estimate (not a vendor-exact tokenizer): divides UTF-8
    serialized JSON byte count by 3.0, adds per-message framing overhead, plus max(64, 15%).
    """
    serialized_msgs: list[dict[str, Any]] = []
    for m in messages:
        entry: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.name:
            entry["name"] = m.name
        if m.tool_call_id:
            entry["tool_call_id"] = m.tool_call_id
        if m.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type or "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_json},
                }
                for tc in m.tool_calls
            ]
        if m.reasoning_content:
            entry["reasoning_content"] = m.reasoning_content
        serialized_msgs.append(entry)

    payload_obj: dict[str, Any] = {"messages": serialized_msgs}
    if tools:
        payload_obj["tools"] = tools
    raw_bytes = len(
        json.dumps(payload_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )
    base_tokens = math.ceil(raw_bytes / 3.0) + (len(messages) * 8) + 16
    margin = max(64, math.ceil(base_tokens * 0.15))
    return base_tokens + margin, margin


@dataclass(frozen=True)
class TokenBudgetDecision:
    """Outcome of a single pre-dispatch budget preflight check."""

    allowed: bool
    reason: str
    remaining: int
    input_bound: int
    output_cap: int
    reserved_tokens: int
    safety_margin_tokens: int
    estimator_id: str = ESTIMATOR_ID
    reservation_id: int | None = None


@dataclass
class AttemptLedgerEntry:
    """Sanitized per-attempt accounting record (zero prompt/response content or secrets)."""

    attempt: int
    stage: str
    estimator_id: str
    input_bound: int
    safety_margin_tokens: int
    output_cap: int
    reserved_tokens: int
    actual_prompt_tokens: int | None = None
    actual_completion_tokens: int | None = None
    cached_input_tokens: int = 0
    usage_reported: bool = False
    settled_tokens: int = 0
    overrun: bool = False
    outcome: str = "reserved"


@dataclass
class TokenBudgetLedger:
    """Atomic per-request token reservation and settlement ledger."""

    request_budget: int
    settled_usage: int = 0
    unresolved_reservations: int = 0
    provider_output_limit: int = 8192
    model_context_limit: int = 64000
    min_viable_output: int = 32
    overrun_observed: bool = False
    entries: list[AttemptLedgerEntry] = field(default_factory=list)
    _active_reservations: dict[int, AttemptLedgerEntry] = field(default_factory=dict)
    _next_id: int = 1

    @property
    def remaining(self) -> int:
        return self.request_budget - self.settled_usage - self.unresolved_reservations

    def preflight_and_reserve(
        self,
        *,
        stage: str,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        policy_output_cap: int,
        explicit_input_bound: int | None = None,
    ) -> TokenBudgetDecision:
        if self.overrun_observed:
            return TokenBudgetDecision(
                allowed=False,
                reason="execution_budget_overrun_halt",
                remaining=self.remaining,
                input_bound=0,
                output_cap=0,
                reserved_tokens=0,
                safety_margin_tokens=0,
            )

        if explicit_input_bound is not None:
            input_bound = max(0, int(explicit_input_bound))
            margin = 0
        else:
            input_bound, margin = estimate_serialized_input_bound(messages, tools)

        rem = self.remaining
        output_cap = min(
            int(policy_output_cap),
            int(self.provider_output_limit),
            rem - input_bound,
            int(self.model_context_limit) - input_bound,
        )
        if output_cap < self.min_viable_output:
            return TokenBudgetDecision(
                allowed=False,
                reason="execution_budget_exhausted",
                remaining=rem,
                input_bound=input_bound,
                output_cap=0,
                reserved_tokens=0,
                safety_margin_tokens=margin,
            )

        reserve = input_bound + output_cap
        rid = self._next_id
        self._next_id += 1
        entry = AttemptLedgerEntry(
            attempt=rid,
            stage=stage,
            estimator_id=ESTIMATOR_ID,
            input_bound=input_bound,
            safety_margin_tokens=margin,
            output_cap=output_cap,
            reserved_tokens=reserve,
        )
        self.unresolved_reservations += reserve
        self._active_reservations[rid] = entry
        self.entries.append(entry)
        return TokenBudgetDecision(
            allowed=True,
            reason="ok",
            remaining=rem,
            input_bound=input_bound,
            output_cap=output_cap,
            reserved_tokens=reserve,
            safety_margin_tokens=margin,
            reservation_id=rid,
        )

    def release_unsent(self, reservation_id: int | None) -> None:
        if reservation_id is None:
            return
        entry = self._active_reservations.pop(reservation_id, None)
        if entry is None:
            return
        self.unresolved_reservations = max(0, self.unresolved_reservations - entry.reserved_tokens)
        entry.outcome = "released_unsent"
        entry.settled_tokens = 0

    def settle(
        self,
        reservation_id: int | None,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        cached_input_tokens: int = 0,
        usage_reported: bool,
        outcome: str = "completed",
    ) -> None:
        """Reconcile a reservation exactly once; retain conservative bound if usage missing."""
        if reservation_id is None:
            return
        entry = self._active_reservations.pop(reservation_id, None)
        if entry is None:
            return
        self.unresolved_reservations = max(0, self.unresolved_reservations - entry.reserved_tokens)
        entry.outcome = outcome
        entry.usage_reported = bool(usage_reported)
        entry.cached_input_tokens = max(0, int(cached_input_tokens))

        if usage_reported and (prompt_tokens > 0 or completion_tokens > 0):
            actual_total = max(0, int(prompt_tokens)) + max(0, int(completion_tokens))
            entry.actual_prompt_tokens = max(0, int(prompt_tokens))
            entry.actual_completion_tokens = max(0, int(completion_tokens))
            entry.settled_tokens = actual_total
            if actual_total > entry.reserved_tokens:
                entry.overrun = True
                self.overrun_observed = True
        else:
            # Missing usage / interrupted stream / timeout: retain conservative reservation!
            entry.actual_prompt_tokens = None
            entry.actual_completion_tokens = None
            entry.settled_tokens = entry.reserved_tokens

        self.settled_usage += entry.settled_tokens
        if self.settled_usage > self.request_budget:
            self.overrun_observed = True
