"""Provider-agnostic adaptive reasoning and output token-budget translation helpers.

Application-level routing decides whether a turn deserves non-thinking, low, or high reasoning
(never `max` by default). Each provider adapter translates that decision strictly into its
own verified API contract so DeepSeek-specific fields never leak to generic OpenAI-compatible,
Anthropic, Gemini, or Ollama endpoints.
"""

from __future__ import annotations

from typing import Any, Literal

EffortLevel = Literal["none", "low", "high", "max"]
ThinkingMode = Literal["auto", "disabled", "enabled"]

_EFFORT_ORDER: dict[EffortLevel, int] = {
    "none": 0,
    "low": 1,
    "high": 2,
    "max": 3,
}


def clamp_effort(requested: EffortLevel, ceiling: EffortLevel = "high") -> EffortLevel:
    """Cap requested reasoning effort to the configured deployment ceiling."""
    if _EFFORT_ORDER[requested] <= _EFFORT_ORDER[ceiling]:
        return requested
    return ceiling


def build_deepseek_reasoning_params(
    *,
    mode: ThinkingMode,
    effort: EffortLevel,
    has_tools: bool,
    has_tool_history: bool,
    prior_plain_assistant_missing_reasoning: bool = False,
) -> dict[str, Any]:
    """Translate adaptive policy into verified DeepSeek Chat Completions parameters.

    Important protocol rule (official DeepSeek docs):
    When `tools` are present and thinking mode is enabled, prior assistant messages (including
    non-tool assistant turns) MUST carry `reasoning_content`. If an old persisted assistant
    message lacks `reasoning_content`, callers must either apply a clean history boundary or
    fall back to `thinking: {"type": "disabled"}` rather than fabricating fake reasoning.
    """
    _ = has_tool_history
    if mode == "disabled" or effort == "none":
        return {"thinking": {"type": "disabled"}}

    if has_tools and prior_plain_assistant_missing_reasoning:
        return {"thinking": {"type": "disabled"}}

    resolved_effort: EffortLevel = effort if effort != "none" else "low"
    if mode == "enabled":
        return {
            "thinking": {"type": "enabled"},
            "reasoning_effort": resolved_effort,
        }

    # mode == "auto": resolved by caller's policy decision into enabled/disabled
    if resolved_effort in {"low", "high", "max"}:
        return {
            "thinking": {"type": "enabled"},
            "reasoning_effort": resolved_effort,
        }
    return {"thinking": {"type": "disabled"}}
