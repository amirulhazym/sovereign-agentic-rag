"""Typed, validated ConversationPolicyDecision contract replacing overloaded `needs_evidence`.

Enforces backend policy invariants so impossible combinations (e.g., `out_of_scope` +
`kb_retrieve`, `social` + bound KB tools, `none` inference + `hosted_quota`) fail validation
immediately, and guarantees zero unrestricted general-assistance routes exist.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from app.agents.routing.language import LanguageCode

PolicyAction = Literal[
    "social",
    "introduction",
    "identity",
    "product_help",
    "workspace_metadata",
    "clarification",
    "contextual_conversation",
    "explain_previous",
    "transform_previous",
    "retry_previous",
    "followup_lookup",
    "retrieve",
    "multi_document_compare",
    "mixed",
    "out_of_scope",
    "insufficient_evidence",
    "security_refusal",
    "technical_error",
]

ScopeDecision = Literal[
    "in_scope_social",
    "in_scope_meta",
    "in_scope_kb",
    "ambiguous",
    "out_of_scope",
    "security_blocked",
]

EvidenceRequirement = Literal[
    "none",
    "metadata_only",
    "prior_grounded",
    "kb_retrieve",
]

ContextRequirement = Literal[
    "none",
    "recent_social",
    "prior_grounded",
    "recent_history",
]

InferenceRequirement = Literal[
    "none",
    "bounded_conversational",
    "rag_generation",
    "agentic_tools",
]

BillingResponsibility = Literal[
    "zero_deterministic",
    "hosted_quota",
    "byok",
    "local",
]

ReasoningModePolicy = Literal["none", "disabled", "enabled", "auto"]
ReasoningEffortPolicy = Literal["none", "low", "high", "max"]

ALL_READONLY_KB_TOOLS: tuple[str, ...] = (
    "list_kb_documents",
    "hybrid_search",
    "read_document_section",
    "query_tabular_data",
)

# Output token ceilings (initial calibration targets; never mandatory minimums).
RESPONSE_BUDGETS: dict[str, int] = {
    "social": 64,
    "introduction": 96,
    "identity": 192,
    "product_help": 256,
    "workspace_metadata": 512,
    "clarification": 128,
    "contextual_conversation": 192,
    "explain_previous": 512,
    "transform_previous": 512,
    "retry_previous": 768,
    "followup_lookup": 512,
    "retrieve": 768,
    "multi_document_compare": 1536,
    "mixed": 896,
    "out_of_scope": 64,
    "insufficient_evidence": 192,
    "security_refusal": 64,
    "technical_error": 128,
}


class ReasoningPolicySpec(BaseModel):
    """Per-turn reasoning policy derived by backend application logic."""

    model_config = ConfigDict(frozen=True)

    mode: ReasoningModePolicy = "none"
    effort: ReasoningEffortPolicy = "none"


class ConversationPolicyDecision(BaseModel):
    """Single validated execution & billing policy contract enforced by the backend."""

    model_config = ConfigDict(frozen=True)

    action: PolicyAction
    task_type: str
    scope_decision: ScopeDecision
    evidence_requirement: EvidenceRequirement
    context_requirement: ContextRequirement
    inference_requirement: InferenceRequirement
    allowed_tools: tuple[str, ...] = ()
    effective_route: str
    response_budget: int
    reasoning_policy: ReasoningPolicySpec
    language: LanguageCode
    reason_code: str
    billing_responsibility: BillingResponsibility
    semantic_classifier_used: bool = False

    @model_validator(mode="after")
    def _validate_invariants(self) -> ConversationPolicyDecision:
        if self.response_budget < 0:
            raise ValueError("response_budget must be non-negative")
        if self.semantic_classifier_used and self.billing_responsibility == "zero_deterministic":
            raise ValueError(
                "paid semantic classifier turns cannot receive zero_deterministic billing"
            )
        if self.inference_requirement == "none":
            if (
                not self.semantic_classifier_used
                and self.billing_responsibility == "hosted_quota"
            ):
                raise ValueError("zero-inference turns cannot consume hosted_quota")
            if self.allowed_tools:
                raise ValueError("zero-inference turns cannot expose tools")
            if self.reasoning_policy.mode != "none":
                raise ValueError("zero-inference turns must have reasoning_policy.mode='none'")
        if self.inference_requirement == "bounded_conversational" and self.allowed_tools:
            raise ValueError("bounded_conversational calls must never bind KB tools")
        if self.action in {"out_of_scope", "security_refusal"}:
            if self.evidence_requirement == "kb_retrieve":
                raise ValueError(f"{self.action} cannot require kb_retrieve")
            if self.allowed_tools:
                raise ValueError(f"{self.action} cannot expose tools")
        if self.action in {"social", "introduction"} and self.allowed_tools:
            raise ValueError("social/introduction turns must never bind KB tools")
        return self


def _resolve_billing(
    *,
    inference_requirement: InferenceRequirement,
    inference_mode: Literal["LOCAL_ONPREM", "CLOUD_API"],
    has_byok_key: bool,
) -> BillingResponsibility:
    if inference_requirement == "none":
        return "zero_deterministic"
    if has_byok_key:
        return "byok"
    if inference_mode == "LOCAL_ONPREM":
        return "local"
    return "hosted_quota"


def build_policy_decision(
    *,
    action: str,
    intent_route: str,
    language: LanguageCode,
    reason_code: str,
    needs_evidence: bool,
    social_subtype: str = "none",
    rag_mode: Literal["fast", "agentic"] = "fast",
    inference_mode: Literal["LOCAL_ONPREM", "CLOUD_API"] = "CLOUD_API",
    has_byok_key: bool = False,
    fast_reasoning_mode: Literal["auto", "disabled", "enabled"] = "auto",
    agentic_reasoning_mode: Literal["auto", "disabled", "enabled"] = "auto",
    fast_reasoning_max_effort: Literal["low", "high", "max"] = "high",
    agentic_reasoning_max_effort: Literal["low", "high", "max"] = "high",
    semantic_classifier_used: bool = False,
) -> ConversationPolicyDecision:
    """Translate a router classification into a backend-enforced ConversationPolicyDecision."""
    # Map legacy router names to canonical PolicyAction values
    action_map: dict[str, PolicyAction] = {
        "social": "introduction" if social_subtype == "introduction" else "social",
        "introduction": "introduction",
        "identity": "identity",
        "product_help": "product_help",
        "workspace_metadata": "workspace_metadata",
        "clarify": "clarification",
        "clarification": "clarification",
        "contextual_conversation": "contextual_conversation",
        "explain_previous": "explain_previous",
        "transform_previous": "transform_previous",
        "retry_previous": "retry_previous",
        "followup": "followup_lookup",
        "followup_lookup": "followup_lookup",
        "retrieve": (
            "multi_document_compare" if intent_route == "multi_doc_compare" else "retrieve"
        ),
        "multi_document_compare": "multi_document_compare",
        "mixed": "mixed",
        "out_of_scope": "out_of_scope",
        "insufficient_evidence": "insufficient_evidence",
        "security_refusal": "security_refusal",
        "technical_error": "technical_error",
    }
    policy_action: PolicyAction = action_map.get(action, "retrieve")

    # Deterministic zero-LLM branch
    if not needs_evidence and policy_action in {
        "social",
        "introduction",
        "identity",
        "product_help",
        "workspace_metadata",
        "clarification",
        "out_of_scope",
        "security_refusal",
    }:
        scope_dec: ScopeDecision
        ev_req: EvidenceRequirement = "none"
        ctx_req: ContextRequirement = "none"
        if policy_action in {"social", "introduction"}:
            scope_dec = "in_scope_social"
            ctx_req = "recent_social"
        elif policy_action in {"identity", "product_help"}:
            scope_dec = "in_scope_meta"
        elif policy_action == "workspace_metadata":
            scope_dec = "in_scope_meta"
            ev_req = "metadata_only"
        elif policy_action == "clarification":
            scope_dec = "ambiguous"
        elif policy_action == "security_refusal":
            scope_dec = "security_blocked"
        else:
            scope_dec = "out_of_scope"

        det_billing: BillingResponsibility = "zero_deterministic"
        if semantic_classifier_used:
            if has_byok_key:
                det_billing = "byok"
            elif inference_mode == "LOCAL_ONPREM":
                det_billing = "local"
            else:
                det_billing = "hosted_quota"

        return ConversationPolicyDecision(
            action=policy_action,
            task_type=policy_action,
            scope_decision=scope_dec,
            evidence_requirement=ev_req,
            context_requirement=ctx_req,
            inference_requirement="none",
            allowed_tools=(),
            effective_route="deterministic",
            response_budget=RESPONSE_BUDGETS.get(policy_action, 128),
            reasoning_policy=ReasoningPolicySpec(mode="none", effort="none"),
            language=language,
            reason_code=reason_code,
            billing_responsibility=det_billing,
            semantic_classifier_used=semantic_classifier_used,
        )

    # Evidence / bounded LLM branch
    is_explain = policy_action in {"explain_previous", "transform_previous"}
    ev_req = "prior_grounded" if is_explain else "kb_retrieve"
    ctx_req = "prior_grounded" if is_explain else "recent_history"

    if rag_mode == "agentic" and not is_explain:
        inf_req: InferenceRequirement = "agentic_tools"
        allowed_tools = ALL_READONLY_KB_TOOLS
        eff_route = f"agentic:{intent_route}"
        rmode = agentic_reasoning_mode
        rmax = agentic_reasoning_max_effort
        if rmode == "disabled":
            rpolicy = ReasoningPolicySpec(mode="disabled", effort="none")
        elif rmode == "enabled":
            rpolicy = ReasoningPolicySpec(mode="enabled", effort=rmax)
        else:
            # Adaptive auto: multi-doc compare / mixed -> high (capped by rmax); simple -> low
            effort: ReasoningEffortPolicy = (
                rmax
                if policy_action in {"multi_document_compare", "mixed"}
                else "low"
            )
            rpolicy = ReasoningPolicySpec(mode="enabled", effort=effort)
    else:
        inf_req = "rag_generation"
        allowed_tools = ()
        eff_route = f"fast:{intent_route}"
        rmode = fast_reasoning_mode
        rmax = fast_reasoning_max_effort
        if rmode == "disabled":
            rpolicy = ReasoningPolicySpec(mode="disabled", effort="none")
        elif rmode == "enabled":
            rpolicy = ReasoningPolicySpec(mode="enabled", effort=rmax)
        else:
            # Adaptive auto: simple lookup & transform -> disabled (fast); compare -> high
            if policy_action in {"multi_document_compare"}:
                rpolicy = ReasoningPolicySpec(mode="enabled", effort=rmax)
            elif policy_action in {"mixed", "retry_previous"}:
                rpolicy = ReasoningPolicySpec(mode="enabled", effort="low")
            else:
                rpolicy = ReasoningPolicySpec(mode="disabled", effort="none")

    billing = _resolve_billing(
        inference_requirement=inf_req,
        inference_mode=inference_mode,
        has_byok_key=has_byok_key,
    )

    return ConversationPolicyDecision(
        action=policy_action,
        task_type=policy_action,
        scope_decision="in_scope_kb",
        evidence_requirement=ev_req,
        context_requirement=ctx_req,
        inference_requirement=inf_req,
        allowed_tools=allowed_tools,
        effective_route=eff_route,
        response_budget=RESPONSE_BUDGETS.get(policy_action, 768),
        reasoning_policy=rpolicy,
        language=language,
        reason_code=reason_code,
        billing_responsibility=billing,
        semantic_classifier_used=semantic_classifier_used,
    )
