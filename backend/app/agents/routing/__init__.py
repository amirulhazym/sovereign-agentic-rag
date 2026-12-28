"""Modular deterministic routing subpackage for Sovereign Agentic RAG v3.3.0.

Splits language detection, social intent separation, and task-aware scope classification
out of the monolithic `conversation_router.py` module so each rule boundary stays small,
cohesive, and independently testable.
"""

from app.agents.routing.language import InputScriptClass, detect_language, inspect_input_script
from app.agents.routing.scope import (
    OUT_OF_SCOPE_TEMPLATE_EN,
    OUT_OF_SCOPE_TEMPLATE_MS,
    ScopeClassification,
    build_non_supported_script_reply,
    build_out_of_scope_refusal,
    classify_scope,
    is_live_world_query,
)
from app.agents.routing.social import (
    SocialMatch,
    SocialSubtype,
    build_social_reply,
    classify_social_utterance,
    strip_leading_greeting_only,
)

__all__ = [
    "InputScriptClass",
    "OUT_OF_SCOPE_TEMPLATE_EN",
    "OUT_OF_SCOPE_TEMPLATE_MS",
    "ScopeClassification",
    "SocialMatch",
    "SocialSubtype",
    "build_non_supported_script_reply",
    "build_out_of_scope_refusal",
    "build_social_reply",
    "classify_scope",
    "classify_social_utterance",
    "detect_language",
    "inspect_input_script",
    "is_live_world_query",
    "strip_leading_greeting_only",
]
