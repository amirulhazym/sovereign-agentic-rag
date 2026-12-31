import type { CitationItem, CitationMode, NodeStatusEventPayload, ResponseSegment } from "@/types/api";

export type TurnOutcomeKind =
  | "verified_answer"
  | "retrieved_references"
  | "grounded_transform"
  | "mixed"
  | "social"
  | "product_metadata"
  | "clarification"
  | "out_of_scope"
  | "security_refusal"
  | "budget_exhausted"
  | "no_verified_matches"
  | "error"
  | "neutral";

export interface TurnOutcomeInput {
  citations: CitationItem[];
  citationMode?: CitationMode;
  conversationAction?: string | null;
  refusalReason?: string | null;
  responseProvenance?: string;
  segments?: ResponseSegment[];
  agentTrace?: NodeStatusEventPayload[];
  refusalTriggered?: boolean;
  hasError?: boolean;
}

const NON_SEARCH_PROVENANCES = new Set([
  "social",
  "introduction",
  "identity",
  "product_help",
  "workspace_metadata",
  "runtime_metadata",
  "clarify",
  "clarification",
  "provenance",
  "out_of_scope",
  "security_refusal",
  "technical_error",
]);

const BUDGET_STOP_REASONS = new Set([
  "execution_budget_exhausted",
  "execution_budget_overrun_halt",
  "execution_budget_cap_unsupported",
]);

export function hasCompletedEvidenceSearch(trace?: NodeStatusEventPayload[]): boolean {
  if (!trace || trace.length === 0) return false;
  return trace.some((ev) => {
    const n = ev.node.toLowerCase();
    const isSearchNode =
      n.includes("hybridretriever") ||
      n === "retriever" ||
      n === "tool:hybrid_search" ||
      n === "tool:read_document_section" ||
      n === "tool:query_tabular_data";
    return isSearchNode && ev.status === "completed";
  });
}

/**
 * Single authoritative UI outcome selector shared across live SSE, final `done` event,
 * and reloaded saved-message mapping (R4 F05).
 *
 * Strictly guarantees `no_verified_matches` ONLY fires after completed evidence retrieval
 * confirmed zero verified matches (never for social, product_help, clarify, out_of_scope,
 * security_refusal, budget exhaustion, errors, or partial_refusal-only segments).
 */
export function resolveTurnOutcome(turn: TurnOutcomeInput): TurnOutcomeKind {
  if (turn.hasError) return "error";

  const action = (turn.conversationAction ?? "").toLowerCase();
  const prov = (turn.responseProvenance ?? "").toLowerCase();
  const reason = (turn.refusalReason ?? "").toLowerCase();

  if (BUDGET_STOP_REASONS.has(reason) || prov === "budget_exhausted" ||
      turn.segments?.some(seg => seg.type === "budget_exhausted")) return "budget_exhausted";
  if (action === "security_refusal" || prov === "security_refusal" || reason.startsWith("security_")) {
    return "security_refusal";
  }
  if (action === "out_of_scope" || prov === "out_of_scope" || reason.startsWith("out_of_scope")) {
    return "out_of_scope";
  }
  if (action === "clarify" || prov === "clarify" || prov === "clarification") {
    return "clarification";
  }
  if (action === "social" || action === "introduction" || prov === "social" || prov === "introduction") {
    return "social";
  }
  if (
    action === "identity" ||
    action === "product_help" ||
    action === "workspace_metadata" ||
    action === "provenance" ||
    prov === "runtime_metadata" ||
    prov === "product_help" ||
    prov === "identity" ||
    prov === "workspace_metadata"
  ) {
    return "product_metadata";
  }

  if (turn.citations.length && turn.citationMode !== "retrieved_reference" &&
      prov !== "retrieved_reference" && (prov === "mixed" ||
      turn.segments?.some(seg => seg.type === "partial_refusal"))) return "mixed";
  if (prov === "grounded_transform" || action === "explain_previous") {
    return "grounded_transform";
  }
  if (
    turn.citations.length > 0 &&
    (turn.citationMode === "retrieved_reference" || prov === "retrieved_reference")
  ) {
    return "retrieved_references";
  }
  if (turn.citations.length > 0) {
    return "verified_answer";
  }

  if (NON_SEARCH_PROVENANCES.has(prov)) {
    return "neutral";
  }

  const searchRan = hasCompletedEvidenceSearch(turn.agentTrace);
  const confirmedNoEvidence =
    searchRan && (reason === "no_evidence" || reason === "low_confidence" ||
      prov === "insufficient_evidence" || Boolean(turn.refusalTriggered));

  if (confirmedNoEvidence && turn.citations.length === 0) {
    return "no_verified_matches";
  }

  return "neutral";
}

export function shouldShowNoVerifiedMatchesCard(turn: TurnOutcomeInput): boolean {
  return resolveTurnOutcome(turn) === "no_verified_matches";
}

export interface CollapsedTraceSummaryInput {
  citationsCount: number;
  outcome: TurnOutcomeKind | "verified";
  searchedCollectionNames: string[];
  searchedCollectionsCount?: number;
  fallbackApplied: boolean;
  intentRoute?: string;
  toolCount?: number;
}

/**
 * Honest single-line trace summary (Step 7 / V331-F02 fix).
 * Displays "Fallback applied" ONLY when `fallbackApplied === true`; multi-collection
 * searches without fallback report collection count, tool count, and evidence status separately.
 */
export function buildCollapsedTraceSummary(input: CollapsedTraceSummaryInput): string {
  const sourceCount = input.citationsCount;
  const sourceWord = sourceCount === 1 ? "source" : "sources";
  const toolSuffix =
    input.toolCount && input.toolCount > 0
      ? ` · ${input.toolCount} ${input.toolCount === 1 ? "tool" : "tools"}`
      : "";

  if (input.outcome === "grounded_transform") {
    return sourceCount > 0
      ? `Explained previous answer · Verified (${sourceCount} ${sourceWord})`
      : "Explained previous answer";
  }
  if (
    input.outcome === "social" ||
    input.outcome === "product_metadata" ||
    input.outcome === "clarification" ||
    input.outcome === "out_of_scope" ||
    input.outcome === "security_refusal"
  ) {
    return "Direct response";
  }
  if (input.outcome === "budget_exhausted") {
    return "Budget limit reached";
  }
  if (input.intentRoute === "direct") {
    return "Direct response";
  }

  const colCount = Math.max(
    input.searchedCollectionNames.length,
    input.searchedCollectionsCount ?? 0,
  );
  if (input.fallbackApplied) {
    const count = Math.max(colCount, 2);
    return input.outcome === "no_verified_matches"
      ? `Checked ${count} collections · 0 verified matches`
      : `Checked ${count} collections · Fallback applied`;
  }
  if (colCount > 1) {
    if (input.outcome === "no_verified_matches") {
      return `Checked ${colCount} collections${toolSuffix} · 0 verified matches`;
    }
    if (input.outcome === "retrieved_references") {
      return `Checked ${colCount} collections${toolSuffix} · Retrieved references (${sourceCount} ${sourceWord})`;
    }
    return sourceCount > 0
      ? `Checked ${colCount} collections${toolSuffix} · Verified (${sourceCount} ${sourceWord})`
      : `Checked ${colCount} collections${toolSuffix}`;
  }

  const scopeLabel = input.searchedCollectionNames[0] || "Workspace";
  if (input.outcome === "no_verified_matches") {
    return `Searched ${scopeLabel}${toolSuffix} · 0 verified matches`;
  }
  if (input.outcome === "retrieved_references") {
    return `Searched ${scopeLabel}${toolSuffix} · Retrieved references (${sourceCount} ${sourceWord})`;
  }
  return sourceCount > 0
    ? `Searched ${scopeLabel}${toolSuffix} · Verified (${sourceCount} ${sourceWord})`
    : `Searched ${scopeLabel}${toolSuffix}`;
}
