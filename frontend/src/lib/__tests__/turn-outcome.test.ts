import { describe, expect, it } from "vitest";
import { resolveTurnOutcome, shouldShowNoVerifiedMatchesCard } from "@/lib/turn-outcome";

describe("turn-outcome (R4 F05)", () => {
  it("never shows no_verified_matches on deterministic out_of_scope even if refusalTriggered=true", () => {
    const out = resolveTurnOutcome({
      citations: [],
      conversationAction: "out_of_scope",
      responseProvenance: "out_of_scope",
      refusalReason: "out_of_scope_creative",
      refusalTriggered: true,
    });
    expect(out).toBe("out_of_scope");
    expect(
      shouldShowNoVerifiedMatchesCard({
        citations: [],
        conversationAction: "out_of_scope",
        refusalTriggered: true,
      }),
    ).toBe(false);
  });

  it("never shows no_verified_matches for social, clarify, product_help, security, or budget exhaustion", () => {
    for (const sample of [
      { citations: [], conversationAction: "social", responseProvenance: "social" },
      { citations: [], conversationAction: "clarify", responseProvenance: "clarify" },
      { citations: [], conversationAction: "product_help", responseProvenance: "runtime_metadata" },
      {
        citations: [],
        conversationAction: "security_refusal",
        refusalReason: "security_instruction_override",
        refusalTriggered: true,
      },
      {
        citations: [],
        refusalReason: "execution_budget_exhausted",
        refusalTriggered: true,
      },
    ]) {
      expect(shouldShowNoVerifiedMatchesCard(sample)).toBe(false);
    }
  });

  it("shows no_verified_matches strictly when retrieval ran with confirmed zero evidence", () => {
    expect(
      resolveTurnOutcome({
        citations: [],
        refusalReason: "no_evidence",
        refusalTriggered: true,
        agentTrace: [{ node: "HybridRetriever", status: "completed", attempt: 1, latency_ms: 12, detail: "" }],
      }),
    ).toBe("no_verified_matches");

    // Without retrieval execution or no_evidence reason -> neutral (legacy safe default)
    expect(
      resolveTurnOutcome({
        citations: [],
        responseProvenance: "legacy_unknown",
        refusalTriggered: false,
      }),
    ).toBe("neutral");
  });

  it("separates retrieved_references from verified_answer", () => {
    const fakeCite = {
      citation_key: "[d:p1]",
      doc_id: "d",
      filename: "doc.md",
      page: 1,
      score: 0.8,
      breadcrumb: "doc",
      snippet: "s",
      content: "c",
    };
    expect(
      resolveTurnOutcome({
        citations: [fakeCite],
        citationMode: "retrieved_reference",
        responseProvenance: "retrieved_reference",
      }),
    ).toBe("retrieved_references");
    expect(
      resolveTurnOutcome({
        citations: [fakeCite],
        citationMode: "inline",
        responseProvenance: "workspace_grounded",
      }),
    ).toBe("verified_answer");
  });
});

it("keeps persisted budget stops distinct from failed searches", () => {
  expect(resolveTurnOutcome({
    citations: [], refusalTriggered: true,
    segments: [{type: "budget_exhausted", text: "Stopped", citations: []}],
    agentTrace: [{node: "HybridRetriever", status: "completed", attempt: 1, latency_ms: 2, detail: ""}],
  })).toBe("budget_exhausted");
});

it("does not claim a search on skipped retrieval or refusal alone", () => {
  for (const node of ["HybridRetriever", "GracefulRefusal"]) {
    expect(shouldShowNoVerifiedMatchesCard({
      citations: [], refusalTriggered: true,
      agentTrace: [{node, status: "skipped", attempt: 1, latency_ms: 0, detail: ""}],
    })).toBe(false);
  }
});
