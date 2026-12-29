import { describe, expect, it } from "vitest";
import { buildCollapsedTraceSummary } from "@/lib/turn-outcome";

describe("Step 7 (T16 / V331-F02) honest multi-collection fallback labeling", () => {
  it("never claims Fallback applied when 2 collections were searched with fallbackApplied=false", () => {
    const label = buildCollapsedTraceSummary({
      citationsCount: 2,
      outcome: "verified",
      searchedCollectionNames: ["HR & Enterprise Policies", "IT Infrastructure SOPs"],
      searchedCollectionsCount: 2,
      fallbackApplied: false,
      toolCount: 2,
    });
    expect(label).not.toMatch(/fallback applied/i);
    expect(label).toMatch(/2 collections/i);
    expect(label).toMatch(/2 sources/i);
  });

  it("shows Fallback applied ONLY when fallbackApplied=true", () => {
    const label = buildCollapsedTraceSummary({
      citationsCount: 1,
      outcome: "verified",
      searchedCollectionNames: ["HR & Enterprise Policies", "IT Infrastructure SOPs"],
      searchedCollectionsCount: 2,
      fallbackApplied: true,
      toolCount: 0,
    });
    expect(label).toMatch(/fallback applied/i);
    expect(label).toMatch(/2 collections/i);
  });
});
