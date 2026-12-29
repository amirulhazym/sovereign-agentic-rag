import { describe, expect, it } from "vitest";
import { createClientTurnTimer } from "@/lib/stream-metrics";

describe("Step 1 client stream metrics", () => {
  it("tracks submit -> firstStatusMs, firstTokenMs, and completedMs separately", () => {
    let now = 1000;
    const timer = createClientTurnTimer(() => now);

    now = 1045;
    timer.markFirstStatus();
    now = 1120;
    timer.markFirstStatus(); // idempotent: keeps first status timestamp

    now = 1280;
    timer.markFirstToken("  "); // whitespace-only ignored
    expect(timer.snapshot().firstTokenMs).toBeNull();

    now = 1310;
    timer.markFirstToken("Answer");
    now = 1490;
    timer.markFirstToken(" more"); // idempotent

    now = 1850;
    const snap = timer.finish();
    expect(snap).toEqual({
      firstStatusMs: 45,
      firstTokenMs: 310,
      completedMs: 850,
    });
  });
});
