/**
 * Client-side monotonic stream timing utility (Step 1).
 * Measures browser submit -> first status, first useful answer token, and completion separately.
 */

export interface ClientTurnMetrics {
  firstStatusMs: number | null;
  firstTokenMs: number | null;
  completedMs: number | null;
}

export interface ClientTurnTimer {
  markFirstStatus: () => void;
  markFirstToken: (delta: string) => void;
  finish: () => ClientTurnMetrics;
  snapshot: () => ClientTurnMetrics;
}

function defaultNow(): number {
  if (typeof performance !== "undefined" && typeof performance.now === "function") {
    return performance.now();
  }
  return Date.now();
}

export function createClientTurnTimer(now: () => number = defaultNow): ClientTurnTimer {
  const startedAt = now();
  let firstStatusMs: number | null = null;
  let firstTokenMs: number | null = null;
  let completedMs: number | null = null;

  const elapsed = (): number => Math.max(Math.round(now() - startedAt), 0);

  return {
    markFirstStatus() {
      if (firstStatusMs === null) {
        firstStatusMs = elapsed();
      }
    },
    markFirstToken(delta: string) {
      if (firstTokenMs === null && delta.trim().length > 0) {
        firstTokenMs = elapsed();
      }
    },
    finish() {
      if (completedMs === null) {
        completedMs = elapsed();
      }
      return { firstStatusMs, firstTokenMs, completedMs };
    },
    snapshot() {
      return { firstStatusMs, firstTokenMs, completedMs };
    },
  };
}
