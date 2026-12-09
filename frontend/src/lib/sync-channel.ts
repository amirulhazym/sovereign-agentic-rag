/**
 * Cross-tab real-time synchronization module bridging `/chat` and `/studio`.
 *
 * Uses `BroadcastChannel("sovereign_rag_sync")` as primary zero-latency transport,
 * paired with `localStorage` `storage` events as fallback plus a single shared
 * `sovereign_rag_inference_mode` key so mode switches persist across tabs.
 */

import type { InferenceMode } from "@/types/api";

export const SYNC_CHANNEL_NAME = "sovereign_rag_sync";
export const SHARED_MODE_STORAGE_KEY = "sovereign_rag_inference_mode";
const SYNC_STORAGE_FALLBACK_KEY = "sovereign_rag_sync_event";

export type SyncSource = "chat" | "studio";

export type SovereignSyncEvent =
  | {
      type: "TRACE_CREATED";
      traceId: string;
      sessionId: string;
      mode: InferenceMode;
      source: SyncSource;
      eventId: string;
      timestamp: number;
    }
  | {
      type: "FEEDBACK_UPDATED";
      messageId: string;
      rating: "up" | "down";
      source: SyncSource;
      eventId: string;
      timestamp: number;
    }
  | {
      type: "KB_UPDATED";
      collectionId?: string;
      source: SyncSource;
      eventId: string;
      timestamp: number;
    }
  | {
      type: "MODE_CHANGED";
      mode: InferenceMode;
      source: SyncSource;
      eventId: string;
      timestamp: number;
    };

export type SovereignSyncInput =
  | {
      type: "TRACE_CREATED";
      traceId: string;
      sessionId: string;
      mode: InferenceMode;
      source: SyncSource;
    }
  | {
      type: "FEEDBACK_UPDATED";
      messageId: string;
      rating: "up" | "down";
      source: SyncSource;
    }
  | {
      type: "KB_UPDATED";
      collectionId?: string;
      source: SyncSource;
    }
  | {
      type: "MODE_CHANGED";
      mode: InferenceMode;
      source: SyncSource;
    };

let seqCounter = 0;

export function readPersistedInferenceMode(): InferenceMode | null {
  if (typeof window === "undefined") {
    return null;
  }
  try {
    const raw = window.localStorage.getItem(SHARED_MODE_STORAGE_KEY);
    if (raw === "LOCAL_ONPREM" || raw === "CLOUD_API") {
      return raw;
    }
  } catch {
    // Storage unavailable in restricted browser context
  }
  return null;
}

export function writePersistedInferenceMode(mode: InferenceMode): void {
  if (typeof window === "undefined") {
    return;
  }
  try {
    window.localStorage.setItem(SHARED_MODE_STORAGE_KEY, mode);
  } catch {
    // Ignore storage quota errors
  }
}

export function broadcastSyncEvent(input: SovereignSyncInput): SovereignSyncEvent {
  seqCounter += 1;
  const event: SovereignSyncEvent = {
    ...input,
    eventId: `${Date.now()}_${seqCounter}_${Math.random().toString(36).slice(2, 7)}`,
    timestamp: Date.now(),
  };

  if (event.type === "MODE_CHANGED") {
    writePersistedInferenceMode(event.mode);
  }

  if (typeof BroadcastChannel !== "undefined") {
    try {
      const ch = new BroadcastChannel(SYNC_CHANNEL_NAME);
      ch.postMessage(event);
      ch.close();
    } catch {
      // Fallback to localStorage storage event below
    }
  }

  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(SYNC_STORAGE_FALLBACK_KEY, JSON.stringify(event));
    } catch {
      // Ignore storage errors
    }
  }

  return event;
}

export function subscribeSyncEvents(
  onEvent: (event: SovereignSyncEvent) => void,
): () => void {
  const seenIds = new Set<string>();

  const dispatch = (raw: unknown) => {
    if (!raw || typeof raw !== "object") {
      return;
    }
    const candidate = raw as Partial<SovereignSyncEvent>;
    if (typeof candidate.type !== "string" || typeof candidate.eventId !== "string") {
      return;
    }
    if (seenIds.has(candidate.eventId)) {
      return;
    }
    seenIds.add(candidate.eventId);
    if (seenIds.size > 120) {
      const first = seenIds.values().next().value;
      if (first) seenIds.delete(first);
    }
    onEvent(candidate as SovereignSyncEvent);
  };

  let channel: BroadcastChannel | null = null;
  if (typeof BroadcastChannel !== "undefined") {
    try {
      channel = new BroadcastChannel(SYNC_CHANNEL_NAME);
      channel.onmessage = (ev: MessageEvent) => {
        dispatch(ev.data);
      };
    } catch {
      channel = null;
    }
  }

  const handleStorage = (ev: StorageEvent) => {
    if (ev.key === SYNC_STORAGE_FALLBACK_KEY && ev.newValue) {
      try {
        dispatch(JSON.parse(ev.newValue));
      } catch {
        // Ignore malformed payloads
      }
      return;
    }
    if (
      ev.key === SHARED_MODE_STORAGE_KEY &&
      (ev.newValue === "LOCAL_ONPREM" || ev.newValue === "CLOUD_API")
    ) {
      dispatch({
        type: "MODE_CHANGED",
        mode: ev.newValue,
        source: "chat",
        eventId: `storage_mode_${ev.newValue}_${Date.now()}`,
        timestamp: Date.now(),
      });
    }
  };

  if (typeof window !== "undefined") {
    window.addEventListener("storage", handleStorage);
  }

  return () => {
    if (channel) {
      try {
        channel.close();
      } catch {
        // Ignore close errors
      }
    }
    if (typeof window !== "undefined") {
      window.removeEventListener("storage", handleStorage);
    }
  };
}
