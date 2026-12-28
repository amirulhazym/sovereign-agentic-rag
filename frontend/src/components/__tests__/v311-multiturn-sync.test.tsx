import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ChatApp } from "@/components/ChatApp";
import { StudioApp } from "@/components/StudioApp";
import { SHARED_MODE_STORAGE_KEY, SYNC_CHANNEL_NAME } from "@/lib/sync-channel";
import type { CollectionRead, ExecutionTraceRead } from "@/types/api";

/** Deterministic in-memory BroadcastChannel bus simulating two open browser tabs. */
class MockBroadcastChannel {
  static channels = new Map<string, Set<MockBroadcastChannel>>();

  readonly name: string;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  private listeners = new Set<(ev: MessageEvent) => void>();

  constructor(name: string) {
    this.name = name;
    let group = MockBroadcastChannel.channels.get(name);
    if (!group) {
      group = new Set();
      MockBroadcastChannel.channels.set(name, group);
    }
    group.add(this);
  }

  postMessage(data: unknown): void {
    const peers = MockBroadcastChannel.channels.get(this.name);
    if (!peers) return;
    for (const peer of peers) {
      if (peer === this) continue;
      const evt = { data } as MessageEvent;
      peer.onmessage?.(evt);
      for (const fn of peer.listeners) {
        fn(evt);
      }
    }
  }

  addEventListener(type: string, listener: (ev: MessageEvent) => void): void {
    if (type === "message") {
      this.listeners.add(listener);
    }
  }

  removeEventListener(type: string, listener: (ev: MessageEvent) => void): void {
    if (type === "message") {
      this.listeners.delete(listener);
    }
  }

  close(): void {
    MockBroadcastChannel.channels.get(this.name)?.delete(this);
    this.listeners.clear();
  }

  static reset(): void {
    MockBroadcastChannel.channels.clear();
  }
}

const COLLECTIONS: CollectionRead[] = [
  {
    id: "malaysian_enterprise_policy",
    name: "Malaysian Enterprise Policy",
    description: "HR overtime & PDPA compliance",
    is_seeded: true,
    document_count: 2,
    created_at: "2026-12-09T00:00:00Z",
  },
  {
    id: "it_infra_sops",
    name: "IT Infrastructure SOPs",
    description: "NVMe & DR runbooks",
    is_seeded: true,
    document_count: 2,
    created_at: "2026-12-09T00:00:00Z",
  },
];

function makeSseResponse(body: string): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      if (body) {
        controller.enqueue(encoder.encode(body));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

beforeEach(() => {
  MockBroadcastChannel.reset();
  vi.stubGlobal("BroadcastChannel", MockBroadcastChannel);
  window.localStorage.clear();
  window.history.replaceState({}, "", "/");
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  MockBroadcastChannel.reset();
  window.localStorage.clear();
});

describe("v3.1.1 Frontend Error Harness, Collapsible Trace, Bilingual Refusal & Live Sync", () => {
  it("synthesizes recoverable STREAM_INTERRUPTED card on silent dropped stream with Retry & Switch to Cloud", async () => {
    const user = userEvent.setup();
    const streamPayloads: Array<Record<string, unknown>> = [];

    const fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/v1/collections")) {
        return new Response(JSON.stringify(COLLECTIONS), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/v1/sessions")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/chat/stream")) {
        const parsed = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        streamPayloads.push(parsed);
        // 1st attempt: stream drops silently right after QueryRouter (zero tokens, zero done!)
        if (streamPayloads.length === 1) {
          return makeSseResponse(
            'event: node_status\ndata: {"node":"QueryRouter","status":"completed","attempt":0,"latency_ms":2,"detail":"route=single_collection"}\n\n',
          );
        }
        // 2nd attempt (after clicking Switch to Cloud Mode): succeeds cleanly
        return makeSseResponse(
          [
            'event: token\ndata: {"delta":"Tier-1 RPO is **<= 5 minutes** [disaster_recovery_failover_runbook:p1]."}\n\n',
            'event: citations\ndata: {"sources":[{"citation_key":"[disaster_recovery_failover_runbook:p1]","doc_id":"disaster_recovery_failover_runbook","filename":"disaster_recovery_failover_runbook.md","page":1,"score":0.94,"breadcrumb":"DR Runbook > 1.1 SLA Matrix","snippet":"Tier-1 Critical: RPO <= 5 minutes, RTO <= 15 minutes."}],"citation_mode":"inline"}\n\n',
            'event: done\ndata: {"message_id":"msg_ok_1","session_id":"sess_ok_1","mode":"CLOUD_API","retries_used":0,"cache_hit_tokens":1024,"total_latency_ms":900,"refusal_triggered":false,"trace_id":"trace_ok_1","routed_collection_id":"it_infra_sops","routed_collection_name":"IT Infrastructure SOPs","intent_route":"single_collection","detected_language":"en","searched_collections":["it_infra_sops"],"searched_collection_names":["IT Infrastructure SOPs"],"fallback_applied":false}\n\n',
          ].join(""),
        );
      }
      return new Response("{}", { status: 200 });
    });

    vi.stubGlobal("fetch", fetchMock);
    render(<ChatApp />);

    const composer = screen.getByPlaceholderText(/Ask a question or type \//i);
    await user.type(composer, "What are the RPO and RTO targets?{Enter}");

    // Must synthesize visible recoverable alert card — NEVER an orphaned blank turn!
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/stream ended|interrupted/i);
    expect(screen.getByRole("button", { name: /^Retry$/i })).toBeInTheDocument();
    const switchBtn = screen.getByRole("button", { name: /Switch to Cloud Mode/i });
    expect(switchBtn).toBeInTheDocument();

    // Irrelevant Copy button must be hidden on error card
    expect(screen.queryByRole("button", { name: /Copy response/i })).not.toBeInTheDocument();

    // Clicking Switch to Cloud Mode switches inference_mode to CLOUD_API and retries
    await user.click(switchBtn);
    await waitFor(() => {
      expect(streamPayloads.length).toBe(2);
    });
    expect(streamPayloads[1].inference_mode).toBe("CLOUD_API");
    expect(await screen.findByText(/<= 5 minutes/i)).toBeInTheDocument();
  });

  it("renders collapsed 1-line trace pill, expands steps on click, and links to /studio?trace=<id>", async () => {
    const user = userEvent.setup();
    const sseBody = [
      'event: node_status\ndata: {"node":"QueryRouter","status":"completed","attempt":0,"latency_ms":2,"detail":"route=single_collection","metadata":{"route":"single_collection","detected_language":"en","routed_collection_name":"IT Infrastructure SOPs"}}\n\n',
      'event: token\ndata: {"delta":"Tier-1 RPO is **<= 5 minutes** [disaster_recovery_failover_runbook:p1]."}\n\n',
      'event: citations\ndata: {"sources":[{"citation_key":"[disaster_recovery_failover_runbook:p1]","doc_id":"disaster_recovery_failover_runbook","filename":"disaster_recovery_failover_runbook.md","page":1,"score":0.94,"breadcrumb":"DR Runbook > 1.1 SLA Matrix","snippet":"Tier-1 Critical: RPO <= 5 minutes, RTO <= 15 minutes.","content":"| Tier-1 Critical | <= 5 minutes | <= 15 minutes |"}],"citation_mode":"inline"}\n\n',
      'event: done\ndata: {"message_id":"msg_rpo_1","session_id":"sess_rpo_1","mode":"CLOUD_API","retries_used":1,"cache_hit_tokens":1024,"total_latency_ms":1450,"refusal_triggered":false,"trace_id":"trace_rpo_1","routed_collection_id":"it_infra_sops","routed_collection_name":"IT Infrastructure SOPs","intent_route":"single_collection","detected_language":"en","searched_collections":["malaysian_enterprise_policy","it_infra_sops"],"searched_collection_names":["HR & Enterprise Policies","IT Infrastructure SOPs"],"fallback_applied":true,"attempts":[{"attempt":0,"rewritten_queries":["RPO targets"],"collections_searched":["malaysian_enterprise_policy"],"retrieved_count":1,"reranker_candidates":[{"parent_id":"hr_1","doc_id":"hr_policy","filename":"hr_policy.md","page":1,"score":0.11,"used":false}],"grader_decision":"rejected_low_confidence","grader_reason":"Low score","grader_bypassed":true},{"attempt":1,"rewritten_queries":["RPO targets"],"collections_searched":["it_infra_sops"],"retrieved_count":2,"reranker_candidates":[{"parent_id":"dr_1","doc_id":"disaster_recovery_failover_runbook","filename":"disaster_recovery_failover_runbook.md","page":1,"score":0.94,"used":true}],"grader_decision":"approved_fast_gate","grader_reason":"High confidence","grader_bypassed":true}]}\n\n',
    ].join("");

    const fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/v1/collections")) {
        return new Response(JSON.stringify(COLLECTIONS), { status: 200 });
      }
      if (url.includes("/api/v1/sessions")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/v1/chat/stream")) {
        return makeSseResponse(sseBody);
      }
      return new Response("{}", { status: 200 });
    });

    vi.stubGlobal("fetch", fetchMock);
    render(<ChatApp />);

    const composer = screen.getByPlaceholderText(/Ask a question or type \//i);
    await user.type(composer, "What are the RPO targets?{Enter}");

    // Collapsed 1-line trace summary visible by default with fallback info
    expect(await screen.findByText(/Checked 2 collections · Fallback applied/i)).toBeInTheDocument();

    // 1-click deep-link to /studio?trace=trace_rpo_1
    const studioLink = screen.getByRole("link", { name: /Inspect in Studio/i });
    expect(studioLink).toHaveAttribute("href", "/studio?trace=trace_rpo_1");

    // Collapsed by default -> clicking Steps expands compact trace details
    const stepsBtn = screen.getByRole("button", { name: /Steps/i });
    expect(stepsBtn).toHaveAttribute("aria-expanded", "false");
    await user.click(stepsBtn);
    expect(stepsBtn).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText(/0\.94/)).toBeInTheDocument();
    expect(screen.getByText(/single_collection/i)).toBeInTheDocument();

    // Clicking inline citation pill opens AutoHideEvidenceDrawer
    const citeBtns = screen.getAllByRole("button", { name: /DR Runbook · p\.1/i });
    await user.click(citeBtns[0]);
    expect(screen.getByLabelText("Source Evidence Drawer")).toBeInTheDocument();
  });

  it("aligns bilingual refusal warning box, hides Copy button, and provides recovery actions", async () => {
    const user = userEvent.setup();
    let callNum = 0;

    const fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/v1/collections")) {
        return new Response(JSON.stringify(COLLECTIONS), { status: 200 });
      }
      if (url.includes("/api/v1/sessions")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/v1/chat/stream")) {
        callNum += 1;
        if (callNum === 1) {
          // Turn 1: grounded answer
          return makeSseResponse(
            [
              'event: token\ndata: {"delta":"RPO <= 5 min [disaster_recovery_failover_runbook:p1]."}\n\n',
              'event: citations\ndata: {"sources":[{"citation_key":"[disaster_recovery_failover_runbook:p1]","doc_id":"disaster_recovery_failover_runbook","filename":"disaster_recovery_failover_runbook.md","page":1,"score":0.92,"breadcrumb":"DR","snippet":"RPO <= 5 min"}],"citation_mode":"inline"}\n\n',
              'event: done\ndata: {"message_id":"msg_1","session_id":"sess_b1","mode":"LOCAL_ONPREM","retries_used":0,"cache_hit_tokens":0,"total_latency_ms":500,"refusal_triggered":false,"trace_id":"trace_1","routed_collection_id":"it_infra_sops","routed_collection_name":"IT Infrastructure SOPs","intent_route":"single_collection","detected_language":"en","searched_collections":["it_infra_sops"],"searched_collection_names":["IT Infrastructure SOPs"],"fallback_applied":false}\n\n',
            ].join(""),
          );
        }
        // Turn 2: BM refusal scoped to single collection
        return makeSseResponse(
          [
            'event: node_status\ndata: {"node":"HybridRetriever","status":"completed","attempt":1,"latency_ms":12,"detail":"No matching evidence"}\n\n',
            'event: token\ndata: {"delta":"Maaf, dokumen dalam koleksi IT Infrastructure SOPs tidak mengandungi bukti disahkan yang mencukupi."}\n\n',
            'event: citations\ndata: {"sources":[],"citation_mode":"none"}\n\n',
            'event: done\ndata: {"message_id":"msg_2","session_id":"sess_b1","mode":"LOCAL_ONPREM","retries_used":2,"cache_hit_tokens":0,"total_latency_ms":700,"refusal_triggered":true,"refusal_reason":"no_evidence","trace_id":"trace_2","routed_collection_id":"it_infra_sops","routed_collection_name":"IT Infrastructure SOPs","intent_route":"single_collection","detected_language":"ms","searched_collections":["it_infra_sops"],"searched_collection_names":["IT Infrastructure SOPs"],"fallback_applied":false}\n\n',
          ].join(""),
        );
      }
      return new Response("{}", { status: 200 });
    });

    vi.stubGlobal("fetch", fetchMock);
    render(<ChatApp />);

    // Scope explicitly to IT Infrastructure SOPs
    const scopeSelect = await screen.findByLabelText("Knowledge Scope");
    await waitFor(() => {
      expect(screen.getByRole("option", { name: /IT Infrastructure SOPs/i })).toBeInTheDocument();
    });
    await user.selectOptions(scopeSelect, "it_infra_sops");

    const composer = screen.getByPlaceholderText(/Ask a question or type \//i);
    await user.type(composer, "What is Tier-1 RPO?{Enter}");
    expect(await screen.findByText(/RPO <= 5 min/i)).toBeInTheDocument();

    await user.type(composer, "Apakah nombor telefon peribadi CEO?{Enter}");
    // Localized BM warning box (NOT English!)
    expect(await screen.findByText(/Telah menyemak IT Infrastructure SOPs/i)).toBeInTheDocument();
    expect(
      screen.queryByText(/No verified information was found in your workspace documents/i),
    ).not.toBeInTheDocument();

    // Recovery action buttons appear on refusal card
    expect(screen.getByRole("button", { name: /Search All Collections/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Explain Previous Answer/i })).toBeInTheDocument();

    // Only 1 Copy button exists (for Turn 1 grounded answer), NOT for Turn 2 refusal card!
    expect(screen.getAllByRole("button", { name: /Copy response/i })).toHaveLength(1);
  });

  it("syncs /chat -> /studio live via BroadcastChannel (traces & mode) and honors ?trace= deep-link", async () => {
    const user = userEvent.setup();
    const tracesDb: ExecutionTraceRead[] = [
      {
        trace_id: "trace_deep_42",
        message_id: "msg_42",
        session_id: "sess_42",
        collection_id: "it_infra_sops",
        question: "Existing deep-linked trace question",
        inference_mode: "LOCAL_ONPREM",
        attempts: [
          {
            attempt: 0,
            rewritten_queries: ["Existing deep-linked trace question"],
            collections_searched: ["it_infra_sops"],
            retrieved_count: 1,
            reranker_candidates: [
              {
                parent_id: "dr_p1",
                doc_id: "disaster_recovery_failover_runbook",
                filename: "disaster_recovery_failover_runbook.md",
                page: 1,
                score: 0.9123,
                used: true,
                breadcrumb: "DR > 1.1",
              },
            ],
            grader_decision: "approved_fast_gate",
            grader_reason: "High confidence",
            grader_bypassed: true,
          },
        ],
        rewritten_queries: ["Existing deep-linked trace question"],
        reranker_candidates: [],
        grader_verdict: "approved_fast_gate",
        ttft_ms: 210,
        total_latency_ms: 1100,
        prompt_tokens: 300,
        completion_tokens: 40,
        cache_hit_tokens: 0,
        refusal_triggered: false,
        citation_count: 1,
        intent_route: "single_collection",
        searched_collections: ["it_infra_sops"],
        fallback_applied: false,
        created_at: "2026-12-09T01:00:00Z",
      },
    ];

    window.history.replaceState({}, "", "/studio?trace=trace_deep_42");

    const fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/v1/studio/verify-pin")) {
        return new Response(JSON.stringify({ pin_required: false, authorized: true }), { status: 200 });
      }
      if (url.endsWith("/api/v1/collections")) {
        return new Response(JSON.stringify(COLLECTIONS), { status: 200 });
      }
      if (url.includes("/api/v1/sessions")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.includes("/api/v1/studio/traces/trace_deep_42")) {
        return new Response(JSON.stringify(tracesDb[0]), { status: 200 });
      }
      if (url.includes("/api/v1/studio/traces")) {
        return new Response(JSON.stringify(tracesDb), { status: 200 });
      }
      if (url.endsWith("/api/v1/studio/eval/reports")) {
        return new Response(JSON.stringify({ reports_dir: "eval/reports", reports: [] }), { status: 200 });
      }
      if (url.includes("/api/v1/studio/feedback")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/v1/studio/health")) {
        return new Response(
          JSON.stringify({
            status: "ready",
            app_version: "3.1.1",
            default_inference_mode: "LOCAL_ONPREM",
            checks: { sqlite: "ok", qdrant: "ok", ollama: "ok" },
            runtime: {},
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/chat/stream")) {
        // Persist live trace into mock DB before emitting done!
        tracesDb.unshift({
          trace_id: "trace_live_99",
          message_id: "msg_live_99",
          session_id: "sess_live_99",
          collection_id: "it_infra_sops",
          question: "Live synced question from chat",
          inference_mode: "CLOUD_API",
          attempts: [],
          rewritten_queries: ["Live synced question from chat"],
          reranker_candidates: [],
          grader_verdict: "approved_fast_gate",
          ttft_ms: 150,
          total_latency_ms: 950,
          prompt_tokens: 280,
          completion_tokens: 35,
          cache_hit_tokens: 1024,
          refusal_triggered: false,
          citation_count: 1,
          intent_route: "single_collection",
          searched_collections: ["it_infra_sops"],
          fallback_applied: false,
          created_at: new Date().toISOString(),
        });
        return makeSseResponse(
          [
            'event: token\ndata: {"delta":"Synced answer [disaster_recovery_failover_runbook:p1]."}\n\n',
            'event: citations\ndata: {"sources":[{"citation_key":"[disaster_recovery_failover_runbook:p1]","doc_id":"disaster_recovery_failover_runbook","filename":"disaster_recovery_failover_runbook.md","page":1,"score":0.95,"breadcrumb":"DR","snippet":"SLA"}],"citation_mode":"inline"}\n\n',
            'event: done\ndata: {"message_id":"msg_live_99","session_id":"sess_live_99","mode":"CLOUD_API","retries_used":0,"cache_hit_tokens":1024,"total_latency_ms":950,"refusal_triggered":false,"trace_id":"trace_live_99","routed_collection_id":"it_infra_sops","routed_collection_name":"IT Infrastructure SOPs","intent_route":"single_collection","detected_language":"en","searched_collections":["it_infra_sops"],"searched_collection_names":["IT Infrastructure SOPs"],"fallback_applied":false}\n\n',
          ].join(""),
        );
      }
      return new Response("{}", { status: 200 });
    });

    vi.stubGlobal("fetch", fetchMock);
    expect(SYNC_CHANNEL_NAME).toBe("sovereign_rag_sync");
    expect(SHARED_MODE_STORAGE_KEY).toBe("sovereign_rag_inference_mode");

    // Render BOTH StudioApp and ChatApp side by side!
    render(
      <div>
        <StudioApp />
        <ChatApp />
      </div>,
    );

    // 1. StudioApp subtitle & Live Sync indicator & ?trace= deep-link auto-selection
    expect(
      await screen.findByText(/Live Observability, KB & Eval Console/i),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Live Sync: ON/i })).toBeInTheDocument();
    expect(await screen.findByText(/Persisted Trace: trace_deep_42/i)).toBeInTheDocument();
    expect(screen.getByText("0.9123")).toBeInTheDocument();

    // 2. Switching mode in /chat persists to shared key and syncs /studio live!
    await user.selectOptions(screen.getByRole("combobox", { name: "Inference mode" }), "CLOUD_API");
    expect(window.localStorage.getItem(SHARED_MODE_STORAGE_KEY)).toBe("CLOUD_API");
    await waitFor(() => {
      expect(screen.getByText(/DeepSeek Chat · Prefix Caching On/i)).toBeInTheDocument();
    });

    // 3. Sending a turn in /chat auto-prepends & highlights the new trace in /studio live!
    const composer = screen.getByPlaceholderText(/Ask a question or type \//i);
    await user.type(composer, "Live synced question from chat{Enter}");

    expect(
      await screen.findByText(/Persisted Trace: trace_live_99/i),
    ).toBeInTheDocument();
    expect(screen.getByText("NEW")).toBeInTheDocument();
  });
});
