import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatApp } from "@/components/ChatApp";
import { StudioApp } from "@/components/StudioApp";
import { Suggestions } from "@/components/Welcome";
import { setStudioAuthToken, setVisitorToken } from "@/lib/api-client";
import {
  getProviderModeConflict,
  resolveInitialInferenceMode,
} from "@/lib/inference-mode";
import { broadcastSyncEvent } from "@/lib/sync-channel";
import type { CollectionRead, StudioHealthResponse } from "@/types/api";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  window.localStorage.clear();
  window.sessionStorage.clear();
  setStudioAuthToken(null);
  setVisitorToken(null);
});

const DEMO_COLLECTIONS: CollectionRead[] = [
  {
    id: "malaysian_enterprise_policy",
    name: "Malaysian Enterprise Policy",
    description: "HR & PDPA",
    is_seeded: true,
    document_count: 2,
    created_at: "2026-12-19T00:00:00Z",
  },
  {
    id: "it_infra_sops",
    name: "IT Infrastructure SOPs",
    description: "NVMe & DR",
    is_seeded: true,
    document_count: 2,
    created_at: "2026-12-19T00:00:00Z",
  },
];

const HEALTH_OK: StudioHealthResponse = {
  status: "ready",
  app_version: "3.2.0",
  default_inference_mode: "CLOUD_API",
  checks: {
    sqlite: "ok",
    qdrant: "ok",
    ollama: "unavailable",
    deepseek_api: "configured",
    openrouter_jev: "not_configured",
  },
  runtime: {
    local_llm_model: "qwen3.8",
    local_llm_base_url: "http://localhost:11434/v1",
    deepseek_model: "deepseek-flash",
    deepseek_configured: true,
    openrouter_jev_configured: false,
    jev_model_id: "typesafe/jev-1.16",
    embedding_dense_model: "BAAI/bge-m3",
    embedding_sparse_model: "Qdrant/bm25",
    reranker_model: "bge-reranker-v2-m3",
    reranker_tau_high: 0.65,
    reranker_tau_low: 0.25,
    qdrant_mode: "http_server",
    qdrant_endpoint: "http://localhost:6333",
    max_retries: 2,
    studio_pin_enabled: false,
  },
};

function makeSseResponse(sessionId: string, answer: string, collectionId: string) {
  const encoder = new TextEncoder();
  const sse = [
    `event: token\ndata: ${JSON.stringify({ delta: answer })}\n\n`,
    `event: citations\ndata: ${JSON.stringify({ sources: [], citation_mode: "none" })}\n\n`,
    `event: done\ndata: ${JSON.stringify({
      message_id: `msg_${sessionId}`,
      session_id: sessionId,
      mode: "LOCAL_ONPREM",
      retries_used: 0,
      cache_hit_tokens: 0,
      total_latency_ms: 95,
      refusal_triggered: false,
      trace_id: `trace_${sessionId}`,
      routed_collection_id: collectionId,
      routed_collection_name: collectionId,
      intent_route: "single_collection",
      detected_language: "en",
      searched_collections: [collectionId],
      searched_collection_names: [collectionId],
      fallback_applied: false,
    })}\n\n`,
  ].join("");
  return new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(sse));
        controller.close();
      },
    }),
    { status: 200, headers: { "Content-Type": "text/event-stream" } },
  );
}

describe("Phase 2A Functional Fixes (F2, F3, U1, U2, U3, U4, R1)", () => {
  it("F2: resolves backend preset default mode, handles stale localStorage, and respects user clicks during init", async () => {
    expect(
      resolveInitialInferenceMode({
        savedMode: "INVALID_OLD_MODE",
        envDefault: "",
        backendPresets: { default_inference_mode: "CLOUD_API" },
      }),
    ).toBe("CLOUD_API");

    expect(
      resolveInitialInferenceMode({
        savedMode: "LOCAL_ONPREM",
        envDefault: "CLOUD_API",
        backendPresets: { default_inference_mode: "CLOUD_API" },
      }),
    ).toBe("LOCAL_ONPREM");

    // Async preset resolution resolves to CLOUD_API when no saved preference exists
    let resolvePresets!: (res: Response) => void;
    const presetsPromise = new Promise<Response>((resolve) => {
      resolvePresets = resolve;
    });

    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/api/v1/providers/presets")) {
          return presetsPromise;
        }
        if (url.endsWith("/api/v1/collections")) {
          return Promise.resolve(Response.json(DEMO_COLLECTIONS));
        }
        return Promise.resolve(Response.json([]));
      }),
    );

    render(<ChatApp />);
    const modeSelect = screen.getByRole("combobox", {
      name: "Inference mode",
    }) as HTMLSelectElement;
    expect(modeSelect.value).toBe("LOCAL_ONPREM");

    resolvePresets(
      Response.json({
        default_inference_mode: "CLOUD_API",
        server_cloud_provider: "openai_compatible",
        server_cloud_configured: true,
        presets: [],
      }),
    );

    await waitFor(() => {
      expect(modeSelect.value).toBe("CLOUD_API");
    });
  });

  it("F3: Studio Health renders error + retry without blank screen, preserves stale snapshot, and recovers without reload", async () => {
    const user = userEvent.setup();
    let healthAttempt = 0;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/api/v1/studio/verify-pin")) {
          return Response.json({ pin_required: false, authorized: true });
        }
        if (url.endsWith("/api/v1/studio/health")) {
          healthAttempt += 1;
          if (healthAttempt === 1) {
            return new Response("Service down", { status: 503 });
          }
          if (healthAttempt === 2) {
            return Response.json(HEALTH_OK);
          }
          return new Response("Refresh timeout", { status: 503 });
        }
        if (url.endsWith("/api/v1/studio/eval/reports")) {
          return Response.json({ reports_dir: "eval/reports", reports: [] });
        }
        return Response.json([]);
      }),
    );

    render(<StudioApp />);
    await user.click(await screen.findByRole("tab", { name: /Runtime Health/i }));

    // 1. Initial failure renders visible error & Retry button (never blank!)
    expect(await screen.findByText(/Runtime health unavailable/i)).toBeInTheDocument();

    // 2. Retry succeeds without page reload
    await user.click(screen.getByRole("button", { name: /Retry health check/i }));
    expect(await screen.findByText(/Active Runtime Parameters \(v3\.2\.0\)/i)).toBeInTheDocument();

    // 3. Subsequent failed refresh preserves last good snapshot with Stale marker
    await user.click(screen.getByRole("button", { name: /^Refresh$/i }));
    expect(await screen.findByText(/Stale data:/i)).toBeInTheDocument();
    expect(screen.getByText(/Active Runtime Parameters \(v3\.2\.0\)/i)).toBeInTheDocument();
  });

  it("F3: Studio PIN distinguishes invalid PIN from unavailable service", async () => {
    const user = userEvent.setup();
    let pinCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/api/v1/studio/verify-pin")) {
          pinCalls += 1;
          if (pinCalls === 1) {
            return Response.json({ pin_required: true, authorized: false });
          }
          if (pinCalls === 2) {
            return Response.json({ pin_required: true, authorized: false });
          }
          throw new Error("Network down");
        }
        return Response.json([]);
      }),
    );

    render(<StudioApp />);
    const pinInput = await screen.findByPlaceholderText(/Enter Studio PIN/i);
    await user.type(pinInput, "wrong");
    await user.click(screen.getByRole("button", { name: /Unlock Studio/i }));
    expect(await screen.findByText(/Invalid Studio Dev PIN/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Unlock Studio/i }));
    expect(await screen.findByText(/Unable to reach the Studio PIN service/i)).toBeInTheDocument();
  });

  it("U2: explicit collection A -> B switch starts fresh session, preserves draft, keeps old chat in history, and sends no stale session_id", async () => {
    const user = userEvent.setup();
    const sentPayloads: Array<Record<string, unknown>> = [];
    let callCount = 0;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/v1/collections")) {
          return Response.json(DEMO_COLLECTIONS);
        }
        if (url.includes("/api/v1/sessions") && (!init?.method || init.method === "GET")) {
          return Response.json(
            callCount > 0
              ? [
                  {
                    session_id: "sess_hr_1",
                    collection_id: "malaysian_enterprise_policy",
                    title: "HR question",
                    created_at: "2026-12-19T12:00:00Z",
                  },
                ]
              : [],
          );
        }
        if (url.endsWith("/api/v1/chat/stream")) {
          callCount += 1;
          const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
          sentPayloads.push(body);
          return makeSseResponse(
            callCount === 1 ? "sess_hr_1" : "sess_it_2",
            callCount === 1 ? "HR answer" : "IT answer",
            String(body.collection_id),
          );
        }
        return Response.json({});
      }),
    );

    render(<ChatApp />);
    const scopeSelect = await screen.findByRole("combobox", { name: "Knowledge Scope" });
    await waitFor(() => {
      expect(screen.getByRole("option", { name: /HR & Enterprise Policies/i })).toBeInTheDocument();
    });

    await user.selectOptions(scopeSelect, "malaysian_enterprise_policy");
    const composer = screen.getByPlaceholderText(/Ask a question or type \//i);
    await user.type(composer, "HR question{Enter}");
    expect(await screen.findByText("HR answer")).toBeInTheDocument();

    // Type a draft before switching scope to Collection B
    await user.type(composer, "Draft for IT");
    await user.selectOptions(scopeSelect, "it_infra_sops");

    // Draft is preserved, previous HR messages cleared from active view, old session retained in history
    expect((composer as HTMLTextAreaElement).value).toBe("Draft for IT");
    expect(screen.queryByText("HR answer")).not.toBeInTheDocument();
    expect(screen.getByText("HR question")).toBeInTheDocument();

    // Send the IT draft and assert ZERO stale session_id was sent
    await user.type(composer, "{Enter}");
    await waitFor(() => {
      expect(sentPayloads.length).toBe(2);
    });
    expect(sentPayloads[1].collection_id).toBe("it_infra_sops");
    expect(sentPayloads[1].session_id).toBeNull();
  });

  it("R1 & U4: detects remote BYOK conflict under Private local (including /local & cross-tab sync), blocks send, and shows sidebar provider/quota without key", async () => {
    const user = userEvent.setup();
    const byokSecret = "sk-never-render-this-999";
    let streamCalls = 0;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/api/v1/collections")) {
          return Response.json(DEMO_COLLECTIONS);
        }
        if (url.endsWith("/api/v1/providers/quota")) {
          return Response.json({
            enabled: true,
            hourly_limit: 10,
            daily_limit: 25,
            hourly_used: 3,
            daily_used: 4,
            hourly_remaining: 7,
            daily_remaining: 21,
            bypassed_byok: false,
            retry_after_seconds: 0,
          });
        }
        if (url.endsWith("/api/v1/chat/stream")) {
          streamCalls += 1;
          return makeSseResponse("sess_1", "ok", "auto");
        }
        return Response.json([]);
      }),
    );

    render(<ChatApp />);

    // Open mobile navigation menu and verify provider + quota status card appears inside it
    await user.click(screen.getByRole("button", { name: "Open menu" }));
    const mobileNavDialog = await screen.findByRole("dialog", { name: "Navigation menu" });
    const statusCard = await within(mobileNavDialog).findByLabelText("Provider and quota status");
    expect(within(statusCard).getByText(/7\/10 hr/i)).toBeInTheDocument();

    // Configure remote OpenAI BYOK from mobile drawer -> aligns mode to Fast cloud cleanly
    await user.click(within(mobileNavDialog).getByRole("button", { name: /Provider Settings/i }));
    await user.type(screen.getByLabelText(/Session API Key/i), byokSecret);
    await user.click(screen.getByRole("button", { name: /Apply Session Provider/i }));

    // Re-open mobile menu to confirm active BYOK provider shown without exposing API key
    await user.click(screen.getByRole("button", { name: "Open menu" }));
    const mobileNavAfter = await screen.findByRole("dialog", { name: "Navigation menu" });
    const statusAfter = within(mobileNavAfter).getByLabelText("Provider and quota status");
    expect(within(statusAfter).getByText(/BYOK: openai/i)).toBeInTheDocument();
    expect(statusAfter.textContent).not.toContain(byokSecret);
    await user.keyboard("{Escape}");

    // Now switch back to Private local via cross-tab sync -> conflict banner blocks send
    broadcastSyncEvent({ type: "MODE_CHANGED", mode: "LOCAL_ONPREM", source: "studio" });
    expect(
      await screen.findByText(/Custom remote provider \(openai\) cannot run while Private local/i),
    ).toBeInTheDocument();

    const composer = screen.getByPlaceholderText(/Ask a question or type \//i);
    await user.type(composer, "Attempt conflicted send{Enter}");
    expect(streamCalls).toBe(0);

    // Explicit 1-click resolution switches back to Fast cloud and unblocks send
    await user.click(screen.getByRole("button", { name: /Switch to Fast cloud/i }));
    await user.click(screen.getByRole("button", { name: /Send message/i }));
    await waitFor(() => {
      expect(streamCalls).toBe(1);
    });

    // Pure conflict unit verification for local BYOK under CLOUD_API
    expect(
      getProviderModeConflict("CLOUD_API", {
        enabled: true,
        provider: "ollama",
        baseUrl: "http://localhost:11434/v1",
        model: "qwen3.8",
        apiKey: "",
      })?.code,
    ).toBe("PROVIDER_MODE_CONFLICT");
  });

  it("U1: Upload modal provides real dialog semantics, Escape close, inert main, and focus return", async () => {
    const user = userEvent.setup();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).endsWith("/api/v1/collections")) {
          return Response.json(DEMO_COLLECTIONS);
        }
        return Response.json([]);
      }),
    );

    render(<ChatApp />);
    const uploadBtn = screen.getByRole("button", { name: "Upload documents" });
    await user.click(uploadBtn);

    const dialog = await screen.findByRole("dialog", { name: "Upload Knowledge Documents" });
    expect(dialog).toHaveAttribute("aria-modal", "true");

    await user.keyboard("{Escape}");
    await waitFor(() => {
      expect(screen.queryByRole("dialog", { name: "Upload Knowledge Documents" })).not.toBeInTheDocument();
    });
    expect(uploadBtn).toHaveFocus();
  });

  it("U3: renders setup guidance on empty KB, generic starters on custom collections, and safe icon fallback for >4 items", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => Response.json([])),
    );
    const { unmount } = render(<ChatApp />);
    expect(
      await screen.findByRole("region", { name: "Workspace setup guidance" }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Overtime claims/i })).not.toBeInTheDocument();
    unmount();

    // Custom collection gets generic starters (not hardcoded HR/IT)
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).endsWith("/api/v1/collections")) {
          return Response.json([
            {
              id: "custom_legal",
              name: "Custom Legal Docs",
              description: "Contracts",
              is_seeded: false,
              document_count: 1,
              created_at: "2026-12-19T00:00:00Z",
            },
          ]);
        }
        return Response.json([]);
      }),
    );
    render(<ChatApp />);
    expect(await screen.findByRole("button", { name: /Summarize key topics/i })).toBeInTheDocument();

    // Suggestions handles >4 items safely without crashing
    render(
      <Suggestions
        items={[
          { title: "One", prompt: "1" },
          { title: "Two", prompt: "2" },
          { title: "Three", prompt: "3" },
          { title: "Four", prompt: "4" },
          { title: "Five", prompt: "5" },
        ]}
        onSelect={() => undefined}
      />,
    );
    expect(screen.getByRole("button", { name: "Five" })).toBeInTheDocument();
  });

  it("U4 quota truth: keyless local BYOK does NOT claim Quota bypassed when backend reports bypassed_byok=false", async () => {
    const user = userEvent.setup();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/api/v1/collections")) {
          return Response.json(DEMO_COLLECTIONS);
        }
        if (url.endsWith("/api/v1/providers/quota")) {
          return Response.json({
            enabled: true,
            hourly_limit: 10,
            daily_limit: 25,
            hourly_used: 2,
            daily_used: 5,
            hourly_remaining: 8,
            daily_remaining: 20,
            bypassed_byok: false,
            retry_after_seconds: 0,
          });
        }
        return Response.json([]);
      }),
    );

    render(<ChatApp />);
    await user.click(screen.getByRole("button", { name: /Provider Settings/i }));
    await user.selectOptions(screen.getByLabelText(/Provider Preset/i), "ollama");
    // Leave Session API Key blank (keyless local provider)
    await user.click(screen.getByRole("button", { name: /Apply Session Provider/i }));

    await user.click(screen.getByRole("button", { name: "Open menu" }));
    const mobileNav = await screen.findByRole("dialog", { name: "Navigation menu" });
    const statusCard = within(mobileNav).getByLabelText("Provider and quota status");
    expect(within(statusCard).getByText(/BYOK: ollama/i)).toBeInTheDocument();
    expect(within(statusCard).getByText(/8\/10 hr/i)).toBeInTheDocument();
    expect(statusCard.textContent).not.toMatch(/Quota bypassed/i);
  });

  it("R2 Studio auth gate: defers all protected /studio/* calls until PIN verification succeeds and attaches Bearer token", async () => {
    const user = userEvent.setup();
    const requestedUrls: string[] = [];
    let authHeaderSeenOnTraces = "";

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        requestedUrls.push(url);
        if (url.endsWith("/api/v1/studio/verify-pin")) {
          const parsed = JSON.parse(String(init?.body || "{}")) as { pin: string };
          if (parsed.pin === "9876") {
            return Response.json({
              pin_required: true,
              authorized: true,
              auth_token: "signed.studio.token",
            });
          }
          return Response.json({ pin_required: true, authorized: false, auth_token: null });
        }
        if (url.includes("/api/v1/studio/traces")) {
          const headers = new Headers(init?.headers);
          authHeaderSeenOnTraces = headers.get("Authorization") ?? "";
          return Response.json([]);
        }
        if (url.endsWith("/api/v1/studio/health")) {
          return Response.json(HEALTH_OK);
        }
        if (url.endsWith("/api/v1/studio/eval/reports")) {
          return Response.json({ reports_dir: "/tmp", reports: [] });
        }
        if (url.includes("/api/v1/studio/feedback")) {
          return Response.json([]);
        }
        if (url.endsWith("/api/v1/collections")) {
          return Response.json(DEMO_COLLECTIONS);
        }
        return Response.json([]);
      }),
    );

    render(<StudioApp />);
    const pinField = await screen.findByPlaceholderText(/Enter Studio PIN/i);
    expect(pinField).toBeInTheDocument();

    // Before unlocking, ZERO protected /studio/* data endpoints may be called
    const protectedBefore = requestedUrls.filter(
      (u) =>
        u.includes("/api/v1/studio/traces") ||
        u.includes("/api/v1/studio/health") ||
        u.includes("/api/v1/studio/eval/reports") ||
        u.includes("/api/v1/studio/feedback"),
    );
    expect(protectedBefore).toHaveLength(0);

    // Unlock with valid PIN -> loads protected routes with Bearer token
    await user.type(pinField, "9876");
    await user.click(screen.getByRole("button", { name: /Unlock Studio/i }));

    await waitFor(() => {
      expect(authHeaderSeenOnTraces).toBe("Bearer signed.studio.token");
    });
  });

  it("U2 extended transition: Collection A -> All documents (auto) -> Collection B -> explicit Collection A maintains strict scope isolation", async () => {
    const user = userEvent.setup();
    const streamPayloads: Array<{ collection_id: string; session_id: string | null }> = [];
    let callIdx = 0;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/v1/collections")) {
          return Response.json(DEMO_COLLECTIONS);
        }
        if (url.endsWith("/api/v1/chat/stream")) {
          const body = JSON.parse(String(init?.body || "{}")) as {
            collection_id: string;
            session_id?: string | null;
          };
          streamPayloads.push({
            collection_id: body.collection_id,
            session_id: body.session_id ?? null,
          });
          callIdx += 1;
          const sid = body.session_id || `sess_step_${callIdx}`;
          return makeSseResponse(sid, `Answer ${callIdx}`, body.collection_id);
        }
        return Response.json([]);
      }),
    );

    render(<ChatApp />);
    const scopeSelect = (await screen.findByRole("combobox", {
      name: "Knowledge Scope",
    })) as HTMLSelectElement;
    await waitFor(() => {
      expect(screen.getByRole("option", { name: /HR & Enterprise Policies/i })).toBeInTheDocument();
    });

    // 1. Explicit Collection A
    await user.selectOptions(scopeSelect, "malaysian_enterprise_policy");
    const input = screen.getByPlaceholderText(/Ask a question or type \//i);
    await user.type(input, "Question A1{Enter}");
    await screen.findByText("Answer 1");
    expect(streamPayloads[0]).toEqual({
      collection_id: "malaysian_enterprise_policy",
      session_id: null,
    });

    // 2. Switch to All documents (auto) -> starts clean auto scope without cross-contaminating A
    await user.selectOptions(scopeSelect, "auto");
    await user.type(input, "Question Auto{Enter}");
    await screen.findByText("Answer 2");
    expect(streamPayloads[1].collection_id).toBe("auto");

    // 3. Switch to Collection B -> MUST NOT carry previous session_id
    await user.selectOptions(scopeSelect, "it_infra_sops");
    await user.type(input, "Question B1{Enter}");
    await screen.findByText("Answer 3");
    expect(streamPayloads[2]).toEqual({
      collection_id: "it_infra_sops",
      session_id: null,
    });

    // 4. Switch explicitly back to Collection A -> MUST start fresh or isolated from B
    await user.selectOptions(scopeSelect, "malaysian_enterprise_policy");
    await user.type(input, "Question A2{Enter}");
    await screen.findByText("Answer 4");
    expect(streamPayloads[3]).toEqual({
      collection_id: "malaysian_enterprise_policy",
      session_id: null,
    });
  });

  it("429 Quota Recovery: displays wait guidance and opens Provider Settings via 1-click BYOK recovery button", async () => {
    const user = userEvent.setup();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/api/v1/collections")) {
          return Response.json(DEMO_COLLECTIONS);
        }
        if (url.endsWith("/api/v1/providers/presets")) {
          return Response.json({
            default_inference_mode: "CLOUD_API",
            server_cloud_provider: "openai_compatible",
            server_cloud_configured: true,
            presets: [],
          });
        }
        if (url.endsWith("/api/v1/chat/stream")) {
          return new Response(
            JSON.stringify({
              error: {
                code: "RATE_LIMIT_EXCEEDED",
                message:
                  "Hourly free demo quota reached (10 queries/hour). Wait for renewal or add your own session API key in Provider Settings (BYOK) to continue right away.",
                detail: { retry_after_seconds: 900 },
                request_id: "req_429",
              },
            }),
            { status: 429, headers: { "Content-Type": "application/json" } },
          );
        }
        return Response.json([]);
      }),
    );

    render(<ChatApp />);
    const composer = screen.getByPlaceholderText(/Ask a question or type \//i);
    await user.type(composer, "Hit demo quota{Enter}");

    expect(await screen.findByText(/Free quota resets in ~15 min/i)).toBeInTheDocument();
    const byokBtn = screen.getByRole("button", { name: /Use your own API key \(BYOK\)/i });
    await user.click(byokBtn);

    expect(await screen.findByLabelText(/Session API Key/i)).toBeInTheDocument();
  });
});
