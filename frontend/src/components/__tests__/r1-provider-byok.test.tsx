import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatApp } from "@/components/ChatApp";
import type { CollectionRead } from "@/types/api";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

const COLLECTIONS: CollectionRead[] = [
  {
    id: "it_infra_sops",
    name: "IT Infrastructure SOPs",
    description: "NVMe & DR runbooks",
    is_seeded: true,
    document_count: 2,
    created_at: "2026-12-19T00:00:00Z",
  },
];

describe("Workstream R1 Frontend: Custom Provider / BYOK Drawer & Demo Quota Badge", () => {
  it("displays hosted demo quota, configures session-only BYOK headers, and never persists key to localStorage", async () => {
    const user = userEvent.setup();
    const capturedStreamHeaders: Record<string, string>[] = [];
    const byokKey = "sk-ant-memory-only-secret-777";

    const fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/v1/collections")) {
        return new Response(JSON.stringify(COLLECTIONS), { status: 200 });
      }
      if (url.includes("/api/v1/sessions")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/v1/providers/presets")) {
        return new Response(
          JSON.stringify({
            default_inference_mode: "LOCAL_ONPREM",
            server_cloud_provider: "openai_compatible",
            server_cloud_configured: true,
            presets: [
              {
                id: "deepseek",
                label: "DeepSeek API",
                provider_type: "openai_compatible",
                default_base_url: "https://api.deepseek.com",
                default_model: "deepseek-flash",
                requires_api_key: true,
                supports_tool_calling: true,
              },
              {
                id: "anthropic",
                label: "Anthropic Claude",
                provider_type: "anthropic",
                default_base_url: "https://api.anthropic.com",
                default_model: "claude-3-5-haiku-latest",
                requires_api_key: true,
                supports_tool_calling: true,
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/providers/quota")) {
        return new Response(
          JSON.stringify({
            enabled: true,
            hourly_limit: 10,
            daily_limit: 25,
            hourly_used: 1,
            daily_used: 2,
            hourly_remaining: 9,
            daily_remaining: 23,
            bypassed_byok: false,
            retry_after_seconds: 0,
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/providers/test")) {
        return new Response(
          JSON.stringify({
            ok: true,
            provider: "anthropic",
            model: "claude-3-5-haiku-latest",
            detail: "Connection verified.",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/chat/stream")) {
        const hdrs = (init?.headers ?? {}) as Record<string, string>;
        capturedStreamHeaders.push(hdrs);
        const encoder = new TextEncoder();
        const sse = [
          'event: token\ndata: {"delta":"BYOK response verified."}\n\n',
          'event: citations\ndata: {"sources":[],"citation_mode":"none"}\n\n',
          'event: done\ndata: {"message_id":"msg_byok_1","session_id":"sess_byok_1","mode":"CLOUD_API","retries_used":0,"cache_hit_tokens":0,"total_latency_ms":210,"refusal_triggered":false,"trace_id":"trace_byok_1","intent_route":"direct","detected_language":"en","searched_collections":[],"searched_collection_names":[],"fallback_applied":false}\n\n',
        ].join("");
        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(encoder.encode(sse));
            controller.close();
          },
        });
        return new Response(stream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }
      return new Response("{}", { status: 200 });
    });

    vi.stubGlobal("fetch", fetchMock);
    render(<ChatApp />);

    // Live free-demo quota badge appears in header
    expect(await screen.findByText(/9\/10 hr/i)).toBeInTheDocument();

    // Open Custom Provider / BYOK drawer
    await user.click(screen.getByRole("button", { name: /Provider Settings/i }));
    expect(await screen.findByText(/Custom Provider & BYOK Settings/i)).toBeInTheDocument();

    // Select Anthropic Claude preset, enter session-only key, test connection, and apply
    await user.selectOptions(screen.getByLabelText(/Provider Preset/i), "anthropic");
    await user.type(screen.getByLabelText(/Session API Key/i), byokKey);
    await user.click(screen.getByRole("button", { name: /Test Connection/i }));
    expect(await screen.findByText(/Connection verified\./i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Apply Session Provider/i }));
    expect(await screen.findByText(/BYOK Active · anthropic/i)).toBeInTheDocument();

    // Send a chat message and verify BYOK headers were attached
    const composer = screen.getByPlaceholderText(/Ask a question or type \//i);
    await user.type(composer, "Hello{Enter}");
    await waitFor(() => {
      expect(capturedStreamHeaders.length).toBe(1);
    });
    expect(capturedStreamHeaders[0]["X-LLM-API-Key"]).toBe(byokKey);
    expect(capturedStreamHeaders[0]["X-LLM-Provider"]).toBe("anthropic");
    expect(capturedStreamHeaders[0]["X-LLM-Model"]).toBe("claude-3-5-haiku-latest");

    // Security check: API key must NEVER be saved in localStorage
    for (let i = 0; i < window.localStorage.length; i += 1) {
      const k = window.localStorage.key(i);
      const val = k ? window.localStorage.getItem(k) ?? "" : "";
      expect(val).not.toContain(byokKey);
    }
  });
});
