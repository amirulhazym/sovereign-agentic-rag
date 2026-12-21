import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ChatApp } from "@/components/ChatApp";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function sseResponse(frames: Array<{ event: string; data: unknown }>): Response {
  const payload = frames
    .map((f) => `event: ${f.event}\ndata: ${JSON.stringify(f.data)}\n\n`)
    .join("");
  return new Response(payload, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

describe("Agentic RAG v3.2.2 UX, Permissions, Abuse-429 & Compatibility", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("hides upload controls and Studio inspect link in read-only public demo mode", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/v1/capabilities")) {
        return jsonResponse({
          app_version: "3.2.2",
          public_demo_mode: true,
          public_demo_readonly_kb: true,
          can_upload_documents: false,
          can_manage_kb: false,
          studio_requires_auth: true,
          studio_authorized: false,
          server_local_configured: false,
          server_cloud_configured: true,
          default_inference_mode: "CLOUD_API",
          supported_languages: ["en", "ms", "mixed"],
          byok_allowed_hosts_enforced: true,
          accessible_collections: [],
        });
      }
      if (url.endsWith("/api/v1/providers/presets")) {
        return jsonResponse({
          default_inference_mode: "CLOUD_API",
          server_cloud_provider: "openai_compatible",
          server_cloud_configured: true,
          server_local_configured: false,
          presets: [],
        });
      }
      if (url.endsWith("/api/v1/providers/quota")) {
        return jsonResponse({
          enabled: true,
          hourly_limit: 10,
          daily_limit: 25,
          hourly_used: 0,
          daily_used: 0,
          hourly_remaining: 10,
          daily_remaining: 25,
          bypassed_byok: false,
          retry_after_seconds: 0,
        });
      }
      if (url.endsWith("/api/v1/collections")) {
        return jsonResponse([]);
      }
      if (url.includes("/api/v1/sessions")) {
        return jsonResponse([]);
      }
      return jsonResponse({});
    });

    render(<ChatApp />);

    await waitFor(() => {
      expect(
        screen.getByText(/read-only demo workspace yet/i),
      ).toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: "Upload documents" })).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Load sample HR & IT collections/i }),
    ).not.toBeInTheDocument();
  });

  it("R049 vs R048: omits BYOK recovery on ABUSE_RATE_LIMIT_EXCEEDED and omits fake steps on simple replies", async () => {
    const user = userEvent.setup();
    let chatCall = 0;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/v1/capabilities")) {
        return jsonResponse({
          app_version: "3.2.2",
          public_demo_mode: true,
          public_demo_readonly_kb: true,
          can_upload_documents: false,
          can_manage_kb: false,
          studio_requires_auth: true,
          studio_authorized: false,
          server_local_configured: false,
          server_cloud_configured: true,
          default_inference_mode: "CLOUD_API",
          supported_languages: ["en", "ms", "mixed"],
          byok_allowed_hosts_enforced: true,
          accessible_collections: [
            { id: "it_infra_sops", name: "IT Infrastructure SOPs", document_count: 2 },
          ],
        });
      }
      if (url.endsWith("/api/v1/providers/presets")) {
        return jsonResponse({
          default_inference_mode: "CLOUD_API",
          server_cloud_provider: "openai_compatible",
          server_cloud_configured: true,
          server_local_configured: false,
          presets: [],
        });
      }
      if (url.endsWith("/api/v1/providers/quota")) {
        return jsonResponse({
          enabled: true,
          hourly_limit: 10,
          daily_limit: 25,
          hourly_used: 0,
          daily_used: 0,
          hourly_remaining: 10,
          daily_remaining: 25,
          bypassed_byok: false,
          retry_after_seconds: 0,
        });
      }
      if (url.endsWith("/api/v1/collections")) {
        return jsonResponse([
          {
            id: "it_infra_sops",
            name: "IT Infrastructure SOPs",
            description: "SOPs",
            is_seeded: true,
            document_count: 2,
            created_at: "2026-12-20T00:00:00Z",
          },
        ]);
      }
      if (url.includes("/api/v1/sessions")) {
        return jsonResponse([]);
      }
      if (url.endsWith("/api/v1/chat/stream")) {
        chatCall += 1;
        if (chatCall === 1) {
          return sseResponse([
            {
              event: "token",
              data: { delta: "I am Rara, your Agentic RAG, a bilingual enterprise document assistant." },
            },
            { event: "citations", data: { sources: [], citation_mode: "none" } },
            {
              event: "done",
              data: {
                message_id: "msg_1",
                session_id: "sess_1",
                mode: "CLOUD_API",
                rag_mode: "fast",
                retries_used: 0,
                cache_hit_tokens: 0,
                total_latency_ms: 1,
                refusal_triggered: false,
                intent_route: "direct",
                conversation_action: "identity",
                detected_language: "en",
                searched_collections: [],
                searched_collection_names: [],
                citation_mode: "none",
              },
            },
          ]);
        }
        return jsonResponse(
          {
            error: {
              code: "ABUSE_RATE_LIMIT_EXCEEDED",
              message: "Too many requests from this IP (60 requests/hour platform abuse limit).",
              detail: { retry_after_seconds: 120, byok_bypassable: false },
              request_id: "req_abuse",
            },
          },
          429,
        );
      }
      return jsonResponse({});
    });

    render(<ChatApp />);
    const input = await screen.findByLabelText("Ask a question");

    // Turn 1: Simple identity reply -> no fake Steps pill or Inspect in Studio link
    await user.type(input, "Who are you?");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => {
      expect(screen.getByText(/I am Rara, your Agentic RAG/i)).toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: /Steps/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/Inspect in Studio/i)).not.toBeInTheDocument();

    // Turn 2: Abuse 429 -> shows error code ABUSE_RATE_LIMIT_EXCEEDED and NO BYOK button
    await user.type(input, "Hi");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => {
      expect(screen.getByText("ABUSE_RATE_LIMIT_EXCEEDED")).toBeInTheDocument();
    });
    expect(
      screen.queryByRole("button", { name: /Use your own API key \(BYOK\)/i }),
    ).not.toBeInTheDocument();
  });

  it("R051: degrades safely when older backend returns 404 on /api/v1/capabilities", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/v1/capabilities")) {
        return jsonResponse({ error: { code: "HTTP_404", message: "Not Found" } }, 404);
      }
      if (url.endsWith("/api/v1/providers/presets")) {
        return jsonResponse({
          default_inference_mode: "CLOUD_API",
          server_cloud_provider: "openai_compatible",
          server_cloud_configured: true,
          presets: [],
        });
      }
      if (url.endsWith("/api/v1/providers/quota")) {
        return jsonResponse({
          enabled: true,
          hourly_limit: 10,
          daily_limit: 25,
          hourly_used: 0,
          daily_used: 0,
          hourly_remaining: 10,
          daily_remaining: 25,
          bypassed_byok: false,
          retry_after_seconds: 0,
        });
      }
      if (url.endsWith("/api/v1/collections")) {
        return jsonResponse([
          {
            id: "it_infra_sops",
            name: "IT Infrastructure SOPs",
            description: "SOPs",
            is_seeded: true,
            document_count: 2,
            created_at: "2026-12-20T00:00:00Z",
          },
        ]);
      }
      if (url.includes("/api/v1/sessions")) {
        return jsonResponse([]);
      }
      return jsonResponse({});
    });

    render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByLabelText("Ask a question")).toBeInTheDocument();
    });
    // Safe fallback keeps upload control available against older un-migrated local backends
    expect(screen.getByRole("button", { name: "Upload documents" })).toBeInTheDocument();
  });
});
