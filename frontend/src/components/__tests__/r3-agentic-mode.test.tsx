import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ChatApp } from "@/components/ChatApp";

function makeSseResponse(frames: Array<{ event: string; data: unknown }>): Response {
  const encoder = new TextEncoder();
  const payload = frames
    .map((f) => `event: ${f.event}\ndata: ${JSON.stringify(f.data)}\n\n`)
    .join("");
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(payload));
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

describe("Workstream R3 Frontend: Fast RAG vs Agentic Tools Toggle & Tool-Call Stepper", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("toggles Agentic Tools mode, sends rag_mode='agentic', and renders tool-call steps", async () => {
    const user = userEvent.setup();
    let capturedChatBody: Record<string, unknown> = {};

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/v1/collections")) {
        return new Response(
          JSON.stringify([
            {
              id: "finance_ops",
              name: "Finance Operations",
              description: "Spreadsheets and policies",
              is_seeded: true,
              document_count: 2,
              created_at: "2026-12-19T00:00:00Z",
            },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/sessions")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/providers/quota")) {
        return new Response(
          JSON.stringify({
            enabled: true,
            hourly_limit: 10,
            daily_limit: 25,
            hourly_used: 0,
            daily_used: 0,
            hourly_remaining: 10,
            daily_remaining: 25,
            bypassed_byok: false,
            retry_after_seconds: 0,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/chat/stream")) {
        capturedChatBody = JSON.parse(String(init?.body ?? "{}"));
        return makeSseResponse([
          {
            event: "node_status",
            data: {
              node: "AgentPlanner",
              status: "completed",
              attempt: 0,
              latency_ms: 4,
              detail: "Agentic Tools Mode active",
              metadata: { rag_mode: "agentic" },
            },
          },
          {
            event: "node_status",
            data: {
              node: "Tool:query_tabular_data",
              status: "completed",
              attempt: 1,
              latency_ms: 19,
              detail: "Executed query_tabular_data (19ms)",
              metadata: {
                tool_name: "query_tabular_data",
                arguments: { metric: "sum", column: "budget_myr" },
              },
            },
          },
          {
            event: "token",
            data: { delta: "Total North budget is MYR 27,000 [doc_budget:p1]." },
          },
          {
            event: "citations",
            data: {
              citation_mode: "inline",
              sources: [
                {
                  citation_key: "[doc_budget:p1]",
                  doc_id: "doc_budget",
                  filename: "budget_2026.csv",
                  page: 1,
                  score: 0.96,
                  breadcrumb: "budget_2026.csv > Table: budget_2026",
                  snippet: "value=27000",
                },
              ],
            },
          },
          {
            event: "done",
            data: {
              message_id: "msg_r3_1",
              session_id: "sess_r3_1",
              mode: "LOCAL_ONPREM",
              rag_mode: "agentic",
              retries_used: 1,
              cache_hit_tokens: 0,
              total_latency_ms: 120,
              refusal_triggered: false,
              trace_id: "trace_r3_1",
              routed_collection_id: "finance_ops",
              routed_collection_name: "Finance Operations",
              intent_route: "agentic_tools",
              detected_language: "en",
              searched_collections: ["finance_ops"],
              searched_collection_names: ["Finance Operations"],
              citation_mode: "inline",
            },
          },
        ]);
      }
      return new Response("{}", { status: 200 });
    });

    vi.stubGlobal("fetch", fetchMock);
    render(<ChatApp />);

    const agenticBtn = await screen.findByRole("button", { name: /^Agentic Tools$/i });
    await user.click(agenticBtn);
    expect(agenticBtn).toHaveAttribute("aria-pressed", "true");

    const input = screen.getByPlaceholderText(/Ask a question/i);
    await user.type(input, "What is the total North budget?");
    await user.click(screen.getByRole("button", { name: /Send message/i }));

    await waitFor(() => {
      expect(screen.getByText(/MYR 27,000/i)).toBeInTheDocument();
    });
    expect(capturedChatBody.rag_mode).toBe("agentic");

    await user.click(screen.getByRole("button", { name: /Steps/i }));
    expect(await screen.findByText(/Step 1: query_tabular_data/i)).toBeInTheDocument();
  });
});
