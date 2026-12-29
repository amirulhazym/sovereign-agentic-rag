import { render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { StudioApp } from "@/components/StudioApp";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Step 6 Public Read-Only Developer Studio", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    window.history.replaceState({}, "", "/studio?tab=kb");
  });

  it("opens read-only public Studio without Admin PIN while keeping admin controls locked", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/v1/studio/verify-pin")) {
        return jsonResponse({ pin_required: true, authorized: false });
      }
      if (url.includes("/api/v1/studio/public/overview")) {
        return jsonResponse({
          app_version: "3.4.0",
          public_demo_mode: true,
          studio_mode: "public_readonly",
          accessible_collection_count: 1,
          ready_document_count: 1,
          published_eval_summary: null,
        });
      }
      if (url.includes("/api/v1/studio/public/documents/doc_hr/preview")) {
        return jsonResponse({
          doc_id: "doc_hr",
          collection_id: "hr_docs",
          filename: "overtime_policy.md",
          page_count: 2,
          pages: [
            {
              page_number: 2,
              section_header: "Public Holiday OT",
              breadcrumb: "HR | Public Holiday OT",
              snippet: "Public holiday overtime is paid at 2.0x hourly rate.",
            },
          ],
        });
      }
      if (url.includes("/api/v1/studio/public/documents")) {
        return jsonResponse([
          {
            doc_id: "doc_hr",
            collection_id: "hr_docs",
            filename: "overtime_policy.md",
            doc_type: "md",
            language: "en",
            page_count: 2,
            chunk_count: 1,
            created_at: "2026-12-29T00:00:00Z",
          },
        ]);
      }
      if (url.includes("/api/v1/studio/public/traces")) {
        return jsonResponse([
          {
            trace_id: "trace_vis_1",
            session_id: "sess_1",
            collection_id: "hr_docs",
            inference_mode: "CLOUD_API",
            intent_route: "single_collection",
            searched_collections: ["hr_docs"],
            fallback_applied: false,
            citation_count: 1,
            refusal_triggered: false,
            total_latency_ms: 420,
            tool_names: ["hybrid_search"],
            created_at: "2026-12-29T00:00:00Z",
          },
        ]);
      }
      if (url.includes("/api/v1/providers/presets")) {
        return jsonResponse({
          default_inference_mode: "CLOUD_API",
          server_cloud_provider: "deepseek",
          server_cloud_configured: true,
          server_local_configured: false,
          presets: [],
        });
      }
      if (url.includes("/api/v1/providers/quota")) {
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
      return jsonResponse({ error: { code: "FORBIDDEN", message: "Admin only" } }, 403);
    });

    render(<StudioApp />);

    await waitFor(() => {
      expect(screen.getByText("Knowledge Base & Public Studio")).toBeInTheDocument();
    });
    expect(screen.getByText("overtime_policy.md")).toBeInTheDocument();
    await waitFor(() => {
      expect(
        screen.getByText(/Public holiday overtime is paid at 2.0x hourly rate/i),
      ).toBeInTheDocument();
    });
    expect(screen.getByText(/hybrid_search/i)).toBeInTheDocument();
    // Admin-only routes must NOT have been fetched!
    const urls = fetchMock.mock.calls.map((c) => String(c[0]));
    expect(urls.some((u) => u.includes("/api/v1/studio/health"))).toBe(false);
    expect(urls.some((u) => u.includes("/api/v1/studio/feedback"))).toBe(false);
  });
});
