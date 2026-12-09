import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatApp } from "@/components/ChatApp";
import { MarkdownAnswer } from "@/components/MarkdownAnswer";
import { StudioApp } from "@/components/StudioApp";
import type { CitationItem, CollectionRead } from "@/types/api";

afterEach(() => {
  vi.restoreAllMocks();
  window.localStorage.clear();
});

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

describe("v3.1 Dual-Surface Frontend (/chat + /studio + Markdown)", () => {
  it("renders GFM Markdown tables, bold formatting, and clickable friendly citation pills", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    const citation: CitationItem = {
      citation_key: "[disaster_recovery_failover_runbook:p1]",
      doc_id: "disaster_recovery_failover_runbook",
      filename: "disaster_recovery_failover_runbook.md",
      page: 1,
      score: 0.91,
      breadcrumb: "DR Runbook > 1.1 SLA Matrix",
      snippet: "| Tier-1 Critical | <= 5 minutes | <= 15 minutes |",
    };

    const md = [
      "**SLA Summary:**",
      "",
      "| Tier | RPO | RTO |",
      "| :--- | :--- | :--- |",
      "| Tier-1 | <= 5 min | <= 15 min [disaster_recovery_failover_runbook:p1] |",
    ].join("\n");

    render(
      <MarkdownAnswer
        content={md}
        citations={[citation]}
        onSelectCitation={onSelect}
        friendlyCitations={true}
      />,
    );

    expect(screen.getByText("SLA Summary:")).toBeInTheDocument();
    expect(screen.getByRole("table")).toBeInTheDocument();
    const pill = screen.getByRole("button", { name: /DR Runbook · p\.1/i });
    await user.click(pill);
    expect(onSelect).toHaveBeenCalledWith(citation);
  });

  it("supports /chat slash commands, auto-hidden Evidence Drawer, session CRUD, and thumbs feedback", async () => {
    const user = userEvent.setup();
    const feedbackCalls: Array<{ url: string; body: string }> = [];

    const sseBody = [
      'event: node_status\ndata: {"node":"QueryRouter","status":"completed","attempt":0,"latency_ms":2,"detail":"route=single_collection","metadata":{"routed_collection_name":"Malaysian Enterprise Policy"}}\n\n',
      'event: token\ndata: {"delta":"Bayaran **2.0x gaji sejam** [hr_employment_and_overtime_policy_my:p2]."}\n\n',
      'event: citations\ndata: {"sources":[{"citation_key":"[hr_employment_and_overtime_policy_my:p2]","doc_id":"hr_employment_and_overtime_policy_my","filename":"hr_employment_and_overtime_policy_my.md","page":2,"score":0.92,"breadcrumb":"HR Policy > Klausa 4.2","snippet":"Bayaran 2.0x gaji sejam atau cuti gantian dalam 7 hari."}],"citation_mode":"inline"}\n\n',
      'event: done\ndata: {"message_id":"msg_ot_1","session_id":"sess_ot_1","mode":"CLOUD_API","retries_used":0,"cache_hit_tokens":1024,"total_latency_ms":1800,"refusal_triggered":false,"routed_collection_id":"malaysian_enterprise_policy","routed_collection_name":"Malaysian Enterprise Policy"}\n\n',
    ].join("");

    const fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/v1/collections")) {
        return new Response(JSON.stringify(COLLECTIONS), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/v1/sessions") && (!init?.method || init.method === "GET")) {
        return new Response(
          JSON.stringify([
            {
              session_id: "sess_prev",
              collection_id: "malaysian_enterprise_policy",
              title: "Earlier Policy Chat",
              created_at: new Date().toISOString(),
            },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/sessions/") && init?.method === "DELETE") {
        return new Response(JSON.stringify({ deleted: true, resource_id: "sess_prev" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/chat/stream")) {
        const encoder = new TextEncoder();
        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(encoder.encode(sseBody));
            controller.close();
          },
        });
        return new Response(stream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }
      if (url.includes("/feedback")) {
        feedbackCalls.push({ url, body: String(init?.body ?? "") });
        return new Response(
          JSON.stringify({
            feedback_id: "fb_1",
            message_id: "msg_ot_1",
            session_id: "sess_ot_1",
            rating: "up",
            comment: "",
            created_at: new Date().toISOString(),
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 200 });
    });

    vi.stubGlobal("fetch", fetchMock);
    render(<ChatApp />);

    // Evidence Drawer is AUTO-HIDDEN (0px / not rendered) by default
    expect(screen.queryByLabelText("Source Evidence Drawer")).not.toBeInTheDocument();

    // Past session appears in Today group & can be deleted
    expect(await screen.findByText("Earlier Policy Chat")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Delete Earlier Policy Chat/i }));
    await waitFor(() => {
      expect(screen.queryByText("Earlier Policy Chat")).not.toBeInTheDocument();
    });

    // Typing "/" opens Slash Command Palette; selecting /cloud switches to Fast Cloud Mode
    const composer = screen.getByPlaceholderText(/Ask a question or type \//i);
    await user.type(composer, "/");
    expect(screen.getByRole("listbox", { name: /Slash commands/i })).toBeInTheDocument();
    await user.click(screen.getByRole("option", { name: /\/cloud/i }));
    expect(screen.getAllByText(/Fast Cloud Mode/i).length).toBeGreaterThan(0);

    // Ask question & open Evidence Drawer by clicking friendly citation pill
    await user.type(composer, "Apa prosedur OT?{Enter}");
    const citeButtons = await screen.findAllByRole("button", { name: /HR Policy · p\.2/i });
    await user.click(citeButtons[0]);

    expect(screen.getByLabelText("Source Evidence Drawer")).toBeInTheDocument();
    expect(screen.getByText(/Bayaran 2\.0x gaji sejam atau cuti gantian/i)).toBeInTheDocument();

    // Click thumbs-up feedback button
    await user.click(screen.getByRole("button", { name: /Helpful response/i }));
    await waitFor(() => {
      expect(feedbackCalls.length).toBe(1);
    });
    expect(feedbackCalls[0].url).toContain("/api/v1/messages/msg_ot_1/feedback");
  });

  it("renders /studio 4 tabs: Playground Trace Waterfall, KB Chunk Inspector, Eval Hub, and Health", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/v1/studio/verify-pin")) {
        return new Response(JSON.stringify({ pin_required: false, authorized: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/collections")) {
        return new Response(JSON.stringify(COLLECTIONS), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/v1/studio/traces")) {
        return new Response(
          JSON.stringify([
            {
              trace_id: "trace_abc",
              message_id: "msg_1",
              session_id: "sess_1",
              collection_id: "malaysian_enterprise_policy",
              question: "Apa prosedur tuntutan OT?",
              inference_mode: "LOCAL_ONPREM",
              attempts: [
                {
                  attempt: 0,
                  rewritten_queries: ["Apa prosedur tuntutan OT?"],
                  retrieved_count: 2,
                  reranker_candidates: [
                    {
                      parent_id: "hr_p2_s0",
                      doc_id: "hr_employment_and_overtime_policy_my",
                      filename: "hr_employment_and_overtime_policy_my.md",
                      page: 2,
                      score: 0.9155,
                      used: true,
                      breadcrumb: "HR > Klausa 4.2",
                    },
                  ],
                  grader_decision: "approved_fast_gate",
                  grader_reason: "Confidence gate bypass",
                  grader_bypassed: true,
                },
              ],
              rewritten_queries: ["Apa prosedur tuntutan OT?"],
              reranker_candidates: [],
              grader_verdict: "approved_fast_gate",
              ttft_ms: 420,
              total_latency_ms: 14500,
              prompt_tokens: 340,
              completion_tokens: 85,
              cache_hit_tokens: 0,
              refusal_triggered: false,
              citation_count: 1,
              created_at: "2026-12-09T00:00:00Z",
            },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/documents/") && url.endsWith("/chunks")) {
        return new Response(
          JSON.stringify({
            document: {
              doc_id: "doc_hr_1",
              collection_id: "malaysian_enterprise_policy",
              filename: "hr_policy.md",
              doc_type: "md",
              language: "mixed",
              content_hash: "h1",
              page_count: 3,
              chunk_count: 3,
              status: "READY",
              error_message: null,
              created_at: "2026-12-09T00:00:00Z",
              updated_at: "2026-12-09T00:00:00Z",
            },
            parent_count: 1,
            child_count: 1,
            chunks: [
              {
                parent: {
                  parent_id: "doc_hr_1_p2_s0",
                  doc_id: "doc_hr_1",
                  collection_id: "malaysian_enterprise_policy",
                  filename: "hr_policy.md",
                  page_number: 2,
                  section_header: "Klausa 4.2",
                  breadcrumb: "hr_policy.md | Page 2 > Klausa 4.2",
                  content: "Bayaran 2.0x gaji sejam.",
                  token_count: 5,
                },
                children: [
                  {
                    child_id: "doc_hr_1_p2_s0_c0",
                    parent_id: "doc_hr_1_p2_s0",
                    doc_id: "doc_hr_1",
                    collection_id: "malaysian_enterprise_policy",
                    filename: "hr_policy.md",
                    page_number: 2,
                    language: "mixed",
                    doc_type: "md",
                    breadcrumb: "hr_policy.md | Page 2 > Klausa 4.2",
                    content: "[hr_policy.md | Page 2 > Klausa 4.2]\nBayaran 2.0x gaji sejam.",
                  },
                ],
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/documents") && init?.method === "DELETE") {
        return new Response(JSON.stringify({ deleted: true, resource_id: "doc_hr_1" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/documents")) {
        return new Response(
          JSON.stringify([
            {
              doc_id: "doc_hr_1",
              collection_id: "malaysian_enterprise_policy",
              filename: "hr_policy.md",
              doc_type: "md",
              language: "mixed",
              content_hash: "h1",
              page_count: 3,
              chunk_count: 3,
              status: "READY",
              error_message: null,
              created_at: "2026-12-09T00:00:00Z",
              updated_at: "2026-12-09T00:00:00Z",
            },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/studio/eval/reports")) {
        return new Response(
          JSON.stringify({
            reports_dir: "eval/reports",
            reports: [
              {
                report_file: "benchmark_report_v31.json",
                generated_at: "2026-12-09T00:00:00Z",
                dataset_path: "datasets/golden_dataset.jsonl",
                sample_count: 12,
                runs_per_sample: 3,
                pass_threshold: 0.7,
                raw_agreement_rate: 0.92,
                cohens_kappa: 0.84,
                cascade_stats: {
                  escalation_rate: 0.25,
                  cost_savings_pct: 75.0,
                  latency_speedup_x: 3.8,
                },
                judge_summaries: [
                  {
                    judge_name: "LocalNLIVerifier",
                    sample_count: 12,
                    runs_per_sample: 3,
                    mean_faithfulness: 0.91,
                    mean_answer_relevancy: 0.89,
                    mean_context_recall: 0.88,
                    mean_composite_score: 0.89,
                    pass_rate: 0.917,
                    mean_latency_ms: 140,
                    p50_latency_ms: 135,
                    p95_latency_ms: 180,
                    total_cost_usd: 0,
                    total_input_tokens: 0,
                    total_output_tokens: 0,
                    mean_score_stddev: 0,
                  },
                ],
                disagreements: [],
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/studio/feedback")) {
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/studio/health")) {
        return new Response(
          JSON.stringify({
            status: "ready",
            app_version: "3.1.0",
            default_inference_mode: "LOCAL_ONPREM",
            checks: {
              sqlite: "ok",
              qdrant: "ok",
              ollama: "ok",
              deepseek_api: "configured",
              openrouter_jev: "not_configured",
            },
            runtime: {
              local_llm_model: "Qwen3.8-4B",
              local_llm_base_url: "http://127.0.0.1:11434/v1",
              deepseek_model: "deepseek-flash",
              deepseek_configured: true,
              openrouter_jev_configured: false,
              jev_model_id: "typesafe/jev-1.14",
              embedding_dense_model: "BAAI/bge-m3",
              embedding_sparse_model: "Qdrant/bm25",
              reranker_model: "BAAI/bge-reranker-v2-m3",
              reranker_tau_high: 0.65,
              reranker_tau_low: 0.25,
              qdrant_mode: "embedded_local",
              qdrant_endpoint: "F:/qdrant",
              max_retries: 2,
              studio_pin_enabled: false,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 200 });
    });

    vi.stubGlobal("fetch", fetchMock);
    render(<StudioApp />);

    // Tab 1: Click persisted trace to see Confidence Gate Bypass & Reranker table
    const traceBtn = await screen.findByText(/Apa prosedur tuntutan OT\?/i);
    await user.click(traceBtn);
    expect(screen.getAllByText(/Confidence Gate Bypass/i).length).toBeGreaterThan(0);
    expect(screen.getByText("0.9155")).toBeInTheDocument();

    // Tab 2: Knowledge Base & Chunks
    await user.click(screen.getByRole("tab", { name: /Knowledge Base & Chunks/i }));
    const docBtn = await screen.findByText("hr_policy.md");
    await user.click(docBtn);
    expect(await screen.findByText("doc_hr_1_p2_s0_c0")).toBeInTheDocument();

    // Tab 3: Eval & Calibration Hub
    await user.click(screen.getByRole("tab", { name: /Eval & Calibration Hub/i }));
    expect(await screen.findByText("LocalNLIVerifier")).toBeInTheDocument();
    expect(screen.getByText("0.8400")).toBeInTheDocument();

    // Tab 4: Runtime Health
    await user.click(screen.getByRole("tab", { name: /Runtime Health/i }));
    expect(await screen.findByText(/embedded_local/i)).toBeInTheDocument();
  });
});
