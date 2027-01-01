"use client";

import {
  Activity,
  ArrowLeft,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Database,
  Download,
  FileText,
  FolderPlus,
  Layers,
  Lock,
  Play,
  RefreshCw,
  Shield,
  Sliders,
  Sparkles,
  Square,
  Terminal,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  XCircle,
} from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { AutoHideEvidenceDrawer } from "@/components/AutoHideEvidenceDrawer";
import { DocumentUploader } from "@/components/DocumentUploader";
import { InferenceModeSwitch } from "@/components/InferenceModeSwitch";
import { MarkdownAnswer } from "@/components/MarkdownAnswer";
import { ProviderSettingsDrawer } from "@/components/ProviderSettingsDrawer";
import {
  ApiClientError,
  createCollection,
  deleteDocument,
  fetchCollectionDocuments,
  fetchCollections,
  fetchDocumentChunks,
  fetchProviderPresets,
  fetchProviderQuota,
  fetchPublicDocumentPreview,
  fetchPublicStudioDocuments,
  fetchPublicStudioOverview,
  fetchPublicStudioTraces,
  fetchStudioEvalReports,
  fetchStudioFeedback,
  fetchStudioHealth,
  fetchStudioTraceById,
  fetchStudioTraces,
  seedCollections,
  verifyStudioPin,
} from "@/lib/api-client";
import {
  buildSafeByokHeaders,
  getProviderModeConflict,
  isByokLocal,
  resolveInitialInferenceMode,
} from "@/lib/inference-mode";
import { streamChatEvents } from "@/lib/sse-client";
import {
  broadcastSyncEvent,
  readPersistedInferenceMode,
  subscribeSyncEvents,
  writePersistedInferenceMode,
} from "@/lib/sync-channel";
import type {
  AttemptTraceRecord,
  CitationItem,
  CollectionRead,
  DocType,
  DocumentChunksResponse,
  DocumentRead,
  DoneEventPayload,
  EvalReportPayload,
  ExecutionTraceRead,
  FeedbackExportItem,
  InferenceMode,
  LanguageCode,
  NodeStatusEventPayload,
  PublicDocumentPreviewResponse,
  PublicStudioDocumentItem,
  PublicStudioOverviewResponse,
  PublicTraceSummary,
  RagMode,
  RateLimitQuotaStatus,
  SessionBYOKConfig,
  SSEEvent,
  StudioHealthResponse,
} from "@/types/api";

type StudioTab = "playground" | "kb" | "eval" | "health";

function downloadTextFile(filename: string, content: string): void {
  const blob = new Blob([content], { type: "application/x-ndjson;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function AttemptWaterfallPanel({
  attempts,
  nodeEvents,
}: {
  attempts: AttemptTraceRecord[];
  nodeEvents?: NodeStatusEventPayload[];
}) {
  if (attempts.length === 0 && (!nodeEvents || nodeEvents.length === 0)) {
    return (
      <p className="rounded-lg border border-dashed border-borderSubtle bg-canvas/50 p-4 text-center font-mono text-xs text-textSecondary">
        Run a query or select a saved trace to see each retrieval attempt.
      </p>
    );
  }

  return (
    <div className="space-y-3">
      {/* Node Timeline Strip */}
      {nodeEvents && nodeEvents.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {nodeEvents
            .filter((n) => n.status !== "started")
            .map((evt, idx) => (
              <div
                key={`${evt.node}-${evt.attempt}-${idx}`}
                title={evt.detail}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 font-mono text-[11px] ${
                  evt.status === "retrying"
                    ? "border-warning/50 bg-warning/10 text-amber-200"
                    : evt.node.toLowerCase().includes("refusal")
                      ? "border-danger/50 bg-danger/10 text-rose-200"
                      : "border-sovereign/40 bg-sovereign/10 text-emerald-200"
                }`}
              >
                <span className="font-semibold">{evt.node}</span>
                <span className="text-[10px] opacity-75">A{evt.attempt}</span>
                <span className="text-[10px] text-textSecondary">{evt.latency_ms}ms</span>
              </div>
            ))}
        </div>
      )}

      {/* Per-Attempt Non-Overwritten Cards */}
      {attempts.map((att) => (
        <div
          key={att.attempt}
          className="rounded-xl border border-borderSubtle bg-canvas/70 p-3.5 space-y-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="rounded bg-elevated px-2 py-0.5 font-mono text-[11px] font-semibold text-textPrimary">
                Attempt {att.attempt}
              </span>
              <span
                className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-medium ${
                  att.grader_decision.startsWith("approved") ||
                  att.grader_decision === "reused_prior_grounding"
                    ? "bg-sovereign/15 text-sovereign"
                    : "bg-warning/15 text-warning"
                }`}
              >
                {att.grader_decision || "graded"}
              </span>
              {att.grader_bypassed && (
                <span className="rounded-full border border-teal-500/40 bg-teal-500/10 px-2 py-0.5 font-mono text-[10px] text-teal-300">
                  Confidence Gate Bypass
                </span>
              )}
            </div>
            <span className="font-mono text-[11px] text-textSecondary">
              {att.retrieved_count} parents hydrated
            </span>
          </div>

          {att.collections_searched && att.collections_searched.length > 0 && (
            <div className="text-xs">
              <span className="font-mono text-[10px] uppercase tracking-wider text-textSecondary">
                Collections:{" "}
              </span>
              <span className="font-mono text-indigo-300">
                {att.collections_searched.join(", ")}
              </span>
            </div>
          )}

          {att.rewritten_queries.length > 0 && (
            <div className="text-xs">
              <span className="font-mono text-[10px] uppercase tracking-wider text-textSecondary">
                Queries:{" "}
              </span>
              <span className="font-mono text-emerald-300">
                {att.rewritten_queries.join(" | ")}
              </span>
            </div>
          )}

          {att.grader_reason && (
            <p className="text-xs text-textSecondary">
              <span className="text-xs font-medium text-textSecondary">Grader: </span>
              {att.grader_reason}
            </p>
          )}

          {att.reranker_candidates.length > 0 && (
            <div className="overflow-x-auto rounded-lg border border-borderSubtle/80">
              <table className="min-w-full divide-y divide-borderSubtle text-left font-mono text-[11px]">
                <thead className="bg-elevated/80 text-[10px] uppercase text-textSecondary">
                  <tr>
                    <th className="px-2.5 py-1.5">Document</th>
                    <th className="px-2.5 py-1.5">Page</th>
                    <th className="px-2.5 py-1.5">Reranker Score</th>
                    <th className="px-2.5 py-1.5">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-borderSubtle/60 bg-surface/50">
                  {att.reranker_candidates.map((cand) => (
                    <tr key={`${att.attempt}-${cand.parent_id}`}>
                      <td className="px-2.5 py-1.5 text-textPrimary" title={cand.breadcrumb}>
                        {cand.doc_id}
                      </td>
                      <td className="px-2.5 py-1.5 text-textSecondary">p.{cand.page}</td>
                      <td className="px-2.5 py-1.5">
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 w-20 overflow-hidden rounded-full bg-canvas">
                            <div
                              className={`h-full rounded-full ${
                                cand.used ? "bg-sovereign" : "bg-slate-600"
                              }`}
                              style={{ width: `${Math.min(100, Math.max(2, cand.score * 100))}%` }}
                            />
                          </div>
                          <span className={cand.used ? "text-sovereign" : "text-textSecondary"}>
                            {cand.score.toFixed(4)}
                          </span>
                        </div>
                      </td>
                      <td className="px-2.5 py-1.5">
                        {cand.used ? (
                          <span className="rounded bg-sovereign/20 px-1.5 py-0.5 text-[10px] font-semibold text-sovereign">
                            USED
                          </span>
                        ) : (
                          <span className="text-[10px] text-textSecondary">filtered</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      ))}
    </div>
  );
}

export function StudioApp() {
  const [activeTab, setActiveTab] = useState<StudioTab>("playground");
  const [inferenceMode, setInferenceMode] = useState<InferenceMode>(() =>
    resolveInitialInferenceMode({
      savedMode: null,
      envDefault: process.env.NEXT_PUBLIC_DEFAULT_INFERENCE_MODE,
    }),
  );
  const userSelectedModeRef = useRef<boolean>(false);

  // Server-enforced Studio PIN gate (default locked until verifyStudioPin confirms status)
  const [pinRequired, setPinRequired] = useState(true);
  const [pinAuthorized, setPinAuthorized] = useState(false);
  const [checkingPin, setCheckingPin] = useState(true);
  const [pinInput, setPinInput] = useState("");
  const [pinError, setPinError] = useState<string | null>(null);
  const [showAdminPinForm, setShowAdminPinForm] = useState(true);
  const [publicOverview, setPublicOverview] = useState<PublicStudioOverviewResponse | null>(null);
  const [publicDocs, setPublicDocs] = useState<PublicStudioDocumentItem[]>([]);
  const [publicPreview, setPublicPreview] = useState<PublicDocumentPreviewResponse | null>(null);
  const [publicTraces, setPublicTraces] = useState<PublicTraceSummary[]>([]);

  // Shared collections & evidence drawer
  const [collections, setCollections] = useState<CollectionRead[]>([]);
  const [selectedCitation, setSelectedCitation] = useState<CitationItem | null>(null);

  // Tab 1: Playground & Trace Inspector
  const [pgScope, setPgScope] = useState<string>("auto");
  const [pgRagMode, setPgRagMode] = useState<RagMode>("fast");
  const [pgLangFilter, setPgLangFilter] = useState<"" | LanguageCode>("");
  const [pgDocTypeFilter, setPgDocTypeFilter] = useState<"" | DocType>("");
  const [pgPrompt, setPgPrompt] = useState("How do I claim holiday overtime?");
  const [pgStreaming, setPgStreaming] = useState(false);
  const [pgAnswer, setPgAnswer] = useState("");
  const [pgCitations, setPgCitations] = useState<CitationItem[]>([]);
  const [pgNodeEvents, setPgNodeEvents] = useState<NodeStatusEventPayload[]>([]);
  const [pgDone, setPgDone] = useState<DoneEventPayload | null>(null);
  const [pgRawLog, setPgRawLog] = useState<SSEEvent[]>([]);
  const [showRawSse, setShowRawSse] = useState(false);
  const [traces, setTraces] = useState<ExecutionTraceRead[]>([]);
  const [selectedTrace, setSelectedTrace] = useState<ExecutionTraceRead | null>(null);
  const [highlightedTraceId, setHighlightedTraceId] = useState<string | null>(null);
  const [liveSyncEnabled, setLiveSyncEnabled] = useState<boolean>(true);
  const abortRef = useRef<AbortController | null>(null);
  const pgStreamingRef = useRef<boolean>(false);
  const knownTraceIdsRef = useRef<Set<string>>(new Set());
  const kbCollectionIdRef = useRef<string>("");

  // Tab 2: Knowledge Base & Chunks
  const [kbCollectionId, setKbCollectionId] = useState<string>("");
  const [kbDocuments, setKbDocuments] = useState<DocumentRead[]>([]);
  const [kbChunks, setKbChunks] = useState<DocumentChunksResponse | null>(null);
  const [loadingChunks, setLoadingChunks] = useState(false);
  const [isSeeding, setIsSeeding] = useState(false);
  const [showCreateCol, setShowCreateCol] = useState(false);
  const [newColName, setNewColName] = useState("");
  const [newColDesc, setNewColDesc] = useState("");

  // Tab 3: Eval & Calibration Hub
  const [evalReports, setEvalReports] = useState<EvalReportPayload[]>([]);
  const [selectedReportIdx, setSelectedReportIdx] = useState(0);
  const [feedbackItems, setFeedbackItems] = useState<FeedbackExportItem[]>([]);

  // Tab 4: Runtime Health & Error Recovery
  const [health, setHealth] = useState<StudioHealthResponse | null>(null);
  const [loadingHealth, setLoadingHealth] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [healthStale, setHealthStale] = useState(false);
  const [tracesError, setTracesError] = useState<string | null>(null);
  const [pgError, setPgError] = useState<string | null>(null);
  const [showProviderDrawer, setShowProviderDrawer] = useState(false);
  const [byokConfig, setByokConfig] = useState<SessionBYOKConfig | null>(null);
  const [quotaStatus, setQuotaStatus] = useState<RateLimitQuotaStatus | null>(null);

  const setStudioModePersisted = useCallback((mode: InferenceMode) => {
    userSelectedModeRef.current = true;
    setInferenceMode(mode);
    writePersistedInferenceMode(mode);
    broadcastSyncEvent({ type: "MODE_CHANGED", mode, source: "studio" });
  }, []);

  const syncTracesNow = useCallback(async (preferredTraceId?: string, autoSelectNewest = false) => {
    try {
      const latest = await fetchStudioTraces(undefined, 30);
      const prevKnown = knownTraceIdsRef.current;
      const incomingNew = latest.find((t) => !prevKnown.has(t.trace_id));
      knownTraceIdsRef.current = new Set(latest.map((t) => t.trace_id));
      setTraces(latest);

      if (preferredTraceId) {
        const matched = latest.find((t) => t.trace_id === preferredTraceId);
        if (matched) {
          setSelectedTrace(matched);
          setHighlightedTraceId(matched.trace_id);
          setActiveTab("playground");
          return;
        }
        try {
          const fetched = await fetchStudioTraceById(preferredTraceId);
          setTraces((prev) => [fetched, ...prev.filter((t) => t.trace_id !== fetched.trace_id)]);
          knownTraceIdsRef.current.add(fetched.trace_id);
          setSelectedTrace(fetched);
          setHighlightedTraceId(fetched.trace_id);
          setActiveTab("playground");
          return;
        } catch {
          // Fall through if specific trace not found
        }
      }

      if (autoSelectNewest && latest.length > 0 && !pgStreamingRef.current) {
        const target = incomingNew ?? latest[0];
        setSelectedTrace(target);
        setHighlightedTraceId(target.trace_id);
      } else if (incomingNew) {
        setHighlightedTraceId(incomingNew.trace_id);
      }
    } catch {
      // Ignore transient polling failures
    }
  }, []);

  const loadProtectedStudioData = useCallback(async () => {
    const deepLinkTraceId =
      typeof window !== "undefined"
        ? new URLSearchParams(window.location.search).get("trace")
        : null;

    setLoadingHealth(true);
    const [colsRes, tracesRes, reportsRes, fbRes, healthRes] = await Promise.allSettled([
      fetchCollections(),
      fetchStudioTraces(undefined, 30),
      fetchStudioEvalReports(),
      fetchStudioFeedback(100),
      fetchStudioHealth(),
    ]);

    if (colsRes.status === "fulfilled") {
      setCollections(colsRes.value);
      if (colsRes.value.length > 0) {
        setKbCollectionId((prev) =>
          prev && colsRes.value.some((c) => c.id === prev) ? prev : colsRes.value[0].id,
        );
      }
    }
    if (tracesRes.status === "fulfilled") {
      const list = tracesRes.value;
      knownTraceIdsRef.current = new Set(list.map((t) => t.trace_id));
      setTraces(list);
      if (deepLinkTraceId) {
        const matched = list.find((t) => t.trace_id === deepLinkTraceId);
        if (matched) {
          setSelectedTrace(matched);
          setActiveTab("playground");
        } else {
          void fetchStudioTraceById(deepLinkTraceId)
            .then((single) => {
              setTraces((prev) => [single, ...prev.filter((t) => t.trace_id !== single.trace_id)]);
              knownTraceIdsRef.current.add(single.trace_id);
              setSelectedTrace(single);
              setActiveTab("playground");
            })
            .catch(() => {});
        }
      }
    }
    if (reportsRes.status === "fulfilled") {
      setEvalReports(reportsRes.value.reports);
    }
    if (fbRes.status === "fulfilled") {
      setFeedbackItems(fbRes.value);
    }
    if (healthRes.status === "fulfilled") {
      setHealth(healthRes.value);
      setHealthError(null);
      setHealthStale(false);
    } else {
      const reason = healthRes.reason;
      const msg =
        reason instanceof ApiClientError && (reason.status === 401 || reason.status === 403)
          ? "Authentication required to read Studio runtime health."
          : "Runtime health endpoint is unreachable. Check that the FastAPI backend is running and retry.";
      setHealthError(msg);
    }
    setLoadingHealth(false);
  }, []);

  const loadPublicStudioData = useCallback(async () => {
    const [ovRes, docsRes, trRes] = await Promise.allSettled([
      fetchPublicStudioOverview(),
      fetchPublicStudioDocuments(),
      fetchPublicStudioTraces(20),
    ]);
    if (ovRes.status === "fulfilled") setPublicOverview(ovRes.value);
    if (docsRes.status === "fulfilled") {
      setPublicDocs(docsRes.value);
      if (docsRes.value.length > 0) {
        void fetchPublicDocumentPreview(docsRes.value[0].doc_id)
          .then(setPublicPreview)
          .catch(() => {});
      }
    }
    if (trRes.status === "fulfilled") setPublicTraces(trRes.value);
  }, []);

  const loadBootstrap = useCallback(async () => {
    setCheckingPin(true);
    try {
      const pinRes = await verifyStudioPin("");
      setPinRequired(pinRes.pin_required);
      setPinAuthorized(pinRes.authorized);
      setCheckingPin(false);
      if (!pinRes.authorized) {
        setLoadingHealth(false);
        await loadPublicStudioData();
        return;
      }
      await loadProtectedStudioData();
    } catch {
      // Fail closed if PIN probe fails when backend is unreachable
      setPinRequired(true);
      setPinAuthorized(false);
      setCheckingPin(false);
      setLoadingHealth(false);
      setPinError(
        "Unable to reach the Studio PIN service right now. Check the API connection and retry.",
      );
    }
  }, [loadProtectedStudioData, loadPublicStudioData]);

  useEffect(() => {
    if (new URLSearchParams(window.location.search).get("tab") === "kb") setActiveTab("kb");
    const savedMode = readPersistedInferenceMode();
    if (savedMode) {
      userSelectedModeRef.current = true;
      setInferenceMode(savedMode);
    } else {
      void fetchProviderPresets()
        .then((presetsRes) => {
          if (userSelectedModeRef.current) {
            return;
          }
          setInferenceMode(
            resolveInitialInferenceMode({
              savedMode: readPersistedInferenceMode(),
              envDefault: process.env.NEXT_PUBLIC_DEFAULT_INFERENCE_MODE,
              backendPresets: presetsRes,
            }),
          );
        })
        .catch(() => {});
    }
    void loadBootstrap();
    void fetchProviderQuota(null)
      .then((q) => {
        if (q && typeof q.hourly_limit === "number") {
          setQuotaStatus(q);
        }
      })
      .catch(() => {});
  }, [loadBootstrap]);

  useEffect(() => {
    pgStreamingRef.current = pgStreaming;
  }, [pgStreaming]);

  useEffect(() => {
    kbCollectionIdRef.current = kbCollectionId;
  }, [kbCollectionId]);

  const refreshKbDocs = useCallback(async (colId: string) => {
    if (!colId) {
      setKbDocuments([]);
      return;
    }
    try {
      const docs = await fetchCollectionDocuments(colId);
      setKbDocuments(docs);
    } catch {
      setKbDocuments([]);
    }
  }, []);

  useEffect(() => {
    void refreshKbDocs(kbCollectionId);
  }, [kbCollectionId, refreshKbDocs]);

  // Live cross-tab sync: BroadcastChannel + storage fallback + focus refresh + 3s visible polling
  useEffect(() => {
    if (!pinAuthorized) return;
    const unsubscribe = subscribeSyncEvents((ev) => {
      if (ev.source === "studio") return;
      if (ev.type === "MODE_CHANGED") {
        setInferenceMode(ev.mode);
      } else if (ev.type === "TRACE_CREATED") {
        void syncTracesNow(ev.traceId || undefined, true);
      } else if (ev.type === "FEEDBACK_UPDATED") {
        void fetchStudioFeedback(100)
          .then(setFeedbackItems)
          .catch(() => {});
      } else if (ev.type === "KB_UPDATED") {
        void fetchCollections()
          .then(setCollections)
          .catch(() => {});
        if (kbCollectionIdRef.current) {
          void refreshKbDocs(kbCollectionIdRef.current);
        }
      }
    });

    const handleFocus = () => {
      if (!liveSyncEnabled) return;
      void syncTracesNow(undefined, false);
      void fetchStudioFeedback(100)
        .then(setFeedbackItems)
        .catch(() => {});
    };

    const handlePopState = () => {
      const traceParam = new URLSearchParams(window.location.search).get("trace");
      if (traceParam) {
        void syncTracesNow(traceParam, false);
      }
    };

    window.addEventListener("focus", handleFocus);
    window.addEventListener("popstate", handlePopState);

    return () => {
      unsubscribe();
      window.removeEventListener("focus", handleFocus);
      window.removeEventListener("popstate", handlePopState);
    };
  }, [liveSyncEnabled, pinAuthorized, refreshKbDocs, syncTracesNow]);

  useEffect(() => {
    if (!liveSyncEnabled || !pinAuthorized) return;
    const timer = window.setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState !== "visible") {
        return;
      }
      if (pgStreamingRef.current) {
        return;
      }
      void syncTracesNow(undefined, false);
      void fetchStudioFeedback(100)
        .then(setFeedbackItems)
        .catch(() => {});
    }, 3000);
    return () => window.clearInterval(timer);
  }, [liveSyncEnabled, pinAuthorized, syncTracesNow]);

  const handlePinSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setPinError(null);
    try {
      const res = await verifyStudioPin(pinInput);
      if (res.authorized) {
        setPinAuthorized(true);
        await loadProtectedStudioData();
      } else {
        setPinError("Invalid Studio Dev PIN. Check your PIN and try again.");
      }
    } catch (err) {
      if (err instanceof ApiClientError && (err.status === 401 || err.status === 403)) {
        setPinError("Invalid Studio Dev PIN. Authentication was rejected.");
      } else {
        setPinError(
          "Unable to reach the Studio PIN service right now. Check the API connection and retry.",
        );
      }
    }
  };

  const studioProviderConflict = getProviderModeConflict(inferenceMode, byokConfig);

  const handleRunPlayground = async () => {
    if (!pgPrompt.trim() || pgStreaming) return;
    if (studioProviderConflict) {
      setPgError(studioProviderConflict.message);
      return;
    }
    setPgError(null);
    setSelectedTrace(null);
    setPgStreaming(true);
    setPgAnswer("");
    setPgCitations([]);
    setPgNodeEvents([]);
    setPgDone(null);
    setPgRawLog([]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChatEvents({
        payload: {
          collection_id: pgScope,
          question: pgPrompt.trim(),
          inference_mode: inferenceMode,
          rag_mode: pgRagMode,
          language_filter: pgLangFilter || null,
          doc_type_filter: pgDocTypeFilter || null,
        },
        extraHeaders: buildSafeByokHeaders(inferenceMode, byokConfig),
        signal: controller.signal,
        onEvent: (event) => {
          setPgRawLog((prev) => [...prev, event]);
          if (event.type === "node_status") {
            setPgNodeEvents((prev) => [...prev, event.payload]);
          } else if (event.type === "token") {
            setPgAnswer((prev) => prev + event.payload.delta);
          } else if (event.type === "citations") {
            setPgCitations(event.payload.sources);
          } else if (event.type === "done") {
            setPgDone(event.payload);
            void fetchStudioTraces(undefined, 30)
              .then(setTraces)
              .catch(() => {});
          } else if (event.type === "error") {
            setPgError(`[${event.payload.code}] ${event.payload.message}`);
          }
        },
      });
    } catch (err) {
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        setPgError(err instanceof Error ? err.message : "Failed to run Playground trace.");
      }
    } finally {
      setPgStreaming(false);
    }
  };

  const handleInspectChunks = async (docId: string) => {
    setKbError("");
    setLoadingChunks(true);
    try {
      const data = await fetchDocumentChunks(docId);
      setKbChunks(data);
    } catch (err) {
      setKbError(
        err instanceof ApiClientError && (err.status === 401 || err.status === 403)
          ? "Authentication required to inspect document chunks."
          : "Could not load document chunks. Check the API connection and retry.",
      );
    } finally {
      setLoadingChunks(false);
    }
  };

  const handleDeleteDocument = async (doc: DocumentRead) => {
    setKbError("");
    try {
      await deleteDocument(doc.collection_id, doc.doc_id);
      setKbDocuments((prev) => prev.filter((d) => d.doc_id !== doc.doc_id));
      if (kbChunks?.document.doc_id === doc.doc_id) {
        setKbChunks(null);
      }
      void fetchCollections()
        .then(setCollections)
        .catch(() => {});
      broadcastSyncEvent({
        type: "KB_UPDATED",
        collectionId: doc.collection_id,
        source: "studio",
      });
    } catch (err) {
      setKbError(
        err instanceof ApiClientError && (err.status === 401 || err.status === 403)
          ? "Authentication required to delete documents."
          : `Could not delete ${doc.filename}. Check the API connection and retry.`,
      );
    }
  };

  const [kbError, setKbError] = useState("");
  const handleCreateCollection = async (e: React.FormEvent) => {
    e.preventDefault();
    setKbError("");
    const trimmed = newColName.trim();
    if (trimmed.length < 2) return setKbError("Enter at least two characters.");
    const slug = trimmed
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .slice(0, 60);
    if (slug.length < 2) return setKbError("Include at least two English letters or numbers.");
    const created = await createCollection({
      id: slug,
      name: trimmed,
      description: newColDesc.trim(),
    });
    setCollections((prev) => [...prev, created]);
    setKbCollectionId(created.id);
    setNewColName("");
    setNewColDesc("");
    setShowCreateCol(false);
    broadcastSyncEvent({
      type: "KB_UPDATED",
      collectionId: created.id,
      source: "studio",
    });
  };

  const handleSeed = async () => {
    setKbError("");
    setIsSeeding(true);
    try {
      await seedCollections();
      await loadBootstrap();
      broadcastSyncEvent({ type: "KB_UPDATED", source: "studio" });
    } catch {
      setKbError("Could not load demos. Check the API connection and try again.");
    } finally {
      setIsSeeding(false);
    }
  };

  const handleExportFeedbackJsonl = () => {
    const lines = feedbackItems.map((item, idx) =>
      JSON.stringify({
        id: `fb_${idx + 1}_${item.feedback_id}`,
        collection: item.collection_id,
        language: "mixed",
        query_type: "factual",
        question: item.question,
        ground_truth_answer: item.answer,
        expected_citations: item.citations.map((c) => ({ doc_id: c.doc_id, page: c.page })),
        ground_truth_contexts: item.citations.map((c) => c.snippet),
        feedback_rating: item.rating,
        feedback_comment: item.comment,
      }),
    );
    downloadTextFile("feedback_calibration_export.jsonl", lines.join("\n") + "\n");
  };

  const refreshTracesManual = async () => {
    setTracesError(null);
    try {
      const latest = await fetchStudioTraces(undefined, 30);
      setTraces(latest);
    } catch (err) {
      setTracesError(
        err instanceof ApiClientError && (err.status === 401 || err.status === 403)
          ? "Authentication required to load traces."
          : "Could not refresh traces. Check the API connection and retry.",
      );
    }
  };

  const refreshHealth = async () => {
    setLoadingHealth(true);
    setHealthError(null);
    try {
      const h = await fetchStudioHealth();
      setHealth(h);
      setHealthStale(false);
    } catch (err) {
      const msg =
        err instanceof ApiClientError && (err.status === 401 || err.status === 403)
          ? "Authentication required to read Studio runtime health."
          : "Could not refresh runtime health. Check that the FastAPI backend is reachable and retry.";
      setHealthError(msg);
      setHealth((prev) => {
        if (prev) {
          setHealthStale(true);
        }
        return prev;
      });
    } finally {
      setLoadingHealth(false);
    }
  };

  if (checkingPin) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-canvas p-4 text-textPrimary">
        <div className="w-full max-w-sm rounded-2xl border border-borderSubtle bg-surface p-6 text-center shadow-2xl">
          <div className="mx-auto mb-3 inline-flex h-10 w-10 items-center justify-center rounded-xl bg-cloud/15 text-cloud">
            <Lock className="h-5 w-5" />
          </div>
          <p className="text-sm font-medium text-textPrimary">Verifying Studio session...</p>
        </div>
      </div>
    );
  }

  if (pinRequired && !pinAuthorized) {
    return (
      <div className="studio flex min-h-screen flex-col bg-canvas text-textPrimary">
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-borderSubtle bg-surface px-4 py-3">
          <div className="flex min-w-0 flex-wrap items-center gap-3">
            <Link
              href="/chat"
              className="inline-flex items-center gap-1.5 rounded-lg border border-borderSubtle bg-canvas px-2.5 py-1.5 text-xs font-medium text-textSecondary transition hover:border-sovereign/50 hover:text-textPrimary"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Back to Chat</span>
            </Link>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <Terminal className="h-4 w-4 text-sovereign" aria-hidden="true" />
                <h1 className="min-w-0 text-base font-semibold [overflow-wrap:anywhere]">Knowledge Base &amp; Public Studio</h1>
                <span className="rounded bg-sovereign/15 px-2 py-0.5 font-mono text-[10px] font-medium text-sovereign">
                  Read-only
                </span>
              </div>
              <p className="text-[11px] text-textSecondary">
                Public visitor view: authorized READY documents and your own sanitized traces.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setShowAdminPinForm((prev) => !prev)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-borderSubtle bg-canvas px-3 py-1.5 text-xs font-medium text-textSecondary hover:border-sovereign/50 hover:text-textPrimary"
          >
            <Lock className="h-3.5 w-3.5 text-sovereign" aria-hidden="true" />
            <span>{showAdminPinForm ? "Hide Admin PIN" : "Admin Unlock"}</span>
          </button>
        </header>

        {showAdminPinForm && (
          <div className="border-b border-borderSubtle bg-surface/80 px-4 py-3">
            <form
              onSubmit={(e) => void handlePinSubmit(e)}
              className="mx-auto flex max-w-2xl flex-wrap items-center gap-2"
            >
              <label htmlFor="studio-admin-pin" className="text-xs font-medium text-textSecondary">
                Developer Studio PIN:
              </label>
              <input
                id="studio-admin-pin"
                type="password"
                value={pinInput}
                onChange={(e) => setPinInput(e.target.value)}
                placeholder="Enter Studio PIN"
                className="min-w-0 max-w-full flex-1 basis-48 rounded-lg border border-borderSubtle bg-canvas px-3 py-1.5 font-mono text-xs text-textPrimary focus:border-sovereign focus:outline-none"
              />
              <button
                type="submit"
                className="rounded-lg bg-sovereign px-3.5 py-1.5 text-xs font-semibold text-white"
              >
                Unlock Studio
              </button>
              {pinError && (
                <p role="alert" className="w-full text-xs text-danger">
                  {pinError}
                </p>
              )}
            </form>
          </div>
        )}

        <main className="mx-auto grid w-full max-w-6xl flex-1 grid-cols-1 [overflow-wrap:anywhere] gap-4 p-4 lg:grid-cols-12">
          <section
            aria-label="Authorized documents"
            className="space-y-3 rounded-2xl border border-borderSubtle bg-surface p-4 lg:col-span-5"
          >
            <div className="flex flex-wrap items-center justify-between">
              <h2 className="text-sm font-semibold">Indexed Documents</h2>
              <span className="font-mono text-[11px] text-textSecondary">
                {publicOverview?.ready_document_count ?? publicDocs.length} READY
              </span>
            </div>
            {publicDocs.length === 0 ? (
              <p className="text-xs text-textSecondary">
                No indexed documents available in this public workspace scope.
              </p>
            ) : (
              <ul className="space-y-2">
                {publicDocs.map((doc) => (
                  <li key={doc.doc_id}>
                    <button
                      type="button"
                      onClick={() => {
                        void fetchPublicDocumentPreview(doc.doc_id)
                          .then(setPublicPreview)
                          .catch(() => {});
                      }}
                      className={`w-full rounded-xl border p-3 text-left transition ${
                        publicPreview?.doc_id === doc.doc_id
                          ? "border-sovereign bg-sovereign/5"
                          : "border-borderSubtle bg-canvas hover:border-sovereign/40"
                      }`}
                    >
                      <p className="text-xs font-semibold text-textPrimary">
                        {doc.filename}
                      </p>
                      <p className="mt-0.5 font-mono text-[10px] text-textSecondary">
                        {doc.collection_id} · {doc.page_count} pages · {doc.doc_type.toUpperCase()}
                      </p>
                    </button>
                  </li>
                ))}
              </ul>
            )}

            {publicOverview?.published_eval_summary && (
              <div className="rounded-xl border border-borderSubtle bg-canvas p-3 text-xs">
                <p className="font-semibold text-textPrimary">Published Evaluation Summary</p>
                <p className="mt-1 font-mono text-[11px] text-textSecondary">
                  Samples: {publicOverview.published_eval_summary.sample_count} · Pass rate:{" "}
                  {(publicOverview.published_eval_summary.pass_rate * 100).toFixed(1)}%
                </p>
              </div>
            )}
          </section>

          <section
            aria-label="Document preview and your sanitized traces"
            className="space-y-4 lg:col-span-7"
          >
            <div className="rounded-2xl border border-borderSubtle bg-surface p-4">
              <h2 className="text-sm font-semibold">
                {publicPreview ? `Document Preview: ${publicPreview.filename}` : "Document Preview"}
              </h2>
              {publicPreview && publicPreview.pages.length > 0 ? (
                <div className="mt-3 space-y-2.5">
                  {publicPreview.pages.map((pg, idx) => (
                    <article
                      key={`${pg.page_number}-${idx}`}
                      className="rounded-xl border border-borderSubtle bg-canvas p-3"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] text-textSecondary">
                        <span>{pg.section_header || pg.breadcrumb}</span>
                        <span>Page {pg.page_number}</span>
                      </div>
                      <p className="mt-1.5 whitespace-pre-wrap text-xs leading-relaxed text-textPrimary">
                        {pg.snippet}
                      </p>
                    </article>
                  ))}
                </div>
              ) : (
                <p className="mt-2 text-xs text-textSecondary">
                  Select an authorized document to inspect sanitized page excerpts.
                </p>
              )}
            </div>

            <div className="rounded-2xl border border-borderSubtle bg-surface p-4">
              <h2 className="text-sm font-semibold">Your Recent Traces (Sanitized)</h2>
              {publicTraces.length === 0 ? (
                <p className="mt-2 text-xs text-textSecondary">
                  Your session has no recorded execution traces yet. Ask a question in Chat to view
                  your own sanitized timing and tool summary here.
                </p>
              ) : (
                <ul className="mt-2 space-y-2">
                  {publicTraces.map((tr) => (
                    <li
                      key={tr.trace_id}
                      className="rounded-xl border border-borderSubtle bg-canvas p-3 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                        <span className="font-semibold text-textPrimary">{tr.intent_route}</span>
                        <span className="text-textSecondary">{tr.total_latency_ms} ms</span>
                      </div>
                      <p className="mt-1 font-mono text-[10px] text-textSecondary">
                        {tr.refusal_triggered ? "Declined" : tr.citation_count ? "With sources" : "No citations"}
                        {" · "}Collections searched: {tr.searched_collections?.join(", ") || "none recorded"}
                        {" · "}Sources: {tr.citation_count} · Tools:{" "}
                        {tr.tool_names?.join(", ") || "none recorded"} · Fallback:{" "}
                        {tr.fallback_applied ? "yes" : "no"}
                      </p>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </section>
        </main>
      </div>
    );
  }

  const activeReport: EvalReportPayload | null = evalReports[selectedReportIdx] ?? null;
  const activeAttempts: AttemptTraceRecord[] = selectedTrace
    ? selectedTrace.attempts
    : (pgDone?.attempts ?? []);

  return (
    <div className="studio flex h-dvh flex-col overflow-hidden bg-canvas text-textPrimary">
      {/* Studio Top Bar */}
      <header className="flex min-h-14 shrink-0 flex-wrap items-center justify-between gap-3 border-b border-borderSubtle bg-surface px-4 py-2">
        <div className="flex items-center gap-3">
          <Link
            href="/chat"
            className="inline-flex items-center gap-1.5 rounded-lg border border-borderSubtle bg-canvas px-2.5 py-1.5 text-xs font-medium text-textSecondary transition hover:border-sovereign/50 hover:text-textPrimary"
          >
            <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Back to Chat</span>
          </Link>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <Terminal className="h-4 w-4 text-sovereign" aria-hidden="true" />
              <span className="text-lg font-semibold tracking-tight">Developer Studio</span>
              <span className="hidden rounded bg-sovereign/15 px-1.5 py-0.5 font-mono text-[10px] text-sovereign sm:inline">
                Agentic RAG
              </span>
            </div>
            <p className="hidden text-[11px] text-textSecondary md:block">
              Live Observability, KB &amp; Eval Console - automatically synced with{" "}
              <code className="font-mono text-sovereign">/chat</code> sessions.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            aria-label="Provider Settings"
            onClick={() => setShowProviderDrawer(true)}
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] font-medium transition ${
              byokConfig?.enabled
                ? "border-sovereign/40 bg-sovereign/15 text-sovereign"
                : "border-borderSubtle bg-canvas text-textSecondary hover:border-sovereign/50 hover:text-textPrimary"
            }`}
          >
            <Sliders className="h-3 w-3 text-sovereign" aria-hidden="true" />
            <span>{byokConfig?.enabled ? `BYOK: ${byokConfig.provider}` : "Provider / BYOK"}</span>
          </button>

          <button
            type="button"
            onClick={() => setLiveSyncEnabled((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] font-medium transition ${
              liveSyncEnabled
                ? "border-sovereign/40 bg-sovereign/10 text-sovereign hover:bg-sovereign/20"
                : "border-borderSubtle bg-canvas text-textSecondary hover:text-textPrimary"
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                liveSyncEnabled ? "animate-pulse bg-sovereign" : "bg-slate-500"
              }`}
              aria-hidden="true"
            />
            <span>{liveSyncEnabled ? "Live Sync: ON" : "Live Sync: OFF"}</span>
          </button>

          <InferenceModeSwitch
            mode={inferenceMode}
            onChange={setStudioModePersisted}
            disabled={pgStreaming}
          />
        </div>
      </header>

      {/* 4 Crisp Studio Tabs */}
      <nav
        role="tablist"
        aria-label="Developer Studio tabs"
        className="flex shrink-0 items-center gap-1 overflow-x-auto border-b border-borderSubtle bg-surface/60 px-4 py-2"
      >
        {(
          [
            { id: "playground", label: "Live Playground & Trace Inspector", icon: Terminal },
            { id: "kb", label: "Knowledge Base & Chunks", icon: Database },
            { id: "eval", label: "Eval & Calibration Hub", icon: BarChart3 },
            { id: "health", label: "Runtime Health", icon: Activity },
          ] as const
        ).map((tab) => {
          const Icon = tab.icon;
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-label={tab.label}
              aria-selected={active}
              onClick={() => setActiveTab(tab.id)}
              className={`inline-flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                active
                  ? "bg-sovereign/10 text-sovereign"
                  : "text-textSecondary hover:bg-elevated/50 hover:text-textPrimary"
              }`}
            >
              <Icon
                className={`h-3.5 w-3.5 ${active ? "text-sovereign" : ""}`}
                aria-hidden="true"
              />
              <span>
                {
                  {
                    playground: "Playground",
                    kb: "Knowledge base",
                    eval: "Evaluation",
                    health: "Health",
                  }[tab.id]
                }
              </span>
            </button>
          );
        })}
      </nav>

      {/* Main Content + Auto-Hidden Evidence Drawer */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        <div className="min-w-0 flex-1 overflow-y-auto p-3 sm:p-5">
          {/* ==================== TAB 1: PLAYGROUND & TRACE INSPECTOR ==================== */}
          {activeTab === "playground" && (
            <div className="mx-auto grid max-w-7xl gap-5 lg:grid-cols-12">
              <div className="space-y-4 lg:col-span-8">
                {/* Query & Filter Bar */}
                <div className="rounded-xl border border-borderSubtle bg-surface p-4 space-y-3">
                  <div className="grid gap-2.5 sm:grid-cols-4">
                    <div>
                      <label className="mb-1 block text-xs font-medium text-textSecondary">
                        Retrieval mode
                      </label>
                      <select
                        aria-label="Playground RAG mode"
                        value={pgRagMode}
                        onChange={(e) => setPgRagMode(e.target.value as RagMode)}
                        className="w-full rounded-lg border border-borderSubtle bg-canvas px-2.5 py-1.5 text-xs text-textPrimary"
                      >
                        <option value="fast">Fast RAG</option>
                        <option value="agentic">Agentic Tools</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-medium text-textSecondary">
                        Collection Scope
                      </label>
                      <select
                        aria-label="Playground collection"
                        value={pgScope}
                        onChange={(e) => setPgScope(e.target.value)}
                        className="w-full rounded-lg border border-borderSubtle bg-canvas px-2.5 py-1.5 text-xs text-textPrimary"
                      >
                        <option value="auto">Automatic</option>
                        {collections.map((c) => (
                          <option key={c.id} value={c.id}>
                            {c.id}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-medium text-textSecondary">
                        Language
                      </label>
                      <select
                        aria-label="Language filter"
                        value={pgLangFilter}
                        onChange={(e) => setPgLangFilter(e.target.value as "" | LanguageCode)}
                        className="w-full rounded-lg border border-borderSubtle bg-canvas px-2.5 py-1.5 text-xs text-textPrimary"
                      >
                        <option value="">Any</option>
                        <option value="en">English</option>
                        <option value="ms">Bahasa Melayu</option>
                        <option value="mixed">Mixed</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-medium text-textSecondary">
                        File type
                      </label>
                      <select
                        aria-label="Document type filter"
                        value={pgDocTypeFilter}
                        onChange={(e) => setPgDocTypeFilter(e.target.value as "" | DocType)}
                        className="w-full rounded-lg border border-borderSubtle bg-canvas px-2.5 py-1.5 text-xs text-textPrimary"
                      >
                        <option value="">Any</option>
                        <option value="pdf">pdf</option>
                        <option value="docx">docx</option>
                        <option value="xlsx">xlsx</option>
                        <option value="csv">csv</option>
                        <option value="md">md</option>
                        <option value="txt">txt</option>
                        <option value="png">png (OCR)</option>
                        <option value="jpg">jpg (OCR)</option>
                      </select>
                    </div>
                  </div>

                  {studioProviderConflict && (
                    <div
                      role="alert"
                      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-amber-200"
                    >
                      <span>{studioProviderConflict.message}</span>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() =>
                            setStudioModePersisted(studioProviderConflict.recommendedMode)
                          }
                          className="rounded border border-warning/40 bg-canvas px-2 py-1 text-[11px] font-medium text-textPrimary"
                        >
                          Switch to {studioProviderConflict.recommendedLabel}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setByokConfig(null);
                            setPgError(null);
                          }}
                          className="rounded border border-borderSubtle bg-canvas px-2 py-1 text-[11px] text-textSecondary"
                        >
                          Disable custom provider
                        </button>
                      </div>
                    </div>
                  )}

                  {pgError && !studioProviderConflict && (
                    <div
                      role="alert"
                      className="rounded-lg border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-rose-200"
                    >
                      {pgError}
                    </div>
                  )}

                  <div className="flex gap-2">
                    <textarea
                      rows={3}
                      value={pgPrompt}
                      onChange={(e) => setPgPrompt(e.target.value)}
                      placeholder="Enter evaluation or debugging query..."
                      className="min-w-0 flex-1 resize-none rounded-lg border border-borderSubtle bg-canvas px-3 py-2 text-xs text-textPrimary focus:border-sovereign focus:outline-none"
                    />
                    {pgStreaming ? (
                      <button
                        type="button"
                        onClick={() => abortRef.current?.abort()}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-danger px-4 text-xs font-semibold text-white"
                      >
                        <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                        Stop
                      </button>
                    ) : (
                      <button
                        type="button"
                        disabled={Boolean(studioProviderConflict)}
                        onClick={() => void handleRunPlayground()}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-sovereign px-4 text-xs font-semibold text-white hover:bg-emerald-400 disabled:opacity-40"
                      >
                        <Play className="h-3.5 w-3.5" aria-hidden="true" />
                        Run Trace
                      </button>
                    )}
                  </div>
                </div>

                {/* Telemetry KPI Strip */}
                {(pgDone || selectedTrace) && (
                  <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
                    {[
                      {
                        label: "TTFT",
                        value: `${selectedTrace ? selectedTrace.ttft_ms : (pgDone?.ttft_ms ?? 0)}ms`,
                      },
                      {
                        label: "Total Latency",
                        value: `${(
                          (selectedTrace
                            ? selectedTrace.total_latency_ms
                            : (pgDone?.total_latency_ms ?? 0)) / 1000
                        ).toFixed(2)}s`,
                      },
                      {
                        label: "Prompt / Out Tok",
                        value: `${
                          selectedTrace ? selectedTrace.prompt_tokens : (pgDone?.prompt_tokens ?? 0)
                        } / ${
                          selectedTrace
                            ? selectedTrace.completion_tokens
                            : (pgDone?.completion_tokens ?? 0)
                        }`,
                      },
                      {
                        label: "Cache Hit Tok",
                        value: `${
                          selectedTrace
                            ? selectedTrace.cache_hit_tokens
                            : (pgDone?.cache_hit_tokens ?? 0)
                        }`,
                      },
                      {
                        label: "Routed Scope",
                        value:
                          selectedTrace?.collection_id || pgDone?.routed_collection_id || pgScope,
                      },
                    ].map((kpi) => (
                      <div
                        key={kpi.label}
                        className="rounded-lg border border-borderSubtle bg-surface p-2.5"
                      >
                        <p className="text-xs font-medium text-textSecondary">{kpi.label}</p>
                        <p className="mt-0.5 truncate font-mono text-xs font-semibold text-sovereign">
                          {kpi.value}
                        </p>
                      </div>
                    ))}
                  </div>
                )}

                {/* Non-Overwriting Attempt Waterfall */}
                <div className="rounded-xl border border-borderSubtle bg-surface p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <h2 className="text-[15px] font-semibold tracking-tight text-textPrimary">
                      {selectedTrace
                        ? `Persisted Trace: ${selectedTrace.trace_id}`
                        : "Execution timeline"}
                    </h2>
                    {selectedTrace && (
                      <button
                        type="button"
                        onClick={() => setSelectedTrace(null)}
                        className="font-mono text-[11px] text-sovereign hover:underline"
                      >
                        Back to Live Run
                      </button>
                    )}
                  </div>
                  <AttemptWaterfallPanel
                    attempts={activeAttempts}
                    nodeEvents={selectedTrace ? undefined : pgNodeEvents}
                  />
                </div>

                {/* Live Answer + Exact Citations */}
                {!selectedTrace && (pgAnswer || pgStreaming) && (
                  <div className="rounded-xl border border-borderSubtle bg-surface p-4 space-y-3">
                    <h3 className="text-[15px] font-semibold tracking-tight text-textPrimary">
                      Grounded Response ({pgCitations.length} Citations)
                    </h3>
                    <MarkdownAnswer
                      content={pgAnswer}
                      citations={pgCitations}
                      onSelectCitation={setSelectedCitation}
                      friendlyCitations={false}
                    />
                  </div>
                )}

                {/* Expandable Raw SSE Log */}
                {pgRawLog.length > 0 && !selectedTrace && (
                  <div className="rounded-xl border border-borderSubtle bg-surface">
                    <button
                      type="button"
                      onClick={() => setShowRawSse((v) => !v)}
                      className="flex w-full items-center justify-between px-4 py-2.5 font-mono text-xs text-textSecondary hover:text-textPrimary"
                    >
                      <span>Raw SSE JSON Log ({pgRawLog.length} frames)</span>
                      {showRawSse ? (
                        <ChevronDown className="h-4 w-4" aria-hidden="true" />
                      ) : (
                        <ChevronRight className="h-4 w-4" aria-hidden="true" />
                      )}
                    </button>
                    {showRawSse && (
                      <pre className="max-h-72 overflow-auto border-t border-borderSubtle bg-canvas p-3 font-mono text-[11px] text-emerald-200">
                        {JSON.stringify(pgRawLog, null, 2)}
                      </pre>
                    )}
                  </div>
                )}
              </div>

              {/* Right Column: Persisted Trace History */}
              <div className="rounded-xl border border-borderSubtle bg-surface p-4 lg:col-span-4">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-[15px] font-semibold tracking-tight text-textPrimary">
                    Recent traces ({traces.length})
                  </h2>
                  <button
                    type="button"
                    onClick={() => void refreshTracesManual()}
                    className="rounded p-1 text-textSecondary hover:bg-elevated hover:text-textPrimary"
                    aria-label="Refresh traces"
                  >
                    <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
                {tracesError && (
                  <p role="alert" className="mb-2 text-xs text-danger">
                    {tracesError}
                  </p>
                )}
                <div className="max-h-[600px] space-y-2 overflow-y-auto pr-1">
                  {traces.length === 0 ? (
                    <p className="py-6 text-center text-xs text-textSecondary">
                      No persisted traces yet.
                    </p>
                  ) : (
                    traces.map((tr) => {
                      const isHighlighted = highlightedTraceId === tr.trace_id;
                      return (
                        <button
                          key={tr.trace_id}
                          type="button"
                          onClick={() => {
                            setSelectedTrace(tr);
                            if (highlightedTraceId === tr.trace_id) {
                              setHighlightedTraceId(null);
                            }
                          }}
                          className={`w-full rounded-lg border p-2.5 text-left transition ${
                            selectedTrace?.trace_id === tr.trace_id
                              ? "border-sovereign bg-elevated"
                              : isHighlighted
                                ? "border-sovereign/70 bg-sovereign/10 ring-1 ring-sovereign/40"
                                : "border-borderSubtle bg-canvas/60 hover:border-slate-500"
                          }`}
                        >
                          <div className="flex items-start justify-between gap-2">
                            <p className="line-clamp-2 text-xs font-medium text-textPrimary">
                              {tr.question}
                            </p>
                            {isHighlighted && (
                              <span className="shrink-0 rounded bg-sovereign px-1.5 py-0.5 font-mono text-[9px] font-bold text-white">
                                NEW
                              </span>
                            )}
                          </div>
                          <div className="mt-1.5 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-textSecondary">
                            <span className="text-sovereign">{tr.inference_mode}</span>
                            {tr.intent_route && (
                              <span className="rounded bg-elevated px-1 text-indigo-300">
                                {tr.intent_route}
                              </span>
                            )}
                            {tr.fallback_applied && (
                              <span className="rounded bg-warning/15 px-1 text-warning">
                                fallback
                              </span>
                            )}
                            <span>{(tr.total_latency_ms / 1000).toFixed(2)}s</span>
                            <span>{tr.citation_count} cites</span>
                            <span>{tr.attempts.length} att</span>
                          </div>
                        </button>
                      );
                    })
                  )}
                </div>
              </div>
            </div>
          )}

          {/* ==================== TAB 2: KNOWLEDGE BASE & CHUNKS ==================== */}
          {activeTab === "kb" && (
            <div className="mx-auto grid max-w-7xl gap-5 lg:grid-cols-12">
              <div className="space-y-4 lg:col-span-5">
                <div className="rounded-xl border border-borderSubtle bg-surface p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <h2 className="text-[15px] font-semibold tracking-tight text-textPrimary">
                      Collections
                    </h2>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => setShowCreateCol((v) => !v)}
                        className="inline-flex items-center gap-1 rounded border border-borderSubtle bg-canvas px-2 py-1 text-[11px] text-textSecondary hover:text-textPrimary"
                      >
                        <FolderPlus className="h-3.5 w-3.5" aria-hidden="true" />
                        New
                      </button>
                      <button
                        type="button"
                        disabled={isSeeding}
                        onClick={() => void handleSeed()}
                        className="inline-flex items-center gap-1 rounded border border-sovereign/40 bg-sovereign/10 px-2 py-1 text-[11px] text-sovereign hover:bg-sovereign/20"
                      >
                        <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                        {isSeeding ? "Seeding..." : "Load demos"}
                      </button>
                    </div>
                  </div>

                  {showCreateCol && (
                    <form
                      onSubmit={(e) =>
                        void handleCreateCollection(e).catch(() =>
                          setKbError(
                            "Could not create this collection. Check the connection and choose a unique name.",
                          ),
                        )
                      }
                      className="space-y-2 rounded-lg border border-borderSubtle bg-canvas p-3"
                    >
                      <input
                        type="text"
                        value={newColName}
                        onChange={(e) => setNewColName(e.target.value)}
                        placeholder="Collection Name"
                        className="w-full rounded border border-borderSubtle bg-surface px-2.5 py-1.5 text-xs text-textPrimary"
                      />
                      <input
                        type="text"
                        value={newColDesc}
                        onChange={(e) => setNewColDesc(e.target.value)}
                        placeholder="Scope description"
                        className="w-full rounded border border-borderSubtle bg-surface px-2.5 py-1.5 text-xs text-textPrimary"
                      />
                      <button
                        type="submit"
                        className="rounded bg-sovereign px-3 py-1 text-xs font-semibold text-white"
                      >
                        Create Collection
                      </button>
                    </form>
                  )}

                  {kbError && (
                    <p role="alert" className="text-sm text-danger">
                      {kbError}
                    </p>
                  )}
                  {collections.length === 0 ? (
                    <p className="text-sm leading-6 text-textSecondary">
                      Create a collection for your files or load sample HR policies and IT runbooks.
                    </p>
                  ) : (
                    <select
                      aria-label="Knowledge Base collection"
                      value={kbCollectionId}
                      onChange={(e) => {
                        setKbCollectionId(e.target.value);
                        setKbChunks(null);
                      }}
                      className="w-full rounded-lg border border-borderSubtle bg-canvas px-3 py-2 text-xs text-textPrimary"
                    >
                      {collections.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.name} ({c.document_count} docs)
                        </option>
                      ))}
                    </select>
                  )}

                  {kbCollectionId && (
                    <DocumentUploader
                      collectionId={kbCollectionId}
                      onUploaded={(doc) => {
                        setKbDocuments((prev) => [
                          doc,
                          ...prev.filter((d) => d.doc_id !== doc.doc_id),
                        ]);
                        void fetchCollections().then(setCollections);
                        broadcastSyncEvent({
                          type: "KB_UPDATED",
                          collectionId: kbCollectionId,
                          source: "studio",
                        });
                      }}
                      onStatusUpdated={(doc) => {
                        setKbDocuments((prev) =>
                          prev.map((d) => (d.doc_id === doc.doc_id ? doc : d)),
                        );
                      }}
                    />
                  )}
                </div>

                {/* Indexed Documents List with Inspect + Delete */}
                <div className="rounded-xl border border-borderSubtle bg-surface p-4 space-y-2.5">
                  <h3 className="text-[15px] font-semibold tracking-tight text-textPrimary">
                    Documents ({kbDocuments.length})
                  </h3>
                  {kbDocuments.length === 0 ? (
                    <p className="py-4 text-center text-xs text-textSecondary">
                      No documents in this collection.
                    </p>
                  ) : (
                    kbDocuments.map((doc) => (
                      <div
                        key={doc.doc_id}
                        className={`flex items-center justify-between gap-2 rounded-lg border px-3 py-2.5 ${
                          kbChunks?.document.doc_id === doc.doc_id
                            ? "border-sovereign bg-elevated"
                            : "border-borderSubtle bg-canvas/60"
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => void handleInspectChunks(doc.doc_id)}
                          className="flex min-w-0 flex-1 items-center gap-2 text-left"
                        >
                          <FileText
                            className="h-4 w-4 shrink-0 text-sovereign"
                            aria-hidden="true"
                          />
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5">
                              <span
                                className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase ${
                                  doc.doc_type === "xlsx" || doc.doc_type === "csv"
                                    ? "bg-amber-500/15 text-amber-300"
                                    : doc.doc_type === "png" || doc.doc_type === "jpg"
                                      ? "bg-sky-500/15 text-sky-300"
                                      : doc.doc_type === "docx"
                                        ? "bg-indigo-500/15 text-indigo-300"
                                        : "bg-sovereign/15 text-sovereign"
                                }`}
                              >
                                {doc.doc_type === "png" || doc.doc_type === "jpg"
                                  ? `${doc.doc_type}/OCR`
                                  : doc.doc_type}
                              </span>
                              <p className="truncate text-xs font-medium text-textPrimary">
                                {doc.filename}
                              </p>
                            </div>
                            <p className="font-mono text-[10px] text-textSecondary">
                              {doc.status} · {doc.language.toUpperCase()} · {doc.page_count}p ·{" "}
                              {doc.chunk_count} chunks
                            </p>
                          </div>
                        </button>
                        <button
                          type="button"
                          aria-label={`Delete ${doc.filename}`}
                          onClick={() => void handleDeleteDocument(doc)}
                          className="rounded p-1.5 text-textSecondary hover:bg-danger/15 hover:text-danger"
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        </button>
                      </div>
                    ))
                  )}
                </div>
              </div>

              {/* Right Column: Live ParentChunk & ChildChunk + Breadcrumb Inspector */}
              <div className="rounded-xl border border-borderSubtle bg-surface p-4 lg:col-span-7">
                <h2 className="mb-3 text-[15px] font-semibold tracking-tight text-textPrimary">
                  Chunk inspector
                </h2>
                {loadingChunks ? (
                  <p className="py-10 text-center font-mono text-xs text-textSecondary">
                    Loading hierarchical chunks...
                  </p>
                ) : !kbChunks ? (
                  <p className="rounded-lg border border-dashed border-borderSubtle bg-canvas/50 py-12 text-center text-xs text-textSecondary">
                    Select a ready document to see how Docling and RapidOCR split it into parent and
                    child chunks.
                  </p>
                ) : (
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-borderSubtle bg-canvas/70 px-3 py-2 font-mono text-xs">
                      <span className="font-semibold text-textPrimary">
                        {kbChunks.document.filename}
                      </span>
                      <span className="text-sovereign">
                        {kbChunks.parent_count} Parents · {kbChunks.child_count} Children
                      </span>
                    </div>

                    <div className="max-h-[580px] space-y-3 overflow-y-auto pr-1">
                      {kbChunks.chunks.map((view) => (
                        <div
                          key={view.parent.parent_id}
                          className="rounded-xl border border-borderSubtle bg-canvas/70 p-3.5 space-y-2.5"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="font-mono text-[11px] font-semibold text-sovereign">
                              {view.parent.parent_id}
                            </span>
                            <span className="font-mono text-[10px] text-textSecondary">
                              Page {view.parent.page_number} · {view.parent.token_count} tok
                            </span>
                          </div>
                          <div className="flex items-center gap-1.5 text-[11px] text-teal-300">
                            <Layers className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                            <span>{view.parent.breadcrumb}</span>
                          </div>
                          <pre className="whitespace-pre-wrap rounded-lg bg-surface p-2.5 text-xs leading-relaxed text-textPrimary">
                            {view.parent.content}
                          </pre>
                          <div className="space-y-1.5 border-t border-borderSubtle/60 pt-2">
                            <p className="text-xs font-medium text-textSecondary">
                              ChildChunks Indexed in Qdrant ({view.children.length})
                            </p>
                            {view.children.map((ch) => (
                              <div
                                key={ch.child_id}
                                className="rounded border border-borderSubtle/60 bg-elevated/50 p-2 font-mono text-[11px] text-textSecondary"
                              >
                                <span className="text-indigo-300">{ch.child_id}</span>
                                <p className="mt-1 line-clamp-3 font-sans text-textPrimary">
                                  {ch.content}
                                </p>
                              </div>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ==================== TAB 3: EVAL & CALIBRATION HUB ==================== */}
          {activeTab === "eval" && (
            <div className="mx-auto max-w-7xl space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-sm font-semibold text-textPrimary">
                    3-Judge Hybrid Evaluation &amp; Confidence Cascade Reports
                  </h2>
                  <p className="text-xs text-textSecondary">
                    Comparing LocalNLIVerifier ($0 ONNX) vs TypeSafeJEVEvaluator (System-1) vs
                    DeepSeekLLMJudge (System-2) vs ConfidenceCascadeEvaluator.
                  </p>
                </div>
                {evalReports.length > 0 && (
                  <select
                    aria-label="Select evaluation report"
                    value={selectedReportIdx}
                    onChange={(e) => setSelectedReportIdx(Number(e.target.value))}
                    className="rounded-lg border border-borderSubtle bg-surface px-3 py-1.5 font-mono text-xs text-textPrimary"
                  >
                    {evalReports.map((rep, idx) => (
                      <option key={rep.report_file ?? idx} value={idx}>
                        {rep.report_file ?? `Report ${idx + 1}`} ({rep.sample_count} samples)
                      </option>
                    ))}
                  </select>
                )}
              </div>

              {!activeReport ? (
                <div className="rounded-xl border border-dashed border-borderSubtle bg-surface/60 p-8 text-center">
                  <p className="text-sm font-medium text-textPrimary">
                    No benchmark JSON reports found in `eval/reports/` yet.
                  </p>
                  <p className="mt-1 font-mono text-xs text-textSecondary">
                    Run `python -m eval_harness.runner --dataset datasets/golden_dataset.jsonl` to
                    populate charts here automatically.
                  </p>
                </div>
              ) : (
                <>
                  {/* High-Level Cascade & Agreement KPI Cards */}
                  <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    <div className="rounded-xl border border-borderSubtle bg-surface p-4">
                      <p className="text-xs font-medium text-textSecondary">Samples x Runs</p>
                      <p className="mt-1 font-mono text-xl font-bold text-textPrimary">
                        {activeReport.sample_count} x {activeReport.runs_per_sample}
                      </p>
                    </div>
                    <div className="rounded-xl border border-borderSubtle bg-surface p-4">
                      <p className="text-xs font-medium text-textSecondary">
                        Inter-Judge Cohen&apos;s Kappa
                      </p>
                      <p className="mt-1 font-mono text-xl font-bold text-sovereign">
                        {activeReport.cohens_kappa !== null
                          ? activeReport.cohens_kappa.toFixed(4)
                          : "N/A"}
                      </p>
                    </div>
                    <div className="rounded-xl border border-borderSubtle bg-surface p-4">
                      <p className="text-xs font-medium text-textSecondary">
                        Cascade Escalation Rate
                      </p>
                      <p className="mt-1 font-mono text-xl font-bold text-indigo-300">
                        {activeReport.cascade_stats
                          ? `${(activeReport.cascade_stats.escalation_rate * 100).toFixed(1)}%`
                          : "N/A"}
                      </p>
                    </div>
                    <div className="rounded-xl border border-borderSubtle bg-surface p-4">
                      <p className="text-xs font-medium text-textSecondary">Cascade Cost Savings</p>
                      <p className="mt-1 font-mono text-xl font-bold text-sovereign">
                        {activeReport.cascade_stats
                          ? `${activeReport.cascade_stats.cost_savings_pct.toFixed(1)}%`
                          : "N/A"}
                      </p>
                    </div>
                  </div>

                  {/* Side-by-Side Judge Comparison Table */}
                  <div className="overflow-x-auto rounded-xl border border-borderSubtle bg-surface">
                    <table className="min-w-full divide-y divide-borderSubtle text-left text-xs">
                      <thead className="bg-elevated/80 text-xs font-medium text-textSecondary">
                        <tr>
                          <th className="px-3.5 py-2.5">Judge</th>
                          <th className="px-3.5 py-2.5">Pass Rate</th>
                          <th className="px-3.5 py-2.5">Faithfulness</th>
                          <th className="px-3.5 py-2.5">Relevancy</th>
                          <th className="px-3.5 py-2.5">Context</th>
                          <th className="px-3.5 py-2.5">P50 Latency</th>
                          <th className="px-3.5 py-2.5">Cost ($)</th>
                          <th className="px-3.5 py-2.5">StdDev (sigma)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-borderSubtle/70 font-mono">
                        {activeReport.judge_summaries.map((s) => (
                          <tr key={s.judge_name} className="hover:bg-elevated/40">
                            <td className="px-3.5 py-2.5 font-semibold text-textPrimary">
                              {s.judge_name}
                            </td>
                            <td className="px-3.5 py-2.5 text-sovereign">
                              {(s.pass_rate * 100).toFixed(1)}%
                            </td>
                            <td className="px-3.5 py-2.5">{s.mean_faithfulness.toFixed(3)}</td>
                            <td className="px-3.5 py-2.5">{s.mean_answer_relevancy.toFixed(3)}</td>
                            <td className="px-3.5 py-2.5">
                              {(s.mean_context_precision ?? s.mean_context_recall).toFixed(3)}
                            </td>
                            <td className="px-3.5 py-2.5">{s.p50_latency_ms.toFixed(1)}ms</td>
                            <td className="px-3.5 py-2.5">${s.total_cost_usd.toFixed(6)}</td>
                            <td className="px-3.5 py-2.5">{s.mean_score_stddev.toFixed(5)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}

              {/* User Feedback Turns Ready for Golden Dataset Export */}
              <div className="rounded-xl border border-borderSubtle bg-surface p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-[15px] font-semibold tracking-tight text-textPrimary">
                      User Feedback Calibration Queue ({feedbackItems.length})
                    </h3>
                    <p className="text-xs text-textSecondary">
                      Rated turns collected from /chat ready to append to `golden_dataset.jsonl`.
                    </p>
                  </div>
                  <button
                    type="button"
                    disabled={feedbackItems.length === 0}
                    onClick={handleExportFeedbackJsonl}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-sovereign px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-400 disabled:opacity-40"
                  >
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    Export golden_dataset.jsonl
                  </button>
                </div>

                {feedbackItems.length === 0 ? (
                  <p className="py-4 text-center text-xs text-textSecondary">
                    No 👍/👎 feedback recorded yet. Rate answers in /chat to collect calibration
                    samples.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {feedbackItems.map((fb) => (
                      <div
                        key={fb.feedback_id}
                        className="flex items-start justify-between gap-3 rounded-lg border border-borderSubtle bg-canvas/60 p-3 text-xs"
                      >
                        <div className="min-w-0 space-y-1">
                          <p className="font-medium text-textPrimary">{fb.question}</p>
                          <p className="line-clamp-2 text-textSecondary">{fb.answer}</p>
                        </div>
                        <span
                          className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                            fb.rating === "up"
                              ? "bg-sovereign/20 text-sovereign"
                              : "bg-danger/20 text-danger"
                          }`}
                        >
                          {fb.rating === "up" ? (
                            <ThumbsUp className="h-3 w-3" aria-hidden="true" />
                          ) : (
                            <ThumbsDown className="h-3 w-3" aria-hidden="true" />
                          )}
                          {fb.rating.toUpperCase()}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ==================== TAB 4: RUNTIME HEALTH ==================== */}
          {activeTab === "health" && (
            <div className="mx-auto max-w-5xl space-y-5">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Shield className="h-5 w-5 text-sovereign" aria-hidden="true" />
                  <h2 className="text-sm font-semibold text-textPrimary">
                    Sovereign Runtime Health &amp; Provider Configuration
                  </h2>
                </div>
                <button
                  type="button"
                  disabled={loadingHealth}
                  onClick={() => void refreshHealth()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-borderSubtle bg-surface px-3 py-1.5 text-xs text-textSecondary hover:text-textPrimary"
                >
                  <RefreshCw
                    className={`h-3.5 w-3.5 ${loadingHealth ? "animate-spin" : ""}`}
                    aria-hidden="true"
                  />
                  Refresh
                </button>
              </div>

              {loadingHealth && !health && (
                <div
                  role="status"
                  className="rounded-xl border border-borderSubtle bg-surface p-8 text-center text-xs text-textSecondary"
                >
                  Checking runtime health and configured providers...
                </div>
              )}

              {!health && healthError && !loadingHealth && (
                <div
                  role="alert"
                  className="space-y-3 rounded-xl border border-danger/40 bg-danger/10 p-6 text-center text-xs text-rose-200"
                >
                  <p className="font-semibold text-danger">Runtime health unavailable</p>
                  <p>{healthError}</p>
                  <button
                    type="button"
                    onClick={() => void refreshHealth()}
                    className="rounded-lg border border-danger/40 bg-surface px-3 py-1.5 text-xs font-medium text-textPrimary hover:bg-elevated"
                  >
                    Retry health check
                  </button>
                </div>
              )}

              {health && healthStale && healthError && (
                <div
                  role="alert"
                  className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-warning/40 bg-warning/10 px-4 py-2.5 text-xs text-amber-200"
                >
                  <span>
                    <strong>Stale data:</strong> Showing last successful health snapshot.{" "}
                    {healthError}
                  </span>
                  <button
                    type="button"
                    disabled={loadingHealth}
                    onClick={() => void refreshHealth()}
                    className="rounded-md border border-warning/40 bg-surface px-2.5 py-1 text-[11px] font-medium text-textPrimary hover:bg-elevated"
                  >
                    Retry
                  </button>
                </div>
              )}

              {health && (
                <>
                  <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
                    {Object.entries(health.checks).map(([service, state]) => {
                      const ok = state === "ok" || state === "configured";
                      return (
                        <div
                          key={service}
                          className="rounded-xl border border-borderSubtle bg-surface p-4"
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-mono text-[11px] uppercase text-textSecondary">
                              {service}
                            </span>
                            {ok ? (
                              <CheckCircle2 className="h-4 w-4 text-sovereign" aria-hidden="true" />
                            ) : (
                              <XCircle className="h-4 w-4 text-warning" aria-hidden="true" />
                            )}
                          </div>
                          <p
                            className={`mt-2 font-mono text-xs font-semibold ${
                              ok ? "text-sovereign" : "text-warning"
                            }`}
                          >
                            {state}
                          </p>
                        </div>
                      );
                    })}
                  </div>

                  <div className="rounded-xl border border-borderSubtle bg-surface p-4">
                    <h3 className="mb-3 text-[15px] font-semibold tracking-tight text-textPrimary">
                      Active Runtime Parameters (v{health.app_version})
                    </h3>
                    <dl className="grid gap-3 font-mono text-xs sm:grid-cols-2">
                      {Object.entries(health.runtime).map(([k, v]) => {
                        const formatted = Array.isArray(v)
                          ? v
                              .map((item) => {
                                if (item && typeof item === "object") {
                                  const obj = item as Record<string, unknown>;
                                  const id = String(obj.engine ?? obj.id ?? obj.name ?? "");
                                  const status = obj.status ? ` (${String(obj.status)})` : "";
                                  return id ? `${id}${status}` : JSON.stringify(obj);
                                }
                                return String(item);
                              })
                              .join(", ")
                          : v && typeof v === "object"
                            ? JSON.stringify(v)
                            : String(v);
                        return (
                          <div
                            key={k}
                            className="flex items-center justify-between gap-2 rounded-lg border border-borderSubtle/60 bg-canvas/60 px-3 py-2"
                          >
                            <dt className="shrink-0 text-textSecondary">{k}</dt>
                            <dd
                              className="truncate text-right text-textPrimary"
                              title={formatted}
                            >
                              {formatted}
                            </dd>
                          </div>
                        );
                      })}
                    </dl>
                  </div>
                </>
              )}
            </div>
          )}
        </div>

        {/* Auto-Hidden Evidence Drawer (Technical IDs shown in /studio) */}
        <AutoHideEvidenceDrawer
          citation={selectedCitation}
          onClose={() => setSelectedCitation(null)}
          showTechnicalIds={true}
        />
      </div>

      <ProviderSettingsDrawer
        open={showProviderDrawer}
        onClose={() => setShowProviderDrawer(false)}
        currentConfig={byokConfig}
        quotaStatus={quotaStatus}
        inferenceMode={inferenceMode}
        onApply={(cfg) => {
          setByokConfig(cfg);
          setPgError(null);
          if (cfg?.enabled) {
            const targetMode: InferenceMode = isByokLocal(cfg) ? "LOCAL_ONPREM" : "CLOUD_API";
            if (targetMode !== inferenceMode) {
              setStudioModePersisted(targetMode);
            }
          }
          void fetchProviderQuota(cfg)
            .then((q) => {
              if (q && typeof q.hourly_limit === "number") {
                setQuotaStatus(q);
              }
            })
            .catch(() => {});
        }}
      />
    </div>
  );
}
