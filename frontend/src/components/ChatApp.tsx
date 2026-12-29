"use client";

import {
  AlertCircle,
  AlertTriangle,
  ArrowUpRight,
  Check,
  ChevronDown,
  ChevronUp,
  CloudLightning,
  Copy,
  FileText,
  FolderOpen,
  HelpCircle,
  Layers,
  Loader2,
  Menu,
  MessageSquare,
  PanelLeftClose,
  PanelLeftOpen,
  Pencil,
  Plus,
  RefreshCw,
  Search,
  ArrowUp,
  BrainCircuit,
  Zap,
  Settings2,
  Paperclip,
  BookOpen,
  Github,
  ShieldCheck,
  Square,
  Terminal,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  X,
} from "lucide-react";
import { Signup, Welcome, Suggestions } from "./Welcome";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AutoHideEvidenceDrawer } from "@/components/AutoHideEvidenceDrawer";
import { DocumentUploader } from "@/components/DocumentUploader";
import { formatFriendlyDocLabel, MarkdownAnswer } from "@/components/MarkdownAnswer";
import { resolveTurnOutcome, shouldShowNoVerifiedMatchesCard } from "@/lib/turn-outcome";
import { ProviderSettingsDrawer } from "@/components/ProviderSettingsDrawer";
import {
  ApiClientError,
  deleteSession,
  fetchAllSessions,
  fetchCollectionDocuments,
  fetchCollections,
  fetchProviderPresets,
  fetchProviderQuota,
  fetchRuntimeCapabilities,
  fetchSessionMessages,
  fetchWorkspaceDiscovery,
  renameSession,
  seedCollections,
  submitMessageFeedback,
} from "@/lib/api-client";
import {
  buildSafeByokHeaders,
  getProviderModeConflict,
  isByokLocal,
  resolveInitialInferenceMode,
} from "@/lib/inference-mode";
import { streamChatEvents } from "@/lib/sse-client";
import { createClientTurnTimer, type ClientTurnMetrics } from "@/lib/stream-metrics";
import {
  broadcastSyncEvent,
  readPersistedInferenceMode,
  subscribeSyncEvents,
  writePersistedInferenceMode,
} from "@/lib/sync-channel";
import type {
  AttemptTraceRecord,
  ChatSessionRead,
  CitationItem,
  CitationMode,
  CollectionRead,
  DocumentRead,
  ErrorEventPayload,
  InferenceMode,
  IntentRoute,
  LanguageCode,
  NodeStatusEventPayload,
  RagMode,
  RateLimitQuotaStatus,
  ResponseSegment,
  RuntimeCapabilities,
  SessionBYOKConfig,
  StreamTurnStatus,
  WorkspaceDiscoveryResponse,
} from "@/types/api";

const LAST_SESSION_STORAGE_KEY = "sovereign_rag_last_session_id";

interface ChatTurn {
  id: string;
  persistedMessageId?: string;
  traceId?: string;
  role: "user" | "assistant";
  content: string;
  citations: CitationItem[];
  citationMode?: CitationMode;
  requestedScope?: string;
  routedCollectionName?: string;
  searchedCollections?: string[];
  searchedCollectionNames?: string[];
  fallbackApplied?: boolean;
  intentRoute?: IntentRoute;
  conversationAction?: string | null;
  refusalReason?: string | null;
  responseProvenance?: string;
  segments?: ResponseSegment[];
  detectedLanguage?: LanguageCode;
  attempts?: AttemptTraceRecord[];
  agentTrace?: NodeStatusEventPayload[];
  totalLatencyMs?: number;
  clientMetrics?: ClientTurnMetrics;
  retriesUsed?: number;
  streamStatus?: StreamTurnStatus;
  refusalTriggered?: boolean;
  stoppedByUser?: boolean;
  errorBanner?: ErrorEventPayload | null;
  feedbackRating?: "up" | "down" | null;
}

interface SlashCommandOption {
  command: string;
  label: string;
  description: string;
}

const SLASH_COMMANDS: SlashCommandOption[] = [
  { command: "/hr", label: "/hr", description: "Scope to Malaysian Enterprise Policy (HR & PDPA)" },
  { command: "/it", label: "/it", description: "Scope to IT Infrastructure SOPs (NVMe & DR)" },
  { command: "/auto", label: "/auto", description: "Auto-route across all collections" },
  { command: "/local", label: "/local", description: "Switch to Private Local Mode (On-Prem)" },
  { command: "/cloud", label: "/cloud", description: "Switch to Fast Cloud Mode (DeepSeek)" },
  { command: "/compare", label: "/compare", description: "Compare two policies, tiers, or specs" },
];

const STARTERS_BY_SCOPE: Record<string, Array<{ title: string; prompt: string }>> = {
  auto: [
    {
      title: "Overtime claims",
      prompt: "How do I claim overtime for working on a public holiday?",
    },
    {
      title: "Disaster recovery",
      prompt: "What are the RPO and RTO targets for Tier-1 Critical workloads?",
    },
    {
      title: "Data privacy",
      prompt: "Which inference mode is permitted for CONFIDENTIAL NRIC/salary records under PDPA?",
    },
    {
      title: "Compare specs",
      prompt:
        "Compare the capacity and max case temperature of Boot-M2-Enterprise-480 versus Enterprise-NVMe-U2-3840.",
    },
  ],
  malaysian_enterprise_policy: [
    {
      title: "Overtime Claim (BM-EN)",
      prompt: "Apa prosedur tuntutan OT kalau kerja public holiday?",
    },
    {
      title: "PDPA Data Tiers",
      prompt: "Which inference mode is permitted for CONFIDENTIAL NRIC/salary records under PDPA?",
    },
    {
      title: "Outstation Travel Allowances",
      prompt: "Berapakah elaun makan, hotel, dan perbatuan mileage bagi perjalanan luar kawasan?",
    },
    {
      title: "PDPA Section 12B Deadline",
      prompt:
        "What is the notification deadline under PDPA Section 12B for a personal data breach?",
    },
  ],
  it_infra_sops: [
    {
      title: "Tier-1 RPO & RTO",
      prompt: "What are the RPO and RTO targets for Tier-1 Critical workloads?",
    },
    {
      title: "NVMe Error ERR_NVME_0x04",
      prompt: "What does error code ERR_NVME_0x04 indicate and how should engineers resolve it?",
    },
    {
      title: "Hot-Swap Safety Checks",
      prompt:
        "List the three mandatory safety pre-conditions before hot-swapping a failed U.2 NVMe bay.",
    },
    {
      title: "STONITH Quorum Fencing",
      prompt: "Explain STONITH quorum fencing and post-failover /ready verification steps.",
    },
  ],
};

const GENERIC_CUSTOM_STARTERS: Array<{ title: string; prompt: string }> = [
  {
    title: "Summarize key topics",
    prompt: "Summarize the main topics and key sections in these documents.",
  },
  {
    title: "Key numbers & tables",
    prompt: "List the key figures, limits, or tabular values found in these documents.",
  },
  {
    title: "Main requirements",
    prompt: "What are the mandatory rules, procedures, or requirements documented here?",
  },
  {
    title: "Compare sections",
    prompt: "Compare the key differences between the main policies or options in this collection.",
  },
];

function friendlyCollectionName(col: CollectionRead): string {
  if (col.id === "malaysian_enterprise_policy") {
    return "HR & Enterprise Policies";
  }
  if (col.id === "it_infra_sops") {
    return "IT Infrastructure SOPs";
  }
  return col.name;
}

function mapNodeToStreamStatus(nodeName: string): StreamTurnStatus {
  const key = nodeName.toLowerCase();
  if (key.includes("router")) return "routing";
  if (key.includes("rewriter") || key.includes("retriever") || key.includes("reranker")) {
    return "retrieving";
  }
  if (key.includes("grader")) return "grading";
  if (key.includes("generator") || key.includes("refusal")) return "generating";
  return "retrieving";
}

function translateNodeToFriendlyStatus(
  nodes: NodeStatusEventPayload[],
  activeScopeLabel: string,
): string {
  if (nodes.length === 0) {
    return "Understanding your question...";
  }
  const latest = nodes[nodes.length - 1];
  const key = latest.node.toLowerCase();
  const routedName =
    typeof latest.metadata?.routed_collection_name === "string" &&
    latest.metadata.routed_collection_name.trim()
      ? latest.metadata.routed_collection_name
      : activeScopeLabel;

  if (key.startsWith("tool:")) {
    const toolName = latest.node.slice(5);
    return `Running tool: ${toolName}...`;
  }
  if (key.includes("agentplanner")) {
    return "Planning next research tool step...";
  }
  if (key.includes("router")) {
    if (latest.metadata?.route === "explain_previous") {
      return "Reviewing your previous verified answer...";
    }
    return `Routing to ${routedName}...`;
  }
  if (key.includes("rewriter")) {
    return "Refining search terms for better coverage...";
  }
  if (key.includes("retriever")) {
    return latest.metadata?.fallback_applied
      ? "Checking additional collections..."
      : `Searching ${routedName} documents...`;
  }
  if (key.includes("reranker")) {
    return "Reading the most relevant sections...";
  }
  if (key.includes("grader")) {
    return latest.status === "retrying"
      ? "Checking additional collections..."
      : "Verifying supporting evidence...";
  }
  if (key.includes("generator")) {
    return "Writing answer and verifying exact citations...";
  }
  if (key.includes("refusal")) {
    return "Confirming document coverage...";
  }
  return "Searching workspace documents...";
}

function joinNames(names: string[], conjunction: string): string {
  const clean = names.map((n) => n.trim()).filter(Boolean);
  if (clean.length === 0) return "";
  if (clean.length === 1) return clean[0];
  if (clean.length === 2) return `${clean[0]} ${conjunction} ${clean[1]}`;
  return `${clean.slice(0, -1).join(", ")}, ${conjunction} ${clean[clean.length - 1]}`;
}

function buildLocalizedRefusalWarning(turn: ChatTurn): string {
  const checkedNames =
    turn.searchedCollectionNames && turn.searchedCollectionNames.length > 0
      ? turn.searchedCollectionNames
      : turn.routedCollectionName
        ? [turn.routedCollectionName]
        : [];
  const lang: LanguageCode = turn.detectedLanguage ?? "en";

  if (lang === "ms") {
    const scopeMs =
      checkedNames.length > 0 ? joinNames(checkedNames, "dan") : "dokumen ruang kerja anda";
    return `Telah menyemak ${scopeMs}: 0 padanan disahkan ditemui. Tiada andaian luar ditambah.`;
  }
  if (lang === "mixed") {
    const scopeMs =
      checkedNames.length > 0 ? joinNames(checkedNames, "dan") : "dokumen ruang kerja anda";
    return `Telah menyemak ${scopeMs}: 0 padanan disahkan ditemui (0 verified matches; no external assumptions added).`;
  }
  const scopeEn =
    checkedNames.length > 0 ? joinNames(checkedNames, "and") : "your workspace documents";
  return `Checked ${scopeEn}: 0 verified matches found. No external assumptions were added.`;
}

function computeTopRerankerScore(turn: ChatTurn): number | null {
  let maxScore: number | null = null;
  if (turn.attempts) {
    for (const att of turn.attempts) {
      for (const cand of att.reranker_candidates) {
        if (maxScore === null || cand.score > maxScore) {
          maxScore = cand.score;
        }
      }
    }
  }
  if (maxScore === null && turn.agentTrace) {
    for (const step of turn.agentTrace) {
      const score = step.metadata?.top_score;
      if (typeof score === "number" && (maxScore === null || score > maxScore)) {
        maxScore = score;
      }
    }
  }
  if (maxScore === null && turn.citations.length > 0) {
    maxScore = turn.citations[0].score;
  }
  return maxScore;
}

function extractRewrittenQueries(turn: ChatTurn): string[] {
  const seen = new Set<string>();
  const results: string[] = [];
  if (turn.attempts) {
    for (const att of turn.attempts) {
      for (const q of att.rewritten_queries) {
        const trimmed = q.trim();
        if (trimmed && !seen.has(trimmed)) {
          seen.add(trimmed);
          results.push(trimmed);
        }
      }
    }
  }
  if (turn.agentTrace) {
    for (const step of turn.agentTrace) {
      const raw = step.metadata?.rewritten_queries;
      if (Array.isArray(raw)) {
        for (const q of raw) {
          if (typeof q === "string" && q.trim() && !seen.has(q.trim())) {
            seen.add(q.trim());
            results.push(q.trim());
          }
        }
      }
    }
  }
  return results;
}

function buildCollapsedTraceLabel(turn: ChatTurn): string {
  const sourceCount = turn.citations.length;
  const sourceWord = sourceCount === 1 ? "source" : "sources";
  const checkedNames =
    turn.searchedCollectionNames && turn.searchedCollectionNames.length > 0
      ? turn.searchedCollectionNames
      : turn.routedCollectionName
        ? [turn.routedCollectionName]
        : [];

  const outcome = resolveTurnOutcome(turn);
  if (outcome === "grounded_transform") {
    return sourceCount > 0
      ? `Explained previous answer · Verified (${sourceCount} ${sourceWord})`
      : "Explained previous answer";
  }
  if (
    outcome === "social" ||
    outcome === "product_metadata" ||
    outcome === "clarification" ||
    outcome === "out_of_scope" ||
    outcome === "security_refusal"
  ) {
    return "Direct response";
  }
  if (outcome === "budget_exhausted") {
    return "Budget limit reached";
  }
  if (turn.intentRoute === "direct") {
    return "Direct response";
  }
  if (turn.fallbackApplied || checkedNames.length > 1) {
    const count = Math.max(checkedNames.length, turn.searchedCollections?.length ?? 2);
    return outcome === "no_verified_matches"
      ? `Checked ${count} collections · 0 verified matches`
      : `Checked ${count} collections · Fallback applied`;
  }
  const scopeLabel = checkedNames[0] || "Workspace";
  if (outcome === "no_verified_matches") {
    return `Searched ${scopeLabel} · 0 verified matches`;
  }
  if (outcome === "retrieved_references") {
    return `Searched ${scopeLabel} · Retrieved references (${sourceCount} ${sourceWord})`;
  }
  return sourceCount > 0
    ? `Searched ${scopeLabel} · Verified (${sourceCount} ${sourceWord})`
    : `Searched ${scopeLabel}`;
}

function groupSessionsByDate(sessions: ChatSessionRead[]): Array<{
  label: string;
  items: ChatSessionRead[];
}> {
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const sevenDaysAgo = startOfToday - 7 * 24 * 60 * 60 * 1000;

  const today: ChatSessionRead[] = [];
  const prev7Days: ChatSessionRead[] = [];
  const older: ChatSessionRead[] = [];

  for (const s of sessions) {
    const ts = new Date(s.created_at).getTime();
    if (Number.isNaN(ts) || ts >= startOfToday) {
      today.push(s);
    } else if (ts >= sevenDaysAgo) {
      prev7Days.push(s);
    } else {
      older.push(s);
    }
  }

  const groups: Array<{ label: string; items: ChatSessionRead[] }> = [];
  if (today.length > 0) groups.push({ label: "Today", items: today });
  if (prev7Days.length > 0) groups.push({ label: "Previous 7 Days", items: prev7Days });
  if (older.length > 0) groups.push({ label: "Older", items: older });
  return groups;
}

export function ChatApp() {
  const [collections, setCollections] = useState<CollectionRead[]>([]);
  const [collectionsLoaded, setCollectionsLoaded] = useState<boolean>(false);
  const [activeScope, setActiveScope] = useState<string>("auto");
  const [capabilities, setCapabilities] = useState<RuntimeCapabilities | null>(null);
  const [discovery, setDiscovery] = useState<WorkspaceDiscoveryResponse | null>(null);
  const [starterAudience, setStarterAudience] = useState<"beginner" | "technical">("beginner");
  const [serverLocalConfigured, setServerLocalConfigured] = useState(true);
  const [inferenceMode, setInferenceMode] = useState<InferenceMode>(() =>
    resolveInitialInferenceMode({
      savedMode: null,
      envDefault: process.env.NEXT_PUBLIC_DEFAULT_INFERENCE_MODE,
    }),
  );
  const [ragMode, setRagMode] = useState<RagMode>("fast");

  const [sessions, setSessions] = useState<ChatSessionRead[]>([]);
  const [sessionSearch, setSessionSearch] = useState("");
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [activeSessionCollectionId, setActiveSessionCollectionId] = useState<string | null>(null);
  const [editingSessionId, setEditingSessionId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState("");

  const [messages, setMessages] = useState<ChatTurn[]>([]);
  const [draft, setDraft] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingNodes, setStreamingNodes] = useState<NodeStatusEventPayload[]>([]);
  const [expandedTraces, setExpandedTraces] = useState<Record<string, boolean>>({});
  const [selectedCitation, setSelectedCitation] = useState<CitationItem | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const [searchOpen, setSearchOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const statusNoticeTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (statusNoticeTimerRef.current !== null) {
        window.clearTimeout(statusNoticeTimerRef.current);
        statusNoticeTimerRef.current = null;
      }
    };
  }, []);
  const [showUploadModal, setShowUploadModal] = useState(false);
  const [uploadTargetCollection, setUploadTargetCollection] = useState<string>("");
  const [uploadDocs, setUploadDocs] = useState<DocumentRead[]>([]);
  const [isSeeding, setIsSeeding] = useState(false);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [showProviderDrawer, setShowProviderDrawer] = useState(false);
  const [byokConfig, setByokConfig] = useState<SessionBYOKConfig | null>(null);
  const [quotaStatus, setQuotaStatus] = useState<RateLimitQuotaStatus | null>(null);

  const [slashIndex, setSlashIndex] = useState(0);
  const abortControllerRef = useRef<AbortController | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const mainRef = useRef<HTMLElement | null>(null);
  const desktopSidebarRef = useRef<HTMLDivElement | null>(null);
  const mobileMenuTriggerRef = useRef<HTMLButtonElement | null>(null);
  const mobileDialogRef = useRef<HTMLDivElement | null>(null);
  const uploadTriggerRef = useRef<HTMLButtonElement | null>(null);
  const uploadDialogRef = useRef<HTMLDivElement | null>(null);
  const userSelectedModeRef = useRef<boolean>(false);
  const prevMobileMenuOpenRef = useRef<boolean>(false);
  const prevUploadModalOpenRef = useRef<boolean>(false);

  const loadSessionMessages = useCallback(
    async (sessionId: string, knownCollectionId?: string | null) => {
      try {
        const history = await fetchSessionMessages(sessionId);
        setActiveSessionId(sessionId);
        if (knownCollectionId) {
          setActiveSessionCollectionId(knownCollectionId);
        }
        if (typeof window !== "undefined") {
          window.localStorage.setItem(LAST_SESSION_STORAGE_KEY, sessionId);
        }
      const turns: ChatTurn[] = [];
      for (let i = 0; i < history.length; i += 1) {
        const m = history[i];
        if (m.role === "user") {
          turns.push({
            id: m.message_id,
            persistedMessageId: m.message_id,
            role: "user",
            content: m.content,
            citations: [],
            streamStatus: "completed",
          });
          const next = history[i + 1];
          if (!next || next.role === "user") {
            // Never leave an orphaned user turn without a visible recoverable error card
            turns.push({
              id: `orphan_${m.message_id}`,
              role: "assistant",
              content: "",
              citations: [],
              streamStatus: "failed",
              errorBanner: {
                code: "STREAM_INTERRUPTED",
                message:
                  "The previous response stream did not finish. Retry this turn or switch to Fast Cloud Mode.",
                recoverable: true,
              },
            });
          }
          continue;
        }

        const routerEvent = m.agent_trace.find((n) => n.node.toLowerCase().includes("router"));
        const refusalEvent = m.agent_trace.find((n) => n.node.toLowerCase().includes("refusal"));
        const retrieverEvents = m.agent_trace.filter((n) =>
          n.node.toLowerCase().includes("retriever"),
        );
        const lastRetriever = retrieverEvents[retrieverEvents.length - 1];
        const langMeta =
          refusalEvent?.metadata?.detected_language ?? routerEvent?.metadata?.detected_language;
        const detectedLanguage: LanguageCode | undefined =
          langMeta === "en" || langMeta === "ms" || langMeta === "mixed" ? langMeta : undefined;
        const routeMeta = routerEvent?.metadata?.route;
        const intentRoute: IntentRoute | undefined =
          typeof routeMeta === "string" ? (routeMeta as IntentRoute) : undefined;
        const searchedNamesRaw =
          refusalEvent?.metadata?.searched_collection_names ??
          lastRetriever?.metadata?.searched_collection_names;
        const searchedCollectionNames = Array.isArray(searchedNamesRaw)
          ? searchedNamesRaw.filter((s): s is string => typeof s === "string")
          : undefined;
        const routedCollectionName =
          typeof routerEvent?.metadata?.routed_collection_name === "string"
            ? routerEvent.metadata.routed_collection_name
            : searchedCollectionNames?.[0];
        const fallbackApplied = Boolean(lastRetriever?.metadata?.fallback_applied);

        turns.push({
          id: m.message_id,
          persistedMessageId: m.message_id,
          role: "assistant",
          content: m.content,
          citations: m.citations ?? [],
          citationMode:
            m.citations && m.citations.length > 0
              ? (m.citations[0].citation_mode ?? "inline")
              : "none",
          routedCollectionName,
          searchedCollectionNames,
          fallbackApplied,
          intentRoute,
          detectedLanguage,
          agentTrace: m.agent_trace ?? [],
          totalLatencyMs: m.latency_ms,
          responseProvenance: m.response_provenance,
          segments: m.segments && m.segments.length > 0 ? m.segments : undefined,
          streamStatus: "completed",
          refusalTriggered:
            m.citations.length === 0 &&
            (Boolean(refusalEvent) || m.response_provenance === "insufficient_evidence"),
        });
      }
      setMessages(turns);
    } catch {
      if (typeof window !== "undefined") {
        window.localStorage.removeItem(LAST_SESSION_STORAGE_KEY);
      }
    }
  }, []);

  const refreshCollectionsOnly = useCallback(async () => {
    try {
      const list = await fetchCollections();
      setCollections(list);
      if (list.length > 0) {
        setUploadTargetCollection((prev) =>
          prev && list.some((c) => c.id === prev) ? prev : list[0].id,
        );
      }
    } catch {
      // Non-fatal background refresh
    }
  }, []);

  const refreshBootstrap = useCallback(async () => {
    const [colsRes, sessRes] = await Promise.allSettled([
      fetchCollections(),
      fetchAllSessions(100),
    ]);

    if (colsRes.status === "fulfilled") {
      const list = colsRes.value;
      setCollections(list);
      setCollectionsLoaded(true);
      if (list.length > 0) {
        setUploadTargetCollection((prev) =>
          prev && list.some((c) => c.id === prev) ? prev : list[0].id,
        );
      }
    } else {
      setCollectionsLoaded(true);
    }
    if (sessRes.status === "fulfilled") {
      const sessList = sessRes.value;
      setSessions(sessList);
      if (typeof window !== "undefined") {
        const savedId = window.localStorage.getItem(LAST_SESSION_STORAGE_KEY);
        const restored = savedId ? sessList.find((s) => s.session_id === savedId) : undefined;
        if (restored) {
          if (restored.collection_id) {
            setActiveScope(restored.collection_id);
          }
          await loadSessionMessages(restored.session_id, restored.collection_id);
        }
      }
    }
  }, [loadSessionMessages]);

  const refreshQuota = useCallback((cfg: SessionBYOKConfig | null) => {
    void fetchProviderQuota(cfg)
      .then((q) => {
        if (q && typeof q.hourly_limit === "number") {
          setQuotaStatus(q);
        }
      })
      .catch(() => {
        // Non-fatal if quota endpoint is mocked out in minimal unit tests
      });
  }, []);

  useEffect(() => {
    const savedMode = readPersistedInferenceMode();
    if (savedMode) {
      userSelectedModeRef.current = true;
      setInferenceMode(savedMode);
    }
    void fetchRuntimeCapabilities().then((caps) => {
      if (!caps) {
        return;
      }
      setCapabilities(caps);
      setServerLocalConfigured(caps.server_local_configured);
    });
    void fetchWorkspaceDiscovery().then((disc) => {
      if (disc) {
        setDiscovery(disc);
      }
    });
    void fetchProviderPresets()
      .then((presetsRes) => {
        if (typeof presetsRes.server_local_configured === "boolean") {
          setServerLocalConfigured(presetsRes.server_local_configured);
        }
        if (userSelectedModeRef.current || savedMode) {
          return;
        }
        const resolved = resolveInitialInferenceMode({
          savedMode: readPersistedInferenceMode(),
          envDefault: process.env.NEXT_PUBLIC_DEFAULT_INFERENCE_MODE,
          backendPresets: presetsRes,
        });
        setInferenceMode(resolved);
      })
      .catch(() => {
        // Offline fallback already handled by initial state resolver
      });
    void refreshBootstrap();
    refreshQuota(null);
  }, [refreshBootstrap, refreshQuota]);

  // Real modal accessibility (Escape, dynamic focus containment, inert background, return focus)
  useEffect(() => {
    const mainEl = mainRef.current as (HTMLElement & { inert?: boolean }) | null;
    if (mainEl) {
      mainEl.inert = mobileMenuOpen || showUploadModal;
    }
    const sidebarEl = desktopSidebarRef.current as (HTMLElement & { inert?: boolean }) | null;
    if (sidebarEl) {
      sidebarEl.inert = showUploadModal;
    }
  }, [mobileMenuOpen, showUploadModal]);

  useEffect(() => {
    const activeDialog = showUploadModal
      ? uploadDialogRef.current
      : mobileMenuOpen
        ? mobileDialogRef.current
        : null;

    if (activeDialog) {
      const getFocusables = () =>
        activeDialog.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        );
      getFocusables()[0]?.focus();

      const handleDialogKeyDown = (event: KeyboardEvent) => {
        if (event.key === "Escape") {
          event.preventDefault();
          if (showUploadModal) {
            setShowUploadModal(false);
          } else if (mobileMenuOpen) {
            setMobileMenuOpen(false);
          }
          return;
        }
        if (event.key === "Tab") {
          const focusables = getFocusables();
          if (focusables.length > 0) {
            const first = focusables[0];
            const last = focusables[focusables.length - 1];
            if (event.shiftKey && document.activeElement === first) {
              event.preventDefault();
              last.focus();
            } else if (!event.shiftKey && document.activeElement === last) {
              event.preventDefault();
              first.focus();
            }
          }
        }
      };

      window.addEventListener("keydown", handleDialogKeyDown);
      return () => window.removeEventListener("keydown", handleDialogKeyDown);
    }
    return undefined;
  }, [mobileMenuOpen, showUploadModal]);

  useEffect(() => {
    if (prevUploadModalOpenRef.current && !showUploadModal) {
      uploadTriggerRef.current?.focus();
    }
    prevUploadModalOpenRef.current = showUploadModal;
  }, [showUploadModal]);

  useEffect(() => {
    if (prevMobileMenuOpenRef.current && !mobileMenuOpen) {
      mobileMenuTriggerRef.current?.focus();
    }
    prevMobileMenuOpenRef.current = mobileMenuOpen;
  }, [mobileMenuOpen]);

  // Keep latest message visible when a mobile virtual keyboard resizes the visual viewport
  useEffect(() => {
    if (typeof window === "undefined" || !window.visualViewport) return undefined;
    const vv = window.visualViewport;
    const onResize = () => {
      if (messages.length > 0 && typeof chatEndRef.current?.scrollIntoView === "function") {
        chatEndRef.current.scrollIntoView({ block: "end" });
      }
    };
    vv.addEventListener("resize", onResize);
    return () => vv.removeEventListener("resize", onResize);
  }, [messages.length]);

  // Live cross-tab sync from `/studio` -> `/chat` (mode & KB updates)
  useEffect(() => {
    return subscribeSyncEvents((ev) => {
      if (ev.source === "chat") return;
      if (ev.type === "MODE_CHANGED") {
        setInferenceMode(ev.mode);
      } else if (ev.type === "KB_UPDATED") {
        void refreshCollectionsOnly();
      }
    });
  }, [refreshCollectionsOnly]);

  useEffect(() => {
    if (showUploadModal && uploadTargetCollection) {
      void fetchCollectionDocuments(uploadTargetCollection)
        .then(setUploadDocs)
        .catch(() => setUploadDocs([]));
    }
  }, [showUploadModal, uploadTargetCollection]);

  useEffect(() => {
    if (typeof chatEndRef.current?.scrollIntoView === "function") {
      chatEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, streamingNodes]);

  const setModePersisted = (mode: InferenceMode) => {
    userSelectedModeRef.current = true;
    setInferenceMode(mode);
    writePersistedInferenceMode(mode);
    broadcastSyncEvent({ type: "MODE_CHANGED", mode, source: "chat" });
  };

  const getScopeLabel = useCallback(
    (scopeId: string): string => {
      if (scopeId === "auto") {
        return "All Collections (Auto)";
      }
      const found = collections.find((c) => c.id === scopeId);
      return found ? friendlyCollectionName(found) : scopeId;
    },
    [collections],
  );

  const handleScopeChange = (nextScope: string, opts?: { preserveThread?: boolean }) => {
    if (nextScope === activeScope) {
      return;
    }
    const switchingExplicitScope =
      !opts?.preserveThread &&
      nextScope !== "auto" &&
      (messages.length > 0 || activeSessionId !== null) &&
      (activeScope !== "auto" ||
        (activeSessionCollectionId !== null && activeSessionCollectionId !== nextScope));

    if (switchingExplicitScope) {
      abortControllerRef.current?.abort();
      setIsStreaming(false);
      setStreamingNodes([]);
      setActiveSessionId(null);
      setActiveSessionCollectionId(null);
      setMessages([]);
      setExpandedTraces({});
      setSelectedCitation(null);
      if (typeof window !== "undefined") {
        window.localStorage.removeItem(LAST_SESSION_STORAGE_KEY);
      }
      setActiveScope(nextScope);
      flashNotice(
        `Switched scope to ${getScopeLabel(nextScope)}. Started a fresh session; previous chat saved in history.`,
      );
      return;
    }

    setActiveScope(nextScope);
  };

  const flashNotice = (text: string) => {
    setStatusNotice(text);
    if (statusNoticeTimerRef.current !== null) {
      window.clearTimeout(statusNoticeTimerRef.current);
    }
    statusNoticeTimerRef.current = window.setTimeout(() => {
      statusNoticeTimerRef.current = null;
      setStatusNotice((prev) => (prev === text ? null : prev));
    }, 3000);
  };

  const handleSeedDemos = async () => {
    setIsSeeding(true);
    try {
      await seedCollections();
      await refreshBootstrap();
      broadcastSyncEvent({ type: "KB_UPDATED", source: "chat" });
      flashNotice("Demo HR & IT collections are ready.");
    } catch {
      flashNotice("Could not load demo documents. Check the API connection and retry.");
    } finally {
      setIsSeeding(false);
    }
  };

  const handleNewChat = () => {
    setDraft("");
    abortControllerRef.current?.abort();
    setIsStreaming(false);
    setStreamingNodes([]);
    setActiveSessionId(null);
    setActiveSessionCollectionId(null);
    setMessages([]);
    setExpandedTraces({});
    setSelectedCitation(null);
    setMobileMenuOpen(false);
    if (typeof window !== "undefined") {
      window.localStorage.removeItem(LAST_SESSION_STORAGE_KEY);
    }
    textareaRef.current?.focus();
  };

  const handleSelectSession = async (session: ChatSessionRead) => {
    abortControllerRef.current?.abort();
    setIsStreaming(false);
    setStreamingNodes([]);
    setExpandedTraces({});
    setSelectedCitation(null);
    setMobileMenuOpen(false);
    if (session.collection_id) {
      setActiveScope(session.collection_id);
    }
    await loadSessionMessages(session.session_id, session.collection_id);
  };

  const handleRenameSubmit = async (sessionId: string) => {
    const trimmed = editingTitle.trim();
    if (!trimmed) {
      setEditingSessionId(null);
      return;
    }
    try {
      const updated = await renameSession(sessionId, trimmed);
      setSessions((prev) => prev.map((s) => (s.session_id === sessionId ? updated : s)));
    } finally {
      setEditingSessionId(null);
    }
  };

  const handleDeleteSession = async (sessionId: string) => {
    await deleteSession(sessionId);
    setSessions((prev) => prev.filter((s) => s.session_id !== sessionId));
    if (activeSessionId === sessionId) {
      handleNewChat();
    }
  };

  const applySlashCommand = (cmd: string): string => {
    switch (cmd) {
      case "/hr":
        handleScopeChange("malaysian_enterprise_policy");
        if (messages.length === 0 && activeSessionId === null) {
          flashNotice("Scoped to HR & Enterprise Policies");
        }
        return "";
      case "/it":
        handleScopeChange("it_infra_sops");
        if (messages.length === 0 && activeSessionId === null) {
          flashNotice("Scoped to IT Infrastructure SOPs");
        }
        return "";
      case "/auto":
        handleScopeChange("auto", { preserveThread: true });
        flashNotice("Auto-Routing enabled across all collections");
        return "";
      case "/local":
        setModePersisted("LOCAL_ONPREM");
        flashNotice("Switched to Private local mode");
        return "";
      case "/cloud":
        setModePersisted("CLOUD_API");
        flashNotice("Switched to Fast cloud mode");
        return "";
      case "/compare":
        return "Compare ";
      default:
        return "";
    }
  };

  const slashMenuMatches = useMemo(() => {
    if (!draft.startsWith("/")) {
      return [];
    }
    const token = draft.split(/\s+/)[0].toLowerCase();
    if (draft.includes(" ")) {
      return [];
    }
    return SLASH_COMMANDS.filter((item) => item.command.startsWith(token));
  }, [draft]);

  const activeScopeLabel = useMemo(() => {
    if (activeScope === "auto") {
      return "All Collections (Auto)";
    }
    const found = collections.find((c) => c.id === activeScope);
    return found ? friendlyCollectionName(found) : activeScope;
  }, [activeScope, collections]);

  const handleSendQuestion = async (
    rawInput: string,
    overrideScope?: string,
    overrideMode?: InferenceMode,
    options?: { forceFreshSession?: boolean },
  ) => {
    let question = rawInput.trim();
    let scopeToUse = overrideScope ?? activeScope;
    let modeToUse = overrideMode ?? inferenceMode;
    let forceFreshSession = Boolean(options?.forceFreshSession);

    if (!question || isStreaming) {
      return;
    }

    // Parse inline slash prefix like "/hr Apa prosedur OT?" or standalone "/cloud"
    if (question.startsWith("/")) {
      const [first, ...rest] = question.split(/\s+/);
      const cmd = first.toLowerCase();
      const remainder = rest.join(" ").trim();
      if (cmd === "/hr") {
        scopeToUse = "malaysian_enterprise_policy";
        if (
          (messages.length > 0 || activeSessionId !== null) &&
          activeScope !== "malaysian_enterprise_policy" &&
          (activeScope !== "auto" ||
            (activeSessionCollectionId !== null &&
              activeSessionCollectionId !== "malaysian_enterprise_policy"))
        ) {
          forceFreshSession = true;
        }
        handleScopeChange(scopeToUse);
        if (!forceFreshSession) {
          flashNotice("Scoped to HR & Enterprise Policies");
        }
      } else if (cmd === "/it") {
        scopeToUse = "it_infra_sops";
        if (
          (messages.length > 0 || activeSessionId !== null) &&
          activeScope !== "it_infra_sops" &&
          (activeScope !== "auto" ||
            (activeSessionCollectionId !== null && activeSessionCollectionId !== "it_infra_sops"))
        ) {
          forceFreshSession = true;
        }
        handleScopeChange(scopeToUse);
        if (!forceFreshSession) {
          flashNotice("Scoped to IT Infrastructure SOPs");
        }
      } else if (cmd === "/auto") {
        scopeToUse = "auto";
        handleScopeChange(scopeToUse, { preserveThread: true });
        flashNotice("Auto-Routing enabled across all collections");
      } else if (cmd === "/local") {
        modeToUse = "LOCAL_ONPREM";
        setModePersisted(modeToUse);
        flashNotice("Switched to Private local mode");
      } else if (cmd === "/cloud") {
        modeToUse = "CLOUD_API";
        setModePersisted(modeToUse);
        flashNotice("Switched to Fast cloud mode");
      } else if (cmd === "/compare") {
        question = remainder ? `Compare ${remainder}` : "Compare ";
        if (!remainder) {
          setDraft("Compare ");
          return;
        }
      }
      if (cmd !== "/compare") {
        if (!remainder) {
          setDraft("");
          return;
        }
        question = remainder;
      }
    }

    // R1: Never silently execute an incompatible BYOK override under the wrong inference mode
    const activeConflict = getProviderModeConflict(modeToUse, byokConfig);
    if (activeConflict) {
      flashNotice(activeConflict.message);
      return;
    }

    const explicitScopeMismatch =
      scopeToUse !== "auto" &&
      activeSessionCollectionId !== null &&
      activeSessionCollectionId !== scopeToUse;
    const sessionIdForRequest =
      forceFreshSession || explicitScopeMismatch ? null : activeSessionId;

    setDraft("");

    const nowTs = Date.now();
    const userMsg: ChatTurn = {
      id: `user_${nowTs}_${Math.random().toString(36).slice(2, 6)}`,
      role: "user",
      content: question,
      citations: [],
      streamStatus: "completed",
    };
    const assistantTempId = `asst_${nowTs}_${Math.random().toString(36).slice(2, 6)}`;
    const assistantPlaceholder: ChatTurn = {
      id: assistantTempId,
      role: "assistant",
      content: "",
      citations: [],
      requestedScope: scopeToUse,
      streamStatus: "routing",
      agentTrace: [],
    };

    if (forceFreshSession || explicitScopeMismatch) {
      setActiveSessionId(null);
      setActiveSessionCollectionId(null);
      if (typeof window !== "undefined") {
        window.localStorage.removeItem(LAST_SESSION_STORAGE_KEY);
      }
      setMessages([userMsg, assistantPlaceholder]);
    } else {
      setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);
    }
    setIsStreaming(true);
    setStreamingNodes([]);

    const controller = new AbortController();
    abortControllerRef.current = controller;
    const turnTimer = createClientTurnTimer();

    let liveNodes: NodeStatusEventPayload[] = [];
    let liveCitations: CitationItem[] = [];
    let accumulatedContent = "";
    let receivedDone = false;
    let receivedError = false;

    try {
      await streamChatEvents({
        payload: {
          collection_id: scopeToUse,
          question,
          session_id: sessionIdForRequest,
          inference_mode: modeToUse,
          rag_mode: ragMode,
        },
        extraHeaders: buildSafeByokHeaders(modeToUse, byokConfig),
        signal: controller.signal,
        onEvent: (event) => {
          if (event.type === "node_status") {
            turnTimer.markFirstStatus();
            liveNodes = [...liveNodes, event.payload];
            setStreamingNodes(liveNodes);
            const nextStatus = mapNodeToStreamStatus(event.payload.node);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantTempId
                  ? { ...m, streamStatus: nextStatus, agentTrace: liveNodes }
                  : m,
              ),
            );
          } else if (event.type === "token") {
            turnTimer.markFirstToken(event.payload.delta);
            accumulatedContent += event.payload.delta;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantTempId
                  ? {
                      ...m,
                      streamStatus: "generating",
                      content: m.content + event.payload.delta,
                    }
                  : m,
              ),
            );
          } else if (event.type === "citations") {
            liveCitations = event.payload.sources;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantTempId
                  ? {
                      ...m,
                      citations: liveCitations,
                      citationMode: event.payload.citation_mode ?? "inline",
                    }
                  : m,
              ),
            );
          } else if (event.type === "done") {
            if (receivedDone || receivedError) {
              return;
            }
            receivedDone = true;
            const clientMetrics = turnTimer.finish();
            setActiveSessionId(event.payload.session_id);
            const resolvedSessionCol =
              scopeToUse !== "auto"
                ? scopeToUse
                : (event.payload.routed_collection_id ?? activeSessionCollectionId);
            if (resolvedSessionCol) {
              setActiveSessionCollectionId(resolvedSessionCol);
            }
            if (typeof window !== "undefined") {
              window.localStorage.setItem(LAST_SESSION_STORAGE_KEY, event.payload.session_id);
            }
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantTempId
                  ? {
                      ...m,
                      streamStatus: "completed",
                      persistedMessageId: event.payload.message_id,
                      traceId: event.payload.trace_id,
                      refusalTriggered: event.payload.refusal_triggered,
                      refusalReason: event.payload.refusal_reason ?? null,
                      conversationAction: event.payload.conversation_action ?? null,
                      routedCollectionName: event.payload.routed_collection_name,
                      searchedCollections: event.payload.searched_collections,
                      searchedCollectionNames: event.payload.searched_collection_names,
                      fallbackApplied: event.payload.fallback_applied,
                      intentRoute: event.payload.intent_route,
                      detectedLanguage: event.payload.detected_language,
                      attempts: event.payload.attempts,
                      agentTrace: liveNodes,
                      totalLatencyMs: event.payload.total_latency_ms,
                      clientMetrics,
                      retriesUsed: event.payload.retries_used,
                      citationMode: event.payload.citation_mode ?? m.citationMode,
                      responseProvenance:
                        event.payload.telemetry?.response_provenance ?? m.responseProvenance,
                      segments:
                        event.payload.segments && event.payload.segments.length > 0
                          ? event.payload.segments
                          : undefined,
                    }
                  : m,
              ),
            );
            broadcastSyncEvent({
              type: "TRACE_CREATED",
              traceId: event.payload.trace_id || "",
              sessionId: event.payload.session_id,
              mode: event.payload.mode,
              source: "chat",
            });
            void fetchAllSessions(100)
              .then(setSessions)
              .catch(() => {});
            refreshQuota(byokConfig);
          } else if (event.type === "error") {
            if (receivedDone || receivedError) {
              return;
            }
            receivedError = true;
            const clientMetrics = turnTimer.finish();
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantTempId
                  ? { ...m, streamStatus: "failed", clientMetrics, errorBanner: event.payload }
                  : m,
              ),
            );
          }
        },
      });

      // Stream harness: NEVER allow an orphaned silent drop when SSE ends without `done`
      if (!controller.signal.aborted && !receivedDone && !receivedError) {
        const message =
          accumulatedContent.trim() === ""
            ? "The response stream ended before an answer was received. Retry this turn or switch to Fast Cloud Mode."
            : "The response stream was interrupted before completion. Retry to get a full verified answer.";
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantTempId
              ? {
                  ...m,
                  streamStatus: "failed",
                  errorBanner: {
                    code: "STREAM_INTERRUPTED",
                    message,
                    recoverable: true,
                  },
                }
              : m,
          ),
        );
      }
    } catch (err) {
      if (
        !(err instanceof DOMException && err.name === "AbortError") &&
        !controller.signal.aborted
      ) {
        const isApiErr = err instanceof ApiClientError;
        const errCode = isApiErr ? err.code : "CONNECTION_ERROR";
        const rawMessage = isApiErr
          ? err.message.replace(/^\[[A-Z0-9_]+\]\s*/, "")
          : err instanceof Error
            ? err.message
            : "Unable to reach the assistant server.";
        const retrySecs =
          isApiErr &&
          err.detail &&
          typeof err.detail === "object" &&
          typeof (err.detail as Record<string, unknown>).retry_after_seconds === "number"
            ? Number((err.detail as Record<string, unknown>).retry_after_seconds)
            : 0;
        const isAbuseLimit =
          errCode === "ABUSE_RATE_LIMIT_EXCEEDED" ||
          (isApiErr &&
            err.detail &&
            typeof err.detail === "object" &&
            (err.detail as Record<string, unknown>).byok_bypassable === false);
        const byokBypassable =
          isApiErr &&
          err.detail &&
          typeof err.detail === "object" &&
          typeof (err.detail as Record<string, unknown>).byok_bypassable === "boolean"
            ? Boolean((err.detail as Record<string, unknown>).byok_bypassable)
            : !isAbuseLimit;
        const waitHint = isAbuseLimit
          ? retrySecs >= 60
            ? ` Please wait ~${Math.ceil(retrySecs / 60)} min before retrying.`
            : retrySecs > 0
              ? ` Retry in ${retrySecs}s.`
              : ""
          : retrySecs >= 3600
            ? ` Free quota resets in ~${Math.ceil(retrySecs / 3600)}h.`
            : retrySecs >= 60
              ? ` Free quota resets in ~${Math.ceil(retrySecs / 60)} min.`
              : retrySecs > 0
                ? ` Retry in ${retrySecs}s.`
                : "";
        const normalizedCode = isAbuseLimit
          ? "ABUSE_RATE_LIMIT_EXCEEDED"
          : isApiErr && err.status === 429
            ? "RATE_LIMIT_EXCEEDED"
            : errCode;
        const friendlyMessage =
          normalizedCode === "RATE_LIMIT_EXCEEDED" || normalizedCode === "ABUSE_RATE_LIMIT_EXCEEDED"
            ? `${rawMessage}${waitHint}`
            : rawMessage;
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantTempId
              ? {
                  ...m,
                  streamStatus: "failed",
                  errorBanner: {
                    code: normalizedCode,
                    message: friendlyMessage,
                    recoverable: true,
                    byokBypassable,
                  },
                }
              : m,
          ),
        );
        if (isApiErr && err.status === 429) {
          refreshQuota(byokConfig);
        }
      }
    } finally {
      setIsStreaming(false);
    }
  };

  const handleStopStreaming = () => {
    abortControllerRef.current?.abort();
    setIsStreaming(false);
    setMessages((prev) => {
      const next = [...prev];
      const last = next[next.length - 1];
      if (last && last.role === "assistant") {
        next[next.length - 1] = {
          ...last,
          streamStatus: "cancelled",
          stoppedByUser: true,
        };
      }
      return next;
    });
  };

  const handleCopy = async (turn: ChatTurn) => {
    try {
      await navigator.clipboard.writeText(turn.content);
      setCopiedId(turn.id);
      window.setTimeout(() => setCopiedId((prev) => (prev === turn.id ? null : prev)), 2000);
    } catch {
      // Clipboard API unavailable in headless test environment
    }
  };

  const findPrecedingUserQuestion = (assistantIdx: number): string | null => {
    for (let i = assistantIdx - 1; i >= 0; i -= 1) {
      if (messages[i].role === "user") {
        return messages[i].content;
      }
    }
    return null;
  };

  const hasPriorGroundedTurnBefore = (assistantIdx: number): boolean => {
    for (let i = assistantIdx - 1; i >= 0; i -= 1) {
      const candidate = messages[i];
      if (
        candidate.role === "assistant" &&
        !candidate.refusalTriggered &&
        !candidate.errorBanner &&
        candidate.content.trim().length > 0 &&
        (candidate.citations.length > 0 || candidate.intentRoute !== "direct")
      ) {
        return true;
      }
    }
    return false;
  };

  const handleRegenerate = (
    assistantIdx: number,
    overrideScope?: string,
    overrideMode?: InferenceMode,
  ) => {
    if (isStreaming) return;
    const prevQ = findPrecedingUserQuestion(assistantIdx);
    if (prevQ) {
      const targetScope = overrideScope ?? messages[assistantIdx]?.requestedScope ?? activeScope;
      const forceFresh =
        targetScope !== "auto" &&
        activeSessionCollectionId !== null &&
        activeSessionCollectionId !== targetScope;
      if (overrideScope) {
        if (overrideScope === "auto") {
          handleScopeChange("auto", { preserveThread: true });
        } else {
          setActiveScope(overrideScope);
        }
      }
      if (overrideMode) {
        setModePersisted(overrideMode);
      }
      void handleSendQuestion(prevQ, targetScope, overrideMode, { forceFreshSession: forceFresh });
    }
  };

  const handleFeedback = async (turn: ChatTurn, rating: "up" | "down") => {
    const targetId = turn.persistedMessageId ?? turn.id;
    setMessages((prev) =>
      prev.map((m) => (m.id === turn.id ? { ...m, feedbackRating: rating } : m)),
    );
    try {
      await submitMessageFeedback(targetId, rating);
      broadcastSyncEvent({
        type: "FEEDBACK_UPDATED",
        messageId: targetId,
        rating,
        source: "chat",
      });
      flashNotice(rating === "up" ? "Feedback saved — thank you!" : "Feedback noted for review.");
    } catch {
      // Ignore if message wasn't persisted yet
    }
  };

  const handleComposerKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (slashMenuMatches.length > 0) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        setSlashIndex((i) => (i + 1) % slashMenuMatches.length);
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        setSlashIndex((i) => (i - 1 + slashMenuMatches.length) % slashMenuMatches.length);
        return;
      }
      if (e.key === "Tab" || e.key === "Enter") {
        e.preventDefault();
        const chosen = slashMenuMatches[slashIndex] ?? slashMenuMatches[0];
        const nextText = applySlashCommand(chosen.command);
        setDraft(nextText);
        setSlashIndex(0);
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        setDraft("");
        return;
      }
    }

    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void handleSendQuestion(draft);
    }
  };

  const filteredSessions = useMemo(() => {
    const q = sessionSearch.trim().toLowerCase();
    if (!q) return sessions;
    return sessions.filter((s) => s.title.toLowerCase().includes(q));
  }, [sessions, sessionSearch]);

  const groupedSessions = useMemo(() => groupSessionsByDate(filteredSessions), [filteredSessions]);

  const hasDemoCollections = useMemo(
    () =>
      collections.some(
        (c) => c.id === "malaysian_enterprise_policy" || c.id === "it_infra_sops",
      ),
    [collections],
  );

  useEffect(() => {
    void fetchWorkspaceDiscovery(activeScope).then((disc) => {
      if (disc) {
        setDiscovery(disc);
      }
    });
  }, [activeScope, collections.length]);

  const starters = useMemo(() => {
    if (discovery && discovery.total_ready_documents > 0) {
      const preferred =
        starterAudience === "technical"
          ? [...discovery.technical_starters, ...discovery.beginner_starters]
          : [...discovery.beginner_starters, ...discovery.technical_starters];
      if (preferred.length > 0) {
        const seen = new Set<string>();
        return preferred
          .filter((item) => {
            if (seen.has(item.prompt)) return false;
            seen.add(item.prompt);
            return true;
          })
          .slice(0, 4)
          .map((item) => ({ title: item.title, prompt: item.prompt }));
      }
    }
    if (activeScope === "malaysian_enterprise_policy" || activeScope === "it_infra_sops") {
      return STARTERS_BY_SCOPE[activeScope];
    }
    if (activeScope === "auto" && hasDemoCollections) {
      return STARTERS_BY_SCOPE.auto;
    }
    return GENERIC_CUSTOM_STARTERS;
  }, [activeScope, discovery, hasDemoCollections, starterAudience]);

  const providerModeConflict = useMemo(
    () => getProviderModeConflict(inferenceMode, byokConfig),
    [inferenceMode, byokConfig],
  );

  const renderSidebarContent = (isMobileDrawer = false) => (
    <aside className="rail">
      <div className="brand">
        <span className="brandMark" />
        Agentic RAG
        <button
          aria-label="Collapse sidebar"
          onClick={() => (mobileMenuOpen ? setMobileMenuOpen(false) : setSidebarCollapsed(true))}
        >
          <PanelLeftClose />
        </button>
      </div>
      <button className="newChat" onClick={handleNewChat}>
        <Plus />
        New chat
      </button>
      <nav>
        <button
          onClick={() => {
            setSearchOpen(!searchOpen);
            setSessionSearch("");
          }}
          aria-expanded={searchOpen}
        >
          <Search />
          Search chats
        </button>
        {searchOpen && (
          <input
            type="search"
            autoFocus
            value={sessionSearch}
            onChange={(e) => setSessionSearch(e.target.value)}
            placeholder="Search conversations..."
            aria-label="Search conversations"
          />
        )}
        <Link href="/studio?tab=kb">
          <BookOpen />
          <span>Knowledge base</span>
          {capabilities && !capabilities.can_upload_documents && (
            <span className="ml-auto rounded bg-elevated px-1.5 py-0.5 text-[10px] text-textSecondary">
              Read-only
            </span>
          )}
        </Link>
        <Link href="/studio">
          <Terminal />
          <span>Developer Studio</span>
          {capabilities?.studio_requires_auth && !capabilities.studio_authorized && (
            <span className="ml-auto rounded bg-elevated px-1.5 py-0.5 text-[10px] text-textSecondary">
              Admin
            </span>
          )}
        </Link>
      </nav>
      <div className="recent">
        <h2>Recent chats</h2>
        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto pr-0.5">
          {groupedSessions.length === 0 ? (
            <p className="px-2 text-[13px] leading-5 text-textSecondary">
              {sessionSearch ? "No matching chats." : "Your recent conversations appear here."}
            </p>
          ) : (
            groupedSessions.map((group) => (
              <div key={group.label} className="space-y-1">
                <p className="px-2 text-[10px] font-semibold uppercase tracking-wider text-textSecondary">
                  {group.label}
                </p>
                {group.items.map((sess) => {
                  const isActive = sess.session_id === activeSessionId;
                  const isEditing = editingSessionId === sess.session_id;
                  return (
                    <div
                      key={sess.session_id}
                      className={`group flex items-center justify-between gap-1 rounded-lg px-2 py-1.5 text-xs transition ${
                        isActive
                          ? "bg-elevated text-textPrimary"
                          : "text-textSecondary hover:bg-elevated/50 hover:text-textPrimary"
                      }`}
                    >
                      {isEditing ? (
                        <form
                          onSubmit={(e) => {
                            e.preventDefault();
                            void handleRenameSubmit(sess.session_id);
                          }}
                          className="flex flex-1 items-center gap-1"
                        >
                          <input
                            type="text"
                            autoFocus
                            value={editingTitle}
                            onChange={(e) => setEditingTitle(e.target.value)}
                            onBlur={() => void handleRenameSubmit(sess.session_id)}
                            aria-label="Rename conversation"
                            className="w-full rounded border border-sovereign bg-canvas px-1.5 py-0.5 text-xs text-textPrimary focus:outline-none"
                          />
                        </form>
                      ) : (
                        <>
                          <button
                            type="button"
                            onClick={() => void handleSelectSession(sess)}
                            className="flex min-w-0 flex-1 items-center gap-2 text-left"
                            title={sess.title}
                          >
                            <MessageSquare
                              className="h-3.5 w-3.5 shrink-0 opacity-60"
                              aria-hidden="true"
                            />
                            <span className="truncate">{sess.title}</span>
                          </button>
                          <div className="flex shrink-0 items-center gap-0.5 transition md:opacity-0 group-hover:opacity-100 group-focus-within:opacity-100">
                            <button
                              type="button"
                              aria-label={`Rename ${sess.title}`}
                              onClick={() => {
                                setEditingSessionId(sess.session_id);
                                setEditingTitle(sess.title);
                              }}
                              className="rounded p-1 text-textSecondary hover:bg-canvas hover:text-textPrimary"
                            >
                              <Pencil className="h-3 w-3" aria-hidden="true" />
                            </button>
                            <button
                              type="button"
                              aria-label={`Delete ${sess.title}`}
                              onClick={() => void handleDeleteSession(sess.session_id)}
                              className="rounded p-1 text-textSecondary hover:bg-danger/15 hover:text-danger"
                            >
                              <Trash2 className="h-3 w-3" aria-hidden="true" />
                            </button>
                          </div>
                        </>
                      )}
                    </div>
                  );
                })}
              </div>
            ))
          )}
        </div>
      </div>

      <nav className="railFoot">
        {isMobileDrawer && (
          <div
            aria-label="Provider and quota status"
            className="mb-2 rounded-lg border border-borderSubtle bg-canvas px-2.5 py-2 text-[11px] text-textSecondary"
          >
            <p className="font-mono font-medium text-textPrimary">
              {byokConfig?.enabled
                ? `BYOK: ${byokConfig.provider}${byokConfig.model ? ` (${byokConfig.model})` : ""}`
                : inferenceMode === "LOCAL_ONPREM"
                  ? "Provider: Private local (server runtime)"
                  : "Provider: Fast cloud (server runtime)"}
            </p>
            {quotaStatus?.bypassed_byok ? (
              <p className="mt-0.5 font-mono text-[10px] text-sovereign">
                Session API key in memory · Quota bypassed
              </p>
            ) : quotaStatus ? (
              <p className="mt-0.5 font-mono text-[10px] text-textSecondary">
                {byokConfig?.enabled ? "Keyless override · " : ""}
                Quota: {quotaStatus.hourly_remaining}/{quotaStatus.hourly_limit} hr ·{" "}
                {quotaStatus.daily_remaining}/{quotaStatus.daily_limit} day
              </p>
            ) : byokConfig?.enabled ? (
              <p className="mt-0.5 font-mono text-[10px] text-textSecondary">
                Session provider active (memory only)
              </p>
            ) : null}
          </div>
        )}
        <button
          type="button"
          aria-label="Provider Settings"
          onClick={() => {
            setMobileMenuOpen(false);
            setShowProviderDrawer(true);
          }}
        >
          <Settings2 />
          Provider settings
        </button>
        <a
          href="https://github.com/amirulhazym/sovereign-agentic-rag"
          target="_blank"
          rel="noreferrer"
        >
          <HelpCircle />
          Help &amp; docs
          <ArrowUpRight className="ml-auto" />
        </a>
      </nav>
    </aside>
  );

  const empty = messages.length === 0;
  return (
    <div className="flex h-dvh overflow-hidden bg-canvas text-textPrimary">
      {/* Desktop Collapsible Left Sidebar */}
      {!sidebarCollapsed && (
        <div ref={desktopSidebarRef} className="hidden lg:flex">
          {renderSidebarContent(false)}
        </div>
      )}

      {/* Mobile Slide-Over Sidebar */}
      {mobileMenuOpen && (
        <div
          ref={mobileDialogRef}
          role="dialog"
          aria-modal="true"
          aria-label="Navigation menu"
          className="fixed inset-0 z-50 flex lg:hidden"
        >
          <div className="relative z-10 flex">{renderSidebarContent(true)}</div>
          <button
            type="button"
            aria-label="Close navigation"
            onClick={() => setMobileMenuOpen(false)}
            className="flex-1 bg-black/60"
          />
        </div>
      )}

      {/* Center Main Chat Canvas */}
      <main ref={mainRef} className="flex min-w-0 flex-1 flex-col bg-canvas">
        <header className="chatBar">
          <div className="flex items-center gap-2">
            <button
              ref={mobileMenuTriggerRef}
              type="button"
              aria-label="Open menu"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-md p-1.5 text-textSecondary hover:bg-elevated hover:text-textPrimary lg:hidden"
            >
              <Menu className="h-4 w-4" aria-hidden="true" />
            </button>
            {sidebarCollapsed && (
              <button
                type="button"
                aria-label="Expand sidebar"
                onClick={() => setSidebarCollapsed(false)}
                className="hidden rounded-md p-1.5 text-textSecondary hover:bg-elevated hover:text-textPrimary lg:inline-flex"
              >
                <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
              </button>
            )}
            <label
              className="modePicker"
              title={
                inferenceMode === "LOCAL_ONPREM"
                  ? "Private local runs on the server's local inference runtime (not in your browser)"
                  : "Fast cloud routes queries to the configured cloud LLM provider"
              }
            >
              {inferenceMode === "LOCAL_ONPREM" ? <ShieldCheck /> : <CloudLightning />}
              {inferenceMode === "LOCAL_ONPREM" ? "Private local" : "Fast cloud"}
              <ChevronDown />
              <select
                aria-label="Inference mode"
                disabled={isStreaming}
                value={inferenceMode}
                onChange={(e) => {
                  const next = e.target.value as InferenceMode;
                  setModePersisted(next);
                  if (next === "LOCAL_ONPREM" && !serverLocalConfigured && !byokConfig?.enabled) {
                    flashNotice(
                      "Private local inference is not hosted on this server. Use Fast cloud or add a BYOK provider."
                    );
                  }
                }}
              >
                <option value="LOCAL_ONPREM">
                  {serverLocalConfigured
                    ? "Private Local Mode"
                    : "Private Local Mode (not hosted on this server)"}
                </option>
                <option value="CLOUD_API">Fast Cloud Mode</option>
              </select>
            </label>
          </div>

          <div className="flex items-center gap-2">
            {statusNotice && (
              <span
                role="status"
                className="fixed left-1/2 top-4 z-[70] -translate-x-1/2 rounded-xl bg-textPrimary px-4 py-3 text-sm text-white shadow-lg"
              >
                {statusNotice}
              </span>
            )}
            {byokConfig?.enabled ? (
              <span className="hidden items-center gap-1 rounded-full border border-sovereign/40 bg-sovereign/15 px-2.5 py-1 font-mono text-[10px] font-medium text-sovereign sm:inline-flex">
                BYOK Active · {byokConfig.provider}
              </span>
            ) : quotaStatus ? (
              <span
                title="Hosted free demo quota per IP (bypassed when BYOK key is set)"
                className="hidden items-center gap-1 rounded-full border border-borderSubtle bg-surface px-2.5 py-1 font-mono text-[10px] text-textSecondary sm:inline-flex"
              >
                Quota: {quotaStatus.hourly_remaining}/{quotaStatus.hourly_limit} hr ·{" "}
                {quotaStatus.daily_remaining}/{quotaStatus.daily_limit} day
              </span>
            ) : null}
            <a
              className="repoLink"
              href="https://github.com/amirulhazym/sovereign-agentic-rag"
              aria-label="View on GitHub"
              target="_blank"
              rel="noreferrer"
            >
              <Github size={19} />
            </a>
            <Signup />
          </div>
        </header>
        <div className={empty ? "start" : "thread"}>
          {empty ? (
            <Welcome />
          ) : (
            <div className="flex-1 overflow-y-auto px-4 py-6">
              <div className="mx-auto max-w-3xl space-y-6 pb-4">
                {messages.map((turn, idx) => {
                  const isLastAssistant = turn.role === "assistant" && idx === messages.length - 1;
                  const isActivelyStreamingTurn = isLastAssistant && isStreaming;

                  if (turn.role === "user") {
                    return (
                      <div key={turn.id} className="flex justify-end">
                        <div className="max-w-[82%] rounded-2xl rounded-tr-sm bg-elevated px-4 py-3 text-[14.5px] leading-relaxed text-textPrimary">
                          {turn.content}
                        </div>
                      </div>
                    );
                  }

                  const isSimpleDeterministicTurn =
                    turn.intentRoute === "direct" ||
                    (turn.conversationAction != null &&
                      [
                        "social",
                        "identity",
                        "product_help",
                        "workspace_metadata",
                        "clarify",
                        "out_of_scope",
                      ].includes(turn.conversationAction));
                  const hasRetrievalEvidence =
                    turn.citations.length > 0 ||
                    Boolean(turn.refusalTriggered) ||
                    Boolean(turn.agentTrace && turn.agentTrace.length > 0);
                  const showTracePill =
                    !isActivelyStreamingTurn &&
                    turn.streamStatus === "completed" &&
                    !turn.errorBanner &&
                    !(isSimpleDeterministicTurn && !hasRetrievalEvidence) &&
                    Boolean(
                      turn.routedCollectionName ||
                      turn.intentRoute ||
                      (turn.searchedCollectionNames && turn.searchedCollectionNames.length > 0),
                    );
                  const isTraceExpanded = Boolean(expandedTraces[turn.id]);
                  const topScore = showTracePill ? computeTopRerankerScore(turn) : null;
                  const rewrittenQueries = showTracePill ? extractRewrittenQueries(turn) : [];
                  const isRefusalCard = shouldShowNoVerifiedMatchesCard(turn);
                  const isErrorCard = Boolean(turn.errorBanner);
                  const canSearchAll =
                    (turn.requestedScope && turn.requestedScope !== "auto") ||
                    activeScope !== "auto";
                  const canExplainPrevious = hasPriorGroundedTurnBefore(idx);

                  return (
                    <div key={turn.id} className="space-y-2">
                      {/* Calm Human-Friendly Live Streaming Status */}
                      {isActivelyStreamingTurn && (
                        <div className="inline-flex items-center gap-2 rounded-full border border-borderSubtle bg-surface px-3 py-1 text-xs text-textSecondary">
                          <Loader2
                            className="h-3.5 w-3.5 animate-spin text-sovereign"
                            aria-hidden="true"
                          />
                          <span>
                            {translateNodeToFriendlyStatus(streamingNodes, activeScopeLabel)}
                          </span>
                        </div>
                      )}

                      {/* Sleek 1-Line Collapsible Agentic Trace Pill (Collapsed by Default) */}
                      {showTracePill && (
                        <div className="space-y-1.5">
                          <div className="inline-flex flex-wrap items-center gap-2 rounded-full border border-borderSubtle/80 bg-surface/90 px-3 py-1 text-[11px] text-textSecondary">
                            <FolderOpen
                              className={`h-3 w-3 shrink-0 ${
                                isRefusalCard ? "text-warning" : "text-sovereign"
                              }`}
                              aria-hidden="true"
                            />
                            <span className="text-textPrimary/90">
                              {buildCollapsedTraceLabel(turn)}
                            </span>
                            <button
                              type="button"
                              aria-expanded={isTraceExpanded}
                              onClick={() =>
                                setExpandedTraces((prev) => ({
                                  ...prev,
                                  [turn.id]: !prev[turn.id],
                                }))
                              }
                              className="inline-flex items-center gap-0.5 rounded-full border border-borderSubtle bg-canvas px-2 py-0.5 text-[10px] font-medium text-textSecondary transition hover:border-sovereign/50 hover:text-textPrimary"
                            >
                              <span>Steps</span>
                              {isTraceExpanded ? (
                                <ChevronUp className="h-3 w-3" aria-hidden="true" />
                              ) : (
                                <ChevronDown className="h-3 w-3" aria-hidden="true" />
                              )}
                            </button>
                            {!(
                              capabilities?.studio_requires_auth && !capabilities.studio_authorized
                            ) && (
                              <Link
                                href={
                                  turn.traceId
                                    ? `/studio?trace=${encodeURIComponent(turn.traceId)}`
                                    : "/studio"
                                }
                                className="inline-flex items-center gap-0.5 rounded-full px-1.5 py-0.5 text-[10px] font-medium text-sovereign transition hover:bg-sovereign/10 hover:text-emerald-300"
                              >
                                <span>Inspect in Studio</span>
                                <ArrowUpRight className="h-3 w-3" aria-hidden="true" />
                              </Link>
                            )}
                          </div>

                          {isTraceExpanded && (
                            <div className="rounded-xl border border-borderSubtle bg-surface/90 px-3.5 py-2.5 text-[11px] text-textSecondary">
                              <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 font-mono">
                                <span>
                                  <strong className="text-textPrimary">Intent:</strong>{" "}
                                  <span className="text-sovereign">
                                    {turn.intentRoute ?? "single_collection"}
                                  </span>
                                </span>
                                <span>
                                  <strong className="text-textPrimary">Collections:</strong>{" "}
                                  {(turn.searchedCollectionNames &&
                                  turn.searchedCollectionNames.length > 0
                                    ? turn.searchedCollectionNames
                                    : [turn.routedCollectionName || activeScopeLabel]
                                  ).join(" -> ")}
                                  {turn.fallbackApplied ? " (Fallback)" : ""}
                                </span>
                                {topScore !== null && (
                                  <span>
                                    <strong className="text-textPrimary">Top Reranker:</strong>{" "}
                                    <span className="text-emerald-300">{topScore.toFixed(2)}</span>
                                  </span>
                                )}
                                <span>
                                  <strong className="text-textPrimary">Result:</strong>{" "}
                                  <span
                                    className={isRefusalCard ? "text-warning" : "text-sovereign"}
                                  >
                                    {isRefusalCard
                                      ? "Graceful Refusal"
                                      : `Grounded (${turn.citations.length} source${turn.citations.length === 1 ? "" : "s"})`}
                                  </span>
                                </span>
                                {typeof turn.totalLatencyMs === "number" &&
                                  turn.totalLatencyMs > 0 && (
                                    <span>{(turn.totalLatencyMs / 1000).toFixed(2)}s</span>
                                  )}
                              </div>
                              {rewrittenQueries.length > 0 && (
                                <p className="mt-1.5 font-mono text-[10px] text-textSecondary">
                                  <span className="text-textPrimary">Queries: </span>
                                  {rewrittenQueries.join(" | ")}
                                </p>
                              )}
                              {turn.agentTrace &&
                                turn.agentTrace.some((s) => s.node.startsWith("Tool:")) && (
                                  <div className="mt-2 space-y-1 border-t border-borderSubtle/60 pt-2">
                                    <p className="font-mono text-[10px] font-semibold uppercase text-textPrimary">
                                      Agentic Tool Calls
                                    </p>
                                    {turn.agentTrace
                                      .filter((s) => s.node.startsWith("Tool:"))
                                      .map((step, sIdx) => (
                                        <div
                                          key={`${step.node}-${step.attempt}-${sIdx}`}
                                          className="flex flex-wrap items-center justify-between gap-2 rounded border border-borderSubtle/60 bg-canvas/70 px-2 py-1 font-mono text-[10px]"
                                        >
                                          <span className="font-semibold text-sovereign">
                                            Step {step.attempt}: {step.node.slice(5)}
                                          </span>
                                          <span className="truncate text-textSecondary">
                                            {step.metadata?.arguments
                                              ? JSON.stringify(step.metadata.arguments)
                                              : step.detail}
                                          </span>
                                          <span className="text-textSecondary">
                                            {step.latency_ms}ms
                                          </span>
                                        </div>
                                      ))}
                                  </div>
                                )}
                            </div>
                          )}
                        </div>
                      )}

                      {/* Assistant Answer Body */}
                      <div className="rounded-2xl border border-borderSubtle/70 bg-surface/60 px-5 py-4">
                        {turn.segments && turn.segments.length > 0 && (turn.segments.length > 1 || turn.segments[0].type === "retrieved_reference") ? (
                          <div className="space-y-3" data-testid="response-segments">
                            {turn.segments.map((seg, segIdx) => {
                              const allowedKeys = new Set(seg.citations ?? []);
                              const segCitations =
                                seg.type === "verified_claim" ||
                                seg.type === "grounded_transform" ||
                                seg.type === "retrieved_reference"
                                  ? turn.citations.filter((c) => allowedKeys.has(c.citation_key))
                                  : [];
                              // Older mixed turns stored both an evidence failure and
                              // the final scope refusal as partial_refusal.
                              const legacyMiss = seg.type === "partial_refusal" &&
                                turn.segments?.slice(segIdx + 1).some(s => s.type === "partial_refusal");
                              if (seg.type === "insufficient_evidence" || legacyMiss) {
                                return <p key={segIdx} data-segment-type="insufficient_evidence">{seg.text}</p>;
                              }
                              if (seg.type === "partial_refusal") {
                                return (
                                  <div
                                    key={`seg_${segIdx}`}
                                    data-segment-type="partial_refusal"
                                    className="rounded-xl border border-amber-200 bg-amber-50/70 px-3.5 py-2.5 text-sm text-amber-900"
                                  >
                                    <p className="text-[11px] font-semibold uppercase tracking-wide text-amber-700 mb-1">
                                      {turn.detectedLanguage === "ms" ? "Di luar skop ruang kerja" : "Outside workspace scope"}
                                    </p>
                                    <p>{seg.text}</p>
                                  </div>
                                );
                              }
                              if (seg.type === "retrieved_reference") {
                                return (
                                  <div key={`seg_${segIdx}`} data-segment-type="retrieved_reference">
                                    <p className="mb-1.5 inline-flex items-center rounded-md border border-borderSubtle bg-elevated px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-textSecondary">
                                      Retrieved references (no inline citation)
                                    </p>
                                    <MarkdownAnswer
                                      content={seg.text}
                                      citations={segCitations}
                                      onSelectCitation={setSelectedCitation}
                                      friendlyCitations={true}
                                    />
                                  </div>
                                );
                              }
                              return (
                                <div key={`seg_${segIdx}`} data-segment-type={seg.type}>
                                  <MarkdownAnswer
                                    content={seg.text}
                                    citations={segCitations}
                                    onSelectCitation={setSelectedCitation}
                                    friendlyCitations={true}
                                  />
                                </div>
                              );
                            })}
                          </div>
                        ) : turn.content ? (
                          <MarkdownAnswer
                            content={turn.content}
                            citations={turn.citations}
                            onSelectCitation={setSelectedCitation}
                            friendlyCitations={true}
                          />
                        ) : isActivelyStreamingTurn ? (
                          <p className="text-sm text-textSecondary">Preparing response...</p>
                        ) : turn.stoppedByUser && !turn.errorBanner ? (
                          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-warning">
                            <span>Generation stopped before any text was received.</span>
                            <button
                              type="button"
                              onClick={() => handleRegenerate(idx)}
                              className="rounded-md border border-borderSubtle bg-canvas px-2.5 py-1 text-[11px] font-medium text-textPrimary hover:bg-elevated"
                            >
                              Retry
                            </button>
                          </div>
                        ) : null}

                        {turn.stoppedByUser && turn.content && (
                          <p className="mt-2 text-xs text-warning">Generation stopped.</p>
                        )}

                        {/* Localized Honest Refusal Callout + Actionable Recovery Buttons */}
                        {isRefusalCard && (
                          <div className="mt-3 space-y-2.5 rounded-xl border border-warning/35 bg-warning/10 px-3.5 py-3 text-xs text-amber-200">
                            {!(turn.segments?.some(seg => seg.type === "partial_refusal")) && (
                            <div className="flex items-start gap-2">
                              <AlertTriangle
                                className="mt-0.5 h-4 w-4 shrink-0 text-warning"
                                aria-hidden="true"
                              />
                              <span>{buildLocalizedRefusalWarning(turn)}</span>
                            </div>)}
                            <div className="flex flex-wrap items-center gap-2 pl-6">
                              {canSearchAll && (
                                <button
                                  type="button"
                                  disabled={isStreaming}
                                  onClick={() => handleRegenerate(idx, "auto")}
                                  className="inline-flex items-center gap-1 rounded-lg border border-warning/40 bg-canvas px-2.5 py-1 text-[11px] font-medium text-textPrimary transition hover:border-sovereign hover:text-sovereign disabled:opacity-50"
                                >
                                  <Layers className="h-3 w-3" aria-hidden="true" />
                                  <span>Search All Collections</span>
                                </button>
                              )}
                              {canExplainPrevious && (
                                <button
                                  type="button"
                                  disabled={isStreaming}
                                  onClick={() =>
                                    void handleSendQuestion(
                                      "Can you simply explain the previous answer?",
                                    )
                                  }
                                  className="inline-flex items-center gap-1 rounded-lg border border-sovereign/40 bg-sovereign/10 px-2.5 py-1 text-[11px] font-medium text-emerald-200 transition hover:bg-sovereign/20 disabled:opacity-50"
                                >
                                  <HelpCircle className="h-3 w-3" aria-hidden="true" />
                                  <span>Explain Previous Answer</span>
                                </button>
                              )}
                              <button
                                type="button"
                                disabled={isStreaming}
                                onClick={() => handleRegenerate(idx)}
                                className="inline-flex items-center gap-1 rounded-lg border border-borderSubtle bg-canvas px-2.5 py-1 text-[11px] font-medium text-textPrimary transition hover:bg-elevated disabled:opacity-50"
                              >
                                <RefreshCw className="h-3 w-3" aria-hidden="true" />
                                <span>Retry</span>
                              </button>
                            </div>
                          </div>
                        )}

                        {/* Recoverable Stream / Connection Error Card */}
                        {turn.errorBanner && (
                          <div
                            role="alert"
                            className="mt-3 space-y-2.5 rounded-xl border border-danger/40 bg-danger/10 px-3.5 py-3 text-xs text-rose-200"
                          >
                            <div className="flex items-start gap-2">
                              <AlertCircle
                                className="mt-0.5 h-4 w-4 shrink-0 text-danger"
                                aria-hidden="true"
                              />
                              <div>
                                <p className="font-mono text-[10px] uppercase tracking-wider text-rose-300">
                                  {turn.errorBanner.code}
                                </p>
                                <p className="mt-0.5">{turn.errorBanner.message}</p>
                              </div>
                            </div>
                            <div className="flex flex-wrap items-center gap-2 pl-6">
                              <button
                                type="button"
                                disabled={isStreaming}
                                onClick={() => handleRegenerate(idx)}
                                className="rounded-md border border-danger/40 bg-surface px-2.5 py-1 text-[11px] font-medium text-textPrimary transition hover:bg-elevated disabled:opacity-50"
                              >
                                Retry
                              </button>
                              {turn.errorBanner.code === "RATE_LIMIT_EXCEEDED" &&
                                turn.errorBanner.byokBypassable !== false && (
                                  <button
                                    type="button"
                                    onClick={() => setShowProviderDrawer(true)}
                                    className="inline-flex items-center gap-1 rounded-md border border-sovereign/50 bg-sovereign/15 px-2.5 py-1 text-[11px] font-medium text-textPrimary transition hover:bg-sovereign/25"
                                  >
                                    <Settings2 className="h-3 w-3" aria-hidden="true" />
                                    <span>Use your own API key (BYOK)</span>
                                  </button>
                                )}
                              {inferenceMode === "LOCAL_ONPREM" && (
                                <button
                                  type="button"
                                  disabled={isStreaming}
                                  onClick={() => handleRegenerate(idx, undefined, "CLOUD_API")}
                                  className="inline-flex items-center gap-1 rounded-md border border-cloud/50 bg-cloud/20 px-2.5 py-1 text-[11px] font-medium text-indigo-200 transition hover:bg-cloud/30 disabled:opacity-50"
                                >
                                  <CloudLightning className="h-3 w-3" aria-hidden="true" />
                                  <span>Switch to Cloud Mode</span>
                                </button>
                              )}
                            </div>
                          </div>
                        )}

                        {/* Verified Sources Strip */}
                        {turn.citations.length > 0 && (
                          <div className="mt-4 border-t border-borderSubtle/70 pt-3">
                            <p className="mb-2 text-[11px] font-medium text-textSecondary">
                              {turn.citationMode === "retrieved_reference"
                                ? "Referenced Workspace Documents"
                                : "Sources"}
                            </p>
                            <div className="flex flex-wrap gap-2">
                              {turn.citations.map((cit) => (
                                <button
                                  key={cit.citation_key}
                                  type="button"
                                  onClick={() => setSelectedCitation(cit)}
                                  className="citation-pill inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium transition hover:brightness-125 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400"
                                >
                                  <FileText className="h-3 w-3 shrink-0" aria-hidden="true" />
                                  <span>
                                    {formatFriendlyDocLabel(cit.filename || cit.doc_id)} · p.
                                    {cit.page}
                                  </span>
                                </button>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Response Action Bar (Copy hidden on Refusal & Error Cards!) */}
                        {!isStreaming && turn.content && !isErrorCard && (
                          <div className="mt-3 flex items-center gap-1 border-t border-borderSubtle/40 pt-2.5">
                            {!isRefusalCard && (
                              <button
                                type="button"
                                aria-label="Copy response"
                                onClick={() => void handleCopy(turn)}
                                className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] text-textSecondary transition hover:bg-elevated hover:text-textPrimary"
                              >
                                {copiedId === turn.id ? (
                                  <>
                                    <Check
                                      className="h-3.5 w-3.5 text-sovereign"
                                      aria-hidden="true"
                                    />
                                    <span className="text-sovereign">Copied</span>
                                  </>
                                ) : (
                                  <>
                                    <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                                    <span>Copy</span>
                                  </>
                                )}
                              </button>
                            )}

                            <button
                              type="button"
                              aria-label="Regenerate response"
                              onClick={() => handleRegenerate(idx)}
                              className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] text-textSecondary transition hover:bg-elevated hover:text-textPrimary"
                            >
                              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>Regenerate</span>
                            </button>

                            <div className="ml-auto flex items-center gap-1">
                              <button
                                type="button"
                                aria-label="Helpful response"
                                onClick={() => void handleFeedback(turn, "up")}
                                className={`rounded-md p-1.5 transition ${
                                  turn.feedbackRating === "up"
                                    ? "bg-sovereign/20 text-sovereign"
                                    : "text-textSecondary hover:bg-elevated hover:text-textPrimary"
                                }`}
                              >
                                <ThumbsUp className="h-3.5 w-3.5" aria-hidden="true" />
                              </button>
                              <button
                                type="button"
                                aria-label="Needs improvement"
                                onClick={() => void handleFeedback(turn, "down")}
                                className={`rounded-md p-1.5 transition ${
                                  turn.feedbackRating === "down"
                                    ? "bg-danger/20 text-danger"
                                    : "text-textSecondary hover:bg-elevated hover:text-textPrimary"
                                }`}
                              >
                                <ThumbsDown className="h-3.5 w-3.5" aria-hidden="true" />
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
                <div ref={chatEndRef} />
              </div>
            </div>
          )}
          <div className="composerWrap">
            {providerModeConflict && (
              <div
                role="alert"
                className="mb-2.5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-warning/40 bg-warning/10 px-3.5 py-2.5 text-xs text-amber-200"
              >
                <span className="min-w-0 flex-1">{providerModeConflict.message}</span>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setModePersisted(providerModeConflict.recommendedMode)}
                    className="rounded-lg border border-warning/40 bg-canvas px-2.5 py-1 text-[11px] font-medium text-textPrimary hover:bg-elevated"
                  >
                    Switch to {providerModeConflict.recommendedLabel}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setByokConfig(null);
                      refreshQuota(null);
                      flashNotice("Disabled custom provider; using server default.");
                    }}
                    className="rounded-lg border border-borderSubtle bg-canvas px-2.5 py-1 text-[11px] font-medium text-textSecondary hover:text-textPrimary"
                  >
                    Disable custom provider
                  </button>
                </div>
              </div>
            )}
            {/* Slash Command Popover */}
            {slashMenuMatches.length > 0 && (
              <div
                role="listbox"
                aria-label="Slash commands"
                className="absolute bottom-full left-0 right-0 z-20 mb-2 overflow-y-auto rounded-xl border border-borderSubtle bg-surface shadow-2xl"
              >
                <div className="border-b border-borderSubtle/70 px-3 py-1.5 text-[11px] font-medium text-textSecondary">
                  Quick Commands
                </div>
                {slashMenuMatches.map((item, idx) => (
                  <button
                    key={item.command}
                    type="button"
                    role="option"
                    aria-selected={idx === slashIndex}
                    onClick={() => {
                      const nextText = applySlashCommand(item.command);
                      setDraft(nextText);
                      setSlashIndex(0);
                      textareaRef.current?.focus();
                    }}
                    className={`flex w-full items-center justify-between px-3.5 py-2 text-left text-xs transition ${
                      idx === slashIndex
                        ? "bg-elevated text-textPrimary"
                        : "text-textSecondary hover:bg-elevated/60 hover:text-textPrimary"
                    }`}
                  >
                    <span className="font-mono font-semibold text-sovereign">{item.label}</span>
                    <span className="text-[11px] text-textSecondary">{item.description}</span>
                  </button>
                ))}
              </div>
            )}

            <div className="composer">
              <textarea
                ref={textareaRef}
                rows={1}
                value={draft}
                onChange={(e) => {
                  setDraft(e.target.value);
                  setSlashIndex(0);
                }}
                onKeyDown={handleComposerKeyDown}
                placeholder="Ask a question or type / for commands"
                aria-label="Ask a question"
              />
              <div className="tools">
                {(capabilities === null || capabilities.can_upload_documents) && (
                  <button
                    ref={uploadTriggerRef}
                    type="button"
                    className="uploadBtn"
                    aria-label="Upload documents"
                    title="Upload documents"
                    onClick={() => {
                      if (activeScope !== "auto") setUploadTargetCollection(activeScope);
                      setShowUploadModal(true);
                    }}
                  >
                    <Paperclip />
                  </button>
                )}
                <label className="scope">
                  <Layers />
                  <span>{activeScope === "auto" ? "All collections" : activeScopeLabel}</span>
                  <ChevronDown />
                  <select
                    aria-label="Knowledge Scope"
                    value={activeScope}
                    disabled={isStreaming}
                    onChange={(e) => handleScopeChange(e.target.value)}
                  >
                    <option value="auto">All Collections (Auto)</option>
                    {collections.map((col) => (
                      <option key={col.id} value={col.id}>
                        {friendlyCollectionName(col)} ({col.document_count})
                      </option>
                    ))}
                  </select>
                </label>
                <div role="group" aria-label="Retrieval mode" className="ragModes">
                  <button
                    aria-label="Fast RAG"
                    title="Quick answers from your documents"
                    disabled={isStreaming}
                    aria-pressed={ragMode === "fast"}
                    onClick={() => setRagMode("fast")}
                  >
                    <Zap />
                    Fast<span>RAG</span>
                  </button>
                  <button
                    aria-label="Agentic Tools"
                    title="Multi-step search and table queries"
                    disabled={isStreaming}
                    aria-pressed={ragMode === "agentic"}
                    onClick={() => setRagMode("agentic")}
                  >
                    <BrainCircuit />
                    Agentic<span>Tools</span>
                  </button>
                </div>
                {isStreaming ? (
                  <button
                    type="button"
                    onClick={handleStopStreaming}
                    aria-label="Stop generating"
                    className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-danger px-3.5 text-xs font-semibold text-white transition hover:bg-rose-500"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                    <span>Stop</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={!draft.trim() || Boolean(providerModeConflict)}
                    onClick={() => void handleSendQuestion(draft)}
                    aria-label="Send message"
                    className="sendButton"
                  >
                    <ArrowUp />
                  </button>
                )}
              </div>
            </div>
            {empty ? (
              collectionsLoaded && collections.length === 0 ? (
                <div
                  role="region"
                  aria-label="Workspace setup guidance"
                  className="mt-5 flex flex-col items-center gap-2.5 text-center"
                >
                  <p className="text-xs text-textSecondary">
                    {capabilities && !capabilities.can_upload_documents
                      ? "No document collections are loaded in this read-only demo workspace yet."
                      : "No document collections yet. Load sample policies or add your own files to start asking grounded questions."}
                  </p>
                  {(capabilities === null || capabilities.can_upload_documents) && (
                    <div className="flex flex-wrap items-center justify-center gap-2">
                      <button
                        type="button"
                        disabled={isSeeding}
                        onClick={() => void handleSeedDemos()}
                        className="rounded-full border border-borderSubtle bg-surface px-3.5 py-2 text-xs font-medium text-textPrimary transition hover:border-sovereign/50 hover:bg-elevated disabled:opacity-50"
                      >
                        {isSeeding ? "Loading sample docs..." : "Load sample HR & IT collections"}
                      </button>
                      <Link
                        href="/studio?tab=kb"
                        className="rounded-full border border-borderSubtle bg-surface px-3.5 py-2 text-xs font-medium text-textSecondary transition hover:border-sovereign/50 hover:text-textPrimary"
                      >
                        Create collection in Knowledge base
                      </Link>
                    </div>
                  )}
                </div>
              ) : (
                <div className="flex flex-col items-center gap-3">
                  <Suggestions
                    items={starters}
                    onSelect={(prompt) => {
                      setDraft(prompt);
                      textareaRef.current?.focus();
                    }}
                  />
                  <div className="flex flex-wrap items-center justify-center gap-2 text-xs">
                    <button
                      type="button"
                      onClick={() => {
                        setDraft("What documents are available?");
                        textareaRef.current?.focus();
                      }}
                      className="rounded-full border border-borderSubtle bg-surface px-3 py-1.5 text-textSecondary transition hover:border-sovereign/50 hover:text-textPrimary"
                    >
                      Explore documents
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setStarterAudience((prev) =>
                          prev === "beginner" ? "technical" : "beginner",
                        )
                      }
                      className="rounded-full border border-borderSubtle bg-surface px-3 py-1.5 text-textSecondary transition hover:border-sovereign/50 hover:text-textPrimary"
                    >
                      {starterAudience === "beginner"
                        ? "Show me technical examples"
                        : "Show me examples"}
                    </button>
                  </div>
                </div>
              )
            ) : (
              <p className="py-2 text-center text-xs text-textSecondary">
                Check the cited sources for important details.
              </p>
            )}
          </div>
        </div>
      </main>

      {/* Auto-Hidden Evidence Drawer (`0px` until a citation is clicked!) */}
      <AutoHideEvidenceDrawer
        citation={selectedCitation}
        onClose={() => setSelectedCitation(null)}
        showTechnicalIds={false}
      />

      {/* Custom Provider & Session-Only BYOK Drawer */}
      <ProviderSettingsDrawer
        open={showProviderDrawer}
        onClose={() => setShowProviderDrawer(false)}
        currentConfig={byokConfig}
        quotaStatus={quotaStatus}
        inferenceMode={inferenceMode}
        onApply={(cfg) => {
          setByokConfig(cfg);
          refreshQuota(cfg);
          if (cfg?.enabled) {
            const targetMode: InferenceMode = isByokLocal(cfg) ? "LOCAL_ONPREM" : "CLOUD_API";
            if (targetMode !== inferenceMode) {
              setModePersisted(targetMode);
              flashNotice(
                `Session BYOK active (${cfg.provider}: ${cfg.model}) · Switched to ${
                  targetMode === "CLOUD_API" ? "Fast cloud" : "Private local"
                }`,
              );
              return;
            }
            flashNotice(`Session BYOK active (${cfg.provider}: ${cfg.model})`);
            return;
          }
          flashNotice("Reset to server default provider.");
        }}
      />

      {/* Clean Upload Documents Modal */}
      {showUploadModal && (
        <div
          ref={uploadDialogRef}
          role="dialog"
          aria-modal="true"
          aria-labelledby="upload-modal-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) {
              setShowUploadModal(false);
            }
          }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
        >
          <div className="max-h-[90dvh] overflow-y-auto w-full max-w-lg rounded-2xl border border-borderSubtle bg-surface p-5 shadow-2xl">
            <div className="mb-4 flex items-center justify-between">
              <h2 id="upload-modal-title" className="text-sm font-semibold text-textPrimary">
                Upload Knowledge Documents
              </h2>
              <button
                type="button"
                aria-label="Close upload modal"
                onClick={() => setShowUploadModal(false)}
                className="rounded-md p-1 text-textSecondary hover:bg-elevated hover:text-textPrimary"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            {collections.length === 0 ? (
              <div className="space-y-3 py-4 text-center">
                <p className="text-xs text-textSecondary">
                  Load the demo collections first or create a collection in{" "}
                  <Link href="/studio?tab=kb" className="underline">
                    Developer Studio
                  </Link>
                  .
                </p>
                <button
                  type="button"
                  disabled={isSeeding}
                  onClick={() => void handleSeedDemos()}
                  className="rounded-lg bg-sovereign px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
                >
                  {isSeeding ? "Seeding..." : "Load Demo HR & IT Collections"}
                </button>
              </div>
            ) : (
              <div className="space-y-4">
                <div>
                  <label
                    htmlFor="upload-target-col"
                    className="mb-1 block text-xs font-medium text-textSecondary"
                  >
                    Destination Collection
                  </label>
                  <select
                    id="upload-target-col"
                    value={uploadTargetCollection}
                    onChange={(e) => setUploadTargetCollection(e.target.value)}
                    className="w-full rounded-lg border border-borderSubtle bg-canvas px-3 py-2 text-xs text-textPrimary focus:border-sovereign focus:outline-none"
                  >
                    {collections.map((c) => (
                      <option key={c.id} value={c.id}>
                        {friendlyCollectionName(c)}
                      </option>
                    ))}
                  </select>
                </div>

                {uploadTargetCollection && (
                  <DocumentUploader
                    collectionId={uploadTargetCollection}
                    onUploaded={(doc) => {
                      setUploadDocs((prev) => [
                        doc,
                        ...prev.filter((d) => d.doc_id !== doc.doc_id),
                      ]);
                      void refreshBootstrap();
                      broadcastSyncEvent({
                        type: "KB_UPDATED",
                        collectionId: uploadTargetCollection,
                        source: "chat",
                      });
                    }}
                    onStatusUpdated={(doc) => {
                      setUploadDocs((prev) => prev.map((d) => (d.doc_id === doc.doc_id ? doc : d)));
                    }}
                  />
                )}

                <div className="max-h-44 space-y-1.5 overflow-y-auto">
                  {uploadDocs.map((d) => (
                    <div
                      key={d.doc_id}
                      className="flex items-center justify-between rounded-lg border border-borderSubtle bg-canvas/60 px-3 py-2 text-xs"
                    >
                      <span className="truncate text-textPrimary">{d.filename}</span>
                      <span className="shrink-0 rounded bg-sovereign/15 px-2 py-0.5 font-mono text-[10px] text-sovereign">
                        {d.status} · {d.page_count}p
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
