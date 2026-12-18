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
  Send,
  Shield,
  ShieldCheck,
  Sliders,
  Sparkles,
  Square,
  Terminal,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AutoHideEvidenceDrawer } from "@/components/AutoHideEvidenceDrawer";
import { DocumentUploader } from "@/components/DocumentUploader";
import { formatFriendlyDocLabel, MarkdownAnswer } from "@/components/MarkdownAnswer";
import { ProviderSettingsDrawer } from "@/components/ProviderSettingsDrawer";
import {
  buildByokHeaders,
  deleteSession,
  fetchAllSessions,
  fetchCollectionDocuments,
  fetchCollections,
  fetchProviderQuota,
  fetchSessionMessages,
  renameSession,
  seedCollections,
  submitMessageFeedback,
} from "@/lib/api-client";
import { streamChatEvents } from "@/lib/sse-client";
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
  SessionBYOKConfig,
  StreamTurnStatus,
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
  detectedLanguage?: LanguageCode;
  attempts?: AttemptTraceRecord[];
  agentTrace?: NodeStatusEventPayload[];
  totalLatencyMs?: number;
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
      title: "Overtime & Public Holiday Claim",
      prompt: "Apa prosedur tuntutan OT kalau kerja public holiday?",
    },
    {
      title: "Disaster Recovery SLA Targets",
      prompt: "What are the RPO and RTO targets for Tier-1 Critical workloads?",
    },
    {
      title: "PDPA Data Sovereignty Rules",
      prompt: "Which inference mode is permitted for CONFIDENTIAL NRIC/salary records under PDPA?",
    },
    {
      title: "Compare Hardware Specifications",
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
      prompt: "What is the notification deadline under PDPA Section 12B for a personal data breach?",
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
      prompt: "List the three mandatory safety pre-conditions before hot-swapping a failed U.2 NVMe bay.",
    },
    {
      title: "STONITH Quorum Fencing",
      prompt: "Explain STONITH quorum fencing and post-failover /ready verification steps.",
    },
  ],
};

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
    return `Telah menyemak ${scopeMs} — 0 padanan disahkan ditemui. Tiada andaian luar ditambah.`;
  }
  if (lang === "mixed") {
    const scopeMs =
      checkedNames.length > 0 ? joinNames(checkedNames, "dan") : "dokumen ruang kerja anda";
    return `Telah menyemak ${scopeMs} — 0 padanan disahkan ditemui (0 verified matches; no external assumptions added).`;
  }
  const scopeEn =
    checkedNames.length > 0 ? joinNames(checkedNames, "and") : "your workspace documents";
  return `Checked ${scopeEn} — 0 verified matches found. No external assumptions were added.`;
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

  if (turn.intentRoute === "explain_previous") {
    return sourceCount > 0
      ? `Explained previous answer · Verified (${sourceCount} ${sourceWord})`
      : "Explained previous answer";
  }
  if (turn.intentRoute === "direct") {
    return "Direct response";
  }
  if (turn.fallbackApplied || checkedNames.length > 1) {
    const count = Math.max(checkedNames.length, turn.searchedCollections?.length ?? 2);
    return turn.refusalTriggered
      ? `Checked ${count} collections · 0 verified matches`
      : `Checked ${count} collections · Fallback applied`;
  }
  const scopeLabel = checkedNames[0] || "Workspace";
  if (turn.refusalTriggered) {
    return `Searched ${scopeLabel} · 0 verified matches`;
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
  const [activeScope, setActiveScope] = useState<string>("auto");
  const [inferenceMode, setInferenceMode] = useState<InferenceMode>("LOCAL_ONPREM");
  const [ragMode, setRagMode] = useState<RagMode>("fast");

  const [sessions, setSessions] = useState<ChatSessionRead[]>([]);
  const [sessionSearch, setSessionSearch] = useState("");
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [editingSessionId, setEditingSessionId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState("");

  const [messages, setMessages] = useState<ChatTurn[]>([]);
  const [draft, setDraft] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingNodes, setStreamingNodes] = useState<NodeStatusEventPayload[]>([]);
  const [expandedTraces, setExpandedTraces] = useState<Record<string, boolean>>({});
  const [selectedCitation, setSelectedCitation] = useState<CitationItem | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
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

  const loadSessionMessages = useCallback(async (sessionId: string) => {
    try {
      const history = await fetchSessionMessages(sessionId);
      setActiveSessionId(sessionId);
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
              ? m.citations[0].citation_mode ?? "inline"
              : "none",
          routedCollectionName,
          searchedCollectionNames,
          fallbackApplied,
          intentRoute,
          detectedLanguage,
          agentTrace: m.agent_trace ?? [],
          totalLatencyMs: m.latency_ms,
          streamStatus: "completed",
          refusalTriggered: m.citations.length === 0 && Boolean(refusalEvent),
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
      if (list.length > 0) {
        setUploadTargetCollection((prev) =>
          prev && list.some((c) => c.id === prev) ? prev : list[0].id,
        );
      }
    }
    if (sessRes.status === "fulfilled") {
      const sessList = sessRes.value;
      setSessions(sessList);
      if (typeof window !== "undefined") {
        const savedId = window.localStorage.getItem(LAST_SESSION_STORAGE_KEY);
        if (savedId && sessList.some((s) => s.session_id === savedId)) {
          await loadSessionMessages(savedId);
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
      setInferenceMode(savedMode);
    }
    void refreshBootstrap();
    refreshQuota(null);
  }, [refreshBootstrap, refreshQuota]);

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
    setInferenceMode(mode);
    writePersistedInferenceMode(mode);
    broadcastSyncEvent({ type: "MODE_CHANGED", mode, source: "chat" });
  };

  const flashNotice = (text: string) => {
    setStatusNotice(text);
    window.setTimeout(() => {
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
    } finally {
      setIsSeeding(false);
    }
  };

  const handleNewChat = () => {
    abortControllerRef.current?.abort();
    setIsStreaming(false);
    setStreamingNodes([]);
    setActiveSessionId(null);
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
    await loadSessionMessages(session.session_id);
  };

  const handleRenameSubmit = async (sessionId: string) => {
    const trimmed = editingTitle.trim();
    if (!trimmed) {
      setEditingSessionId(null);
      return;
    }
    try {
      const updated = await renameSession(sessionId, trimmed);
      setSessions((prev) =>
        prev.map((s) => (s.session_id === sessionId ? updated : s)),
      );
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
        setActiveScope("malaysian_enterprise_policy");
        flashNotice("Scoped to HR & Enterprise Policies");
        return "";
      case "/it":
        setActiveScope("it_infra_sops");
        flashNotice("Scoped to IT Infrastructure SOPs");
        return "";
      case "/auto":
        setActiveScope("auto");
        flashNotice("Auto-Routing enabled across all collections");
        return "";
      case "/local":
        setModePersisted("LOCAL_ONPREM");
        flashNotice("Switched to Private Local Mode");
        return "";
      case "/cloud":
        setModePersisted("CLOUD_API");
        flashNotice("Switched to Fast Cloud Mode");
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
  ) => {
    let question = rawInput.trim();
    let scopeToUse = overrideScope ?? activeScope;
    let modeToUse = overrideMode ?? inferenceMode;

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
        setActiveScope(scopeToUse);
        flashNotice("Scoped to HR & Enterprise Policies");
      } else if (cmd === "/it") {
        scopeToUse = "it_infra_sops";
        setActiveScope(scopeToUse);
        flashNotice("Scoped to IT Infrastructure SOPs");
      } else if (cmd === "/auto") {
        scopeToUse = "auto";
        setActiveScope(scopeToUse);
        flashNotice("Auto-Routing enabled across all collections");
      } else if (cmd === "/local") {
        modeToUse = "LOCAL_ONPREM";
        setModePersisted(modeToUse);
        flashNotice("Switched to Private Local Mode");
      } else if (cmd === "/cloud") {
        modeToUse = "CLOUD_API";
        setModePersisted(modeToUse);
        flashNotice("Switched to Fast Cloud Mode");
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

    setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);
    setIsStreaming(true);
    setStreamingNodes([]);

    const controller = new AbortController();
    abortControllerRef.current = controller;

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
          session_id: activeSessionId,
          inference_mode: modeToUse,
          rag_mode: ragMode,
        },
        extraHeaders: buildByokHeaders(byokConfig),
        signal: controller.signal,
        onEvent: (event) => {
          if (event.type === "node_status") {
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
            receivedDone = true;
            setActiveSessionId(event.payload.session_id);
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
                      routedCollectionName: event.payload.routed_collection_name,
                      searchedCollections: event.payload.searched_collections,
                      searchedCollectionNames: event.payload.searched_collection_names,
                      fallbackApplied: event.payload.fallback_applied,
                      intentRoute: event.payload.intent_route,
                      detectedLanguage: event.payload.detected_language,
                      attempts: event.payload.attempts,
                      agentTrace: liveNodes,
                      totalLatencyMs: event.payload.total_latency_ms,
                      retriesUsed: event.payload.retries_used,
                      citationMode: event.payload.citation_mode ?? m.citationMode,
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
            void fetchAllSessions(100).then(setSessions).catch(() => {});
            refreshQuota(byokConfig);
          } else if (event.type === "error") {
            receivedError = true;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantTempId
                  ? { ...m, streamStatus: "failed", errorBanner: event.payload }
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
      if (!(err instanceof DOMException && err.name === "AbortError") && !controller.signal.aborted) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantTempId
              ? {
                  ...m,
                  streamStatus: "failed",
                  errorBanner: {
                    code: "CONNECTION_ERROR",
                    message:
                      err instanceof Error
                        ? err.message
                        : "Unable to reach the assistant server.",
                    recoverable: true,
                  },
                }
              : m,
          ),
        );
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
      if (overrideScope) {
        setActiveScope(overrideScope);
      }
      if (overrideMode) {
        setModePersisted(overrideMode);
      }
      void handleSendQuestion(prevQ, overrideScope, overrideMode);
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

  const groupedSessions = useMemo(
    () => groupSessionsByDate(filteredSessions),
    [filteredSessions],
  );

  const starters = STARTERS_BY_SCOPE[activeScope] ?? STARTERS_BY_SCOPE.auto;

  const renderSidebarContent = () => (
    <div className="flex h-full w-[260px] flex-col border-r border-borderSubtle bg-surface">
      {/* Top Action: New Chat + Workspace Scope */}
      <div className="space-y-3 border-b border-borderSubtle p-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Shield className="h-4 w-4 text-sovereign" aria-hidden="true" />
            <span className="text-sm font-semibold tracking-tight text-textPrimary">
              Sovereign AI
            </span>
          </div>
          <button
            type="button"
            aria-label="Collapse sidebar"
            onClick={() => {
              setSidebarCollapsed(true);
              setMobileMenuOpen(false);
            }}
            className="rounded-md p-1 text-textSecondary transition hover:bg-elevated hover:text-textPrimary"
          >
            <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <button
          type="button"
          onClick={handleNewChat}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-sovereign px-3 py-2 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sovereign"
        >
          <Plus className="h-4 w-4" aria-hidden="true" />
          <span>New Chat</span>
        </button>

        {/* Clean Workspace / Collection Selector */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <label
              htmlFor="chat-scope-select"
              className="text-[11px] font-medium text-textSecondary"
            >
              Knowledge Scope
            </label>
            <button
              type="button"
              onClick={() => setShowUploadModal(true)}
              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-sovereign hover:bg-sovereign/10"
            >
              <Upload className="h-3 w-3" aria-hidden="true" />
              <span>Upload</span>
            </button>
          </div>
          <select
            id="chat-scope-select"
            aria-label="Knowledge Scope"
            value={activeScope}
            onChange={(e) => setActiveScope(e.target.value)}
            className="w-full rounded-lg border border-borderSubtle bg-canvas px-2.5 py-1.5 text-xs text-textPrimary focus:border-sovereign focus:outline-none"
          >
            <option value="auto">All Collections (Auto)</option>
            {collections.map((col) => (
              <option key={col.id} value={col.id}>
                {friendlyCollectionName(col)} ({col.document_count})
              </option>
            ))}
          </select>
        </div>

        {collections.length === 0 && (
          <button
            type="button"
            disabled={isSeeding}
            onClick={() => void handleSeedDemos()}
            className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-sovereign/40 bg-sovereign/10 px-2.5 py-1.5 text-xs font-medium text-sovereign transition hover:bg-sovereign/20 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{isSeeding ? "Loading Demo Docs..." : "Load Demo Knowledge Base"}</span>
          </button>
        )}
      </div>

      {/* Middle: Search + Past Sessions Grouped by Date */}
      <div className="flex min-h-0 flex-1 flex-col p-3">
        <div className="relative mb-2.5">
          <Search
            className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-textSecondary"
            aria-hidden="true"
          />
          <input
            type="search"
            value={sessionSearch}
            onChange={(e) => setSessionSearch(e.target.value)}
            placeholder="Search conversations..."
            aria-label="Search conversations"
            className="w-full rounded-lg border border-borderSubtle bg-canvas py-1.5 pl-8 pr-2.5 text-xs text-textPrimary placeholder:text-textSecondary focus:border-sovereign focus:outline-none"
          />
        </div>

        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto pr-0.5">
          {groupedSessions.length === 0 ? (
            <p className="py-6 text-center text-xs text-textSecondary">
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
                          <div className="flex shrink-0 items-center gap-0.5 opacity-70 transition group-hover:opacity-100">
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

      {/* Bottom: Friendly Privacy Mode Toggle + Developer Studio Link */}
      <div className="space-y-2 border-t border-borderSubtle p-3">
        <div
          role="group"
          aria-label="Privacy and speed mode"
          className="grid grid-cols-2 gap-1 rounded-lg border border-borderSubtle bg-canvas p-1"
        >
          <button
            type="button"
            disabled={isStreaming}
            onClick={() => setModePersisted("LOCAL_ONPREM")}
            className={`flex items-center justify-center gap-1 rounded-md px-2 py-1.5 text-[11px] font-medium transition ${
              inferenceMode === "LOCAL_ONPREM"
                ? "bg-sovereign/20 text-sovereign ring-1 ring-sovereign/40"
                : "text-textSecondary hover:text-textPrimary"
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Private Local</span>
          </button>
          <button
            type="button"
            disabled={isStreaming}
            onClick={() => setModePersisted("CLOUD_API")}
            className={`flex items-center justify-center gap-1 rounded-md px-2 py-1.5 text-[11px] font-medium transition ${
              inferenceMode === "CLOUD_API"
                ? "bg-cloud/20 text-indigo-300 ring-1 ring-cloud/40"
                : "text-textSecondary hover:text-textPrimary"
            }`}
          >
            <CloudLightning className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Fast Cloud</span>
          </button>
        </div>

        <Link
          href="/studio"
          className="flex w-full items-center justify-between rounded-lg border border-borderSubtle/80 bg-canvas/60 px-3 py-2 text-xs font-medium text-textSecondary transition hover:border-sovereign/40 hover:text-textPrimary"
        >
          <span className="flex items-center gap-2">
            <Terminal className="h-3.5 w-3.5 text-sovereign" aria-hidden="true" />
            <span>Developer Studio</span>
          </span>
          <span aria-hidden="true">-&gt;</span>
        </Link>
      </div>
    </div>
  );

  return (
    <div className="flex h-screen overflow-hidden bg-canvas text-textPrimary">
      {/* Desktop Collapsible Left Sidebar */}
      {!sidebarCollapsed && <div className="hidden lg:flex">{renderSidebarContent()}</div>}

      {/* Mobile Slide-Over Sidebar */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="relative z-10 flex">{renderSidebarContent()}</div>
          <button
            type="button"
            aria-label="Close navigation"
            onClick={() => setMobileMenuOpen(false)}
            className="flex-1 bg-black/60"
          />
        </div>
      )}

      {/* Center Main Chat Canvas */}
      <main className="flex min-w-0 flex-1 flex-col bg-canvas">
        {/* Minimal Calm Header */}
        <header className="flex h-14 shrink-0 items-center justify-between border-b border-borderSubtle/70 bg-canvas/90 px-4">
          <div className="flex items-center gap-2.5">
            <button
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
            <div className="flex items-center gap-2">
              <span className="text-sm font-medium text-textPrimary">{activeScopeLabel}</span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {statusNotice && (
              <span
                role="status"
                className="rounded-full border border-sovereign/30 bg-sovereign/10 px-2.5 py-1 text-[11px] text-emerald-200"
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
            <button
              type="button"
              aria-label="Provider Settings"
              onClick={() => setShowProviderDrawer(true)}
              className="inline-flex items-center gap-1 rounded-full border border-borderSubtle bg-surface px-2.5 py-1 text-[11px] font-medium text-textSecondary transition hover:border-sovereign/50 hover:text-textPrimary"
            >
              <Sliders className="h-3 w-3 text-sovereign" aria-hidden="true" />
              <span className="hidden md:inline">Provider / BYOK</span>
            </button>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${
                inferenceMode === "LOCAL_ONPREM"
                  ? "border-sovereign/35 bg-sovereign/10 text-sovereign"
                  : "border-cloud/35 bg-cloud/10 text-indigo-300"
              }`}
            >
              {inferenceMode === "LOCAL_ONPREM" ? (
                <>
                  <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Private Local Mode</span>
                </>
              ) : (
                <>
                  <CloudLightning className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Fast Cloud Mode</span>
                </>
              )}
            </span>
          </div>
        </header>

        {/* Scrollable Conversation Area */}
        <div className="flex-1 overflow-y-auto px-4 py-6">
          {messages.length === 0 ? (
            <div className="mx-auto flex max-w-2xl flex-col items-center justify-center py-12 text-center">
              <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl border border-sovereign/30 bg-sovereign/10">
                <Shield className="h-6 w-6 text-sovereign" aria-hidden="true" />
              </div>
              <h1 className="text-2xl font-semibold tracking-tight text-textPrimary">
                How can I help with your documents today?
              </h1>
              <p className="mt-2 max-w-lg text-sm text-textSecondary">
                Ask in English, Bahasa Melayu, or mixed workplace BM-EN. Every answer is grounded
                strictly in your verified internal documents with clickable page citations.
              </p>

              <div className="mt-8 grid w-full gap-3 text-left sm:grid-cols-2">
                {starters.map((item) => (
                  <button
                    key={item.title}
                    type="button"
                    disabled={isStreaming}
                    onClick={() => void handleSendQuestion(item.prompt)}
                    className="group rounded-xl border border-borderSubtle bg-surface/80 p-4 transition hover:border-sovereign/50 hover:bg-elevated focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sovereign disabled:opacity-50"
                  >
                    <p className="text-xs font-semibold text-textPrimary group-hover:text-sovereign">
                      {item.title}
                    </p>
                    <p className="mt-1 text-xs leading-relaxed text-textSecondary">{item.prompt}</p>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-6 pb-4">
              {messages.map((turn, idx) => {
                const isLastAssistant =
                  turn.role === "assistant" && idx === messages.length - 1;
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

                const showTracePill =
                  !isActivelyStreamingTurn &&
                  turn.streamStatus === "completed" &&
                  !turn.errorBanner &&
                  Boolean(
                    turn.routedCollectionName ||
                      turn.intentRoute ||
                      (turn.searchedCollectionNames && turn.searchedCollectionNames.length > 0),
                  );
                const isTraceExpanded = Boolean(expandedTraces[turn.id]);
                const topScore = showTracePill ? computeTopRerankerScore(turn) : null;
                const rewrittenQueries = showTracePill ? extractRewrittenQueries(turn) : [];
                const isRefusalCard = Boolean(turn.refusalTriggered && turn.citations.length === 0);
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
                                <span className={isRefusalCard ? "text-warning" : "text-sovereign"}>
                                  {isRefusalCard
                                    ? "Graceful Refusal"
                                    : `Grounded (${turn.citations.length} source${turn.citations.length === 1 ? "" : "s"})`}
                                </span>
                              </span>
                              {typeof turn.totalLatencyMs === "number" && turn.totalLatencyMs > 0 && (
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
                      {turn.content ? (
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
                          <div className="flex items-start gap-2">
                            <AlertTriangle
                              className="mt-0.5 h-4 w-4 shrink-0 text-warning"
                              aria-hidden="true"
                            />
                            <span>{buildLocalizedRefusalWarning(turn)}</span>
                          </div>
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
                                  {formatFriendlyDocLabel(cit.filename || cit.doc_id)} · p.{cit.page}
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
          )}
        </div>

        {/* Bottom Composer with Floating Slash Command Palette */}
        <div className="shrink-0 border-t border-borderSubtle/70 bg-canvas px-4 py-3.5">
          <div className="relative mx-auto max-w-3xl">
            {/* Slash Command Popover */}
            {slashMenuMatches.length > 0 && (
              <div
                role="listbox"
                aria-label="Slash commands"
                className="absolute bottom-full left-0 right-0 z-20 mb-2 overflow-hidden rounded-xl border border-borderSubtle bg-surface shadow-2xl"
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

            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div
                role="group"
                aria-label="Retrieval mode"
                className="inline-flex items-center rounded-lg border border-borderSubtle bg-surface p-0.5 text-[11px]"
              >
                <button
                  type="button"
                  disabled={isStreaming}
                  aria-pressed={ragMode === "fast"}
                  onClick={() => setRagMode("fast")}
                  className={`rounded-md px-2.5 py-1 font-medium transition ${
                    ragMode === "fast"
                      ? "bg-sovereign/20 text-sovereign"
                      : "text-textSecondary hover:text-textPrimary"
                  }`}
                >
                  Fast RAG
                </button>
                <button
                  type="button"
                  disabled={isStreaming}
                  aria-pressed={ragMode === "agentic"}
                  onClick={() => setRagMode("agentic")}
                  className={`rounded-md px-2.5 py-1 font-medium transition ${
                    ragMode === "agentic"
                      ? "bg-indigo-500/20 text-indigo-300"
                      : "text-textSecondary hover:text-textPrimary"
                  }`}
                >
                  Agentic Tools
                </button>
              </div>
              <span className="text-[11px] text-textSecondary">
                {ragMode === "agentic"
                  ? "Multi-step tool calling (max 5 steps, hybrid search + tabular SQL)"
                  : "Bounded adaptive LangGraph pipeline (fast single-pass default)"}
              </span>
            </div>

            <div className="flex items-end gap-2 rounded-2xl border border-borderSubtle bg-surface p-2 focus-within:border-sovereign/70">
              <textarea
                ref={textareaRef}
                rows={1}
                value={draft}
                onChange={(e) => {
                  setDraft(e.target.value);
                  setSlashIndex(0);
                }}
                onKeyDown={handleComposerKeyDown}
                placeholder="Ask a question or type / for quick commands (/hr, /it, /auto, /local, /cloud)..."
                className="max-h-36 min-h-[40px] flex-1 resize-none bg-transparent px-2.5 py-2 text-sm text-textPrimary placeholder:text-textSecondary focus:outline-none"
              />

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
                  disabled={!draft.trim()}
                  onClick={() => void handleSendQuestion(draft)}
                  aria-label="Send message"
                  className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-sovereign px-4 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <Send className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Send</span>
                </button>
              )}
            </div>
            <p className="mt-1.5 text-center text-[11px] text-textSecondary">
              Answers are grounded strictly in your uploaded workspace documents. Click any source
              badge to verify the original excerpt.
            </p>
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
        onApply={(cfg) => {
          setByokConfig(cfg);
          refreshQuota(cfg);
          flashNotice(
            cfg?.enabled
              ? `Session BYOK active (${cfg.provider}: ${cfg.model})`
              : "Reset to server default provider.",
          );
        }}
      />

      {/* Clean Upload Documents Modal */}
      {showUploadModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div className="w-full max-w-lg rounded-2xl border border-borderSubtle bg-surface p-5 shadow-2xl">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-textPrimary">Upload Knowledge Documents</h2>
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
                  Load the demo collections first or create a collection in Developer Studio.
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
                      setUploadDocs((prev) => [doc, ...prev.filter((d) => d.doc_id !== doc.doc_id)]);
                      void refreshBootstrap();
                      broadcastSyncEvent({
                        type: "KB_UPDATED",
                        collectionId: uploadTargetCollection,
                        source: "chat",
                      });
                    }}
                    onStatusUpdated={(doc) => {
                      setUploadDocs((prev) =>
                        prev.map((d) => (d.doc_id === doc.doc_id ? doc : d)),
                      );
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
