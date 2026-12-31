import type {
  ApiErrorEnvelope,
  ChatMessageRead,
  ChatSessionRead,
  CollectionCreate,
  CollectionRead,
  DeleteResourceResponse,
  DocumentChunksResponse,
  DocumentRead,
  ExecutionTraceRead,
  FeedbackExportItem,
  MessageFeedbackRead,
  ProviderPresetsResponse,
  ProviderTestResponse,
  PublicDocumentPreviewResponse,
  PublicStudioDocumentItem,
  PublicStudioOverviewResponse,
  PublicTraceSummary,
  RateLimitQuotaStatus,
  ReadinessResponse,
  RuntimeCapabilities,
  SeedReport,
  SessionBYOKConfig,
  StudioEvalReportsResponse,
  StudioHealthResponse,
  StudioPinVerifyResponse,
  UploadDispatchResult,
  WorkspaceDiscoveryResponse,
} from "@/types/api";

export const DEFAULT_API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

const VISITOR_TOKEN_STORAGE_KEY = "sovereign_rag_visitor_token";

let studioAuthTokenMemory: string | null = null;
let visitorTokenMemory: string | null = null;

export function setStudioAuthToken(token: string | null): void {
  studioAuthTokenMemory = token?.trim() || null;
}

export function getStudioAuthToken(): string | null {
  return studioAuthTokenMemory;
}

export function setVisitorToken(token: string | null): void {
  const cleaned = token?.trim() || null;
  visitorTokenMemory = cleaned;
  if (typeof window !== "undefined") {
    try {
      if (cleaned) {
        window.sessionStorage.setItem(VISITOR_TOKEN_STORAGE_KEY, cleaned);
      } else {
        window.sessionStorage.removeItem(VISITOR_TOKEN_STORAGE_KEY);
      }
    } catch {
      // Ignore storage failures in sandboxed browsers
    }
  }
}

export function getVisitorToken(): string | null {
  if (visitorTokenMemory) {
    return visitorTokenMemory;
  }
  if (typeof window !== "undefined") {
    try {
      const stored = window.sessionStorage.getItem(VISITOR_TOKEN_STORAGE_KEY);
      if (stored) {
        visitorTokenMemory = stored;
        return stored;
      }
    } catch {
      // Ignore storage failures
    }
  }
  return null;
}

export function buildAuthHeaders(): Record<string, string> {
  const headers: Record<string, string> = {};
  const studioToken = getStudioAuthToken();
  if (studioToken) {
    headers.Authorization = `Bearer ${studioToken}`;
  }
  const visitorToken = getVisitorToken();
  if (visitorToken) {
    headers["X-Visitor-Token"] = visitorToken;
  }
  return headers;
}

export function captureSecurityHeaders(response: Response): void {
  try {
    const minted = response.headers?.get?.("X-Visitor-Token");
    if (minted && minted.trim()) {
      setVisitorToken(minted.trim());
    }
  } catch {
    // Ignore mock responses without headers.get
  }
}

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly detail: unknown;

  constructor(status: number, code: string, message: string, detail: unknown = null) {
    super(`[${code}] ${message}`);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

export async function parseErrorResponse(response: Response): Promise<ApiClientError> {
  let rawText = "";
  try {
    rawText = await response.text();
    const parsed = JSON.parse(rawText) as Partial<ApiErrorEnvelope>;
    if (parsed.error && typeof parsed.error.code === "string") {
      return new ApiClientError(
        response.status,
        parsed.error.code,
        parsed.error.message,
        parsed.error.detail ?? null,
      );
    }
  } catch {
    // Fall back to raw response status/body below
  }
  return new ApiClientError(
    response.status,
    `HTTP_${response.status}`,
    rawText || response.statusText || "Request failed",
  );
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
  baseUrl: string = DEFAULT_API_BASE_URL,
  fetchFn: typeof fetch = fetch,
): Promise<T> {
  const mergedHeaders = new Headers(init.headers);
  const authHeaders = buildAuthHeaders();
  for (const [k, v] of Object.entries(authHeaders)) {
    if (!mergedHeaders.has(k)) {
      mergedHeaders.set(k, v);
    }
  }
  const response = await fetchFn(`${baseUrl.replace(/\/$/, "")}${path}`, {
    ...init,
    credentials: init.credentials ?? "include",
    headers: mergedHeaders,
  });
  captureSecurityHeaders(response);
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as T;
}

export function fetchCollections(
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<CollectionRead[]> {
  return requestJson<CollectionRead[]>("/api/v1/collections", {}, baseUrl, fetchFn);
}

export function createCollection(
  payload: CollectionCreate,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<CollectionRead> {
  return requestJson<CollectionRead>(
    "/api/v1/collections",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    baseUrl,
    fetchFn,
  );
}

export function seedCollections(
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<SeedReport> {
  return requestJson<SeedReport>("/api/v1/collections/seed", { method: "POST" }, baseUrl, fetchFn);
}

export function fetchCollectionDocuments(
  collectionId: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<DocumentRead[]> {
  return requestJson<DocumentRead[]>(
    `/api/v1/collections/${encodeURIComponent(collectionId)}/documents`,
    {},
    baseUrl,
    fetchFn,
  );
}

export function uploadDocument(
  collectionId: string,
  file: File,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<UploadDispatchResult> {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson<UploadDispatchResult>(
    `/api/v1/collections/${encodeURIComponent(collectionId)}/documents`,
    {
      method: "POST",
      body: formData,
    },
    baseUrl,
    fetchFn,
  );
}

export function deleteDocument(
  collectionId: string,
  docId: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<DeleteResourceResponse> {
  return requestJson<DeleteResourceResponse>(
    `/api/v1/collections/${encodeURIComponent(collectionId)}/documents/${encodeURIComponent(docId)}`,
    { method: "DELETE" },
    baseUrl,
    fetchFn,
  );
}

export function pollDocumentStatus(
  docId: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<DocumentRead> {
  return requestJson<DocumentRead>(
    `/api/v1/documents/${encodeURIComponent(docId)}/status`,
    {},
    baseUrl,
    fetchFn,
  );
}

export function fetchDocumentChunks(
  docId: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<DocumentChunksResponse> {
  return requestJson<DocumentChunksResponse>(
    `/api/v1/documents/${encodeURIComponent(docId)}/chunks`,
    {},
    baseUrl,
    fetchFn,
  );
}

export function fetchAllSessions(
  limit = 100,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<ChatSessionRead[]> {
  return requestJson<ChatSessionRead[]>(
    `/api/v1/sessions?limit=${limit}`,
    {},
    baseUrl,
    fetchFn,
  );
}

export function fetchCollectionSessions(
  collectionId: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<ChatSessionRead[]> {
  return requestJson<ChatSessionRead[]>(
    `/api/v1/collections/${encodeURIComponent(collectionId)}/sessions`,
    {},
    baseUrl,
    fetchFn,
  );
}

export function renameSession(
  sessionId: string,
  title: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<ChatSessionRead> {
  return requestJson<ChatSessionRead>(
    `/api/v1/sessions/${encodeURIComponent(sessionId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    },
    baseUrl,
    fetchFn,
  );
}

export function deleteSession(
  sessionId: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<DeleteResourceResponse> {
  return requestJson<DeleteResourceResponse>(
    `/api/v1/sessions/${encodeURIComponent(sessionId)}`,
    { method: "DELETE" },
    baseUrl,
    fetchFn,
  );
}

export function fetchSessionMessages(
  sessionId: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<ChatMessageRead[]> {
  return requestJson<ChatMessageRead[]>(
    `/api/v1/sessions/${encodeURIComponent(sessionId)}/messages`,
    {},
    baseUrl,
    fetchFn,
  );
}

export function submitMessageFeedback(
  messageId: string,
  rating: "up" | "down",
  comment = "",
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<MessageFeedbackRead> {
  return requestJson<MessageFeedbackRead>(
    `/api/v1/messages/${encodeURIComponent(messageId)}/feedback`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rating, comment }),
    },
    baseUrl,
    fetchFn,
  );
}

export function fetchStudioTraces(
  sessionId?: string,
  limit = 50,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<ExecutionTraceRead[]> {
  const qs = new URLSearchParams({ limit: String(limit) });
  if (sessionId) {
    qs.set("session_id", sessionId);
  }
  return requestJson<ExecutionTraceRead[]>(
    `/api/v1/studio/traces?${qs.toString()}`,
    {},
    baseUrl,
    fetchFn,
  );
}

export function fetchStudioTraceById(
  traceId: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<ExecutionTraceRead> {
  return requestJson<ExecutionTraceRead>(
    `/api/v1/studio/traces/${encodeURIComponent(traceId)}`,
    {},
    baseUrl,
    fetchFn,
  );
}

export function fetchStudioFeedback(
  limit = 100,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<FeedbackExportItem[]> {
  return requestJson<FeedbackExportItem[]>(
    `/api/v1/studio/feedback?limit=${limit}`,
    {},
    baseUrl,
    fetchFn,
  );
}

export function fetchStudioEvalReports(
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<StudioEvalReportsResponse> {
  return requestJson<StudioEvalReportsResponse>(
    "/api/v1/studio/eval/reports",
    {},
    baseUrl,
    fetchFn,
  );
}

export function fetchStudioHealth(
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<StudioHealthResponse> {
  return requestJson<StudioHealthResponse>("/api/v1/studio/health", {}, baseUrl, fetchFn);
}

export function fetchPublicStudioOverview(
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<PublicStudioOverviewResponse> {
  return requestJson<PublicStudioOverviewResponse>(
    "/api/v1/studio/public/overview",
    {},
    baseUrl,
    fetchFn,
  );
}

export function fetchPublicStudioDocuments(
  collectionId?: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<PublicStudioDocumentItem[]> {
  const qs =
    collectionId && collectionId !== "auto"
      ? `?collection_id=${encodeURIComponent(collectionId)}`
      : "";
  return requestJson<PublicStudioDocumentItem[]>(
    `/api/v1/studio/public/documents${qs}`,
    {},
    baseUrl,
    fetchFn,
  );
}

export function fetchPublicDocumentPreview(
  docId: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<PublicDocumentPreviewResponse> {
  return requestJson<PublicDocumentPreviewResponse>(
    `/api/v1/studio/public/documents/${encodeURIComponent(docId)}/preview`,
    {},
    baseUrl,
    fetchFn,
  );
}

export function fetchPublicStudioTraces(
  limit = 20,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<PublicTraceSummary[]> {
  return requestJson<PublicTraceSummary[]>(
    `/api/v1/studio/public/traces?limit=${limit}`,
    {},
    baseUrl,
    fetchFn,
  );
}

export async function verifyStudioPin(
  pin: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<StudioPinVerifyResponse> {
  const res = await requestJson<StudioPinVerifyResponse>(
    "/api/v1/studio/verify-pin",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pin }),
    },
    baseUrl,
    fetchFn,
  );
  if (res.authorized && res.auth_token) {
    setStudioAuthToken(res.auth_token);
  } else if (!res.authorized) {
    setStudioAuthToken(null);
  }
  return res;
}

export function buildByokHeaders(
  config: SessionBYOKConfig | null | undefined,
): Record<string, string> {
  if (!config || !config.enabled) {
    return {};
  }
  const headers: Record<string, string> = {};
  if (config.apiKey.trim()) {
    headers["X-LLM-API-Key"] = config.apiKey.trim();
  }
  if (config.provider.trim()) {
    headers["X-LLM-Provider"] = config.provider.trim();
  }
  if (config.baseUrl.trim()) {
    headers["X-LLM-Base-URL"] = config.baseUrl.trim();
  }
  if (config.model.trim()) {
    headers["X-LLM-Model"] = config.model.trim();
  }
  return headers;
}

export async function fetchRuntimeCapabilities(
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<RuntimeCapabilities | null> {
  try {
    const data = await requestJson<Partial<RuntimeCapabilities>>(
      "/api/v1/capabilities",
      {},
      baseUrl,
      fetchFn,
    );
    if (
      !data ||
      typeof data.can_upload_documents !== "boolean" ||
      typeof data.public_demo_mode !== "boolean"
    ) {
      return null;
    }
    return data as RuntimeCapabilities;
  } catch {
    // Graceful fallback when running against an older backend lacking /api/v1/capabilities
    return null;
  }
}

export async function fetchWorkspaceDiscovery(
  collectionId?: string,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<WorkspaceDiscoveryResponse | null> {
  try {
    const qs =
      collectionId && collectionId !== "auto"
        ? `?collection_id=${encodeURIComponent(collectionId)}`
        : "";
    const data = await requestJson<Partial<WorkspaceDiscoveryResponse>>(
      `/api/v1/workspace/discovery${qs}`,
      { cache: "no-store" },
      baseUrl,
      fetchFn,
    );
    if (!data || !Array.isArray(data.collections)) {
      return null;
    }
    return data as WorkspaceDiscoveryResponse;
  } catch {
    return null;
  }
}

export function fetchProviderPresets(
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<ProviderPresetsResponse> {
  return requestJson<ProviderPresetsResponse>("/api/v1/providers/presets", {}, baseUrl, fetchFn);
}

export function fetchProviderQuota(
  byokConfig?: SessionBYOKConfig | null,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<RateLimitQuotaStatus> {
  const headers = buildByokHeaders(byokConfig);
  return requestJson<RateLimitQuotaStatus>(
    "/api/v1/providers/quota",
    { headers },
    baseUrl,
    fetchFn,
  );
}

export function testCustomProvider(
  config: SessionBYOKConfig,
  baseUrl?: string,
  fetchFn?: typeof fetch,
): Promise<ProviderTestResponse> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...buildByokHeaders({ ...config, enabled: true }),
  };
  return requestJson<ProviderTestResponse>(
    "/api/v1/providers/test",
    {
      method: "POST",
      headers,
      body: JSON.stringify({
        provider: config.provider,
        base_url: config.baseUrl,
        model: config.model,
      }),
    },
    baseUrl,
    fetchFn,
  );
}

export async function fetchReadyProbe(
  baseUrl: string = DEFAULT_API_BASE_URL,
  fetchFn: typeof fetch = fetch,
): Promise<ReadinessResponse> {
  const response = await fetchFn(`${baseUrl.replace(/\/$/, "")}/ready`);
  try {
    return (await response.json()) as ReadinessResponse;
  } catch {
    return {
      status: "degraded",
      checks: { api: `http_${response.status}` },
    };
  }
}
