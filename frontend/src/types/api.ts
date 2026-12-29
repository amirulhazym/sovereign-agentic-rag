/**
 * Strict TypeScript domain contracts mirroring FastAPI Pydantic v2 responses
 * and typed SSE wire events from `POST /api/v1/chat/stream` (v3.1).
 */

export type InferenceMode = "LOCAL_ONPREM" | "CLOUD_API";

export type RagMode = "fast" | "agentic";

export type DocumentStatus = "PENDING" | "INDEXING" | "READY" | "FAILED";

export type LanguageCode = "en" | "ms" | "mixed";

export type DocType = "pdf" | "md" | "txt" | "docx" | "xlsx" | "csv" | "png" | "jpg";

export type CitationMode = "inline" | "retrieved_reference" | "none";

export type IntentRoute =
  | "direct"
  | "explain_previous"
  | "retry_previous"
  | "followup_lookup"
  | "single_collection"
  | "multi_doc_compare"
  | "agentic_tools";

export type StreamTurnStatus =
  | "routing"
  | "retrieving"
  | "grading"
  | "generating"
  | "completed"
  | "failed"
  | "cancelled";

export interface CollectionRead {
  id: string;
  name: string;
  description: string;
  is_seeded: boolean;
  document_count: number;
  created_at: string;
}

export interface CollectionCreate {
  id: string;
  name: string;
  description?: string;
  is_seeded?: boolean;
}

export interface DocumentRead {
  doc_id: string;
  collection_id: string;
  filename: string;
  doc_type: DocType;
  language: LanguageCode;
  content_hash: string;
  page_count: number;
  chunk_count: number;
  status: DocumentStatus;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface UploadDispatchResult {
  document: DocumentRead;
  deduplicated: boolean;
}

export interface DeleteResourceResponse {
  deleted: boolean;
  resource_id: string;
}

export interface ParentChunkRecord {
  parent_id: string;
  doc_id: string;
  collection_id: string;
  filename: string;
  page_number: number;
  section_header: string;
  breadcrumb: string;
  content: string;
  token_count: number;
}

export interface ChildChunkRecord {
  child_id: string;
  parent_id: string;
  doc_id: string;
  collection_id: string;
  filename: string;
  page_number: number;
  language: LanguageCode;
  doc_type: DocType;
  breadcrumb: string;
  content: string;
}

export interface DocumentChunkView {
  parent: ParentChunkRecord;
  children: ChildChunkRecord[];
}

export interface DocumentChunksResponse {
  document: DocumentRead;
  parent_count: number;
  child_count: number;
  chunks: DocumentChunkView[];
}

export interface SeedReport {
  collections_created: number;
  documents_ingested: number;
  documents_skipped_duplicate: number;
  collection_ids: string[];
}

export interface CitationItem {
  citation_key: string;
  doc_id: string;
  filename: string;
  page: number;
  score: number;
  breadcrumb: string;
  snippet: string;
  content?: string;
  citation_mode?: "inline" | "retrieved_reference";
}

export interface RerankerCandidateTrace {
  parent_id: string;
  doc_id: string;
  filename: string;
  page: number;
  score: number;
  used: boolean;
  breadcrumb?: string;
}

export interface AttemptTraceRecord {
  attempt: number;
  rewritten_queries: string[];
  collections_searched?: string[];
  retrieved_count: number;
  reranker_candidates: RerankerCandidateTrace[];
  grader_decision: string;
  grader_reason: string;
  grader_bypassed: boolean;
}

export interface ChatStreamRequest {
  collection_id: string;
  question: string;
  session_id?: string | null;
  inference_mode?: InferenceMode | null;
  rag_mode?: RagMode;
  language_filter?: LanguageCode | null;
  doc_type_filter?: DocType | null;
}

export interface NodeStatusEventPayload {
  node: string;
  status: string;
  attempt: number;
  latency_ms: number;
  detail: string;
  metadata?: Record<string, unknown>;
}

export interface TokenEventPayload {
  delta: string;
}

export interface CitationsEventPayload {
  sources: CitationItem[];
  citation_mode?: CitationMode;
}

export interface StageSpan {
  stage: string;
  parent_stage?: string | null;
  request_id?: string;
  start_ms: number;
  end_ms: number;
  duration_ms: number;
  candidate_count?: number | null;
  cache_hit?: boolean | null;
  cold_start?: boolean | null;
  retry_count?: number;
  fallback_reason?: string | null;
}

export interface StageTelemetry {
  request_id?: string | null;
  intent?: string | null;
  effective_route?: string | null;
  reason_code?: string | null;
  task_type?: string | null;
  evidence_source?: string | null;
  context_policy?: string | null;
  response_provenance?: string | null;
  queue_ms?: number | null;
  workspace_probe_ms?: number | null;
  router_ms?: number | null;
  semantic_ms?: number | null;
  embedding_ms?: number | null;
  retrieval_ms?: number | null;
  hydration_ms?: number | null;
  reranker_ms?: number | null;
  rerank_original_ms?: number | null;
  rerank_expanded_ms?: number | null;
  provider_ttft_ms?: number | null;
  user_visible_ttft_ms?: number | null;
  total_latency_ms?: number | null;
  provider_call_count?: number | null;
  tool_call_count?: number | null;
  retry_count?: number | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  cached_tokens?: number | null;
  reasoning_mode?: string | null;
  reasoning_effort?: string | null;
  estimated_cost_usd?: number | null;
  cost_source?: "provider_reported" | "estimated" | "zero_deterministic" | "unknown" | null;
  quota_consumed?: boolean | null;
  cold_start?: boolean | null;
  cancelled?: boolean;
  spans?: StageSpan[];
}

export interface ResponseSegment {
  type:
    | "social_text"
    | "verified_claim"
    | "retrieved_reference"
    | "product_metadata"
    | "grounded_transform"
    | "partial_refusal"
    | "insufficient_evidence"
    | "budget_exhausted"
    | "technical_error";
  text: string;
  citations: string[];
}

export interface DoneEventPayload {
  message_id: string;
  session_id: string;
  mode: InferenceMode;
  rag_mode?: RagMode;
  retries_used: number;
  cache_hit_tokens: number;
  total_latency_ms: number;
  refusal_triggered: boolean;
  trace_id?: string;
  ttft_ms?: number;
  prompt_tokens?: number;
  completion_tokens?: number;
  routed_collection_id?: string;
  routed_collection_name?: string;
  intent_route?: IntentRoute;
  detected_language?: LanguageCode;
  searched_collections?: string[];
  searched_collection_names?: string[];
  fallback_applied?: boolean;
  citation_mode?: CitationMode;
  attempts?: AttemptTraceRecord[];
  conversation_action?: string | null;
  refusal_reason?: string | null;
  telemetry?: StageTelemetry | null;
  segments?: ResponseSegment[] | null;
}

export interface ErrorEventPayload {
  code: string;
  message: string;
  recoverable: boolean;
  byokBypassable?: boolean;
}

export type SSEEvent =
  | { type: "node_status"; payload: NodeStatusEventPayload }
  | { type: "token"; payload: TokenEventPayload }
  | { type: "citations"; payload: CitationsEventPayload }
  | { type: "done"; payload: DoneEventPayload }
  | { type: "error"; payload: ErrorEventPayload };

export interface ChatSessionRead {
  session_id: string;
  collection_id: string | null;
  title: string;
  created_at: string;
}

export interface ChatMessageRead {
  message_id: string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  inference_mode: InferenceMode;
  citations: CitationItem[];
  agent_trace: NodeStatusEventPayload[];
  cache_hit_tokens: number;
  latency_ms: number;
  response_provenance?: string;
  source_message_id?: string | null;
  segments?: ResponseSegment[];
  created_at: string;
}

export interface MessageFeedbackRead {
  feedback_id: string;
  message_id: string;
  session_id: string;
  rating: "up" | "down";
  comment: string;
  created_at: string;
}

export interface FeedbackExportItem {
  feedback_id: string;
  message_id: string;
  session_id: string;
  collection_id: string;
  rating: "up" | "down";
  comment: string;
  question: string;
  answer: string;
  citations: CitationItem[];
  inference_mode: string;
  created_at: string;
}

export interface ExecutionTraceRead {
  trace_id: string;
  message_id: string;
  session_id: string;
  collection_id: string;
  question: string;
  inference_mode: string;
  attempts: AttemptTraceRecord[];
  rewritten_queries: string[];
  reranker_candidates: RerankerCandidateTrace[];
  grader_verdict: string;
  ttft_ms: number;
  total_latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  cache_hit_tokens: number;
  refusal_triggered: boolean;
  citation_count: number;
  intent_route?: string;
  searched_collections?: string[];
  fallback_applied?: boolean;
  created_at: string;
}

export interface EvalJudgeSummary {
  judge_name: string;
  sample_count: number;
  runs_per_sample: number;
  mean_faithfulness: number;
  mean_answer_relevancy: number;
  mean_context_recall: number;
  mean_context_precision?: number;
  mean_refusal_accuracy?: number;
  mean_composite_score: number;
  pass_rate: number;
  escalation_rate?: number | null;
  mean_latency_ms: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  total_cost_usd: number;
  total_input_tokens: number;
  total_output_tokens: number;
  mean_score_stddev: number;
}

export interface EvalReportPayload {
  report_file?: string;
  generated_at: string;
  dataset_path: string;
  sample_count: number;
  runs_per_sample: number;
  pass_threshold: number;
  judge_summaries: EvalJudgeSummary[];
  raw_agreement_rate: number | null;
  cohens_kappa: number | null;
  pairwise_kappa?: Record<string, { raw_agreement: number; cohens_kappa: number }>;
  cascade_stats?: {
    escalation_rate: number;
    cost_savings_pct: number;
    latency_speedup_x: number;
    kappa_vs_system2?: number | null;
  } | null;
  disagreements: Array<Record<string, unknown>>;
}

export interface StudioEvalReportsResponse {
  reports_dir: string;
  reports: EvalReportPayload[];
}

export interface StudioHealthResponse {
  status: string;
  app_version: string;
  default_inference_mode: string;
  checks: Record<string, string>;
  runtime: {
    local_llm_model: string;
    local_llm_base_url: string;
    deepseek_model: string;
    deepseek_configured: boolean;
    openrouter_jev_configured: boolean;
    jev_model_id: string;
    embedding_dense_model: string;
    embedding_sparse_model: string;
    reranker_model: string;
    reranker_tau_high: number;
    reranker_tau_low: number;
    qdrant_mode: string;
    qdrant_endpoint: string;
    max_retries: number;
    studio_pin_enabled: boolean;
  };
}

export interface StudioPinVerifyResponse {
  pin_required: boolean;
  authorized: boolean;
  auth_token?: string | null;
}

export interface PublicStudioDocumentItem {
  doc_id: string;
  collection_id: string;
  filename: string;
  doc_type: string;
  language: string;
  page_count: number;
  chunk_count: number;
  created_at: string;
}

export interface PublicDocumentPageSnippet {
  page_number: number;
  section_header: string;
  breadcrumb: string;
  snippet: string;
}

export interface PublicDocumentPreviewResponse {
  doc_id: string;
  collection_id: string;
  filename: string;
  page_count: number;
  pages: PublicDocumentPageSnippet[];
}

export interface PublicTraceSummary {
  trace_id: string;
  session_id: string;
  collection_id: string;
  inference_mode: string;
  intent_route: string;
  searched_collections: string[];
  fallback_applied: boolean;
  citation_count: number;
  refusal_triggered: boolean;
  total_latency_ms: number;
  tool_names: string[];
  created_at: string;
}

export interface PublicStudioOverviewResponse {
  app_version: string;
  public_demo_mode: boolean;
  studio_mode: "public_readonly" | "admin";
  accessible_collection_count: number;
  ready_document_count: number;
  published_eval_summary: {
    generated_at: string;
    sample_count: number;
    pass_rate: number;
    judge_count: number;
  } | null;
}

export interface ReadinessResponse {
  status: "ready" | "degraded";
  checks: Record<string, string>;
}

export interface ApiErrorDetail {
  code: string;
  message: string;
  detail: unknown;
  request_id: string;
}

export interface ApiErrorEnvelope {
  error: ApiErrorDetail;
}

export type LLMProviderType = "openai_compatible" | "anthropic" | "gemini" | "ollama";

export interface ProviderPreset {
  id: string;
  label: string;
  provider_type: LLMProviderType;
  default_base_url: string;
  default_model: string;
  requires_api_key: boolean;
  supports_tool_calling: boolean;
}

export interface AccessibleCollectionSummary {
  id: string;
  name: string;
  document_count: number;
}

export interface StarterQuestion {
  title: string;
  prompt: string;
  collection_id: string;
  audience: "beginner" | "technical";
  suggested_followup?: string;
}

export interface DocumentDiscoveryItem {
  doc_id: string;
  collection_id: string;
  filename: string;
  title: string;
  doc_type: string;
  language: string;
  page_count: number;
  headings: string[];
}

export interface CollectionDiscoveryCard {
  id: string;
  title: string;
  description: string;
  document_count: number;
  topic_summary: string;
  documents: DocumentDiscoveryItem[];
}

export interface WorkspaceDiscoveryResponse {
  revision_hash: string;
  scope: string;
  total_collections: number;
  total_ready_documents: number;
  collections: CollectionDiscoveryCard[];
  beginner_starters: StarterQuestion[];
  technical_starters: StarterQuestion[];
}

export interface RuntimeCapabilities {
  app_version: string;
  public_demo_mode: boolean;
  public_demo_readonly_kb: boolean;
  can_upload_documents: boolean;
  can_manage_kb: boolean;
  studio_requires_auth: boolean;
  studio_authorized: boolean;
  server_local_configured: boolean;
  server_cloud_configured: boolean;
  default_inference_mode: string;
  supported_languages: string[];
  byok_allowed_hosts_enforced: boolean;
  accessible_collections: AccessibleCollectionSummary[];
}

export interface ProviderPresetsResponse {
  default_inference_mode: string;
  server_cloud_provider: string;
  server_cloud_configured: boolean;
  server_local_configured?: boolean;
  presets: ProviderPreset[];
}

export interface RateLimitQuotaStatus {
  enabled: boolean;
  hourly_limit: number;
  daily_limit: number;
  hourly_used: number;
  daily_used: number;
  hourly_remaining: number;
  daily_remaining: number;
  bypassed_byok: boolean;
  retry_after_seconds: number;
}

export interface ProviderTestResponse {
  ok: boolean;
  provider: string;
  model: string;
  detail: string;
  status_category?: string;
  upstream_status?: number | null;
  compatibility_verified?: boolean;
}

export interface SessionBYOKConfig {
  enabled: boolean;
  provider: string;
  baseUrl: string;
  model: string;
  apiKey: string;
}
