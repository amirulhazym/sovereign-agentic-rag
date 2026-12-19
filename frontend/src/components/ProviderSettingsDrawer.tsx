"use client";

import { CheckCircle2, KeyRound, Loader2, ShieldCheck, Sliders, X, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { fetchProviderPresets, testCustomProvider } from "@/lib/api-client";
import { getProviderModeConflict } from "@/lib/inference-mode";
import type {
  InferenceMode,
  ProviderPreset,
  ProviderTestResponse,
  RateLimitQuotaStatus,
  SessionBYOKConfig,
} from "@/types/api";

interface ProviderSettingsDrawerProps {
  open: boolean;
  onClose: () => void;
  currentConfig: SessionBYOKConfig | null;
  quotaStatus: RateLimitQuotaStatus | null;
  inferenceMode?: InferenceMode;
  onApply: (config: SessionBYOKConfig | null) => void;
}

const FALLBACK_PRESETS: ProviderPreset[] = [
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
    id: "openai",
    label: "OpenAI",
    provider_type: "openai_compatible",
    default_base_url: "https://api.openai.com/v1",
    default_model: "gpt-4o-mini",
    requires_api_key: true,
    supports_tool_calling: true,
  },
  {
    id: "openrouter",
    label: "OpenRouter",
    provider_type: "openai_compatible",
    default_base_url: "https://openrouter.ai/api/v1",
    default_model: "deepseek/deepseek-chat",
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
  {
    id: "gemini",
    label: "Google Gemini",
    provider_type: "gemini",
    default_base_url: "https://generativelanguage.googleapis.com",
    default_model: "gemini-2.5-flash",
    requires_api_key: true,
    supports_tool_calling: true,
  },
  {
    id: "ollama",
    label: "Ollama (Local On-Prem)",
    provider_type: "ollama",
    default_base_url: "http://localhost:11434/v1",
    default_model: "hf.co/empero-ai/Qwen3.8-4B-Distill-GGUF:Q4_K_M",
    requires_api_key: false,
    supports_tool_calling: true,
  },
  {
    id: "custom",
    label: "Custom OpenAI-Compatible Endpoint",
    provider_type: "openai_compatible",
    default_base_url: "",
    default_model: "",
    requires_api_key: true,
    supports_tool_calling: true,
  },
];

/**
 * WeKnora-inspired Custom Provider & Session-Only BYOK modal shared by `/chat` and `/studio`.
 * Credentials remain strictly in React memory state and are never written to localStorage or disk.
 */
export function ProviderSettingsDrawer({
  open,
  onClose,
  currentConfig,
  quotaStatus,
  inferenceMode,
  onApply,
}: ProviderSettingsDrawerProps) {
  const [presets, setPresets] = useState<ProviderPreset[]>(FALLBACK_PRESETS);
  const [provider, setProvider] = useState<string>(currentConfig?.provider || "openai");
  const [baseUrl, setBaseUrl] = useState<string>(
    currentConfig?.baseUrl || "https://api.openai.com/v1",
  );
  const [model, setModel] = useState<string>(currentConfig?.model || "gpt-4o-mini");
  const [apiKey, setApiKey] = useState<string>(currentConfig?.apiKey || "");
  const [testing, setTesting] = useState<boolean>(false);
  const [testResult, setTestResult] = useState<ProviderTestResponse | null>(null);
  const [testError, setTestError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    void fetchProviderPresets()
      .then((res) => {
        if (Array.isArray(res.presets) && res.presets.length > 0) {
          setPresets(res.presets);
        }
      })
      .catch(() => {
        // Keep built-in fallback presets if offline
      });
  }, [open]);

  useEffect(() => {
    if (!open) return;
    if (currentConfig?.enabled) {
      setProvider(currentConfig.provider);
      setBaseUrl(currentConfig.baseUrl);
      setModel(currentConfig.model);
      setApiKey(currentConfig.apiKey);
    }
    setTestResult(null);
    setTestError(null);
  }, [open, currentConfig]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) {
    return null;
  }

  const draftConflict = inferenceMode
    ? getProviderModeConflict(inferenceMode, {
        enabled: true,
        provider,
        baseUrl: baseUrl.trim(),
        model: model.trim(),
        apiKey: apiKey.trim(),
      })
    : null;

  const handleSelectPreset = (presetId: string) => {
    setProvider(presetId);
    const matched = presets.find((p) => p.id === presetId);
    if (matched) {
      setBaseUrl(matched.default_base_url);
      setModel(matched.default_model);
    }
    setTestResult(null);
    setTestError(null);
  };

  const handleTestConnection = async () => {
    setTesting(true);
    setTestResult(null);
    setTestError(null);
    try {
      const res = await testCustomProvider({
        enabled: true,
        provider,
        baseUrl: baseUrl.trim(),
        model: model.trim(),
        apiKey: apiKey.trim(),
      });
      setTestResult(res);
    } catch (err) {
      setTestError(err instanceof Error ? err.message : "Provider connection test failed.");
    } finally {
      setTesting(false);
    }
  };

  const handleApply = (e: React.FormEvent) => {
    e.preventDefault();
    onApply({
      enabled: true,
      provider,
      baseUrl: baseUrl.trim(),
      model: model.trim(),
      apiKey: apiKey.trim(),
    });
    onClose();
  };

  const handleReset = () => {
    setApiKey("");
    setTestResult(null);
    setTestError(null);
    onApply(null);
    onClose();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Custom Provider & BYOK Settings"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
    >
      <div className="max-h-[90dvh] overflow-y-auto w-full max-w-lg rounded-2xl border border-borderSubtle bg-surface p-5 shadow-2xl">
        <div className="mb-4 flex items-center justify-between border-b border-borderSubtle pb-3">
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-sovereign" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-textPrimary">
              Custom Provider &amp; BYOK Settings
            </h2>
          </div>
          <button
            type="button"
            aria-label="Close provider settings"
            onClick={onClose}
            className="rounded-md p-1 text-textSecondary hover:bg-elevated hover:text-textPrimary"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="mb-4 rounded-xl border border-sovereign/30 bg-sovereign/10 px-3.5 py-2.5 text-xs text-emerald-100">
          <div className="flex items-start gap-2">
            <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-sovereign" aria-hidden="true" />
            <p>
              Session-only memory state. Keys travel strictly in the{" "}
              <code className="font-mono text-sovereign">X-LLM-API-Key</code> request header, are
              never written to localStorage or SQLite, and bypass the hosted demo quota (
              {quotaStatus ? `${quotaStatus.hourly_limit}/hr, ${quotaStatus.daily_limit}/day` : "10/hr, 25/day"}
              ) only when an API key is supplied. Note: Private local runs on the server&apos;s
              local runtime, not inside your browser.
            </p>
          </div>
        </div>

        <form onSubmit={handleApply} className="space-y-3.5">
          <div>
            <label
              htmlFor="byok-provider-preset"
              className="mb-1 block text-xs font-medium text-textSecondary"
            >
              Provider Preset
            </label>
            <select
              id="byok-provider-preset"
              aria-label="Provider Preset"
              value={provider}
              onChange={(e) => handleSelectPreset(e.target.value)}
              className="w-full rounded-lg border border-borderSubtle bg-canvas px-3 py-2 text-xs text-textPrimary focus:border-sovereign focus:outline-none"
            >
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label} ({p.provider_type})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="byok-base-url"
              className="mb-1 block text-xs font-medium text-textSecondary"
            >
              Base URL
            </label>
            <input
              id="byok-base-url"
              aria-label="Base URL"
              type="url"
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
              placeholder="https://api.openai.com/v1"
              className="w-full rounded-lg border border-borderSubtle bg-canvas px-3 py-2 font-mono text-xs text-textPrimary focus:border-sovereign focus:outline-none"
              required
            />
          </div>

          <div>
            <label
              htmlFor="byok-model-id"
              className="mb-1 block text-xs font-medium text-textSecondary"
            >
              Model ID
            </label>
            <input
              id="byok-model-id"
              aria-label="Model ID"
              type="text"
              value={model}
              onChange={(e) => setModel(e.target.value)}
              placeholder="gpt-4o-mini"
              className="w-full rounded-lg border border-borderSubtle bg-canvas px-3 py-2 font-mono text-xs text-textPrimary focus:border-sovereign focus:outline-none"
              required
            />
          </div>

          <div>
            <label
              htmlFor="byok-api-key"
              className="mb-1 flex items-center gap-1.5 text-xs font-medium text-textSecondary"
            >
              <KeyRound className="h-3.5 w-3.5 text-sovereign" aria-hidden="true" />
              <span>Session API Key (Optional for Local Ollama/vLLM)</span>
            </label>
            <input
              id="byok-api-key"
              aria-label="Session API Key"
              type="password"
              autoComplete="off"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="sk-..."
              className="w-full rounded-lg border border-borderSubtle bg-canvas px-3 py-2 font-mono text-xs text-textPrimary focus:border-sovereign focus:outline-none"
            />
          </div>

          {draftConflict && (
            <div
              role="note"
              className="rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-amber-200"
            >
              {draftConflict.message}
            </div>
          )}

          {testResult && (
            <div
              className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-xs ${
                testResult.ok
                  ? "border-sovereign/40 bg-sovereign/10 text-emerald-200"
                  : "border-warning/40 bg-warning/10 text-amber-200"
              }`}
            >
              {testResult.ok ? (
                <CheckCircle2 className="h-4 w-4 shrink-0 text-sovereign" aria-hidden="true" />
              ) : (
                <XCircle className="h-4 w-4 shrink-0 text-warning" aria-hidden="true" />
              )}
              <span>{testResult.detail}</span>
            </div>
          )}

          {testError && (
            <div className="flex items-center gap-2 rounded-lg border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-rose-200">
              <XCircle className="h-4 w-4 shrink-0 text-danger" aria-hidden="true" />
              <span>{testError}</span>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-borderSubtle pt-3">
            <button
              type="button"
              onClick={handleReset}
              className="rounded-lg border border-borderSubtle bg-canvas px-3 py-1.5 text-xs font-medium text-textSecondary hover:text-textPrimary"
            >
              Reset to Server Default
            </button>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={testing || !baseUrl.trim() || !model.trim()}
                onClick={() => void handleTestConnection()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-borderSubtle bg-elevated px-3 py-1.5 text-xs font-medium text-textPrimary hover:border-sovereign/50 disabled:opacity-40"
              >
                {testing && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
                <span>Test Connection</span>
              </button>
              <button
                type="submit"
                disabled={!baseUrl.trim() || !model.trim()}
                className="rounded-lg bg-sovereign px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-40"
              >
                Apply Session Provider
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
