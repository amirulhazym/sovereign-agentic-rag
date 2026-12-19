import { buildByokHeaders } from "@/lib/api-client";
import type { InferenceMode, ProviderPresetsResponse, SessionBYOKConfig } from "@/types/api";

const LOCAL_HOSTNAMES = new Set([
  "localhost",
  "127.0.0.1",
  "::1",
  "[::1]",
  "host.docker.internal",
  "ollama",
]);

export interface ProviderModeConflict {
  code: "PROVIDER_MODE_CONFLICT";
  message: string;
  recommendedMode: InferenceMode;
  recommendedLabel: "Private local" | "Fast cloud";
}

export function parseInferenceMode(raw: string | null | undefined): InferenceMode | null {
  if (raw === "LOCAL_ONPREM" || raw === "CLOUD_API") {
    return raw;
  }
  return null;
}

/**
 * Single deterministic resolver for initial inference mode across `/chat` and `/studio`.
 *
 * Precedence:
 * 1. Valid explicit saved user preference (`localStorage`), if present.
 * 2. Backend `/api/v1/providers/presets` `default_inference_mode`, when available.
 * 3. Build-time `NEXT_PUBLIC_DEFAULT_INFERENCE_MODE` fallback.
 * 4. `"LOCAL_ONPREM"` safe fallback (never silently reroutes a local preference to cloud).
 */
export function resolveInitialInferenceMode(options: {
  savedMode: string | null | undefined;
  envDefault?: string | null | undefined;
  backendPresets?: Pick<ProviderPresetsResponse, "default_inference_mode"> | null;
}): InferenceMode {
  const validSaved = parseInferenceMode(options.savedMode);
  if (validSaved) {
    return validSaved;
  }
  const backendMode = parseInferenceMode(options.backendPresets?.default_inference_mode);
  if (backendMode) {
    return backendMode;
  }
  const envMode = parseInferenceMode(options.envDefault);
  if (envMode) {
    return envMode;
  }
  return "LOCAL_ONPREM";
}

export function isLocalEndpointUrl(baseUrl: string): boolean {
  const trimmed = baseUrl.trim();
  if (!trimmed) {
    return false;
  }
  try {
    const parsed = new URL(trimmed);
    const host = parsed.hostname.toLowerCase();
    return LOCAL_HOSTNAMES.has(host) || host.endsWith(".local");
  } catch {
    return false;
  }
}

export function isByokLocal(config: SessionBYOKConfig | null | undefined): boolean {
  if (!config || !config.enabled) {
    return false;
  }
  const provider = config.provider.trim().toLowerCase();
  if (provider === "anthropic" || provider === "gemini") {
    return false;
  }
  if (provider === "ollama") {
    return isLocalEndpointUrl(config.baseUrl);
  }
  return isLocalEndpointUrl(config.baseUrl);
}

/**
 * Enforce strict consistency between active inference mode ("Private local" vs "Fast cloud")
 * and any session BYOK provider override. Never allow a remote BYOK endpoint to execute under
 * "Private local" or a local loopback endpoint under "Fast cloud".
 */
export function getProviderModeConflict(
  mode: InferenceMode,
  config: SessionBYOKConfig | null | undefined,
): ProviderModeConflict | null {
  if (!config || !config.enabled) {
    return null;
  }
  const local = isByokLocal(config);
  if (mode === "LOCAL_ONPREM" && !local) {
    return {
      code: "PROVIDER_MODE_CONFLICT",
      message: `Custom remote provider (${config.provider}) cannot run while Private local mode is selected. Switch to Fast cloud or disable custom provider.`,
      recommendedMode: "CLOUD_API",
      recommendedLabel: "Fast cloud",
    };
  }
  if (mode === "CLOUD_API" && local) {
    return {
      code: "PROVIDER_MODE_CONFLICT",
      message: `Local custom endpoint (${config.provider}) cannot run while Fast cloud mode is selected. Switch to Private local or disable custom provider.`,
      recommendedMode: "LOCAL_ONPREM",
      recommendedLabel: "Private local",
    };
  }
  return null;
}

/**
 * Defense-in-depth header builder: strips BYOK headers whenever a mode conflict exists.
 */
export function buildSafeByokHeaders(
  mode: InferenceMode,
  config: SessionBYOKConfig | null | undefined,
): Record<string, string> {
  if (getProviderModeConflict(mode, config)) {
    return {};
  }
  return buildByokHeaders(config);
}
