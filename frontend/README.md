# Frontend Workspace (`frontend/`)

Open /chat to test Rara and /studio to inspect a trace. Public visitors should see only actions their workspace permits. Use the [design checks](../docs/Design-System.md) to verify a change before shipping it.

For development, start the API first, run `npm ci` and `npm run dev` inside frontend/, then open [local chat](http://localhost:3000/chat). Set NEXT_PUBLIC_API_URL before building. Keep all provider secrets on the server.

Agentic RAG uses Next.js 15 App Router, strict TypeScript (`strict: true`), and Tailwind CSS. Both `/chat` and `/studio` share the typed FastAPI client, SSE parser, and cross-tab `BroadcastChannel` sync layer.

---

## 1. Local Setup & Verification

```bash
cd frontend
npm ci

# Strict TypeScript check, ESLint, and Vitest (40 tests)
npm run typecheck
npm run lint
npm test -- --run

# Standalone production bundle
npm run build
```

> **Windows Filesystem Note:** Running `npm run build` with `output: "standalone"` works on Linux, Docker, and Windows NTFS drives; Windows exFAT volumes can fail during Next.js trace symlink resolution (`EISDIR`).

---

## 2. Environment Variables (`NEXT_PUBLIC_*`)

All `NEXT_PUBLIC_*` variables are baked at Next.js build time and are public client-side configuration (never put API secrets or signing keys in them):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Base URL of the FastAPI backend (for example, the Altare HTTPS origin configured in Vercel). |
| `NEXT_PUBLIC_DEFAULT_INFERENCE_MODE` | `""` (backend-driven) | Optional build-time initial mode fallback (`LOCAL_ONPREM` or `CLOUD_API`) before `GET /api/v1/providers/presets` resolves. Set to `CLOUD_API` for public hosted demos. |
| `NEXT_PUBLIC_SIGNUP_URL` | `""` | Optional public HTTPS URL for registration or waitlist updates. When unset, the header offers a safe GitHub release-updates modal without collecting emails. |

---

## 3. Interface Map & Security Behavior

- **`/` and `/chat`** mount [ChatApp.tsx](src/components/ChatApp.tsx):
  - Welcome screen with warm white/orange aesthetic, `Inter` + `Lora` locally bundled fonts (Fontsource), adaptive starter prompts (empty-KB setup guidance vs collection-specific vs generic starters), and horizon illustration.
  - Live capability discovery via `GET /api/v1/capabilities` (`fetchRuntimeCapabilities()`): hides unavailable upload buttons (`.uploadBtn`) and empty-KB upload CTAs when `can_upload_documents=false`, hides restricted Studio trace links when unauthenticated, omits fake `Steps` pills on deterministic social/help replies, omits BYOK recovery CTAs on `ABUSE_RATE_LIMIT_EXCEEDED` (`byok_bypassable=false`), keeps post-turn-1 mobile composer compact with `visualViewport` resize + `env(safe-area-inset-bottom)` support, and falls back safely when connected to an older backend missing `/api/v1/capabilities`.
  - Composer pairing optional **Upload documents** (shown when authorized; modal dialog with `aria-modal="true"`, Escape close, `inert` background, dynamic Tab focus trapping, and focus return), **Collection Scope** selector (isolating explicit `Collection A -> Collection B` switches into clean sessions while preserving drafts), and **Fast RAG / Agentic Tools** toggle.
  - Header inference toggle (**Private local** vs **Fast cloud**), desktop hosted quota badge, and **Provider Settings** drawer (memory-only session BYOK, never stored in `localStorage` or cookies; validates local vs remote mode compatibility before streaming).
  - Mobile slide-over navigation drawer (`< 1024px`) showing recent sessions, stacked Provider + Quota status card, and Studio links.
  - [MarkdownAnswer.tsx](src/components/MarkdownAnswer.tsx) renders GFM tables (horizontally scrollable without mid-word squishing on mobile), code blocks, and clickable citation pills that open [AutoHideEvidenceDrawer.tsx](src/components/AutoHideEvidenceDrawer.tsx) (side drawer on desktop, bottom sheet on mobile).
- **`/studio`** mounts [StudioApp.tsx](src/components/StudioApp.tsx):
  - **Server-Enforced Auth Gate:** Defers all protected `/api/v1/studio/*` calls (`traces`, `feedback`, `eval/reports`, `health`) and background polling until `POST /api/v1/studio/verify-pin` confirms authorization. Stores the returned Studio Bearer token strictly in JavaScript module memory (plus `HttpOnly` cookie via `credentials: "include"`).
  - Four tabs: **Playground** (live trace waterfall), **Knowledge base** (upload, seed, delete, chunk inspector), **Evaluation** (committed benchmark reports + feedback JSONL export), and **Health** (service probes, formatted runtime parameters including `parser_engines`, error recovery with stale-snapshot preservation).
- **API & Visitor Identity Layer** ([api-client.ts](src/lib/api-client.ts), [sse-client.ts](src/lib/sse-client.ts), [sync-channel.ts](src/lib/sync-channel.ts)):
  - Sends `credentials: "include"` and forwards both `Authorization: Bearer <studio_token>` (in memory) and `X-Visitor-Token` (captured from response headers and scoped to browser `sessionStorage`) so visitor session isolation works even when cross-site third-party cookies are blocked.

---

## 4. Verification Summary

- **Automated Suite (`v3.3.0`):** `40/40` Vitest + React Testing Library tests across `10` test files (including `turn-outcome.test.ts`), covering SSE framing, welcome flow, citation evidence drawer, Fast RAG vs Agentic Tools, BYOK/quota truth, 429 BYOK vs abuse-limit recovery, live capability permission hiding, legacy backend `404 /api/v1/capabilities` fallback, cross-tab BroadcastChannel sync, collection isolation (`A -> auto -> B -> explicit A`), modal accessibility, Studio health error recovery, pre-auth Studio gating, typed response segments, and unified streamed/reloaded turn outcomes (`frontend/src/lib/turn-outcome.ts`).
- **Historical Responsive Verification (`v3.2.2`):** Verified in Playwright Chromium mobile/desktop emulation across all 14 viewports (`320x640`, `360x800`, `375x812`, `390x844`, `412x915`, `430x932`, `844x390` landscape, `768x1024`, `820x1180`, `1024x768`, `1280x720`, `1366x768`, `1440x900`, `1920x1080`) plus `200%` text scaling (`0px` page horizontal overflow, zero clipped controls, confined DR table horizontal scroll at `390x520` keyboard viewport). Physical iOS Safari and Android Chrome virtual-keyboard verification remains open.

## Debug a release preview

1. Confirm the client was built with the intended API origin. Check the API version before reporting a frontend regression.
2. In a clean browser profile, ask for help, then ask about Tier-1 recovery. A response to the second question should expose evidence when available.
3. Close the drawer, ask a follow-up and reload. Check history and source restoration. Use a separate, isolated browser profile to test visitor separation.
4. Check an old backend without the capabilities endpoint. The client should tolerate missing fields and avoid promising unavailable actions.
5. Follow the [capture checklist](../docs/Visual-Evidence.md) before sharing a screenshot.
