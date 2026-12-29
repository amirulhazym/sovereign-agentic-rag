# Design System & UI Architecture: `Agentic RAG` (`v3.4.0`)

## Review the conversation first

Test “What can you do?” followed by “What is the Tier-1 RTO?” in the same thread. The first reply should introduce Rara without search steps. The second should make its source easy to inspect. Open the citation, return to the conversation, and check focus and scroll position.

On a narrow screen, repeat with the keyboard open and the last table row visible. Verify that only the table scrolls sideways. Record device tests separately from [emulated screenshots](screenshots/chat-mobile-v322-dr-matrix.png).

> **Locked Visual Identity:** Warm white canvas, soft warm-gray navigation surfaces, crisp `#f5611b` orange primary accents, local `Inter` + `Lora` typography, friendly orange mascot, and horizon illustration on empty welcome screens.
> **Frontend Reference:** See [frontend/README.md](../frontend/README.md) for routes, environment variables, and verification commands.

---

## 1. Visual Tokens & Typography

Defined in [frontend/src/app/globals.css](../frontend/src/app/globals.css) and [frontend/tailwind.config.ts](../frontend/tailwind.config.ts):

| Role | Value / Token | Usage |
| :--- | :--- | :--- |
| **Primary Accent** | `#f5611b` | New chat CTA, send button, active navigation highlight, sign-up/updates CTA, mascot |
| **Canvas Surface** | Warm white (`#ffffff` / `#fcfbf9`) | Main chat canvas, active answer card, composer surface |
| **Navigation Surface** | Soft warm gray (`#f8f6f3` / `#f5f2ed`) | Left sidebar rail, mobile slide-over drawer, hover pills |
| **Primary Ink** | High-contrast charcoal (`#1c1917`) | Headings, prose, active controls |
| **Secondary Ink** | Muted warm slate (`#57534e`) | Subtitles, timestamps, quota labels, breadcrumbs |
| **Citation Pill** | Soft warm amber/orange tint | Inline clickable Verified Source chips (`HR Policy · p.1`) |
| **UI & Prose Font** | `Inter` (bundled via `@fontsource/inter`) | Controls, messages, tables, Studio tabs |
| **Display Heading Font** | `Lora` (bundled via `@fontsource/lora`) | Welcome prompt headline (`What can I help you find?`) |
| **Monospace Font** | System mono stack | Code blocks, quota pill, trace IDs, Studio runtime parameters |

---

## 2. Locked Product Labels

Every interactive surface preserves these exact user-facing labels:

- **Product Name:** `Agentic RAG`
- **Inference Mode Labels:** `Private local` (`LOCAL_ONPREM`) and `Fast cloud` (`CLOUD_API`), with transparent tooltips explaining that server-hosted modes run on the backend runtime unless session BYOK is configured.
- **Retrieval Mode Labels:** `Fast RAG` (`fast`) and `Agentic Tools` (`agentic`).

---

## 3. Dual-Surface Layout & Responsive Rules

### 3.1 `/chat` End-User Workspace
- **Desktop (`>= 1024px`):** Collapsible left navigation rail (`New chat`, `Search chats`, `Knowledge base`, `Developer Studio`, `Recent chats`, `Provider settings`, `Help & docs`), centered chat canvas (`max-w` reading measure), top header bar (inference mode switcher, hosted quota pill, GitHub link, Sign up / updates CTA), and auto-hiding right **Verified Source** drawer that opens only when a user clicks a citation chip.
- **Tablet & Mobile (`< 1024px`):** Left rail collapses behind a top-left menu button into a full-height slide-over dialog (`role="dialog"`, `aria-label="Navigation menu"`) containing a stacked **Provider and quota status** card (`display: block`, zero horizontal truncation). The composer wraps **Fast RAG / Agentic Tools** cleanly onto a second row below the collection selector (and upload paperclip when authorized via `GET /api/v1/capabilities`), switches to a compact post-turn-1 footprint (`.thread .composer`) with `env(safe-area-inset-bottom)` safe-area padding and `visualViewport` resize scroll-into-view so mobile virtual keyboards do not obscure the latest reply. Clicking a citation chip opens **Verified Source** as a bottom sheet.
- **Unified Outcome State & Typed Segments (`v3.3.0`):** Streamed SSE events, final `done` payloads, and reloaded saved messages all pass through `resolveTurnOutcome()` ([frontend/src/lib/turn-outcome.ts](../frontend/src/lib/turn-outcome.ts)). The `"0 verified matches"` card renders **strictly** after a completed evidence search returns zero verified matches (never flashing or persisting on `social`, `product_help`, `clarify`, `out_of_scope`, `security_refusal`, or `budget_exhausted`). Mixed and citation-less answers preserve boundaries via 9 typed `ResponseSegment` variants, separating `retrieved_reference` badges from inline `verified_claim` sources and `partial_refusal` from `insufficient_evidence` or `budget_exhausted`.
- **Wide Markdown Tables on Mobile:** Tables wrap inside `overflow-x-auto` containers with `whitespace-nowrap` column headers and `min-w-[110px] break-normal` cells so wide multi-column tables scroll horizontally inside the card without breaking words mid-letter or causing page-level horizontal overflow.

### 3.2 `/studio` Role-Aware Public & Admin Console
- **Public Read-Only Studio (`v3.4.0`, zero PIN required):** Anonymous visitors clicking `Knowledge base (Read-only)` open `/studio` directly against `/api/v1/studio/public/*`, browsing authorized `READY` documents, page previews, published evaluation summaries, and strictly their own sanitized execution traces (`0` secrets, prompts, or raw tool payloads), alongside a compact inline `Enter Studio PIN` unlock bar.
- **Server-Enforced Admin PIN Gate:** Protected `/api/v1/studio/*` management routes remain locked behind `require_studio_auth` (`STUDIO_DEV_PIN`); zero protected admin API calls execute before unlocking.
- **Four-Tab Admin Observability Layout:** `Playground` (retrieval/collection/language/file-type controls + live execution timeline + recent traces), `Knowledge base` (collection manager, multi-format uploader, document list, parent/child chunk inspector), `Evaluation` (benchmark summary cards + JSONL feedback export), and `Health` (5 service status tiles + formatted runtime parameter grid including readable `parser_engines` list + stale-snapshot error recovery).

---

## 4. Accessibility & Responsive Verification Status

- **Implemented Controls:**
  - Upload Modal and Mobile Navigation Drawer expose `role="dialog"` and `aria-modal="true"`, close on `Escape`, trap dynamic `Tab` focus (re-querying focusable controls on every keystroke as content changes), apply `inert` to background main/sidebar regions, and restore focus to the triggering button on close.
  - Bilingual (English / Bahasa Melayu) refusal boxes hide the Copy button and present explicit recovery actions (`Switch to Fast cloud`, `Try Agentic Tools`, or retry).
  - Starter prompt chips adapt to workspace state: empty-KB setup guidance when zero collections exist, collection-specific prompts for seeded demos, and safe generic starters for custom collections.
- **Playwright Verification (`14` Viewports):** Verified in Chromium Playwright mobile/desktop emulation across `320x640`, `360x800`, `375x812`, `390x844`, `412x915`, `430x932`, `844x390` (landscape), `768x1024`, `820x1180`, `1024x768`, `1280x720`, `1366x768`, `1440x900`, `1920x1080`, and `200%` text scaling with `0px` page horizontal overflow and zero clipped interactive controls.
- **Documented Remaining Limitations:**
  - Physical iOS Safari and Android Chrome virtual-keyboard viewport behavior has not yet been tested on handheld hardware.
  - Optional cosmetic contrast/animation enhancements (`O1` to `O4`) remain intentionally deferred to preserve the approved visual baseline.

## Interaction states to check

| State | Primary feedback | Recovery |
| --- | --- | --- |
| Direct help | A concise localized explanation | Offer a relevant example from the available workspace |
| Evidence found | Answer, citation and readable passage | Restore focus to the citation when the drawer closes |
| Low confidence | State which scope was checked | Clarify the question without suggesting a forbidden upload |
| Hosted quota reached | Explain the applicable limit | Offer an allowed key only for bypassable limits |
| Keyboard open | Keep the send control and final message reachable | Close the keyboard without losing the draft |

Record pass or fail for each state separately. [Visual evidence checklist](Visual-Evidence.md)
