# Visual evidence and capture guide

[Product tour](../README.md#product-tour) · [Design checks](Design-System.md) · [Benchmark interpretation](Benchmark-Notes.md)

## Existing gallery (historical release labels preserved)

> **Attribution rule:** Screenshots below retain their original captured release (`v3.2`, `v3.2.2`, `v3.2.3`). They are **not** relabelled as `v3.3.0`.

| Surface | Original Release | What a reviewer can see |
| --- | :---: | --- |
| [Desktop chat](screenshots/chat-workspace-v32.png) and [source drawer](screenshots/chat-evidence-drawer-v32.png) | `v3.2` | Inspect a question alongside its evidence |
| [Studio playground](screenshots/studio-playground-v32.png), [knowledge base](screenshots/studio-kb-v32.png) and [health](screenshots/studio-runtime-health-v32.png) | `v3.2` | Trace a query, inspect chunks and review runtime configuration |
| [Mobile home](screenshots/chat-mobile-v32.png), [read-only Rara help](screenshots/chat-mobile-v322-readonly-help.png) and [comparison](screenshots/chat-mobile-v322-dr-matrix.png) | `v3.2` / `v3.2.3` | Compare mobile navigation, `v3.2.3` zero-quota Rara capability reply (`"What can you help me with?"`, 390 x 844, captured 2026-12-22), and wide-table scrolling |
| [Agentic Tools live trace](screenshots/chat-agentic-tools-v323.png) and [grounded citations](screenshots/chat-agentic-tools-v323-citations.png) | `v3.2.3` | Live production `v3.2.3` (`1440 x 900`, captured 2026-12-22) multi-step DeepSeek execution (`list_kb_documents`, `hybrid_search`, `read_document_section`, `0.93` top reranker, `18.19s`) with verified `DR Runbook` page citations |

## `v3.4.0` RC local Playwright & zero-cost verification (`2026-12-29`, disposable seeded fixture)

- **Headless Chromium Playwright (`6/6` viewports):** Verified `320x568`, `390x844`, `768x1024`, `1440x900`, `844x390` landscape, and `1440x900 @ 200%` text scaling against a local Next.js `15.5.29` build and live FastAPI `v3.4.0` backend (`PUBLIC_DEMO_MODE=true`, `STUDIO_DEV_PIN` enabled, `$0.00` fake LLM). All viewports measured `0px` horizontal overflow, `0` console errors, and `0` failed network requests. Verified dynamic discovery (`Explore documents` / `Show me technical examples`), grounded SSE streaming without false `"Fallback applied"` badges, and Public Read-Only Studio rendering `READY` documents and sanitized visitor traces without Admin PIN.
- **Physical handheld keyboard limitation:** Real iOS Safari and Android Chrome virtual-keyboard checks remain unverified until tested on physical devices after rollout.

## Targeted `v3.3.0` live production checks (`2026-12-28`, text-verified; not formal eval)

- **Code-switched introduction (`"hai. introduce sikit pasal kau"`):** Short BM introduction returned in both `Fast RAG` and `Agentic Tools` with hosted quota unchanged (`10/10` hourly, `25/25` daily).
- **Agentic DR Runbook query (`"What are Tier-1 RPO and RTO according to the DR Runbook?"`):** Two `agentic_tools` runs returned `RPO <= 5 minutes` and `RTO <= 15 minutes` (source drawer verified against DR Runbook). Trace durations measured `38.02s` (`hybrid_search` `34,551 ms`) and `29.85s` (`hybrid_search` `26,269 ms`), motivating retrieval profiling as separate follow-up work.
- **Mixed-scope query (`"What's the capital of Japan and what is our public holiday overtime rate?"`):** Answered `2.0x` hourly rate with HR Policy page 2 citations and separately refused the trivia request without answering it.
- Fresh `v3.3.0` public screenshots are captured separately without consuming paid provider quota.

## Additional captures for a release

Take these from a public sample workspace or an isolated test fixture. Link each new image only after checking the file and its scope. The suggested names below are a capture list.

| Suggested filename | Action and evidence | Where it belongs |
| --- | --- | --- |
| studio-evaluation.png | Open Evaluation on a sanitized report. Keep the judge, revision, sample count and units visible. | Evaluation guide |
| retrieval-recovery.png | Trace the DR question. Show the original term, expansion and resulting evidence when recorded. | Architecture |
| ingestion-chunks.png | Open a ready sample and show a child, breadcrumb and parent passage. | Ingestion |
| table-query.png | Use a synthetic spreadsheet locally. Show the tool result and corresponding rows. | Tool workflow |
| citation-failure.png | Show a controlled reversed inequality in the CLI alongside its expected outcome. | Benchmark notes |
| offline-cli.png | Run the two-sample lexical example from a neutral folder. Include command, output and limitations. | Evaluation quickstart |
| phone-keyboard.png | On an actual phone, open the keyboard, scroll to the final row and reopen the source sheet. | Design checks |
| release-ci.png | Show the reviewed commit and successful jobs without personal dashboard data. Prefer a stable run link. | Release notes |
| serving-memory.png | Capture Linux memory under a specified request count and limit. Distinguish process RSS from container usage. | Deployment |
| provider-usage.png | Optional private audit only. Prefer aggregate usage tables to account screenshots. | Private verification |

Use a 1440 × 900 desktop viewport and a 390 × 844 mobile baseline. Repeat keyboard checks on real devices. Keep the version, device, data scope and capture date in the caption. Crop personal tabs and redact keys, cookies, request IDs, paths, host configuration, private chats and account identifiers. Never substitute generated mockups for measured evidence.
