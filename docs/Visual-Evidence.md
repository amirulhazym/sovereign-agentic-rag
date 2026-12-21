# Visual evidence and capture guide

[Product tour](../README.md#product-tour) · [Design checks](Design-System.md) · [Benchmark interpretation](Benchmark-Notes.md)

## Existing gallery

| Surface | What a reviewer can see |
| --- | --- |
| [Desktop chat](screenshots/chat-workspace-v32.png) and [source drawer](screenshots/chat-evidence-drawer-v32.png) | Inspect a question alongside its evidence |
| [Studio playground](screenshots/studio-playground-v32.png), [knowledge base](screenshots/studio-kb-v32.png) and [health](screenshots/studio-runtime-health-v32.png) | Trace a query, inspect chunks and review runtime configuration |
| [Mobile home](screenshots/chat-mobile-v32.png), [read-only help](screenshots/chat-mobile-v322-readonly-help.png) and [comparison](screenshots/chat-mobile-v322-dr-matrix.png) | Compare navigation, permissions and a wide table |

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
| rara-v323-mobile.png | Pending live `v3.2.3` Altare rollout: mobile Rara reply to `"What can you help me with?"` showing dynamic counts and zero quota charge. | Product tour / release notes |
| agentic-tools-v323.png | Pending live `v3.2.3` Altare rollout: successful `Agentic Tools` multi-step trace with citations and zero HTTP `400`. | Product tour / Architecture |
| serving-memory.png | Capture Linux memory under a specified request count and limit. Distinguish process RSS from container usage. | Deployment |
| provider-usage.png | Optional private audit only. Prefer aggregate usage tables to account screenshots. | Private verification |

Use a 1440 × 900 desktop viewport and a 390 × 844 mobile baseline. Repeat keyboard checks on real devices. Keep the version, device, data scope and capture date in the caption. Crop personal tabs and redact keys, cookies, request IDs, paths, host configuration, private chats and account identifiers. Never substitute generated mockups for measured evidence.
