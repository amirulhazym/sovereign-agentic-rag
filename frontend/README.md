# Frontend Workspace (`frontend/`)

Agentic RAG uses Next.js App Router, TypeScript and Tailwind CSS. Both chat and Developer Studio share the same FastAPI client.

---

## 1. Local Setup & Verification

```bash
cd frontend
npm ci

# Typed SSE client + component unit tests (Vitest + React Testing Library)
npm test

# Strict TypeScript check and ESLint
npm run typecheck
npm run lint

# Standalone production bundle (requires Linux/Docker container or NTFS drive;
# Windows exFAT volumes trigger Node.js fs.readlink EISDIR during trace collection)
npm run build
```

Set `NEXT_PUBLIC_API_URL` (defaults to `http://localhost:8000`) when pointing the UI to a remote or containerized FastAPI backend.

---

## 2. Sign-up destination

Set `NEXT_PUBLIC_SIGNUP_URL` to the full HTTPS URL of your registration or interest form. For local development, set it in `frontend/.env.local` and restart Next.js. For Vercel, set it before building. For Compose, set it in the root `.env` and rebuild the frontend. The URL is public. Keep keys and tokens out of it.

When configured, **Sign up** opens that page. When unset, **Sign up for updates** explains how to watch releases on GitHub. The fallback collects no email addresses. Accounts, session isolation and access control remain outside the frontend. Anyone with access to this shared deployment may see its documents and conversations.

## 3. Interface map

- `/` and `/chat` mount [ChatApp](src/components/ChatApp.tsx). The welcome screen lets users edit suggested questions before submitting. Use the paperclip to upload, the collection menu to scope retrieval, and Fast RAG or Agentic Tools to choose the pipeline. The header selects local or cloud inference. The sidebar opens session history and provider settings.
- [MarkdownAnswer](src/components/MarkdownAnswer.tsx) renders answers and citations. [AutoHideEvidenceDrawer](src/components/AutoHideEvidenceDrawer.tsx) shows the original excerpt in a side panel or a mobile sheet.
- `/studio` mounts [StudioApp](src/components/StudioApp.tsx). Open `/studio?tab=kb` to create a collection or load demo data. Open `/studio?trace=<id>` to inspect a chat trace. Evaluation and Health use the existing Studio endpoints.
- [API client](src/lib/api-client.ts), [stream reader](src/lib/sse-client.ts) and [cross-tab sync](src/lib/sync-channel.ts) retain their existing contracts. Inter and Lora are bundled locally via Fontsource.

## 4. Manual verification

Start FastAPI as described in the [root README](../README.md), run `npm run dev` here and open `http://localhost:3000/chat`. Load demo data in Knowledge base, choose a collection and send a suggested question. Check the cited excerpt and the Studio trace. Repeat on a phone with a reachable API URL and an allowed CORS origin. Test both sign-up configurations in separate builds.
