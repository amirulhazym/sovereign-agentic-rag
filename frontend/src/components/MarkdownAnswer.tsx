"use client";

import { FileText } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { CitationItem } from "@/types/api";

interface MarkdownAnswerProps {
  content: string;
  citations: CitationItem[];
  onSelectCitation: (citation: CitationItem) => void;
  /** Friendly human labels (`HR Policy · p.2`) for `/chat`, exact `[doc_id:pX]` for `/studio`. */
  friendlyCitations?: boolean;
}

export function formatFriendlyDocLabel(docIdOrFilename: string): string {
  const base = docIdOrFilename.replace(/\.(md|pdf|txt|markdown)$/i, "");
  const known: Record<string, string> = {
    hr_employment_and_overtime_policy_my: "HR Policy",
    pdpa_data_sovereignty_compliance: "PDPA Compliance",
    disaster_recovery_failover_runbook: "DR Runbook",
    nvme_storage_maintenance_sop: "NVMe Storage SOP",
  };
  if (known[base]) {
    return known[base];
  }
  const words = base
    .split(/[_\-]+/)
    .filter(Boolean)
    .slice(0, 3)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1));
  return words.join(" ") || base;
}

const CITATION_KEY_RE = /\[([A-Za-z0-9_.\-]+:p\d+)\]/g;
const CITE_HREF_PREFIX = "#sovereign-cite:";

/**
 * Convert verified inline `[doc_id:pX]` markers into safe local markdown links so
 * `react-markdown` + `remark-gfm` renders clickable pills inside paragraphs, lists,
 * and GFM tables without breaking Markdown AST or using raw HTML.
 */
function injectCitationLinks(markdown: string, byKey: Map<string, CitationItem>): string {
  if (!markdown || byKey.size === 0) {
    return markdown;
  }
  return markdown.replace(CITATION_KEY_RE, (fullMatch, innerKey: string) => {
    if (!byKey.has(fullMatch)) {
      return fullMatch;
    }
    return `[${fullMatch}](${CITE_HREF_PREFIX}${encodeURIComponent(innerKey)})`;
  });
}

export function MarkdownAnswer({
  content,
  citations,
  onSelectCitation,
  friendlyCitations = true,
}: MarkdownAnswerProps) {
  if (!content) {
    return null;
  }

  const byKey = new Map<string, CitationItem>();
  for (const item of citations) {
    byKey.set(item.citation_key, item);
  }

  const prepared = injectCitationLinks(content, byKey);

  return (
    <div className="markdown-body space-y-2.5 text-[14.5px] leading-7 text-textPrimary">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          h1: ({ children }) => (
            <h1 className="mt-3 text-base font-semibold text-textPrimary">{children}</h1>
          ),
          h2: ({ children }) => (
            <h2 className="mt-3 text-[15px] font-semibold text-textPrimary">{children}</h2>
          ),
          h3: ({ children }) => (
            <h3 className="mt-2.5 text-sm font-semibold text-textPrimary">{children}</h3>
          ),
          p: ({ children }) => <p className="leading-7 text-textPrimary">{children}</p>,
          ul: ({ children }) => (
            <ul className="ml-5 list-disc space-y-1 text-textPrimary">{children}</ul>
          ),
          ol: ({ children }) => (
            <ol className="ml-5 list-decimal space-y-1 text-textPrimary">{children}</ol>
          ),
          li: ({ children }) => <li className="leading-7">{children}</li>,
          strong: ({ children }) => (
            <strong className="font-semibold text-textPrimary">{children}</strong>
          ),
          blockquote: ({ children }) => (
            <blockquote className="border-l-2 border-sovereign/60 pl-3 text-textSecondary italic">
              {children}
            </blockquote>
          ),
          code: ({ className, children }) => {
            const isBlock = Boolean(className);
            if (isBlock) {
              return (
                <code className="block overflow-x-auto rounded-lg border border-borderSubtle bg-canvas p-3 font-mono text-xs leading-relaxed text-emerald-200">
                  {children}
                </code>
              );
            }
            return (
              <code className="rounded bg-elevated px-1.5 py-0.5 font-mono text-[12.5px] text-emerald-300">
                {children}
              </code>
            );
          },
          pre: ({ children }) => <pre className="my-2 overflow-x-auto">{children}</pre>,
          table: ({ children }) => (
            <div className="my-3 overflow-x-auto rounded-lg border border-borderSubtle">
              <table className="min-w-full divide-y divide-borderSubtle text-left text-xs">
                {children}
              </table>
            </div>
          ),
          thead: ({ children }) => (
            <thead className="bg-elevated/80 text-[11px] font-semibold uppercase tracking-wide text-textSecondary">
              {children}
            </thead>
          ),
          tbody: ({ children }) => (
            <tbody className="divide-y divide-borderSubtle/70 bg-canvas/40">{children}</tbody>
          ),
          th: ({ children }) => <th className="whitespace-nowrap px-3 py-2">{children}</th>,
          td: ({ children }) => (
            <td className="min-w-[110px] break-normal px-3 py-2 align-top text-textPrimary">
              {children}
            </td>
          ),
          a: ({ href, children }) => {
            if (href && href.startsWith(CITE_HREF_PREFIX)) {
              const decoded = decodeURIComponent(href.slice(CITE_HREF_PREFIX.length));
              const key = `[${decoded}]`;
              const matched = byKey.get(key);
              if (matched) {
                const label = friendlyCitations
                  ? `${formatFriendlyDocLabel(matched.filename || matched.doc_id)} · p.${matched.page}`
                  : matched.citation_key;
                return (
                  <button
                    type="button"
                    onClick={() => onSelectCitation(matched)}
                    title={`${matched.filename} · Page ${matched.page} (${matched.breadcrumb})`}
                    className="citation-pill mx-0.5 inline-flex items-center gap-1 rounded-full px-2 py-0.5 align-baseline font-sans text-[11px] font-medium leading-none transition hover:brightness-125 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400"
                  >
                    <FileText className="h-2.5 w-2.5 shrink-0" aria-hidden="true" />
                    <span>{label}</span>
                  </button>
                );
              }
            }
            return (
              <a
                href={href}
                target="_blank"
                rel="noreferrer"
                className="text-sovereign underline underline-offset-2 hover:text-emerald-300"
              >
                {children}
              </a>
            );
          },
        }}
      >
        {prepared}
      </ReactMarkdown>
    </div>
  );
}
