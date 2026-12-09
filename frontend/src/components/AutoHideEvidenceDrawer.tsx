"use client";

import { BookOpen, FileText, Layers, X } from "lucide-react";
import { useEffect } from "react";
import { formatFriendlyDocLabel, MarkdownAnswer } from "@/components/MarkdownAnswer";
import type { CitationItem } from "@/types/api";

interface AutoHideEvidenceDrawerProps {
  citation: CitationItem | null;
  onClose: () => void;
  showTechnicalIds?: boolean;
}

/**
 * Auto-hiding Evidence Drawer (`0px` when nothing is selected) for `/chat` and `/studio`.
 * Slides open cleanly ONLY when a user clicks an inline citation pill or verified source card.
 */
export function AutoHideEvidenceDrawer({
  citation,
  onClose,
  showTechnicalIds = false,
}: AutoHideEvidenceDrawerProps) {
  useEffect(() => {
    if (!citation) {
      return;
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [citation, onClose]);

  if (!citation) {
    return null;
  }

  return (
    <aside
      aria-label="Source Evidence Drawer"
      className="fixed inset-x-0 bottom-0 z-40 flex max-h-[75vh] flex-col rounded-t-2xl border-t border-borderSubtle bg-surface p-4 shadow-2xl transition-all lg:static lg:inset-auto lg:h-full lg:max-h-none lg:w-[360px] lg:shrink-0 lg:rounded-none lg:border-l lg:border-t-0"
    >
      <div className="mb-3 flex items-center justify-between border-b border-borderSubtle pb-3">
        <div className="flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-sovereign" aria-hidden="true" />
          <span className="text-xs font-semibold text-textPrimary">Verified Source</span>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close source drawer"
          className="rounded-md p-1 text-textSecondary transition hover:bg-elevated hover:text-textPrimary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sovereign"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      <div className="space-y-3.5 overflow-y-auto pr-1 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-borderSubtle bg-canvas/70 px-3 py-2.5">
          <div className="flex items-center gap-2 min-w-0">
            <FileText className="h-4 w-4 shrink-0 text-sovereign" aria-hidden="true" />
            <div className="min-w-0">
              <p className="truncate font-semibold text-textPrimary" title={citation.filename}>
                {formatFriendlyDocLabel(citation.filename || citation.doc_id)}
              </p>
              <p className="truncate text-[11px] text-textSecondary">
                {citation.filename} · Page {citation.page}
              </p>
            </div>
          </div>
          <span className="rounded-full border border-sovereign/30 bg-sovereign/10 px-2 py-0.5 font-mono text-[10px] font-medium text-sovereign">
            {Math.round(citation.score * 100)}% match
          </span>
        </div>

        {showTechnicalIds && (
          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-textSecondary">
            <span className="citation-pill rounded px-1.5 py-0.5">{citation.citation_key}</span>
            <span>score={citation.score.toFixed(4)}</span>
          </div>
        )}

        <div className="flex items-start gap-2 rounded-lg border border-borderSubtle/70 bg-canvas/40 px-3 py-2 text-[11px] text-textSecondary">
          <Layers className="mt-0.5 h-3.5 w-3.5 shrink-0 text-sovereign" aria-hidden="true" />
          <span>{citation.breadcrumb}</span>
        </div>

        <div className="space-y-1.5">
          <p className="text-[11px] font-medium text-textSecondary">Verified Source Excerpt</p>
          <div className="rounded-xl border border-teal-500/30 bg-elevated/80 p-3.5 text-[13px] leading-6 text-textPrimary">
            <MarkdownAnswer
              content={citation.content || citation.snippet}
              citations={[]}
              onSelectCitation={() => undefined}
            />
          </div>
        </div>
      </div>
    </aside>
  );
}
