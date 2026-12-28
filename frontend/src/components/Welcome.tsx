import {
  ArrowUpRight,
  Clock3,
  DatabaseBackup,
  GitCompareArrows,
  ShieldCheck,
  X,
} from "lucide-react";
import { useRef } from "react";

export function Signup() {
  const dialog = useRef<HTMLDialogElement>(null);
  const destination = process.env.NEXT_PUBLIC_SIGNUP_URL;
  if (destination)
    return (
      <a className="signup" href={destination} target="_blank" rel="noopener noreferrer">
        Sign up <ArrowUpRight aria-hidden="true" />
        <span className="sr-only"> (opens in new tab)</span>
      </a>
    );
  return (
    <>
      <button type="button" className="signup" onClick={() => dialog.current?.showModal()}>
        Sign up for updates <ArrowUpRight aria-hidden="true" />
      </button>
      <dialog
        ref={dialog}
        onClick={(e) => {
          if (e.target === dialog.current) {
            dialog.current?.close();
          }
        }}
        className="m-auto w-[min(400px,92vw)] rounded-2xl p-7 text-textPrimary backdrop:bg-black/30"
      >
        <button
          type="button"
          aria-label="Close"
          className="float-right"
          onClick={() => dialog.current?.close()}
        >
          <X size={20} aria-hidden="true" />
        </button>
        <h2 className="text-xl font-semibold">Sign up for updates</h2>
        <p className="my-4 text-sm leading-relaxed text-textSecondary">
          This shared workspace is open without an account. To get release notifications on GitHub,
          choose Watch, then Custom and Releases.
        </p>
        <a
          className="signup"
          href="https://github.com/amirulhazym/sovereign-agentic-rag"
          target="_blank"
          rel="noreferrer"
        >
          Open GitHub <ArrowUpRight />
        </a>
      </dialog>
    </>
  );
}

export function Welcome() {
  return (
    <div className="welcome">
      <svg viewBox="0 0 110 80" width="98" fill="#ff7124" aria-hidden="true">
        <g transform="rotate(-8 55 40)">
          {Array.from({ length: 16 }, (_, i) => (
            <rect
              key={i}
              x="50"
              y="4"
              width="10"
              height="32"
              rx="5"
              transform={`rotate(${i * 22.5} 55 40)`}
            />
          ))}
          <circle cx="55" cy="40" r="27" />
          <g fill="#291e17">
            <ellipse cx="46" cy="37" rx="2.6" ry="4.6" />
            <ellipse cx="64" cy="37" rx="2.6" ry="4.6" />
          </g>
          <path
            d="M48 46Q55 55 62 46"
            stroke="#291e17"
            strokeWidth="2.8"
            fill="none"
            strokeLinecap="round"
          />
        </g>
        <path d="M96 5Q97 15 105 16Q97 17 96 27Q95 17 87 16Q95 15 96 5M10 46Q11 53 17 54Q11 55 10 62Q9 55 3 54Q9 53 10 46" />
      </svg>
      <h1>What can I help you with?</h1>
      <p>
        Ask about your workspace documents in English or Bahasa Melayu and get answers with
        verified sources.
      </p>
    </div>
  );
}

const icons = [Clock3, DatabaseBackup, ShieldCheck, GitCompareArrows];
export function Suggestions({
  items,
  onSelect,
}: {
  items: { title: string; prompt: string }[];
  onSelect: (prompt: string) => void;
}) {
  return (
    <div className="suggestions">
      {items.map(({ title, prompt }, i) => {
        const Icon = icons[i % icons.length];
        return (
          <button type="button" key={title} title={prompt} onClick={() => onSelect(prompt)}>
            <Icon aria-hidden="true" />
            {title}
          </button>
        );
      })}
    </div>
  );
}
