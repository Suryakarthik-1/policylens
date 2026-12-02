"use client";

import type { Citation } from "@/lib/api";
import { splitCitations } from "@/lib/answer";

interface Props {
  text: string;
  citations: Citation[];
  onCite: (c: Citation) => void;
}

/** Answer prose with [n] markers turned into highlighter-style citation chips. */
export function AnswerText({ text, citations, onCite }: Props) {
  // One source can be cited several times with different quotes: the k-th [n] marker
  // maps to the k-th citation of source n (falling back to its last one).
  const byN = new Map<number, Citation[]>();
  for (const c of citations) byN.set(c.n, [...(byN.get(c.n) ?? []), c]);
  const seen = new Map<number, number>();
  return (
    <p className="whitespace-pre-wrap font-serif text-[1.0625rem] leading-relaxed">
      {splitCitations(text).map((seg, i) => {
        if (seg.kind === "text") return <span key={i}>{seg.text}</span>;
        const list = byN.get(seg.n);
        const k = seen.get(seg.n) ?? 0;
        seen.set(seg.n, k + 1);
        const c = list?.[Math.min(k, list.length - 1)];
        if (!c) return null; // unverified citation: dropped by the server, so hide its marker
        return (
          <button
            key={i}
            onClick={() => onCite(c)}
            className="mx-0.5 rounded-sm bg-marker px-1 align-baseline font-sans text-xs font-semibold text-ink hover:bg-marker-deep"
            title={`${c.filename}, page ${c.page}: “${c.quote}”`}
            aria-label={`Open ${c.filename} at page ${c.page}`}
          >
            p.{c.page}
          </button>
        );
      })}
    </p>
  );
}
