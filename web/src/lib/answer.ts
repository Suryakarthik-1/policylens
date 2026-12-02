// Split an answer into text and citation markers like [1] or [1, 3].

export type Segment =
  | { kind: "text"; text: string }
  | { kind: "cite"; n: number };

export function splitCitations(answer: string): Segment[] {
  const out: Segment[] = [];
  const re = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
  let last = 0;
  for (const m of answer.matchAll(re)) {
    const idx = m.index ?? 0;
    if (idx > last) out.push({ kind: "text", text: answer.slice(last, idx) });
    for (const n of m[1].split(","))
      out.push({ kind: "cite", n: Number(n.trim()) });
    last = idx + m[0].length;
  }
  if (last < answer.length)
    out.push({ kind: "text", text: answer.slice(last) });
  return out;
}

/** Normalise text for matching a quote against PDF text-layer items. */
export function norm(s: string): string {
  return s
    .toLowerCase()
    .replace(/[“”‘’"'`]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}
