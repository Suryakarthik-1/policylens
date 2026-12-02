"use client";

import { ChevronDown, Loader2, SendHorizontal } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { AnswerText } from "@/components/answer-text";
import { Button } from "@/components/ui/button";
import {
  API_URL,
  type AskResponse,
  type Citation,
  type Source,
  userHeaders,
} from "@/lib/api";
import { readSse } from "@/lib/sse";

interface Message {
  id: number;
  question: string;
  text: string; // streamed text, replaced by the final answer
  final?: AskResponse;
  sources: Source[];
  error?: string;
}

interface Props {
  documentIds: string[];
  hasDocuments: boolean;
  onCite: (c: Citation) => void;
}

const EXAMPLES = [
  "What is the room rent limit?",
  "How long is the waiting period for pre-existing diseases?",
  "Is maternity covered?",
];

export function Chat({ documentIds, hasDocuments, onCite }: Props) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  function patch(id: number, update: (m: Message) => Message) {
    setMessages((ms) => ms.map((m) => (m.id === id ? update(m) : m)));
  }

  async function ask(question: string) {
    if (!question.trim() || busy) return;
    const history = messages
      .filter((m) => m.final)
      .flatMap((m) => [
        { role: "user" as const, content: m.question },
        { role: "assistant" as const, content: m.final!.answer },
      ]);
    const id = Date.now();
    setMessages((ms) => [...ms, { id, question, text: "", sources: [] }]);
    setInput("");
    setBusy(true);
    try {
      const res = await fetch(`${API_URL}/ask/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...userHeaders() },
        body: JSON.stringify({
          question,
          history,
          document_ids: documentIds.length ? documentIds : null,
        }),
      });
      if (!res.ok)
        throw new Error(
          res.status === 429
            ? "Too many questions. Wait a minute and try again."
            : `The server returned ${res.status}.`,
        );
      for await (const ev of readSse(res)) {
        const data = JSON.parse(ev.data);
        if (ev.event === "sources") patch(id, (m) => ({ ...m, sources: data }));
        else if (ev.event === "token")
          patch(id, (m) => ({ ...m, text: m.text + data.text }));
        else if (ev.event === "final")
          patch(id, (m) => ({ ...m, final: data, text: data.answer }));
        else if (ev.event === "error")
          patch(id, (m) => ({ ...m, error: data.detail }));
      }
    } catch (e) {
      patch(id, (m) => ({ ...m, error: (e as Error).message }));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section
      className="flex h-full min-w-0 flex-col"
      aria-label="Questions and answers"
    >
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-2xl px-4 py-8">
          {messages.length === 0 && (
            <div className="space-y-4">
              <h2 className="font-serif text-3xl leading-tight">
                Ask your policy anything.
              </h2>
              <p className="max-w-prose text-ink-soft">
                Every answer quotes the exact clause it relies on, and opens the
                page so you can check it. If your documents don't say, you'll be
                told so instead of getting a guess.
              </p>
              {hasDocuments && (
                <div className="flex flex-wrap gap-2">
                  {EXAMPLES.map((q) => (
                    <Button
                      key={q}
                      variant="outline"
                      size="sm"
                      onClick={() => ask(q)}
                    >
                      {q}
                    </Button>
                  ))}
                </div>
              )}
            </div>
          )}
          <ol className="space-y-10">
            {messages.map((m) => (
              <li key={m.id} className="space-y-3">
                <p className="font-medium">{m.question}</p>
                <AnswerBlock m={m} onCite={onCite} />
              </li>
            ))}
          </ol>
          <div ref={bottom} />
        </div>
      </div>

      <form
        className="border-t border-rule bg-paper p-3"
        onSubmit={(e) => {
          e.preventDefault();
          ask(input);
        }}
      >
        <div className="mx-auto flex max-w-2xl gap-2">
          <label htmlFor="question" className="sr-only">
            Your question
          </label>
          <input
            id="question"
            value={input}
            maxLength={1000}
            onChange={(e) => setInput(e.target.value)}
            placeholder={
              hasDocuments ? "Ask about your policies" : "Upload a policy first"
            }
            disabled={!hasDocuments}
            className="h-10 min-w-0 flex-1 rounded-md border border-rule px-3 placeholder:text-ink-faint focus:border-ink focus:outline-none"
          />
          <Button
            type="submit"
            className="h-10"
            disabled={busy || !input.trim() || !hasDocuments}
          >
            {busy ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <SendHorizontal className="h-4 w-4" />
            )}
            Ask
          </Button>
        </div>
      </form>
    </section>
  );
}

function AnswerBlock({
  m,
  onCite,
}: {
  m: Message;
  onCite: (c: Citation) => void;
}) {
  if (m.error) return <p className="text-sm text-danger">{m.error}</p>;
  if (!m.text && !m.final)
    return <p className="text-sm text-ink-soft">Searching your documents…</p>;
  const refused = m.final && !m.final.answerable;
  return (
    <div className="space-y-3">
      {refused ? (
        <p className="font-serif text-[1.0625rem] text-ink-soft">
          {m.final!.answer}
        </p>
      ) : (
        <AnswerText
          text={m.text}
          citations={m.final?.citations ?? []}
          onCite={onCite}
        />
      )}
      {m.final && !refused && m.final.citations.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {m.final.citations.map((c, i) => (
            <button
              key={i}
              onClick={() => onCite(c)}
              className="max-w-full rounded-md border border-rule px-2 py-1 text-left text-xs hover:border-ink"
            >
              <span className="font-medium">{c.filename}</span>, page {c.page}
            </button>
          ))}
        </div>
      )}
      {m.sources.length > 0 && <Sources sources={m.sources} />}
    </div>
  );
}

function Sources({ sources }: { sources: Source[] }) {
  return (
    <details className="group text-sm">
      <summary className="flex cursor-pointer list-none items-center gap-1 text-ink-soft hover:text-ink">
        <ChevronDown className="h-4 w-4 transition-transform group-open:rotate-180" />
        Show the {sources.length} passages searched
      </summary>
      <ol className="mt-3 space-y-3">
        {sources.map((s, i) => (
          <li key={s.chunk_id} className="border-l-2 border-rule pl-3">
            <p className="text-xs text-ink-soft">
              [{i + 1}] {s.filename}, p. {s.page_start}
              {s.page_end !== s.page_start ? `–${s.page_end}` : ""}
              {s.section ? `, ${s.section}` : ""}
            </p>
            <p className="text-xs text-ink-faint">
              {[
                s.rerank_score != null &&
                  `re-rank ${s.rerank_score.toFixed(3)}`,
                s.vector_score != null &&
                  `similarity ${s.vector_score.toFixed(3)}`,
                s.text_score != null && `keyword ${s.text_score.toFixed(3)}`,
              ]
                .filter(Boolean)
                .join(", ")}
            </p>
            <p className="mt-1 line-clamp-4 font-serif text-ink-soft">
              {s.text}
            </p>
          </li>
        ))}
      </ol>
    </details>
  );
}
