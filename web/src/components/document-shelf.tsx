"use client";

import { FileText, Loader2, Trash2, Upload } from "lucide-react";
import { useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { type DocumentOut, deleteDocument, uploadDocuments } from "@/lib/api";
import { cn } from "@/lib/utils";

const MAX_MB = 20;

interface Props {
  docs: DocumentOut[];
  selected: Set<string>;
  onToggle: (id: string) => void;
  onChange: () => void;
}

export function DocumentShelf({ docs, selected, onToggle, onChange }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  async function upload(list: FileList | File[]) {
    const files = Array.from(list);
    const tooBig = files.find((f) => f.size > MAX_MB * 1024 * 1024);
    if (tooBig) return setMessage(`${tooBig.name} is over ${MAX_MB} MB.`);
    const notPdf = files.find(
      (f) => f.type !== "application/pdf" && !f.name.endsWith(".pdf"),
    );
    if (notPdf) return setMessage(`${notPdf.name} isn't a PDF.`);
    setBusy(true);
    setMessage(null);
    try {
      const res = await uploadDocuments(files);
      const dupes = res.filter((r) => r.duplicate).length;
      if (dupes)
        setMessage(
          `${dupes} file${dupes > 1 ? "s were" : " was"} already uploaded.`,
        );
      onChange();
    } catch (e) {
      setMessage((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <aside
      className="flex h-full flex-col gap-4 border-r border-rule bg-panel p-4"
      aria-label="Your documents"
    >
      <div>
        <h1 className="text-lg font-semibold tracking-tight">PolicyLens</h1>
        <p className="text-sm text-ink-soft">
          Answers from your policies, with the clause to prove it.
        </p>
      </div>

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (e.dataTransfer.files.length) upload(e.dataTransfer.files);
        }}
        className={cn(
          "rounded-md border border-dashed border-ink-faint bg-paper p-3 text-sm",
          dragging && "border-ink bg-marker/30",
        )}
      >
        <input
          ref={input}
          type="file"
          accept="application/pdf"
          multiple
          className="sr-only"
          data-testid="file-input"
          onChange={(e) => e.target.files && upload(e.target.files)}
        />
        <Button
          className="w-full"
          onClick={() => input.current?.click()}
          disabled={busy}
        >
          {busy ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <Upload className="h-4 w-4" />
          )}
          Upload PDFs
        </Button>
        <p className="mt-2 text-xs text-ink-soft">
          Or drop files here. Up to {MAX_MB} MB each. Policies often contain
          personal details; upload only documents you're allowed to share with
          this service.
        </p>
      </div>

      {message && (
        <p role="status" className="text-sm text-danger">
          {message}
        </p>
      )}

      <div className="min-h-0 flex-1 overflow-y-auto">
        {docs.length === 0 ? (
          <p className="text-sm text-ink-soft">
            No documents yet. Upload a policy wording to start asking questions.
          </p>
        ) : (
          <>
            <p className="mb-2 text-xs text-ink-soft">
              {selected.size
                ? `Asking about ${selected.size} selected`
                : "Asking about all documents"}
            </p>
            <ul className="space-y-1">
              {docs.map((d) => (
                <DocRow
                  key={d.id}
                  doc={d}
                  checked={selected.has(d.id)}
                  onToggle={onToggle}
                  onDeleted={onChange}
                />
              ))}
            </ul>
          </>
        )}
      </div>
    </aside>
  );
}

function DocRow({
  doc,
  checked,
  onToggle,
  onDeleted,
}: {
  doc: DocumentOut;
  checked: boolean;
  onToggle: (id: string) => void;
  onDeleted: () => void;
}) {
  const ready = doc.status === "ready";
  return (
    <li className="group rounded-md px-2 py-2 hover:bg-paper">
      <div className="flex items-start gap-2">
        <input
          type="checkbox"
          className="mt-1 accent-ink"
          checked={checked}
          disabled={!ready}
          onChange={() => onToggle(doc.id)}
          aria-label={`Limit questions to ${doc.filename}`}
        />
        <FileText
          className="mt-0.5 h-4 w-4 shrink-0 text-ink-soft"
          aria-hidden
        />
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-medium" title={doc.filename}>
            {doc.filename}
          </p>
          {ready && (
            <p className="text-xs text-ink-soft">
              {doc.num_pages} pages
              {doc.ocr_pages
                ? `, scanned pages read with OCR: ${doc.ocr_pages}`
                : ""}
            </p>
          )}
          {doc.status === "failed" && (
            <p className="text-xs text-danger">
              Couldn't read this file: {doc.error}
            </p>
          )}
          {(doc.status === "queued" || doc.status === "processing") && (
            <div
              className="mt-1 h-1.5 overflow-hidden rounded bg-rule"
              role="progressbar"
              aria-valuenow={doc.progress}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-label={`Reading ${doc.filename}`}
            >
              <div
                className="h-full bg-ink transition-[width]"
                style={{ width: `${Math.max(doc.progress, 5)}%` }}
              />
            </div>
          )}
        </div>
        <button
          className="rounded p-1 text-ink-faint opacity-0 hover:text-danger focus-visible:opacity-100 group-hover:opacity-100"
          aria-label={`Delete ${doc.filename}`}
          onClick={async () => {
            if (confirm(`Delete ${doc.filename}? This can't be undone.`)) {
              await deleteDocument(doc.id);
              onDeleted();
            }
          }}
        >
          <Trash2 className="h-4 w-4" />
        </button>
      </div>
    </li>
  );
}
