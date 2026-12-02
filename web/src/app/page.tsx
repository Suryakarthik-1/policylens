"use client";

import dynamic from "next/dynamic";
import { FolderOpen, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { Chat } from "@/components/chat";
import { DocumentShelf } from "@/components/document-shelf";
import { type Citation, type DocumentOut, listDocuments } from "@/lib/api";

// pdf.js touches browser globals: load the viewer on the client only.
const PdfViewer = dynamic(() => import("@/components/pdf-viewer"), {
  ssr: false,
});

export default function Workspace() {
  const [docs, setDocs] = useState<DocumentOut[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [citation, setCitation] = useState<Citation | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [shelfOpen, setShelfOpen] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setDocs(await listDocuments());
      setLoadError(null);
    } catch {
      setLoadError("Can't reach the PolicyLens API. Check that it's running.");
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  // Poll while anything is still being read, for the progress bars.
  useEffect(() => {
    if (!docs.some((d) => d.status === "queued" || d.status === "processing"))
      return;
    const t = setInterval(refresh, 1000);
    return () => clearInterval(t);
  }, [docs, refresh]);

  const ready = docs.filter((d) => d.status === "ready");

  return (
    <main
      className="grid h-dvh grid-cols-1 md:grid-cols-[18rem_minmax(0,1fr)] data-[pdf=true]:md:grid-cols-[18rem_minmax(0,1fr)_minmax(0,1fr)]"
      data-pdf={!!citation}
    >
      <div
        className={
          shelfOpen
            ? "fixed inset-0 z-30 md:static md:z-auto md:min-h-0"
            : "hidden md:block md:min-h-0"
        }
      >
        <button
          className="absolute right-3 top-3 z-10 rounded p-2 md:hidden"
          onClick={() => setShelfOpen(false)}
          aria-label="Close documents"
        >
          <X className="h-5 w-5" />
        </button>
        <DocumentShelf
          docs={docs}
          selected={selected}
          onChange={refresh}
          onToggle={(id) =>
            setSelected((s) => {
              const next = new Set(s);
              if (next.has(id)) next.delete(id);
              else next.add(id);
              return next;
            })
          }
        />
      </div>
      <div className="flex min-h-0 flex-col">
        <div className="flex items-center justify-between border-b border-rule px-4 py-2 md:hidden">
          <span className="font-semibold">PolicyLens</span>
          <button
            className="flex items-center gap-1 text-sm"
            onClick={() => setShelfOpen(true)}
          >
            <FolderOpen className="h-4 w-4" /> Documents ({docs.length})
          </button>
        </div>
        {loadError && (
          <p className="border-b border-rule bg-panel px-4 py-2 text-sm text-danger">
            {loadError}
          </p>
        )}
        <div className="min-h-0 flex-1">
          <Chat
            documentIds={[...selected]}
            hasDocuments={ready.length > 0}
            onCite={setCitation}
          />
        </div>
      </div>
      {citation && (
        <div className="min-h-0">
          <PdfViewer
            key={`${citation.document_id}-${citation.page}-${citation.quote}`}
            citation={citation}
            onClose={() => setCitation(null)}
          />
        </div>
      )}
    </main>
  );
}
