"use client";

import { X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import "react-pdf/dist/Page/TextLayer.css";

import { Button } from "@/components/ui/button";
import { type Citation, fetchPdf } from "@/lib/api";
import { norm } from "@/lib/answer";

// Served from public/ (copied by `npm run copy-pdf-worker`): Next 14's minifier
// cannot parse the pre-minified ESM worker if it is bundled.
pdfjs.GlobalWorkerOptions.workerSrc = "/pdf.worker.min.mjs";

interface Props {
  citation: Citation;
  onClose: () => void;
}

export default function PdfViewer({ citation, onClose }: Props) {
  const [file, setFile] = useState<{ data: ArrayBuffer } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [width, setWidth] = useState(560);

  useEffect(() => {
    let live = true;
    setFile(null);
    fetchPdf(citation.document_id)
      .then((data) => live && setFile({ data }))
      .catch((e: Error) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [citation.document_id]);

  const container = useCallback((el: HTMLDivElement | null) => {
    if (el) setWidth(Math.min(el.clientWidth - 32, 720));
  }, []);

  // Highlight text-layer items that are part of the quoted passage.
  const quote = useMemo(() => norm(citation.quote), [citation.quote]);
  const renderText = useCallback(
    ({ str }: { str: string }) => {
      const n = norm(str);
      const escape = (s: string) =>
        s.replace(
          /[&<>]/g,
          (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[ch]!,
        );
      return n.length > 3 && quote.includes(n)
        ? `<mark class="quote">${escape(str)}</mark>`
        : escape(str);
    },
    [quote],
  );

  return (
    <section
      className="fixed inset-0 z-20 flex animate-slide-in flex-col bg-paper md:static md:z-auto md:border-l md:border-rule"
      aria-label="Cited page"
    >
      <header className="flex items-start gap-3 border-b border-rule px-4 py-3">
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-medium">{citation.filename}</p>
          <p className="text-xs text-ink-soft">Page {citation.page}</p>
        </div>
        <Button
          variant="ghost"
          size="icon"
          onClick={onClose}
          aria-label="Close document"
        >
          <X className="h-4 w-4" />
        </Button>
      </header>
      <blockquote className="border-b border-rule bg-panel px-4 py-3 font-serif text-sm">
        <span className="bg-marker/70">{citation.quote}</span>
      </blockquote>
      <div ref={container} className="min-h-0 flex-1 overflow-auto p-4">
        {error && <p className="text-sm text-danger">{error}</p>}
        {file && (
          <Document
            file={file}
            loading={<p className="text-sm text-ink-soft">Opening the PDF…</p>}
          >
            <Page
              pageNumber={citation.page}
              width={width}
              renderAnnotationLayer={false}
              customTextRenderer={renderText}
              className="shadow-[0_0_0_1px_#D3D9E2]"
            />
          </Document>
        )}
      </div>
    </section>
  );
}
