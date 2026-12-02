// Typed client for the PolicyLens API.

export const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type DocStatus = "queued" | "processing" | "ready" | "failed";

export interface DocumentOut {
  id: string;
  filename: string;
  status: DocStatus;
  progress: number;
  num_pages: number | null;
  ocr_pages: string | null;
  error: string | null;
  created_at: string;
}

export interface Citation {
  n: number;
  document_id: string;
  filename: string;
  page: number;
  quote: string;
}

export interface Source {
  chunk_id: string;
  document_id: string;
  filename: string;
  page_start: number;
  page_end: number;
  section: string | null;
  score: number;
  vector_score: number | null;
  text_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
  text: string;
}

export interface AskResponse {
  answer: string;
  answerable: boolean;
  confidence: number;
  standalone_question: string;
  refusal_reason: string | null;
  citations: Citation[];
  sources: Source[];
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

// Placeholder identity until auth (Milestone 7).
export function userHeaders(): Record<string, string> {
  return { "X-User-Id": "demo" };
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export async function listDocuments(): Promise<DocumentOut[]> {
  return json(
    await fetch(`${API_URL}/documents`, {
      headers: userHeaders(),
      cache: "no-store",
    }),
  );
}

export async function uploadDocuments(
  files: File[],
): Promise<{ document: DocumentOut; duplicate: boolean }[]> {
  const form = new FormData();
  files.forEach((f) => form.append("files", f));
  return json(
    await fetch(`${API_URL}/documents`, {
      method: "POST",
      body: form,
      headers: userHeaders(),
    }),
  );
}

export async function deleteDocument(id: string): Promise<void> {
  const res = await fetch(`${API_URL}/documents/${id}`, {
    method: "DELETE",
    headers: userHeaders(),
  });
  if (!res.ok && res.status !== 404)
    throw new Error("Could not delete the document");
}

export async function fetchPdf(id: string): Promise<ArrayBuffer> {
  const res = await fetch(`${API_URL}/documents/${id}/file`, {
    headers: userHeaders(),
  });
  if (!res.ok) throw new Error("Could not load the PDF");
  return res.arrayBuffer();
}
