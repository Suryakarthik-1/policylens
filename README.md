# PolicyLens

Ask plain-English questions about insurance policy PDFs and get answers grounded **only** in your documents, with page-level citations, and a refusal when the answer isn't there.

> 🚧 Work in progress. Done: scaffold, CI, ingestion (M2), `/ask` with citations + refusal (M3), hybrid retrieval + re-ranking (M4).

## Local setup

```bash
cp .env.example .env
docker compose up -d db          # or: podman compose up -d db
cd api && python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
alembic upgrade head && uvicorn app.main:app --reload    # http://localhost:8000/healthz, /docs
pytest
```

## Ingestion pipeline

`POST /documents` (multipart, PDFs ≤ 20 MB) → stored, SHA-256 de-duplicated per user → background job:

1. **Parse** with PyMuPDF, keeping page numbers; pages with < 40 chars of text are treated as scanned, OCR'd with Tesseract if installed (`pip install -e ".[ocr]"`) and flagged in `ocr_pages`.
2. **Clean**: drop headers/footers repeated on ≥ 50% of pages, page-number lines, re-join hyphenated words.
3. **Chunk by structure**: split on section headings (`SECTION 3`, `4.2 Exclusions`, ALL-CAPS lines), then LangChain's `RecursiveCharacterTextSplitter` (~800 tokens, 120 overlap). Each chunk keeps doc id, page range, section heading, index.
4. **Embed** in batches with exponential-backoff retry (Gemini `gemini-embedding-001`, 768-d, re-normalised), cached in Postgres by `sha256(model, text)`.
5. **Store** in pgvector (HNSW, cosine) plus a generated `tsvector` column (GIN) for full-text search.

Poll `GET /documents/{id}` for `status` / `progress`.

## Question answering (`POST /ask`)

1. **Rewrite** follow-ups ("what about for accidents?") into a standalone question using chat history.
2. **Retrieve** (scoped to the user's selected documents), `RETRIEVAL_MODE`:
   - `vector`: pgvector cosine top-k.
   - `hybrid`: top-30 by cosine **+** top-30 by Postgres full-text (`ts_rank_cd`, query terms OR-ed, English stemming), merged with **Reciprocal Rank Fusion** (`1/(60+rank)`), which needs no score calibration between the two.
   - `hybrid_rerank` (default): the top-20 fused candidates are re-scored by a **cross-encoder** (`BAAI/bge-reranker-base`, local) or **Cohere Rerank** (`RERANKER=cohere`), then top-6 kept.
3. **Refuse early** if the best cosine similarity among the kept chunks is below `MIN_RETRIEVAL_SCORE`, so no LLM call is spent on an unanswerable question.
4. **Generate** with Gemini at temperature 0 in JSON mode, validated by Pydantic (`answer`, `citations[{source, quote}]`, `confidence`, `answerable`); one retry with the validation error if it fails.
5. **Verify citations**: each quote must appear (exactly or ≥ 90% fuzzy) in the cited chunk, otherwise it's dropped; the page is resolved inside the chunk's page range by searching the PDF.
6. **Refuse** with "I couldn't find this in your documents." if the model says unanswerable or no citation survives.

Document text is fenced in `<sources>` tags, escaped so a document can't close the fence, and the system prompt treats it as data, never instructions.

### Re-ranker on free-tier hosting

The local cross-encoder needs PyTorch (~1 GB image, ~1 GB RAM), more than most free tiers allow. It's an optional extra (`pip install -e ".[rerank]"`). Without it the API logs a warning and serves `hybrid`. In production either set `RERANKER=cohere` with a `COHERE_API_KEY` (no local model) or `RERANKER=none`. The eval ablations quantify what each choice costs.

## Repo layout

`api/` FastAPI backend · `web/` Next.js frontend · `eval/` evaluation harness · `infra/` Docker & deploy configs · `docs/` design notes

License: MIT
