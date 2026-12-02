# PolicyLens

Ask plain-English questions about insurance policy PDFs and get answers grounded **only** in your documents, with page-level citations, and a refusal when the answer isn't there.

> 🚧 Work in progress. Done: scaffold, CI, ingestion (M2), `/ask` with citations + refusal (M3), hybrid retrieval + re-ranking (M4), evaluation harness + results (M5), Next.js UI with streaming answers and a citation PDF viewer (M6).

## Local setup

```bash
cp .env.example .env
docker compose up -d db          # or: podman compose up -d db
cd api && python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
alembic upgrade head && uvicorn app.main:app --reload    # http://localhost:8000/docs
cd ../web && npm install && npm run dev                 # http://localhost:3000
```

## Ingestion pipeline

`POST /documents` (multipart, PDFs ≤ 20 MB) → stored, SHA-256 de-duplicated per user → background job:

1. **Parse** with PyMuPDF, keeping page numbers; pages with < 40 chars of text are treated as scanned, OCR'd with Tesseract if installed (`pip install -e ".[ocr]"`) and flagged in `ocr_pages`.
2. **Clean**: drop headers/footers repeated on ≥ 50% of pages, page-number lines, re-join hyphenated words.
3. **Chunk by structure**: split on section headings (`SECTION 3`, `4.2 Exclusions`, ALL-CAPS lines), then LangChain's `RecursiveCharacterTextSplitter` (~800 tokens, 120 overlap). Each chunk keeps doc id, page range, section heading, index.
4. **Embed** with the Jina AI API (`jina-embeddings-v5-text-small`, 768-d, separate query and passage task adapters), paced under the free tier's tokens-per-minute limit. Embeddings are cached in Postgres by `sha256(model, task, text)`. Alternatives via `EMBEDDING_PROVIDER`: `local` (`BAAI/bge-base-en-v1.5`, no key, runs on your CPU) or `gemini`.
5. **Store** in pgvector (HNSW, cosine) plus a generated `tsvector` column (GIN) for full-text search.

Poll `GET /documents/{id}` for `status` / `progress`.

## Question answering (`POST /ask`)

1. **Rewrite** follow-ups ("what about for accidents?") into a standalone question using chat history.
2. **Retrieve** (scoped to the user's selected documents), `RETRIEVAL_MODE`:
   - `vector`: pgvector cosine top-k.
   - `hybrid`: top-30 by cosine **+** top-30 by Postgres full-text (`ts_rank_cd`, query terms OR-ed, English stemming), merged with **Reciprocal Rank Fusion** (`1/(60+rank)`), which needs no score calibration between the two.
   - `hybrid_rerank` (default): the top-20 fused candidates are re-scored by **Jina Rerank** (`jina-reranker-v3.5`, default), Cohere Rerank, or a local `BAAI/bge-reranker-base` cross-encoder, then top-6 kept.
3. **Refuse early** if the best cosine similarity among the kept chunks is below `MIN_RETRIEVAL_SCORE`, so no LLM call is spent on an unanswerable question.
4. **Generate** with DeepSeek (`deepseek-flash`, any OpenAI-compatible API works) at temperature 0 in JSON mode, validated by Pydantic (`answer`, `citations[{source, quote}]`, `confidence`, `answerable`); one retry with the validation error if it fails.
5. **Verify citations**: each quote must appear (exactly or ≥ 90% fuzzy) in the cited chunk, otherwise it's dropped; the page is resolved inside the chunk's page range by searching the PDF.
6. **Refuse** with "I couldn't find this in your documents." if the model says unanswerable or no citation survives.

Document text is fenced in `<sources>` tags, escaped so a document can't close the fence, and the system prompt treats it as data, never instructions.

### Re-ranker on free-tier hosting

The local cross-encoder needs PyTorch (~1 GB image, ~1 GB RAM), more than most free tiers allow. It's an optional extra (`pip install -e ".[rerank]"`). Without it the API logs a warning and serves `hybrid`. In production either set `RERANKER=cohere` with a `COHERE_API_KEY` (no local model) or `RERANKER=none`. The eval ablations quantify what each choice costs.

## Web app

Next.js 14 (App Router) + TypeScript + Tailwind, with shadcn/ui-style components.
- **Documents:** upload by button or drag-and-drop. A progress bar shows while each policy is read, and checkboxes scope questions to selected documents.
- **Streaming answers:** `POST /ask/stream` sends Server-Sent Events. The model's JSON is parsed as it streams (`app/rag/jsonstream.py`), so the answer appears word by word, while the citation check still runs on the complete reply.
- **Citations:** shown as highlighter chips. Clicking one opens the PDF (`react-pdf`) at the cited page, with the quoted passage highlighted in the page's own text layer.
- **"Show the passages searched":** lists each retrieved chunk with its re-rank, similarity and keyword scores.

Tests: Vitest unit tests, plus a Playwright happy path (upload, ask, open citation) against a mocked API, so it runs in CI without keys.

## Evaluation

`eval/golden.jsonl` holds 52 questions over four public Indian policy wordings (two insurers' versions each of the standard *Arogya Sanjeevani* health policy and the *Saral Jeevan Bima* term plan), so there are real cross-insurer differences to test (e.g. joint-replacement waiting 36 vs 48 months, claim settlement 15 vs 30 days). Every gold answer and gold page was checked against the PDF text. The PDFs are not committed (insurer copyright): `eval/download.sh` fetches them and verifies SHA-256 checksums.

`python -m eval.run` measures:
- **Retrieval:** Hit@6, Recall@6 and MRR against gold pages; multi-document recall on comparison questions.
- **Generation:** answer correctness (LLM judge vs reference, 0 / 0.5 / 1) and faithfulness (share of the answer's claims supported by the cited chunks).
- **Citations:** whether each quote is really on the page the UI will open.
- **Refusals:** accuracy on unanswerable questions, plus the false-refusal rate on answerable ones.
- **Ops:** p50/p95 latency and cost per query from token counts (`eval/prices.json`, DeepSeek peak rates as an upper bound).

CI runs a 10-question subset against the real APIs and fails the build if Hit@6 < 0.8 or faithfulness < 0.85 (skipped when the API secrets aren't configured).

## Repo layout

`api/` FastAPI backend · `web/` Next.js frontend · `eval/` evaluation harness · `infra/` Docker & deploy configs · `docs/` design notes

License: MIT

## Evaluation results

<!-- EVAL:START -->
Golden set: **52 questions** (42 answerable incl. cross-document comparisons, 10 unanswerable) over 4 public policy wordings (104 pages). Embeddings `BAAI/bge-base-en-v1.5`, generator `deepseek-flash`, top-k 6. Judge: same LLM, temperature 0, fixed rubric.

**Retrieval mode** (800-token chunks)

| Mode | Hit@6 | Recall@6 | MRR | Multi-doc recall | Correctness | Faithfulness | Citation acc. | Refusal acc. | False refusals | p50 / p95 latency | $/query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Vector only | 66.7% | 63.1% | 0.302 | 37.5% | 59.5% | 100.0% | 100.0% | 90.0% | 38.1% | 2.6 s / 5.7 s | $0.0018 |
| Hybrid (vector + full-text, RRF) | 61.9% | 60.7% | 0.343 | 62.5% | — | — | — | — | — | 0.0 s / 0.0 s (retrieval only) | — |
| Hybrid + cross-encoder re-rank | 78.6% | 76.2% | 0.421 | 50.0% | — | — | — | — | — | 12.0 s / 16.6 s (retrieval only) | — |

**Chunk size** (hybrid + re-rank, 120-token overlap, retrieval only)

| Chunk tokens | Hit@6 | Recall@6 | MRR | Multi-doc recall |
|---|---|---|---|---|
| 500 | 73.8% | 72.6% | 0.451 | 62.5% |
| 800 | 78.6% | 76.2% | 0.421 | 50.0% |
| 1200 | 76.2% | 73.8% | 0.399 | 50.0% |

**Embedding model** (retrieval only, 800-token chunks)

| Embedding | Mode | Hit@6 | Recall@6 | MRR |
|---|---|---|---|---|
| gemini-embedding-001 (API) | Vector only | 88.1% | 84.5% | 0.507 |
| gemini-embedding-001 (API) | Hybrid (vector + full-text, RRF) | 83.3% | 82.1% | 0.429 |
| gemini-embedding-001 (API) | Hybrid + cross-encoder re-rank | 90.5% | 88.1% | 0.464 |
| bge-base-en-v1.5 (local) | Vector only | 66.7% | 63.1% | 0.302 |
| bge-base-en-v1.5 (local) | Hybrid (vector + full-text, RRF) | 61.9% | 60.7% | 0.343 |
| bge-base-en-v1.5 (local) | Hybrid + cross-encoder re-rank | 78.6% | 76.2% | 0.421 |
<!-- EVAL:END -->

### What the numbers say

- **Embeddings matter most.** Switching from Gemini's API embeddings to the free local `bge-base-en-v1.5` costs about 12 to 21 points of Hit@6. Local wins on cost, privacy and quotas (Gemini's free tier caps embeddings at 1,000 per day); the API wins on quality. With Gemini embeddings the full pipeline reached **90.5% Hit@6, 82.1% answer correctness and 98.8% faithfulness** (`eval/results/gemini-embedding-001/`).
- **Re-ranking is the biggest single lever** with either model (local: 66.7% to 78.6% Hit@6), but the CPU cross-encoder adds about 10 s per query.
- **Hybrid search alone doesn't beat vector search on Hit@6**, because keyword search over-rewards boilerplate repeated across policies. It does help cross-document comparison questions.
- **Citations and refusals hold up:** every surviving citation's quote is on the cited page (100%), and 9 to 10 of the 10 unanswerable questions are refused. The main failure mode is over-refusal when retrieval misses the relevant clause.
- Generation metrics for hybrid modes with local embeddings are pending a re-run (the run stopped when the DeepSeek account ran out of credit).

**Caveats:** one golden set of 52 questions written by the author over 4 documents; the judge is the same model as the generator (self-preference bias likely inflates faithfulness); latency was measured on a laptop CPU against public APIs. Reproduce with `eval/download.sh && eval/ablate.sh && python -m eval.report --write`.
