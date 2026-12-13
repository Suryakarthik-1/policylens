# PolicyLens

Ask plain-English questions about insurance policy PDFs and get answers grounded **only** in your documents, with page-level citations, and a refusal when the answer isn't there.

![PolicyLens demo: upload a sample policy, ask about room rent, and open the highlighted quote in the original PDF](docs/images/policylens-demo.gif)

*Recorded in Chromium with a sample policy PDF and mocked API responses.*

> 🚧 Work in progress. Done: scaffold, CI, ingestion (M2), `/ask` with citations + refusal (M3), hybrid retrieval + re-ranking (M4), evaluation harness + results (M5), Next.js UI with streaming answers and a citation PDF viewer (M6).

## Demo: from question to source

These screenshots show the actual PolicyLens UI in Chromium with the sample insurance PDF. The browser test uses fixture responses, not a live model.

**1. Ask a question and see the cited answer and retrieved passage.**

![PolicyLens answers a room-rent question and shows the retrieved passage and rerank score](docs/images/cited-answer.png)

**2. Open the citation to see the highlighted quote on the original PDF page.**

![The PDF viewer opens page 1 and highlights the sentence supporting the answer](docs/images/pdf-quote.png)

## How the models work together

![Jina embeddings encode passages, Jina Rerank orders results, and DeepSeek or Codex generates a cited answer](docs/images/model-roles.svg)

![A PDF is parsed and indexed in PostgreSQL; a question triggers hybrid search, reranking, generation and citation checks](docs/images/evidence-flow.svg)

## Local setup

Use Python 3.11 and Node 22 to match CI. From the repo root, start PostgreSQL and configure the API. Do not overwrite an existing `api/.env`.

```bash
cp -n .env.example api/.env
docker compose up -d db          # or: podman compose up -d db
```

In `api/.env`, check that `DATABASE_URL` matches the Compose database, set `JINA_API_KEY`, and choose a generator. The default is DeepSeek via `OPENAI_API_KEY`; Codex is an alternative below. Then start the API:

```bash
cd api
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app --reload    # http://localhost:8000/docs
```

In a second terminal, from the repo root:

```bash
cd web
npm ci
npm run dev                     # http://localhost:3000
```

For local answer generation through a ChatGPT login, install Codex CLI, run
`codex login`, and set `LLM_PROVIDER=codex` and `LLM_MODEL=codex-cli` in
`api/.env`. Start the API directly on the host so it can use that login.
Keep this mode on localhost, since the local API uses a shared demo identity.
Jina still handles embeddings and reranking. The chat displays the full answer
after the CLI finishes and PolicyLens checks the citations.

If uploads become ready but chat reports that the model is busy, check the generator separately from Jina. For Codex, run `codex login status` and try `codex exec 'Reply with OK'` from the checkout; a valid login can still hit a usage limit. For DeepSeek, a `402 Insufficient Balance` means the account needs credits or you need a different generator.

To verify the backend without using provider credits, run the suite from `api/` with an activated environment and migrated PostgreSQL:

```bash
EMBEDDING_PROVIDER=fake LLM_PROVIDER=fake RERANKER=fake pytest -q -rs
```

If PostgreSQL is unavailable, the database tests skip, so a green run alone does not verify ingestion and retrieval. `npm run e2e` in `web/` exercises the browser workflow against a mocked API, not against live providers.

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

The local cross-encoder needs PyTorch (~1 GB image, ~1 GB RAM), more than most free tiers allow. It's an optional extra (`pip install -e ".[rerank]"`). Without it the API logs a warning and serves `hybrid`. The default, `RERANKER=jina`, runs no local model; `cohere` and `none` also work. If a re-ranking API is rate-limited or down, the question is answered from the hybrid ranking. The eval ablations quantify what each choice costs.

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
Golden set: **52 questions** (42 answerable incl. cross-document comparisons, 10 unanswerable) over 4 public policy wordings (104 pages). Embeddings `jina-embeddings-v5-text-small`, top-k 6.

**Retrieval mode** (800-token chunks)

| Mode | Hit@6 | Recall@6 | MRR | Multi-doc recall | Correctness | Faithfulness | Citation acc. | Refusal acc. | False refusals | p50 / p95 latency | $/query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Vector only | 88.1% | 85.7% | 0.429 | 50.0% | — | — | — | — | — | 0.7 s / 0.8 s (retrieval only) | — |
| Hybrid (vector + full-text, RRF) | 78.6% | 77.4% | 0.489 | 87.5% | — | — | — | — | — | 0.0 s / 0.0 s (retrieval only) | — |
| Hybrid + re-rank | 88.1% | 88.1% | 0.521 | 75.0% | — | — | — | — | — | 1.3 s / 1.5 s (retrieval only) | — |

**Chunk size** (hybrid + re-rank, 120-token overlap, retrieval only)

| Chunk tokens | Hit@6 | Recall@6 | MRR | Multi-doc recall |
|---|---|---|---|---|
| 500 | 88.1% | 86.9% | 0.543 | 87.5% |
| 800 | 88.1% | 88.1% | 0.521 | 75.0% |
| 1200 | 90.5% | 89.3% | 0.527 | 87.5% |

**Embedding model** (retrieval only, 800-token chunks)

| Embedding | Mode | Re-ranker | Hit@6 | Recall@6 | MRR |
|---|---|---|---|---|---|
| `jina-embeddings-v5-text-small` | Vector only | — | 88.1% | 85.7% | 0.429 |
| `jina-embeddings-v5-text-small` | Hybrid (vector + full-text, RRF) | — | 78.6% | 77.4% | 0.489 |
| `jina-embeddings-v5-text-small` | Hybrid + re-rank | jina-reranker-v3.5 | 88.1% | 88.1% | 0.521 |
| `BAAI/bge-base-en-v1.5` | Vector only | — | 66.7% | 63.1% | 0.302 |
| `BAAI/bge-base-en-v1.5` | Hybrid (vector + full-text, RRF) | — | 61.9% | 60.7% | 0.343 |
| `BAAI/bge-base-en-v1.5` | Hybrid + re-rank | BAAI/bge-reranker-base | 78.6% | 76.2% | 0.421 |
| `gemini-embedding-001` | Vector only | — | 88.1% | 84.5% | 0.507 |
| `gemini-embedding-001` | Hybrid (vector + full-text, RRF) | — | 83.3% | 82.1% | 0.429 |
| `gemini-embedding-001` | Hybrid + re-rank | BAAI/bge-reranker-base | 90.5% | 88.1% | 0.464 |
<!-- EVAL:END -->

### What the numbers say

- **Embeddings matter most.** With vector search alone, Jina's and Gemini's API embeddings both reach 88.1% Hit@6, against 66.7% for the local `bge-base-en-v1.5`.
- **Re-ranking improves ordering more than coverage.** With Jina, hybrid + re-rank ties vector search on Hit@6 (88.1%) but ranks the right page higher (MRR 0.521 vs 0.429) and finds more of the pages that cross-document comparisons need (75.0% vs 50.0%, on only 4 questions).
- **Hybrid search without re-ranking lowers Hit@6** (78.6%), because keyword search over-rewards boilerplate repeated across policies. It is the fallback when the re-ranker is rate-limited.
- **Chunk size barely matters** between 500 and 1,200 tokens: the 2.4-point gap in Hit@6 is one question out of 42.
- **Similarity alone can't detect unanswerable questions.** With Jina, some score higher (up to 0.71) than answerable ones (from 0.53), so the 0.45 threshold only catches off-topic questions and refusals depend on the LLM and the citation check.
- **Answer quality with Jina embeddings is not measured yet** (the "—" columns; the DeepSeek account is out of credit). The earlier run with Gemini embeddings and a local re-ranker reached 82.1% correctness and 98.8% faithfulness (`eval/results/gemini-embedding-001/`).

**Caveats:** one golden set of 52 questions written by the author over 4 documents; the judge is the same model as the generator (self-preference bias likely inflates faithfulness); latency was measured from a laptop against public APIs, and the hybrid and re-rank rows exclude the question's embedding call (about 0.7 s) because it was cached by the vector run. Reproduce with `eval/download.sh && eval/ablate.sh && python -m eval.report --write`.
