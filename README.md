# PolicyLens

Ask plain-English questions about insurance policy PDFs and get answers grounded **only** in your documents, with page-level citations, and a refusal when the answer isn't there.

> 🚧 Work in progress. Milestone 1: scaffold, Postgres + pgvector, health check, CI.

## Local setup

```bash
cp .env.example .env
docker compose up -d db          # or: podman compose up -d db
cd api && python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
uvicorn app.main:app --reload    # http://localhost:8000/healthz, /docs
pytest
```

## Repo layout

`api/` FastAPI backend · `web/` Next.js frontend · `eval/` evaluation harness · `infra/` Docker & deploy configs · `docs/` design notes

License: MIT
