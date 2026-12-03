"""Evaluate retrieval and generation on eval/golden.jsonl.

Examples (from repo root, with api/.venv active and Postgres up):
    python -m eval.run                                  # default config, full eval
    python -m eval.run --mode vector --retrieval-only   # cheap retrieval ablation
    python -m eval.run --chunk-tokens 500 --limit 10    # smoke subset
    python -m eval.run --ci --min-hit 0.8 --min-faith 0.85  # CI gate (exit 1 below)

Each chunk size is ingested under its own eval user so sizes coexist in one DB.
"""

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import pymupdf
from sqlalchemy import select

from app.config import Settings, get_settings
from app.db import SessionLocal
from app.ingest.pipeline import ingest_document
from app.models import DocStatus, Document
from app.providers.embeddings import RateLimiter, estimate_tokens, get_embedder
from app.providers.llm import get_llm
from app.providers.rerank import Reranker, get_reranker
from app.rag.answer import answer_question
from app.rag.citations import quote_in_text
from app.rag.retrieve import Retrieved
from app.rag.search import retrieve
from eval.judge import judge_correctness, judge_faithfulness

ROOT = Path(__file__).parent
DATA = ROOT / "data"


def load_golden(path: Path, limit: int | None, ids: list[str] | None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if ids:
        rows = [r for r in rows if r["id"] in ids]
    return rows[:limit] if limit else rows


async def ensure_ingested(settings: Settings, user: str) -> dict[str, str]:
    """Ingest every corpus PDF for `user` (idempotent). Returns doc_id -> filename."""
    embedder = get_embedder(settings)
    out: dict[str, str] = {}
    for pdf in sorted(DATA.glob("*.pdf")):
        data = pdf.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        async with SessionLocal() as s:
            doc = await s.scalar(
                select(Document).where(Document.user_id == user, Document.sha256 == digest)
            )
            if doc is None:
                doc = Document(
                    user_id=user, filename=pdf.name, sha256=digest, storage_path=str(pdf)
                )
                s.add(doc)
                await s.commit()
            doc_id, status = doc.id, doc.status
        if status != DocStatus.ready:
            print(f"  ingesting {pdf.name} (chunk_tokens={settings.chunk_tokens}) ...", flush=True)
            await ingest_document(doc_id, SessionLocal, embedder, settings)
            async with SessionLocal() as s:
                d = await s.get(Document, doc_id)
                assert d and d.status == DocStatus.ready, f"ingest failed: {d and d.error}"
        out[str(doc_id)] = pdf.name
    return out


def _hit(r: Retrieved, alt: dict[str, Any], names: dict[str, str]) -> bool:
    return names.get(str(r.document_id)) == alt["doc"] and r.page_start <= alt["page"] <= r.page_end


def retrieval_metrics(
    chunks: list[Retrieved], gold: list[list[dict[str, Any]]], names: dict[str, str]
) -> dict[str, float]:
    """Hit@k: any gold group found. Recall@k: share of gold groups found. MRR: 1/first rank."""
    found = [any(_hit(r, alt, names) for r in chunks for alt in group) for group in gold]
    first = next(
        (i for i, r in enumerate(chunks, 1) if any(_hit(r, a, names) for g in gold for a in g)),
        None,
    )
    return {
        "hit": float(any(found)),
        "recall": sum(found) / len(found),
        "mrr": 1.0 / first if first else 0.0,
    }


_page_cache: dict[tuple[str, int], str] = {}


def page_text(filename: str, page: int) -> str:
    key = (filename, page)
    if key not in _page_cache:
        with pymupdf.open(DATA / filename) as d:
            _page_cache[key] = d[page - 1].get_text() if 0 < page <= d.page_count else ""
    return _page_cache[key]


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


class PacedReranker:
    """Paces a re-ranking API under its token quota; latency excludes `waited`."""

    def __init__(self, inner: Reranker, tokens_per_minute: int = 80000) -> None:
        self.name, self._inner = inner.name, inner
        self._tokens = RateLimiter(tokens_per_minute)
        self.waited = 0.0

    async def score(self, query: str, passages: list[str]) -> list[float]:
        start = time.perf_counter()
        cost = sum(estimate_tokens(query) + estimate_tokens(p) for p in passages)
        for attempt in range(6):
            await self._tokens.acquire(cost)
            sent = time.perf_counter()
            try:
                scores = await self._inner.score(query, passages)
            except httpx.HTTPStatusError as e:
                if e.response.status_code != 429 or attempt == 5:
                    raise
                await asyncio.sleep(30)
            else:
                self.waited += sent - start
                return scores
        raise AssertionError("unreachable")


async def run(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {"chunk_tokens": args.chunk_tokens, "retrieval_mode": args.mode}
    if args.chunk_overlap is not None:
        overrides["chunk_overlap_tokens"] = args.chunk_overlap
    if args.min_score is not None:
        overrides["min_retrieval_score"] = args.min_score
    settings = get_settings().model_copy(update=overrides)
    # One eval user per (embedding model, chunking) so configurations never mix vectors.
    model_slug = settings.embedding_model.split("/")[-1]
    user = f"eval-{model_slug}-c{settings.chunk_tokens}-o{settings.chunk_overlap_tokens}"
    names = await ensure_ingested(settings, user)

    golden = load_golden(ROOT / "golden.jsonl", args.limit, args.ids)
    embedder, llm = get_embedder(settings), get_llm(settings)
    reranker = get_reranker(settings) if args.mode == "hybrid_rerank" else None
    if args.mode == "hybrid_rerank" and reranker is None:
        sys.exit("hybrid_rerank requested but no re-ranker is available")
    if reranker and settings.reranker in ("jina", "cohere"):
        reranker = PacedReranker(reranker)
    prices = json.loads((ROOT / "prices.json").read_text()).get(settings.llm_model)

    records: list[dict[str, Any]] = []
    for q in golden:
        rec: dict[str, Any] = {"id": q["id"], "type": q["type"], "question": q["question"]}
        async with SessionLocal() as s:
            waited = getattr(reranker, "waited", 0.0)
            t0 = time.perf_counter()
            if args.retrieval_only:
                chunks = await retrieve(
                    session=s,
                    embedder=embedder,
                    reranker=reranker,
                    settings=settings,
                    user_id=user,
                    query=q["question"],
                    mode=args.mode,
                )
            else:
                res = await answer_question(
                    session=s,
                    llm=llm,
                    embedder=embedder,
                    reranker=reranker,
                    settings=settings,
                    user_id=user,
                    question=q["question"],
                    mode=args.mode,
                )
                chunks = res.sources
                rec.update(
                    answer=res.answer,
                    answerable=res.answerable,
                    refusal_reason=res.refusal_reason,
                    citations=[
                        asdict(c) | {"document_id": str(c.document_id)} for c in res.citations
                    ],
                    input_tokens=res.input_tokens,
                    output_tokens=res.output_tokens,
                )
            waited = getattr(reranker, "waited", 0.0) - waited
            rec["latency_s"] = time.perf_counter() - t0 - waited
        if reranker and any(c.rerank_score is None for c in chunks):
            sys.exit(f"{q['id']}: re-ranker failed, refusing to report hybrid as hybrid_rerank")
        rec["best_vector_score"] = max((c.vector_score or 0.0 for c in chunks), default=0.0)
        rec["retrieved"] = [
            {
                "doc": names.get(str(c.document_id)),
                "pages": [c.page_start, c.page_end],
                "score": round(c.score, 4),
            }
            for c in chunks
        ]
        if q["gold"]:
            rec.update(retrieval_metrics(chunks, q["gold"], names))
        if not args.retrieval_only:
            # Citation accuracy: is the quote really on the page we point the user to?
            rec["citations_ok"] = [
                quote_in_text(c["quote"], page_text(c["filename"], c["page"]))
                for c in rec["citations"]
            ]
            # The judge sees the full chunks the answer cited (all retrieved if none cited).
            cited = sorted({c["n"] for c in rec["citations"]})
            pool = [chunks[n - 1] for n in cited] if cited else chunks
            rec["judge_sources"] = [
                (names.get(str(c.document_id), c.filename), c.text) for c in pool
            ]
        records.append(rec)
        status = "" if args.retrieval_only else (" ANS" if rec["answerable"] else " REF")
        print(
            f"  {q['id']} {rec.get('hit', '-')!s:>4} {rec['latency_s']:5.1f}s{status}", flush=True
        )

    if not args.retrieval_only:
        # Judges run after answering so they don't distort latency.
        sem = asyncio.Semaphore(6)
        gold_by_id = {g["id"]: g for g in golden}

        async def judge(rec: dict[str, Any]) -> None:
            g = gold_by_id[rec["id"]]
            async with sem:
                if g["type"] != "unanswerable" and rec["answerable"]:
                    c = await judge_correctness(llm, g["question"], g["answer"], rec["answer"])
                    f = await judge_faithfulness(llm, rec["answer"], rec["judge_sources"])
                    rec.update(
                        correctness=c.score,
                        correctness_reason=c.reason,
                        faithfulness=f.ratio,
                        unsupported=f.unsupported_claims,
                    )
                elif g["type"] != "unanswerable":
                    rec.update(correctness=0.0, correctness_reason="refused an answerable question")

        await asyncio.gather(*(judge(r) for r in records))

    return summarise(records, settings, args, prices)


def reranker_name(settings: Settings) -> str:
    models = {
        "jina": settings.jina_rerank_model,
        "cohere": settings.cohere_rerank_model,
        "cross_encoder": settings.reranker_model,
    }
    return models.get(settings.reranker, settings.reranker)


def summarise(
    records: list[dict[str, Any]],
    settings: Settings,
    args: argparse.Namespace,
    prices: dict[str, float] | None,
) -> dict[str, Any]:
    ans = [r for r in records if r["type"] != "unanswerable"]
    una = [r for r in records if r["type"] == "unanswerable"]
    k = settings.top_k
    summary: dict[str, Any] = {
        "config": {
            "mode": args.mode,
            "chunk_tokens": settings.chunk_tokens,
            "chunk_overlap": settings.chunk_overlap_tokens,
            "top_k": k,
            "llm": None if args.retrieval_only else settings.llm_model,
            "embedding": settings.embedding_model,
            "reranker": reranker_name(settings) if args.mode == "hybrid_rerank" else None,
            "min_retrieval_score": settings.min_retrieval_score,
            "n_questions": len(records),
            "n_answerable": len(ans),
            "n_unanswerable": len(una),
        },
        "retrieval": {
            f"hit@{k}": mean([r["hit"] for r in ans]),
            f"recall@{k}": mean([r["recall"] for r in ans]),
            "mrr": mean([r["mrr"] for r in ans]),
            "multi_hop_recall": mean([r["recall"] for r in ans if r["type"] == "comparison"]),
        },
        "latency_s": {
            "p50": pct([r["latency_s"] for r in records], 0.5),
            "p95": pct([r["latency_s"] for r in records], 0.95),
        },
        "vector_score": {
            "answerable_min": min((r["best_vector_score"] for r in ans), default=0),
            "answerable_p10": pct([r["best_vector_score"] for r in ans], 0.1),
            "unanswerable_max": max((r["best_vector_score"] for r in una), default=0),
            "unanswerable_p90": pct([r["best_vector_score"] for r in una], 0.9),
        },
    }
    if not args.retrieval_only:
        cits = [ok for r in records for ok in r["citations_ok"]]
        tin = sum(r["input_tokens"] for r in records)
        tout = sum(r["output_tokens"] for r in records)
        cost = (tin * prices["input"] + tout * prices["output"]) / 1e6 if prices else None
        answered = [r for r in ans if r["answerable"]]
        summary["generation"] = {
            "correctness": mean([r["correctness"] for r in ans]),
            "faithfulness": mean([r["faithfulness"] for r in answered]),
            "citation_accuracy": mean([float(x) for x in cits]),
            "n_citations": len(cits),
            "refusal_accuracy": mean([float(not r["answerable"]) for r in una]),
            "false_refusal_rate": mean([float(not r["answerable"]) for r in ans]),
        }
        summary["cost"] = {
            "input_tokens": tin,
            "output_tokens": tout,
            "usd_total": cost,
            "usd_per_query": cost / len(records) if cost is not None else None,
        }
    summary["records"] = records
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--mode", default="hybrid_rerank", choices=["vector", "hybrid", "hybrid_rerank"])
    p.add_argument("--chunk-tokens", type=int, default=800)
    p.add_argument("--chunk-overlap", type=int, default=None)
    p.add_argument("--min-score", type=float, default=None)
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--ids", nargs="*")
    p.add_argument("--out", type=Path)
    p.add_argument("--ci", action="store_true", help="exit 1 if below thresholds")
    p.add_argument("--min-hit", type=float, default=0.8)
    p.add_argument("--min-faith", type=float, default=0.85)
    args = p.parse_args()

    summary = asyncio.run(run(args))
    out = args.out or ROOT / "results" / (
        f"{args.mode}_c{args.chunk_tokens}{'_retrieval' if args.retrieval_only else ''}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=str))
    view = {k: v for k, v in summary.items() if k != "records"}
    print(json.dumps(view, indent=2))
    print(f"wrote {out}")

    if args.ci:
        k = summary["config"]["top_k"]
        hit = summary["retrieval"][f"hit@{k}"]
        faith = summary.get("generation", {}).get("faithfulness", 1.0)
        if hit < args.min_hit or faith < args.min_faith:
            print(
                f"EVAL GATE FAILED: hit@{k}={hit:.2f} (min {args.min_hit}), "
                f"faithfulness={faith:.2f} (min {args.min_faith})"
            )
            sys.exit(1)
        print("eval gate passed")


if __name__ == "__main__":
    main()
