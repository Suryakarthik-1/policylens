"""Render the README eval tables from eval/results/*.json (never hand-typed numbers).

python -m eval.report            # prints markdown
python -m eval.report --write    # replaces the block between EVAL markers in README.md
"""

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent
RES = ROOT / "results"
README = ROOT.parent / "README.md"
START, END = "<!-- EVAL:START -->", "<!-- EVAL:END -->"
MODES = [
    ("vector", "Vector only"),
    ("hybrid", "Hybrid (vector + full-text, RRF)"),
    ("hybrid_rerank", "Hybrid + re-rank"),
]


def load(name: str) -> dict[str, Any] | None:
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render() -> str:
    out: list[str] = []
    runs = [load(f.stem) for f in sorted(RES.glob("*.json"))]
    embeddings = {d["config"]["embedding"] for d in runs if d}
    assert len(embeddings) <= 1, f"results mix embedding models: {embeddings}"
    gen = next((d for d in runs if d and d["config"]["llm"]), None)
    any_run = gen or next((d for d in runs if d), None)
    if any_run:
        c = any_run["config"]
        llm = f"generator `{c['llm']}`, " if c["llm"] else ""
        out.append(
            f"Golden set: **{c['n_questions']} questions** ({c['n_answerable']} answerable incl. "
            f"cross-document comparisons, {c['n_unanswerable']} unanswerable) over 4 public policy "
            f"wordings (104 pages). Embeddings `{c['embedding']}`, {llm}"
            f"top-k {c['top_k']}."
            + (" Judge: same LLM, temperature 0, fixed rubric.\n" if c["llm"] else "\n")
        )
    out.append("**Retrieval mode** (800-token chunks)\n")
    out.append(
        "| Mode | Hit@6 | Recall@6 | MRR | Multi-doc recall | Correctness | Faithfulness "
        "| Citation acc. | Refusal acc. | False refusals | p50 / p95 latency | $/query |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, label in MODES:
        d = load(f"{key}_c800")
        ret = load(f"{key}_c800_retrieval")
        if d is None and ret is None:
            continue
        if d is None:
            # Retrieval measured, generation not (yet) re-run for this embedding model.
            assert ret is not None
            r, lat = ret["retrieval"], ret["latency_s"]
            out.append(
                f"| {label} | {pct(r['hit@6'])} | {pct(r['recall@6'])} | {r['mrr']:.3f} | "
                f"{pct(r['multi_hop_recall'])} | — | — | — | — | — | "
                f"{lat['p50']:.1f} s / {lat['p95']:.1f} s (retrieval only) | — |"
            )
            continue
        r, g, lat, cost = d["retrieval"], d["generation"], d["latency_s"], d["cost"]
        out.append(
            f"| {label} | {pct(r['hit@6'])} | {pct(r['recall@6'])} | {r['mrr']:.3f} | "
            f"{pct(r['multi_hop_recall'])} | {pct(g['correctness'])} | {pct(g['faithfulness'])} | "
            f"{pct(g['citation_accuracy'])} | {pct(g['refusal_accuracy'])} | "
            f"{pct(g['false_refusal_rate'])} | {lat['p50']:.1f} s / {lat['p95']:.1f} s | "
            f"${cost['usd_per_query']:.4f} |"
        )
    out.append("\n**Chunk size** (hybrid + re-rank, 120-token overlap, retrieval only)\n")
    out.append("| Chunk tokens | Hit@6 | Recall@6 | MRR | Multi-doc recall |")
    out.append("|---|---|---|---|---|")
    for size in (500, 800, 1200):
        d = load(f"hybrid_rerank_c{size}_retrieval")
        if d:
            r = d["retrieval"]
            out.append(
                f"| {size} | {pct(r['hit@6'])} | {pct(r['recall@6'])} | {r['mrr']:.3f} | "
                f"{pct(r['multi_hop_recall'])} |"
            )
    # Archived runs live in results/<embedding model>/; the current model's are in results/.
    folders = [RES, *sorted(d for d in RES.iterdir() if d.is_dir())]
    if len(folders) > 1:
        out.append("\n**Embedding model** (retrieval only, 800-token chunks)\n")
        out.append("| Embedding | Mode | Re-ranker | Hit@6 | Recall@6 | MRR |")
        out.append("|---|---|---|---|---|---|")
        for folder in folders:
            for key, mode in MODES:
                p = folder / f"{key}_c800_retrieval.json"
                if p.exists():
                    d = json.loads(p.read_text())
                    r, cfg = d["retrieval"], d["config"]
                    out.append(
                        f"| `{cfg['embedding']}` | {mode} | {cfg['reranker'] or '—'} | "
                        f"{pct(r['hit@6'])} | {pct(r['recall@6'])} | {r['mrr']:.3f} |"
                    )
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    md = render()
    if not ap.parse_args().write:
        print(md)
        return
    text = README.read_text()
    block = f"{START}\n{md}\n{END}"
    if START in text:
        text = text[: text.index(START)] + block + text[text.index(END) + len(END) :]
    else:
        text += f"\n## Evaluation results\n\n{block}\n"
    README.write_text(text)
    print("README updated")


if __name__ == "__main__":
    main()
