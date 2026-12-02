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
    ("hybrid_rerank", "Hybrid + cross-encoder re-rank"),
]


def load(name: str) -> dict[str, Any] | None:
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render() -> str:
    out: list[str] = []
    any_run = load("hybrid_rerank_c800") or load("vector_c800")
    if any_run:
        c = any_run["config"]
        out.append(
            f"Golden set: **{c['n_questions']} questions** ({c['n_answerable']} answerable incl. "
            f"cross-document comparisons, {c['n_unanswerable']} unanswerable) over 4 public policy "
            f"wordings (104 pages). Embeddings `{c['embedding']}`, generator `{c['llm']}`, "
            f"top-k {c['top_k']}. Judge: same LLM, temperature 0, fixed rubric.\n"
        )
    out.append("**Retrieval mode** (800-token chunks)\n")
    out.append(
        "| Mode | Hit@6 | Recall@6 | MRR | Multi-doc recall | Correctness | Faithfulness "
        "| Citation acc. | Refusal acc. | False refusals | p50 / p95 latency | $/query |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, label in MODES:
        d = load(f"{key}_c800")
        if not d:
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
