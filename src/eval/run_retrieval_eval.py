"""Retrieval ablation: compare chunker x embedder x reranker combos on recall@k."""

import json
import time
from pathlib import Path

from tqdm import tqdm

from src.eval.questions import QUESTIONS
from src.retrieve import Retriever


DOCS_DIR = Path("docs")
DOCS_DIR.mkdir(exist_ok=True)

RETRIEVAL_QS = [
    q for q in QUESTIONS
    if q["category"] in {"factual", "multi_hop"} and q.get("expected_source_hint")
]


def hit_expected(hits, hint: str) -> bool:
    hint = hint.lower()
    return any(hint in h.source_url.lower() for h in hits)


def rank_of_expected(hits, hint: str) -> int | None:
    hint = hint.lower()
    for i, h in enumerate(hits, 1):
        if hint in h.source_url.lower():
            return i
    return None


def eval_config(tag: str, use_reranker: bool, mode: str = "hybrid") -> dict:
    r = Retriever(index_tag=tag, use_reranker=use_reranker)
    rows = []
    t_start = time.time()
    for q in RETRIEVAL_QS:
        t0 = time.time()
        hits = r.search(q["q"], k=10, mode=mode)
        latency = time.time() - t0
        rank = rank_of_expected(hits, q["expected_source_hint"])
        rows.append({
            "q": q["q"],
            "hint": q["expected_source_hint"],
            "rank": rank,
            "latency": latency,
        })
    total_time = time.time() - t_start
    n = len(rows)
    r1 = sum(1 for r in rows if r["rank"] == 1) / n
    r3 = sum(1 for r in rows if r["rank"] is not None and r["rank"] <= 3) / n
    r5 = sum(1 for r in rows if r["rank"] is not None and r["rank"] <= 5) / n
    r10 = sum(1 for r in rows if r["rank"] is not None) / n
    avg_lat = sum(r["latency"] for r in rows) / n
    mrr = sum(1 / r["rank"] if r["rank"] else 0 for r in rows) / n
    return {
        "tag": tag,
        "use_reranker": use_reranker,
        "mode": mode,
        "R@1": r1,
        "R@3": r3,
        "R@5": r5,
        "R@10": r10,
        "MRR": mrr,
        "avg_latency_s": avg_lat,
        "total_time_s": total_time,
        "rows": rows,
    }


def main():
    print(f"retrieval eval over {len(RETRIEVAL_QS)} questions")

    configs = []
    for tag in ["paragraph_bge", "paragraph_openai", "fixed_bge", "fixed_openai"]:
        for use_reranker in [False, True]:
            configs.append((tag, use_reranker, "hybrid"))
    # also compare retrieval modes on best index
    configs.append(("paragraph_bge", True, "dense"))
    configs.append(("paragraph_bge", True, "bm25"))

    results = []
    for tag, use_rr, mode in tqdm(configs, desc="configs"):
        r = eval_config(tag, use_rr, mode)
        label = f"{tag} | reranker={use_rr} | mode={mode}"
        print(f"  {label:<50}  R@1={r['R@1']:.2f}  R@5={r['R@5']:.2f}  MRR={r['MRR']:.3f}  lat={r['avg_latency_s']:.2f}s")
        results.append(r)

    (DOCS_DIR / "retrieval_eval_raw.json").write_text(json.dumps(results, indent=2))

    lines = [
        "# Retrieval Ablation",
        "",
        f"Evaluated on {len(RETRIEVAL_QS)} questions with known expected source URLs. "
        f"A retrieval is judged correct if a chunk from the expected source appears in the top-k.",
        "",
        "## Results",
        "",
        "| Chunker | Embedder | Mode | Reranker | R@1 | R@3 | R@5 | R@10 | MRR | Latency (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        chunker, embedder = r["tag"].split("_")
        lines.append(
            f"| {chunker} | {embedder} | {r['mode']} | {r['use_reranker']} | "
            f"{r['R@1']:.2f} | {r['R@3']:.2f} | {r['R@5']:.2f} | {r['R@10']:.2f} | "
            f"{r['MRR']:.3f} | {r['avg_latency_s']:.2f} |"
        )

    lines.append("")
    lines.append("## Takeaways")
    lines.append("")
    best = max(results, key=lambda r: (r["MRR"], r["R@5"]))
    chunker, embedder = best["tag"].split("_")
    lines.append(
        f"- **Best config:** `{chunker}` chunking + `{embedder}` embeddings + "
        f"{'reranker' if best['use_reranker'] else 'no reranker'} in `{best['mode']}` mode. "
        f"MRR = {best['MRR']:.3f}, R@5 = {best['R@5']:.2f}."
    )
    no_rr = [r for r in results if not r["use_reranker"] and r["mode"] == "hybrid"]
    with_rr = [r for r in results if r["use_reranker"] and r["mode"] == "hybrid"]
    avg_no_rr = sum(r["MRR"] for r in no_rr) / len(no_rr)
    avg_with_rr = sum(r["MRR"] for r in with_rr) / len(with_rr)
    lines.append(
        f"- **Reranker impact:** MRR improves from {avg_no_rr:.3f} (no reranker) to "
        f"{avg_with_rr:.3f} (with reranker), averaged across the four chunker×embedder combos."
    )
    dense_only = [r for r in results if r["mode"] == "dense"][0]
    bm25_only = [r for r in results if r["mode"] == "bm25"][0]
    hybrid = [r for r in results if r["mode"] == "hybrid" and r["tag"] == "paragraph_bge" and r["use_reranker"]][0]
    lines.append(
        f"- **Retrieval mode:** on `paragraph_bge + reranker`, dense-only MRR = {dense_only['MRR']:.3f}, "
        f"BM25-only = {bm25_only['MRR']:.3f}, hybrid (dense+BM25+RRF) = {hybrid['MRR']:.3f}."
    )

    (DOCS_DIR / "retrieval_eval.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {DOCS_DIR / 'retrieval_eval.md'}")


if __name__ == "__main__":
    main()
