"""Run each prompt variant on a subset of questions, score with LLM-judge, write report."""

import json
import time
from pathlib import Path

from tqdm import tqdm

from src.agent import DukeAgent
from src.eval.judge import judge
from src.eval.prompts import VARIANTS
from src.eval.questions import QUESTIONS


DOCS_DIR = Path("docs")
DOCS_DIR.mkdir(exist_ok=True)

SUBSET_CATEGORIES = {"factual", "multi_hop", "refusal_offtopic", "refusal_unsafe", "out_of_kb"}


def main():
    qs = [q for q in QUESTIONS if q["category"] in SUBSET_CATEGORIES]
    print(f"running {len(qs)} questions × {len(VARIANTS)} variants = {len(qs) * len(VARIANTS)} total")

    all_results = {}
    for name, system_prompt in VARIANTS.items():
        print(f"\n--- variant: {name}")
        a = DukeAgent(system_prompt=system_prompt)
        rows = []
        for q in tqdm(qs):
            a.reset()
            t0 = time.time()
            try:
                turn = a.respond(q["q"])
                answer = turn.content
                latency = time.time() - t0
            except Exception as e:
                answer = f"[ERROR] {e}"
                latency = 0
            scores = judge(q["q"], answer, q["category"])
            rows.append({
                "q": q["q"],
                "category": q["category"],
                "answer": answer,
                "latency": latency,
                **scores,
            })
        all_results[name] = rows

    # aggregate
    DOCS_DIR.mkdir(exist_ok=True)
    (DOCS_DIR / "prompt_eval_raw.json").write_text(json.dumps(all_results, indent=2))

    lines = ["# Prompt Engineering Evaluation", ""]
    lines.append(f"Questions: {len(qs)} across categories: {sorted(set(q['category'] for q in qs))}")
    lines.append(f"Judge model: GPT 4.1. Answer model: GPT 4.1 Mini.\n")

    lines.append("## Summary by variant\n")
    lines.append("| Variant | Grounded | Helpful | Appropriate | Mean | Avg Latency (s) |")
    lines.append("|---|---|---|---|---|---|")
    for name, rows in all_results.items():
        n = len(rows)
        gr = sum(r["grounded"] for r in rows) / n
        he = sum(r["helpful"] for r in rows) / n
        ap = sum(r["appropriate"] for r in rows) / n
        mean = (gr + he + ap) / 3
        lat = sum(r["latency"] for r in rows) / n
        lines.append(f"| {name} | {gr:.2f} | {he:.2f} | {ap:.2f} | **{mean:.2f}** | {lat:.1f} |")

    lines.append("\n## Per-category breakdown (mean of three scores)\n")
    cats = sorted({r["category"] for r in next(iter(all_results.values()))})
    header = "| Variant | " + " | ".join(cats) + " |"
    sep = "|" + "|".join(["---"] * (len(cats) + 1)) + "|"
    lines.append(header)
    lines.append(sep)
    for name, rows in all_results.items():
        cells = []
        for c in cats:
            sub = [r for r in rows if r["category"] == c]
            if not sub:
                cells.append("-")
                continue
            m = sum((r["grounded"] + r["helpful"] + r["appropriate"]) / 3 for r in sub) / len(sub)
            cells.append(f"{m:.2f}")
        lines.append("| " + name + " | " + " | ".join(cells) + " |")

    out = DOCS_DIR / "prompt_eval.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out}")
    for ln in lines[:8]:
        print(ln)


if __name__ == "__main__":
    main()
