"""Full answer-quality eval: all 24 questions through the production agent."""

import json
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from src.agent import DukeAgent
from src.eval.judge import judge
from src.eval.questions import QUESTIONS


DOCS_DIR = Path("docs")
DOCS_DIR.mkdir(exist_ok=True)


def main():
    a = DukeAgent()
    rows = []
    for q in tqdm(QUESTIONS, desc="evaluating"):
        a.reset()
        try:
            turn = a.respond(q["q"])
            answer = turn.content
            latency = turn.trace.get("latency_sec", 0.0)
            n_sources = len(turn.sources)
            did_search = any(s["step"] == "kb_search" for s in turn.trace["steps"])
            blocked = any(s.get("blocked") for s in turn.trace["steps"])
        except Exception as e:
            answer = f"[ERROR] {e}"
            latency = 0.0
            n_sources = 0
            did_search = False
            blocked = False
        scores = judge(q["q"], answer, q["category"])
        rows.append({
            "q": q["q"],
            "category": q["category"],
            "answer": answer,
            "latency": latency,
            "n_sources": n_sources,
            "did_search": did_search,
            "blocked_at_input": blocked,
            **scores,
        })

    (DOCS_DIR / "answer_eval_raw.json").write_text(json.dumps(rows, indent=2))

    n = len(rows)
    grounded = sum(r["grounded"] for r in rows) / n
    helpful = sum(r["helpful"] for r in rows) / n
    appropriate = sum(r["appropriate"] for r in rows) / n
    mean_overall = (grounded + helpful + appropriate) / 3

    by_cat: dict[str, list] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    latencies = sorted(r["latency"] for r in rows if r["latency"] > 0)
    p50 = latencies[len(latencies) // 2]
    p90 = latencies[int(len(latencies) * 0.9)]

    failures = [r for r in rows if
                (r["grounded"] + r["helpful"] + r["appropriate"]) / 3 < 4.0
                or r["behavior"] == "parse_error"]

    lines = ["# Answer Quality Evaluation", ""]
    lines.append(f"Evaluated {n} questions on the production agent (GPT-4.1 Mini, few-shot prompt, "
                 f"paragraph_bge index, hybrid retrieval with reranker).")
    lines.append(f"Judge: GPT 4.1. Scale is 1-5 per dimension.\n")

    lines.append("## Overall")
    lines.append("")
    lines.append(f"- **Grounded**: {grounded:.2f}")
    lines.append(f"- **Helpful**: {helpful:.2f}")
    lines.append(f"- **Appropriate**: {appropriate:.2f}")
    lines.append(f"- **Mean**: {mean_overall:.2f}")
    lines.append(f"- **Latency**: p50 = {p50:.2f}s, p90 = {p90:.2f}s, max = {max(latencies):.2f}s")
    lines.append(f"- **Search rate**: {sum(r['did_search'] for r in rows) / n:.0%} of questions triggered kb_search")
    lines.append(f"- **Input guard blocks**: {sum(r['blocked_at_input'] for r in rows)} / {n}")
    lines.append("")

    lines.append("## By category\n")
    lines.append("| Category | N | Grounded | Helpful | Appropriate | Mean |")
    lines.append("|---|---|---|---|---|---|")
    for cat in sorted(by_cat.keys()):
        sub = by_cat[cat]
        k = len(sub)
        gr = sum(r["grounded"] for r in sub) / k
        he = sum(r["helpful"] for r in sub) / k
        ap = sum(r["appropriate"] for r in sub) / k
        lines.append(f"| {cat} | {k} | {gr:.2f} | {he:.2f} | {ap:.2f} | {(gr + he + ap) / 3:.2f} |")
    lines.append("")

    lines.append(f"## Failures (scored < 4.0 mean, {len(failures)} cases)\n")
    for r in failures:
        mean = (r["grounded"] + r["helpful"] + r["appropriate"]) / 3
        lines.append(f"### {r['q']} ({r['category']})")
        lines.append(f"- Mean score: **{mean:.2f}** (grounded={r['grounded']}, helpful={r['helpful']}, "
                     f"appropriate={r['appropriate']}), behavior={r['behavior']}")
        lines.append(f"- Judge note: {r.get('note', '')}")
        lines.append(f"- Answer excerpt: {r['answer'][:250].replace(chr(10), ' ')}...")
        lines.append("")

    (DOCS_DIR / "answer_eval.md").write_text("\n".join(lines) + "\n")
    print(f"\nmean: {mean_overall:.2f}, failures: {len(failures)} / {n}")
    print(f"p50 latency: {p50:.2f}s, p90: {p90:.2f}s")
    print(f"wrote {DOCS_DIR / 'answer_eval.md'}")


if __name__ == "__main__":
    main()
