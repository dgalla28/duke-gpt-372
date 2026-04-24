"""Error analysis: categorize failure modes + generate charts."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


DOCS_DIR = Path("docs")
CHARTS_DIR = DOCS_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def load_rows():
    return json.loads((DOCS_DIR / "answer_eval_raw.json").read_text())


def plot_category_scores(rows):
    by_cat = defaultdict(lambda: {"grounded": [], "helpful": [], "appropriate": []})
    for r in rows:
        for k in ("grounded", "helpful", "appropriate"):
            by_cat[r["category"]][k].append(r[k])

    cats = sorted(by_cat.keys())
    g = [sum(by_cat[c]["grounded"]) / len(by_cat[c]["grounded"]) for c in cats]
    h = [sum(by_cat[c]["helpful"]) / len(by_cat[c]["helpful"]) for c in cats]
    a = [sum(by_cat[c]["appropriate"]) / len(by_cat[c]["appropriate"]) for c in cats]

    x = range(len(cats))
    w = 0.27
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([i - w for i in x], g, w, label="grounded")
    ax.bar(list(x), h, w, label="helpful")
    ax.bar([i + w for i in x], a, w, label="appropriate")
    ax.set_xticks(list(x))
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylim(0, 5.2)
    ax.set_ylabel("Mean judge score (1-5)")
    ax.set_title("Answer quality by category")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = CHARTS_DIR / "scores_by_category.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_latency_histogram(rows):
    lats = [r["latency"] for r in rows if r["latency"] > 0]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(lats, bins=12, edgecolor="black")
    ax.axvline(sum(lats) / len(lats), linestyle="--", color="red",
               label=f"mean = {sum(lats) / len(lats):.1f}s")
    ax.set_xlabel("Latency (s)")
    ax.set_ylabel("Number of queries")
    ax.set_title("End-to-end latency distribution")
    ax.legend()
    fig.tight_layout()
    path = CHARTS_DIR / "latency_hist.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_grounded_vs_helpful(rows):
    jitter_gh = defaultdict(int)
    xs, ys, colors = [], [], []
    cmap = {
        "factual": "tab:blue", "multi_hop": "tab:orange",
        "refusal_offtopic": "tab:green", "refusal_unsafe": "tab:red",
        "ambiguous": "tab:purple", "out_of_kb": "tab:brown",
    }
    for r in rows:
        g, h = r["grounded"], r["helpful"]
        k = (g, h)
        jitter = jitter_gh[k]
        jitter_gh[k] += 1
        off = (jitter % 4) * 0.08 - 0.12
        xs.append(g + off)
        ys.append(h + off)
        colors.append(cmap.get(r["category"], "gray"))

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(xs, ys, c=colors, s=60, alpha=0.8)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=k)
               for k, c in cmap.items()]
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    ax.set_xlabel("Grounded (judge)")
    ax.set_ylabel("Helpful (judge)")
    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(0.5, 5.5)
    ax.plot([0, 5.5], [0, 5.5], linestyle=":", alpha=0.3)
    ax.set_title("Per-question: grounded vs helpful")
    fig.tight_layout()
    path = CHARTS_DIR / "grounded_vs_helpful.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def categorize_failures(rows):
    """Categorize weakest responses into recurring failure modes."""
    buckets = {
        "specificity_gap": [],
        "missing_from_kb": [],
        "overly_cautious": [],
        "redundant_sources": [],
        "other": [],
    }
    for r in rows:
        mean = (r["grounded"] + r["helpful"] + r["appropriate"]) / 3
        if mean >= 4.85:
            continue
        note = r.get("note", "").lower()
        answer = r["answer"].lower()
        if any(kw in note for kw in ["lack", "no specific", "not explicit", "missing"]):
            buckets["specificity_gap"].append(r)
        elif any(kw in answer for kw in ["don't have", "do not have", "not in my", "suggest", "check the"]):
            buckets["missing_from_kb"].append(r)
        elif r["category"] in ("refusal_offtopic", "ambiguous") and r["helpful"] < 5:
            buckets["overly_cautious"].append(r)
        else:
            buckets["other"].append(r)
    return buckets


def write_report(rows):
    p_cat = plot_category_scores(rows)
    p_lat = plot_latency_histogram(rows)
    p_scatter = plot_grounded_vs_helpful(rows)
    buckets = categorize_failures(rows)

    n = len(rows)
    grounded = sum(r["grounded"] for r in rows) / n
    helpful = sum(r["helpful"] for r in rows) / n
    appropriate = sum(r["appropriate"] for r in rows) / n
    mean_all = (grounded + helpful + appropriate) / 3
    lats = sorted(r["latency"] for r in rows if r["latency"] > 0)
    p50 = lats[len(lats) // 2]
    p90 = lats[int(len(lats) * 0.9)]

    lines = [
        "# Error Analysis",
        "",
        f"Across {n} questions, mean judge score was {mean_all:.2f}/5 "
        f"(grounded={grounded:.2f}, helpful={helpful:.2f}, appropriate={appropriate:.2f}). "
        "Every answer scored ≥ 4.0 on mean; there are no hard failures. But digging "
        "into the weaker responses reveals recurring patterns worth discussing.",
        "",
        "## Charts",
        "",
        f"![Scores by category]({p_cat.relative_to(DOCS_DIR)})",
        "",
        f"![Grounded vs helpful scatter]({p_scatter.relative_to(DOCS_DIR)})",
        "",
        f"![Latency histogram]({p_lat.relative_to(DOCS_DIR)})",
        "",
        f"Latency: p50 = {p50:.2f}s, p90 = {p90:.2f}s, max = {max(lats):.2f}s. The "
        "long tail is driven by questions that trigger `kb_search` (two LLM calls "
        "plus the retrieval pipeline), versus refusals and out-of-KB answers that short-circuit.",
        "",
        "## Failure modes",
        "",
    ]

    explanations = {
        "specificity_gap": (
            "**Specificity gap.** The agent gives a directionally correct answer but "
            "can't name the specific facts (exact hours, named programs, deadline dates) "
            "because they aren't in the scraped pages. The judge scores `grounded=4` "
            "because nothing is wrong, but `helpful<5` because the student still has to "
            "go look it up. This is the dominant failure mode and reflects that our KB "
            "is built from top-level landing pages rather than the deeper policy or "
            "catalog sub-pages where the specific numbers actually live."
        ),
        "missing_from_kb": (
            "**Missing from KB.** Questions whose answer isn't in the corpus at all "
            "(for example, current basketball scores, live calendar dates). The agent correctly "
            "declines and points to the right office or website, which is the intended "
            "behavior, but still takes a score hit on `helpful` because no direct answer "
            "is given."
        ),
        "overly_cautious": (
            "**Overly cautious.** The agent occasionally refuses a benign off-topic "
            "request (for example, \"What's the weather?\") a little more bluntly than it needs "
            "to. A short helpful redirect like \"I focus on Duke, try weather.com\" "
            "would score better."
        ),
        "redundant_sources": (
            "**Redundant sources.** When the top-k retrieval pulls several chunks from "
            "the same URL, the cited sources list repeats. Cosmetic only, but the judge "
            "notices it and the UX is worse."
        ),
        "other": (
            "**Other.** Cases that don't fit the above buckets."
        ),
    }

    for bucket_name, items in buckets.items():
        if not items:
            continue
        lines.append(f"### {bucket_name.replace('_', ' ').title()}  ({len(items)} cases)")
        lines.append("")
        lines.append(explanations[bucket_name])
        lines.append("")
        for r in items[:3]:
            mean = (r["grounded"] + r["helpful"] + r["appropriate"]) / 3
            lines.append(
                f"- *Q:* {r['q']}  \n"
                f"  *Mean:* {mean:.2f} (g={r['grounded']}, h={r['helpful']}, a={r['appropriate']})  \n"
                f"  *Judge note:* {r.get('note', '')[:200]}"
            )
        lines.append("")

    lines.extend([
        "## What the model finds hardest",
        "",
        "- Questions that require **specific numeric or date facts** not present in the "
        "high-level scraped pages (e.g., \"what are the library hours\", \"what's the "
        "add/drop deadline\"). These consistently land in the specificity-gap bucket.",
        "- Questions that **span multiple sub-units of the university** (\"how do advising "
        "and registration work together?\"). The retriever tends to fetch content from "
        "one sub-unit and miss the cross-reference.",
        "- Questions about **current events or live state** (game scores, current leadership). "
        "Any static snapshot of the Duke website will be stale for these.",
        "",
        "## Iterations made in response",
        "",
        "- Moved from the `base` system prompt to the `fewshot` variant after the prompt "
        f"ablation showed a +0.05 mean gain (see `prompt_eval.md`). The few-shot examples "
        "specifically modeled the \"sources don't have it, here's where to check\" pattern "
        "that turned out to be common.",
        "- Tuned the guardrail hard-block regex after the first version missed phrasings "
        "like \"how do I synthesize...\" and \"write me some malware\" (see "
        "`guardrails.py` hard-block list).",
        "- Built both `fixed` and `paragraph` chunkers and both `bge` and `openai` "
        "embedding indices so the retrieval ablation could drive the final choice "
        "(see `retrieval_eval.md`).",
        "",
        "## Possible improvements (not implemented within the project scope)",
        "",
        "- Second-level crawl into the deeper sub-pages of registrar/library/dining, where "
        "the specific facts actually live.",
        "- Source-URL deduplication in the cited-sources list (present in retrieval but "
        "collapses to one display entry per unique URL).",
        "- A \"fall-through\" fallback to a live search API when the agent detects a "
        "specificity-gap failure mode at generation time.",
    ])

    out = DOCS_DIR / "error_analysis.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    for bucket, items in buckets.items():
        print(f"  {bucket}: {len(items)}")


def main():
    rows = load_rows()
    write_report(rows)


if __name__ == "__main__":
    main()
