# DukeGPT

A retrieval-augmented chat assistant for Duke students. Hybrid dense + BM25 search over a curated Duke knowledge base, cross-encoder reranking, few-shot prompted generation with GPT 4.1 Mini, and toxic-bert guardrails, all wrapped in a Streamlit UI.

## What it Does

DukeGPT answers Duke-specific questions (courses, academic policies, the academic calendar, dining, housing, libraries, IT support, financial aid, career services, and so on) by grounding its responses in content scraped from 168 public pages across duke.edu subdomains. When a student asks something, the system runs the query through a toxicity classifier and a hard-block regex, lets a tool-calling agent decide whether to search the knowledge base, runs hybrid retrieval (dense embeddings + BM25 fused via reciprocal rank fusion, then reranked with a cross-encoder), and synthesizes a grounded answer that cites the sources it used. Off-topic and unsafe requests get a short refusal and a redirect to what the assistant can help with. Multi-turn conversation is supported so students can ask follow-ups in context.

## Quick Start

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# set OPENAI_API_KEY in a .env file (see SETUP.md)
python -m src.scrape_duke
python -m src.crawl_duke
python -m src.chunk
python -m src.index
streamlit run src/app.py
```

## Video Links

- **Demo video** (3–5 min, non-technical audience): [videos/demo.mp4](videos/demo.mp4)
- **Technical walkthrough** (5–10 min): [YouTube (unlisted)](https://www.youtube.com/watch?v=ORcrUWRnECQ) — hosted off-repo since the file is over GitHub's 100 MB limit.

## Evaluation

Three evaluations were run on a 24-question held-out set covering factual, multi-hop, ambiguous, off-topic-refusal, unsafe-refusal, and out-of-KB categories. The judge is GPT 4.1 scoring 1 to 5 on three dimensions (grounded / helpful / appropriate). Full reports:

- [docs/prompt_eval.md](docs/prompt_eval.md): comparison of three prompt variants (base / CoT / few-shot). Few-shot wins at **4.67 / 5** mean vs. 4.62 (base) and 4.58 (CoT). The production system ships the few-shot prompt.
- [docs/retrieval_eval.md](docs/retrieval_eval.md): 10-config ablation across chunker (fixed vs paragraph), embedder (BGE vs OpenAI text-embedding-3-small), reranker (on/off), and retrieval mode (dense / BM25 / hybrid). Best config: fixed + OpenAI + reranker + hybrid at MRR 0.467. Reranker adds +0.047 MRR on average across the 4 chunker × embedder combos.
- [docs/answer_eval.md](docs/answer_eval.md): full-pipeline answer quality on all 24 questions. Mean **4.68 / 5** (grounded 4.42, helpful 4.62, appropriate 5.00), p50 latency 3.77 s, p90 5.97 s. 75% of questions triggered `kb_search`; 2 of 24 were blocked at the input guardrail.
- [docs/error_analysis.md](docs/error_analysis.md): weakest responses bucketed by failure mode (specificity gap, missing from KB, overly cautious, redundant sources), with charts for scores-by-category, grounded-vs-helpful scatter, and latency histogram.
- [docs/design_decisions.md](docs/design_decisions.md): the production config (`paragraph_bge` + hybrid retrieval + reranker + few-shot prompt + GPT 4.1 Mini), chosen by trading off retrieval quality, latency, and API cost.

## Individual Contributions

Solo project. All code, data collection, experiments, evaluation, writing, and videos by Daniel Gallagher.
