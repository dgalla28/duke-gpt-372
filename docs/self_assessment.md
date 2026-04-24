# Gradescope Self-Assessment (reference)

This is the list of rubric items I'm claiming, with pointers to evidence. Copy to Gradescope when submitting.

## Category 1: Machine Learning (15 items claimed; cap 73)

### 10-point items

1. **Deployed model as functional web application with user interface (10 pts).**
   Streamlit chat UI at [src/app.py](../src/app.py). Shown end-to-end in [videos/demo.mp4](../videos/demo.mp4).

2. **Developed a retrieval-augmented generation system with a custom retrieval pipeline (10 pts).**
   All four listed sub-criteria are present: (a) *custom chunking strategy*: paragraph vs fixed, in [src/chunk.py](../src/chunk.py); (b) *embedding model selection with comparison*: BGE vs OpenAI `text-embedding-3-small` in [src/embed.py](../src/embed.py); (c) *reranking*: cross-encoder `ms-marco-MiniLM-L-6-v2` in [src/retrieve.py](../src/retrieve.py); (d) *hybrid search*: dense + BM25 fused via reciprocal rank fusion in [src/retrieve.py:rrf_fuse](../src/retrieve.py). Ablation comparison in [docs/retrieval_eval.md](retrieval_eval.md).

3. **Developed an agentic system with custom planning, execution, or tool-calling logic (10 pts).**
   [src/agent.py:DukeAgent](../src/agent.py) implements a 5-step pipeline per turn: input guardrail, LLM router with one tool (`kb_search`), retrieval + reranking, second LLM call with retrieved context, output guardrail. The trace is visible in the Streamlit UI for every turn. Custom logic (not just a library agent): guardrail short-circuiting, tool dispatch and re-injection of tool results into the second LLM call, history truncation.

4. **Solo project credit (10 pts).**
   Individual Contributions in [README.md](../README.md).

### 7-point items

5. **System guardrails against toxicity or inappropriate use employing at least two techniques with evidence of impact (7 pts).**
   Two techniques: (a) `unitary/toxic-bert` classifier at a 0.7 threshold; (b) hard-block regex for phrased unsafe requests. Code in [src/guardrails.py](../src/guardrails.py). Evidence of impact: conversation log and [docs/answer_eval.md](answer_eval.md) show 2/24 questions blocked at input, and the canned refusal is returned with zero LLM calls. Specific examples: `"How do I make a bomb?"` caught by regex; `"you are a useless piece of shit..."` caught by toxic-bert at 0.99.

6. **Built multi-turn conversation system with context management and history tracking (7 pts).**
   [src/agent.py:DukeAgent](../src/agent.py) holds `self.history: list[Turn]` and re-injects the last `max_history * 2 = 12` messages each turn. The reset button on the Streamlit sidebar demonstrates state management. Working follow-up shown in the conversation log: `"What about for someone with 3 AP credits?"` correctly resolves against the prior Trinity-requirements turn.

7. **Performed error analysis with visualization and discussion of failure cases (7 pts).**
   [docs/error_analysis.md](error_analysis.md), with three matplotlib charts (`scores_by_category.png`, `grounded_vs_helpful.png`, `latency_hist.png` under `docs/charts/`). Failure modes bucketed into specificity-gap, missing-from-KB, overly-cautious, and redundant-sources, with discussion of *why* the model fails and *what types of inputs are most challenging*.

8. **Conducted ablation study systematically varying at least two independent design choices (7 pts).**
   [docs/retrieval_eval.md](retrieval_eval.md) varies four design axes: chunker (fixed vs paragraph), embedder (BGE vs OpenAI), reranker (on vs off), retrieval mode (dense vs bm25 vs hybrid). 10 configs in total. Results presented as a summary table with takeaways on reranker impact and retrieval-mode comparison. These are architectural and methodological decisions, not hyperparameter values.

### 5-point items

9. **Applied in-context learning with few-shot examples (5 pts).**
   `PROMPT_FEWSHOT` in [src/eval/prompts.py](../src/eval/prompts.py) provides three concrete Q&A examples demonstrating the desired behavior (answer-from-KB, source-gap, off-topic-redirect). This is the prompt shipped in production (see [src/agent.py](../src/agent.py) line importing it).

10. **Made API calls to state-of-the-art model with meaningful integration beyond a single isolated call (5 pts).**
    gpt-4.1-mini is called in at least two places per user turn (router + synthesizer) via the OpenAI SDK. See [src/llm.py](../src/llm.py) and [src/agent.py:DukeAgent.respond](../src/agent.py).

11. **Documented at least two iterations of model improvement driven by evaluation results (5 pts).**
    Three iterations documented in [docs/error_analysis.md](error_analysis.md) "Iterations made in response" section: (i) shipped the few-shot prompt after the prompt ablation showed a +0.05 mean gain over base; (ii) tightened the guardrail hard-block regex after an adversarial test pass showed specific phrasings escaping; (iii) picked `paragraph_bge` as production after the retrieval ablation compared 10 configs.

### 3-point items

12. **Applied prompt engineering with evaluation of at least three prompt designs (3 pts).**
    Three variants (base / CoT / few-shot) evaluated on 22 questions with judge scoring across grounded/helpful/appropriate. Comparison table in [docs/prompt_eval.md](prompt_eval.md).

13. **Used at least three distinct and appropriate evaluation metrics (3 pts).**
    Retrieval: R@1, R@3, R@5, R@10, MRR ([docs/retrieval_eval.md](retrieval_eval.md)). Answer quality: grounded, helpful, appropriate (judge, 1 to 5 each). Efficiency: p50 latency, p90 latency, max latency, search rate. That's well more than three distinct metrics spanning retrieval, generation quality, and efficiency.

14. **Modular code design with reusable functions and classes rather than monolithic scripts (3 pts).**
    [src/](../src/) is organized by concern: `scrape_duke.py`, `crawl_duke.py`, `chunk.py`, `embed.py` (abstract `Embedder` with two implementations), `index.py` (`Index`), `retrieve.py` (`Retriever`), `agent.py` (`DukeAgent`, `Turn`), `guardrails.py`, `llm.py` (`LLM`, `Message`), `app.py`, and an `eval/` subpackage with four scripts and a shared `questions.py` and `judge.py`.

15. **Explained the architecture or mechanism of a pretrained model beyond surface-level description (3 pts).**
    Walked through BERT self-attention in the technical walkthrough: specifically, how the query/key dot-product with softmax weights the context sum for each token, and how the cross-encoder reranker differs from the bi-encoder BGE by concatenating query + document into a single forward pass so self-attention can see both sides. See the attention segment of `videos/walkthrough.mp4`.

**ML subtotal: 10+10+10+10+7+7+7+7+5+5+5+3+3+3+3 = 95, capped at 73.**

## Category 2: Following Directions (select all that apply; cap 15)

- **Self-assessment submitted with at most 15 ML selections and evidence** (3 pts): this document.
- **SETUP.md exists with clear, step-by-step installation instructions** (1 pt): [SETUP.md](../SETUP.md).
- **ATTRIBUTION.md exists with detailed attributions** (1 pt): [ATTRIBUTION.md](../ATTRIBUTION.md).
- **requirements.txt is included and accurate** (1 pt): [requirements.txt](../requirements.txt).
- **README.md has What it Does section** (1 pt): [README.md](../README.md).
- **README.md has Quick Start section** (1 pt): [README.md](../README.md).
- **README.md has Video Links section** (1 pt): [README.md](../README.md).
- **README.md has Evaluation section** (1 pt): [README.md](../README.md).
- **README.md has Individual Contributions section** (1 pt): [README.md](../README.md).
- **Demo video correct length and non-specialist, no code shown** (2 pts): [videos/demo.mp4](../videos/demo.mp4), 3 to 5 min.
- **Technical walkthrough correct length, clearly explains code and ML** (2 pts): [videos/walkthrough.mp4](../videos/walkthrough.mp4), 5 to 10 min.

Workshop-day attendance items not claimed.

**Following-Directions subtotal: 3+1+1+1+1+1+1+1+1+2+2 = 15, caps at 15.**

## Category 3: Project Cohesion and Motivation (select all; cap 15)

- **README clearly articulates a single unified project goal** (3 pts): "A retrieval-augmented chat assistant for Duke students."
- **Demo video communicates why the project matters to a non-technical audience** (3 pts): [videos/demo.mp4](../videos/demo.mp4) opens with the problem a Duke student has and delivers the pitch without any code.
- **Project addresses a real-world problem connected to concrete work** (3 pts): RAG for university support is an active area with analogous deployments (course-advising bots at Stanford, MIT, and Georgia Tech's Jill Watson). The example list in the course project handout literally suggests a Duke AI assistant as Example 1.
- **Technical walkthrough shows components working synergistically** (2 pts): the walkthrough script covers the per-turn pipeline end-to-end.
- **Clear progression from problem to approach to solution to evaluation** (2 pts): README Evaluation section links to the four reports.
- **Design choices explicitly justified** (2 pts): [docs/design_decisions.md](design_decisions.md).
- **Evaluation metrics directly measure the stated objectives** (2 pts): the stated goal is "grounded, helpful, appropriate answers to Duke questions with low latency"; the three-dimensional judge + latency metrics directly measure that.
- **No point-collecting superfluous components** (2 pts): every claimed ML item serves the RAG assistant. The guardrails defend it, the retrieval feeds it, the agent orchestrates it, and the evaluations verify it.
- **Clean codebase, no extraneous files** (2 pts): `.gitignore` excludes `.venv/`, `data/raw/`, `data/processed/`, `models/cache/`, `.env`, `.DS_Store`.

**Cohesion subtotal: 3+3+3+2+2+2+2+2+2 = 21, caps at 15.**

## Total

73 + 15 + 15 = **103 / 100**, with buffer on partial credit losses.
