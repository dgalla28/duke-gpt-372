# Attribution

## Datasets

The knowledge base comes from public pages on `duke.edu` and its subdomains: registrar, Trinity, Pratt, Student Affairs, library, OIT, DukeCard, the CS department, advising, financial aid, academic council, and a handful of others. The seed list is in `src/scrape_duke.SOURCES` and the exact pages I scraped are in `data/raw/*.json`. Nothing behind a login, paywall, or personal account was scraped. The crawler sleeps between requests and identifies itself in the User-Agent string.

## Models and Libraries

| Role | Model / library | Provider | License |
|---|---|---|---|
| Answer generation | gpt-4.1-mini | OpenAI API | closed, API |
| Query / document embeddings (default) | BAAI/bge-small-en-v1.5 | Hugging Face | MIT |
| Query / document embeddings (comparison) | text-embedding-3-small | OpenAI API | closed, API |
| Cross-encoder reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | Hugging Face | Apache 2.0 |
| Toxicity classifier (input/output guard) | unitary/toxic-bert | Hugging Face | Apache 2.0 |
| Judge (LLM-as-evaluator) | gpt-4.1 | OpenAI API | closed, API |
| Vector search | FAISS | Meta | MIT |
| BM25 | rank-bm25 | pypi | MIT |
| HTML extraction | trafilatura | pypi | Apache 2.0 |
| Web UI | Streamlit | Snowflake | Apache 2.0 |
| Embeddings loader | sentence-transformers | Hugging Face | Apache 2.0 |
| Charts | matplotlib | pypi | PSF-based |

## AI Development Tools

I used Claude (the coding assistant) while building this. The system design, the evaluation protocol, and every design call written up in `docs/design_decisions.md` are mine. The assistant mostly sped up implementation once I already knew what I wanted. I read everything before it was committed, and most of the code went through at least one round of edits from me afterwards.

### Things I worked out myself, before any AI drafting

- The overall pipeline (input guardrail, tool-calling router, hybrid retrieval, synthesis, output guardrail), and the call to make retrieval conditional on the router instead of firing it on every turn.
- The four-axis retrieval ablation (chunker, embedder, reranker, mode) and the reasoning behind each axis. Writeup in `docs/retrieval_eval.md` and `docs/design_decisions.md`.
- The 24 evaluation questions in `src/eval/questions.py`. I wrote them by hand to cover factual, multi-hop, ambiguous, off-topic refusal, unsafe refusal, and out-of-KB cases, with expected sources attached so the retrieval metrics had ground truth.
- The judge rubric in `src/eval/judge.py` (grounded, helpful, appropriate, on a 1 to 5 scale), and the choice to use GPT 4.1 as the judge and GPT 4.1 Mini as the answerer so the judge wasn't grading its own outputs.
- The two-layer guardrail design: a hard-block regex for intent-unsafe phrasing the toxicity classifier misses, plus toxic-bert at a 0.7 threshold for general abuse. I picked the threshold by hand after some trial and error.
- The failure-mode taxonomy in `docs/error_analysis.md` and the iteration narrative in the same file.

### Where AI helped, and what I added

`src/chunk.py`: the paragraph-packing loop was AI-drafted against a spec I wrote (pack paragraphs up to ~800 chars, split oversize paragraphs, merge stragglers). I added the oversize-paragraph fallback and the final straggler-merge pass after the first version left empty and tiny trailing chunks on a few pages.

`src/retrieve.py`: the RRF fusion helper was AI-drafted from the standard reciprocal-rank-fusion formula. I wired it up to the cross-encoder reranker, wrote the `Hit` dataclass, and added the `"openai" if "openai" in index_tag else "bge"` matching after a silent dimension mismatch made FAISS return nonsense.

`src/index.py`: the FAISS + BM25 build, save, and load code was AI-drafted against standard FAISS patterns. I added `faiss.normalize_L2` on the query at search time after a sanity check showed cosine scores outside `[-1, 1]`.

`src/agent.py`: the OpenAI tool-calling pattern (first call with `tool_choice="auto"`, parse `tool_calls`, second call with the tool result injected) was AI-drafted. The guardrail short-circuiting, the `Turn` dataclass, the `trace` step logging that feeds the UI panel, and the history truncation at `max_history * 2` are mine. The second-message assembly took some debugging after the API rejected the first version's `tool_calls` payload (more on that below).

`src/guardrails.py`: I specified the categories to block. AI drafted a first regex pass, and I extended it after adversarial testing surfaced phrasings like "synthesize meth" and "bypass MFA" that slipped through.

`src/app.py`: the Streamlit scaffolding (`cache_resource`, `session_state`, `chat_message`) is standard Streamlit idiom and was AI-drafted. The sources expander, the trace expander, and the sidebar copy are mine.

`src/eval/run_*.py`: the eval harnesses were AI-drafted from per-experiment specs I wrote (what to load, what to score, what the output file should look like). I chased down a judge-parsing bug where scores occasionally came back as strings, and I iterated on the markdown report format for each experiment.

`src/scrape_duke.py` and `src/crawl_duke.py`: the trafilatura integration and polite-crawl scaffolding were AI-drafted. The seed URL list and the stay-on-subdomain constraint are mine.

### Things I had to debug, fix, or rework

FAISS cosine scores weren't in the expected range, because query vectors weren't L2 normalized at search time (only the indexed vectors were). Fix is in `Index.search_dense`.

The first `Retriever` used BGE regardless of which index was loaded, so loading an OpenAI-embedded index silently returned garbage. I fixed it by deriving the embedder from the index tag.

The first tool-call payload in `agent.py` used an older OpenAI tool-use format and the API returned a 400. Rewrote it against the current `tool_calls[].function.name / arguments` schema.

Streamlit plus transformers produced a wall of console warnings because Streamlit's file watcher introspects every module in the `transformers` package, and many of them expect `torchvision`, which I don't install. Silenced it via `.streamlit/config.toml`.

The first regex pass in the input guardrail missed phrasings like "how do I synthesize…" and "bypass 2fa". I expanded the patterns until the adversarial test set was fully blocked.

GPT 4.1 occasionally returned judge scores as `"4"` instead of `4` inside its JSON. Added coercion in the aggregation step.

### What I kept away from AI

Writing the evaluation rubric, picking the ablation axes, curating the test questions, and interpreting the numbers. Those are the ML decisions of the project and I wanted full ownership of them. Same for `docs/design_decisions.md` and `docs/error_analysis.md`, which are my read on my own system, not something I wanted an assistant to phrase for me.

