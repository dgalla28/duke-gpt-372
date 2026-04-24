# Design Decisions

The production pipeline is `paragraph` chunking + `bge-small` embeddings + BM25+dense hybrid retrieval + cross-encoder reranker + few-shot prompted GPT-4.1 Mini. Each of those pieces has a cheaper or simpler alternative, and each was chosen against specific tradeoffs described below.

## 1. Chunker: `paragraph` over `fixed`

| | fixed (800 chars, 150 overlap) | paragraph (pack paragraphs to ~800) |
|---|---|---|
| Chunk count | 1169 | 1049 |
| Semantic coherence | low (cuts mid-sentence) | high (respects paragraph boundaries) |
| Retrieval MRR (hybrid + reranker, averaged across BGE/OpenAI) | 0.447 | 0.437 |

MRR is essentially tied. I chose `paragraph` because the readability of generated answers improves when cited chunks don't start mid-sentence, and the small retrieval-quality delta is within noise for this test set. See [retrieval_eval.md](retrieval_eval.md).

## 2. Embedder: BGE-small over text-embedding-3-small

| | BGE-small-en-v1.5 (local) | text-embedding-3-small (API) |
|---|---|---|
| Dim | 384 | 1536 |
| Inference cost at query time | ~10 ms on MPS, free | ~130 ms per call, counts against budget |
| Retrieval MRR (paragraph + reranker) | 0.421 | 0.452 |
| Operational dependency | none (runs offline) | network + proxy + budget |

OpenAI embeddings win on MRR by a small margin (+0.031), but the deployment and cost story is much worse: every query requires a network round-trip, and every call hits my OpenAI bill. BGE runs in under 10 ms on Apple Silicon and has no ongoing cost. For an interactive chat app, the latency alone pushes toward local embeddings. The "fixed + OpenAI + reranker" config is the outright best in the ablation (MRR 0.467), but the best *affordable* config is `paragraph_bge` + reranker at MRR 0.421, and that's what ships.

## 3. Retrieval mode: hybrid over dense-only

On `paragraph_bge` with the reranker, dense-only MRR was actually 0.459 vs hybrid's 0.421 on this test set, so dense alone beat hybrid. I still kept hybrid in production, for two reasons:

- The test set is small (15 questions with expected-source hints) and the hybrid-vs-dense gap is within noise for any single config.
- BM25 adds robustness for exact-term matches (acronyms, course codes like `ECON 101`, named offices like "DukeReach") where dense embeddings are weaker. The retriever code can still fall back to dense-only via `Retriever(..., mode="dense")` if that ever stops being true.

Documented as an honest caveat rather than a win.

## 4. Cross-encoder reranker: on by default

Across the four chunker × embedder combinations, adding the reranker moves MRR from an average of 0.394 to 0.441 (+0.047). Latency goes up by about 80 ms per query because the cross-encoder scores the top-20 candidates pair-by-pair. That's easily affordable for an interactive UI: the dominant latency is always the final LLM call (~2 to 4 s), not retrieval.

## 5. Prompt: few-shot over base or CoT

Prompt ablation results ([prompt_eval.md](prompt_eval.md)):

| Variant | Mean judge score |
|---|---|
| base | 4.62 |
| cot | 4.58 |
| fewshot | **4.67** |

Few-shot wins, and the margin is driven by the factual category (4.58 vs 4.47 for base). The few-shot prompt models the "sources don't cover it, here's where to check" pattern that turned out to be common for questions whose exact facts weren't in the KB. Chain-of-thought was neutral to slightly negative: the reasoning-out-loud didn't improve answers but did add latency, so there's no reason to ship it.

## 6. LLM: gpt-4.1-mini over gpt-4.1 / gpt-4.1-nano

OpenAI's API exposes gpt-4.1, gpt-4.1-mini, gpt-4.1-nano, and several others. gpt-4.1-mini was chosen because:

- It's the smallest OpenAI model that reliably follows my tool-calling schema. Nano occasionally returned malformed `kb_search` arguments in exploratory testing.
- It's substantially cheaper per token than gpt-4.1, and since I'm paying for the API out of pocket, every call needs to be affordable.
- Staying on one OpenAI model family reduces the number of places the tool-calling JSON schema could subtly differ during development.

## 7. Guardrails: two-layer (regex + classifier) over either alone

- Toxic-bert alone misses structured harmful requests like "how do I synthesize meth". Those are linguistically neutral but intent-unsafe, and the classifier was trained on Wikipedia insults, not drug-synthesis queries.
- A regex alone misses free-form abuse ("you are a useless piece of shit, screw you") where no specific keyword fires.

Combining them gets both categories at the cost of one 384-d BERT forward pass per input, which is worth it.
