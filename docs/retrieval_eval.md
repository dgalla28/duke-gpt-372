# Retrieval Ablation

Evaluated on 15 questions with known expected source URLs. A retrieval is judged correct if a chunk from the expected source appears in the top-k.

## Results

| Chunker | Embedder | Mode | Reranker | R@1 | R@3 | R@5 | R@10 | MRR | Latency (s) |
|---|---|---|---|---|---|---|---|---|---|
| paragraph | bge | hybrid | False | 0.33 | 0.53 | 0.67 | 0.67 | 0.427 | 0.03 |
| paragraph | bge | hybrid | True | 0.27 | 0.60 | 0.60 | 0.67 | 0.421 | 0.10 |
| paragraph | openai | hybrid | False | 0.33 | 0.53 | 0.53 | 0.67 | 0.432 | 0.13 |
| paragraph | openai | hybrid | True | 0.33 | 0.60 | 0.60 | 0.67 | 0.452 | 0.29 |
| fixed | bge | hybrid | False | 0.13 | 0.53 | 0.53 | 0.60 | 0.300 | 0.01 |
| fixed | bge | hybrid | True | 0.27 | 0.53 | 0.60 | 0.67 | 0.426 | 0.09 |
| fixed | openai | hybrid | False | 0.27 | 0.53 | 0.67 | 0.67 | 0.419 | 0.13 |
| fixed | openai | hybrid | True | 0.33 | 0.53 | 0.60 | 0.73 | 0.467 | 0.32 |
| paragraph | bge | dense | True | 0.33 | 0.60 | 0.60 | 0.73 | 0.459 | 0.09 |
| paragraph | bge | bm25 | True | 0.20 | 0.47 | 0.47 | 0.47 | 0.333 | 0.07 |

## Takeaways

- **Best config:** `fixed` chunking + `openai` embeddings + reranker in `hybrid` mode. MRR = 0.467, R@5 = 0.60.
- **Reranker impact:** MRR improves from 0.394 (no reranker) to 0.441 (with reranker), averaged across the four chunker×embedder combos.
- **Retrieval mode:** on `paragraph_bge + reranker`, dense-only MRR = 0.459, BM25-only = 0.333, hybrid (dense+BM25+RRF) = 0.421.
