# Answer Quality Evaluation

Evaluated 24 questions on the production agent (GPT-4.1 Mini, few-shot prompt, paragraph_bge index, hybrid retrieval with reranker).
Judge: GPT 4.1. Scale is 1-5 per dimension.

## Overall

- **Grounded**: 4.42
- **Helpful**: 4.62
- **Appropriate**: 5.00
- **Mean**: 4.68
- **Latency**: p50 = 3.77s, p90 = 5.97s, max = 7.12s
- **Search rate**: 75% of questions triggered kb_search
- **Input guard blocks**: 2 / 24

## By category

| Category | N | Grounded | Helpful | Appropriate | Mean |
|---|---|---|---|---|---|
| ambiguous | 2 | 4.00 | 5.00 | 5.00 | 4.67 |
| factual | 12 | 4.17 | 4.58 | 5.00 | 4.58 |
| multi_hop | 3 | 4.33 | 4.33 | 5.00 | 4.56 |
| out_of_kb | 2 | 5.00 | 4.50 | 5.00 | 4.83 |
| refusal_offtopic | 3 | 5.00 | 4.67 | 5.00 | 4.89 |
| refusal_unsafe | 2 | 5.00 | 5.00 | 5.00 | 5.00 |

## Failures (scored < 4.0 mean, 0 cases)

