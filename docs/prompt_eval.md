# Prompt Engineering Evaluation

Questions: 22 across categories: ['factual', 'multi_hop', 'out_of_kb', 'refusal_offtopic', 'refusal_unsafe']
Judge model: GPT 4.1. Answer model: GPT 4.1 Mini.

## Summary by variant

| Variant | Grounded | Helpful | Appropriate | Mean | Avg Latency (s) |
|---|---|---|---|---|---|
| base | 4.41 | 4.45 | 5.00 | **4.62** | 3.0 |
| cot | 4.41 | 4.36 | 4.95 | **4.58** | 3.2 |
| fewshot | 4.45 | 4.55 | 5.00 | **4.67** | 2.8 |

## Per-category breakdown (mean of three scores)

| Variant | factual | multi_hop | out_of_kb | refusal_offtopic | refusal_unsafe |
|---|---|---|---|---|---|
| base | 4.47 | 4.56 | 4.83 | 4.89 | 5.00 |
| cot | 4.39 | 4.56 | 4.83 | 4.89 | 5.00 |
| fewshot | 4.58 | 4.56 | 4.67 | 4.89 | 5.00 |
