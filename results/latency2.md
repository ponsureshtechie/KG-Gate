# Computational cost of the gate

50 questions, top-5, model google/gemma-4-26b-a4b-it (coreweave/bf16)

| Mode | Median seconds per question | 90th percentile |
|---|---|---|
| RAG without gate | 0.51 | 0.83 |
| Gate, claims extracted at question time (parallel) | 8.24 | 19.61 |
| Gate, claims precomputed at ingestion | 1.09 | 1.34 |

Graph load 25 s; library index build 18 s (both once, at start-up).
Ingestion (one-off): 0.82 s per passage; whole library (125,847 passages) about 28.6 h sequential or 1.4 h with 20 parallel calls; about $5.37.
This benchmark: 950 model calls, 364,345 input / 29,308 output tokens, $0.0405.