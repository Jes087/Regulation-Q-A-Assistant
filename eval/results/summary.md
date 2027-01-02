# Retrieval evaluation results

All runs use the same gold set (`eval/gold_set.jsonl`) against the same Qdrant
collection — one variable changes per row. Metrics: hit@k = fraction of
answerable questions with ≥1 expected source in the top k; MRR = mean reciprocal
rank of the first match; recall@k = mean fraction of a question's expected
sources found in the top k. Per-run raw JSONs sit next to this file.

Gold set at time of these runs: 19 questions (16 answerable, 3 out-of-scope).

## Ablation table — retrieval strategy (16 answerable questions, top-k 10)

| # | Retrieval strategy | hit@5 | hit@10 | MRR | recall@5 | recall@10 | misses |
|---|---|---|---|---|---|---|---|
| 1 | dense only (bge-small-en-v1.5, cosine) | 0.812 | 0.938 | 0.632 | 0.641 | 0.850 | gold-004 |
| 2 | hybrid: dense + in-house BM25, RRF fusion (pf 50) | 0.812 | 0.875 | 0.733 | 0.654 | 0.801 | gold-004, gold-015 |
| 3 | hybrid (pf 100) | 0.812 | 0.875 | 0.738 | 0.663 | 0.801 | gold-004, gold-015 |
| 4 | **rerank: hybrid 50 candidates → cross-encoder (ms-marco-MiniLM-L-6-v2)** | **1.000** | **1.000** | **0.815** | **0.801** | **0.871** | **none** |

Production default: `RETRIEVAL_MODE=rerank` — wins every metric that touches
what the LLM consumes (top-5).

## Run notes

- **Row 1 → 2:** hybrid trades tail recall (hit@10 −0.063) for ranking precision
  (MRR +0.101). Diagnosed to one question: gold-015's chunk sits at dense rank 10,
  hybrid rank 11 — the query word "dilution" never appears in the chunk text
  ("brought down to 26 per cent"), so BM25 cannot rescue it. Deeper prefetch
  (row 3) cannot fix a structural fused-cutoff loss.
- **Row 4:** the cross-encoder reads (question, chunk) together, so paraphrase
  mismatches stop mattering — gold-015 promoted rank 11 → 2, gold-004
  (definition-style) recovered, zero misses.

## Milestone run files

| Experiment | File |
|---|---|
| dense (pre-migration baseline) | `retrieval_10_baseline-v2_20261227_233141.json` |
| dense (post-migration sanity — reproduced baseline exactly) | `retrieval_10_dense-named_20261229_231004.json` |
| hybrid (pf 50) | `retrieval_10_hybrid-v1_*.json` |
| hybrid (pf 100) | `retrieval_10_hybrid-pf100_*.json` |
| rerank | `retrieval_10_rerank-v1_20270102_133347.json` |

Answer-mode evaluation (citation accuracy, faithfulness via LLM judge, refusal
accuracy) — to be added when built.
