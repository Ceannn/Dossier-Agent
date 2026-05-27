# RAG Ablation Report

Provider/cost note: this report uses the local fake retrieval provider; cost is reported as 0.

| Retrieval Config | Recall@5 | Recall@10 | MRR | Citation Coverage | Unsupported Claims | Financial Mismatch | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 0.922 | 0.985 | 0.950 | 0.992 | 0 | 0 | 1031.8 |
| Dense only | 0.900 | 0.985 | 0.928 | 0.992 | 0 | 0 | 66.7 |
| Hybrid | 0.930 | 0.985 | 0.983 | 0.992 | 0 | 0 | 68.8 |
| Hybrid + Rerank | 0.970 | 0.985 | 0.983 | 0.992 | 0 | 0 | 67.4 |
| Hybrid + Rerank + Parent-Child | 0.970 | 0.985 | 0.983 | 0.992 | 0 | 0 | 65.5 |
| Hybrid + Rerank + Repair Loop | 0.970 | 0.985 | 0.983 | 0.992 | 0 | 0 | 67.6 |

## Interpretation

- BM25 captures exact ticker, period, and metric language.
- Dense uses TF-IDF fallback in demo mode, so it remains runnable without sentence-transformers downloads.
- Hybrid adds finance metadata boosts for source trust, ticker, period, metric family, and freshness.
- Rule-based reranking promotes official sources and penalizes wrong periods while preserving source diversity.
- Parent-child retrieval returns table parent text when a table summary child is retrieved.
