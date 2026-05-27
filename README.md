# Dossier Agent

**Dossier Agent is not a RAG chatbot.** It is an evaluable financial Agent/RAG runtime for public-company risk research: query routing, typed DAG execution, schema-validated tools, evidence governance, retrieval ablation, hyper-search, provider replay, and evidence-bound multi-agent review.

The core design principle is simple: every claim must be traceable to approved evidence, every runtime step must be replayable, and every retrieval change must be measurable.

## What It Does

Given a ticker or financial research query, Dossier Agent can:

- Route the query into financial facts, risk factors, news sentiment, regulatory/litigation, macro data, company overview, or mixed due diligence.
- Plan and execute a typed research DAG across SEC companyfacts, 10-K risk sections, news RSS, BLS, World Bank, openFDA, chunking, retrieval, reranking, evidence extraction, claim verification, and integrity gates.
- Chunk SEC filings by structure instead of blindly slicing tokens, including Item 1A / Item 7 / Item 8 and parent-child retrieval for financial tables.
- Rank evidence with finance-aware hybrid retrieval: dense similarity, BM25, source trust, freshness, ticker match, fiscal period match, and metric match.
- Generate ablation reports and hyper-search results over retrieval parameters.
- Review memo claims with evidence-bound Bull / Bear / Audit agents, then produce claim-level verdicts and repair actions.

## Architecture

```text
Query
-> Semantic Router
-> Dynamic DAG Planner
-> Tool Registry + Schema Validation
-> Structure-Aware Chunking
-> Finance-Aware Hybrid Retrieval
-> Rule-Based Reranker
-> Evidence Extraction
-> Claim Verification
-> Evidence-Bound Multi-Agent Review
-> Memo Integrity Gate
-> Final Dossier or Blocked Publish
```

The runtime is intentionally production-shaped but demo-friendly:

- **Typed state**: reuses `RunState`, `EvidenceItem`, `SourceInput`, `SourceChunk`, and existing models.
- **Step trace**: DAG steps write input/output hashes, latency, status, errors, and metadata.
- **Resume semantics**: completed steps/messages are skipped; failed or pending work can rerun.
- **Provider replay**: provider calls can be cached/replayed by request hash.
- **No heavy mandatory embedding dependency**: dense retrieval falls back to sklearn TF-IDF.
- **No fake cross-encoder theater**: first reranker is deterministic and rule-based.

## RAG Optimization and Ablation

The project includes a 30-query financial RAG eval set and reproducible ablation scripts.

```bash
python scripts/run_rag_ablation.py --dataset data/eval/finance_rag_eval.yaml
python scripts/run_hypersearch.py --dataset data/eval/finance_rag_eval.yaml
```

Generated artifacts:

- `reports/ablation_report.md`
- `reports/eval_dashboard.json`
- `reports/hypersearch_results.csv`

Current generated ablation table:

| Retrieval Config | Recall@5 | Recall@10 | MRR | Citation Coverage | Unsupported Claims | Financial Mismatch | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 0.922 | 0.985 | 0.950 | 0.992 | 0 | 0 | 821.5 |
| Dense only | 0.900 | 0.985 | 0.928 | 0.992 | 0 | 0 | 65.9 |
| Hybrid | 0.930 | 0.985 | 0.983 | 0.992 | 0 | 0 | 68.6 |
| Hybrid + Rerank | 0.970 | 0.985 | 0.983 | 0.992 | 0 | 0 | 68.3 |
| Hybrid + Rerank + Parent-Child | 0.970 | 0.985 | 0.983 | 0.992 | 0 | 0 | 68.2 |
| Hybrid + Rerank + Repair Loop | 0.970 | 0.985 | 0.983 | 0.992 | 0 | 0 | 70.2 |

Hyper-search covers `hybrid_alpha`, `dense_top_k`, `bm25_top_k`, `rerank_top_k`, `source_trust_weight`, and `ticker_match_weight`; the current run writes 1536 parameter trials.

## Evidence-Bound Multi-Agent Review

The multi-agent layer is deliberately not roleplay. It is a bounded review system where all agents consume the same approved evidence and return typed JSON.

```text
Approved Evidence + Draft Memo + Claims
-> Bull Reviewer: strongest support
-> Bear Reviewer: overclaim, mismatch, weak support, contradiction
-> Audit Reviewer: citation validity and evidence approval
-> Judge Aggregator: claim-level verdict
-> Revision Planner: rewrite, request evidence, downgrade, remove, or block
```

Demo:

```bash
python scripts/run_multi_agent_debate.py --run-id interview_debate_demo
```

Expected demo shape:

```text
Claims reviewed: 3
Rounds: 2
Final verdicts:
- supported: 1
- weakly_supported: 1
- contradicted: 1
Revision Plan:
- rewrite_section: 1
- block_publish: true
```

Example structured verdict:

```json
{
  "claim_id": "claim_002",
  "final_verdict": "weakly_supported",
  "repair_action": "rewrite_section",
  "blocking": false
}
```

## Run It

```bash
conda activate ml
python -m pip install -e ".[dev]"
pytest -q
```

Useful demos:

```bash
python scripts/run_demo.py --query "Analyze Tesla 2023 cash flow and regulatory risks" --ticker TSLA
python scripts/run_multi_agent_review.py --run-id demo_supervisor_multi_agent_run
python scripts/run_multi_agent_debate.py --run-id interview_debate_demo
python scripts/run_rag_ablation.py --dataset data/eval/finance_rag_eval.yaml
python scripts/run_hypersearch.py --dataset data/eval/finance_rag_eval.yaml
```

Default mode is fake/deterministic, so local tests and demos do not require paid provider calls.

## Key Files

```text
dossier_agent/services/semantic_router.py
dossier_agent/services/dag_planner.py
dossier_agent/services/dag_executor.py
dossier_agent/services/structural_chunking.py
dossier_agent/services/rag_retrieval.py
dossier_agent/services/reranker.py
dossier_agent/services/rag_eval.py
dossier_agent/services/rag_ablation.py
dossier_agent/agents/
dossier_agent/multi_agent/
dossier_agent/debate/
data/eval/finance_rag_eval.yaml
reports/
tests/
```

## Interview Pitch

> I did not build a one-off financial RAG demo. I built an evaluable Agent/RAG runtime. It has semantic routing, typed DAG execution, schema-validated tool calls, structure-aware chunking, finance-aware hybrid retrieval, rule-based reranking, claim verification, provider replay, ablation reports, hyper-search, and evidence-bound multi-agent review. Each module has measurable impact through Recall@K, MRR, Citation Coverage, Unsupported Claim Count, Financial Mismatch, Latency, and Cost.

Current local validation:

```text
131 pytest tests passing
30 financial RAG eval queries
1536 hyper-search trials
Evidence-bound debate demo covers supported, weakly_supported, and block_publish paths
```
