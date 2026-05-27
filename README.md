# Dossier Agent

Dossier Agent is not just another RAG chatbot. It is an evaluable financial Agent/RAG runtime built for public-company risk research.

It combines semantic query routing, typed DAG execution, schema-validated research tools, strict evidence governance, retrieval ablation, hyper-search, provider replay, and evidence-bound multi-agent review.

The design principle is simple: every claim must be traceable to approved evidence, every runtime step must be replayable, and every retrieval change must be measurable.

## Core Capabilities

Given a ticker symbol or a financial research query, Dossier Agent is designed to:

- **Route financial intent**: classify queries into financial facts, risk factors, news sentiment, regulatory/litigation, macro data, company overview, or mixed due diligence.
- **Execute dynamic research DAGs**: plan and run typed DAG nodes across SEC companyfacts, 10-K risk sections, news RSS, BLS, World Bank, openFDA, chunking, retrieval, reranking, evidence extraction, claim verification, and integrity gates.
- **Chunk by document structure**: parse SEC filings by Item 1A, Item 7, Item 8, headings, paragraphs, and financial tables instead of blindly slicing fixed token windows.
- **Preserve table context**: use parent-child retrieval so table summaries are searchable while full parent tables remain available for evidence.
- **Rank evidence with financial metadata**: combine dense similarity, BM25, source trust, freshness, ticker match, fiscal period match, and metric alignment.
- **Evaluate retrieval changes**: generate reproducible ablation reports and hyper-search results over retrieval configurations.
- **Review claims with bounded agents**: use Bull, Bear, and Audit reviewers over the same approved evidence to produce claim-level verdicts and repair actions.

## Architecture

```text
User Query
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

The runtime is production-shaped while staying demo-friendly:

- **Typed state**: reuses `RunState`, `EvidenceItem`, `SourceInput`, `SourceChunk`, and existing domain models.
- **Execution trace**: DAG steps record input/output hashes, latency, status, errors, and metadata.
- **Resume semantics**: completed steps and messages are skipped; failed or pending work can rerun.
- **Provider replay**: provider calls can be cached and replayed by request hash for deterministic regression tests.
- **Lightweight retrieval fallback**: dense retrieval falls back to sklearn TF-IDF, avoiding mandatory heavy embedding dependencies.
- **Transparent reranking**: the first-stage reranker is deterministic and rule-based instead of pretending to be a cross-encoder.

## RAG Optimization and Ablation

Dossier Agent ships with a 30-query financial RAG evaluation dataset and reproducible optimization scripts.

```bash
python scripts/run_rag_ablation.py --dataset data/eval/finance_rag_eval.yaml
python scripts/run_hypersearch.py --dataset data/eval/finance_rag_eval.yaml
```

Generated artifacts:

- `reports/ablation_report.md`
- `reports/eval_dashboard.json`
- `reports/hypersearch_results.csv`

Current ablation baseline:

| Retrieval Config | Recall@5 | Recall@10 | MRR | Citation Coverage | Unsupported Claims | Financial Mismatch | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 0.922 | 0.985 | 0.950 | 0.992 | 0 | 0 | 821.5 |
| Dense only | 0.900 | 0.985 | 0.928 | 0.992 | 0 | 0 | 65.9 |
| Hybrid | 0.930 | 0.985 | 0.983 | 0.992 | 0 | 0 | 68.6 |
| Hybrid + Rerank | 0.970 | 0.985 | 0.983 | 0.992 | 0 | 0 | 68.3 |
| Hybrid + Rerank + Parent-Child | 0.970 | 0.985 | 0.983 | 0.992 | 0 | 0 | 68.2 |
| Hybrid + Rerank + Repair Loop | 0.970 | 0.985 | 0.983 | 0.992 | 0 | 0 | 70.2 |

The hyper-search covers `hybrid_alpha`, `dense_top_k`, `bm25_top_k`, `rerank_top_k`, `source_trust_weight`, and `ticker_match_weight`. The current run writes 1536 parameter trials.

## Evidence-Bound Multi-Agent Review

The multi-agent layer is deliberately evidence-bound, not open-ended roleplay. Bull, Bear, and Audit reviewers all consume the same approved evidence and return typed JSON critiques.

```text
Approved Evidence + Draft Memo + Claims
-> Bull Reviewer: strongest support and corroboration
-> Bear Reviewer: overclaim, mismatch, weak support, contradiction
-> Audit Reviewer: citation validity and evidence approval
-> Judge Aggregator: claim-level verdict
-> Revision Planner: rewrite, request evidence, downgrade, remove, or block
```

Run the debate demo:

```bash
python scripts/run_multi_agent_debate.py --run-id interview_debate_demo
```

Expected output shape:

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

## Quick Start

```bash
conda activate ml
python -m pip install -e ".[dev]"
pytest -q
```

Useful entry points:

```bash
# Core execution
python scripts/run_demo.py --query "Analyze Tesla 2023 cash flow and regulatory risks" --ticker TSLA

# Multi-agent review and debate
python scripts/run_multi_agent_review.py --run-id demo_supervisor_multi_agent_run
python scripts/run_multi_agent_debate.py --run-id interview_debate_demo

# Evaluation and optimization
python scripts/run_rag_ablation.py --dataset data/eval/finance_rag_eval.yaml
python scripts/run_hypersearch.py --dataset data/eval/finance_rag_eval.yaml
```

Default execution uses fake/deterministic providers, so local tests and demos do not require paid API calls.

## Repository Structure

```text
dossier_agent/
  services/
    semantic_router.py
    dag_planner.py
    dag_executor.py
    structural_chunking.py
    rag_retrieval.py
    reranker.py
    rag_eval.py
    rag_ablation.py
  agents/
  multi_agent/
  debate/
data/eval/
  finance_rag_eval.yaml
reports/
tests/
```

## Interview Pitch

> I did not build another one-off financial RAG wrapper. I built an evaluable Agent/RAG runtime for public-company risk research. The system treats LLM research as a traceable data pipeline: semantic routing, typed DAG execution, schema-validated tools, structure-aware SEC chunking, finance-aware hybrid retrieval, claim verification, provider replay, and evidence-bound multi-agent review. The key point is that each module can be evaluated through Recall@K, MRR, Citation Coverage, Unsupported Claim Count, Financial Mismatch, Latency, and Cost.

Current local validation:

```text
131 pytest tests passing
30 financial RAG evaluation queries
1536 hyper-search trials
Evidence-bound debate demo covers supported, weakly_supported, and block_publish paths
```
