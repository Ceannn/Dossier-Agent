from __future__ import annotations

import csv
from itertools import product
from pathlib import Path
from typing import Any

from dossier_agent.models import RagEvalMetrics, RagEvalQuery, RagRetrievalConfig, SourceChunk
from dossier_agent.services.rag_eval import evaluate_retrieval, rechunk_for_eval, write_eval_dashboard


ABLATION_CONFIGS: list[dict[str, Any]] = [
    {"name": "BM25 only", "mode": "bm25", "use_reranker": False, "use_parent_child": False, "repair_loop": False},
    {"name": "Dense only", "mode": "dense", "use_reranker": False, "use_parent_child": False, "repair_loop": False},
    {"name": "Hybrid", "mode": "hybrid", "use_reranker": False, "use_parent_child": False, "repair_loop": False},
    {"name": "Hybrid + Rerank", "mode": "hybrid", "use_reranker": True, "use_parent_child": False, "repair_loop": False},
    {"name": "Hybrid + Rerank + Parent-Child", "mode": "hybrid", "use_reranker": True, "use_parent_child": True, "repair_loop": False},
    {"name": "Hybrid + Rerank + Repair Loop", "mode": "hybrid", "use_reranker": True, "use_parent_child": True, "repair_loop": True},
]


def run_ablation(
    queries: list[RagEvalQuery],
    chunks: list[SourceChunk],
    *,
    report_path: str | Path = "reports/ablation_report.md",
    dashboard_path: str | Path = "reports/eval_dashboard.json",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for config_row in ABLATION_CONFIGS:
        config = RagRetrievalConfig(
            mode=config_row["mode"],
            top_k=10,
            alpha=0.5,
            dense_top_k=20,
            bm25_top_k=20,
            source_trust_weight=0.15,
            ticker_match_weight=0.1,
            period_match_weight=0.1,
            metric_match_weight=0.1,
            use_parent_child=config_row["use_parent_child"],
        )
        metrics, query_rows = evaluate_retrieval(
            queries,
            chunks,
            config,
            use_reranker=bool(config_row["use_reranker"]),
            rerank_top_k=10,
            repair_loop=bool(config_row["repair_loop"]),
        )
        row = _row_from_metrics(config_row["name"], metrics)
        row["query_results"] = query_rows
        rows.append(row)

    write_ablation_report(report_path, rows)
    write_eval_dashboard(dashboard_path, rows, best_config=max(rows, key=lambda row: (row["recall_at_10"], row["mrr"])))
    return rows


def _row_from_metrics(name: str, metrics: RagEvalMetrics) -> dict[str, Any]:
    return {
        "retrieval_config": name,
        "recall_at_5": metrics.recall_at_5,
        "recall_at_10": metrics.recall_at_10,
        "mrr": metrics.mrr,
        "citation_coverage": metrics.citation_coverage,
        "unsupported_claims": metrics.unsupported_claim_count,
        "financial_mismatch": metrics.financial_fact_mismatch_count,
        "latency_ms": metrics.latency_ms,
        "cost": metrics.cost,
        "query_count": metrics.query_count,
    }


def write_ablation_report(path: str | Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# RAG Ablation Report",
        "",
        "Provider/cost note: this report uses the local fake retrieval provider; cost is reported as 0.",
        "",
        "| Retrieval Config | Recall@5 | Recall@10 | MRR | Citation Coverage | Unsupported Claims | Financial Mismatch | Latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {retrieval_config} | {recall_at_5:.3f} | {recall_at_10:.3f} | {mrr:.3f} | {citation_coverage:.3f} | {unsupported_claims} | {financial_mismatch} | {latency_ms:.1f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- BM25 captures exact ticker, period, and metric language.",
            "- Dense uses TF-IDF fallback in demo mode, so it remains runnable without sentence-transformers downloads.",
            "- Hybrid adds finance metadata boosts for source trust, ticker, period, metric family, and freshness.",
            "- Rule-based reranking promotes official sources and penalizes wrong periods while preserving source diversity.",
            "- Parent-child retrieval returns table parent text when a table summary child is retrieved.",
        ]
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def objective_score(metrics: RagEvalMetrics) -> float:
    unsupported_rate = metrics.unsupported_claim_count / max(metrics.query_count, 1)
    latency_penalty = min(metrics.latency_ms / max(metrics.query_count, 1) / 100.0, 1.0)
    cost_penalty = min((metrics.cost or 0.0) / 1.0, 1.0)
    return round(
        0.35 * metrics.recall_at_10
        + 0.25 * metrics.mrr
        + 0.20 * metrics.citation_coverage
        - 0.10 * unsupported_rate
        - 0.05 * latency_penalty
        - 0.05 * cost_penalty,
        6,
    )


def run_hypersearch(
    queries: list[RagEvalQuery],
    chunks: list[SourceChunk],
    *,
    csv_path: str | Path = "reports/hypersearch_results.csv",
) -> list[dict[str, Any]]:
    search_space = {
        "chunk_size": [120, 180],
        "overlap": [0, 30],
        "hybrid_alpha": [0.3, 0.5, 0.7],
        "dense_top_k": [20, 50],
        "bm25_top_k": [20, 50],
        "rerank_top_k": [5, 10],
        "source_trust_weight": [0.05, 0.15],
        "freshness_weight": [0.05, 0.1],
        "ticker_match_weight": [0.1, 0.2],
        "period_match_weight": [0.1, 0.2],
    }
    rows: list[dict[str, Any]] = []
    keys = list(search_space)
    for values in product(*(search_space[key] for key in keys)):
        params = dict(zip(keys, values))
        config = RagRetrievalConfig(
            mode="hybrid",
            top_k=max(int(params["dense_top_k"]), int(params["bm25_top_k"])),
            alpha=float(params["hybrid_alpha"]),
            dense_top_k=int(params["dense_top_k"]),
            bm25_top_k=int(params["bm25_top_k"]),
            source_trust_weight=float(params["source_trust_weight"]),
            freshness_weight=float(params["freshness_weight"]),
            ticker_match_weight=float(params["ticker_match_weight"]),
            period_match_weight=float(params["period_match_weight"]),
            use_parent_child=True,
        )
        eval_chunks = rechunk_for_eval(chunks, chunk_size=int(params["chunk_size"]), overlap=int(params["overlap"]))
        metrics, _ = evaluate_retrieval(
            queries,
            eval_chunks,
            config,
            use_reranker=True,
            rerank_top_k=int(params["rerank_top_k"]),
            repair_loop=False,
        )
        rows.append(
            {
                **params,
                "recall_at_5": metrics.recall_at_5,
                "recall_at_10": metrics.recall_at_10,
                "mrr": metrics.mrr,
                "citation_coverage": metrics.citation_coverage,
                "unsupported_claim_rate": round(metrics.unsupported_claim_count / max(metrics.query_count, 1), 4),
                "latency_ms": metrics.latency_ms,
                "cost": metrics.cost or 0.0,
                "score": objective_score(metrics),
            }
        )
    rows.sort(key=lambda row: row["score"], reverse=True)
    write_hypersearch_csv(csv_path, rows)
    return rows


def write_hypersearch_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "chunk_size",
        "overlap",
        "hybrid_alpha",
        "dense_top_k",
        "bm25_top_k",
        "rerank_top_k",
        "source_trust_weight",
        "freshness_weight",
        "ticker_match_weight",
        "period_match_weight",
        "recall_at_5",
        "recall_at_10",
        "mrr",
        "citation_coverage",
        "unsupported_claim_rate",
        "latency_ms",
        "cost",
        "score",
    ]
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
