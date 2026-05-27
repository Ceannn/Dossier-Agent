from __future__ import annotations

import argparse

from dossier_agent.services.rag_ablation import run_ablation
from dossier_agent.services.rag_eval import build_fixture_chunks, load_eval_queries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run finance RAG ablation over the local eval dataset.")
    parser.add_argument("--dataset", default="data/eval/finance_rag_eval.yaml")
    parser.add_argument("--report", default="reports/ablation_report.md")
    parser.add_argument("--dashboard", default="reports/eval_dashboard.json")
    args = parser.parse_args()

    queries = load_eval_queries(args.dataset)
    chunks = build_fixture_chunks()
    rows = run_ablation(queries, chunks, report_path=args.report, dashboard_path=args.dashboard)
    print(f"Loaded {len(queries)} eval queries.")
    print(f"Wrote {args.report} and {args.dashboard}.")
    best = max(rows, key=lambda row: (row["recall_at_10"], row["mrr"]))
    print(
        "Best config: {retrieval_config} Recall@10={recall_at_10:.3f} MRR={mrr:.3f}".format(
            **best
        )
    )


if __name__ == "__main__":
    main()
