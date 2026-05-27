from __future__ import annotations

import argparse

from dossier_agent.services.rag_ablation import run_hypersearch
from dossier_agent.services.rag_eval import build_fixture_chunks, load_eval_queries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run finance RAG hyper-search over local eval fixtures.")
    parser.add_argument("--dataset", default="data/eval/finance_rag_eval.yaml")
    parser.add_argument("--csv", default="reports/hypersearch_results.csv")
    args = parser.parse_args()

    queries = load_eval_queries(args.dataset)
    chunks = build_fixture_chunks()
    rows = run_hypersearch(queries, chunks, csv_path=args.csv)
    print(f"Loaded {len(queries)} eval queries.")
    print(f"Wrote {args.csv} with {len(rows)} parameter trials.")
    if rows:
        print("Best score={score:.4f} alpha={hybrid_alpha} dense_top_k={dense_top_k} bm25_top_k={bm25_top_k} rerank_top_k={rerank_top_k}".format(**rows[0]))


if __name__ == "__main__":
    main()
