from __future__ import annotations

import argparse
import json
from pathlib import Path

from dossier_agent.services.vector_store_demo import run_vector_db_demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Vector DB retrieval demo.")
    parser.add_argument("--db-path", default="/tmp/dossier_vector_demo.sqlite3")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    report = run_vector_db_demo(path=args.db_path)
    print("Vector DB Demo")
    print(f"embedding_model={report['embedding_model']}")
    print(f"recall_at_k={report['recall_at_k']}")
    print(f"metadata_filter_hits={len(report['metadata_filter_results'])}")
    print(f"tenant_isolation_hits={len(report['tenant_isolation_results'])}")
    print(f"stale_chunk_ids={report['stale_chunk_ids']}")
    print(f"deleted_chunks={report['deleted_chunks']}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
