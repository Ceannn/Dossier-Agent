from __future__ import annotations

import argparse
import time

from dossier_agent.api import create_app
from dossier_agent.services.ops_automation import run_ops_cycle


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automated ops cycles for Dossier Agent.")
    parser.add_argument("--actor", default="", help="Optional actor id. When omitted, run for every actor found in runs.")
    parser.add_argument("--interval-seconds", type=float, default=300.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    app = create_app()
    print("Ops loop started.")
    while True:
        result = run_ops_cycle(app.state.workflow, actor_id=args.actor or None, requested_by="ops_loop")
        app.state.workflow.repo.save_ops_cycle_record(result)
        print(
            f"ops_cycle scope={result.scope} actor_count={result.actor_count} "
            f"notifications={result.total_notifications} digests={result.digests_created} "
            f"benchmarks={result.benchmarks_exported}"
        )
        if args.once:
            break
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
