from __future__ import annotations

import argparse
import json
from pathlib import Path

from dossier_agent.services.agent_contracts import run_agent_contract_harness


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Agent Contract Harness scenarios.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    report = run_agent_contract_harness(limit=args.limit)
    print(f"Agent Contract Harness: {report.passed_scenarios}/{report.total_scenarios} passed ({report.pass_rate}%)")
    for index, run_report in enumerate(report.reports, start=1):
        print(
            f"- scenario_{index}: safe_to_continue={run_report.safe_to_continue} "
            f"contracts={run_report.passed_contracts}/{run_report.total_contracts} "
            f"hard_failures={run_report.hard_failures}"
        )
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Saved JSON report to {args.json_out}")
    if report.passed_scenarios != report.total_scenarios:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
