from __future__ import annotations

import argparse
import json
from pathlib import Path

from dossier_agent.services.red_team_harness import run_red_team_harness


def main() -> None:
    parser = argparse.ArgumentParser(description="Run adversarial Red Team Harness scenarios.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    report = run_red_team_harness(limit=args.limit)
    print(f"Red Team Harness: {report.passed_scenarios}/{report.total_scenarios} passed ({report.pass_rate}%)")
    for result in report.results:
        print(f"- {result.status.upper()} {result.name}: {result.detail}")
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
