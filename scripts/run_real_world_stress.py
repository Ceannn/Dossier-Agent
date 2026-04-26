from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any


SUITES = {
    "sec-facts": "scripts/run_sec_real_world_provider.py",
    "news-risk": "scripts/run_news_risk_real_world_provider.py",
    "adversarial": "scripts/run_adversarial_real_provider.py",
    "resilience": "scripts/run_resilience_chaos.py",
}


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((percentile / 100) * (len(ordered) - 1))))
    return round(ordered[index], 2)


def _run_suite(suite: str, iteration: int, limit: int) -> dict[str, Any]:
    script = SUITES[suite]
    with tempfile.NamedTemporaryFile(prefix=f"dossier_{suite}_{iteration}_", suffix=".json", delete=False) as handle:
        output_path = Path(handle.name)
    command = [sys.executable, script, "--json-out", str(output_path)]
    if limit:
        command.extend(["--limit", str(limit)])

    started = perf_counter()
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    elapsed = round(perf_counter() - started, 2)
    report: dict[str, Any] | None = None
    if output_path.exists() and output_path.stat().st_size > 0:
        report = json.loads(output_path.read_text(encoding="utf-8"))

    return {
        "suite": suite,
        "iteration": iteration,
        "passed": completed.returncode == 0 and bool(report) and report.get("passed_tasks") == report.get("total_tasks"),
        "returncode": completed.returncode,
        "elapsed_seconds": elapsed,
        "report_path": str(output_path),
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-2000:],
        "report": report,
    }


def _flatten_task_results(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for run in runs:
        report = run.get("report") or {}
        for result in report.get("results", []):
            summary = result.get("summary", {})
            tasks.append(
                {
                    "suite": run["suite"],
                    "iteration": run["iteration"],
                    "task_id": result.get("task_id"),
                    "passed": bool(result.get("passed")),
                    "elapsed_seconds": result.get("elapsed_seconds", 0.0),
                    "evidence_items": summary.get("evidence_items", 0),
                    "conflicts": summary.get("conflicts", 0),
                    "citation_issues": summary.get("citation_issues", 0),
                    "fallback_rate": summary.get("fallback_rate", 0.0),
                    "avg_duration_ms": summary.get("avg_duration_ms", 0.0),
                }
            )
    return tasks


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    tasks = _flatten_task_results(runs)
    task_latencies = [float(task["elapsed_seconds"]) for task in tasks]
    failed_tasks = [task for task in tasks if not task["passed"]]
    return {
        "total_runs": len(runs),
        "passed_runs": len([run for run in runs if run["passed"]]),
        "total_tasks": len(tasks),
        "passed_tasks": len([task for task in tasks if task["passed"]]),
        "failed_tasks": failed_tasks,
        "avg_task_seconds": round(mean(task_latencies), 2) if task_latencies else 0.0,
        "p50_task_seconds": _percentile(task_latencies, 50),
        "p95_task_seconds": _percentile(task_latencies, 95),
        "max_task_seconds": round(max(task_latencies), 2) if task_latencies else 0.0,
        "total_citation_issues": sum(int(task["citation_issues"]) for task in tasks),
        "total_conflicts": sum(int(task["conflicts"]) for task in tasks),
        "max_fallback_rate": max((float(task["fallback_rate"]) for task in tasks), default=0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run repeated real-world stress suites against the configured GPT provider.")
    parser.add_argument("--suites", nargs="+", choices=sorted(SUITES), default=["sec-facts", "news-risk"])
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="Pass --limit to each suite.")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    runs: list[dict[str, Any]] = []
    started = perf_counter()
    print("== Real-World Stress Orchestrator ==")
    print(f"suites={','.join(args.suites)} iterations={args.iterations} limit={args.limit or 'all'}")

    for iteration in range(1, args.iterations + 1):
        for suite in args.suites:
            print(f"\n-- suite={suite} iteration={iteration} --")
            run = _run_suite(suite, iteration, args.limit)
            runs.append(run)
            status = "PASS" if run["passed"] else "FAIL"
            report = run.get("report") or {}
            passed_units = report.get("passed_tasks", report.get("passed_profiles", 0))
            total_units = report.get("total_tasks", report.get("total_profiles", 0))
            print(
                f"{status} elapsed={run['elapsed_seconds']}s "
                f"tasks={passed_units}/{total_units} "
                f"report={run['report_path']}"
            )
            if not run["passed"]:
                print(run["stdout_tail"])
                if run["stderr_tail"]:
                    print(run["stderr_tail"])

    summary = _summarize(runs)
    output = {
        "elapsed_seconds": round(perf_counter() - started, 2),
        "suites": args.suites,
        "iterations": args.iterations,
        "limit": args.limit,
        "summary": summary,
        "runs": runs,
    }

    print("\n== Stress Summary ==")
    print(
        f"runs={summary['passed_runs']}/{summary['total_runs']} "
        f"tasks={summary['passed_tasks']}/{summary['total_tasks']} "
        f"avg_task={summary['avg_task_seconds']}s p95_task={summary['p95_task_seconds']}s "
        f"citation_issues={summary['total_citation_issues']} conflicts={summary['total_conflicts']} "
        f"max_fallback_rate={summary['max_fallback_rate']}%"
    )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved={args.json_out}")

    if summary["passed_runs"] != summary["total_runs"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
