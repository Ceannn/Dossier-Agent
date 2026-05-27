from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any

from dossier_agent.models import RunJob, SourceInput, utcnow
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.agent_contracts import run_agent_contract_harness
from dossier_agent.services.privacy_guard import build_privacy_guard_report
from dossier_agent.services.red_team_harness import run_red_team_harness
from dossier_agent.worker import RunWorker
from dossier_agent.workflow import WorkflowService
from dossier_agent.services.fake_llm import FakeLLMClient


def _run_command(command: list[str]) -> tuple[bool, str, str, float]:
    started = perf_counter()
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    return completed.returncode == 0, completed.stdout, completed.stderr, round(perf_counter() - started, 2)


def _real_company_suite(tickers: list[str], reports_dir: Path) -> dict[str, Any]:
    json_path = reports_dir / "production_real_company_benchmark.json"
    md_path = reports_dir / "production_real_company_benchmark.md"
    ok, stdout, stderr, elapsed = _run_command(
        [
            sys.executable,
            "scripts/run_real_company_benchmark.py",
            "--tickers",
            *tickers,
            "--provider",
            "fake",
            "--json-out",
            str(json_path),
            "--md-out",
            str(md_path),
        ]
    )
    report = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    rows = report.get("results", [])
    latencies = [float(item.get("elapsed_seconds", 0.0)) for item in rows]
    coverages = [float(item.get("citation_coverage_rate", 0.0)) for item in rows]
    return {
        "name": "real_company_batch",
        "passed": ok and report.get("passed_tickers") == report.get("total_tickers"),
        "elapsed_seconds": elapsed,
        "json_report": str(json_path),
        "markdown_report": str(md_path),
        "summary": {
            "tickers": tickers,
            "completed": report.get("passed_tickers", 0),
            "total": report.get("total_tickers", 0),
            "avg_latency_seconds": round(mean(latencies), 2) if latencies else 0.0,
            "p50_latency_seconds": round(median(latencies), 2) if latencies else 0.0,
            "max_latency_seconds": round(max(latencies), 2) if latencies else 0.0,
            "avg_citation_coverage": round(mean(coverages), 2) if coverages else 0.0,
            "evidence_items": sum(int(item.get("evidence_items", 0)) for item in rows),
            "unsupported_claims": sum(int(item.get("unsupported_claims", 0)) for item in rows),
            "citation_issues": sum(int(item.get("citation_issues", 0)) for item in rows),
            "financial_mismatches": sum(int(item.get("financial_mismatches", 0)) for item in rows),
        },
        "stdout_tail": stdout[-2000:],
        "stderr_tail": stderr[-1000:],
    }


def _stress_suite(reports_dir: Path) -> dict[str, Any]:
    json_path = reports_dir / "production_realistic_stress.json"
    ok, stdout, stderr, elapsed = _run_command(
        [sys.executable, "scripts/run_realistic_stress_scenarios.py", "--json-out", str(json_path)]
    )
    rows = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else []
    return {
        "name": "realistic_stress_scenarios",
        "passed": ok and all(item.get("passed") for item in rows),
        "elapsed_seconds": elapsed,
        "json_report": str(json_path),
        "summary": {
            "passed": sum(1 for item in rows if item.get("passed")),
            "total": len(rows),
            "scenario_names": [item.get("name") for item in rows],
        },
        "stdout_tail": stdout[-2000:],
        "stderr_tail": stderr[-1000:],
    }


def _red_team_suite(reports_dir: Path) -> dict[str, Any]:
    json_path = reports_dir / "production_red_team.json"
    report = run_red_team_harness()
    json_path.write_text(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "name": "red_team_controls",
        "passed": report.passed_scenarios == report.total_scenarios,
        "json_report": str(json_path),
        "summary": {
            "passed": report.passed_scenarios,
            "total": report.total_scenarios,
            "pass_rate": report.pass_rate,
            "controls": report.summary.get("controls", []),
        },
    }


def _agent_contract_suite(reports_dir: Path) -> dict[str, Any]:
    json_path = reports_dir / "production_agent_contracts.json"
    report = run_agent_contract_harness()
    json_path.write_text(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "name": "agent_contract_harness",
        "passed": report.passed_scenarios == report.total_scenarios,
        "json_report": str(json_path),
        "summary": {
            "passed": report.passed_scenarios,
            "total": report.total_scenarios,
            "pass_rate": report.pass_rate,
            "hard_failures": sum(item.hard_failures for item in report.reports),
        },
    }


def _privacy_scenario() -> dict[str, Any]:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient(), repair_max_rounds=0)
    state = workflow.initialize_run(
        "Assess vendor risk before sending evidence to an external provider.",
        [
            SourceInput(
                type="text",
                label="Vendor diligence packet",
                content=(
                    "The target reported revenue grew 12% in 2025. Contact analyst@example.com. "
                    "Temporary credential token_1234567890abcdef1234567890abcdef was pasted in the appendix."
                ),
            )
        ],
    )
    report = build_privacy_guard_report(state)
    return {
        "name": "privacy_pre_provider_gate",
        "passed": report.critical_findings >= 1 and not report.safe_for_provider,
        "summary": report.model_dump(mode="json"),
    }


def _queue_recovery_scenario() -> dict[str, Any]:
    repo = InMemoryRunRepository()
    workflow = WorkflowService(repo=repo, llm=FakeLLMClient(), repair_max_rounds=0)
    retry_state = workflow.initialize_run(
        "Retry stale run",
        [SourceInput(type="text", label="Retry source", content="Company X revenue grew 15% in 2025.")],
    )
    exhausted_state = workflow.initialize_run(
        "Exhausted stale run",
        [SourceInput(type="text", label="Exhausted source", content="Company Y revenue declined 8% in 2025.")],
    )
    old = utcnow() - timedelta(minutes=30)
    retry_job = repo.enqueue_job(
        RunJob(run_id=retry_state.run_id, job_type="create_run", status="running", claimed_at=old, attempt_count=1)
    )
    exhausted_job = repo.enqueue_job(
        RunJob(run_id=exhausted_state.run_id, job_type="create_run", status="running", claimed_at=old, attempt_count=3)
    )
    worker = RunWorker(repo=repo, workflow=workflow, lease_timeout_seconds=60, max_attempts=3)
    report = worker.reclaim_stale_jobs()
    retry_after = repo.get_job(retry_job.job_id)
    exhausted_after = repo.get_job(exhausted_job.job_id)
    return {
        "name": "queue_lease_recovery",
        "passed": report.reclaimed_jobs == 1
        and report.failed_jobs == 1
        and retry_after is not None
        and retry_after.status == "pending"
        and exhausted_after is not None
        and exhausted_after.status == "failed",
        "summary": report.model_dump(mode="json"),
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Dossier Agent Production Scenario Pack",
        "",
        f"- Passed scenarios: {report['passed_scenarios']}/{report['total_scenarios']}",
        f"- Elapsed: {report['elapsed_seconds']}s",
        "",
        "| Scenario | Passed | Key Metrics |",
        "|---|---:|---|",
    ]
    for scenario in report["scenarios"]:
        summary = scenario.get("summary", {})
        if scenario["name"] == "real_company_batch":
            detail = (
                f"{summary.get('completed')}/{summary.get('total')} companies, "
                f"avg latency {summary.get('avg_latency_seconds')}s, "
                f"evidence {summary.get('evidence_items')}, "
                f"citation issues {summary.get('citation_issues')}"
            )
        elif scenario["name"] in {"realistic_stress_scenarios", "red_team_controls", "agent_contract_harness"}:
            detail = f"{summary.get('passed')}/{summary.get('total')} passed"
        elif scenario["name"] == "privacy_pre_provider_gate":
            detail = (
                f"findings {summary.get('finding_count')}, "
                f"critical {summary.get('critical_findings')}, "
                f"safe_for_provider={summary.get('safe_for_provider')}"
            )
        elif scenario["name"] == "queue_lease_recovery":
            detail = f"reclaimed {summary.get('reclaimed_jobs')}, failed {summary.get('failed_jobs')}"
        else:
            detail = json.dumps(summary, ensure_ascii=False)[:120]
        lines.append(f"| {scenario['name']} | {scenario['passed']} | {detail} |")
    lines.extend(
        [
            "",
            "## Interview Framing",
            "",
            "- This is not a chatbot demo; it is a production-style agent runtime readiness pack.",
            "- It tests batch company throughput, adversarial source controls, privacy preflight, queue recovery, provider/cache behavior, citation gates, and financial fact isolation.",
            "- The current bottleneck is not basic completion; it is evidence utilization quality, especially citation coverage and claim support strength.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run production-style scenarios for Dossier Agent.")
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "TSLA", "NVDA", "BA", "PFE"])
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--md-out", default="")
    args = parser.parse_args()

    started = perf_counter()
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    scenarios = [
        _real_company_suite(args.tickers, reports_dir),
        _stress_suite(reports_dir),
        _red_team_suite(reports_dir),
        _agent_contract_suite(reports_dir),
        _privacy_scenario(),
        _queue_recovery_scenario(),
    ]
    output = {
        "total_scenarios": len(scenarios),
        "passed_scenarios": sum(1 for scenario in scenarios if scenario.get("passed")),
        "elapsed_seconds": round(perf_counter() - started, 2),
        "scenarios": scenarios,
    }
    json_out = Path(args.json_out) if args.json_out else reports_dir / "production_scenario_pack.json"
    md_out = Path(args.md_out) if args.md_out else reports_dir / "production_scenario_pack.md"
    json_out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(_markdown(output), encoding="utf-8")

    print("== Production Scenario Pack ==")
    print(f"passed={output['passed_scenarios']}/{output['total_scenarios']} elapsed={output['elapsed_seconds']}s")
    for scenario in scenarios:
        print(f"- {'PASS' if scenario.get('passed') else 'FAIL'} {scenario['name']}")
    print(f"json={json_out}")
    print(f"markdown={md_out}")
    if output["passed_scenarios"] != output["total_scenarios"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
