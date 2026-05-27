from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from dossier_agent.config import get_settings
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.claim_verifier import build_claim_verification_report
from dossier_agent.services.context_compression import build_context_compression_report
from dossier_agent.services.data_sources import default_data_source_registry
from dossier_agent.services.eval_dashboard import build_run_eval_dashboard_report
from dossier_agent.services.fake_llm import FakeLLMClient
from dossier_agent.services.financial_fact_kernel import build_financial_fact_kernel_report
from dossier_agent.services.flight_recorder import build_flight_recorder_report
from dossier_agent.services.llm import OpenAIClient
from dossier_agent.services.privacy_guard import build_privacy_guard_report
from dossier_agent.services.provider_cache import build_provider_cache_store, load_pricing_config
from dossier_agent.services.provider_replay import build_provider_replay_store
from dossier_agent.services.provider_usage import summarize_provider_usage
from dossier_agent.services.risk_dossier import (
    auto_keep_both_conflict_actions,
    build_company_risk_question,
    build_company_risk_sources,
    resolve_sec_company_identity,
)
from dossier_agent.workflow import WorkflowService


def _build_llm(mode: str):
    if mode == "fake":
        return FakeLLMClient()
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required when --provider real is used.")
    return OpenAIClient(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        base_url=settings.openai_base_url,
        timeout_seconds=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
        retry_backoff_seconds=settings.openai_retry_backoff_seconds,
        provider_profile=settings.provider_profile,
        reasoning_effort=settings.openai_reasoning_effort,
        audit_reasoning_effort=settings.openai_audit_reasoning_effort,
        response_cache_max_items=settings.openai_response_cache_max_items,
        cache_store=build_provider_cache_store(settings),
        pricing=load_pricing_config(settings.openai_provider_pricing_json),
        replay_store=build_provider_replay_store(settings),
        provider_replay_mode=settings.openai_provider_replay_mode,
    )


def _run_ticker(ticker: str, provider: str, news_limit: int, risk_limit: int) -> dict[str, Any]:
    started = perf_counter()
    try:
        company = resolve_sec_company_identity(ticker=ticker)
        sources, source_errors = build_company_risk_sources(
            company,
            news_limit=news_limit,
            risk_limit=risk_limit,
        )
        workflow = WorkflowService(
            repo=InMemoryRunRepository(),
            llm=_build_llm(provider),
            conflict_judge_workers=get_settings().conflict_judge_workers,
            repair_max_rounds=get_settings().repair_max_rounds,
            data_source_registry=default_data_source_registry(),
        )
        state = workflow.create_run(build_company_risk_question(company), sources)
        actions = auto_keep_both_conflict_actions([conflict.id for conflict in state.conflicts])
        state = workflow.resume_run(state.run_id, actions=actions, approved=True)
        records = workflow.repo.list_provider_call_records(run_id=state.run_id, limit=5000)
        usage = summarize_provider_usage(f"run:{state.run_id}", records)
        claim_verification = state.claim_verification or build_claim_verification_report(state)
        dashboard = state.eval_dashboard or build_run_eval_dashboard_report(state, usage)
        financial = build_financial_fact_kernel_report(state)
        compression = build_context_compression_report(state)
        privacy = build_privacy_guard_report(state)
        flight = build_flight_recorder_report(state)
        return {
            "ticker": ticker.upper(),
            "company": company.company_name,
            "cik": company.cik,
            "status": state.status,
            "passed": state.status == "completed" and len(state.citation_issues) == 0,
            "elapsed_seconds": round(perf_counter() - started, 2),
            "run_id": state.run_id,
            "source_count": len(state.sources),
            "source_errors": [error.__dict__ for error in source_errors],
            "evidence_items": len(state.evidence_items),
            "conflicts": len(state.conflicts),
            "unresolved_conflicts": len([conflict for conflict in state.conflicts if conflict.resolution == "unresolved"]),
            "citation_issues": len(state.citation_issues),
            "claim_total": claim_verification.total_claims,
            "unsupported_claims": claim_verification.unsupported_claims,
            "partial_claims": claim_verification.partial_claims,
            "citation_coverage_rate": compression.citation_coverage_rate,
            "financial_facts": financial.fact_count,
            "financial_mismatches": financial.issue_count,
            "privacy_findings": privacy.finding_count,
            "provider_calls": usage.call_count,
            "provider_tokens": usage.total_tokens,
            "estimated_cost_usd": usage.estimated_cost_usd,
            "cache_hit_rate": usage.cache_hit_rate,
            "replay_fingerprint": flight.replay_fingerprint,
            "eval_dashboard": dashboard.model_dump(mode="json"),
        }
    except Exception as exc:
        return {
            "ticker": ticker.upper(),
            "status": "failed",
            "passed": False,
            "elapsed_seconds": round(perf_counter() - started, 2),
            "error": str(exc),
        }


def _markdown(report: dict[str, Any]) -> str:
    rows = report["results"]
    lines = [
        "# Real Company Dossier Benchmark",
        "",
        f"- Provider: `{report['provider']}`",
        f"- Passed: {report['passed_tickers']}/{report['total_tickers']}",
        f"- Elapsed: {report['elapsed_seconds']}s",
        "",
        "| Ticker | Status | Evidence | Conflicts | Unsupported Claims | Citation Coverage | Financial Issues | Calls | Tokens | Latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in rows:
        lines.append(
            "| {ticker} | {status} | {evidence} | {conflicts} | {unsupported} | {coverage}% | {financial} | {calls} | {tokens} | {latency}s |".format(
                ticker=item.get("ticker", ""),
                status=item.get("status", "failed"),
                evidence=item.get("evidence_items", 0),
                conflicts=item.get("conflicts", 0),
                unsupported=item.get("unsupported_claims", 0),
                coverage=item.get("citation_coverage_rate", 0.0),
                financial=item.get("financial_mismatches", 0),
                calls=item.get("provider_calls", 0),
                tokens=item.get("provider_tokens", 0),
                latency=item.get("elapsed_seconds", 0.0),
            )
        )
    lines.extend(["", "## Failures", ""])
    failures = [item for item in rows if not item.get("passed")]
    if not failures:
        lines.append("- None.")
    for item in failures:
        lines.append(f"- {item.get('ticker')}: {item.get('error') or item.get('status')}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-company risk dossier benchmark with runtime metrics.")
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "TSLA", "NVDA"])
    parser.add_argument("--provider", choices=["fake", "real"], default="fake")
    parser.add_argument("--news-limit", type=int, default=5)
    parser.add_argument("--risk-limit", type=int, default=6)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--md-out", default="")
    args = parser.parse_args()

    started = perf_counter()
    results = []
    print("== Real Company Dossier Benchmark ==")
    print(f"provider={args.provider} tickers={','.join(args.tickers)}")
    for ticker in args.tickers:
        print(f"\n-- {ticker.upper()} --")
        result = _run_ticker(ticker, args.provider, args.news_limit, args.risk_limit)
        results.append(result)
        status = "PASS" if result.get("passed") else "FAIL"
        print(
            f"{status} status={result.get('status')} evidence={result.get('evidence_items', '-')} "
            f"conflicts={result.get('conflicts', '-')} unsupported={result.get('unsupported_claims', '-')} "
            f"coverage={result.get('citation_coverage_rate', '-')}% elapsed={result.get('elapsed_seconds')}s"
        )
        if result.get("error"):
            print(f"  error={result['error']}")

    report = {
        "provider": args.provider,
        "total_tickers": len(results),
        "passed_tickers": len([item for item in results if item.get("passed")]),
        "elapsed_seconds": round(perf_counter() - started, 2),
        "results": results,
    }
    print("\n== Summary ==")
    print(f"passed={report['passed_tickers']}/{report['total_tickers']} elapsed={report['elapsed_seconds']}s")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"json={args.json_out}")
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(_markdown(report), encoding="utf-8")
        print(f"markdown={args.md_out}")

    if report["passed_tickers"] != report["total_tickers"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

