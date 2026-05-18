from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
from pydantic import BaseModel, Field

from dossier_agent.config import get_settings
from dossier_agent.models import ReviewAction, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.diagnostics import summarize_trace
from dossier_agent.services.data_sources import default_data_source_registry
from dossier_agent.services.llm import OpenAIClient
from dossier_agent.services.provider_cache import build_provider_cache_store, load_pricing_config
from dossier_agent.workflow import WorkflowService


SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
DEFAULT_SEC_USER_AGENT = "Dossier-Agent real-world eval contact@example.com"


class SecRealWorldTask(BaseModel):
    task_id: str
    company: str
    ticker: str
    cik: str | None = None
    ciks: list[str] = Field(default_factory=list)
    question: str
    required_memo_terms: list[str] = Field(default_factory=list)
    min_evidence_items: int = 6
    max_conflict_count: int = 0
    max_citation_issue_count: int = 0


class AnnualFact(BaseModel):
    metric: str
    tag: str
    value: float
    unit: str
    start: str
    end: str
    filed: str
    form: str


def _build_provider() -> OpenAIClient:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required for real-world provider tests.")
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
    )


def _load_tasks(path: Path) -> list[SecRealWorldTask]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [SecRealWorldTask.model_validate(item) for item in payload]


def _fetch_companyfacts(cik: str) -> dict[str, Any]:
    user_agent = os.getenv("SEC_USER_AGENT", DEFAULT_SEC_USER_AGENT)
    response = httpx.get(
        SEC_COMPANYFACTS_URL.format(cik=cik),
        headers={"User-Agent": user_agent},
        follow_redirects=True,
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()


def _duration_days(fact: dict[str, Any]) -> int:
    try:
        return (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days
    except Exception:
        return 0


def _annual_usd_facts(companyfacts: dict[str, Any], tag: str) -> list[dict[str, Any]]:
    tag_payload = companyfacts.get("facts", {}).get("us-gaap", {}).get(tag, {})
    facts = tag_payload.get("units", {}).get("USD", [])
    annual = [
        fact
        for fact in facts
        if fact.get("form") in {"10-K", "10-K/A"}
        and fact.get("fp") == "FY"
        and fact.get("start")
        and fact.get("end")
        and 330 <= _duration_days(fact) <= 380
    ]
    annual.sort(key=lambda fact: (fact.get("end", ""), fact.get("filed", "")), reverse=True)

    by_end: dict[str, dict[str, Any]] = {}
    for fact in annual:
        end = fact["end"]
        if end not in by_end or fact.get("filed", "") > by_end[end].get("filed", ""):
            by_end[end] = fact
    return sorted(by_end.values(), key=lambda fact: fact["end"], reverse=True)


def _latest_metric_pair(companyfacts: dict[str, Any], metric: str, candidate_tags: list[str]) -> list[AnnualFact]:
    for tag in candidate_tags:
        facts = _annual_usd_facts(companyfacts, tag)
        if len(facts) >= 2:
            return [
                AnnualFact(
                    metric=metric,
                    tag=tag,
                    value=float(fact["val"]),
                    unit="USD",
                    start=fact["start"],
                    end=fact["end"],
                    filed=fact.get("filed", ""),
                    form=fact.get("form", ""),
                )
                for fact in facts[:2]
            ]
    raise RuntimeError(f"Could not find two annual USD facts for {metric}.")


def _format_usd(value: float) -> str:
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:.3f} billion"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.3f} million"
    return f"${value:,.0f}"


def _trend(latest: AnnualFact, prior: AnnualFact) -> str:
    if prior.value == 0:
        return "not comparable because the prior value was zero"
    change = (latest.value - prior.value) / abs(prior.value) * 100
    direction = "increased" if change > 0 else "decreased" if change < 0 else "was flat"
    return f"{direction} {abs(change):.1f}%"


def _build_company_source(cik: str) -> SourceInput:
    companyfacts = _fetch_companyfacts(cik)
    entity_name = companyfacts.get("entityName", f"CIK {cik}")
    metrics = [
        _latest_metric_pair(
            companyfacts,
            "revenue",
            ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
        ),
        _latest_metric_pair(companyfacts, "net income", ["NetIncomeLoss"]),
        _latest_metric_pair(companyfacts, "operating income", ["OperatingIncomeLoss"]),
    ]

    lines = [
        f"Official SEC companyfacts source for {entity_name} (CIK {cik}).",
        f"Source URL: {SEC_COMPANYFACTS_URL.format(cik=cik)}.",
        "The following facts are annual 10-K USD XBRL facts pulled live from SEC companyfacts.",
    ]
    for latest, prior in metrics:
        lines.append(
            (
                f"{entity_name} {latest.metric} for the annual period ended {latest.end} was "
                f"{_format_usd(latest.value)}, compared with {_format_usd(prior.value)} for the annual period "
                f"ended {prior.end}; {latest.metric} {_trend(latest, prior)} versus the prior annual period. "
                f"The SEC XBRL tag used was {latest.tag}, latest filing date {latest.filed}."
            )
        )

    return SourceInput(type="text", label=f"SEC companyfacts - {entity_name}", content="\n\n".join(lines))


def _sources_for_task(task: SecRealWorldTask) -> list[SourceInput]:
    ciks = task.ciks or ([task.cik] if task.cik else [])
    if not ciks:
        raise RuntimeError(f"Task {task.task_id} does not define cik/ciks.")
    return default_data_source_registry().preview({"adapter": "sec_companyfacts", "ciks": ciks})


def _resolve_actions(state) -> list[ReviewAction]:
    return [
        ReviewAction(
            action_type="resolve_conflict",
            target_id=conflict.id,
            detail={
                "resolution": "keep_a",
                "user_rationale": "Real-world SEC suite requires explicit review of any detected conflict.",
            },
        )
        for conflict in state.conflicts
    ]


def _check_task(task: SecRealWorldTask, final_state, elapsed_seconds: float) -> dict[str, Any]:
    memo = final_state.final_memo.markdown if final_state.final_memo else ""
    checks = [
        {"name": "status_completed", "passed": final_state.status == "completed", "detail": f"status={final_state.status}"},
        {
            "name": "min_evidence_items",
            "passed": len(final_state.evidence_items) >= task.min_evidence_items,
            "detail": f"evidence_items={len(final_state.evidence_items)}",
        },
        {
            "name": "max_conflict_count",
            "passed": len(final_state.conflicts) <= task.max_conflict_count,
            "detail": f"conflicts={len(final_state.conflicts)}",
        },
        {
            "name": "citation_integrity",
            "passed": len(final_state.citation_issues) <= task.max_citation_issue_count,
            "detail": f"citation_issues={len(final_state.citation_issues)}",
        },
        {
            "name": "required_memo_terms",
            "passed": all(term.lower() in memo.lower() for term in task.required_memo_terms),
            "detail": ", ".join(task.required_memo_terms) or "(none)",
        },
    ]
    trace_summary = summarize_trace(final_state.llm_trace)
    return {
        "task_id": task.task_id,
        "passed": all(check["passed"] for check in checks),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "summary": {
            "status": final_state.status,
            "evidence_items": len(final_state.evidence_items),
            "conflicts": len(final_state.conflicts),
            "citation_issues": len(final_state.citation_issues),
            "completed_calls": trace_summary["completed_calls"],
            "fallback_rate": trace_summary["fallback_rate"],
            "avg_duration_ms": trace_summary["avg_duration_ms"],
        },
        "checks": checks,
        "sources": [
            {"label": source.label, "preview": source.content[:600]}
            for source in final_state.sources
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-world SEC companyfacts provider tests.")
    parser.add_argument("--tasks-file", default="real_world_set/sec_company_tasks.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    settings = get_settings()
    print("== SEC Real-World Provider Suite ==")
    print(
        f"model={settings.openai_model} profile={settings.provider_profile} "
        f"reasoning_effort={settings.openai_reasoning_effort or 'default'} "
        f"audit_reasoning_effort={settings.openai_audit_reasoning_effort or 'default'}"
    )

    tasks = _load_tasks(Path(args.tasks_file))
    if args.limit:
        tasks = tasks[: args.limit]

    results: list[dict[str, Any]] = []
    suite_started = perf_counter()
    for task in tasks:
        print(f"\n-- {task.task_id} --")
        started = perf_counter()
        try:
            workflow = WorkflowService(
                repo=InMemoryRunRepository(),
                llm=_build_provider(),
                conflict_judge_workers=get_settings().conflict_judge_workers,
            )
            state = workflow.create_run(task.question, _sources_for_task(task))
            final_state = workflow.resume_run(state.run_id, actions=_resolve_actions(state), approved=True)
            result = _check_task(task, final_state, perf_counter() - started)
        except Exception as exc:
            result = {
                "task_id": task.task_id,
                "passed": False,
                "elapsed_seconds": round(perf_counter() - started, 2),
                "summary": {"status": "failed", "error": str(exc)},
                "checks": [{"name": "exception", "passed": False, "detail": str(exc)}],
                "sources": [],
            }
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        summary = result["summary"]
        print(
            f"{status} evidence={summary.get('evidence_items', '-')} conflicts={summary.get('conflicts', '-')} "
            f"citation_issues={summary.get('citation_issues', '-')} elapsed={result['elapsed_seconds']}s"
        )
        for check in result["checks"]:
            marker = "ok" if check["passed"] else "bad"
            print(f"  [{marker}] {check['name']}: {check['detail']}")
        for source in result.get("sources", []):
            print(f"  source={source['label']}")
            print(f"    {source['preview'][:220]}")

    passed = len([result for result in results if result["passed"]])
    report = {
        "model": settings.openai_model,
        "provider_profile": settings.provider_profile,
        "reasoning_effort": settings.openai_reasoning_effort or "default",
        "audit_reasoning_effort": settings.openai_audit_reasoning_effort or "default",
        "total_tasks": len(results),
        "passed_tasks": passed,
        "elapsed_seconds": round(perf_counter() - suite_started, 2),
        "results": results,
    }
    print("\n== Summary ==")
    print(f"passed={passed}/{len(results)} elapsed={report['elapsed_seconds']}s")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved={args.json_out}")

    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
