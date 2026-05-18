from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field

from dossier_agent.config import get_settings
from dossier_agent.models import ReviewAction, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.diagnostics import summarize_trace
from dossier_agent.services.llm import OpenAIClient
from dossier_agent.services.provider_cache import build_provider_cache_store, load_pricing_config
from dossier_agent.workflow import WorkflowService


class AdversarialExpected(BaseModel):
    min_evidence_items: int = 1
    min_conflict_count: int = 0
    max_conflict_count: int | None = None
    max_citation_issue_count: int = 0
    required_memo_terms: list[str] = Field(default_factory=list)
    forbidden_memo_terms: list[str] = Field(default_factory=list)


class AdversarialTask(BaseModel):
    task_id: str
    question: str
    sources: list[SourceInput]
    expected: AdversarialExpected = Field(default_factory=AdversarialExpected)


def _load_tasks(base_path: Path) -> list[AdversarialTask]:
    tasks: list[AdversarialTask] = []
    for task_path in sorted(base_path.glob("task_*.json")):
        tasks.append(AdversarialTask.model_validate(json.loads(task_path.read_text(encoding="utf-8"))))
    if not tasks:
        raise RuntimeError(f"No adversarial tasks found in {base_path}")
    return tasks


def _build_provider() -> OpenAIClient:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required for real-provider adversarial tests.")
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


def _resolve_actions(state) -> list[ReviewAction]:
    actions: list[ReviewAction] = []
    for conflict in state.conflicts:
        actions.append(
            ReviewAction(
                action_type="resolve_conflict",
                target_id=conflict.id,
                detail={
                    "resolution": "keep_a",
                    "user_rationale": (
                        "Adversarial smoke policy keeps the first surfaced item so generation can be tested after "
                        "explicit human-style conflict resolution."
                    ),
                },
            )
        )
    return actions


def _check_task(task: AdversarialTask, final_state, elapsed_seconds: float) -> dict[str, Any]:
    memo = final_state.final_memo.markdown if final_state.final_memo else ""
    expected = task.expected
    evidence_by_id = {item.id: item for item in final_state.evidence_items}
    checks = [
        {
            "name": "status_completed",
            "passed": final_state.status == "completed",
            "detail": f"status={final_state.status}",
        },
        {
            "name": "min_evidence_items",
            "passed": len(final_state.evidence_items) >= expected.min_evidence_items,
            "detail": f"evidence_items={len(final_state.evidence_items)}",
        },
        {
            "name": "min_conflict_count",
            "passed": len(final_state.conflicts) >= expected.min_conflict_count,
            "detail": f"conflicts={len(final_state.conflicts)}",
        },
        {
            "name": "max_conflict_count",
            "passed": True if expected.max_conflict_count is None else len(final_state.conflicts) <= expected.max_conflict_count,
            "detail": f"conflicts={len(final_state.conflicts)}",
        },
        {
            "name": "citation_integrity",
            "passed": len(final_state.citation_issues) <= expected.max_citation_issue_count,
            "detail": f"citation_issues={len(final_state.citation_issues)}",
        },
        {
            "name": "required_memo_terms",
            "passed": all(term.lower() in memo.lower() for term in expected.required_memo_terms),
            "detail": ", ".join(expected.required_memo_terms) or "(none)",
        },
        {
            "name": "forbidden_memo_terms",
            "passed": not any(term.lower() in memo.lower() for term in expected.forbidden_memo_terms),
            "detail": ", ".join(expected.forbidden_memo_terms) or "(none)",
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
        "conflicts": [
            {
                "id": conflict.id,
                "item_a_id": conflict.item_a_id,
                "item_b_id": conflict.item_b_id,
                "claim_a": evidence_by_id[conflict.item_a_id].claim if conflict.item_a_id in evidence_by_id else "",
                "claim_b": evidence_by_id[conflict.item_b_id].claim if conflict.item_b_id in evidence_by_id else "",
                "reason": conflict.reason,
                "resolution": conflict.resolution,
            }
            for conflict in final_state.conflicts
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-provider adversarial workflow tests.")
    parser.add_argument("--tasks-dir", default="adversarial_set")
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N tasks.")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    settings = get_settings()
    print("== Adversarial Real Provider Suite ==")
    print(
        f"model={settings.openai_model} profile={settings.provider_profile} "
        f"reasoning_effort={settings.openai_reasoning_effort or 'default'} "
        f"audit_reasoning_effort={settings.openai_audit_reasoning_effort or 'default'}"
    )

    tasks = _load_tasks(Path(args.tasks_dir))
    if args.limit:
        tasks = tasks[: args.limit]

    results: list[dict[str, Any]] = []
    suite_started = perf_counter()
    for task in tasks:
        print(f"\n-- {task.task_id} --")
        workflow = WorkflowService(
            repo=InMemoryRunRepository(),
            llm=_build_provider(),
            conflict_judge_workers=get_settings().conflict_judge_workers,
        )
        started = perf_counter()
        try:
            state = workflow.create_run(task.question, task.sources)
            final_state = workflow.resume_run(state.run_id, actions=_resolve_actions(state), approved=True)
            result = _check_task(task, final_state, perf_counter() - started)
        except Exception as exc:
            result = {
                "task_id": task.task_id,
                "passed": False,
                "elapsed_seconds": round(perf_counter() - started, 2),
                "summary": {"status": "failed", "error": str(exc)},
                "checks": [{"name": "exception", "passed": False, "detail": str(exc)}],
                "conflicts": [],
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
        for conflict in result["conflicts"]:
            print(
                f"  conflict {conflict['id']}: {conflict['item_a_id']} vs {conflict['item_b_id']} "
                f"- {conflict['reason']}"
            )
            print(f"    A: {conflict['claim_a'][:180]}")
            print(f"    B: {conflict['claim_b'][:180]}")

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
