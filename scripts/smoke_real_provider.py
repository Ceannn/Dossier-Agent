from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

from dossier_agent.config import get_settings
from dossier_agent.models import ReviewAction, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.diagnostics import summarize_trace
from dossier_agent.services.llm import OpenAIClient
from dossier_agent.services.provider_cache import build_provider_cache_store, load_pricing_config
from dossier_agent.workflow import WorkflowService


def main() -> None:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required for real-provider smoke testing.")

    llm = OpenAIClient(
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

    print("== Provider Config ==")
    print(
        f"model={settings.openai_model} profile={settings.provider_profile} "
        f"reasoning_effort={settings.openai_reasoning_effort or 'default'} "
        f"audit_reasoning_effort={settings.openai_audit_reasoning_effort or 'default'} "
        f"cache_items={settings.openai_response_cache_max_items} "
        f"conflict_workers={settings.conflict_judge_workers} "
        f"timeout={settings.openai_timeout_seconds}s retries={settings.openai_max_retries}"
    )

    print("== Connectivity ==")
    started = perf_counter()
    plan = llm.plan(
        "Should we be positive on Company X after its 2024 update?",
        (
            "Management Update: Company X reported revenue grew 15% in 2024 and operating margin improved to 18%.\n"
            "Analyst Note: revenue remained essentially flat in 2024 and margin improvement may not persist into 2025."
        ),
    )
    print(f"plan(): {round((perf_counter() - started) * 1000, 1)} ms -> {len(plan)} sub-question(s)")

    print("\n== Full Workflow ==")
    payload = json.loads((Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json").read_text(encoding="utf-8"))
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=llm, conflict_judge_workers=settings.conflict_judge_workers)
    question = payload["question"]
    sources = [SourceInput.model_validate(source) for source in payload["sources"]]

    started = perf_counter()
    state = workflow.create_run(question, sources)
    print(
        f"create_run(): status={state.status} step={state.current_step} "
        f"elapsed={round((perf_counter() - started), 2)}s evidence={len(state.evidence_items)} conflicts={len(state.conflicts)}"
    )

    actions = [
        ReviewAction(
            action_type="resolve_conflict",
            target_id=conflict.id,
            detail={
                "resolution": "keep_a",
                "user_rationale": "Smoke test prefers issuer-reported metrics when direct conflicts exist.",
            },
        )
        for conflict in state.conflicts
    ]

    started = perf_counter()
    final_state = workflow.resume_run(state.run_id, actions=actions, approved=True)
    print(
        f"resume_run(): status={final_state.status} step={final_state.current_step} "
        f"elapsed={round((perf_counter() - started), 2)}s citation_issues={len(final_state.citation_issues)}"
    )

    print("\n== Diagnostics ==")
    for event in final_state.llm_trace:
        duration = f"{event.duration_ms:.1f}ms" if event.duration_ms is not None else "-"
        print(
            f"{event.created_at.isoformat()} | {event.stage}/{event.operation} | "
            f"{event.status} | {duration} | fallback={event.fallback_used} | {event.detail}"
        )

    summary = summarize_trace(final_state.llm_trace)
    print("\n== Diagnostics Summary ==")
    print(
        f"health={summary['health']} completed_calls={summary['completed_calls']} "
        f"fallback_rate={summary['fallback_rate']}% avg_duration_ms={summary['avg_duration_ms']}"
    )
    if summary["slowest_call"]:
        slowest = summary["slowest_call"]
        print(
            f"slowest={slowest['stage']}/{slowest['operation']} "
            f"{slowest['duration_ms']}ms {slowest['detail']}"
        )

    print("\n== Memo Preview ==")
    if final_state.final_memo is not None:
        print(final_state.final_memo.markdown[:1600])
    else:
        print("No final memo generated.")


if __name__ == "__main__":
    main()
