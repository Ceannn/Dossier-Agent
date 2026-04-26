from __future__ import annotations

from time import perf_counter

from dossier_agent.models import BenchmarkReport, BenchmarkRunResult, ReviewAction, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.ops import build_provider_benchmark
from dossier_agent.workflow import WorkflowService


def run_benchmark_scenario(
    scenario_id: str,
    llm,
    question: str,
    sources: list[SourceInput],
    iterations: int = 1,
) -> BenchmarkRunResult:
    states = []
    started = perf_counter()
    for _ in range(iterations):
        workflow = WorkflowService(repo=InMemoryRunRepository(), llm=llm)
        state = workflow.create_run(question, sources)
        actions = [
            ReviewAction(
                action_type="resolve_conflict",
                target_id=conflict.id,
                detail={
                    "resolution": "keep_a",
                    "user_rationale": "Benchmark runner uses a deterministic keep_a resolution.",
                },
            )
            for conflict in state.conflicts
        ]
        final_state = workflow.resume_run(state.run_id, actions=actions, approved=True)
        states.append(final_state)
    elapsed = round(perf_counter() - started, 2)
    benchmark_row = build_provider_benchmark(states)[0]
    return BenchmarkRunResult(
        scenario_id=scenario_id,
        provider_mode=benchmark_row.provider_mode,
        provider_model=benchmark_row.provider_model,
        provider_profile=benchmark_row.provider_profile,
        iterations=iterations,
        total_elapsed_seconds=elapsed,
        benchmark_row=benchmark_row,
    )


def build_benchmark_report(
    question: str,
    sources: list[SourceInput],
    scenarios: list[tuple[str, object]],
    iterations: int = 1,
) -> BenchmarkReport:
    return BenchmarkReport(
        question=question,
        results=[
            run_benchmark_scenario(scenario_id, llm, question, sources, iterations=iterations)
            for scenario_id, llm in scenarios
        ],
    )
