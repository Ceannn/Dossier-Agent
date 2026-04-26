from __future__ import annotations

from dossier_agent.models import (
    InterviewDemoBundle,
    PromptEvalSuiteRecord,
    ProviderBenchmarkRow,
    RunEvent,
    RunState,
)
from dossier_agent.services.graph_trace import build_graph_trace
from dossier_agent.services.retrieval import retrieval_summary
from dossier_agent.services.support import build_claim_support_matrix


def _pick_best_run(states: list[RunState]) -> RunState | None:
    completed = [state for state in states if state.status == "completed" and state.final_memo is not None]
    if completed:
        completed.sort(key=lambda state: (len(state.conflicts), len(state.evidence_items)), reverse=True)
        return completed[0]
    active = [state for state in states if state.evidence_items]
    if active:
        active.sort(key=lambda state: (len(state.conflicts), len(state.evidence_items)), reverse=True)
        return active[0]
    return states[0] if states else None


def build_interview_demo_bundle(
    actor_id: str,
    states: list[RunState],
    events_by_run: dict[str, list[RunEvent]],
    provider_rows: list[ProviderBenchmarkRow],
    prompt_suite: PromptEvalSuiteRecord | None = None,
) -> InterviewDemoBundle:
    run = _pick_best_run(states)
    if run is None:
        raise ValueError("At least one run is required to build an interview demo bundle.")

    graph_nodes = build_graph_trace(run, events_by_run.get(run.run_id, []))
    support_matrix = (
        build_claim_support_matrix(run.run_id, run.final_memo.markdown, run.final_memo.evidence_appendix)
        if run.final_memo
        else None
    )
    prompt_summaries = prompt_suite.summaries if prompt_suite else []
    benchmark_lines = [
        f"- {row.provider_model}/{row.provider_profile}: completion {row.completion_rate:.1f}%, "
        f"fallback {row.avg_fallback_rate:.1f}%"
        for row in provider_rows[:4]
    ] or ["- No provider benchmark rows yet."]
    prompt_lines = [
        f"- {summary.prompt_name}: pass {summary.pass_rate:.1f}%, parse {summary.parse_success_rate:.1f}%"
        for summary in prompt_summaries
    ] or ["- Prompt suite has not been run yet."]
    graph_lines = [
        f"- {node.label}: {node.status}, {node.output_summary or 'no output summary'}"
        for node in graph_nodes
    ]
    conflict_lines = [
        f"- {conflict.id}: {conflict.reason} ({conflict.resolution})"
        for conflict in run.conflicts[:5]
    ] or ["- No conflicts detected in selected exemplar."]

    markdown = "\n".join(
        [
            "# Dossier Agent Interview Demo Bundle",
            "",
            "## Positioning",
            "This is not a RAG chatbot. RAG is the recall layer; evidence governance is the product.",
            "",
            "## Exemplar Run",
            f"- Run ID: {run.run_id}",
            f"- Question: {run.question}",
            f"- Evidence items: {len(run.evidence_items)}",
            f"- Conflicts: {len(run.conflicts)}",
            f"- Review stage: {run.review_stage}",
            f"- Retrieval: {retrieval_summary(run.retrieval_report)}",
            "",
            "## Agent Graph",
            *graph_lines,
            "",
            "## Conflict Cards",
            *conflict_lines,
            "",
            "## Provider Benchmark",
            *benchmark_lines,
            "",
            "## Claim Support Matrix",
            (
                f"- Claims: {support_matrix.total_claims}, avg support: {support_matrix.avg_support_score}, "
                f"strong/partial/weak/unsupported: {support_matrix.strong_count}/"
                f"{support_matrix.partial_count}/{support_matrix.weak_count}/{support_matrix.unsupported_count}"
                if support_matrix
                else "- Support matrix requires a completed memo."
            ),
            "",
            "## Prompt Quality Eval",
            *prompt_lines,
            "",
            "## Memo Preview",
            (run.final_memo.markdown[:1800] if run.final_memo else "Memo is not generated yet."),
        ]
    )
    return InterviewDemoBundle(
        generated_by=actor_id,
        title="Dossier Agent Interview Demo Bundle",
        markdown=markdown,
        artifacts={
            "run_id": run.run_id,
            "graph_trace": [node.model_dump(mode="json") for node in graph_nodes],
            "retrieval_report": run.retrieval_report.model_dump(mode="json") if run.retrieval_report else None,
            "support_matrix": support_matrix.model_dump(mode="json") if support_matrix else None,
            "provider_benchmark": [row.model_dump(mode="json") for row in provider_rows],
            "prompt_eval": prompt_suite.model_dump(mode="json") if prompt_suite else None,
        },
    )
