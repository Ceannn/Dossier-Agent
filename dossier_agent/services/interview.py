from __future__ import annotations

from dossier_agent.models import (
    ConfidenceBudgetReport,
    FlightRecorderReport,
    InterviewDemoBundle,
    InterviewPacket,
    MultiAgentReviewReport,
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


def build_interview_packet(
    *,
    actor_id: str,
    flight_recorder: FlightRecorderReport,
    confidence_budget: ConfidenceBudgetReport,
    failure_injection: dict,
    realistic_stress: dict | None = None,
    multi_agent_review: MultiAgentReviewReport | None = None,
) -> InterviewPacket:
    elevator_pitch = (
        "Dossier Agent is an evidence-governed research workflow: the LLM can draft, "
        "but every claim is constrained by typed evidence, citation gates, review decisions, "
        "flight-recorder replay metadata, failure injection, and a confidence budget."
    )
    talk_track = [
        "Start with the problem: RAG answers are easy to demo but hard to trust in real workflows.",
        "Show the run: sources become evidence items, conflicts are reviewed, and only approved evidence reaches generation.",
        "Open the Flight Recorder: each step has input/output hashes and a replay fingerprint for postmortems.",
        "Open the Confidence Budget: completed output can still be blocked if evidence/support/policy quality is weak.",
        "Run Multi-Agent Review Mode: bull, bear, and audit reviewers pressure-test the same approved evidence without taking over the workflow.",
        "Close with the harness stack: Context Compression Report, Privacy Guard, Queue Lease Reclaimer, Financial Fact Kernel, Agent Contract Harness, Evidence Firewall, Replay Harness, Red Team Harness, Memo Integrity Gate, and Agent Flight Recorder.",
        "Run Failure Injection: provider failures and hallucinated citations still complete without citation pollution.",
    ]
    architecture_bullets = [
        "Typed workflow state with Pydantic models: SourceInput, EvidenceItem, ConflictPair, ReviewDecision, ProviderCallRecord.",
        "LLM calls sit behind deterministic fallback contracts; model output is never the only control path.",
        "Trust layer includes citation integrity, evidence gaps, support matrix, policy-as-code checks, and low-confidence points.",
        "Provider operations are observable through cache status, token usage, estimated cost, duration, and per-stage summaries.",
        "Queue execution supports concurrency limits and duplicate active-job protection.",
        "Multi-agent mode is bounded: reviewer agents can critique, but cannot create facts or override evidence approval.",
        "Interview harnesses turn agent safety into runnable artifacts: compression ratios, privacy findings, queue reclaim reports, financial fact issues, contract violations, firewall findings, replay fingerprints, red-team pass rate, and integrity gate decisions.",
    ]
    demo_commands = [
        "python scripts/run_interview_demo.py --json-out /tmp/dossier_interview_demo.json --markdown-out /tmp/dossier_interview_demo.md",
        "python scripts/run_resilience_chaos.py --json-out /tmp/dossier_resilience_chaos_interview.json",
        "python scripts/run_realistic_stress_scenarios.py --json-out /tmp/dossier_realistic_stress_interview.json",
        "curl http://127.0.0.1:8000/api/runs/{run_id}/flight-recorder",
        "curl http://127.0.0.1:8000/api/runs/{run_id}/confidence-budget",
        "curl http://127.0.0.1:8000/api/runs/{run_id}/context-compression",
        "curl http://127.0.0.1:8000/api/runs/{run_id}/privacy-guard",
        "curl -X POST http://127.0.0.1:8000/api/runs/{run_id}/multi-agent-review",
        "curl http://127.0.0.1:8000/api/runs/{run_id}/evidence-firewall",
        "curl http://127.0.0.1:8000/api/runs/{run_id}/replay-harness",
        "curl http://127.0.0.1:8000/api/runs/{run_id}/memo-integrity-gate",
        "curl http://127.0.0.1:8000/api/runs/{run_id}/agent-contracts",
        "curl http://127.0.0.1:8000/api/runs/{run_id}/financial-facts",
        "curl -X POST http://127.0.0.1:8000/api/queue/reclaim-stale",
        "python scripts/run_red_team_harness.py --json-out /tmp/dossier_red_team_harness.json",
        "python scripts/run_agent_contract_harness.py --json-out /tmp/dossier_contract_harness.json",
    ]
    failure_passed = failure_injection.get("passed_profiles", 0)
    failure_total = failure_injection.get("total_profiles", 0)
    stress_summary = realistic_stress or {}
    acceptance_checks = [
        f"Failure injection passes {failure_passed}/{failure_total} degradation profiles.",
        f"Flight recorder replay fingerprint is {flight_recorder.replay_fingerprint}.",
        f"Confidence budget decision is {confidence_budget.decision} with score {confidence_budget.confidence_score}.",
        "Citation integrity remains a hard gate; phantom or unapproved citations are removed or blocked.",
    ]
    if multi_agent_review:
        acceptance_checks.append(
            f"Multi-agent review decision impact is {multi_agent_review.decision_impact} "
            f"with confidence delta {multi_agent_review.confidence_delta}."
        )
    if stress_summary:
        acceptance_checks.append(
            f"Realistic stress passes {stress_summary.get('passed_tasks', 0)}/{stress_summary.get('total_tasks', 0)} tasks."
        )
    known_limitations = [
        "Fake LLM mode is intentionally deterministic; real provider quality should be evaluated separately.",
        "Industry data adapters are shallow in some verticals; banks, pharma, and foreign issuers need deeper source packs.",
        "Google News RSS is headline/summary context, not full article extraction.",
        "Confidence score is an operational heuristic, not a statistical probability.",
        "Flight recorder hashes enable replay auditing, but full deterministic provider replay requires persisted provider responses.",
        "Replay Harness currently verifies state-level fingerprints; full provider-response replay needs persisted provider response bodies.",
    ]
    markdown_lines = [
        "# Dossier Agent Interview Packet",
        "",
        "## Elevator Pitch",
        elevator_pitch,
        "",
        "## Talk Track",
        *[f"{index}. {item}" for index, item in enumerate(talk_track, start=1)],
        "",
        "## Architecture Signals",
        *[f"- {item}" for item in architecture_bullets],
        "",
        "## Demo Commands",
        *[f"```bash\n{command}\n```" for command in demo_commands],
        "",
        "## Acceptance Checks",
        *[f"- {item}" for item in acceptance_checks],
    ]
    if multi_agent_review:
        role_lines = [
            f"- {review.role}: {len(review.findings)} finding(s), safe_to_use={review.safe_to_use}"
            for review in multi_agent_review.agents
        ]
        markdown_lines.extend(
            [
                "",
                "## Multi-Agent Review Mode",
                multi_agent_review.summary,
                "",
                *role_lines,
            ]
        )
    markdown_lines.extend(
        [
            "",
            "## Known Limitations",
            *[f"- {item}" for item in known_limitations],
        ]
    )
    return InterviewPacket(
        generated_by=actor_id,
        elevator_pitch=elevator_pitch,
        talk_track=talk_track,
        architecture_bullets=architecture_bullets,
        demo_commands=demo_commands,
        acceptance_checks=acceptance_checks,
        known_limitations=known_limitations,
        markdown="\n".join(markdown_lines).strip() + "\n",
        artifacts={
            "flight_recorder": flight_recorder.model_dump(mode="json"),
            "confidence_budget": confidence_budget.model_dump(mode="json"),
            "failure_injection": failure_injection,
            "realistic_stress": realistic_stress,
            "multi_agent_review": multi_agent_review.model_dump(mode="json") if multi_agent_review else None,
        },
    )
