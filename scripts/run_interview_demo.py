from __future__ import annotations

import argparse
import json
from pathlib import Path

from dossier_agent.models import ReviewAction, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.confidence import build_confidence_budget_report
from dossier_agent.services.failure_injection import run_failure_injection_demo
from dossier_agent.services.fake_llm import FakeLLMClient
from dossier_agent.services.flight_recorder import build_flight_recorder_report
from dossier_agent.services.interview import build_interview_packet
from dossier_agent.services.multi_agent_review import build_multi_agent_review_report
from dossier_agent.workflow import WorkflowService


def _load_demo_payload() -> tuple[str, list[SourceInput]]:
    payload = json.loads((Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json").read_text(encoding="utf-8"))
    return payload["question"], [SourceInput.model_validate(item) for item in payload["sources"]]


def _resolve_actions(state) -> list[ReviewAction]:
    return [
        ReviewAction(
            action_type="resolve_conflict",
            target_id=conflict.id,
            detail={
                "resolution": "keep_a",
                "user_rationale": "Interview demo prefers the primary management source while preserving the conflict record.",
            },
        )
        for conflict in state.conflicts
    ]


def _run_demo() -> dict:
    question, sources = _load_demo_payload()
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient(), conflict_judge_workers=2)
    review_state = workflow.create_run(question, sources)
    blocked_budget = build_confidence_budget_report(review_state)
    final_state = workflow.resume_run(review_state.run_id, actions=_resolve_actions(review_state), approved=True)
    flight_recorder = build_flight_recorder_report(final_state)
    confidence_budget = build_confidence_budget_report(final_state)
    multi_agent_review = build_multi_agent_review_report(final_state)
    failure_injection = run_failure_injection_demo()
    packet = build_interview_packet(
        actor_id="interview-demo",
        flight_recorder=flight_recorder,
        confidence_budget=confidence_budget,
        failure_injection=failure_injection.model_dump(mode="json"),
        multi_agent_review=multi_agent_review,
    )
    return {
        "run": final_state.model_dump(mode="json"),
        "blocked_confidence_budget": blocked_budget.model_dump(mode="json"),
        "flight_recorder": flight_recorder.model_dump(mode="json"),
        "confidence_budget": confidence_budget.model_dump(mode="json"),
        "multi_agent_review": multi_agent_review.model_dump(mode="json"),
        "failure_injection": failure_injection.model_dump(mode="json"),
        "interview_packet": packet.model_dump(mode="json"),
    }


def _markdown(report: dict) -> str:
    run = report["run"]
    flight = report["flight_recorder"]
    budget = report["confidence_budget"]
    multi_agent = report["multi_agent_review"]
    blocked = report["blocked_confidence_budget"]
    failure = report["failure_injection"]
    packet = report["interview_packet"]
    lines = [
        "# Dossier Agent Interview Demo",
        "",
        "## Elevator Pitch",
        "",
        packet["elevator_pitch"],
        "",
        "## Talk Track",
        "",
        *[f"{index}. {item}" for index, item in enumerate(packet["talk_track"], start=1)],
        "",
        "## Scenario",
        "",
        f"- Question: {run['question']}",
        f"- Final status: `{run['status']}`",
        f"- Evidence items: {len(run['evidence_items'])}",
        f"- Conflicts detected: {len(run['conflicts'])}",
        f"- Citation issues: {len(run['citation_issues'])}",
        "",
        "## Agent Flight Recorder",
        "",
        f"- Replay fingerprint: `{flight['replay_fingerprint']}`",
        f"- Question hash: `{flight['question_hash']}`",
        f"- Source hash: `{flight['source_hash']}`",
        f"- Fallback steps: {flight['summary']['fallback_step_count']}",
        "",
        "| Step | Status | Fallback | Input Hash | Output Hash | Output |",
        "|---|---:|---:|---|---|---|",
    ]
    for step in flight["steps"]:
        lines.append(
            f"| {step['label']} | {step['status']} | {step['fallback_used']} | "
            f"`{step['input_hash']}` | `{step['output_hash']}` | {step['output_summary']} |"
        )
    lines.extend(
        [
            "",
            "## Confidence Budget",
            "",
            f"- Before review decision: `{blocked['decision']}` score={blocked['confidence_score']}",
            f"- After review decision: `{budget['decision']}` score={budget['confidence_score']}",
            f"- Safe to publish: `{budget['safe_to_publish']}`",
            "",
            "| Component | Score | Weight | Status | Detail |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for component in budget["components"]:
        lines.append(
            f"| {component['label']} | {component['score']} | {component['weight']} | "
            f"{component['status']} | {component['detail']} |"
        )
    lines.extend(
        [
            "",
            "## Multi-Agent Review Mode",
            "",
            f"- Decision impact: `{multi_agent['decision_impact']}`",
            f"- Confidence delta: {multi_agent['confidence_delta']}",
            "",
            "| Reviewer | Safe To Use | Findings | Violations |",
            "|---|---:|---:|---:|",
        ]
    )
    for agent in multi_agent["agents"]:
        lines.append(
            f"| {agent['role']} | {agent['safe_to_use']} | {len(agent['findings'])} | "
            f"{len(agent['violations'])} |"
        )
    lines.extend(
        [
            "",
            "## Failure Injection Harness",
            "",
            f"- Passed profiles: {failure['passed_profiles']}/{failure['total_profiles']}",
            "",
            "| Profile | Passed | Status | Fallbacks | Citation Issues |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for result in failure["results"]:
        summary = result["summary"]
        lines.append(
            f"| {result['profile']} | {result['passed']} | {summary.get('status')} | "
            f"{summary.get('fallback_count', '-')} | {summary.get('citation_issues', '-')} |"
        )
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a compact interview demo report.")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--markdown-out", default="/tmp/dossier_interview_demo.md")
    args = parser.parse_args()

    report = _run_demo()
    markdown = _markdown(report)
    Path(args.markdown_out).write_text(markdown, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("== Interview Demo ==")
    print(f"run_id={report['run']['run_id']}")
    print(f"flight_replay_fingerprint={report['flight_recorder']['replay_fingerprint']}")
    print(
        f"confidence={report['confidence_budget']['confidence_score']} "
        f"decision={report['confidence_budget']['decision']}"
    )
    print(
        "multi_agent_review="
        f"{report['multi_agent_review']['decision_impact']} "
        f"delta={report['multi_agent_review']['confidence_delta']}"
    )
    print(
        "failure_injection="
        f"{report['failure_injection']['passed_profiles']}/{report['failure_injection']['total_profiles']}"
    )
    print(f"markdown={args.markdown_out}")
    if args.json_out:
        print(f"json={args.json_out}")


if __name__ == "__main__":
    main()
