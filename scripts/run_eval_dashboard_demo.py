from __future__ import annotations

import argparse
import json
from pathlib import Path

from dossier_agent.models import ReviewAction, SourceInput
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.fake_llm import FakeLLMClient
from dossier_agent.workflow import WorkflowService


def _load_sources() -> tuple[str, list[SourceInput]]:
    payload = json.loads((Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json").read_text(encoding="utf-8"))
    return payload["question"], [SourceInput.model_validate(item) for item in payload["sources"]]


def _resolve_actions(state) -> list[ReviewAction]:
    return [
        ReviewAction(
            action_type="resolve_conflict",
            target_id=conflict.id,
            detail={
                "resolution": "keep_a",
                "user_rationale": "Use the primary issuer evidence for the flagship eval demo.",
            },
        )
        for conflict in state.conflicts
    ]


def run_demo() -> dict:
    question, sources = _load_sources()
    workflow = WorkflowService(
        repo=InMemoryRunRepository(),
        llm=FakeLLMClient(),
        conflict_judge_workers=2,
        repair_max_rounds=1,
    )
    review_state = workflow.create_run(question, sources)
    final_state = workflow.resume_run(review_state.run_id, _resolve_actions(review_state), approved=True)
    return {
        "run_id": final_state.run_id,
        "research_plan": [item.model_dump(mode="json") for item in final_state.research_plan],
        "tool_invocations": [item.model_dump(mode="json") for item in final_state.tool_invocations],
        "gap_repair_attempts": [item.model_dump(mode="json") for item in final_state.gap_repair_attempts],
        "claim_verification": final_state.claim_verification.model_dump(mode="json") if final_state.claim_verification else None,
        "eval_dashboard": final_state.eval_dashboard.model_dump(mode="json") if final_state.eval_dashboard else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the flagship eval dashboard demo.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a short text summary.")
    args = parser.parse_args()
    result = run_demo()
    if args.json:
        print(json.dumps(result, indent=2))
        return
    dashboard = result["eval_dashboard"] or {}
    print("Dossier Agent Eval Dashboard Demo")
    print(f"run_id={result['run_id']}")
    print(f"research_dimensions={len(result['research_plan'])}")
    print(f"repair_attempts={len(result['gap_repair_attempts'])}")
    print(f"unsupported_claims={dashboard.get('unsupported_claim_count', 0)}")
    print(f"conflicts={dashboard.get('conflict_count', 0)} unresolved={dashboard.get('unresolved_conflict_count', 0)}")
    print(f"replay_fingerprint={dashboard.get('replay_fingerprint', '')}")


if __name__ == "__main__":
    main()

