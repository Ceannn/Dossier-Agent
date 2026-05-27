from __future__ import annotations

import argparse

from dossier_agent.debate.debate_runtime import DebateRuntime, demo_debate_input
from dossier_agent.debate.trace import DebateTraceWriter


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evidence-bound Bull/Bear/Audit multi-agent debate.")
    parser.add_argument("--run-id", default="demo_multi_agent_debate")
    args = parser.parse_args()

    cached = DebateTraceWriter().read(args.run_id)
    output = cached or DebateRuntime().run(demo_debate_input(args.run_id))
    counts = {label: len([verdict for verdict in output.verdicts if verdict.final_verdict == label]) for label in ["supported", "weakly_supported", "unsupported", "contradicted"]}
    bull_supported = len([arg for round_ in output.rounds for arg in round_.arguments if arg.agent_role == "bull" and arg.verdict == "supported"])
    bear_challenges = len([arg for round_ in output.rounds for arg in round_.arguments if arg.agent_role == "bear" and arg.verdict in {"weakly_supported", "contradicted", "needs_more_evidence"}])
    audit_findings = len([arg for round_ in output.rounds for arg in round_.arguments if arg.agent_role == "audit" and arg.verdict != "supported"])
    actions = output.revision_plan.actions if output.revision_plan else []

    print("Evidence-Bound Multi-Agent Debate")
    print(f"Run ID: {output.run_id}")
    print("")
    print(f"Claims reviewed: {output.claims_reviewed}")
    print(f"Rounds: {len(output.rounds)}")
    print("")
    print(f"Bull supported: {bull_supported}")
    print(f"Bear challenges: {bear_challenges}")
    print(f"Audit findings: {audit_findings}")
    print("")
    print("Final verdicts:")
    for label in ["supported", "weakly_supported", "unsupported", "contradicted"]:
        print(f"- {label}: {counts[label]}")
    print("")
    print("Revision Plan:")
    print(f"- rewrite_section: {len([item for item in actions if item.get('action') == 'rewrite_section'])}")
    print(f"- request_more_evidence: {len([item for item in actions if item.get('action') == 'request_more_evidence'])}")
    print(f"- block_publish: {str(output.should_block_publish).lower()}")
    print("")
    print(f"Trace:\nruns/{output.run_id}/multi_agent_debate.json")


if __name__ == "__main__":
    main()
