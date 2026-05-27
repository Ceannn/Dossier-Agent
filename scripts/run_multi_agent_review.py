from __future__ import annotations

import argparse
import json
from pathlib import Path

from dossier_agent.models import EvidenceItem, RunState, SourceInput, SourceRef
from dossier_agent.multi_agent.agent_runtime import AgentRuntime


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evidence-bound multi-agent creator-critic review.")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--query", default="Analyze Tesla 2023 cash flow and regulatory risks")
    parser.add_argument("--ticker", default="TSLA")
    args = parser.parse_args()

    if args.run_id and Path(f"runs/{args.run_id}/multi_agent_review.json").exists():
        payload = json.loads(Path(f"runs/{args.run_id}/multi_agent_review.json").read_text(encoding="utf-8"))
    else:
        state = _fixture_state(args.query, args.ticker, run_id=args.run_id or None)
        runtime = AgentRuntime()
        runtime.run_supervisor_workflow(state, ticker=args.ticker)
        artifact = runtime.run_creator_critic_review(state)
        payload = artifact.model_dump(mode="json")

    summary = payload.get("summary", {})
    revision = payload.get("revision_plan", {})
    critiques = payload.get("critiques", [])
    bull_supported = len([item for item in critiques if item.get("agent_role") == "bull" and item.get("verdict") == "supported"])
    bear_weak = len([item for item in critiques if item.get("agent_role") == "bear" and item.get("verdict") in {"weakly_supported", "contradicted"}])
    audit_unsupported = len([item for item in critiques if item.get("agent_role") == "audit" and item.get("verdict") == "unsupported"])

    print("Multi-Agent Review")
    print(f"Claims reviewed: {summary.get('claims_reviewed', 0)}")
    print(f"Bull supported: {bull_supported}")
    print(f"Bear weak/contradict: {bear_weak}")
    print(f"Audit unsupported: {audit_unsupported}")
    print("")
    print("Revision Plan:")
    actions = revision.get("actions", [])
    for action_name in ["request_more_evidence", "rewrite_section", "block_publish"]:
        if action_name == "block_publish":
            print(f"- block_publish: {str(revision.get('should_block_publish', False)).lower()}")
        else:
            print(f"- {action_name}: {len([item for item in actions if item.get('action') == action_name])}")
    print("")
    print(f"Trace saved: runs/{payload['run_id']}/multi_agent_review.json")


def _fixture_state(query: str, ticker: str, run_id: str | None = None) -> RunState:
    state = RunState(
        run_id=run_id or "demo_multi_agent_run",
        question=query,
        sources=[SourceInput(type="text", label=f"{ticker} fixture", content=f"{ticker} fixture source", metadata={"ticker": ticker})],
    )
    state.evidence_items = [
        EvidenceItem(
            id="E1",
            claim=f"{ticker} operating cash flow declined in 2023.",
            verbatim=f"Official SEC evidence: {ticker} operating cash flow declined in 2023 due to working capital pressure.",
            source=SourceRef(type="text", uri=f"sec://{ticker.lower()}/companyfacts"),
            sub_question_id="financial",
            raw_extraction_id="RX1",
            confidence=0.86,
            review_status="approved",
            metadata={"official_source": True, "source_type": "sec_companyfacts"},
        ),
        EvidenceItem(
            id="E2",
            claim=f"{ticker} disclosed regulatory risks related to autonomous driving.",
            verbatim=f"Item 1A risk factors disclose regulatory risks related to autonomous driving and safety investigations for {ticker}.",
            source=SourceRef(type="text", uri=f"sec://{ticker.lower()}/10k"),
            sub_question_id="risk",
            raw_extraction_id="RX2",
            confidence=0.82,
            review_status="approved",
            metadata={"official_source": True, "source_type": "sec_10k"},
        ),
    ]
    state.approved_evidence_ids = ["E1", "E2"]
    state.memo_draft = f"{ticker} operating cash flow declined in 2023 [E1]. {ticker} regulatory risk increased due to autonomous driving scrutiny [E2]."
    return state


if __name__ == "__main__":
    main()
