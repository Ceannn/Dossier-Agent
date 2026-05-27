from __future__ import annotations

import argparse

from dossier_agent.models import EvidenceItem, RunState, SourceInput, SourceRef
from dossier_agent.multi_agent.agent_runtime import AgentRuntime


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local multi-agent Dossier Agent demo.")
    parser.add_argument("--query", default="Analyze Tesla 2023 cash flow and regulatory risks")
    parser.add_argument("--ticker", default="TSLA")
    args = parser.parse_args()

    state = _fixture_state(args.query, args.ticker)
    runtime = AgentRuntime()
    runtime.run_supervisor_workflow(state, ticker=args.ticker)
    review = runtime.run_creator_critic_review(state)
    dispatch = state.runtime_artifacts["supervisor_dispatch"]

    print("Supervisor Workflow")
    print(f"Intent: {dispatch['intent']}")
    print(f"Assigned agents: {', '.join(dispatch['assigned_agents'])}")
    print(f"Messages created: {dispatch['messages_created']}")
    print(f"Completed: {str(dispatch['completed']).lower()}")
    print("")
    print("Creator-Critic Review")
    print(f"Claims reviewed: {review.summary['claims_reviewed']}")
    print(f"Unsupported claims: {review.summary['unsupported_claims']}")
    print(f"Weakly supported claims: {review.summary['weakly_supported_claims']}")
    print(f"Contradicted claims: {review.summary['contradicted_claims']}")
    print("")
    print("Revision Plan")
    print(review.revision_plan.summary)
    print(f"Trace saved: runs/{state.run_id}/multi_agent_review.json")


def _fixture_state(query: str, ticker: str) -> RunState:
    state = RunState(
        run_id="demo_supervisor_multi_agent_run",
        question=query,
        sources=[SourceInput(type="text", label=f"{ticker} fixture", content=f"{ticker} approved evidence fixture.", metadata={"ticker": ticker})],
    )
    state.evidence_items = [
        EvidenceItem(
            id="E1",
            claim=f"{ticker} operating cash flow declined in 2023.",
            verbatim=f"Official SEC companyfacts evidence says {ticker} operating cash flow declined in 2023 due to working capital pressure.",
            source=SourceRef(type="text", uri=f"sec://{ticker.lower()}/companyfacts"),
            source_lineage=[f"sec://{ticker.lower()}/companyfacts", "cash_flow_2023"],
            review_status="approved",
            citation_constraints={"must_cite_evidence_id": "E1"},
            confidence=0.86,
            sub_question_id="financial",
            raw_extraction_id="RX1",
            metadata={"official_source": True, "source_type": "sec_companyfacts"},
        ),
        EvidenceItem(
            id="E2",
            claim=f"{ticker} discloses regulatory risks related to autonomous driving.",
            verbatim=f"Item 1A risk factors disclose regulatory risks related to autonomous driving and safety investigations for {ticker}.",
            source=SourceRef(type="text", uri=f"sec://{ticker.lower()}/10k"),
            source_lineage=[f"sec://{ticker.lower()}/10k", "Item 1A"],
            review_status="approved",
            citation_constraints={"must_cite_evidence_id": "E2"},
            confidence=0.82,
            sub_question_id="risk",
            raw_extraction_id="RX2",
            metadata={"official_source": True, "source_type": "sec_10k"},
        ),
        EvidenceItem(
            id="E3",
            claim=f"Recent {ticker} headlines show negative sentiment around regulatory scrutiny.",
            verbatim=f"Recent news headlines show negative sentiment around regulatory scrutiny for {ticker}.",
            source=SourceRef(type="text", uri=f"news://{ticker.lower()}/regulatory"),
            source_lineage=[f"news://{ticker.lower()}/regulatory"],
            review_status="approved",
            citation_constraints={"must_cite_evidence_id": "E3"},
            confidence=0.7,
            sub_question_id="news",
            raw_extraction_id="RX3",
            metadata={"source_type": "news", "published_at": "2024-02-12"},
        ),
    ]
    state.approved_evidence_ids = ["E1", "E2", "E3"]
    state.memo_draft = (
        f"{ticker} operating cash flow declined in 2023 [E1]. "
        f"{ticker} regulatory risk increased due to autonomous driving scrutiny [E2]. "
        f"Recent headlines are negative around regulatory scrutiny [E3]."
    )
    return state


if __name__ == "__main__":
    main()
