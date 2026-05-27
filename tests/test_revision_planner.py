from __future__ import annotations

from dossier_agent.agents.revision_planner import build_revision_plan
from dossier_agent.agents.schemas import AggregatedVerdict, Claim


def test_revision_planner_requests_more_evidence() -> None:
    claim = Claim(claim_id="claim_001", section="financial", claim_text="TSLA 2023 operating cash flow declined.", citation_ids=[], claim_type="financial")
    verdict = AggregatedVerdict(
        claim_id="claim_001",
        final_verdict="unsupported",
        confidence_delta=-0.5,
        repair_action="request_more_evidence",
        blocking=True,
        reasons=["No citation."],
        reviewer_votes=[],
    )
    plan = build_revision_plan("run1", [claim], [verdict])
    assert plan.should_request_more_evidence is True
    assert plan.should_block_publish is True
    assert plan.actions[0]["target_tools"] == ["sec_companyfacts"]
