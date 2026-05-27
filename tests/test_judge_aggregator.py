from __future__ import annotations

from dossier_agent.debate.judge_aggregator import JudgeAggregator
from dossier_agent.debate.revision_planner import RevisionPlanner
from dossier_agent.debate.schemas import ClaimForDebate, DebateArgument


def test_judge_blocks_phantom_citation() -> None:
    claim = ClaimForDebate(claim_id="c1", section="financial", claim_text="Cash flow collapsed.", citation_ids=["missing"], claim_type="financial")
    arg = DebateArgument(run_id="run1", round_id=1, agent_role="audit", claim_id="c1", stance="audit", verdict="unsupported", argument="phantom", evidence_ids=[], issue_tags=["phantom_citation"], repair_action="block_publish")
    verdict = JudgeAggregator().aggregate([claim], [arg])[0]
    assert verdict.final_verdict == "contradicted"
    assert verdict.blocking is True
    assert verdict.repair_action == "block_publish"


def test_judge_marks_weak_when_bull_supports_but_bear_challenges() -> None:
    claim = ClaimForDebate(claim_id="c1", section="risk", claim_text="Severe action.", citation_ids=["ev1"], claim_type="regulatory")
    args = [
        DebateArgument(run_id="run1", round_id=1, agent_role="bull", claim_id="c1", stance="support", verdict="supported", argument="support", evidence_ids=["ev1"]),
        DebateArgument(run_id="run1", round_id=1, agent_role="bear", claim_id="c1", stance="challenge", verdict="weakly_supported", argument="overclaim", evidence_ids=["ev1"], issue_tags=["overclaim"], repair_action="rewrite_section"),
        DebateArgument(run_id="run1", round_id=1, agent_role="audit", claim_id="c1", stance="audit", verdict="supported", argument="valid", evidence_ids=["ev1"]),
    ]
    verdict = JudgeAggregator().aggregate([claim], args)[0]
    assert verdict.final_verdict == "weakly_supported"
    assert verdict.repair_action == "rewrite_section"


def test_revision_planner_generates_rewrite_section() -> None:
    claim = ClaimForDebate(claim_id="c1", section="regulatory_risk", claim_text="Severe action.", citation_ids=["ev1"], claim_type="regulatory")
    args = [
        DebateArgument(run_id="run1", round_id=1, agent_role="bear", claim_id="c1", stance="challenge", verdict="weakly_supported", argument="overclaim", evidence_ids=["ev1"], issue_tags=["overclaim"], repair_action="rewrite_section")
    ]
    verdict = JudgeAggregator().aggregate([claim], args)[0]
    plan = RevisionPlanner().plan("run1", [claim], [verdict])
    assert plan.should_regenerate is True
    assert plan.actions[0]["action"] == "rewrite_section"
