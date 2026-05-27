from __future__ import annotations

from dossier_agent.debate.schemas import ClaimForDebate, DebateArgument, DebateInput, EvidenceForDebate


def test_debate_schemas_are_json_valid() -> None:
    claim = ClaimForDebate(claim_id="claim_001", section="risk", claim_text="Tesla disclosed regulatory risk.", citation_ids=["ev1"], claim_type="regulatory")
    evidence = EvidenceForDebate(evidence_id="ev1", source_id="sec://tsla/10k", source_type="sec_10k", quote="risk quote", summary="risk summary", trust_level=1.0)
    debate_input = DebateInput(run_id="run1", memo_text="memo", claims=[claim], approved_evidence=[evidence])
    argument = DebateArgument(run_id="run1", round_id=1, agent_role="bull", claim_id="claim_001", stance="support", verdict="supported", argument="ok", evidence_ids=["ev1"])

    assert DebateInput.model_validate_json(debate_input.model_dump_json()).run_id == "run1"
    assert DebateArgument.model_validate_json(argument.model_dump_json()).evidence_ids == ["ev1"]
