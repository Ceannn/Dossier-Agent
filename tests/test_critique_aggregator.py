from __future__ import annotations

from dossier_agent.agents.critique_aggregator import aggregate_critiques
from dossier_agent.agents.schemas import Claim, ReviewerCritique


def test_critique_aggregator_blocks_contradicted_claim() -> None:
    claim = Claim(claim_id="claim_001", section="financial", claim_text="Revenue improved.", citation_ids=["E1"], claim_type="financial")
    critiques = [
        ReviewerCritique(run_id="run1", agent_role="bull", claim_id="claim_001", verdict="supported", evidence_ids=["E1"], critique="Supported.", confidence_delta=0.1, repair_action="none"),
        ReviewerCritique(run_id="run1", agent_role="bear", claim_id="claim_001", verdict="contradicted", evidence_ids=["E1"], critique="Contradicted by approved evidence.", confidence_delta=-0.5, repair_action="block_publish"),
        ReviewerCritique(run_id="run1", agent_role="audit", claim_id="claim_001", verdict="supported", evidence_ids=["E1"], critique="Citation approved.", confidence_delta=0.05, repair_action="none"),
    ]
    verdict = aggregate_critiques([claim], critiques)[0]
    assert verdict.final_verdict == "contradicted"
    assert verdict.blocking is True
    assert verdict.repair_action == "block_publish"
