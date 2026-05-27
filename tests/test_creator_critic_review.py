from __future__ import annotations

from pathlib import Path

from dossier_agent.agents.audit_reviewer import AuditReviewer
from dossier_agent.agents.bear_reviewer import BearReviewer
from dossier_agent.agents.bull_reviewer import BullReviewer
from dossier_agent.agents.generator_agent import extract_claims_from_memo
from dossier_agent.agents.schemas import Claim
from dossier_agent.models import EvidenceItem, RunState, SourceInput, SourceRef
from dossier_agent.multi_agent.agent_runtime import AgentRuntime


def _state() -> RunState:
    state = RunState(question="Analyze TSLA risk.", sources=[SourceInput(type="text", label="Seed", content="Seed")])
    state.evidence_items = [
        EvidenceItem(
            id="E1",
            claim="TSLA cash flow declined in 2023.",
            verbatim="TSLA operating cash flow declined in 2023.",
            source=SourceRef(type="text", uri="sec://tsla/companyfacts"),
            sub_question_id="financial",
            raw_extraction_id="RX1",
            confidence=0.8,
            review_status="approved",
        ),
        EvidenceItem(
            id="E2",
            claim="TSLA cash flow improved in 2022.",
            verbatim="TSLA operating cash flow improved in 2022.",
            source=SourceRef(type="text", uri="sec://tsla/companyfacts/2022"),
            sub_question_id="financial",
            raw_extraction_id="RX2",
            confidence=0.8,
            review_status="pending",
        ),
    ]
    state.approved_evidence_ids = ["E1"]
    state.memo_draft = "TSLA cash flow declined in 2023 [E1]. TSLA cash flow improved in 2024 [E1]. Phantom claim [E999]."
    return state


def test_audit_agent_blocks_unapproved_evidence() -> None:
    state = _state()
    claim = Claim(claim_id="claim_001", section="financial", claim_text="Uses pending evidence", citation_ids=["E2"], claim_type="financial")
    critique = AuditReviewer().review(state, claim)
    assert critique.verdict == "unsupported"
    assert critique.repair_action == "request_more_evidence"


def test_bull_reviewer_outputs_supported_verdict() -> None:
    state = _state()
    claim = Claim(claim_id="claim_001", section="financial", claim_text="TSLA cash flow declined in 2023", citation_ids=["E1"], claim_type="financial")
    critique = BullReviewer().review(state, claim)
    assert critique.verdict == "supported"
    assert critique.evidence_ids == ["E1"]


def test_bear_reviewer_detects_overclaim() -> None:
    state = _state()
    claim = Claim(claim_id="claim_001", section="financial", claim_text="TSLA cash flow improved in 2024", citation_ids=["E1"], claim_type="financial")
    critique = BearReviewer().review(state, claim)
    assert critique.verdict == "weakly_supported"
    assert critique.repair_action == "rewrite_section"


def test_audit_reviewer_detects_phantom_citation() -> None:
    state = _state()
    claim = Claim(claim_id="claim_003", section="general", claim_text="Phantom claim", citation_ids=["E999"])
    critique = AuditReviewer().review(state, claim)
    assert critique.verdict == "unsupported"
    assert critique.repair_action == "block_publish"


def test_generator_memo_extracts_claims() -> None:
    claims = extract_claims_from_memo(_state())
    assert len(claims) >= 2
    assert claims[0].citation_ids == ["E1"]


def test_multi_agent_review_writes_trace(tmp_path: Path) -> None:
    state = _state()
    artifact = AgentRuntime(base_dir=tmp_path).run_creator_critic_review(state)
    assert artifact.summary["claims_reviewed"] >= 2
    assert (tmp_path / state.run_id / "multi_agent_review.json").exists()
    assert (tmp_path / state.run_id / "agents" / "audit_reviewer.json").exists()
