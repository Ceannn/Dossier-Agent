from __future__ import annotations

from dossier_agent.debate.audit_agent import AuditAgent
from dossier_agent.debate.bear_agent import BearAgent
from dossier_agent.debate.bull_agent import BullAgent
from dossier_agent.debate.schemas import ClaimForDebate, EvidenceForDebate


def _evidence(**updates) -> EvidenceForDebate:
    payload = {
        "evidence_id": "ev1",
        "source_id": "sec://tsla/companyfacts",
        "source_type": "sec_companyfacts",
        "quote": "Tesla operating cash flow declined in 2023.",
        "summary": "Operating cash flow declined in 2023.",
        "trust_level": 1.0,
        "fiscal_year": 2023,
        "metric_family": "cash_flow",
        "metadata": {"direction": "decline"},
    }
    payload.update(updates)
    return EvidenceForDebate(**payload)


def test_bull_agent_supports_claim_with_approved_evidence() -> None:
    claim = ClaimForDebate(claim_id="c1", section="financial", claim_text="Tesla cash flow declined in 2023.", citation_ids=["ev1"], claim_type="financial")
    arg = BullAgent().argue(run_id="run1", round_id=1, claim=claim, approved_evidence=[_evidence()])
    assert arg.verdict == "supported"
    assert arg.evidence_ids == ["ev1"]


def test_bull_agent_returns_needs_more_evidence_without_support() -> None:
    claim = ClaimForDebate(claim_id="c1", section="financial", claim_text="Tesla cash flow declined.", citation_ids=["missing"], claim_type="financial")
    arg = BullAgent().argue(run_id="run1", round_id=1, claim=claim, approved_evidence=[_evidence()])
    assert arg.verdict == "needs_more_evidence"


def test_bear_agent_detects_overclaim() -> None:
    claim = ClaimForDebate(claim_id="c1", section="regulatory", claim_text="Tesla is under confirmed severe regulatory enforcement action.", citation_ids=["ev1"], claim_type="regulatory")
    evidence = _evidence(source_type="news", quote="News reports potential regulatory review.", summary="Potential regulatory review.")
    arg = BearAgent().argue(run_id="run1", round_id=1, claim=claim, approved_evidence=[evidence])
    assert "overclaim" in arg.issue_tags
    assert arg.repair_action == "rewrite_section"


def test_bear_agent_detects_period_mismatch() -> None:
    claim = ClaimForDebate(claim_id="c1", section="financial", claim_text="Tesla cash flow declined in 2024.", citation_ids=["ev1"], claim_type="financial")
    arg = BearAgent().argue(run_id="run1", round_id=1, claim=claim, approved_evidence=[_evidence()])
    assert "period_mismatch" in arg.issue_tags


def test_bear_agent_detects_metric_mismatch() -> None:
    claim = ClaimForDebate(claim_id="c1", section="financial", claim_text="Tesla revenue declined in 2023.", citation_ids=["ev1"], claim_type="financial")
    arg = BearAgent().argue(run_id="run1", round_id=1, claim=claim, approved_evidence=[_evidence()])
    assert "metric_mismatch" in arg.issue_tags


def test_bear_agent_detects_direction_mismatch() -> None:
    claim = ClaimForDebate(claim_id="c1", section="financial", claim_text="Tesla cash flow increased in 2023.", citation_ids=["ev1"], claim_type="financial")
    arg = BearAgent().argue(run_id="run1", round_id=1, claim=claim, approved_evidence=[_evidence()])
    assert "direction_mismatch" in arg.issue_tags


def test_audit_agent_detects_phantom_citation() -> None:
    claim = ClaimForDebate(claim_id="c1", section="financial", claim_text="Tesla cash flow collapsed.", citation_ids=["missing"], claim_type="financial")
    arg = AuditAgent().argue(run_id="run1", round_id=1, claim=claim, approved_evidence=[_evidence()])
    assert "phantom_citation" in arg.issue_tags
    assert arg.repair_action == "block_publish"


def test_audit_agent_detects_unapproved_citation() -> None:
    claim = ClaimForDebate(claim_id="c1", section="financial", claim_text="Tesla cash flow.", citation_ids=["ev1"], claim_type="financial")
    peer_arg = BullAgent().argue(run_id="run1", round_id=1, claim=claim, approved_evidence=[_evidence()])
    bad_peer = peer_arg.model_copy(update={"evidence_ids": ["pending_ev"]})
    arg = AuditAgent().argue(run_id="run1", round_id=2, claim=claim, approved_evidence=[_evidence()], peer_arguments=[bad_peer])
    assert "unapproved_citation" in arg.issue_tags


def test_audit_agent_detects_uncited_claim() -> None:
    claim = ClaimForDebate(claim_id="c1", section="financial", claim_text="Tesla cash flow.", citation_ids=[], claim_type="financial")
    arg = AuditAgent().argue(run_id="run1", round_id=1, claim=claim, approved_evidence=[_evidence()])
    assert arg.verdict == "unsupported"
    assert arg.repair_action == "request_more_evidence"
