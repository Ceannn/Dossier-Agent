from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


ClaimType = Literal["financial", "risk_factor", "news_event", "regulatory", "macro", "forward_looking", "general"]
DebateVerdict = Literal["supported", "weakly_supported", "unsupported", "contradicted", "needs_more_evidence"]
RepairAction = Literal["none", "rewrite_section", "request_more_evidence", "downgrade_confidence", "remove_claim", "block_publish"]
IssueTag = Literal[
    "strong_support",
    "weak_support",
    "overclaim",
    "phantom_citation",
    "unapproved_citation",
    "period_mismatch",
    "basis_mismatch",
    "metric_mismatch",
    "direction_mismatch",
    "stale_source",
    "source_conflict",
    "needs_more_evidence",
]


class ClaimForDebate(BaseModel):
    claim_id: str
    section: str
    claim_text: str
    citation_ids: list[str] = Field(default_factory=list)
    claim_type: ClaimType = "general"
    initial_confidence: float = 0.5


class EvidenceForDebate(BaseModel):
    evidence_id: str
    source_id: str
    source_type: str
    ticker: str | None = None
    quote: str
    summary: str
    review_status: Literal["approved"] = "approved"
    trust_level: float = 0.5
    published_at: str | None = None
    fiscal_year: int | None = None
    fiscal_period: str | None = None
    metric_family: str | None = None
    basis: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DebateInput(BaseModel):
    run_id: str
    memo_text: str
    claims: list[ClaimForDebate]
    approved_evidence: list[EvidenceForDebate]
    max_rounds: int = 2


class DebateArgument(BaseModel):
    run_id: str
    round_id: int
    agent_role: Literal["bull", "bear", "audit"]
    claim_id: str
    stance: Literal["support", "challenge", "audit", "rebuttal"]
    verdict: DebateVerdict
    argument: str
    evidence_ids: list[str]
    confidence_delta: float = 0.0
    issue_tags: list[IssueTag] = Field(default_factory=list)
    repair_action: RepairAction = "none"

    @field_validator("evidence_ids")
    @classmethod
    def evidence_ids_are_strings(cls, value: list[str]) -> list[str]:
        return [str(item) for item in value]


class DebateRound(BaseModel):
    run_id: str
    round_id: int
    arguments: list[DebateArgument]


class ClaimDebateVerdict(BaseModel):
    claim_id: str
    final_verdict: DebateVerdict
    final_confidence_delta: float
    blocking: bool
    reasons: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    challenging_evidence_ids: list[str] = Field(default_factory=list)
    repair_action: RepairAction


class DebateRevisionPlan(BaseModel):
    run_id: str
    actions: list[dict[str, Any]] = Field(default_factory=list)
    should_block_publish: bool = False
    should_regenerate: bool = False
    should_request_more_evidence: bool = False


class DebateOutput(BaseModel):
    run_id: str
    claims_reviewed: int
    rounds: list[DebateRound] = Field(default_factory=list)
    verdicts: list[ClaimDebateVerdict] = Field(default_factory=list)
    revision_plan: DebateRevisionPlan | None = None
    summary: str
    should_block_publish: bool
    should_regenerate: bool
    should_request_more_evidence: bool
