from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentMessage(BaseModel):
    message_id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str
    from_agent: str
    to_agent: str
    task_type: str
    payload: dict[str, Any]
    depends_on: list[str] = Field(default_factory=list)
    status: Literal["pending", "running", "completed", "failed"] = "pending"
    created_at: str = Field(default_factory=iso_now)


class AgentTaskResult(BaseModel):
    run_id: str
    agent_name: str
    task_type: str
    status: Literal["success", "failed"]
    output: dict[str, Any]
    evidence_ids: list[str] = Field(default_factory=list)
    error: str | None = None
    latency_ms: float = 0.0
    input_hash: str
    output_hash: str


class Claim(BaseModel):
    claim_id: str
    section: str
    claim_text: str
    citation_ids: list[str] = Field(default_factory=list)
    claim_type: Literal["financial", "risk_factor", "news", "regulatory", "macro", "general"] = "general"
    confidence: float = 0.5


class ReviewerCritique(BaseModel):
    run_id: str
    agent_role: Literal["bull", "bear", "audit"]
    claim_id: str
    verdict: Literal["supported", "weakly_supported", "unsupported", "contradicted", "needs_more_evidence"]
    evidence_ids: list[str]
    critique: str
    confidence_delta: float
    repair_action: Literal["none", "rewrite_section", "request_more_evidence", "downgrade_confidence", "remove_claim", "block_publish"]

    @field_validator("evidence_ids")
    @classmethod
    def audit_evidence_can_be_empty_only_for_unsupported(cls, value: list[str]) -> list[str]:
        return value


class AggregatedVerdict(BaseModel):
    claim_id: str
    final_verdict: Literal["supported", "weakly_supported", "unsupported", "contradicted", "needs_more_evidence"]
    confidence_delta: float
    repair_action: Literal["none", "rewrite_section", "request_more_evidence", "downgrade_confidence", "remove_claim", "block_publish"]
    blocking: bool
    reasons: list[str] = Field(default_factory=list)
    reviewer_votes: list[ReviewerCritique] = Field(default_factory=list)


class RevisionPlan(BaseModel):
    run_id: str
    actions: list[dict[str, Any]] = Field(default_factory=list)
    should_regenerate: bool = False
    should_request_more_evidence: bool = False
    should_block_publish: bool = False
    summary: str = ""


class MultiAgentReviewArtifact(BaseModel):
    run_id: str
    claims: list[Claim] = Field(default_factory=list)
    critiques: list[ReviewerCritique] = Field(default_factory=list)
    aggregated_verdicts: list[AggregatedVerdict] = Field(default_factory=list)
    revision_plan: RevisionPlan
    traces: list[dict[str, Any]] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class SupervisorDispatchArtifact(BaseModel):
    run_id: str
    intent: str
    assigned_agents: list[str] = Field(default_factory=list)
    messages_created: int = 0
    completed: bool = False
    dag_plan: dict[str, Any] = Field(default_factory=dict)
    results: list[AgentTaskResult] = Field(default_factory=list)
