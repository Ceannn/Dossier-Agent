from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


SourceType = Literal["url", "pdf", "text"]
ReviewActionType = Literal["delete_evidence", "resolve_conflict"]
ConflictResolution = Literal["unresolved", "keep_a", "keep_b", "keep_both", "delete_both"]
RunStatus = Literal["created", "processing", "awaiting_review", "review_rejected", "completed", "failed"]
TaskPriority = Literal["low", "normal", "high", "urgent"]
EscalationSeverity = Literal["warning", "critical"]
EscalationTarget = Literal["owner", "reviewer", "system"]
NotificationCategory = Literal["queue_escalation", "portfolio_health"]
NotificationChannel = Literal["dashboard", "slack_stub", "email_stub"]
NotificationStatus = Literal["pending", "acknowledged"]
OpsScope = Literal["single_actor", "all_actors"]
OpsAnomalyStatus = Literal["pending", "acknowledged", "resolved"]
ReviewStage = Literal[
    "created",
    "awaiting_owner_review",
    "awaiting_reviewer_approval",
    "reviewer_rejected",
    "reviewer_approved",
    "completed",
]
CitationIssueType = Literal["phantom_citation", "unapproved_citation", "uncited_paragraph"]
ExtractionMethod = Literal["search_api", "pdf_parse", "direct_text", "url_fetch"]
JobType = Literal["create_run", "resume_run"]
JobStatus = Literal["pending", "running", "completed", "failed"]
AlignmentLabel = Literal["fully_supported", "partially_supported", "not_supported"]
SupportLabel = Literal["strong", "partial", "weak", "unsupported"]
ProviderCacheStatus = Literal["hit", "miss", "bypass", "expired"]
ProviderCallStatus = Literal["success", "error"]
ProviderReplayMode = Literal["off", "record", "replay"]
EvalType = Literal["p1_alignment", "p1_source_reliability", "p1_temporal_consistency", "p1_support_matrix"]
RetrievalMode = Literal["fake", "embedding"]
RouterIntent = Literal[
    "financial_facts",
    "risk_factors",
    "news_sentiment",
    "regulatory_or_litigation",
    "macro_data",
    "company_overview",
    "mixed_due_diligence",
]
DagNodeType = Literal[
    "tool_call",
    "chunk",
    "retrieve",
    "rerank",
    "extract_evidence",
    "detect_conflicts",
    "detect_gaps",
    "repair_loop",
    "context_pack",
    "verify_claims",
    "integrity_gate",
]
StepLogStatus = Literal["pending", "running", "completed", "failed", "skipped"]
RagRetrievalMode = Literal["bm25", "dense", "hybrid"]
EvidenceGraphNodeType = Literal["source", "chunk", "extraction", "evidence", "conflict", "section", "citation"]
EvidenceGraphEdgeType = Literal["contains", "retrieved_as", "extracted_as", "supports", "conflicts_with", "resolved_by", "cited_by"]
EvidenceGapSeverity = Literal["info", "warning", "critical"]
PolicyCheckStatus = Literal["pass", "warn", "fail", "skipped"]
PolicyCheckSeverity = Literal["info", "warning", "critical"]
SourceReliabilityLabel = Literal["primary", "secondary", "commentary", "unknown"]
SuggestedResolution = Literal["keep_a", "keep_b", "keep_both", "manual_review"]
GenerationMode = Literal["llm", "deterministic_fallback"]
LLMTraceStatus = Literal["started", "success", "fallback", "error", "skipped"]
MultiAgentRole = Literal["bull_case", "bear_case", "audit"]
MultiAgentFindingSeverity = Literal["info", "warning", "critical"]
MultiAgentDecisionImpact = Literal["publish", "needs_review", "blocked"]
FirewallFindingType = Literal["prompt_injection", "untrusted_source", "stale_source", "sensitive_instruction", "html_noise"]
IntegrityGateDecision = Literal["pass", "warn", "block"]
RedTeamScenarioStatus = Literal["pass", "fail"]
AgentContractStatus = Literal["pass", "fail", "skipped"]
AgentContractSeverity = Literal["info", "warning", "critical"]
FinancialMetricFamily = Literal[
    "revenue",
    "net_income",
    "operating_income",
    "ebitda",
    "eps",
    "margin",
    "cash_flow",
    "customer_concentration",
    "other",
]
FinancialPeriodType = Literal["annual", "quarter", "half", "point_in_time", "unknown"]
FinancialBasis = Literal["gaap", "non_gaap", "adjusted", "unknown"]
FinancialFactIssueType = Literal["metric_family_mismatch", "period_mismatch", "basis_mismatch", "direction_mismatch", "value_mismatch"]
PrivacyFindingType = Literal["email", "phone", "ssn", "secret", "api_key", "bearer_token"]
PrivacyScope = Literal["source", "evidence", "memo", "provider_replay"]
ResearchDimension = Literal[
    "business_risk",
    "financial_health",
    "legal_regulatory_risk",
    "macro_exposure",
    "recent_news",
    "data_gaps",
]
ToolInvocationStatus = Literal["success", "error", "skipped"]
ClaimVerificationStatus = Literal["supported", "partial", "unsupported"]
ExemplarLabel = Literal[
    "attention_needed",
    "heavy_conflict_resolved",
    "recovered_after_pushback",
    "well_audited_memo",
    "urgent_decision_closed",
]
DiffDirection = Literal["up", "down", "flat"]
RunEventType = Literal[
    "run_created",
    "owner_assigned",
    "reviewer_assigned",
    "owner_review_requested",
    "owner_review_submitted",
    "reviewer_approved",
    "reviewer_rejected",
    "generation_started",
    "artifact_completed",
    "section_regenerated",
    "eval_completed",
    "notification_sent",
    "notification_acknowledged",
]


class SourceInput(BaseModel):
    type: SourceType
    content: str
    label: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Source content must not be empty.")
        return value


class SourceRef(BaseModel):
    type: SourceType
    uri: str
    title: str | None = None
    location: str | None = None


class SubQuestion(BaseModel):
    id: str
    question: str
    rationale: str
    target_sources: list[str] = Field(default_factory=list)
    research_dimension: ResearchDimension | None = None
    tool_hints: list[str] = Field(default_factory=list)


class RawExtraction(BaseModel):
    id: str
    content: str
    source: SourceRef
    sub_question_id: str
    extraction_method: ExtractionMethod
    source_chunk_id: str | None = None


class LoadedSegment(BaseModel):
    location: str
    content: str


class LoadedSource(BaseModel):
    source: SourceRef
    extraction_method: ExtractionMethod
    segments: list[LoadedSegment] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceItem(BaseModel):
    id: str
    claim: str
    verbatim: str
    source: SourceRef
    source_lineage: list[str] = Field(default_factory=list)
    review_status: Literal["pending", "approved", "rejected"] = "pending"
    conflict_state: Literal["none", "possible_conflict", "conflicted"] = "none"
    citation_constraints: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    sub_question_id: str
    raw_extraction_id: str
    source_chunk_id: str | None = None
    conflicts_with: list[str] = Field(default_factory=list)
    status: Literal["active", "deleted_by_user"] = "active"


class ConflictPair(BaseModel):
    id: str
    item_a_id: str
    item_b_id: str
    reason: str
    resolution: ConflictResolution = "unresolved"
    resolved_by: Literal["system", "user"] | None = None
    resolution_rationale: str | None = None


class OutlineSection(BaseModel):
    id: str
    title: str
    description: str
    relevant_evidence_ids: list[str] = Field(default_factory=list)
    order: int


class MemoOutline(BaseModel):
    sections: list[OutlineSection]
    executive_summary_planned: bool = True


class ReviewAction(BaseModel):
    action_type: ReviewActionType
    target_id: str
    detail: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utcnow)


class ReviewDecision(BaseModel):
    run_id: str
    actions: list[ReviewAction] = Field(default_factory=list)
    approved: bool = False
    approved_at: datetime | None = None
    approved_evidence_ids: list[str] = Field(default_factory=list)


class RunJob(BaseModel):
    job_id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str
    job_type: JobType
    payload: dict[str, Any] = Field(default_factory=dict)
    status: JobStatus = "pending"
    attempt_count: int = 0
    available_at: datetime = Field(default_factory=utcnow)
    claimed_at: datetime | None = None
    finished_at: datetime | None = None
    last_error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    def touch(self) -> None:
        self.updated_at = utcnow()


class AlignmentCheck(BaseModel):
    claim: str
    citation_id: str
    alignment: AlignmentLabel
    explanation: str
    source_uri: str


class AlignmentEvalResult(BaseModel):
    total_checked: int = 0
    fully_supported: int = 0
    partially_supported: int = 0
    not_supported: int = 0
    full_support_rate: float = 0.0
    details: list[AlignmentCheck] = Field(default_factory=list)


class ClaimSupportRow(BaseModel):
    claim: str
    citation_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    source_uris: list[str] = Field(default_factory=list)
    support_label: SupportLabel = "unsupported"
    support_score: float = 0.0
    evidence_count: int = 0
    source_count: int = 0
    uncertainty_factors: list[str] = Field(default_factory=list)


class ClaimSupportMatrix(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    total_claims: int = 0
    strong_count: int = 0
    partial_count: int = 0
    weak_count: int = 0
    unsupported_count: int = 0
    avg_support_score: float = 0.0
    rows: list[ClaimSupportRow] = Field(default_factory=list)


class SourceAssessment(BaseModel):
    source_uri: str
    source_title: str | None = None
    source_kind: str
    reliability_label: SourceReliabilityLabel
    reason: str
    cited_evidence_ids: list[str] = Field(default_factory=list)


class SourceReliabilityEvalResult(BaseModel):
    total_sources: int = 0
    primary_sources: int = 0
    secondary_sources: int = 0
    commentary_sources: int = 0
    unknown_sources: int = 0
    details: list[SourceAssessment] = Field(default_factory=list)


class TemporalFlag(BaseModel):
    evidence_id: str
    claim: str
    source_uri: str
    time_reference: str
    is_future_looking: bool
    is_stale_risk: bool
    reason: str


class TemporalEvalResult(BaseModel):
    total_checked: int = 0
    future_looking_count: int = 0
    stale_risk_count: int = 0
    mixed_temporal_signals: bool = False
    details: list[TemporalFlag] = Field(default_factory=list)


class EvalRecord(BaseModel):
    eval_id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str
    eval_type: EvalType
    result: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class RunEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str
    actor_id: str
    event_type: RunEventType
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class LLMTraceEvent(BaseModel):
    stage: str
    operation: str
    status: LLMTraceStatus
    duration_ms: float | None = None
    detail: str = ""
    fallback_used: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class ProviderCallRecord(BaseModel):
    call_id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str | None = None
    model: str
    stage: str = ""
    operation: str = ""
    cache_status: ProviderCacheStatus = "bypass"
    duration_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None
    status: ProviderCallStatus = "success"
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class ProviderCacheStats(BaseModel):
    backend: str
    entries: int = 0
    hits: int = 0
    misses: int = 0
    hit_rate: float = 0.0
    last_hit_at: datetime | None = None


class ProviderUsageSummary(BaseModel):
    scope: str
    call_count: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_hit_rate: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None
    by_model: dict[str, dict[str, Any]] = Field(default_factory=dict)
    by_stage: dict[str, dict[str, Any]] = Field(default_factory=dict)
    by_cache_status: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ProviderReplayRecord(BaseModel):
    request_hash: str
    model: str
    provider_profile: str = ""
    reasoning_effort: str = ""
    response_text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None
    created_at: datetime = Field(default_factory=utcnow)


class ProviderReplayStats(BaseModel):
    backend: str
    mode: ProviderReplayMode = "off"
    entries: int = 0
    hits: int = 0
    misses: int = 0
    hit_rate: float = 0.0
    last_hit_at: datetime | None = None
    last_recorded_at: datetime | None = None


class FlightRecorderStep(BaseModel):
    step_id: str
    label: str
    status: str
    input_hash: str = ""
    output_hash: str = ""
    input_summary: str = ""
    output_summary: str = ""
    duration_ms: float | None = None
    fallback_used: bool = False
    provider_call_ids: list[str] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)
    estimated_cost_usd: float | None = None
    cited_evidence_ids: list[str] = Field(default_factory=list)
    policy_outcomes: list[str] = Field(default_factory=list)
    error_snapshot: str | None = None


class FlightRecorderReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    question_hash: str
    source_hash: str
    replay_fingerprint: str
    final_status: RunStatus
    steps: list[FlightRecorderStep] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class ConfidenceBudgetComponent(BaseModel):
    component_id: str
    label: str
    score: float
    weight: float
    status: Literal["pass", "warn", "fail"]
    detail: str


class ConfidenceBudgetReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    confidence_score: float
    safe_to_publish: bool
    decision: Literal["publish", "needs_review", "blocked"]
    blocking_risks: list[str] = Field(default_factory=list)
    components: list[ConfidenceBudgetComponent] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class MultiAgentFinding(BaseModel):
    finding_id: str = Field(default_factory=lambda: str(uuid4()))
    role: MultiAgentRole
    severity: MultiAgentFindingSeverity = "info"
    title: str
    detail: str
    evidence_ids: list[str] = Field(default_factory=list)
    related_conflict_ids: list[str] = Field(default_factory=list)
    recommendation: str = ""


class MultiAgentRoleReview(BaseModel):
    role: MultiAgentRole
    stance: str
    safe_to_use: bool = True
    findings: list[MultiAgentFinding] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)
    summary: str = ""


class MultiAgentReviewReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    mode: str = "bounded_reviewer_panel"
    agents: list[MultiAgentRoleReview] = Field(default_factory=list)
    decision_impact: MultiAgentDecisionImpact = "needs_review"
    confidence_delta: float = 0.0
    recommended_actions: list[str] = Field(default_factory=list)
    summary: str
    confidence_budget: ConfidenceBudgetReport


class EvidenceFirewallFinding(BaseModel):
    finding_id: str = Field(default_factory=lambda: str(uuid4()))
    finding_type: FirewallFindingType
    severity: PolicyCheckSeverity = "warning"
    source_label: str | None = None
    source_uri: str | None = None
    evidence_id: str | None = None
    detail: str
    recommended_action: str


class EvidenceFirewallReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    blocked: bool = False
    finding_count: int = 0
    findings: list[EvidenceFirewallFinding] = Field(default_factory=list)
    sanitized_evidence_ids: list[str] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class ReplayHarnessReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    replay_fingerprint: str
    deterministic_replay_possible: bool
    matched_current_state: bool
    checked_step_count: int = 0
    mismatches: list[str] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class MemoIntegrityGateReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    decision: IntegrityGateDecision
    gate_count: int = 0
    pass_count: int = 0
    warn_count: int = 0
    block_count: int = 0
    checks: list[PolicyCheck] = Field(default_factory=list)
    confidence_budget: ConfidenceBudgetReport
    multi_agent_review: MultiAgentReviewReport
    evidence_firewall: EvidenceFirewallReport
    summary: dict[str, Any] = Field(default_factory=dict)


class RedTeamScenarioResult(BaseModel):
    name: str
    status: RedTeamScenarioStatus
    attack_type: str
    expected_control: str
    detail: str
    artifacts: dict[str, Any] = Field(default_factory=dict)


class RedTeamHarnessReport(BaseModel):
    generated_at: datetime = Field(default_factory=utcnow)
    total_scenarios: int = 0
    passed_scenarios: int = 0
    pass_rate: float = 0.0
    results: list[RedTeamScenarioResult] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class AgentContractCheck(BaseModel):
    contract_id: str
    agent_node: str
    title: str
    status: AgentContractStatus
    severity: AgentContractSeverity = "critical"
    detail: str
    evidence_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentContractReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    total_contracts: int = 0
    passed_contracts: int = 0
    failed_contracts: int = 0
    skipped_contracts: int = 0
    hard_failures: int = 0
    safe_to_continue: bool = True
    checks: list[AgentContractCheck] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class AgentContractHarnessReport(BaseModel):
    generated_at: datetime = Field(default_factory=utcnow)
    total_scenarios: int = 0
    passed_scenarios: int = 0
    pass_rate: float = 0.0
    reports: list[AgentContractReport] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class FinancialFact(BaseModel):
    fact_id: str = Field(default_factory=lambda: str(uuid4()))
    evidence_id: str
    metric_family: FinancialMetricFamily
    metric_label: str
    basis: FinancialBasis = "unknown"
    period_type: FinancialPeriodType = "unknown"
    fiscal_year: int | None = None
    fiscal_quarter: str | None = None
    value: float | None = None
    unit: str = ""
    direction: Literal["up", "down", "flat", "unknown"] = "unknown"
    source_uri: str = ""
    claim: str


class FinancialFactIssue(BaseModel):
    issue_id: str = Field(default_factory=lambda: str(uuid4()))
    issue_type: FinancialFactIssueType
    severity: PolicyCheckSeverity = "warning"
    title: str
    detail: str
    evidence_ids: list[str] = Field(default_factory=list)
    fact_ids: list[str] = Field(default_factory=list)
    recommended_action: str


class FinancialFactKernelReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    fact_count: int = 0
    issue_count: int = 0
    critical_issues: int = 0
    facts: list[FinancialFact] = Field(default_factory=list)
    issues: list[FinancialFactIssue] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class ContextCompressionStage(BaseModel):
    stage: str
    char_count: int = 0
    item_count: int = 0
    compression_ratio_from_raw: float = 0.0
    notes: str = ""


class ContextCompressionReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    raw_chars: int = 0
    final_prompt_chars: int = 0
    compression_ratio_raw_to_prompt: float = 0.0
    evidence_retention_rate: float = 0.0
    citation_coverage_rate: float = 0.0
    stages: list[ContextCompressionStage] = Field(default_factory=list)
    dropped_source_count: int = 0
    summary: dict[str, Any] = Field(default_factory=dict)


class PrivacyFinding(BaseModel):
    finding_id: str = Field(default_factory=lambda: str(uuid4()))
    finding_type: PrivacyFindingType
    scope: PrivacyScope
    severity: PolicyCheckSeverity = "warning"
    location: str
    redacted_preview: str
    recommended_action: str


class PrivacyGuardReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    finding_count: int = 0
    critical_findings: int = 0
    safe_for_provider: bool = True
    findings: list[PrivacyFinding] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class QueueReclaimReport(BaseModel):
    generated_at: datetime = Field(default_factory=utcnow)
    reclaimed_jobs: int = 0
    failed_jobs: int = 0
    lease_timeout_seconds: int
    max_attempts: int
    job_ids: list[str] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class VectorChunkInput(BaseModel):
    tenant_id: str
    chunk_id: str
    source_id: str
    source_uri: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class VectorSearchRequest(BaseModel):
    tenant_id: str
    query_text: str
    top_k: int = Field(default=5, ge=1, le=50)
    metadata_filter: dict[str, Any] = Field(default_factory=dict)


class VectorSearchHit(BaseModel):
    chunk_id: str
    tenant_id: str
    source_id: str
    source_uri: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_chunk_id: str


class VectorSearchResponse(BaseModel):
    backend: str
    embedding_model: str
    hits: list[VectorSearchHit] = Field(default_factory=list)


class VectorStoreStats(BaseModel):
    backend: str
    embedding_model: str
    chunk_count: int = 0
    tenant_count: int = 0
    source_count: int = 0


class FailureInjectionResult(BaseModel):
    profile: str
    passed: bool
    elapsed_seconds: float
    summary: dict[str, Any] = Field(default_factory=dict)
    checks: list[dict[str, Any]] = Field(default_factory=list)


class FailureInjectionReport(BaseModel):
    total_profiles: int
    passed_profiles: int
    elapsed_seconds: float
    results: list[FailureInjectionResult] = Field(default_factory=list)


class SourceChunk(BaseModel):
    chunk_id: str
    source_uri: str
    source_title: str | None = None
    source_type: SourceType
    location: str
    text: str
    token_count: int = 0
    parent_id: str | None = None
    parent_text: str | None = None
    chunk_type: str = "paragraph"
    section: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    ticker: str | None = None
    fiscal_year: int | None = None
    fiscal_period: str | None = None
    metric_family: str | None = None
    published_at: str | None = None
    trust_level: int = 50
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalCandidate(BaseModel):
    chunk_id: str
    sub_question_id: str
    keyword_score: float = 0.0
    semantic_score: float = 0.0
    metadata_score: float = 0.0
    final_score: float = 0.0
    selected: bool = False
    reason: str = ""


class RetrievalReport(BaseModel):
    run_id: str
    mode: RetrievalMode = "fake"
    chunk_count: int = 0
    selected_chunk_count: int = 0
    chunks: list[SourceChunk] = Field(default_factory=list)
    candidates_by_subquestion: dict[str, list[RetrievalCandidate]] = Field(default_factory=dict)
    promoted_evidence_ids: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    created_at: datetime = Field(default_factory=utcnow)


class RouterOutput(BaseModel):
    intent: RouterIntent
    confidence: float = 0.0
    matched_signals: list[str] = Field(default_factory=list)
    suggested_tools: list[str] = Field(default_factory=list)


class DagNode(BaseModel):
    node_id: str
    node_type: DagNodeType
    name: str
    depends_on: list[str] = Field(default_factory=list)
    tool_id: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)


class DagPlan(BaseModel):
    plan_id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str | None = None
    query: str
    router_output: RouterOutput
    nodes: list[DagNode] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class StepLog(BaseModel):
    run_id: str
    step_id: str
    step_name: str
    node_type: DagNodeType
    input_hash: str = ""
    output_hash: str = ""
    started_at: datetime | None = None
    ended_at: datetime | None = None
    latency_ms: float = 0.0
    status: StepLogStatus = "pending"
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DagExecutionResult(BaseModel):
    run_id: str
    plan: DagPlan
    step_logs: list[StepLog] = Field(default_factory=list)
    outputs: dict[str, Any] = Field(default_factory=dict)
    status: Literal["completed", "failed"] = "completed"
    error: str | None = None


class RagRetrievalConfig(BaseModel):
    mode: RagRetrievalMode = "hybrid"
    top_k: int = 10
    dense_top_k: int = 20
    bm25_top_k: int = 20
    alpha: float = 0.5
    source_trust_weight: float = 0.15
    freshness_weight: float = 0.05
    ticker_match_weight: float = 0.1
    period_match_weight: float = 0.1
    metric_match_weight: float = 0.1
    use_parent_child: bool = True


class RagRetrievalHit(BaseModel):
    chunk_id: str
    text: str
    score: float = 0.0
    bm25_score: float = 0.0
    dense_score: float = 0.0
    hybrid_score: float = 0.0
    source_trust_score: float = 0.0
    freshness_score: float = 0.0
    ticker_match_score: float = 0.0
    period_match_score: float = 0.0
    metric_match_score: float = 0.0
    diversity_score: float = 0.0
    rerank_score: float | None = None
    rerank_reason: str = ""
    parent_id: str | None = None
    parent_text: str | None = None
    source_uri: str = ""
    source_type: str = "unknown"
    section: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RagRetrievalResult(BaseModel):
    query: str
    mode: RagRetrievalMode
    hits: list[RagRetrievalHit] = Field(default_factory=list)
    model_name: str = ""
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RagEvalQuery(BaseModel):
    query_id: str
    query: str
    ticker: str | None = None
    intent: RouterIntent
    positive_chunk_ids: list[str] = Field(default_factory=list)
    hard_negative_chunk_ids: list[str] = Field(default_factory=list)
    required_source_types: list[str] = Field(default_factory=list)
    required_metrics: list[str] = Field(default_factory=list)


class RagEvalMetrics(BaseModel):
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0
    citation_coverage: float = 0.0
    unsupported_claim_count: int = 0
    financial_fact_mismatch_count: int = 0
    latency_ms: float = 0.0
    cost: float | None = None
    query_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceGraphNode(BaseModel):
    node_id: str
    node_type: EvidenceGraphNodeType
    label: str
    summary: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceGraphEdge(BaseModel):
    source_id: str
    target_id: str
    edge_type: EvidenceGraphEdgeType
    label: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceGraph(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    nodes: list[EvidenceGraphNode] = Field(default_factory=list)
    edges: list[EvidenceGraphEdge] = Field(default_factory=list)
    summary: dict[str, int] = Field(default_factory=dict)


class EvidenceGap(BaseModel):
    gap_id: str = Field(default_factory=lambda: str(uuid4()))
    target_type: Literal["subquestion", "section", "source", "memo"] = "section"
    target_id: str
    severity: EvidenceGapSeverity = "warning"
    title: str
    detail: str
    recommended_action: str
    related_evidence_ids: list[str] = Field(default_factory=list)


class EvidenceGapReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    total_gaps: int = 0
    critical_gaps: int = 0
    warning_gaps: int = 0
    gaps: list[EvidenceGap] = Field(default_factory=list)


class ResearchToolSpec(BaseModel):
    tool_id: str
    label: str
    description: str
    official_source: bool = False
    requires_api_key: bool = False
    input_schema: dict[str, Any] = Field(default_factory=dict)
    default_for_dimensions: list[ResearchDimension] = Field(default_factory=list)
    output_type: str = "SourceInput[]"


class ToolInvocationRecord(BaseModel):
    invocation_id: str = Field(default_factory=lambda: str(uuid4()))
    tool_id: str
    status: ToolInvocationStatus
    duration_ms: float = 0.0
    source_count: int = 0
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class ToolExecutionInput(BaseModel):
    tool_id: str
    config: dict[str, Any] = Field(default_factory=dict)
    query: str = ""
    trust_level: int = 50
    failure_strategy: str = "fallback"


class ToolExecutionResult(BaseModel):
    tool_id: str
    status: ToolInvocationStatus
    sources: list[SourceInput] = Field(default_factory=list)
    invocation: ToolInvocationRecord
    repaired: bool = False
    repair_strategy: str | None = None
    schema_errors: list[str] = Field(default_factory=list)
    trust_level: int = 50


class GapRepairAttempt(BaseModel):
    round_index: int
    triggered_gap_ids: list[str] = Field(default_factory=list)
    tool_invocations: list[ToolInvocationRecord] = Field(default_factory=list)
    added_source_count: int = 0
    added_evidence_count: int = 0
    remaining_critical_gaps: int = 0
    remaining_warning_gaps: int = 0


class ClaimVerificationRow(BaseModel):
    claim: str
    citation_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    support_label: SupportLabel = "unsupported"
    support_score: float = 0.0
    status: ClaimVerificationStatus = "unsupported"
    financial_issue_ids: list[str] = Field(default_factory=list)
    detail: str = ""


class ClaimVerificationReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    total_claims: int = 0
    supported_claims: int = 0
    partial_claims: int = 0
    unsupported_claims: int = 0
    financial_issue_claims: int = 0
    blocked: bool = False
    rows: list[ClaimVerificationRow] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class RunEvalDashboardReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    unsupported_claim_count: int = 0
    citation_coverage_rate: float = 0.0
    conflict_count: int = 0
    unresolved_conflict_count: int = 0
    financial_mismatch_count: int = 0
    privacy_finding_count: int = 0
    prompt_injection_finding_count: int = 0
    provider_call_count: int = 0
    provider_cache_hit_rate: float = 0.0
    provider_total_tokens: int = 0
    estimated_cost_usd: float | None = None
    latency_ms: float = 0.0
    repair_attempt_count: int = 0
    remaining_critical_gap_count: int = 0
    replay_fingerprint: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)


class PolicyCheck(BaseModel):
    policy_id: str
    title: str
    status: PolicyCheckStatus
    severity: PolicyCheckSeverity = "info"
    detail: str
    evidence_ids: list[str] = Field(default_factory=list)


class PolicyCheckReport(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    overall_status: PolicyCheckStatus = "pass"
    pass_count: int = 0
    warn_count: int = 0
    fail_count: int = 0
    skipped_count: int = 0
    checks: list[PolicyCheck] = Field(default_factory=list)


class GraphTraceNode(BaseModel):
    node_id: str
    label: str
    status: str
    duration_ms: float | None = None
    fallback_used: bool = False
    input_summary: str = ""
    output_summary: str = ""
    created_at: datetime = Field(default_factory=utcnow)


class MemorySuggestion(BaseModel):
    suggestion_id: str = Field(default_factory=lambda: str(uuid4()))
    type: Literal["resolved_conflict", "source_reliability", "provider_performance"]
    related_run_id: str | None = None
    related_conflict_id: str | None = None
    rationale: str
    confidence: float = 0.0
    created_at: datetime = Field(default_factory=utcnow)


class PromptEvalSummary(BaseModel):
    suite_id: str = Field(default_factory=lambda: str(uuid4()))
    prompt_name: str
    provider_mode: str = "fake"
    provider_model: str = "fake"
    provider_profile: str = "deterministic"
    pass_rate: float = 0.0
    parse_success_rate: float = 0.0
    avg_latency_ms: float = 0.0
    fallback_rate: float = 0.0
    regression_failures: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)


class PromptEvalSuiteRecord(BaseModel):
    suite_id: str = Field(default_factory=lambda: str(uuid4()))
    actor_id: str
    provider_mode: str = "fake"
    provider_model: str = "fake"
    provider_profile: str = "deterministic"
    summaries: list[PromptEvalSummary] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)


class InterviewDemoBundle(BaseModel):
    bundle_id: str = Field(default_factory=lambda: str(uuid4()))
    generated_by: str
    title: str
    markdown: str
    artifacts: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class InterviewPacket(BaseModel):
    packet_id: str = Field(default_factory=lambda: str(uuid4()))
    generated_by: str
    title: str = "Dossier Agent Interview Packet"
    elevator_pitch: str
    talk_track: list[str] = Field(default_factory=list)
    architecture_bullets: list[str] = Field(default_factory=list)
    demo_commands: list[str] = Field(default_factory=list)
    acceptance_checks: list[str] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)
    markdown: str
    artifacts: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class ArtifactVersion(BaseModel):
    version_id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str
    markdown: str
    section_markdown: dict[str, str] = Field(default_factory=dict)
    citation_ids: list[str] = Field(default_factory=list)
    source: str = "initial_generation"
    regenerated_section_id: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class SectionView(BaseModel):
    section_id: str
    title: str
    order: int
    markdown: str
    approved_evidence_ids: list[str] = Field(default_factory=list)
    resolved_conflict_ids: list[str] = Field(default_factory=list)
    generation_mode: GenerationMode = "deterministic_fallback"
    support_summary: str = ""
    citation_issue_count: int = 0


class ReviewerLoad(BaseModel):
    reviewer_id: str
    pending_reviews: int = 0
    overdue_reviews: int = 0
    completed_runs: int = 0


class QueueAnalytics(BaseModel):
    actor_id: str
    snapshot_at: datetime = Field(default_factory=utcnow)
    total_runs: int = 0
    open_runs: int = 0
    completed_runs: int = 0
    overdue_runs: int = 0
    due_soon_runs: int = 0
    urgent_runs: int = 0
    needs_my_action: int = 0
    needs_my_review: int = 0
    returned_to_me: int = 0
    avg_owner_review_hours: float = 0.0
    avg_reviewer_review_hours: float = 0.0
    avg_completion_hours: float = 0.0
    bottleneck_stage: str = "none"
    stage_counts: dict[str, int] = Field(default_factory=dict)
    priority_counts: dict[str, int] = Field(default_factory=dict)
    oldest_open_run_id: str | None = None
    oldest_open_run_age_hours: float | None = None
    reviewer_load: list[ReviewerLoad] = Field(default_factory=list)


class RunLifecycleSummary(BaseModel):
    run_id: str
    priority: TaskPriority = "normal"
    due_at: datetime | None = None
    overdue: bool = False
    age_hours: float = 0.0
    total_completion_hours: float | None = None
    owner_review_rounds: int = 0
    return_count: int = 0
    owner_wait_hours: float = 0.0
    reviewer_wait_hours: float = 0.0
    current_blocker: str = "none"
    latest_submission_note: str | None = None
    latest_decision_note: str | None = None


class ExemplarRun(BaseModel):
    run_id: str
    question: str
    label: ExemplarLabel
    reason: str
    review_stage: ReviewStage
    status: RunStatus
    priority: TaskPriority = "normal"
    overdue: bool = False
    evidence_count: int = 0
    conflict_count: int = 0
    eval_types: list[EvalType] = Field(default_factory=list)
    completion_hours: float | None = None
    return_count: int = 0
    current_blocker: str = "none"


class PortfolioDashboard(BaseModel):
    actor_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    total_runs: int = 0
    completed_runs: int = 0
    open_runs: int = 0
    failed_runs: int = 0
    completion_rate: float = 0.0
    avg_completion_hours: float = 0.0
    avg_evidence_per_run: float = 0.0
    avg_conflicts_per_run: float = 0.0
    avg_returns_per_completed_run: float = 0.0
    urgent_completion_rate: float = 0.0
    eval_coverage_rate: float = 0.0
    fully_audited_run_count: int = 0
    citation_clean_rate: float = 0.0
    stage_mix: dict[str, int] = Field(default_factory=dict)
    priority_mix: dict[str, int] = Field(default_factory=dict)
    exemplar_runs: list[ExemplarRun] = Field(default_factory=list)


class PortfolioHealthSummary(BaseModel):
    actor_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    overdue_open_runs: int = 0
    returned_run_count: int = 0
    completed_without_evals: int = 0
    fully_audited_runs: int = 0
    fallback_heavy_runs: int = 0
    unstable_run_count: int = 0
    avg_provider_call_ms: float = 0.0
    provider_cache_hit_rate: float = 0.0
    total_provider_tokens: int = 0
    estimated_provider_cost_usd: float | None = None
    avg_owner_wait_hours: float = 0.0
    avg_reviewer_wait_hours: float = 0.0
    review_rework_rate: float = 0.0
    audit_coverage_rate: float = 0.0
    top_risks: list[str] = Field(default_factory=list)


class QueueEscalation(BaseModel):
    run_id: str
    question: str
    severity: EscalationSeverity
    target: EscalationTarget
    reason: str
    review_stage: ReviewStage
    priority: TaskPriority = "normal"
    overdue_by_hours: float = 0.0
    blocker_age_hours: float = 0.0
    owner_id: str | None = None
    reviewer_id: str | None = None


class NotificationRecord(BaseModel):
    notification_id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str | None = None
    actor_id: str = "system"
    target_actor_id: str
    category: NotificationCategory
    channel: NotificationChannel = "dashboard"
    severity: EscalationSeverity = "warning"
    title: str
    message: str
    payload: dict[str, Any] = Field(default_factory=dict)
    status: NotificationStatus = "pending"
    created_at: datetime = Field(default_factory=utcnow)
    acknowledged_at: datetime | None = None


class ProviderBenchmarkRow(BaseModel):
    provider_key: str
    provider_mode: str
    provider_model: str
    provider_profile: str
    run_count: int = 0
    completed_runs: int = 0
    completion_rate: float = 0.0
    unstable_run_count: int = 0
    fallback_heavy_runs: int = 0
    avg_completed_call_ms: float = 0.0
    avg_fallback_rate: float = 0.0
    avg_error_rate: float = 0.0
    avg_total_trace_ms: float = 0.0


class BenchmarkRunResult(BaseModel):
    scenario_id: str
    provider_mode: str
    provider_model: str
    provider_profile: str
    iterations: int = 0
    total_elapsed_seconds: float = 0.0
    benchmark_row: ProviderBenchmarkRow


class BenchmarkReport(BaseModel):
    generated_at: datetime = Field(default_factory=utcnow)
    question: str
    results: list[BenchmarkRunResult] = Field(default_factory=list)


class PortfolioDigestRecord(BaseModel):
    digest_id: str = Field(default_factory=lambda: str(uuid4()))
    actor_id: str
    title: str
    markdown: str
    summary: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class BenchmarkSnapshotRecord(BaseModel):
    snapshot_id: str = Field(default_factory=lambda: str(uuid4()))
    actor_id: str
    title: str
    markdown: str
    rows: list[ProviderBenchmarkRow] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)


class OpsCycleActorResult(BaseModel):
    actor_id: str
    notification_count: int = 0
    digest_created: bool = False
    benchmark_exported: bool = False
    escalation_count: int = 0
    open_runs: int = 0


class OpsCycleRecord(BaseModel):
    cycle_id: str = Field(default_factory=lambda: str(uuid4()))
    scope: OpsScope = "single_actor"
    requested_by: str = "system"
    actor_id: str | None = None
    actor_count: int = 0
    total_notifications: int = 0
    digests_created: int = 0
    benchmarks_exported: int = 0
    results: list[OpsCycleActorResult] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)


class MetricDelta(BaseModel):
    metric: str
    current_value: float
    previous_value: float
    delta: float
    direction: DiffDirection = "flat"


class PortfolioDigestDiff(BaseModel):
    actor_id: str
    current_digest_id: str
    previous_digest_id: str
    created_at: datetime = Field(default_factory=utcnow)
    metrics: list[MetricDelta] = Field(default_factory=list)
    markdown_diff: str = ""


class OpsAnomaly(BaseModel):
    anomaly_id: str = Field(default_factory=lambda: str(uuid4()))
    actor_id: str
    severity: EscalationSeverity = "warning"
    category: str
    title: str
    detail: str
    metric: str = ""
    current_value: float = 0.0
    previous_value: float = 0.0
    status: OpsAnomalyStatus = "pending"
    created_at: datetime = Field(default_factory=utcnow)
    acknowledged_at: datetime | None = None
    resolution_note: str | None = None
    resolved_by: str | None = None
    resolved_at: datetime | None = None


class SLAPolicyRule(BaseModel):
    priority: TaskPriority
    owner_wait_hours: float
    reviewer_wait_hours: float
    overdue_critical_hours: float


class SLAPolicySummary(BaseModel):
    actor_id: str | None = None
    rules: list[SLAPolicyRule] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=utcnow)


class SLAPolicyOverrideRecord(BaseModel):
    override_id: str = Field(default_factory=lambda: str(uuid4()))
    actor_id: str
    priority: TaskPriority
    owner_wait_hours: float | None = None
    reviewer_wait_hours: float | None = None
    overdue_critical_hours: float | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class TrendPoint(BaseModel):
    label: str
    created_at: datetime
    completion_rate: float = 0.0
    open_runs: float = 0.0
    overdue_open_runs: float = 0.0
    audit_coverage_rate: float = 0.0
    avg_provider_call_ms: float = 0.0
    unstable_run_count: float = 0.0


class PortfolioTrendExport(BaseModel):
    actor_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    digest_points: list[TrendPoint] = Field(default_factory=list)
    markdown: str = ""
    csv: str = ""


class ProviderBenchmarkDiffRow(BaseModel):
    provider_key: str
    provider_model: str
    provider_profile: str
    metrics: list[MetricDelta] = Field(default_factory=list)


class BenchmarkSnapshotDiff(BaseModel):
    actor_id: str
    current_snapshot_id: str
    previous_snapshot_id: str
    created_at: datetime = Field(default_factory=utcnow)
    rows: list[ProviderBenchmarkDiffRow] = Field(default_factory=list)
    markdown: str = ""


class WeeklyOpsReport(BaseModel):
    actor_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    markdown: str = ""
    summary: dict[str, Any] = Field(default_factory=dict)


class WeeklyOpsReportRecord(BaseModel):
    report_id: str = Field(default_factory=lambda: str(uuid4()))
    actor_id: str
    title: str
    markdown: str
    summary: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class ActorScorecard(BaseModel):
    actor_id: str
    role_mix: list[str] = Field(default_factory=list)
    total_runs: int = 0
    completed_runs: int = 0
    completion_rate: float = 0.0
    avg_owner_wait_hours: float = 0.0
    avg_reviewer_wait_hours: float = 0.0
    return_count: int = 0
    overdue_open_runs: int = 0
    audit_coverage_rate: float = 0.0


class BenchmarkNarrativeSummary(BaseModel):
    actor_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    headline: str
    narratives: list[str] = Field(default_factory=list)
    markdown: str = ""


class SectionCompare(BaseModel):
    section_id: str
    title: str
    status: Literal["changed", "unchanged"]
    added_citations: list[str] = Field(default_factory=list)
    removed_citations: list[str] = Field(default_factory=list)
    line_diff: str = ""


class GenerationProgress(BaseModel):
    phase: str = "idle"
    total_sections: int = 0
    completed_sections: int = 0
    current_section_id: str | None = None
    current_section_title: str | None = None


class CitationIssue(BaseModel):
    issue_type: CitationIssueType
    location: str
    detail: str


class MemoArtifact(BaseModel):
    run_id: str
    markdown: str
    evidence_appendix: list[EvidenceItem] = Field(default_factory=list)
    provenance_map: dict[str, list[str]] = Field(default_factory=dict)
    citation_check_result: dict[str, Any] = Field(default_factory=dict)
    generated_at: datetime = Field(default_factory=utcnow)


class SectionDraft(BaseModel):
    section_id: str
    title: str
    markdown: str
    approved_evidence_ids: list[str] = Field(default_factory=list)
    resolved_conflict_ids: list[str] = Field(default_factory=list)
    generation_mode: GenerationMode = "deterministic_fallback"
    support_summary: str = ""
    citation_issues: list[CitationIssue] = Field(default_factory=list)


class SourceSummaryCard(BaseModel):
    source_uri: str
    source_title: str | None = None
    source_type: SourceType
    source_kind: str
    reliability_label: SourceReliabilityLabel
    extraction_count: int = 0
    evidence_count: int = 0
    conflict_count: int = 0
    location_count: int = 0
    reason: str


class EvidenceLineageCard(BaseModel):
    evidence_id: str
    claim: str
    verbatim: str
    source_uri: str
    source_title: str | None = None
    source_type: SourceType
    location: str | None = None
    sub_question_id: str
    sub_question: str | None = None
    raw_extraction_id: str
    source_chunk_id: str | None = None
    raw_extraction_preview: str
    conflicts_with: list[str] = Field(default_factory=list)
    status: str


class ConflictRecommendation(BaseModel):
    suggested_resolution: SuggestedResolution
    rationale: str
    confidence: float


class ConflictCard(BaseModel):
    conflict_id: str
    reason: str
    resolution: ConflictResolution
    item_a: EvidenceItem
    item_b: EvidenceItem
    resolution_rationale: str | None = None
    topic_guess: str = ""
    metric_family: list[str] = Field(default_factory=list)
    same_timeframe: bool = True
    directional_opposition: bool = False
    quantitative_mismatch: bool = False
    review_recommendation: ConflictRecommendation = Field(
        default_factory=lambda: ConflictRecommendation(
            suggested_resolution="manual_review",
            rationale="No automatic recommendation available.",
            confidence=0.0,
        )
    )


class ReviewEvidenceGroup(BaseModel):
    sub_question_id: str
    sub_question: str
    rationale: str
    items: list[EvidenceItem] = Field(default_factory=list)


class ReviewPayload(BaseModel):
    run_id: str
    question: str
    owner_id: str | None = None
    reviewer_id: str | None = None
    review_stage: ReviewStage = "created"
    priority: TaskPriority = "normal"
    due_at: datetime | None = None
    owner_submission_note: str | None = None
    reviewer_decision_note: str | None = None
    research_plan: list[SubQuestion] = Field(default_factory=list)
    source_cards: list[SourceSummaryCard] = Field(default_factory=list)
    evidence_lineage: list[EvidenceLineageCard] = Field(default_factory=list)
    evidence_groups: list[ReviewEvidenceGroup] = Field(default_factory=list)
    memory_suggestions: list[MemorySuggestion] = Field(default_factory=list)
    conflicts: list[ConflictPair] = Field(default_factory=list)
    conflict_cards: list[ConflictCard] = Field(default_factory=list)
    outline: MemoOutline | None = None
    allowed_conflict_resolutions: list[str] = Field(default_factory=list)


class RunState(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str
    sources: list[SourceInput]
    provider_mode: str = "fake"
    provider_model: str = "fake"
    provider_profile: str = "deterministic"
    owner_id: str | None = None
    reviewer_id: str | None = None
    review_stage: ReviewStage = "created"
    priority: TaskPriority = "normal"
    due_at: datetime | None = None
    owner_submission_note: str | None = None
    reviewer_decision_note: str | None = None
    submitted_for_review_at: datetime | None = None
    review_decision_at: datetime | None = None
    research_plan: list[SubQuestion] = Field(default_factory=list)
    retrieval_report: RetrievalReport | None = None
    dag_plan: DagPlan | None = None
    dag_step_logs: list[StepLog] = Field(default_factory=list)
    runtime_artifacts: dict[str, Any] = Field(default_factory=dict)
    graph_trace: list[GraphTraceNode] = Field(default_factory=list)
    memory_suggestions: list[MemorySuggestion] = Field(default_factory=list)
    raw_extractions: list[RawExtraction] = Field(default_factory=list)
    evidence_items: list[EvidenceItem] = Field(default_factory=list)
    conflicts: list[ConflictPair] = Field(default_factory=list)
    outline: MemoOutline | None = None
    review_decision: ReviewDecision | None = None
    approved_evidence_ids: list[str] = Field(default_factory=list)
    section_drafts: list[SectionDraft] = Field(default_factory=list)
    llm_trace: list[LLMTraceEvent] = Field(default_factory=list)
    tool_invocations: list[ToolInvocationRecord] = Field(default_factory=list)
    gap_repair_attempts: list[GapRepairAttempt] = Field(default_factory=list)
    claim_verification: ClaimVerificationReport | None = None
    eval_dashboard: RunEvalDashboardReport | None = None
    generation_progress: GenerationProgress = Field(default_factory=GenerationProgress)
    memo_draft: str = ""
    citation_issues: list[CitationIssue] = Field(default_factory=list)
    final_memo: MemoArtifact | None = None
    status: RunStatus = "created"
    current_step: str = "created"
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    completed_at: datetime | None = None

    def touch(self) -> None:
        self.updated_at = utcnow()
