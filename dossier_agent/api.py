from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from dossier_agent.config import Settings, get_settings
from dossier_agent.models import (
    ActorScorecard,
    AgentContractHarnessReport,
    AgentContractReport,
    AlignmentEvalResult,
    BenchmarkReport,
    BenchmarkNarrativeSummary,
    BenchmarkSnapshotRecord,
    ClaimSupportMatrix,
    ClaimVerificationReport,
    ConfidenceBudgetReport,
    ConflictCard,
    EvidenceFirewallReport,
    EvidenceItem,
    EvidenceGapReport,
    EvidenceGraph,
    EvalRecord,
    FailureInjectionReport,
    FinancialFactKernelReport,
    FlightRecorderReport,
    ExemplarRun,
    GenerationProgress,
    GraphTraceNode,
    InterviewDemoBundle,
    InterviewPacket,
    LLMTraceEvent,
    MemorySuggestion,
    MetricDelta,
    MemoIntegrityGateReport,
    MultiAgentReviewReport,
    NotificationRecord,
    OpsCycleRecord,
    OpsAnomaly,
    PortfolioDigestRecord,
    PortfolioDigestDiff,
    PortfolioDashboard,
    PortfolioHealthSummary,
    PolicyCheckReport,
    PromptEvalSuiteRecord,
    ProviderCacheStats,
    ProviderReplayStats,
    ProviderUsageSummary,
    ProviderBenchmarkDiffRow,
    ProviderBenchmarkRow,
    ContextCompressionReport,
    QueueAnalytics,
    QueueEscalation,
    PrivacyGuardReport,
    QueueReclaimReport,
    RedTeamHarnessReport,
    ReplayHarnessReport,
    ReviewAction,
    ReviewDecision,
    ReviewPayload,
    RetrievalReport,
    ResearchToolSpec,
    RunEvent,
    RunEvalDashboardReport,
    RunJob,
    RunLifecycleSummary,
    SectionCompare,
    SectionView,
    SourceReliabilityEvalResult,
    SourceInput,
    SLAPolicyRule,
    SLAPolicyOverrideRecord,
    SLAPolicySummary,
    TaskPriority,
    TrendPoint,
    PortfolioTrendExport,
    WeeklyOpsReportRecord,
    WeeklyOpsReport,
    TemporalEvalResult,
    utcnow,
    VectorChunkInput,
    VectorSearchRequest,
    VectorSearchResponse,
    VectorStoreStats,
)
from dossier_agent.repository import PostgresRunRepository
from dossier_agent.services.agent_contracts import build_agent_contract_report, run_agent_contract_harness
from dossier_agent.services.benchmark_export import build_benchmark_snapshot
from dossier_agent.services.changes import compare_digest_records, detect_ops_anomalies
from dossier_agent.services.compare import compare_artifact_versions
from dossier_agent.services.context_compression import build_context_compression_report
from dossier_agent.services.claim_verifier import build_claim_verification_report
from dossier_agent.services.digest import build_portfolio_digest
from dossier_agent.services.eval_dashboard import build_run_eval_dashboard_report
from dossier_agent.services.eval import (
    eval_claim_evidence_alignment,
    eval_source_reliability,
    eval_temporal_consistency,
)
from dossier_agent.services.evidence_graph import build_evidence_graph
from dossier_agent.services.evidence_firewall import build_evidence_firewall_report
from dossier_agent.services.confidence import build_confidence_budget_report
from dossier_agent.services.fake_llm import FakeLLMClient
from dossier_agent.services.failure_injection import run_failure_injection_demo
from dossier_agent.services.financial_fact_kernel import build_financial_fact_kernel_report
from dossier_agent.services.flight_recorder import build_flight_recorder_report
from dossier_agent.services.gaps import build_evidence_gap_report
from dossier_agent.services.gold import GoldRegressionResult, run_gold_regression
from dossier_agent.services.graph_trace import build_graph_trace
from dossier_agent.services.guardrails import build_policy_check_report
from dossier_agent.services.integrity_gate import build_memo_integrity_gate_report
from dossier_agent.services.interview import build_interview_demo_bundle, build_interview_packet
from dossier_agent.services.memory import build_memory_suggestions
from dossier_agent.services.multi_agent_review import build_multi_agent_review_report
from dossier_agent.multi_agent.agent_runtime import AgentRuntime
from dossier_agent.debate.debate_runtime import DebateRuntime, build_debate_input_from_state
from dossier_agent.debate.trace import DebateTraceWriter
from dossier_agent.services.notifications import build_notification_from_escalation, dedupe_notifications
from dossier_agent.services.llm import OpenAIClient
from dossier_agent.services.diagnostics import summarize_trace
from dossier_agent.services.data_sources import default_data_source_registry
from dossier_agent.services.provider_cache import build_provider_cache_store, load_pricing_config
from dossier_agent.services.provider_replay import build_provider_replay_store
from dossier_agent.services.provider_usage import summarize_provider_usage
from dossier_agent.services.red_team_harness import run_red_team_harness
from dossier_agent.services.replay_harness import build_replay_harness_report
from dossier_agent.services.risk_dossier import (
    SourceBuildError,
    auto_keep_both_conflict_actions,
    build_company_risk_question,
    build_company_risk_sources,
    resolve_sec_company_identity,
)
from dossier_agent.services.ops_automation import run_ops_cycle
from dossier_agent.services.ops import age_hours, build_portfolio_dashboard, build_portfolio_health, build_provider_benchmark, build_queue_analytics, build_queue_escalations, is_overdue, summarize_run_lifecycle
from dossier_agent.services.policy import apply_policy_overrides, get_sla_policy
from dossier_agent.services.privacy_guard import build_privacy_guard_report
from dossier_agent.services.prompt_eval import run_prompt_eval_suite
from dossier_agent.services.reporting import (
    build_actor_scorecards,
    build_benchmark_narrative_summary,
    build_portfolio_trend_export,
    build_weekly_ops_report,
    build_weekly_ops_report_record,
    compare_benchmark_snapshots,
)
from dossier_agent.services.review import apply_review_actions, build_review_payload, unresolved_conflicts, validate_review_actions
from dossier_agent.services.support import build_claim_support_matrix
from dossier_agent.services.vector_store import build_vector_store
from dossier_agent.worker import RunWorker
from dossier_agent.workflow import WorkflowService


class CreateRunRequest(BaseModel):
    question: str
    reviewer_id: str
    priority: TaskPriority = "normal"
    due_at: str | None = None
    sources: list[SourceInput]


class DataSourcePreviewRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    adapter: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)


class FlagshipRiskDossierRequest(BaseModel):
    ticker: str | None = None
    company: str | None = None
    cik: str | None = None
    reviewer_id: str = "flagship-reviewer"
    priority: TaskPriority = "high"
    news_limit: int = Field(default=8, ge=1, le=20)
    risk_limit: int = Field(default=8, ge=1, le=20)


class VectorDeleteRequest(BaseModel):
    tenant_id: str
    source_id: str | None = None


class VectorDeleteResponse(BaseModel):
    deleted: int


class VectorStaleRequest(BaseModel):
    tenant_id: str
    source_id: str
    current_text_by_chunk: dict[str, str] = Field(default_factory=dict)


class VectorStaleResponse(BaseModel):
    stale_chunk_ids: list[str] = Field(default_factory=list)


class FlagshipCompanyIdentityResponse(BaseModel):
    company_name: str
    ticker: str | None = None
    cik: str | None = None
    match_source: str


class FlagshipSourceSummaryResponse(BaseModel):
    label: str | None = None
    type: str
    adapter: str | None = None
    official_source: bool = False
    content_chars: int


class FlagshipSourceErrorResponse(BaseModel):
    adapter: str
    detail: str
    required: bool = False


class FlagshipLowConfidencePointResponse(BaseModel):
    point_type: str
    severity: str
    title: str
    detail: str
    evidence_ids: list[str] = Field(default_factory=list)
    score: float | None = None


class FlagshipRiskDossierResponse(BaseModel):
    run_id: str
    status: str
    question: str
    company: FlagshipCompanyIdentityResponse
    source_count: int
    sources: list[FlagshipSourceSummaryResponse]
    source_errors: list[FlagshipSourceErrorResponse] = Field(default_factory=list)
    markdown: str
    citations: list[EvidenceItem]
    conflicts: list[ConflictCard]
    low_confidence_points: list[FlagshipLowConfidencePointResponse]
    evidence_gaps: EvidenceGapReport
    policy_checks: PolicyCheckReport
    support_matrix: ClaimSupportMatrix
    provider_usage: ProviderUsageSummary
    provider_cache: ProviderCacheStats
    diagnostics_summary: dict[str, Any]
    confidence_budget: ConfidenceBudgetReport


class CreateRunResponse(BaseModel):
    run_id: str
    status: str
    current_step: str


class ActiveJobResponse(BaseModel):
    job_id: str
    job_type: str
    status: str
    attempt_count: int
    last_error: str | None = None


class RunStatusResponse(BaseModel):
    run_id: str
    question: str
    status: str
    current_step: str
    waiting_for_review: bool
    has_final_artifact: bool
    evidence_count: int
    conflict_count: int
    generation_progress: GenerationProgress
    created_at: str
    updated_at: str
    completed_at: str | None = None
    owner_id: str | None = None
    reviewer_id: str | None = None
    review_stage: str = "created"
    provider_mode: str = "fake"
    provider_model: str = "fake"
    provider_profile: str = "deterministic"
    priority: TaskPriority = "normal"
    due_at: str | None = None
    overdue: bool = False
    age_hours: float = 0.0
    submitted_for_review_at: str | None = None
    review_decision_at: str | None = None
    active_job: ActiveJobResponse | None = None
    error: str | None = None


class RunListItemResponse(BaseModel):
    run_id: str
    question: str
    status: str
    current_step: str
    updated_at: str
    has_final_artifact: bool
    error: str | None = None


class ResumeRunRequest(BaseModel):
    actions: list[ReviewAction] = Field(default_factory=list)
    approved: bool = True


class OwnerSubmitReviewRequest(BaseModel):
    actions: list[ReviewAction] = Field(default_factory=list)
    submission_note: str = ""


class ReviewerDecisionRequest(BaseModel):
    approved: bool
    decision_note: str = ""


class ExportResponse(BaseModel):
    run_id: str
    markdown: str
    citation_check: dict[str, Any]


class EvalRecordResponse(BaseModel):
    eval_id: str
    eval_type: str
    created_at: str
    result: dict[str, Any]


class AlignmentEvalResponse(BaseModel):
    run_id: str
    eval: AlignmentEvalResult


class SourceReliabilityEvalResponse(BaseModel):
    run_id: str
    eval: SourceReliabilityEvalResult


class TemporalEvalResponse(BaseModel):
    run_id: str
    eval: TemporalEvalResult


class ClaimSupportMatrixResponse(BaseModel):
    run_id: str
    matrix: ClaimSupportMatrix


class CompareLatestResponse(BaseModel):
    run_id: str
    current_version_id: str
    previous_version_id: str
    changed_section_count: int
    changed_sections: list[SectionCompare]
    citation_diff: dict[str, list[str]]


class TimelineEventResponse(BaseModel):
    event_id: str
    actor_id: str
    event_type: str
    payload: dict[str, Any]
    created_at: str


class ReviewQueueBucketResponse(BaseModel):
    needs_my_action: list[RunStatusResponse]
    needs_my_review: list[RunStatusResponse]
    returned_to_me: list[RunStatusResponse]
    completed_recently: list[RunStatusResponse]


class QueueEscalationResponse(BaseModel):
    run_id: str
    question: str
    severity: str
    target: str
    reason: str
    review_stage: str
    priority: str
    overdue_by_hours: float
    blocker_age_hours: float
    owner_id: str | None = None
    reviewer_id: str | None = None


class ReviewerLoadResponse(BaseModel):
    reviewer_id: str
    pending_reviews: int
    overdue_reviews: int
    completed_runs: int


class QueueAnalyticsResponse(BaseModel):
    actor_id: str
    snapshot_at: str
    total_runs: int
    open_runs: int
    completed_runs: int
    overdue_runs: int
    due_soon_runs: int
    urgent_runs: int
    needs_my_action: int
    needs_my_review: int
    returned_to_me: int
    avg_owner_review_hours: float
    avg_reviewer_review_hours: float
    avg_completion_hours: float
    bottleneck_stage: str
    stage_counts: dict[str, int]
    priority_counts: dict[str, int]
    oldest_open_run_id: str | None = None
    oldest_open_run_age_hours: float | None = None
    reviewer_load: list[ReviewerLoadResponse]


class RunLifecycleSummaryResponse(BaseModel):
    run_id: str
    priority: TaskPriority
    due_at: str | None = None
    overdue: bool
    age_hours: float
    total_completion_hours: float | None = None
    owner_review_rounds: int
    return_count: int
    owner_wait_hours: float
    reviewer_wait_hours: float
    current_blocker: str
    latest_submission_note: str | None = None
    latest_decision_note: str | None = None


class ExemplarRunResponse(BaseModel):
    run_id: str
    question: str
    label: str
    reason: str
    review_stage: str
    status: str
    priority: str
    overdue: bool
    evidence_count: int
    conflict_count: int
    eval_types: list[str]
    completion_hours: float | None = None
    return_count: int
    current_blocker: str


class PortfolioDashboardResponse(BaseModel):
    actor_id: str
    generated_at: str
    total_runs: int
    completed_runs: int
    open_runs: int
    failed_runs: int
    completion_rate: float
    avg_completion_hours: float
    avg_evidence_per_run: float
    avg_conflicts_per_run: float
    avg_returns_per_completed_run: float
    urgent_completion_rate: float
    eval_coverage_rate: float
    fully_audited_run_count: int
    citation_clean_rate: float
    stage_mix: dict[str, int]
    priority_mix: dict[str, int]
    exemplar_runs: list[ExemplarRunResponse]


class PortfolioHealthSummaryResponse(BaseModel):
    actor_id: str
    generated_at: str
    overdue_open_runs: int
    returned_run_count: int
    completed_without_evals: int
    fully_audited_runs: int
    fallback_heavy_runs: int
    unstable_run_count: int
    avg_provider_call_ms: float
    provider_cache_hit_rate: float = 0.0
    total_provider_tokens: int = 0
    estimated_provider_cost_usd: float | None = None
    avg_owner_wait_hours: float
    avg_reviewer_wait_hours: float
    review_rework_rate: float
    audit_coverage_rate: float
    top_risks: list[str]


class ProviderBenchmarkRowResponse(BaseModel):
    provider_key: str
    provider_mode: str
    provider_model: str
    provider_profile: str
    run_count: int
    completed_runs: int
    completion_rate: float
    unstable_run_count: int
    fallback_heavy_runs: int
    avg_completed_call_ms: float
    avg_fallback_rate: float
    avg_error_rate: float
    avg_total_trace_ms: float


class NotificationRecordResponse(BaseModel):
    notification_id: str
    run_id: str | None = None
    actor_id: str
    target_actor_id: str
    category: str
    channel: str
    severity: str
    title: str
    message: str
    payload: dict[str, Any]
    status: str
    created_at: str
    acknowledged_at: str | None = None


class SendNotificationsResponse(BaseModel):
    sent_count: int
    notifications: list[NotificationRecordResponse]


class PortfolioDigestRecordResponse(BaseModel):
    digest_id: str
    actor_id: str
    title: str
    markdown: str
    summary: dict[str, Any]
    created_at: str


class BenchmarkSnapshotRecordResponse(BaseModel):
    snapshot_id: str
    actor_id: str
    title: str
    markdown: str
    rows: list[ProviderBenchmarkRowResponse]
    created_at: str


class MetricDeltaResponse(BaseModel):
    metric: str
    current_value: float
    previous_value: float
    delta: float
    direction: str


class PortfolioDigestDiffResponse(BaseModel):
    actor_id: str
    current_digest_id: str
    previous_digest_id: str
    created_at: str
    metrics: list[MetricDeltaResponse]
    markdown_diff: str


class TrendPointResponse(BaseModel):
    label: str
    created_at: str
    completion_rate: float
    open_runs: float
    overdue_open_runs: float
    audit_coverage_rate: float
    avg_provider_call_ms: float
    unstable_run_count: float


class PortfolioTrendExportResponse(BaseModel):
    actor_id: str
    generated_at: str
    digest_points: list[TrendPointResponse]
    markdown: str
    csv: str


class ProviderBenchmarkDiffRowResponse(BaseModel):
    provider_key: str
    provider_model: str
    provider_profile: str
    metrics: list[MetricDeltaResponse]


class BenchmarkSnapshotDiffResponse(BaseModel):
    actor_id: str
    current_snapshot_id: str
    previous_snapshot_id: str
    created_at: str
    rows: list[ProviderBenchmarkDiffRowResponse]
    markdown: str


class WeeklyOpsReportResponse(BaseModel):
    actor_id: str
    generated_at: str
    markdown: str
    summary: dict[str, Any]


class WeeklyOpsReportRecordResponse(BaseModel):
    report_id: str
    actor_id: str
    title: str
    markdown: str
    summary: dict[str, Any]
    created_at: str


class ActorScorecardResponse(BaseModel):
    actor_id: str
    role_mix: list[str]
    total_runs: int
    completed_runs: int
    completion_rate: float
    avg_owner_wait_hours: float
    avg_reviewer_wait_hours: float
    return_count: int
    overdue_open_runs: int
    audit_coverage_rate: float


class BenchmarkNarrativeSummaryResponse(BaseModel):
    actor_id: str
    generated_at: str
    headline: str
    narratives: list[str]
    markdown: str


class TrendPointResponse(BaseModel):
    label: str
    created_at: str
    completion_rate: float
    open_runs: float
    overdue_open_runs: float
    audit_coverage_rate: float
    avg_provider_call_ms: float
    unstable_run_count: float


class PortfolioTrendExportResponse(BaseModel):
    actor_id: str
    generated_at: str
    digest_points: list[TrendPointResponse]
    markdown: str
    csv: str


class OpsAnomalyResponse(BaseModel):
    anomaly_id: str
    actor_id: str
    severity: str
    category: str
    title: str
    detail: str
    metric: str
    current_value: float
    previous_value: float
    status: str
    created_at: str
    acknowledged_at: str | None = None
    resolution_note: str | None = None
    resolved_by: str | None = None
    resolved_at: str | None = None


class SLAPolicyRuleResponse(BaseModel):
    priority: str
    owner_wait_hours: float
    reviewer_wait_hours: float
    overdue_critical_hours: float


class SLAPolicySummaryResponse(BaseModel):
    actor_id: str | None = None
    generated_at: str
    rules: list[SLAPolicyRuleResponse]


class SLAPolicyOverrideRequest(BaseModel):
    priority: TaskPriority
    owner_wait_hours: float | None = None
    reviewer_wait_hours: float | None = None
    overdue_critical_hours: float | None = None


class SLAPolicyOverrideResponse(BaseModel):
    override_id: str
    actor_id: str
    priority: str
    owner_wait_hours: float | None = None
    reviewer_wait_hours: float | None = None
    overdue_critical_hours: float | None = None
    created_at: str
    updated_at: str


class ResolveOpsAnomalyRequest(BaseModel):
    resolution_note: str


class OpsCycleActorResultResponse(BaseModel):
    actor_id: str
    notification_count: int
    digest_created: bool
    benchmark_exported: bool
    escalation_count: int
    open_runs: int


class OpsCycleResponse(BaseModel):
    actor_count: int
    total_notifications: int
    digests_created: int
    benchmarks_exported: int
    results: list[OpsCycleActorResultResponse]


class OpsCycleRecordResponse(BaseModel):
    cycle_id: str
    scope: str
    requested_by: str
    actor_id: str | None = None
    actor_count: int
    total_notifications: int
    digests_created: int
    benchmarks_exported: int
    results: list[OpsCycleActorResultResponse]
    created_at: str


class RunDiagnosticsSummaryResponse(BaseModel):
    generated_at: str
    health: str
    total_trace_events: int
    completed_calls: int
    success_count: int
    fallback_count: int
    error_count: int
    skipped_count: int
    fallback_rate: float
    error_rate: float
    avg_duration_ms: float
    total_duration_ms: float
    provider_cache_hits: int = 0
    provider_cache_misses: int = 0
    provider_cache_hit_rate: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None
    slowest_call: dict[str, Any] | None = None
    stage_counts: dict[str, int]
    operation_counts: dict[str, int]


class StructuredMultiAgentReviewResponse(BaseModel):
    run_id: str
    claims_reviewed: int = 0
    reviewers: list[str] = Field(default_factory=list)
    unsupported_claims: int = 0
    weakly_supported_claims: int = 0
    contradicted_claims: int = 0
    critiques: list[dict[str, Any]] = Field(default_factory=list)
    aggregated_verdicts: list[dict[str, Any]] = Field(default_factory=list)
    revision_plan: dict[str, Any] = Field(default_factory=dict)
    trace_path: str = ""
    agents: list[dict[str, Any]] = Field(default_factory=list)
    decision_impact: str = "needs_review"


class SupervisorDispatchResponse(BaseModel):
    run_id: str
    assigned_agents: list[str] = Field(default_factory=list)
    messages_created: int = 0
    completed: bool = False
    intent: str = ""
    results: list[dict[str, Any]] = Field(default_factory=list)


class MultiAgentDebateResponse(BaseModel):
    run_id: str
    claims_reviewed: int = 0
    rounds: int = 0
    supported: int = 0
    weakly_supported: int = 0
    unsupported: int = 0
    contradicted: int = 0
    should_block_publish: bool = False
    should_regenerate: bool = False
    should_request_more_evidence: bool = False
    trace_path: str = ""


def _serialize_job(job: RunJob | None) -> ActiveJobResponse | None:
    if job is None:
        return None
    return ActiveJobResponse(
        job_id=job.job_id,
        job_type=job.job_type,
        status=job.status,
        attempt_count=job.attempt_count,
        last_error=job.last_error,
    )


def _require_actor(x_dossier_actor: str | None) -> str:
    actor_id = (x_dossier_actor or "").strip()
    if not actor_id:
        raise HTTPException(status_code=400, detail="X-Dossier-Actor header is required.")
    return actor_id


def _parse_due_at(value: str | None) -> datetime | None:
    if value is None or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="due_at must be a valid ISO datetime.") from exc


def _timeline_response(events: list[RunEvent]) -> list[TimelineEventResponse]:
    return [
        TimelineEventResponse(
            event_id=event.event_id,
            actor_id=event.actor_id,
            event_type=event.event_type,
            payload=event.payload,
            created_at=event.created_at.isoformat(),
        )
        for event in events
    ]


def _queue_analytics_response(analytics: QueueAnalytics) -> QueueAnalyticsResponse:
    return QueueAnalyticsResponse(
        actor_id=analytics.actor_id,
        snapshot_at=analytics.snapshot_at.isoformat(),
        total_runs=analytics.total_runs,
        open_runs=analytics.open_runs,
        completed_runs=analytics.completed_runs,
        overdue_runs=analytics.overdue_runs,
        due_soon_runs=analytics.due_soon_runs,
        urgent_runs=analytics.urgent_runs,
        needs_my_action=analytics.needs_my_action,
        needs_my_review=analytics.needs_my_review,
        returned_to_me=analytics.returned_to_me,
        avg_owner_review_hours=analytics.avg_owner_review_hours,
        avg_reviewer_review_hours=analytics.avg_reviewer_review_hours,
        avg_completion_hours=analytics.avg_completion_hours,
        bottleneck_stage=analytics.bottleneck_stage,
        stage_counts=analytics.stage_counts,
        priority_counts=analytics.priority_counts,
        oldest_open_run_id=analytics.oldest_open_run_id,
        oldest_open_run_age_hours=analytics.oldest_open_run_age_hours,
        reviewer_load=[
            ReviewerLoadResponse(
                reviewer_id=item.reviewer_id,
                pending_reviews=item.pending_reviews,
                overdue_reviews=item.overdue_reviews,
                completed_runs=item.completed_runs,
            )
            for item in analytics.reviewer_load
        ],
    )


def _lifecycle_response(summary: RunLifecycleSummary) -> RunLifecycleSummaryResponse:
    return RunLifecycleSummaryResponse(
        run_id=summary.run_id,
        priority=summary.priority,
        due_at=summary.due_at.isoformat() if summary.due_at else None,
        overdue=summary.overdue,
        age_hours=summary.age_hours,
        total_completion_hours=summary.total_completion_hours,
        owner_review_rounds=summary.owner_review_rounds,
        return_count=summary.return_count,
        owner_wait_hours=summary.owner_wait_hours,
        reviewer_wait_hours=summary.reviewer_wait_hours,
        current_blocker=summary.current_blocker,
        latest_submission_note=summary.latest_submission_note,
        latest_decision_note=summary.latest_decision_note,
    )


def _exemplar_response(exemplar: ExemplarRun) -> ExemplarRunResponse:
    return ExemplarRunResponse(
        run_id=exemplar.run_id,
        question=exemplar.question,
        label=exemplar.label,
        reason=exemplar.reason,
        review_stage=exemplar.review_stage,
        status=exemplar.status,
        priority=exemplar.priority,
        overdue=exemplar.overdue,
        evidence_count=exemplar.evidence_count,
        conflict_count=exemplar.conflict_count,
        eval_types=exemplar.eval_types,
        completion_hours=exemplar.completion_hours,
        return_count=exemplar.return_count,
        current_blocker=exemplar.current_blocker,
    )


def _portfolio_dashboard_response(dashboard: PortfolioDashboard) -> PortfolioDashboardResponse:
    return PortfolioDashboardResponse(
        actor_id=dashboard.actor_id,
        generated_at=dashboard.generated_at.isoformat(),
        total_runs=dashboard.total_runs,
        completed_runs=dashboard.completed_runs,
        open_runs=dashboard.open_runs,
        failed_runs=dashboard.failed_runs,
        completion_rate=dashboard.completion_rate,
        avg_completion_hours=dashboard.avg_completion_hours,
        avg_evidence_per_run=dashboard.avg_evidence_per_run,
        avg_conflicts_per_run=dashboard.avg_conflicts_per_run,
        avg_returns_per_completed_run=dashboard.avg_returns_per_completed_run,
        urgent_completion_rate=dashboard.urgent_completion_rate,
        eval_coverage_rate=dashboard.eval_coverage_rate,
        fully_audited_run_count=dashboard.fully_audited_run_count,
        citation_clean_rate=dashboard.citation_clean_rate,
        stage_mix=dashboard.stage_mix,
        priority_mix=dashboard.priority_mix,
        exemplar_runs=[_exemplar_response(exemplar) for exemplar in dashboard.exemplar_runs],
    )


def _portfolio_health_response(health: PortfolioHealthSummary) -> PortfolioHealthSummaryResponse:
    return PortfolioHealthSummaryResponse(
        actor_id=health.actor_id,
        generated_at=health.generated_at.isoformat(),
        overdue_open_runs=health.overdue_open_runs,
        returned_run_count=health.returned_run_count,
        completed_without_evals=health.completed_without_evals,
        fully_audited_runs=health.fully_audited_runs,
        fallback_heavy_runs=health.fallback_heavy_runs,
        unstable_run_count=health.unstable_run_count,
        avg_provider_call_ms=health.avg_provider_call_ms,
        provider_cache_hit_rate=health.provider_cache_hit_rate,
        total_provider_tokens=health.total_provider_tokens,
        estimated_provider_cost_usd=health.estimated_provider_cost_usd,
        avg_owner_wait_hours=health.avg_owner_wait_hours,
        avg_reviewer_wait_hours=health.avg_reviewer_wait_hours,
        review_rework_rate=health.review_rework_rate,
        audit_coverage_rate=health.audit_coverage_rate,
        top_risks=health.top_risks,
    )


def _queue_escalation_response(item: QueueEscalation) -> QueueEscalationResponse:
    return QueueEscalationResponse(
        run_id=item.run_id,
        question=item.question,
        severity=item.severity,
        target=item.target,
        reason=item.reason,
        review_stage=item.review_stage,
        priority=item.priority,
        overdue_by_hours=item.overdue_by_hours,
        blocker_age_hours=item.blocker_age_hours,
        owner_id=item.owner_id,
        reviewer_id=item.reviewer_id,
    )


def _provider_benchmark_row_response(row: ProviderBenchmarkRow) -> ProviderBenchmarkRowResponse:
    return ProviderBenchmarkRowResponse(
        provider_key=row.provider_key,
        provider_mode=row.provider_mode,
        provider_model=row.provider_model,
        provider_profile=row.provider_profile,
        run_count=row.run_count,
        completed_runs=row.completed_runs,
        completion_rate=row.completion_rate,
        unstable_run_count=row.unstable_run_count,
        fallback_heavy_runs=row.fallback_heavy_runs,
        avg_completed_call_ms=row.avg_completed_call_ms,
        avg_fallback_rate=row.avg_fallback_rate,
        avg_error_rate=row.avg_error_rate,
        avg_total_trace_ms=row.avg_total_trace_ms,
    )


def _notification_response(record: NotificationRecord) -> NotificationRecordResponse:
    return NotificationRecordResponse(
        notification_id=record.notification_id,
        run_id=record.run_id,
        actor_id=record.actor_id,
        target_actor_id=record.target_actor_id,
        category=record.category,
        channel=record.channel,
        severity=record.severity,
        title=record.title,
        message=record.message,
        payload=record.payload,
        status=record.status,
        created_at=record.created_at.isoformat(),
        acknowledged_at=record.acknowledged_at.isoformat() if record.acknowledged_at else None,
    )


def _portfolio_digest_response(record: PortfolioDigestRecord) -> PortfolioDigestRecordResponse:
    return PortfolioDigestRecordResponse(
        digest_id=record.digest_id,
        actor_id=record.actor_id,
        title=record.title,
        markdown=record.markdown,
        summary=record.summary,
        created_at=record.created_at.isoformat(),
    )


def _benchmark_snapshot_response(record: BenchmarkSnapshotRecord) -> BenchmarkSnapshotRecordResponse:
    return BenchmarkSnapshotRecordResponse(
        snapshot_id=record.snapshot_id,
        actor_id=record.actor_id,
        title=record.title,
        markdown=record.markdown,
        rows=[_provider_benchmark_row_response(row) for row in record.rows],
        created_at=record.created_at.isoformat(),
    )


def _metric_delta_response(metric: MetricDelta) -> MetricDeltaResponse:
    return MetricDeltaResponse(
        metric=metric.metric,
        current_value=metric.current_value,
        previous_value=metric.previous_value,
        delta=metric.delta,
        direction=metric.direction,
    )


def _portfolio_digest_diff_response(diff: PortfolioDigestDiff) -> PortfolioDigestDiffResponse:
    return PortfolioDigestDiffResponse(
        actor_id=diff.actor_id,
        current_digest_id=diff.current_digest_id,
        previous_digest_id=diff.previous_digest_id,
        created_at=diff.created_at.isoformat(),
        metrics=[_metric_delta_response(metric) for metric in diff.metrics],
        markdown_diff=diff.markdown_diff,
    )


def _trend_point_response(point: TrendPoint) -> TrendPointResponse:
    return TrendPointResponse(
        label=point.label,
        created_at=point.created_at.isoformat(),
        completion_rate=point.completion_rate,
        open_runs=point.open_runs,
        overdue_open_runs=point.overdue_open_runs,
        audit_coverage_rate=point.audit_coverage_rate,
        avg_provider_call_ms=point.avg_provider_call_ms,
        unstable_run_count=point.unstable_run_count,
    )


def _portfolio_trend_export_response(export: PortfolioTrendExport) -> PortfolioTrendExportResponse:
    return PortfolioTrendExportResponse(
        actor_id=export.actor_id,
        generated_at=export.generated_at.isoformat(),
        digest_points=[_trend_point_response(point) for point in export.digest_points],
        markdown=export.markdown,
        csv=export.csv,
    )


def _provider_benchmark_diff_row_response(row: ProviderBenchmarkDiffRow) -> ProviderBenchmarkDiffRowResponse:
    return ProviderBenchmarkDiffRowResponse(
        provider_key=row.provider_key,
        provider_model=row.provider_model,
        provider_profile=row.provider_profile,
        metrics=[_metric_delta_response(metric) for metric in row.metrics],
    )


def _benchmark_snapshot_diff_response(diff) -> BenchmarkSnapshotDiffResponse:
    return BenchmarkSnapshotDiffResponse(
        actor_id=diff.actor_id,
        current_snapshot_id=diff.current_snapshot_id,
        previous_snapshot_id=diff.previous_snapshot_id,
        created_at=diff.created_at.isoformat(),
        rows=[_provider_benchmark_diff_row_response(row) for row in diff.rows],
        markdown=diff.markdown,
    )


def _weekly_ops_report_response(report: WeeklyOpsReport) -> WeeklyOpsReportResponse:
    return WeeklyOpsReportResponse(
        actor_id=report.actor_id,
        generated_at=report.generated_at.isoformat(),
        markdown=report.markdown,
        summary=report.summary,
    )


def _weekly_ops_report_record_response(record: WeeklyOpsReportRecord) -> WeeklyOpsReportRecordResponse:
    return WeeklyOpsReportRecordResponse(
        report_id=record.report_id,
        actor_id=record.actor_id,
        title=record.title,
        markdown=record.markdown,
        summary=record.summary,
        created_at=record.created_at.isoformat(),
    )


def _actor_scorecard_response(card: ActorScorecard) -> ActorScorecardResponse:
    return ActorScorecardResponse(
        actor_id=card.actor_id,
        role_mix=card.role_mix,
        total_runs=card.total_runs,
        completed_runs=card.completed_runs,
        completion_rate=card.completion_rate,
        avg_owner_wait_hours=card.avg_owner_wait_hours,
        avg_reviewer_wait_hours=card.avg_reviewer_wait_hours,
        return_count=card.return_count,
        overdue_open_runs=card.overdue_open_runs,
        audit_coverage_rate=card.audit_coverage_rate,
    )


def _benchmark_narrative_response(summary: BenchmarkNarrativeSummary) -> BenchmarkNarrativeSummaryResponse:
    return BenchmarkNarrativeSummaryResponse(
        actor_id=summary.actor_id,
        generated_at=summary.generated_at.isoformat(),
        headline=summary.headline,
        narratives=summary.narratives,
        markdown=summary.markdown,
    )


def _debate_response(output) -> MultiAgentDebateResponse:
    counts = {label: len([verdict for verdict in output.verdicts if verdict.final_verdict == label]) for label in ["supported", "weakly_supported", "unsupported", "contradicted"]}
    return MultiAgentDebateResponse(
        run_id=output.run_id,
        claims_reviewed=output.claims_reviewed,
        rounds=len(output.rounds),
        supported=counts["supported"],
        weakly_supported=counts["weakly_supported"],
        unsupported=counts["unsupported"],
        contradicted=counts["contradicted"],
        should_block_publish=output.should_block_publish,
        should_regenerate=output.should_regenerate,
        should_request_more_evidence=output.should_request_more_evidence,
        trace_path=f"runs/{output.run_id}/multi_agent_debate.json",
    )


def _ops_anomaly_response(item: OpsAnomaly) -> OpsAnomalyResponse:
    return OpsAnomalyResponse(
        anomaly_id=item.anomaly_id,
        actor_id=item.actor_id,
        severity=item.severity,
        category=item.category,
        title=item.title,
        detail=item.detail,
        metric=item.metric,
        current_value=item.current_value,
        previous_value=item.previous_value,
        status=item.status,
        created_at=item.created_at.isoformat(),
        acknowledged_at=item.acknowledged_at.isoformat() if item.acknowledged_at else None,
        resolution_note=item.resolution_note,
        resolved_by=item.resolved_by,
        resolved_at=item.resolved_at.isoformat() if item.resolved_at else None,
    )


def _sla_policy_response(summary: SLAPolicySummary) -> SLAPolicySummaryResponse:
    return SLAPolicySummaryResponse(
        actor_id=summary.actor_id,
        generated_at=summary.generated_at.isoformat(),
        rules=[
            SLAPolicyRuleResponse(
                priority=rule.priority,
                owner_wait_hours=rule.owner_wait_hours,
                reviewer_wait_hours=rule.reviewer_wait_hours,
                overdue_critical_hours=rule.overdue_critical_hours,
            )
            for rule in summary.rules
        ],
    )


def _sla_policy_override_response(record: SLAPolicyOverrideRecord) -> SLAPolicyOverrideResponse:
    return SLAPolicyOverrideResponse(
        override_id=record.override_id,
        actor_id=record.actor_id,
        priority=record.priority,
        owner_wait_hours=record.owner_wait_hours,
        reviewer_wait_hours=record.reviewer_wait_hours,
        overdue_critical_hours=record.overdue_critical_hours,
        created_at=record.created_at.isoformat(),
        updated_at=record.updated_at.isoformat(),
    )


def _ops_cycle_record_response(record: OpsCycleRecord) -> OpsCycleRecordResponse:
    return OpsCycleRecordResponse(
        cycle_id=record.cycle_id,
        scope=record.scope,
        requested_by=record.requested_by,
        actor_id=record.actor_id,
        actor_count=record.actor_count,
        total_notifications=record.total_notifications,
        digests_created=record.digests_created,
        benchmarks_exported=record.benchmarks_exported,
        results=[OpsCycleActorResultResponse(**item.model_dump(mode="json")) for item in record.results],
        created_at=record.created_at.isoformat(),
    )


def _flagship_source_response(source: SourceInput) -> FlagshipSourceSummaryResponse:
    return FlagshipSourceSummaryResponse(
        label=source.label,
        type=source.type,
        adapter=source.metadata.get("adapter"),
        official_source=bool(source.metadata.get("official_source")),
        content_chars=len(source.content),
    )


def _flagship_source_error_response(error: SourceBuildError) -> FlagshipSourceErrorResponse:
    return FlagshipSourceErrorResponse(
        adapter=error.adapter,
        detail=error.detail,
        required=error.required,
    )


def _flagship_low_confidence_points(
    gaps: EvidenceGapReport,
    support: ClaimSupportMatrix,
    policy: PolicyCheckReport,
) -> list[FlagshipLowConfidencePointResponse]:
    points: list[FlagshipLowConfidencePointResponse] = []
    for gap in gaps.gaps:
        if gap.severity in {"critical", "warning"}:
            points.append(
                FlagshipLowConfidencePointResponse(
                    point_type="evidence_gap",
                    severity=gap.severity,
                    title=gap.title,
                    detail=gap.detail,
                    evidence_ids=gap.related_evidence_ids,
                )
            )
    for row in support.rows:
        if row.support_label in {"weak", "unsupported"}:
            points.append(
                FlagshipLowConfidencePointResponse(
                    point_type="claim_support",
                    severity="critical" if row.support_label == "unsupported" else "warning",
                    title=f"{row.support_label.title()} support claim",
                    detail=row.claim,
                    evidence_ids=row.evidence_ids,
                    score=row.support_score,
                )
            )
    for check in policy.checks:
        if check.status in {"fail", "warn"}:
            points.append(
                FlagshipLowConfidencePointResponse(
                    point_type="policy_check",
                    severity=check.severity,
                    title=check.title,
                    detail=check.detail,
                    evidence_ids=check.evidence_ids,
                )
            )

    deduped: list[FlagshipLowConfidencePointResponse] = []
    seen: set[tuple[str, str, str]] = set()
    for point in points:
        key = (point.point_type, point.title, point.detail)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(point)
    severity_rank = {"critical": 0, "warning": 1, "info": 2}
    return sorted(deduped, key=lambda point: (severity_rank.get(point.severity, 9), point.point_type, point.title))


def _build_status_response(workflow: WorkflowService, run_id: str) -> RunStatusResponse:
    state = workflow.get_run(run_id)
    active_job = workflow.repo.get_active_job(run_id)
    return RunStatusResponse(
        run_id=state.run_id,
        question=state.question,
        status=state.status,
        current_step=state.current_step,
        waiting_for_review=state.status == "awaiting_review",
        has_final_artifact=state.final_memo is not None,
        evidence_count=len(state.evidence_items),
        conflict_count=len(state.conflicts),
        generation_progress=state.generation_progress,
        created_at=state.created_at.isoformat(),
        updated_at=state.updated_at.isoformat(),
        completed_at=state.completed_at.isoformat() if state.completed_at else None,
        active_job=_serialize_job(active_job),
        error=state.error,
        owner_id=state.owner_id,
        reviewer_id=state.reviewer_id,
        review_stage=state.review_stage,
        provider_mode=state.provider_mode,
        provider_model=state.provider_model,
        provider_profile=state.provider_profile,
        priority=state.priority,
        due_at=state.due_at.isoformat() if state.due_at else None,
        overdue=is_overdue(state),
        age_hours=age_hours(state),
        submitted_for_review_at=state.submitted_for_review_at.isoformat() if state.submitted_for_review_at else None,
        review_decision_at=state.review_decision_at.isoformat() if state.review_decision_at else None,
    )


def _priority_rank(priority: str) -> int:
    return {"urgent": 0, "high": 1, "normal": 2, "low": 3}.get(priority, 9)


def _sort_queue_items(items: list[RunStatusResponse]) -> list[RunStatusResponse]:
    return sorted(
        items,
        key=lambda item: (
            0 if item.overdue else 1,
            _priority_rank(item.priority),
            item.due_at or "9999-12-31T00:00:00+00:00",
            -item.age_hours,
        ),
    )


def _pick_interview_state(states: list) -> Any:
    if not states:
        raise HTTPException(status_code=400, detail="At least one run is required to build an interview packet.")
    completed = [state for state in states if state.status == "completed" and state.final_memo is not None]
    if completed:
        return sorted(completed, key=lambda state: (len(state.conflicts), len(state.evidence_items)), reverse=True)[0]
    active = [state for state in states if state.evidence_items]
    if active:
        return sorted(active, key=lambda state: (len(state.conflicts), len(state.evidence_items)), reverse=True)[0]
    return states[0]


def create_app(
    settings: Settings | None = None,
    workflow: WorkflowService | None = None,
) -> FastAPI:
    app = FastAPI(title="Dossier Agent API", version="0.1.0")
    resolved_settings = settings or get_settings()

    if workflow is None:
        repo = PostgresRunRepository(resolved_settings)
        if resolved_settings.llm_mode == "fake":
            llm = FakeLLMClient()
        else:
            if not resolved_settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is required when DOSSIER_LLM_MODE is not 'fake'.")
            llm = OpenAIClient(
                api_key=resolved_settings.openai_api_key,
                model=resolved_settings.openai_model,
                base_url=resolved_settings.openai_base_url,
                timeout_seconds=resolved_settings.openai_timeout_seconds,
                max_retries=resolved_settings.openai_max_retries,
                retry_backoff_seconds=resolved_settings.openai_retry_backoff_seconds,
                provider_profile=resolved_settings.provider_profile,
                reasoning_effort=resolved_settings.openai_reasoning_effort,
                audit_reasoning_effort=resolved_settings.openai_audit_reasoning_effort,
                response_cache_max_items=resolved_settings.openai_response_cache_max_items,
                cache_store=build_provider_cache_store(resolved_settings),
                pricing=load_pricing_config(resolved_settings.openai_provider_pricing_json),
                replay_store=build_provider_replay_store(resolved_settings),
                provider_replay_mode=resolved_settings.openai_provider_replay_mode,
            )
        workflow = WorkflowService(
            repo=repo,
            llm=llm,
            retrieval_mode=resolved_settings.retrieval_mode,
            conflict_judge_workers=resolved_settings.conflict_judge_workers,
            repair_max_rounds=resolved_settings.repair_max_rounds,
            repair_official_sources_only=resolved_settings.repair_official_sources_only,
        )

    app.state.workflow = workflow
    app.state.worker = RunWorker(
        repo=workflow.repo,
        workflow=workflow,
        concurrency=resolved_settings.worker_concurrency,
        max_active_jobs=resolved_settings.max_active_jobs,
        lease_timeout_seconds=resolved_settings.queue_lease_timeout_seconds,
        max_attempts=resolved_settings.queue_max_attempts,
    )
    app.state.vector_store = build_vector_store(resolved_settings)
    app.state.settings = resolved_settings

    @app.get("/healthz")
    async def healthcheck() -> dict[str, str]:
        return {"status": "ok", "llm_mode": resolved_settings.llm_mode}

    @app.post("/api/evals/gold/regression", response_model=GoldRegressionResult)
    async def run_gold_regression_endpoint() -> GoldRegressionResult:
        return run_gold_regression()

    @app.post("/api/evals/prompt-suite", response_model=PromptEvalSuiteRecord)
    async def run_prompt_eval_suite_endpoint(
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> PromptEvalSuiteRecord:
        actor_id = (x_dossier_actor or "system").strip() or "system"
        record = run_prompt_eval_suite(actor_id=actor_id)
        return app.state.workflow.repo.save_prompt_eval_suite(record)

    @app.get("/api/evals/prompt-suite/history", response_model=list[PromptEvalSuiteRecord])
    async def list_prompt_eval_suite_history(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
        limit: int = 20,
    ) -> list[PromptEvalSuiteRecord]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip() or None
        return app.state.workflow.repo.list_prompt_eval_suites(actor_id=resolved_actor, limit=limit)

    @app.post("/api/interview/demo-bundle/export", response_model=InterviewDemoBundle)
    async def export_interview_demo_bundle(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> InterviewDemoBundle:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        all_states = app.state.workflow.repo.list_runs(limit=500)
        states = [state for state in all_states if resolved_actor in {state.owner_id, state.reviewer_id}]
        if not states:
            raise HTTPException(status_code=400, detail="At least one run is required to build a demo bundle.")
        events_by_run = {state.run_id: app.state.workflow.get_timeline(state.run_id) for state in states}
        provider_rows = build_provider_benchmark(states)
        prompt_suite = next(iter(app.state.workflow.repo.list_prompt_eval_suites(actor_id=resolved_actor, limit=1)), None)
        bundle = build_interview_demo_bundle(resolved_actor, states, events_by_run, provider_rows, prompt_suite)
        return app.state.workflow.repo.save_interview_demo_bundle(bundle)

    @app.get("/api/interview/demo-bundle/history", response_model=list[InterviewDemoBundle])
    async def list_interview_demo_bundles(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
        limit: int = 20,
    ) -> list[InterviewDemoBundle]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        return app.state.workflow.repo.list_interview_demo_bundles(resolved_actor, limit=limit)

    @app.post("/api/interview/packet", response_model=InterviewPacket)
    async def export_interview_packet(
        run_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> InterviewPacket:
        actor_id = (x_dossier_actor or "system").strip() or "system"
        if run_id:
            state = app.state.workflow.get_run(run_id)
        else:
            states = app.state.workflow.repo.list_runs(limit=500)
            state = _pick_interview_state(states)
        failure_report = run_failure_injection_demo()
        return build_interview_packet(
            actor_id=actor_id,
            flight_recorder=build_flight_recorder_report(state),
            confidence_budget=build_confidence_budget_report(state),
            failure_injection=failure_report.model_dump(mode="json"),
            multi_agent_review=build_multi_agent_review_report(state),
        )

    @app.post("/api/runs", response_model=CreateRunResponse)
    async def create_run_endpoint(
        req: CreateRunRequest,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> CreateRunResponse:
        actor_id = _require_actor(x_dossier_actor)
        state = app.state.workflow.initialize_run(req.question, req.sources)
        state.owner_id = actor_id
        state.reviewer_id = req.reviewer_id
        state.priority = req.priority
        state.due_at = _parse_due_at(req.due_at)
        state.review_stage = "created"
        app.state.workflow.repo.update_run(state)
        app.state.workflow.log_event(
            state.run_id,
            actor_id,
            "run_created",
            {"question": req.question, "priority": req.priority, "due_at": req.due_at or ""},
        )
        app.state.workflow.log_event(state.run_id, actor_id, "owner_assigned", {"owner_id": actor_id})
        app.state.workflow.log_event(state.run_id, actor_id, "reviewer_assigned", {"reviewer_id": req.reviewer_id})
        app.state.workflow.repo.enqueue_job(RunJob(run_id=state.run_id, job_type="create_run"))
        return CreateRunResponse(
            run_id=state.run_id,
            status=state.status,
            current_step=state.current_step,
        )

    @app.post("/api/data-sources/preview", response_model=list[SourceInput])
    async def preview_data_source(req: DataSourcePreviewRequest) -> list[SourceInput]:
        config = dict(req.model_extra or {})
        config.update(req.config)
        adapter = req.adapter or config.get("adapter") or config.get("adapter_id")
        if not adapter:
            raise HTTPException(status_code=400, detail="Adapter id is required.")
        config["adapter"] = adapter
        try:
            return default_data_source_registry().preview(config)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/tools/registry", response_model=list[ResearchToolSpec])
    async def get_tools_registry() -> list[ResearchToolSpec]:
        return default_data_source_registry().tool_specs()

    @app.post("/api/tools/preview", response_model=list[SourceInput])
    async def preview_tool(req: DataSourcePreviewRequest) -> list[SourceInput]:
        config = dict(req.model_extra or {})
        config.update(req.config)
        tool_id = req.adapter or config.get("tool_id") or config.get("adapter") or config.get("adapter_id")
        if not tool_id:
            raise HTTPException(status_code=400, detail="Tool id is required.")
        try:
            return default_data_source_registry().preview_tool(str(tool_id), config)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/vector-store/upsert", response_model=dict[str, int])
    async def vector_store_upsert(chunks: list[VectorChunkInput]) -> dict[str, int]:
        return {"upserted": app.state.vector_store.upsert(chunks)}

    @app.post("/api/vector-store/query", response_model=VectorSearchResponse)
    async def vector_store_query(req: VectorSearchRequest) -> VectorSearchResponse:
        return app.state.vector_store.query(
            tenant_id=req.tenant_id,
            query_text=req.query_text,
            top_k=req.top_k,
            metadata_filter=req.metadata_filter,
        )

    @app.post("/api/vector-store/delete", response_model=VectorDeleteResponse)
    async def vector_store_delete(req: VectorDeleteRequest) -> VectorDeleteResponse:
        if req.source_id:
            deleted = app.state.vector_store.delete_by_source(req.tenant_id, req.source_id)
        else:
            deleted = app.state.vector_store.delete_by_tenant(req.tenant_id)
        return VectorDeleteResponse(deleted=deleted)

    @app.post("/api/vector-store/stale", response_model=VectorStaleResponse)
    async def vector_store_stale(req: VectorStaleRequest) -> VectorStaleResponse:
        return VectorStaleResponse(
            stale_chunk_ids=app.state.vector_store.stale_chunks(
                tenant_id=req.tenant_id,
                source_id=req.source_id,
                current_text_by_chunk=req.current_text_by_chunk,
            )
        )

    @app.get("/api/vector-store/stats", response_model=VectorStoreStats)
    async def vector_store_stats() -> VectorStoreStats:
        return app.state.vector_store.stats()

    @app.post("/api/flagship/risk-dossier", response_model=FlagshipRiskDossierResponse)
    async def create_flagship_risk_dossier(
        req: FlagshipRiskDossierRequest,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> FlagshipRiskDossierResponse:
        actor_id = _require_actor(x_dossier_actor)
        try:
            company = resolve_sec_company_identity(ticker=req.ticker, company=req.company, cik=req.cik)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Company lookup failed: {exc}") from exc

        sources, source_errors = build_company_risk_sources(
            company,
            news_limit=req.news_limit,
            risk_limit=req.risk_limit,
        )
        if not sources:
            raise HTTPException(
                status_code=502,
                detail={
                    "message": "No usable sources were retrieved for the risk dossier.",
                    "source_errors": [_flagship_source_error_response(error).model_dump() for error in source_errors],
                },
            )

        question = build_company_risk_question(company)
        try:
            state = app.state.workflow.initialize_run(question, sources)
            state.owner_id = actor_id
            state.reviewer_id = req.reviewer_id.strip() or "flagship-reviewer"
            state.priority = req.priority
            state.review_stage = "created"
            app.state.workflow.repo.update_run(state)
            app.state.workflow.log_event(
                state.run_id,
                actor_id,
                "run_created",
                {
                    "workflow": "flagship_risk_dossier",
                    "company": company.company_name,
                    "ticker": company.ticker or "",
                    "cik": company.cik or "",
                    "source_count": len(sources),
                },
            )
            app.state.workflow.log_event(state.run_id, actor_id, "owner_assigned", {"owner_id": actor_id})
            app.state.workflow.log_event(state.run_id, actor_id, "reviewer_assigned", {"reviewer_id": state.reviewer_id})

            state = app.state.workflow.process_run(state.run_id)
            actions = auto_keep_both_conflict_actions([conflict.id for conflict in state.conflicts])
            if actions:
                app.state.workflow.log_event(
                    state.run_id,
                    actor_id,
                    "owner_review_submitted",
                    {
                        "workflow": "flagship_risk_dossier",
                        "action_count": len(actions),
                        "auto_resolution": "keep_both",
                    },
                )
            app.state.workflow.log_event(
                state.run_id,
                state.reviewer_id or actor_id,
                "reviewer_approved",
                {"workflow": "flagship_risk_dossier", "auto_approved": True},
            )
            state = app.state.workflow.resume_run(state.run_id, actions=actions, approved=True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Risk dossier generation failed: {exc}") from exc

        if state.final_memo is None:
            raise HTTPException(status_code=500, detail="Risk dossier generation completed without a final memo.")

        gaps = build_evidence_gap_report(state)
        policy = build_policy_check_report(state)
        support = build_claim_support_matrix(state.run_id, state.memo_draft, state.final_memo.evidence_appendix)
        confidence = build_confidence_budget_report(state)
        records = app.state.workflow.repo.list_provider_call_records(run_id=state.run_id, limit=5000)
        llm = app.state.workflow.llm
        cache_stats = llm.cache_stats() if hasattr(llm, "cache_stats") else ProviderCacheStats(backend="off")
        return FlagshipRiskDossierResponse(
            run_id=state.run_id,
            status=state.status,
            question=state.question,
            company=FlagshipCompanyIdentityResponse(
                company_name=company.company_name,
                ticker=company.ticker,
                cik=company.cik,
                match_source=company.match_source,
            ),
            source_count=len(sources),
            sources=[_flagship_source_response(source) for source in sources],
            source_errors=[_flagship_source_error_response(error) for error in source_errors],
            markdown=state.final_memo.markdown,
            citations=state.final_memo.evidence_appendix,
            conflicts=build_review_payload(state).conflict_cards,
            low_confidence_points=_flagship_low_confidence_points(gaps, support, policy),
            evidence_gaps=gaps,
            policy_checks=policy,
            support_matrix=support,
            provider_usage=summarize_provider_usage(f"run:{state.run_id}", records),
            provider_cache=cache_stats,
            diagnostics_summary=summarize_trace(state.llm_trace),
            confidence_budget=confidence,
        )

    @app.get("/api/review-queue", response_model=ReviewQueueBucketResponse)
    async def get_review_queue(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> ReviewQueueBucketResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        statuses = [_build_status_response(app.state.workflow, state.run_id) for state in app.state.workflow.repo.list_runs(limit=200)]
        return ReviewQueueBucketResponse(
            needs_my_action=_sort_queue_items([
                status
                for status in statuses
                if status.owner_id == resolved_actor and status.review_stage == "awaiting_owner_review"
            ]),
            needs_my_review=_sort_queue_items([
                status
                for status in statuses
                if status.reviewer_id == resolved_actor and status.review_stage == "awaiting_reviewer_approval"
            ]),
            returned_to_me=_sort_queue_items([
                status
                for status in statuses
                if status.owner_id == resolved_actor and status.review_stage == "reviewer_rejected"
            ]),
            completed_recently=_sort_queue_items([
                status
                for status in statuses
                if status.review_stage == "completed" and resolved_actor in {status.owner_id, status.reviewer_id}
            ]),
        )

    @app.get("/api/review-queue/analytics", response_model=QueueAnalyticsResponse)
    async def get_review_queue_analytics(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> QueueAnalyticsResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        states = app.state.workflow.repo.list_runs(limit=200)
        events_by_run = {
            state.run_id: app.state.workflow.get_timeline(state.run_id)
            for state in states
        }
        analytics = build_queue_analytics(resolved_actor, states, events_by_run)
        return _queue_analytics_response(analytics)

    @app.get("/api/review-queue/escalations", response_model=list[QueueEscalationResponse])
    async def get_review_queue_escalations(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> list[QueueEscalationResponse]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        all_states = app.state.workflow.repo.list_runs(limit=200)
        states = [
            state
            for state in all_states
            if resolved_actor in {state.owner_id, state.reviewer_id}
        ]
        events_by_run = {state.run_id: app.state.workflow.get_timeline(state.run_id) for state in states}
        policy = apply_policy_overrides(resolved_actor, app.state.workflow.repo.list_sla_policy_overrides(actor_id=resolved_actor, limit=20))
        return [_queue_escalation_response(item) for item in build_queue_escalations(states, events_by_run, policy_summary=policy)]

    @app.post("/api/review-queue/notifications/send", response_model=SendNotificationsResponse)
    async def send_review_queue_notifications(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> SendNotificationsResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        all_states = app.state.workflow.repo.list_runs(limit=200)
        states = [
            state
            for state in all_states
            if resolved_actor in {state.owner_id, state.reviewer_id}
        ]
        events_by_run = {state.run_id: app.state.workflow.get_timeline(state.run_id) for state in states}
        policy = apply_policy_overrides(resolved_actor, app.state.workflow.repo.list_sla_policy_overrides(actor_id=resolved_actor, limit=20))
        escalations = build_queue_escalations(states, events_by_run, policy_summary=policy)
        existing = app.state.workflow.repo.list_notifications(limit=500)
        candidates = [build_notification_from_escalation(item) for item in escalations]
        deduped = dedupe_notifications(candidates, existing)
        saved = [app.state.workflow.repo.save_notification(record) for record in deduped]
        for record in saved:
            if record.run_id:
                app.state.workflow.log_event(
                    record.run_id,
                    "system",
                    "notification_sent",
                    {"notification_id": record.notification_id, "target_actor_id": record.target_actor_id, "severity": record.severity},
                )
        return SendNotificationsResponse(
            sent_count=len(saved),
            notifications=[_notification_response(record) for record in saved],
        )

    @app.post("/api/ops/run-cycle", response_model=OpsCycleResponse)
    async def run_ops_cycle_endpoint(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> OpsCycleResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        record = run_ops_cycle(app.state.workflow, actor_id=resolved_actor, requested_by=resolved_actor)
        app.state.workflow.repo.save_ops_cycle_record(record)
        return OpsCycleResponse(
            actor_count=record.actor_count,
            total_notifications=record.total_notifications,
            digests_created=record.digests_created,
            benchmarks_exported=record.benchmarks_exported,
            results=[OpsCycleActorResultResponse(**item.model_dump(mode="json")) for item in record.results],
        )

    @app.post("/api/ops/run-cycle/all", response_model=OpsCycleRecordResponse)
    async def run_ops_cycle_all_endpoint() -> OpsCycleRecordResponse:
        record = run_ops_cycle(app.state.workflow, actor_id=None, requested_by="system")
        saved = app.state.workflow.repo.save_ops_cycle_record(record)
        return _ops_cycle_record_response(saved)

    @app.get("/api/ops/policy", response_model=SLAPolicySummaryResponse)
    async def get_ops_policy(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> SLAPolicySummaryResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip() or None
        overrides = app.state.workflow.repo.list_sla_policy_overrides(actor_id=resolved_actor, limit=20)
        return _sla_policy_response(apply_policy_overrides(resolved_actor, overrides))

    @app.get("/api/ops/policy/overrides", response_model=list[SLAPolicyOverrideResponse])
    async def list_ops_policy_overrides(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
        limit: int = 20,
    ) -> list[SLAPolicyOverrideResponse]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        rows = app.state.workflow.repo.list_sla_policy_overrides(actor_id=resolved_actor, limit=limit)
        return [_sla_policy_override_response(row) for row in rows]

    @app.post("/api/ops/policy/override", response_model=SLAPolicyOverrideResponse)
    async def upsert_ops_policy_override(
        req: SLAPolicyOverrideRequest,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> SLAPolicyOverrideResponse:
        actor_id = _require_actor(x_dossier_actor)
        record = SLAPolicyOverrideRecord(
            actor_id=actor_id,
            priority=req.priority,
            owner_wait_hours=req.owner_wait_hours,
            reviewer_wait_hours=req.reviewer_wait_hours,
            overdue_critical_hours=req.overdue_critical_hours,
        )
        saved = app.state.workflow.repo.save_sla_policy_override(record)
        return _sla_policy_override_response(saved)

    @app.get("/api/ops/history", response_model=list[OpsCycleRecordResponse])
    async def get_ops_history(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
        limit: int = 20,
    ) -> list[OpsCycleRecordResponse]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip() or None
        rows = app.state.workflow.repo.list_ops_cycle_records(actor_id=resolved_actor, limit=limit)
        return [_ops_cycle_record_response(row) for row in rows]

    @app.get("/api/ops/anomalies", response_model=list[OpsAnomalyResponse])
    async def list_ops_anomalies(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
        limit: int = 50,
    ) -> list[OpsAnomalyResponse]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip() or None
        rows = app.state.workflow.repo.list_ops_anomalies(actor_id=resolved_actor, limit=limit)
        return [_ops_anomaly_response(item) for item in rows]

    @app.post("/api/ops/anomalies/{anomaly_id}/acknowledge", response_model=OpsAnomalyResponse)
    async def acknowledge_ops_anomaly(
        anomaly_id: str,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> OpsAnomalyResponse:
        actor_id = _require_actor(x_dossier_actor)
        rows = app.state.workflow.repo.list_ops_anomalies(actor_id=actor_id, limit=500)
        record = next((item for item in rows if item.anomaly_id == anomaly_id), None)
        if record is None:
            raise HTTPException(status_code=404, detail="Ops anomaly not found.")
        updated = app.state.workflow.repo.acknowledge_ops_anomaly(anomaly_id)
        if updated is None:
            raise HTTPException(status_code=404, detail="Ops anomaly not found.")
        return _ops_anomaly_response(updated)

    @app.post("/api/ops/anomalies/{anomaly_id}/resolve", response_model=OpsAnomalyResponse)
    async def resolve_ops_anomaly(
        anomaly_id: str,
        req: ResolveOpsAnomalyRequest,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> OpsAnomalyResponse:
        actor_id = _require_actor(x_dossier_actor)
        if not req.resolution_note.strip():
            raise HTTPException(status_code=400, detail="resolution_note is required.")
        rows = app.state.workflow.repo.list_ops_anomalies(actor_id=actor_id, limit=500)
        record = next((item for item in rows if item.anomaly_id == anomaly_id), None)
        if record is None:
            raise HTTPException(status_code=404, detail="Ops anomaly not found.")
        updated = app.state.workflow.repo.resolve_ops_anomaly(anomaly_id, actor_id, req.resolution_note.strip())
        if updated is None:
            raise HTTPException(status_code=404, detail="Ops anomaly not found.")
        return _ops_anomaly_response(updated)

    @app.get("/api/notifications", response_model=list[NotificationRecordResponse])
    async def list_notifications(
        limit: int = 100,
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> list[NotificationRecordResponse]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        rows = app.state.workflow.repo.list_notifications(target_actor_id=resolved_actor, limit=limit)
        return [_notification_response(record) for record in rows]

    @app.post("/api/notifications/{notification_id}/acknowledge", response_model=NotificationRecordResponse)
    async def acknowledge_notification(
        notification_id: str,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> NotificationRecordResponse:
        actor_id = _require_actor(x_dossier_actor)
        records = app.state.workflow.repo.list_notifications(target_actor_id=actor_id, limit=500)
        record = next((item for item in records if item.notification_id == notification_id), None)
        if record is None:
            raise HTTPException(status_code=404, detail="Notification not found.")
        updated = app.state.workflow.repo.acknowledge_notification(notification_id)
        if updated is None:
            raise HTTPException(status_code=404, detail="Notification not found.")
        if updated.run_id:
            app.state.workflow.log_event(
                updated.run_id,
                actor_id,
                "notification_acknowledged",
                {"notification_id": updated.notification_id},
            )
        return _notification_response(updated)

    @app.get("/api/portfolio/dashboard", response_model=PortfolioDashboardResponse)
    async def get_portfolio_dashboard(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> PortfolioDashboardResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        all_states = app.state.workflow.repo.list_runs(limit=500)
        states = [
            state
            for state in all_states
            if resolved_actor in {state.owner_id, state.reviewer_id}
        ]
        events_by_run = {state.run_id: app.state.workflow.get_timeline(state.run_id) for state in states}
        evals_by_run = {state.run_id: app.state.workflow.repo.list_eval_results(state.run_id) for state in states}
        dashboard = build_portfolio_dashboard(resolved_actor, states, events_by_run, evals_by_run)
        return _portfolio_dashboard_response(dashboard)

    @app.get("/api/portfolio/scorecards", response_model=list[ActorScorecardResponse])
    async def get_actor_scorecards(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> list[ActorScorecardResponse]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        all_states = app.state.workflow.repo.list_runs(limit=500)
        states = [
            state
            for state in all_states
            if resolved_actor in {state.owner_id, state.reviewer_id}
        ]
        events_by_run = {state.run_id: app.state.workflow.get_timeline(state.run_id) for state in states}
        evals_by_run = {state.run_id: app.state.workflow.repo.list_eval_results(state.run_id) for state in states}
        cards = build_actor_scorecards(states, events_by_run, evals_by_run)
        return [_actor_scorecard_response(card) for card in cards]

    @app.get("/api/portfolio/exemplars", response_model=list[ExemplarRunResponse])
    async def get_portfolio_exemplars(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> list[ExemplarRunResponse]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        all_states = app.state.workflow.repo.list_runs(limit=500)
        states = [
            state
            for state in all_states
            if resolved_actor in {state.owner_id, state.reviewer_id}
        ]
        events_by_run = {state.run_id: app.state.workflow.get_timeline(state.run_id) for state in states}
        evals_by_run = {state.run_id: app.state.workflow.repo.list_eval_results(state.run_id) for state in states}
        dashboard = build_portfolio_dashboard(resolved_actor, states, events_by_run, evals_by_run)
        return [_exemplar_response(exemplar) for exemplar in dashboard.exemplar_runs]

    @app.get("/api/portfolio/provider-benchmark", response_model=list[ProviderBenchmarkRowResponse])
    async def get_provider_benchmark(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> list[ProviderBenchmarkRowResponse]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        all_states = app.state.workflow.repo.list_runs(limit=500)
        states = [
            state
            for state in all_states
            if resolved_actor in {state.owner_id, state.reviewer_id}
        ]
        return [_provider_benchmark_row_response(row) for row in build_provider_benchmark(states)]

    @app.get("/api/portfolio/provider-usage", response_model=ProviderUsageSummary)
    async def get_portfolio_provider_usage() -> ProviderUsageSummary:
        records = app.state.workflow.repo.list_provider_call_records(limit=5000)
        return summarize_provider_usage("portfolio", records)

    @app.post("/api/portfolio/provider-benchmark/export", response_model=BenchmarkSnapshotRecordResponse)
    async def export_provider_benchmark(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> BenchmarkSnapshotRecordResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        all_states = app.state.workflow.repo.list_runs(limit=500)
        states = [
            state
            for state in all_states
            if resolved_actor in {state.owner_id, state.reviewer_id}
        ]
        snapshot = build_benchmark_snapshot(resolved_actor, build_provider_benchmark(states))
        saved = app.state.workflow.repo.save_benchmark_snapshot(snapshot)
        return _benchmark_snapshot_response(saved)

    @app.get("/api/portfolio/provider-benchmark/history", response_model=list[BenchmarkSnapshotRecordResponse])
    async def list_provider_benchmark_history(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
        limit: int = 20,
    ) -> list[BenchmarkSnapshotRecordResponse]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        rows = app.state.workflow.repo.list_benchmark_snapshots(resolved_actor, limit=limit)
        return [_benchmark_snapshot_response(row) for row in rows]

    @app.get("/api/portfolio/provider-benchmark/compare/latest", response_model=BenchmarkSnapshotDiffResponse)
    async def compare_latest_benchmark_snapshots(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> BenchmarkSnapshotDiffResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        rows = app.state.workflow.repo.list_benchmark_snapshots(resolved_actor, limit=2)
        if len(rows) < 2:
            raise HTTPException(status_code=400, detail="At least two benchmark snapshots are required for comparison.")
        diff = compare_benchmark_snapshots(resolved_actor, rows[0], rows[1])
        return _benchmark_snapshot_diff_response(diff)

    @app.get("/api/portfolio/provider-benchmark/narrative/latest", response_model=BenchmarkNarrativeSummaryResponse)
    async def get_latest_benchmark_narrative(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> BenchmarkNarrativeSummaryResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        rows = app.state.workflow.repo.list_benchmark_snapshots(resolved_actor, limit=2)
        current = rows[0].rows if rows else []
        diff = compare_benchmark_snapshots(resolved_actor, rows[0], rows[1]) if len(rows) >= 2 else None
        summary = build_benchmark_narrative_summary(resolved_actor, current, diff)
        return _benchmark_narrative_response(summary)

    @app.get("/api/portfolio/health", response_model=PortfolioHealthSummaryResponse)
    async def get_portfolio_health(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> PortfolioHealthSummaryResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        all_states = app.state.workflow.repo.list_runs(limit=500)
        states = [
            state
            for state in all_states
            if resolved_actor in {state.owner_id, state.reviewer_id}
        ]
        events_by_run = {state.run_id: app.state.workflow.get_timeline(state.run_id) for state in states}
        evals_by_run = {state.run_id: app.state.workflow.repo.list_eval_results(state.run_id) for state in states}
        health = build_portfolio_health(resolved_actor, states, events_by_run, evals_by_run)
        return _portfolio_health_response(health)

    @app.post("/api/portfolio/digests/generate", response_model=PortfolioDigestRecordResponse)
    async def generate_portfolio_digest_endpoint(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> PortfolioDigestRecordResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        all_states = app.state.workflow.repo.list_runs(limit=500)
        states = [
            state
            for state in all_states
            if resolved_actor in {state.owner_id, state.reviewer_id}
        ]
        events_by_run = {state.run_id: app.state.workflow.get_timeline(state.run_id) for state in states}
        evals_by_run = {state.run_id: app.state.workflow.repo.list_eval_results(state.run_id) for state in states}
        dashboard = build_portfolio_dashboard(resolved_actor, states, events_by_run, evals_by_run)
        health = build_portfolio_health(resolved_actor, states, events_by_run, evals_by_run)
        policy = apply_policy_overrides(resolved_actor, app.state.workflow.repo.list_sla_policy_overrides(actor_id=resolved_actor, limit=20))
        escalations = build_queue_escalations(states, events_by_run, policy_summary=policy)
        notifications = app.state.workflow.repo.list_notifications(target_actor_id=resolved_actor, limit=50)
        digest = build_portfolio_digest(resolved_actor, dashboard, health, escalations, notifications)
        saved = app.state.workflow.repo.save_portfolio_digest(digest)
        return _portfolio_digest_response(saved)

    @app.get("/api/portfolio/digests", response_model=list[PortfolioDigestRecordResponse])
    async def list_portfolio_digests_endpoint(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
        limit: int = 20,
    ) -> list[PortfolioDigestRecordResponse]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        rows = app.state.workflow.repo.list_portfolio_digests(resolved_actor, limit=limit)
        return [_portfolio_digest_response(row) for row in rows]

    @app.get("/api/portfolio/trends/export", response_model=PortfolioTrendExportResponse)
    async def export_portfolio_trends(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
        limit: int = 8,
    ) -> PortfolioTrendExportResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        rows = app.state.workflow.repo.list_portfolio_digests(resolved_actor, limit=limit)
        export = build_portfolio_trend_export(resolved_actor, rows)
        return _portfolio_trend_export_response(export)

    @app.get("/api/portfolio/digests/compare/latest", response_model=PortfolioDigestDiffResponse)
    async def compare_latest_digests(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> PortfolioDigestDiffResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        rows = app.state.workflow.repo.list_portfolio_digests(resolved_actor, limit=2)
        if len(rows) < 2:
            raise HTTPException(status_code=400, detail="At least two digests are required for comparison.")
        diff = compare_digest_records(rows[0], rows[1])
        return _portfolio_digest_diff_response(diff)

    @app.get("/api/ops/anomalies/latest", response_model=list[OpsAnomalyResponse])
    async def get_latest_ops_anomalies(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> list[OpsAnomalyResponse]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        digests = app.state.workflow.repo.list_portfolio_digests(resolved_actor, limit=2)
        digest_diff = compare_digest_records(digests[0], digests[1]) if len(digests) >= 2 else None
        current_benchmarks = [row.rows for row in app.state.workflow.repo.list_benchmark_snapshots(resolved_actor, limit=2)]
        latest_rows = current_benchmarks[0] if current_benchmarks else []
        previous_rows = current_benchmarks[1] if len(current_benchmarks) >= 2 else None
        anomalies = detect_ops_anomalies(resolved_actor, digest_diff, latest_rows, previous_rows)
        return [_ops_anomaly_response(item) for item in anomalies]

    @app.get("/api/ops/reports/weekly", response_model=WeeklyOpsReportResponse)
    async def get_weekly_ops_report(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> WeeklyOpsReportResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        all_states = app.state.workflow.repo.list_runs(limit=500)
        states = [
            state
            for state in all_states
            if resolved_actor in {state.owner_id, state.reviewer_id}
        ]
        events_by_run = {state.run_id: app.state.workflow.get_timeline(state.run_id) for state in states}
        evals_by_run = {state.run_id: app.state.workflow.repo.list_eval_results(state.run_id) for state in states}
        health = build_portfolio_health(resolved_actor, states, events_by_run, evals_by_run)
        digests = app.state.workflow.repo.list_portfolio_digests(resolved_actor, limit=8)
        trend = build_portfolio_trend_export(resolved_actor, digests)
        snapshots = app.state.workflow.repo.list_benchmark_snapshots(resolved_actor, limit=2)
        benchmark_diff = compare_benchmark_snapshots(resolved_actor, snapshots[0], snapshots[1]) if len(snapshots) >= 2 else None
        anomalies = app.state.workflow.repo.list_ops_anomalies(actor_id=resolved_actor, limit=20)
        ops_history = app.state.workflow.repo.list_ops_cycle_records(actor_id=resolved_actor, limit=10)
        report = build_weekly_ops_report(resolved_actor, health, trend, benchmark_diff, anomalies, ops_history)
        return _weekly_ops_report_response(report)

    @app.post("/api/ops/reports/weekly/export", response_model=WeeklyOpsReportRecordResponse)
    async def export_weekly_ops_report(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> WeeklyOpsReportRecordResponse:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        all_states = app.state.workflow.repo.list_runs(limit=500)
        states = [
            state
            for state in all_states
            if resolved_actor in {state.owner_id, state.reviewer_id}
        ]
        events_by_run = {state.run_id: app.state.workflow.get_timeline(state.run_id) for state in states}
        evals_by_run = {state.run_id: app.state.workflow.repo.list_eval_results(state.run_id) for state in states}
        health = build_portfolio_health(resolved_actor, states, events_by_run, evals_by_run)
        digests = app.state.workflow.repo.list_portfolio_digests(resolved_actor, limit=8)
        trend = build_portfolio_trend_export(resolved_actor, digests)
        snapshots = app.state.workflow.repo.list_benchmark_snapshots(resolved_actor, limit=2)
        benchmark_diff = compare_benchmark_snapshots(resolved_actor, snapshots[0], snapshots[1]) if len(snapshots) >= 2 else None
        anomalies = app.state.workflow.repo.list_ops_anomalies(actor_id=resolved_actor, limit=20)
        ops_history = app.state.workflow.repo.list_ops_cycle_records(actor_id=resolved_actor, limit=10)
        report = build_weekly_ops_report(resolved_actor, health, trend, benchmark_diff, anomalies, ops_history)
        saved = app.state.workflow.repo.save_weekly_ops_report(build_weekly_ops_report_record(resolved_actor, report))
        return _weekly_ops_report_record_response(saved)

    @app.get("/api/ops/reports/weekly/history", response_model=list[WeeklyOpsReportRecordResponse])
    async def list_weekly_ops_reports(
        actor_id: str | None = None,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
        limit: int = 20,
    ) -> list[WeeklyOpsReportRecordResponse]:
        resolved_actor = (x_dossier_actor or actor_id or "").strip()
        if not resolved_actor:
            raise HTTPException(status_code=400, detail="Actor is required.")
        rows = app.state.workflow.repo.list_weekly_ops_reports(resolved_actor, limit=limit)
        return [_weekly_ops_report_record_response(row) for row in rows]

    @app.get("/api/runs", response_model=list[RunListItemResponse])
    async def list_runs(limit: int = 100) -> list[RunListItemResponse]:
        states = app.state.workflow.repo.list_runs(limit=limit)
        return [
            RunListItemResponse(
                run_id=state.run_id,
                question=state.question,
                status=state.status,
                current_step=state.current_step,
                updated_at=state.updated_at.isoformat(),
                has_final_artifact=state.final_memo is not None,
                error=state.error,
            )
            for state in states
        ]

    @app.get("/api/runs/{run_id}", response_model=RunStatusResponse)
    async def get_run_status(run_id: str) -> RunStatusResponse:
        return _build_status_response(app.state.workflow, run_id)

    @app.get("/api/runs/{run_id}/state")
    async def get_run_state(run_id: str) -> dict[str, Any]:
        state = app.state.workflow.get_run(run_id)
        return state.model_dump(mode="json")

    @app.get("/api/runs/{run_id}/timeline", response_model=list[TimelineEventResponse])
    async def get_run_timeline(run_id: str) -> list[TimelineEventResponse]:
        return _timeline_response(app.state.workflow.get_timeline(run_id))

    @app.get("/api/runs/{run_id}/lifecycle-summary", response_model=RunLifecycleSummaryResponse)
    async def get_run_lifecycle_summary(run_id: str) -> RunLifecycleSummaryResponse:
        state = app.state.workflow.get_run(run_id)
        summary = summarize_run_lifecycle(state, app.state.workflow.get_timeline(run_id))
        return _lifecycle_response(summary)

    @app.get("/api/runs/{run_id}/diagnostics", response_model=list[LLMTraceEvent])
    async def get_run_diagnostics(run_id: str) -> list[LLMTraceEvent]:
        return app.state.workflow.get_diagnostics(run_id)

    @app.get("/api/runs/{run_id}/diagnostics/summary", response_model=RunDiagnosticsSummaryResponse)
    async def get_run_diagnostics_summary(run_id: str) -> RunDiagnosticsSummaryResponse:
        summary = summarize_trace(app.state.workflow.get_diagnostics(run_id))
        return RunDiagnosticsSummaryResponse(**summary)

    @app.get("/api/runs/{run_id}/flight-recorder", response_model=FlightRecorderReport)
    async def get_run_flight_recorder(run_id: str) -> FlightRecorderReport:
        state = app.state.workflow.get_run(run_id)
        return build_flight_recorder_report(state)

    @app.get("/api/runs/{run_id}/confidence-budget", response_model=ConfidenceBudgetReport)
    async def get_run_confidence_budget(run_id: str) -> ConfidenceBudgetReport:
        state = app.state.workflow.get_run(run_id)
        return build_confidence_budget_report(state)

    @app.get("/api/runs/{run_id}/context-compression", response_model=ContextCompressionReport)
    async def get_context_compression(run_id: str) -> ContextCompressionReport:
        state = app.state.workflow.get_run(run_id)
        return build_context_compression_report(state)

    @app.get("/api/runs/{run_id}/privacy-guard", response_model=PrivacyGuardReport)
    async def get_privacy_guard(run_id: str) -> PrivacyGuardReport:
        state = app.state.workflow.get_run(run_id)
        return build_privacy_guard_report(state)

    @app.post("/api/runs/{run_id}/multi-agent-review", response_model=dict[str, Any])
    async def run_multi_agent_review(run_id: str) -> dict[str, Any]:
        state = app.state.workflow.get_run(run_id)
        legacy = build_multi_agent_review_report(state)
        runtime = AgentRuntime()
        artifact = runtime.run_creator_critic_review(state)
        app.state.workflow.repo.update_run(state)
        payload = artifact.model_dump(mode="json")
        summary = payload.get("summary", {})
        return {
            "run_id": run_id,
            "claims_reviewed": summary.get("claims_reviewed", 0),
            "reviewers": summary.get("reviewers", []),
            "unsupported_claims": summary.get("unsupported_claims", 0),
            "weakly_supported_claims": summary.get("weakly_supported_claims", 0),
            "contradicted_claims": summary.get("contradicted_claims", 0),
            "critiques": payload["critiques"],
            "aggregated_verdicts": payload["aggregated_verdicts"],
            "revision_plan": payload["revision_plan"],
            "trace_path": f"runs/{run_id}/multi_agent_review.json",
            "agents": [agent.model_dump(mode="json") for agent in legacy.agents],
            "decision_impact": legacy.decision_impact,
        }

    @app.get("/api/runs/{run_id}/multi-agent-review", response_model=dict[str, Any])
    async def get_multi_agent_review_detail(run_id: str) -> dict[str, Any]:
        state = app.state.workflow.get_run(run_id)
        payload = state.runtime_artifacts.get("multi_agent_review_v2")
        if not payload:
            cached = AgentRuntime().checkpoint.read_review(run_id)
            payload = cached or {"critiques": [], "aggregated_verdicts": [], "revision_plan": {}}
        return payload

    @app.post("/api/runs/{run_id}/supervisor-dispatch", response_model=SupervisorDispatchResponse)
    async def run_supervisor_dispatch(run_id: str) -> SupervisorDispatchResponse:
        state = app.state.workflow.get_run(run_id)
        runtime = AgentRuntime()
        runtime.run_supervisor_workflow(state)
        app.state.workflow.repo.update_run(state)
        artifact = state.runtime_artifacts.get("supervisor_dispatch", {})
        return SupervisorDispatchResponse(
            run_id=run_id,
            assigned_agents=artifact.get("assigned_agents", []),
            messages_created=int(artifact.get("messages_created", 0)),
            completed=bool(artifact.get("completed", False)),
            intent=str(artifact.get("intent", "")),
            results=artifact.get("results", []),
        )

    @app.post("/api/runs/{run_id}/multi-agent-debate", response_model=MultiAgentDebateResponse)
    async def run_multi_agent_debate(run_id: str) -> MultiAgentDebateResponse:
        state = app.state.workflow.get_run(run_id)
        debate_input = build_debate_input_from_state(state, max_rounds=2)
        output = DebateRuntime().run(debate_input)
        state.runtime_artifacts["multi_agent_debate"] = output.model_dump(mode="json")
        app.state.workflow.repo.update_run(state)
        return _debate_response(output)

    @app.get("/api/runs/{run_id}/multi-agent-debate", response_model=dict[str, Any])
    async def get_multi_agent_debate(run_id: str) -> dict[str, Any]:
        state = app.state.workflow.get_run(run_id)
        payload = state.runtime_artifacts.get("multi_agent_debate")
        if payload:
            return payload
        cached = DebateTraceWriter().read(run_id)
        return cached.model_dump(mode="json") if cached else {"rounds": [], "verdicts": [], "revision_plan": {}}

    @app.get("/api/runs/{run_id}/evidence-firewall", response_model=EvidenceFirewallReport)
    async def get_evidence_firewall(run_id: str) -> EvidenceFirewallReport:
        state = app.state.workflow.get_run(run_id)
        return build_evidence_firewall_report(state)

    @app.get("/api/runs/{run_id}/replay-harness", response_model=ReplayHarnessReport)
    async def get_replay_harness(run_id: str, expected_fingerprint: str | None = None) -> ReplayHarnessReport:
        state = app.state.workflow.get_run(run_id)
        llm = app.state.workflow.llm
        replay_stats = llm.replay_stats() if hasattr(llm, "replay_stats") else None
        return build_replay_harness_report(
            state,
            expected_fingerprint=expected_fingerprint,
            provider_replay_stats=replay_stats,
        )

    @app.get("/api/runs/{run_id}/memo-integrity-gate", response_model=MemoIntegrityGateReport)
    async def get_memo_integrity_gate(run_id: str) -> MemoIntegrityGateReport:
        state = app.state.workflow.get_run(run_id)
        return build_memo_integrity_gate_report(state)

    @app.get("/api/runs/{run_id}/financial-facts", response_model=FinancialFactKernelReport)
    async def get_financial_fact_kernel(run_id: str) -> FinancialFactKernelReport:
        state = app.state.workflow.get_run(run_id)
        return build_financial_fact_kernel_report(state)

    @app.get("/api/runs/{run_id}/agent-contracts", response_model=AgentContractReport)
    async def get_agent_contracts(run_id: str) -> AgentContractReport:
        state = app.state.workflow.get_run(run_id)
        return build_agent_contract_report(state)

    @app.post("/api/failure-injection/demo", response_model=FailureInjectionReport)
    async def run_failure_injection_demo_endpoint(limit: int = 0) -> FailureInjectionReport:
        return run_failure_injection_demo(limit=limit)

    @app.post("/api/red-team-harness/run", response_model=RedTeamHarnessReport)
    async def run_red_team_harness_endpoint(limit: int = 0) -> RedTeamHarnessReport:
        return run_red_team_harness(limit=limit)

    @app.post("/api/agent-contract-harness/run", response_model=AgentContractHarnessReport)
    async def run_agent_contract_harness_endpoint(limit: int = 0) -> AgentContractHarnessReport:
        return run_agent_contract_harness(limit=limit)

    @app.post("/api/queue/reclaim-stale", response_model=QueueReclaimReport)
    async def reclaim_stale_queue_jobs() -> QueueReclaimReport:
        return app.state.worker.reclaim_stale_jobs()

    @app.get("/api/runs/{run_id}/provider-usage", response_model=ProviderUsageSummary)
    async def get_run_provider_usage(run_id: str) -> ProviderUsageSummary:
        app.state.workflow.get_run(run_id)
        records = app.state.workflow.repo.list_provider_call_records(run_id=run_id, limit=5000)
        return summarize_provider_usage(f"run:{run_id}", records)

    @app.get("/api/runs/{run_id}/claim-verification", response_model=ClaimVerificationReport)
    async def get_claim_verification(run_id: str) -> ClaimVerificationReport:
        state = app.state.workflow.get_run(run_id)
        if state.final_memo is None:
            raise HTTPException(status_code=400, detail="Run has no exported memo yet.")
        return state.claim_verification or build_claim_verification_report(state)

    @app.get("/api/runs/{run_id}/eval-dashboard", response_model=RunEvalDashboardReport)
    async def get_run_eval_dashboard(run_id: str) -> RunEvalDashboardReport:
        state = app.state.workflow.get_run(run_id)
        records = app.state.workflow.repo.list_provider_call_records(run_id=run_id, limit=5000)
        return state.eval_dashboard or build_run_eval_dashboard_report(
            state,
            summarize_provider_usage(f"run:{run_id}", records),
        )

    @app.get("/api/provider-cache/stats", response_model=ProviderCacheStats)
    async def get_provider_cache_stats() -> ProviderCacheStats:
        llm = app.state.workflow.llm
        if hasattr(llm, "cache_stats"):
            return llm.cache_stats()
        return ProviderCacheStats(backend="off")

    @app.get("/api/provider-replay/stats", response_model=ProviderReplayStats)
    async def get_provider_replay_stats() -> ProviderReplayStats:
        llm = app.state.workflow.llm
        if hasattr(llm, "replay_stats"):
            return llm.replay_stats()
        return ProviderReplayStats(backend="off", mode="off")

    @app.get("/api/runs/{run_id}/retrieval-report", response_model=RetrievalReport)
    async def get_run_retrieval_report(run_id: str) -> RetrievalReport:
        state = app.state.workflow.get_run(run_id)
        if state.retrieval_report is None:
            raise HTTPException(status_code=404, detail="Retrieval report is not available for this run.")
        return state.retrieval_report

    @app.get("/api/runs/{run_id}/graph-trace", response_model=list[GraphTraceNode])
    async def get_run_graph_trace(run_id: str) -> list[GraphTraceNode]:
        state = app.state.workflow.get_run(run_id)
        return build_graph_trace(state, app.state.workflow.get_timeline(run_id))

    @app.get("/api/runs/{run_id}/memory-suggestions", response_model=list[MemorySuggestion])
    async def get_run_memory_suggestions(run_id: str) -> list[MemorySuggestion]:
        state = app.state.workflow.get_run(run_id)
        history = app.state.workflow.repo.list_runs(limit=500)
        return build_memory_suggestions(state, history)

    @app.get("/api/runs/{run_id}/evidence-graph", response_model=EvidenceGraph)
    async def get_run_evidence_graph(run_id: str) -> EvidenceGraph:
        state = app.state.workflow.get_run(run_id)
        return build_evidence_graph(state)

    @app.get("/api/runs/{run_id}/evidence-gaps", response_model=EvidenceGapReport)
    async def get_run_evidence_gaps(run_id: str) -> EvidenceGapReport:
        state = app.state.workflow.get_run(run_id)
        return build_evidence_gap_report(state)

    @app.get("/api/runs/{run_id}/policy-checks", response_model=PolicyCheckReport)
    async def get_run_policy_checks(run_id: str) -> PolicyCheckReport:
        state = app.state.workflow.get_run(run_id)
        return build_policy_check_report(state)

    @app.get("/api/runs/{run_id}/sections", response_model=list[SectionView])
    async def get_sections(run_id: str) -> list[SectionView]:
        return app.state.workflow.list_sections(run_id)

    @app.get("/api/runs/{run_id}/review", response_model=ReviewPayload)
    async def get_review_payload_endpoint(run_id: str) -> ReviewPayload:
        state = app.state.workflow.get_run(run_id)
        if state.review_stage not in {"awaiting_owner_review", "awaiting_reviewer_approval", "reviewer_rejected"}:
            raise HTTPException(status_code=400, detail="Run is not waiting for review.")
        state.memory_suggestions = build_memory_suggestions(state, app.state.workflow.repo.list_runs(limit=500))
        return build_review_payload(state)

    @app.post("/api/runs/{run_id}/submit-owner-review", response_model=RunStatusResponse)
    async def submit_owner_review(
        run_id: str,
        req: OwnerSubmitReviewRequest,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> RunStatusResponse:
        actor_id = _require_actor(x_dossier_actor)
        state = app.state.workflow.get_run(run_id)
        if state.owner_id != actor_id:
            raise HTTPException(status_code=403, detail="Only the owner can submit this review.")
        if state.review_stage not in {"awaiting_owner_review", "reviewer_rejected"}:
            raise HTTPException(status_code=400, detail="Run is not ready for owner submission.")
        try:
            validate_review_actions(req.actions)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        candidate = state.model_copy(deep=True)
        candidate.review_decision = None
        apply_review_actions(candidate, req.actions, approved=False)
        remaining_conflicts = unresolved_conflicts(candidate.conflicts)
        if remaining_conflicts:
            raise HTTPException(
                status_code=400,
                detail=f"Owner review must resolve all conflicts before reviewer submission ({len(remaining_conflicts)} unresolved).",
            )
        state = candidate
        state.owner_submission_note = req.submission_note.strip() or None
        state.review_stage = "awaiting_reviewer_approval"
        state.submitted_for_review_at = utcnow()
        state.reviewer_decision_note = None
        state.review_decision_at = None
        state.status = "awaiting_review"
        state.current_step = "awaiting_review"
        state.generation_progress.phase = "awaiting_review"
        app.state.workflow.repo.update_run(state)
        app.state.workflow.log_event(
            run_id,
            actor_id,
            "owner_review_submitted",
            {
                "submission_note": state.owner_submission_note or "",
                "action_count": len(req.actions),
                "reviewer_id": state.reviewer_id,
            },
        )
        return _build_status_response(app.state.workflow, run_id)

    @app.post("/api/runs/{run_id}/reviewer-decision", response_model=RunStatusResponse)
    async def reviewer_decision(
        run_id: str,
        req: ReviewerDecisionRequest,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> RunStatusResponse:
        actor_id = _require_actor(x_dossier_actor)
        state = app.state.workflow.get_run(run_id)
        if state.reviewer_id != actor_id:
            raise HTTPException(status_code=403, detail="Only the assigned reviewer can decide this run.")
        if state.review_stage != "awaiting_reviewer_approval":
            raise HTTPException(status_code=400, detail="Run is not waiting for reviewer approval.")
        if state.review_decision is None:
            raise HTTPException(status_code=400, detail="Owner review submission is missing.")

        state.reviewer_decision_note = req.decision_note.strip() or None
        state.review_decision_at = utcnow()
        if req.approved:
            state.review_decision = ReviewDecision(
                run_id=state.run_id,
                actions=state.review_decision.actions,
                approved=True,
                approved_at=state.review_decision_at,
                approved_evidence_ids=state.approved_evidence_ids,
            )
            app.state.workflow.repo.save_review_decision(state.review_decision)
            app.state.workflow.log_event(
                run_id,
                actor_id,
                "reviewer_approved",
                {"decision_note": state.reviewer_decision_note or ""},
            )
            state = app.state.workflow.queue_resume_run(run_id)
            state.reviewer_decision_note = req.decision_note.strip() or None
            state.review_decision_at = utcnow()
            state.review_stage = "reviewer_approved"
            app.state.workflow.repo.update_run(state)
            app.state.workflow.repo.enqueue_job(
                RunJob(
                    run_id=run_id,
                    job_type="resume_run",
                    payload={
                        "actions": [action.model_dump(mode="json") for action in state.review_decision.actions],
                        "approved": True,
                    },
                )
            )
        else:
            state.review_stage = "reviewer_rejected"
            state.status = "awaiting_review"
            state.current_step = "awaiting_review"
            state.generation_progress.phase = "awaiting_review"
            state.review_decision = ReviewDecision(
                run_id=state.run_id,
                actions=state.review_decision.actions,
                approved=False,
                approved_at=None,
                approved_evidence_ids=state.approved_evidence_ids,
            )
            app.state.workflow.repo.save_review_decision(state.review_decision)
            app.state.workflow.repo.update_run(state)
            app.state.workflow.log_event(
                run_id,
                actor_id,
                "reviewer_rejected",
                {"decision_note": state.reviewer_decision_note or ""},
            )
        return _build_status_response(app.state.workflow, run_id)

    @app.get("/api/runs/{run_id}/evals", response_model=list[EvalRecordResponse])
    async def list_eval_results(run_id: str) -> list[EvalRecordResponse]:
        app.state.workflow.get_run(run_id)
        records = app.state.workflow.repo.list_eval_results(run_id)
        return [
            EvalRecordResponse(
                eval_id=record.eval_id,
                eval_type=record.eval_type,
                created_at=record.created_at.isoformat(),
                result=record.result,
            )
            for record in records
        ]

    @app.post("/api/runs/{run_id}/eval/alignment", response_model=AlignmentEvalResponse)
    async def run_alignment_eval(
        run_id: str,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> AlignmentEvalResponse:
        actor_id = _require_actor(x_dossier_actor)
        state = app.state.workflow.get_run(run_id)
        if state.owner_id != actor_id:
            raise HTTPException(status_code=403, detail="Only the owner can run evals for this run.")
        if state.final_memo is None:
            raise HTTPException(status_code=400, detail="Run has no exported memo yet.")
        eval_result = eval_claim_evidence_alignment(
            state.final_memo.markdown,
            state.final_memo.evidence_appendix,
            app.state.workflow.llm,
        )
        app.state.workflow.repo.save_eval_result(
            EvalRecord(
                run_id=run_id,
                eval_type="p1_alignment",
                result=eval_result.model_dump(mode="json"),
            )
        )
        app.state.workflow.log_event(run_id, actor_id, "eval_completed", {"eval_type": "p1_alignment"})
        return AlignmentEvalResponse(run_id=run_id, eval=eval_result)

    @app.post("/api/runs/{run_id}/eval/reliability", response_model=SourceReliabilityEvalResponse)
    async def run_source_reliability_eval(
        run_id: str,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> SourceReliabilityEvalResponse:
        actor_id = _require_actor(x_dossier_actor)
        state = app.state.workflow.get_run(run_id)
        if state.owner_id != actor_id:
            raise HTTPException(status_code=403, detail="Only the owner can run evals for this run.")
        if state.final_memo is None:
            raise HTTPException(status_code=400, detail="Run has no exported memo yet.")
        eval_result = eval_source_reliability(state.final_memo.evidence_appendix)
        app.state.workflow.repo.save_eval_result(
            EvalRecord(
                run_id=run_id,
                eval_type="p1_source_reliability",
                result=eval_result.model_dump(mode="json"),
            )
        )
        app.state.workflow.log_event(run_id, actor_id, "eval_completed", {"eval_type": "p1_source_reliability"})
        return SourceReliabilityEvalResponse(run_id=run_id, eval=eval_result)

    @app.post("/api/runs/{run_id}/eval/temporal", response_model=TemporalEvalResponse)
    async def run_temporal_consistency_eval(
        run_id: str,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> TemporalEvalResponse:
        actor_id = _require_actor(x_dossier_actor)
        state = app.state.workflow.get_run(run_id)
        if state.owner_id != actor_id:
            raise HTTPException(status_code=403, detail="Only the owner can run evals for this run.")
        if state.final_memo is None:
            raise HTTPException(status_code=400, detail="Run has no exported memo yet.")
        eval_result = eval_temporal_consistency(state.final_memo.evidence_appendix)
        app.state.workflow.repo.save_eval_result(
            EvalRecord(
                run_id=run_id,
                eval_type="p1_temporal_consistency",
                result=eval_result.model_dump(mode="json"),
            )
        )
        app.state.workflow.log_event(run_id, actor_id, "eval_completed", {"eval_type": "p1_temporal_consistency"})
        return TemporalEvalResponse(run_id=run_id, eval=eval_result)

    @app.get("/api/runs/{run_id}/support-matrix", response_model=ClaimSupportMatrix)
    async def get_claim_support_matrix(run_id: str) -> ClaimSupportMatrix:
        state = app.state.workflow.get_run(run_id)
        if state.final_memo is None:
            raise HTTPException(status_code=400, detail="Run has no exported memo yet.")
        return build_claim_support_matrix(
            run_id,
            state.memo_draft,
            state.final_memo.evidence_appendix,
        )

    @app.post("/api/runs/{run_id}/eval/support-matrix", response_model=ClaimSupportMatrixResponse)
    async def run_claim_support_matrix_eval(
        run_id: str,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> ClaimSupportMatrixResponse:
        actor_id = _require_actor(x_dossier_actor)
        state = app.state.workflow.get_run(run_id)
        if state.owner_id != actor_id:
            raise HTTPException(status_code=403, detail="Only the owner can run evals for this run.")
        if state.final_memo is None:
            raise HTTPException(status_code=400, detail="Run has no exported memo yet.")
        matrix = build_claim_support_matrix(
            run_id,
            state.memo_draft,
            state.final_memo.evidence_appendix,
        )
        app.state.workflow.repo.save_eval_result(
            EvalRecord(
                run_id=run_id,
                eval_type="p1_support_matrix",
                result=matrix.model_dump(mode="json"),
            )
        )
        app.state.workflow.log_event(run_id, actor_id, "eval_completed", {"eval_type": "p1_support_matrix"})
        return ClaimSupportMatrixResponse(run_id=run_id, matrix=matrix)

    @app.post("/api/runs/{run_id}/sections/{section_id}/regenerate", response_model=SectionView)
    async def regenerate_section(
        run_id: str,
        section_id: str,
        x_dossier_actor: str | None = Header(default=None, alias="X-Dossier-Actor"),
    ) -> SectionView:
        actor_id = _require_actor(x_dossier_actor)
        state = app.state.workflow.get_run(run_id)
        if state.owner_id != actor_id:
            raise HTTPException(status_code=403, detail="Only the owner can regenerate sections for this run.")
        app.state.workflow.regenerate_section(run_id, section_id)
        sections = app.state.workflow.list_sections(run_id)
        for section in sections:
            if section.section_id == section_id:
                return section
        raise HTTPException(status_code=404, detail="Section not found after regeneration.")

    @app.get("/api/runs/{run_id}/compare/latest", response_model=CompareLatestResponse)
    async def compare_latest(run_id: str) -> CompareLatestResponse:
        app.state.workflow.get_run(run_id)
        versions = app.state.workflow.repo.list_artifact_versions(run_id)
        if len(versions) < 2:
            raise HTTPException(status_code=400, detail="Run does not have enough artifact history to compare.")
        comparison = compare_artifact_versions(versions[0], versions[1])
        return CompareLatestResponse(run_id=run_id, **comparison)

    @app.post("/api/runs/{run_id}/resume", response_model=RunStatusResponse)
    async def resume_run_endpoint(run_id: str, req: ResumeRunRequest) -> RunStatusResponse:
        try:
            validate_review_actions(req.actions)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state = app.state.workflow.queue_resume_run(run_id)
        app.state.workflow.repo.enqueue_job(
            RunJob(
                run_id=run_id,
                job_type="resume_run",
                payload={
                    "actions": [action.model_dump(mode="json") for action in req.actions],
                    "approved": req.approved,
                },
            )
        )
        return _build_status_response(app.state.workflow, state.run_id)

    @app.get("/api/runs/{run_id}/export", response_model=ExportResponse)
    async def export_markdown(run_id: str) -> ExportResponse:
        state = app.state.workflow.get_run(run_id)
        if state.final_memo is None:
            raise HTTPException(status_code=400, detail="Run has no exported memo yet.")
        return ExportResponse(
            run_id=state.run_id,
            markdown=state.final_memo.markdown,
            citation_check=state.final_memo.citation_check_result,
        )

    return app


app = None
try:
    app = create_app()
except RuntimeError:
    app = FastAPI(title="Dossier Agent API", version="0.1.0")

    @app.get("/healthz")
    async def healthcheck() -> dict[str, str]:
        return {"status": "missing_config"}

    @app.get("/")
    async def root() -> dict[str, str]:
        return {
            "message": "Set DATABASE_URL and optionally OpenAI-compatible settings. Default fake mode avoids paid model calls."
        }
