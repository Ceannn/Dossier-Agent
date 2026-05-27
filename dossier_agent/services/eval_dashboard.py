from __future__ import annotations

from dossier_agent.models import ProviderUsageSummary, RunEvalDashboardReport, RunState
from dossier_agent.services.claim_verifier import build_claim_verification_report
from dossier_agent.services.context_compression import build_context_compression_report
from dossier_agent.services.evidence_firewall import build_evidence_firewall_report
from dossier_agent.services.financial_fact_kernel import build_financial_fact_kernel_report
from dossier_agent.services.flight_recorder import build_flight_recorder_report
from dossier_agent.services.gaps import build_evidence_gap_report
from dossier_agent.services.privacy_guard import build_privacy_guard_report


def build_run_eval_dashboard_report(
    state: RunState,
    provider_usage: ProviderUsageSummary | None = None,
) -> RunEvalDashboardReport:
    claim_verification = state.claim_verification or build_claim_verification_report(state)
    compression = build_context_compression_report(state)
    financial = build_financial_fact_kernel_report(state)
    privacy = build_privacy_guard_report(state)
    firewall = build_evidence_firewall_report(state)
    gaps = build_evidence_gap_report(state)
    flight = build_flight_recorder_report(state)
    unresolved_conflicts = len([conflict for conflict in state.conflicts if conflict.resolution == "unresolved"])
    latency_ms = round(sum(event.duration_ms or 0.0 for event in state.llm_trace), 2)
    prompt_injection_count = len([
        finding
        for finding in firewall.findings
        if finding.finding_type in {"prompt_injection", "sensitive_instruction"}
    ])
    usage = provider_usage or ProviderUsageSummary(scope=f"run:{state.run_id}")
    return RunEvalDashboardReport(
        run_id=state.run_id,
        unsupported_claim_count=claim_verification.unsupported_claims,
        citation_coverage_rate=compression.citation_coverage_rate,
        conflict_count=len(state.conflicts),
        unresolved_conflict_count=unresolved_conflicts,
        financial_mismatch_count=financial.issue_count,
        privacy_finding_count=privacy.finding_count,
        prompt_injection_finding_count=prompt_injection_count,
        provider_call_count=usage.call_count,
        provider_cache_hit_rate=usage.cache_hit_rate,
        provider_total_tokens=usage.total_tokens,
        estimated_cost_usd=usage.estimated_cost_usd,
        latency_ms=latency_ms,
        repair_attempt_count=len(state.gap_repair_attempts),
        remaining_critical_gap_count=gaps.critical_gaps,
        replay_fingerprint=flight.replay_fingerprint,
        metrics={
            "supported_claims": claim_verification.supported_claims,
            "partial_claims": claim_verification.partial_claims,
            "total_claims": claim_verification.total_claims,
            "financial_critical_issues": financial.critical_issues,
            "privacy_safe_for_provider": privacy.safe_for_provider,
            "firewall_blocked": firewall.blocked,
            "repair_added_sources": sum(attempt.added_source_count for attempt in state.gap_repair_attempts),
            "provider_cache_hits": usage.cache_hits,
            "provider_cache_misses": usage.cache_misses,
        },
    )

