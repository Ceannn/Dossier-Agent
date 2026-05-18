from __future__ import annotations

from dossier_agent.models import ReplayHarnessReport, RunState
from dossier_agent.services.flight_recorder import build_flight_recorder_report


def build_replay_harness_report(state: RunState, expected_fingerprint: str | None = None) -> ReplayHarnessReport:
    recorder = build_flight_recorder_report(state)
    mismatches: list[str] = []
    if expected_fingerprint and expected_fingerprint != recorder.replay_fingerprint:
        mismatches.append(
            f"Expected replay fingerprint {expected_fingerprint}, got {recorder.replay_fingerprint}."
        )
    for step in recorder.steps:
        if not step.input_hash:
            mismatches.append(f"{step.step_id} is missing input hash.")
        if not step.output_hash:
            mismatches.append(f"{step.step_id} is missing output hash.")
    deterministic_possible = all(step.input_hash and step.output_hash for step in recorder.steps)
    if state.provider_mode not in {"fake", "deterministic", "FakeLLMClient"}:
        deterministic_possible = False
        mismatches.append(
            "Provider responses were not persisted for full deterministic replay; current report verifies state hashes only."
        )
    return ReplayHarnessReport(
        run_id=state.run_id,
        replay_fingerprint=recorder.replay_fingerprint,
        deterministic_replay_possible=deterministic_possible,
        matched_current_state=not mismatches,
        checked_step_count=len(recorder.steps),
        mismatches=mismatches,
        summary={
            "final_status": state.status,
            "provider_mode": state.provider_mode,
            "provider_model": state.provider_model,
            "fallback_step_count": recorder.summary.get("fallback_step_count", 0),
            "cited_evidence_count": recorder.summary.get("cited_evidence_count", 0),
        },
    )
