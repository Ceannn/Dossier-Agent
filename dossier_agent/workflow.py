from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter

from fastapi import HTTPException

from dossier_agent.models import (
    GenerationProgress,
    LLMTraceEvent,
    ReviewAction,
    RunEvent,
    RunState,
    SectionView,
    SourceInput,
    utcnow,
)
from dossier_agent.repository import RunRepository
from dossier_agent.services.conflicts import detect_conflicts
from dossier_agent.services.claim_verifier import build_claim_verification_report
from dossier_agent.services.data_sources import DataSourceRegistry, default_data_source_registry
from dossier_agent.services.evidence import build_outline, structure_evidence
from dossier_agent.services.eval_dashboard import build_run_eval_dashboard_report
from dossier_agent.services.export import build_artifact, build_artifact_version
from dossier_agent.services.gap_repair import run_gap_repair_round
from dossier_agent.services.gaps import build_evidence_gap_report
from dossier_agent.services.ingestion import (
    build_sources_summary,
    default_subquestions,
    gather_extractions,
    load_sources,
    validate_sources,
)
from dossier_agent.services.llm import LLMClient
from dossier_agent.services.memo import finalize_memo_markdown, generate_section_draft
from dossier_agent.services.provider_usage import summarize_provider_usage
from dossier_agent.services.research_planner import build_flagship_research_plan
from dossier_agent.services.retrieval import build_retrieval_report, filter_sources_by_retrieval
from dossier_agent.services.review import apply_review_actions, unresolved_conflicts, validate_review_actions


MAX_PARALLEL_SECTION_GENERATION = 5


class WorkflowService:
    def __init__(
        self,
        repo: RunRepository,
        llm: LLMClient,
        retrieval_mode: str = "fake",
        conflict_judge_workers: int = 1,
        data_source_registry: DataSourceRegistry | None = None,
        repair_max_rounds: int = 1,
        repair_official_sources_only: bool = True,
    ) -> None:
        self.repo = repo
        self.llm = llm
        self.retrieval_mode = retrieval_mode
        self.conflict_judge_workers = max(conflict_judge_workers, 1)
        self.data_source_registry = data_source_registry or default_data_source_registry()
        self.repair_max_rounds = max(repair_max_rounds, 0)
        self.repair_official_sources_only = repair_official_sources_only

    def _trace(
        self,
        state: RunState,
        stage: str,
        operation: str,
        status: str,
        *,
        duration_ms: float | None = None,
        detail: str = "",
        fallback_used: bool = False,
        metadata: dict | None = None,
        persist: bool = False,
    ) -> None:
        trace_metadata = dict(metadata or {})
        if status not in {"started", "skipped"} and hasattr(self.llm, "pop_provider_call_record"):
            provider_record = self.llm.pop_provider_call_record()
            if provider_record is not None:
                provider_record.run_id = state.run_id
                provider_record.stage = stage
                provider_record.operation = operation
                self.repo.save_provider_call_record(provider_record)
                trace_metadata.update(
                    {
                        "provider_call_id": provider_record.call_id,
                        "cache_status": provider_record.cache_status,
                        "token_usage": {
                            "prompt_tokens": provider_record.prompt_tokens,
                            "completion_tokens": provider_record.completion_tokens,
                            "total_tokens": provider_record.total_tokens,
                        },
                        "estimated_cost_usd": provider_record.estimated_cost_usd,
                    }
                )
        state.llm_trace.append(
            LLMTraceEvent(
                stage=stage,
                operation=operation,
                status=status,  # type: ignore[arg-type]
                duration_ms=duration_ms,
                detail=detail,
                fallback_used=fallback_used,
                metadata=trace_metadata,
            )
        )
        if persist:
            self.repo.update_run(state)

    def log_event(
        self,
        run_id: str,
        actor_id: str,
        event_type: str,
        payload: dict | None = None,
    ) -> None:
        self.repo.save_run_event(
            RunEvent(
                run_id=run_id,
                actor_id=actor_id,
                event_type=event_type,  # type: ignore[arg-type]
                payload=payload or {},
            )
        )

    def initialize_run(self, question: str, sources: list[SourceInput]) -> RunState:
        state = RunState(
            question=question,
            sources=sources,
            provider_mode=getattr(self.llm, "provider_mode", self.llm.__class__.__name__.lower()),
            provider_model=getattr(self.llm, "provider_model", self.llm.__class__.__name__),
            provider_profile=getattr(self.llm, "provider_profile", "default"),
            status="processing",
            current_step="queued",
            generation_progress=GenerationProgress(phase="queued"),
        )
        self.repo.create_run(state)
        return state

    def create_run(self, question: str, sources: list[SourceInput]) -> RunState:
        state = self.initialize_run(question, sources)
        return self.process_run(state.run_id)

    def process_run(self, run_id: str) -> RunState:
        state = self.repo.get_run(run_id)
        if state is None:
            raise RuntimeError(f"Run not found: {run_id}")
        try:
            state.status = "processing"
            state.current_step = "intake"
            state.generation_progress.phase = "intake"
            self.repo.update_run(state)
            validate_sources(state.sources)

            state.current_step = "planning"
            state.generation_progress.phase = "planning"
            self.repo.update_run(state)
            loaded_sources = load_sources(state.sources)
            self._trace(
                state,
                "planning",
                "plan",
                "started",
                detail="Starting sub-question planning with provider call.",
                metadata={"source_count": len(loaded_sources)},
                persist=True,
            )
            started = perf_counter()
            try:
                plan = self.llm.plan(state.question, build_sources_summary(loaded_sources))
                self._trace(
                    state,
                    "planning",
                    "plan",
                    "success",
                    duration_ms=(perf_counter() - started) * 1000,
                    detail=f"Planner returned {len(plan)} sub-question(s).",
                    metadata={"subquestion_count": len(plan)},
                )
            except Exception:
                self._trace(
                    state,
                    "planning",
                    "plan",
                    "fallback",
                    duration_ms=(perf_counter() - started) * 1000,
                    detail="Planner failed; default sub-questions used instead.",
                    fallback_used=True,
                )
                plan = default_subquestions(state.question)
            state.research_plan = build_flagship_research_plan(state.question, plan or default_subquestions(state.question))
            self.repo.update_run(state)

            state.current_step = "retrieval"
            state.generation_progress.phase = "retrieval"
            self.repo.update_run(state)
            loaded_sources = self._assemble_evidence_from_loaded_sources(state, loaded_sources)

            for round_index in range(1, self.repair_max_rounds + 1):
                gap_report = build_evidence_gap_report(state)
                if not gap_report.critical_gaps and not gap_report.warning_gaps:
                    break
                new_sources, attempt = run_gap_repair_round(
                    state,
                    self.data_source_registry,
                    round_index=round_index,
                    official_sources_only=self.repair_official_sources_only,
                )
                state.tool_invocations.extend(attempt.tool_invocations)
                if not new_sources:
                    remaining = build_evidence_gap_report(state)
                    attempt.remaining_critical_gaps = remaining.critical_gaps
                    attempt.remaining_warning_gaps = remaining.warning_gaps
                    state.gap_repair_attempts.append(attempt)
                    self.repo.update_run(state)
                    break
                state.sources.extend(new_sources)
                loaded_sources = load_sources(state.sources)
                before_evidence_count = len(state.evidence_items)
                loaded_sources = self._assemble_evidence_from_loaded_sources(state, loaded_sources)
                remaining = build_evidence_gap_report(state)
                attempt.added_evidence_count = max(0, len(state.evidence_items) - before_evidence_count)
                attempt.remaining_critical_gaps = remaining.critical_gaps
                attempt.remaining_warning_gaps = remaining.warning_gaps
                state.gap_repair_attempts.append(attempt)
                self.repo.update_run(state)

            state.status = "awaiting_review"
            state.current_step = "awaiting_review"
            state.generation_progress.phase = "awaiting_review"
            state.review_stage = "awaiting_owner_review"
            self.repo.update_run(state)
            self.log_event(
                state.run_id,
                state.owner_id or "owner",
                "owner_review_requested",
                {"conflict_count": len(state.conflicts), "priority": state.priority},
            )
            return state
        except Exception as exc:
            state.status = "failed"
            state.current_step = "failed"
            state.error = str(exc)
            self.repo.update_run(state)
            raise

    def _assemble_evidence_from_loaded_sources(self, state: RunState, loaded_sources: list) -> list:
        state.current_step = "retrieval"
        state.generation_progress.phase = "retrieval"
        self.repo.update_run(state)
        retrieval_started = perf_counter()
        try:
            state.retrieval_report = build_retrieval_report(
                state.run_id,
                loaded_sources,
                state.research_plan,
                mode=self.retrieval_mode,
            )
            loaded_sources_for_extraction = filter_sources_by_retrieval(loaded_sources, state.retrieval_report)
            self._trace(
                state,
                "retrieval",
                "hybrid_retrieval",
                "success",
                duration_ms=(perf_counter() - retrieval_started) * 1000,
                detail=(
                    f"Selected {state.retrieval_report.selected_chunk_count} "
                    f"of {state.retrieval_report.chunk_count} chunk(s)."
                ),
                metadata={
                    "mode": state.retrieval_report.mode,
                    "selected_chunk_count": state.retrieval_report.selected_chunk_count,
                    "chunk_count": state.retrieval_report.chunk_count,
                },
                fallback_used=state.retrieval_report.fallback_used,
            )
        except Exception:
            loaded_sources_for_extraction = loaded_sources
            self._trace(
                state,
                "retrieval",
                "hybrid_retrieval",
                "fallback",
                duration_ms=(perf_counter() - retrieval_started) * 1000,
                detail="Hybrid retrieval failed; using all loaded segments.",
                fallback_used=True,
            )
        self.repo.update_run(state)

        state.current_step = "gathering"
        state.generation_progress.phase = "gathering"
        self.repo.update_run(state)
        state.raw_extractions = gather_extractions(loaded_sources_for_extraction, state.research_plan)

        state.current_step = "evidence_assembly"
        state.generation_progress.phase = "evidence_assembly"
        self.repo.update_run(state)
        state.evidence_items = structure_evidence(
            state.raw_extractions,
            self.llm,
            trace=lambda payload: self._trace(state, **payload),
        )
        if state.retrieval_report is not None:
            state.retrieval_report.promoted_evidence_ids = [
                item.id for item in state.evidence_items if item.source_chunk_id
            ]
        state.conflicts = detect_conflicts(
            state.evidence_items,
            self.llm,
            trace=lambda payload: self._trace(state, **payload),
            judge_workers=self.conflict_judge_workers,
        )
        state.outline = build_outline(state.question, state.evidence_items, state.research_plan)
        self.repo.update_run(state)
        return loaded_sources

    def queue_resume_run(self, run_id: str) -> RunState:
        state = self.repo.get_run(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        if state.status != "awaiting_review":
            raise HTTPException(status_code=400, detail="Run is not waiting for review.")
        state.status = "processing"
        state.current_step = "review_queued"
        state.generation_progress.phase = "review_queued"
        state.review_stage = "reviewer_approved"
        self.repo.update_run(state)
        return state

    def resume_run(self, run_id: str, actions: list[ReviewAction], approved: bool) -> RunState:
        self.queue_resume_run(run_id)
        return self.process_resume_run(run_id, actions, approved)

    def process_resume_run(self, run_id: str, actions: list[ReviewAction], approved: bool) -> RunState:
        state = self.repo.get_run(run_id)
        if state is None:
            raise RuntimeError(f"Run not found: {run_id}")

        previously_waiting = state.status == "awaiting_review" or state.current_step == "review_queued"
        if not previously_waiting and state.status != "processing":
            raise RuntimeError("Run is not ready to resume.")

        state.status = "processing"
        state.current_step = "review"
        state.generation_progress.phase = "review"
        self.repo.update_run(state)
        validate_review_actions(actions)
        decision = apply_review_actions(state, actions, approved)
        self.repo.save_review_decision(decision)

        if not approved:
            state.status = "awaiting_review"
            state.current_step = "awaiting_review"
            state.generation_progress.phase = "awaiting_review"
            state.review_stage = "reviewer_rejected"
            self.repo.update_run(state)
            return state

        unresolved = unresolved_conflicts(state.conflicts)
        if unresolved:
            raise RuntimeError(
                "All conflicts must be explicitly resolved before approval."
            )

        sections = state.outline.sections if state.outline else []
        state.section_drafts = []
        state.generation_progress = GenerationProgress(
            phase="generation",
            total_sections=len(sections),
            completed_sections=0,
        )
        state.current_step = "generation"
        self.repo.update_run(state)
        self.log_event(
            state.run_id,
            state.reviewer_id or state.owner_id or "system",
            "generation_started",
            {"section_count": len(sections)},
        )
        approved_items = [item for item in state.evidence_items if item.id in state.approved_evidence_ids]
        if sections:
            state.generation_progress.phase = "generating_sections_parallel"
            state.generation_progress.current_section_id = None
            state.generation_progress.current_section_title = "Generating sections in parallel"
            self.repo.update_run(state)

            for section in sections:
                self._trace(
                    state,
                    "generation",
                    "generate_section",
                    "started",
                    detail=f"Generating section {section.id}.",
                    metadata={"section_id": section.id, "section_title": section.title},
                    persist=False,
                )
            self.repo.update_run(state)

            def build_draft(index: int) -> tuple[int, object, list[dict]]:
                section = sections[index]
                section_state = state.model_copy(deep=True)
                trace_events: list[dict] = []
                draft = generate_section_draft(
                    section_state,
                    section,
                    approved_items,
                    self.llm,
                    trace=lambda payload: trace_events.append(payload),
                )
                return index, draft, trace_events

            drafts_by_index: dict[int, object] = {}
            trace_by_index: dict[int, list[dict]] = {}
            max_workers = min(MAX_PARALLEL_SECTION_GENERATION, len(sections))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(build_draft, index) for index in range(len(sections))]
                for future in as_completed(futures):
                    index, draft, trace_events = future.result()
                    drafts_by_index[index] = draft
                    trace_by_index[index] = trace_events
                    state.generation_progress.completed_sections += 1
                    state.generation_progress.current_section_id = sections[index].id
                    state.generation_progress.current_section_title = sections[index].title
                    self.repo.update_run(state)

            state.section_drafts = [drafts_by_index[index] for index in range(len(sections))]
            for index in range(len(sections)):
                for payload in trace_by_index.get(index, []):
                    self._trace(state, **payload)
            self.repo.update_run(state)

        state.generation_progress.phase = "assembling_export"
        state.generation_progress.current_section_id = None
        state.generation_progress.current_section_title = None
        state.current_step = "export"
        self.repo.update_run(state)
        state.memo_draft, state.citation_issues = finalize_memo_markdown(
            state,
            self.llm,
            trace=lambda payload: self._trace(state, **payload),
        )
        self.repo.update_run(state)
        if state.citation_issues:
            raise RuntimeError(
                f"Citation integrity checks failed with {len(state.citation_issues)} issue(s)."
            )

        state.final_memo = build_artifact(state)
        state.claim_verification = build_claim_verification_report(state)
        provider_records = self.repo.list_provider_call_records(run_id=state.run_id, limit=5000)
        state.eval_dashboard = build_run_eval_dashboard_report(
            state,
            summarize_provider_usage(f"run:{state.run_id}", provider_records),
        )
        state.status = "completed"
        state.current_step = "completed"
        state.generation_progress.phase = "completed"
        state.review_stage = "completed"
        state.completed_at = utcnow()
        self.repo.update_run(state)
        self.repo.save_artifact_version(build_artifact_version(state))
        self.log_event(
            state.run_id,
            state.reviewer_id or state.owner_id or "system",
            "artifact_completed",
            {"review_stage": state.review_stage, "section_count": len(state.section_drafts)},
        )
        return state

    def mark_failed(self, run_id: str, error: str) -> RunState | None:
        state = self.repo.get_run(run_id)
        if state is None:
            return None
        state.status = "failed"
        state.current_step = "failed"
        state.generation_progress.phase = "failed"
        state.error = error
        self.repo.update_run(state)
        return state

    def get_run(self, run_id: str) -> RunState:
        state = self.repo.get_run(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        return state

    def list_sections(self, run_id: str) -> list[SectionView]:
        state = self.get_run(run_id)
        if state.final_memo is None or not state.outline:
            raise HTTPException(status_code=400, detail="Run has no completed memo sections yet.")
        drafts = {draft.section_id: draft for draft in state.section_drafts}
        return [
            SectionView(
                section_id=section.id,
                title=section.title,
                order=section.order,
                markdown=drafts[section.id].markdown if section.id in drafts else "",
                approved_evidence_ids=drafts[section.id].approved_evidence_ids if section.id in drafts else [],
                resolved_conflict_ids=drafts[section.id].resolved_conflict_ids if section.id in drafts else [],
                generation_mode=drafts[section.id].generation_mode if section.id in drafts else "deterministic_fallback",
                support_summary=drafts[section.id].support_summary if section.id in drafts else "",
                citation_issue_count=len(drafts[section.id].citation_issues) if section.id in drafts else 0,
            )
            for section in state.outline.sections
        ]

    def regenerate_section(self, run_id: str, section_id: str) -> RunState:
        state = self.get_run(run_id)
        if state.status != "completed" or state.final_memo is None or not state.outline:
            raise HTTPException(status_code=400, detail="Run must be completed before section regeneration.")
        if self.repo.get_active_job(run_id) is not None:
            raise HTTPException(status_code=400, detail="Run has an active background job.")

        target_section = next((section for section in state.outline.sections if section.id == section_id), None)
        if target_section is None:
            raise HTTPException(status_code=404, detail="Section not found.")

        baseline_versions = self.repo.list_artifact_versions(run_id)
        if not baseline_versions:
            self.repo.save_artifact_version(build_artifact_version(state))

        working_state = state.model_copy(deep=True)
        approved_items = [
            item for item in working_state.evidence_items if item.id in working_state.approved_evidence_ids
        ]
        new_draft = generate_section_draft(working_state, target_section, approved_items, self.llm)

        replaced = False
        for index, draft in enumerate(working_state.section_drafts):
            if draft.section_id == section_id:
                working_state.section_drafts[index] = new_draft
                replaced = True
                break
        if not replaced:
            working_state.section_drafts.append(new_draft)

        working_state.memo_draft, working_state.citation_issues = finalize_memo_markdown(working_state, self.llm)
        if working_state.citation_issues:
            raise HTTPException(
                status_code=400,
                detail=f"Section regeneration failed citation integrity with {len(working_state.citation_issues)} issue(s).",
            )

        working_state.final_memo = build_artifact(working_state)
        working_state.current_step = "completed"
        working_state.status = "completed"
        working_state.generation_progress.phase = "completed"
        working_state.review_stage = "completed"
        self.repo.update_run(working_state)
        self.repo.save_artifact_version(
            build_artifact_version(
                working_state,
                source="section_regeneration",
                regenerated_section_id=section_id,
            )
        )
        self.log_event(
            run_id,
            working_state.owner_id or "owner",
            "section_regenerated",
            {"section_id": section_id},
        )
        return working_state

    def get_diagnostics(self, run_id: str) -> list[LLMTraceEvent]:
        state = self.get_run(run_id)
        return state.llm_trace

    def get_timeline(self, run_id: str) -> list[RunEvent]:
        self.get_run(run_id)
        return self.repo.list_run_events(run_id)
