from __future__ import annotations

from pathlib import Path

from dossier_agent.agents.audit_agent import AuditAgent
from dossier_agent.agents.audit_reviewer import AuditReviewer
from dossier_agent.agents.base import BaseAgent
from dossier_agent.agents.bear_reviewer import BearReviewer
from dossier_agent.agents.bull_reviewer import BullReviewer
from dossier_agent.agents.critique_aggregator import aggregate_critiques
from dossier_agent.agents.financial_data_agent import FinancialDataAgent
from dossier_agent.agents.generator_agent import extract_claims_from_memo, generate_initial_memo
from dossier_agent.agents.news_agent import NewsAgent
from dossier_agent.agents.revision_planner import build_revision_plan
from dossier_agent.agents.risk_factor_agent import RiskFactorAgent
from dossier_agent.agents.schemas import AgentTaskResult, MultiAgentReviewArtifact, SupervisorDispatchArtifact
from dossier_agent.agents.supervisor import SupervisorAgent
from dossier_agent.models import RunState
from dossier_agent.multi_agent.checkpoint import MultiAgentCheckpoint
from dossier_agent.multi_agent.message_bus import MessageBus


class AgentRuntime:
    def __init__(self, *, base_dir: str | Path = "runs") -> None:
        self.bus = MessageBus(base_dir)
        self.checkpoint = MultiAgentCheckpoint(base_dir)
        self.agents: dict[str, BaseAgent] = {}
        for agent in [FinancialDataAgent(), RiskFactorAgent(), NewsAgent(), AuditAgent()]:
            self.register_agent(agent)
        self.supervisor = SupervisorAgent()

    def register_agent(self, agent: BaseAgent) -> None:
        self.agents[agent.name] = agent

    def run_supervisor_workflow(self, run_state: RunState, *, ticker: str | None = None) -> RunState:
        supervisor_output, messages = self.supervisor.plan(run_state, ticker=ticker)
        for message in messages:
            self.bus.send(message)
        run_state.runtime_artifacts["supervisor_dispatch"] = supervisor_output
        self.dispatch_messages(run_state)
        return run_state

    def dispatch_messages(self, run_state: RunState) -> RunState:
        results: list[AgentTaskResult] = []
        for agent_name, agent in self.agents.items():
            for message in self.bus.receive(agent_name):
                if message.status == "completed":
                    continue
                self.bus.mark_running(message.message_id)
                result = agent.run(message, run_state)
                results.append(result)
                if result.status == "success":
                    self.bus.mark_completed(message.message_id)
                else:
                    self.bus.mark_failed(message.message_id)
                self.checkpoint.write_agent_trace(run_state.run_id, agent_name, _trace_from_result(result))
        self.bus.save(run_state.run_id)
        dispatch = run_state.runtime_artifacts.get("supervisor_dispatch", {})
        artifact = SupervisorDispatchArtifact(
            run_id=run_state.run_id,
            intent=str(dispatch.get("intent", "unknown")),
            assigned_agents=list(dispatch.get("assigned_agents", [])),
            messages_created=len(self.bus.messages),
            completed=all(message.status == "completed" for message in self.bus.messages),
            dag_plan=dict(dispatch.get("dag_plan", {})),
            results=results,
        )
        run_state.runtime_artifacts["supervisor_dispatch"] = artifact.model_dump(mode="json")
        return run_state

    def resume(self, run_state: RunState) -> RunState:
        self.bus.load(run_state.run_id)
        return self.dispatch_messages(run_state)

    def run_creator_critic_review(self, run_state: RunState) -> MultiAgentReviewArtifact:
        if not (run_state.memo_draft or run_state.final_memo):
            generated = generate_initial_memo(run_state)
            run_state.memo_draft = generated["markdown"]
            claims = extract_claims_from_memo(run_state)
        else:
            claims = extract_claims_from_memo(run_state)
        reviewers = [BullReviewer(), BearReviewer(), AuditReviewer()]
        critiques = [reviewer.review(run_state, claim) for claim in claims for reviewer in reviewers]
        verdicts = aggregate_critiques(claims, critiques)
        revision_plan = build_revision_plan(run_state.run_id, claims, verdicts)
        traces = [
            {
                "agent_name": f"{critique.agent_role}_reviewer",
                "input_hash": critique.claim_id,
                "output_hash": f"{critique.verdict}:{critique.repair_action}",
                "latency_ms": 0.0,
                "status": "success",
                "evidence_ids_used": critique.evidence_ids,
                "claims_reviewed": [critique.claim_id],
            }
            for critique in critiques
        ]
        artifact = MultiAgentReviewArtifact(
            run_id=run_state.run_id,
            claims=claims,
            critiques=critiques,
            aggregated_verdicts=verdicts,
            revision_plan=revision_plan,
            traces=traces,
            summary={
                "claims_reviewed": len(claims),
                "reviewers": ["bull", "bear", "audit"],
                "unsupported_claims": len([item for item in verdicts if item.final_verdict == "unsupported"]),
                "weakly_supported_claims": len([item for item in verdicts if item.final_verdict == "weakly_supported"]),
                "contradicted_claims": len([item for item in verdicts if item.final_verdict == "contradicted"]),
            },
        )
        payload = artifact.model_dump(mode="json")
        run_state.runtime_artifacts["multi_agent_review_v2"] = payload
        self.checkpoint.write_review(run_state.run_id, payload)
        for trace in traces:
            self.checkpoint.write_agent_trace(run_state.run_id, str(trace["agent_name"]), trace)
        return artifact


def _trace_from_result(result: AgentTaskResult) -> dict:
    return {
        "agent_name": result.agent_name,
        "input_hash": result.input_hash,
        "output_hash": result.output_hash,
        "latency_ms": result.latency_ms,
        "status": result.status,
        "evidence_ids_used": result.evidence_ids,
        "claims_reviewed": result.output.get("claims_reviewed", []),
    }
