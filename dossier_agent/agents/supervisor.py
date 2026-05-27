from __future__ import annotations

from typing import Any

from dossier_agent.agents.schemas import AgentMessage
from dossier_agent.models import RunState
from dossier_agent.services.dag_planner import build_dag_plan
from dossier_agent.services.semantic_router import route_query


AGENTS_BY_INTENT = {
    "financial_facts": ["financial_data_agent", "audit_agent"],
    "risk_factors": ["risk_factor_agent", "audit_agent"],
    "news_sentiment": ["news_agent", "audit_agent"],
    "regulatory_or_litigation": ["risk_factor_agent", "news_agent", "audit_agent"],
    "macro_data": ["financial_data_agent", "audit_agent"],
    "company_overview": ["financial_data_agent", "news_agent", "audit_agent"],
    "mixed_due_diligence": ["financial_data_agent", "risk_factor_agent", "news_agent", "audit_agent"],
}


class SupervisorAgent:
    name = "supervisor"

    def plan(self, state: RunState, *, ticker: str | None = None) -> tuple[dict[str, Any], list[AgentMessage]]:
        router = route_query(state.question)
        dag_plan = build_dag_plan(state.question, run_id=state.run_id, router_output=router)
        assigned = AGENTS_BY_INTENT.get(router.intent, ["financial_data_agent", "audit_agent"])
        messages = [
            AgentMessage(
                run_id=state.run_id,
                from_agent=self.name,
                to_agent=agent_name,
                task_type="research_worker" if agent_name != "audit_agent" else "audit_worker",
                payload={
                    "query": state.question,
                    "ticker": ticker or _ticker_from_state(state),
                    "intent": router.intent,
                    "approved_evidence_ids": list(state.approved_evidence_ids),
                },
            )
            for agent_name in assigned
        ]
        return (
            {
                "intent": router.intent,
                "assigned_agents": assigned,
                "dag_plan": dag_plan.model_dump(mode="json"),
            },
            messages,
        )


def _ticker_from_state(state: RunState) -> str | None:
    for source in state.sources:
        ticker = source.metadata.get("ticker")
        if ticker:
            return str(ticker).upper()
    return None
