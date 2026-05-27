from __future__ import annotations

from pathlib import Path

from dossier_agent.agents.financial_data_agent import FinancialDataAgent
from dossier_agent.agents.schemas import AgentMessage
from dossier_agent.agents.supervisor import SupervisorAgent
from dossier_agent.models import EvidenceItem, RunState, SourceInput, SourceRef
from dossier_agent.multi_agent.agent_runtime import AgentRuntime


def _state(question: str = "Analyze TSLA 2023 cash flow and risk factors") -> RunState:
    state = RunState(
        question=question,
        sources=[SourceInput(type="text", label="TSLA", content="TSLA source", metadata={"ticker": "TSLA"})],
    )
    state.evidence_items = [
        EvidenceItem(
            id="E1",
            claim="TSLA operating cash flow declined in 2023.",
            verbatim="Official SEC evidence says TSLA operating cash flow declined in 2023 on working capital pressure.",
            source=SourceRef(type="text", uri="sec://tsla/companyfacts"),
            sub_question_id="financial",
            raw_extraction_id="RX1",
            confidence=0.85,
            review_status="approved",
            metadata={"official_source": True},
        ),
        EvidenceItem(
            id="E2",
            claim="TSLA faces regulatory risk related to autonomous driving.",
            verbatim="Item 1A discloses regulatory risks related to autonomous driving.",
            source=SourceRef(type="text", uri="sec://tsla/10k"),
            sub_question_id="risk",
            raw_extraction_id="RX2",
            confidence=0.8,
            review_status="approved",
            metadata={"official_source": True},
        ),
    ]
    state.approved_evidence_ids = ["E1", "E2"]
    state.memo_draft = "TSLA operating cash flow declined in 2023 [E1]. TSLA regulatory risk increased [E2]."
    return state


def test_supervisor_assigns_financial_agent_for_financial_query() -> None:
    output, messages = SupervisorAgent().plan(_state("What was TSLA cash flow in 2023?"))
    assert output["intent"] == "financial_facts"
    assert "financial_data_agent" in output["assigned_agents"]
    assert messages[0].model_dump(mode="json")["to_agent"] == "financial_data_agent"


def test_supervisor_assigns_multiple_agents_for_mixed_query() -> None:
    output, _ = SupervisorAgent().plan(_state("Analyze TSLA revenue, risk factors, recent news, and regulatory investigation."))
    assert output["intent"] == "mixed_due_diligence"
    assert {"financial_data_agent", "risk_factor_agent", "news_agent", "audit_agent"} <= set(output["assigned_agents"])


def test_agent_messages_are_json_schema_valid() -> None:
    message = AgentMessage(run_id="run1", from_agent="supervisor", to_agent="financial_data_agent", task_type="research", payload={"query": "x"})
    encoded = message.model_dump_json()
    assert AgentMessage.model_validate_json(encoded).message_id == message.message_id


def test_financial_data_agent_outputs_metric_period_basis() -> None:
    state = _state()
    result = FinancialDataAgent().run(
        AgentMessage(run_id=state.run_id, from_agent="supervisor", to_agent="financial_data_agent", task_type="research", payload={}),
        state,
    )
    fact = result.output["financial_facts"][0]
    assert fact["metric"] == "cash_flow"
    assert fact["period"] == "2023"
    assert fact["basis"] == "GAAP"


def test_supervisor_runtime_writes_messages_and_resume_skips_completed(tmp_path: Path) -> None:
    state = _state()
    runtime = AgentRuntime(base_dir=tmp_path)
    runtime.run_supervisor_workflow(state, ticker="TSLA")
    assert (tmp_path / state.run_id / "messages.jsonl").exists()
    assert state.runtime_artifacts["supervisor_dispatch"]["completed"] is True
    before = list(runtime.bus.messages)
    runtime.resume(state)
    assert [message.status for message in before] == ["completed"] * len(before)
