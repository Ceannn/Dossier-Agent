from __future__ import annotations

from pathlib import Path

from dossier_agent.debate.debate_runtime import DebateRuntime, demo_debate_input
from dossier_agent.debate.trace import DebateTraceWriter


def test_debate_runtime_writes_trace(tmp_path: Path) -> None:
    runtime = DebateRuntime(trace_writer=DebateTraceWriter(tmp_path))
    output = runtime.run(demo_debate_input("demo_debate_trace"))
    assert (tmp_path / "demo_debate_trace" / "multi_agent_debate.json").exists()
    assert output.claims_reviewed == 3


def test_debate_runtime_runs_two_rounds(tmp_path: Path) -> None:
    runtime = DebateRuntime(trace_writer=DebateTraceWriter(tmp_path))
    debate_input = demo_debate_input("demo_two_rounds")
    debate_input.claims = debate_input.claims[:2]
    output = runtime.run(debate_input)
    assert len(output.rounds) == 2
    assert all(round_.arguments for round_ in output.rounds)
