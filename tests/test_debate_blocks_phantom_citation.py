from __future__ import annotations

from pathlib import Path

from dossier_agent.debate.debate_runtime import DebateRuntime, demo_debate_input
from dossier_agent.debate.trace import DebateTraceWriter


def test_debate_blocks_phantom_citation(tmp_path: Path) -> None:
    runtime = DebateRuntime(trace_writer=DebateTraceWriter(tmp_path))
    output = runtime.run(demo_debate_input("demo_phantom_block"))

    verdicts = {verdict.claim_id: verdict for verdict in output.verdicts}
    assert verdicts["claim_003"].final_verdict == "contradicted"
    assert verdicts["claim_003"].blocking is True
    assert verdicts["claim_003"].repair_action == "block_publish"
    assert output.should_block_publish is True
