from __future__ import annotations

import json
from pathlib import Path

from dossier_agent.debate.schemas import DebateOutput


class DebateTraceWriter:
    def __init__(self, base_dir: str | Path = "runs") -> None:
        self.base_dir = Path(base_dir)

    def write(self, output: DebateOutput) -> Path:
        path = self.base_dir / output.run_id / "multi_agent_debate.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output.model_dump(mode="json"), indent=2, sort_keys=True), encoding="utf-8")
        return path

    def read(self, run_id: str) -> DebateOutput | None:
        path = self.base_dir / run_id / "multi_agent_debate.json"
        if not path.exists():
            return None
        return DebateOutput(**json.loads(path.read_text(encoding="utf-8")))
