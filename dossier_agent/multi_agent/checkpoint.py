from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class MultiAgentCheckpoint:
    def __init__(self, base_dir: str | Path = "runs") -> None:
        self.base_dir = Path(base_dir)

    def write_agent_trace(self, run_id: str, agent_name: str, trace: dict[str, Any]) -> None:
        path = self.base_dir / run_id / "agents" / f"{agent_name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(trace, indent=2, sort_keys=True), encoding="utf-8")

    def write_review(self, run_id: str, payload: dict[str, Any]) -> None:
        path = self.base_dir / run_id / "multi_agent_review.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def read_review(self, run_id: str) -> dict[str, Any] | None:
        path = self.base_dir / run_id / "multi_agent_review.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
