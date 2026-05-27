from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from typing import Any

from dossier_agent.agents.schemas import AgentMessage, AgentTaskResult
from dossier_agent.models import RunState


def stable_hash(value: Any) -> str:
    def default(obj: Any) -> Any:
        if hasattr(obj, "model_dump"):
            return obj.model_dump(mode="json")
        return str(obj)

    payload = json.dumps(value, default=default, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class BaseAgent(ABC):
    name: str = "base_agent"

    def run(self, message: AgentMessage, state: RunState) -> AgentTaskResult:
        started = time.perf_counter()
        input_payload = {"message": message.model_dump(mode="json"), "run_id": state.run_id}
        try:
            output, evidence_ids = self.handle(message, state)
            status = "success"
            error = None
        except Exception as exc:
            output = {}
            evidence_ids = []
            status = "failed"
            error = str(exc)
        return AgentTaskResult(
            run_id=state.run_id,
            agent_name=self.name,
            task_type=message.task_type,
            status=status,  # type: ignore[arg-type]
            output=output,
            evidence_ids=evidence_ids,
            error=error,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            input_hash=stable_hash(input_payload),
            output_hash=stable_hash(output),
        )

    @abstractmethod
    def handle(self, message: AgentMessage, state: RunState) -> tuple[dict[str, Any], list[str]]:
        raise NotImplementedError
