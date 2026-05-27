from __future__ import annotations

import json
from pathlib import Path

from dossier_agent.agents.schemas import AgentMessage


class MessageBus:
    def __init__(self, base_dir: str | Path = "runs") -> None:
        self.base_dir = Path(base_dir)
        self.messages: list[AgentMessage] = []

    def send(self, message: AgentMessage) -> None:
        self.messages.append(message)

    def receive(self, agent_name: str) -> list[AgentMessage]:
        return [message for message in self.messages if message.to_agent == agent_name and message.status in {"pending", "failed"}]

    def mark_completed(self, message_id: str) -> None:
        self._mark(message_id, "completed")

    def mark_running(self, message_id: str) -> None:
        self._mark(message_id, "running")

    def mark_failed(self, message_id: str) -> None:
        self._mark(message_id, "failed")

    def save(self, run_id: str) -> None:
        path = self.base_dir / run_id / "messages.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for message in self.messages:
                handle.write(json.dumps(message.model_dump(mode="json"), sort_keys=True) + "\n")

    def load(self, run_id: str) -> None:
        path = self.base_dir / run_id / "messages.jsonl"
        self.messages = []
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    self.messages.append(AgentMessage(**json.loads(line)))

    def _mark(self, message_id: str, status: str) -> None:
        for index, message in enumerate(self.messages):
            if message.message_id == message_id:
                self.messages[index] = message.model_copy(update={"status": status})
                return
