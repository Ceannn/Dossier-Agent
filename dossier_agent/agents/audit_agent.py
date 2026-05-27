from __future__ import annotations

import re
from typing import Any

from dossier_agent.agents.base import BaseAgent
from dossier_agent.agents.schemas import AgentMessage
from dossier_agent.models import RunState


class AuditAgent(BaseAgent):
    name = "audit_agent"

    def handle(self, message: AgentMessage, state: RunState) -> tuple[dict[str, Any], list[str]]:
        approved = set(state.approved_evidence_ids)
        all_ids = {item.id for item in state.evidence_items}
        findings: list[dict[str, Any]] = []
        memo = state.memo_draft or (state.final_memo.markdown if state.final_memo else "")
        for citation_id in sorted(set(re.findall(r"\[(E[0-9A-Za-z_-]+)\]", memo))):
            if citation_id not in all_ids:
                findings.append({"claim_id": citation_id, "status": "unsupported", "reason": "Phantom citation does not exist."})
            elif citation_id not in approved:
                findings.append({"claim_id": citation_id, "status": "unsupported", "reason": "Citation exists but is not approved."})
        if not findings and state.evidence_items and not approved:
            findings.append({"claim_id": "all", "status": "unsupported", "reason": "No approved evidence is available."})
        return {"audit_findings": findings}, sorted(approved)
