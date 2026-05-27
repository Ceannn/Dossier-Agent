from __future__ import annotations

from dossier_agent.debate.schemas import ClaimDebateVerdict, ClaimForDebate, DebateRevisionPlan


class RevisionPlanner:
    def plan(self, run_id: str, claims: list[ClaimForDebate], verdicts: list[ClaimDebateVerdict]) -> DebateRevisionPlan:
        claims_by_id = {claim.claim_id: claim for claim in claims}
        actions: list[dict] = []
        for verdict in verdicts:
            if verdict.repair_action == "none":
                continue
            claim = claims_by_id.get(verdict.claim_id)
            action = {"claim_id": verdict.claim_id, "action": verdict.repair_action, "verdict": verdict.final_verdict}
            if verdict.repair_action == "rewrite_section":
                action.update(
                    {
                        "instruction": "Downgrade wording to match approved evidence and remove overclaim language.",
                        "target_section": claim.section if claim else "unknown",
                    }
                )
            elif verdict.repair_action == "request_more_evidence":
                action.update(
                    {
                        "suggested_query": claim.claim_text if claim else verdict.claim_id,
                        "target_tools": _target_tools(claim),
                    }
                )
            elif verdict.repair_action == "block_publish":
                action["instruction"] = "Block publish until citation/evidence contradiction is resolved."
            elif verdict.repair_action == "remove_claim":
                action["instruction"] = "Remove claim unless new approved evidence is added."
            elif verdict.repair_action == "downgrade_confidence":
                action["instruction"] = "Lower confidence and preserve uncertainty."
            actions.append(action)
        return DebateRevisionPlan(
            run_id=run_id,
            actions=actions,
            should_block_publish=any(verdict.blocking or verdict.repair_action == "block_publish" for verdict in verdicts),
            should_regenerate=any(action["action"] in {"rewrite_section", "downgrade_confidence", "remove_claim"} for action in actions),
            should_request_more_evidence=any(action["action"] == "request_more_evidence" for action in actions),
        )


def _target_tools(claim: ClaimForDebate | None) -> list[str]:
    if claim is None:
        return ["sec_companyfacts"]
    if claim.claim_type == "financial":
        return ["sec_companyfacts"]
    if claim.claim_type == "risk_factor":
        return ["sec_10k_risk"]
    if claim.claim_type == "news_event":
        return ["google_news_rss"]
    if claim.claim_type == "regulatory":
        return ["openfda", "google_news_rss"]
    if claim.claim_type == "macro":
        return ["bls", "world_bank"]
    return ["sec_companyfacts", "google_news_rss"]
