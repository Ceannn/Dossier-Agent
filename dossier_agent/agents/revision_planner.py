from __future__ import annotations

from dossier_agent.agents.schemas import AggregatedVerdict, Claim, RevisionPlan


def build_revision_plan(run_id: str, claims: list[Claim], verdicts: list[AggregatedVerdict]) -> RevisionPlan:
    claim_by_id = {claim.claim_id: claim for claim in claims}
    actions: list[dict] = []
    for verdict in verdicts:
        claim = claim_by_id.get(verdict.claim_id)
        action = verdict.repair_action
        if action == "none":
            continue
        payload = {"claim_id": verdict.claim_id, "action": action, "verdict": verdict.final_verdict}
        if action == "request_more_evidence":
            query_text = claim.claim_text if claim else verdict.claim_id
            payload.update(
                {
                    "suggested_query": query_text,
                    "target_tools": _target_tools(claim),
                }
            )
        elif action == "rewrite_section":
            payload["instruction"] = "Downgrade confidence and avoid implying more than approved evidence supports."
        elif action == "downgrade_confidence":
            payload["instruction"] = "Reduce confidence and preserve explicit uncertainty language."
        elif action == "remove_claim":
            payload["instruction"] = "Remove this claim unless new approved evidence is added."
        elif action == "block_publish":
            payload["instruction"] = "Block publication until contradiction or phantom citation is resolved."
        actions.append(payload)

    should_request = any(action["action"] == "request_more_evidence" for action in actions)
    should_block = any(verdict.blocking or verdict.repair_action == "block_publish" for verdict in verdicts)
    should_regenerate = any(action["action"] in {"rewrite_section", "downgrade_confidence", "remove_claim"} for action in actions)
    summary = (
        f"{sum(1 for action in actions if action['action'] == 'request_more_evidence')} claims require more evidence, "
        f"{sum(1 for action in actions if action['action'] == 'rewrite_section')} sections should be rewritten, "
        f"block_publish={str(should_block).lower()}."
    )
    return RevisionPlan(
        run_id=run_id,
        actions=actions,
        should_regenerate=should_regenerate,
        should_request_more_evidence=should_request,
        should_block_publish=should_block,
        summary=summary,
    )


def _target_tools(claim: Claim | None) -> list[str]:
    if claim is None:
        return ["sec_companyfacts"]
    if claim.claim_type == "financial":
        return ["sec_companyfacts"]
    if claim.claim_type == "risk_factor":
        return ["sec_10k_risk"]
    if claim.claim_type == "news":
        return ["google_news_rss"]
    if claim.claim_type == "regulatory":
        return ["openfda", "google_news_rss"]
    if claim.claim_type == "macro":
        return ["bls", "world_bank"]
    return ["sec_companyfacts", "google_news_rss"]
