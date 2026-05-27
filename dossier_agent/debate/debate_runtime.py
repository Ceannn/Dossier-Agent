from __future__ import annotations

import re
from pathlib import Path

from dossier_agent.agents.generator_agent import extract_claims_from_memo
from dossier_agent.debate.audit_agent import AuditAgent
from dossier_agent.debate.bear_agent import BearAgent
from dossier_agent.debate.bull_agent import BullAgent
from dossier_agent.debate.judge_aggregator import JudgeAggregator
from dossier_agent.debate.revision_planner import RevisionPlanner
from dossier_agent.debate.schemas import ClaimForDebate, DebateInput, DebateOutput, DebateRound, EvidenceForDebate
from dossier_agent.debate.trace import DebateTraceWriter
from dossier_agent.models import EvidenceItem, RunState


class DebateRuntime:
    def __init__(
        self,
        bull_agent: BullAgent | None = None,
        bear_agent: BearAgent | None = None,
        audit_agent: AuditAgent | None = None,
        judge: JudgeAggregator | None = None,
        revision_planner: RevisionPlanner | None = None,
        trace_writer: DebateTraceWriter | None = None,
    ) -> None:
        self.bull_agent = bull_agent or BullAgent()
        self.bear_agent = bear_agent or BearAgent()
        self.audit_agent = audit_agent or AuditAgent()
        self.judge = judge or JudgeAggregator()
        self.revision_planner = revision_planner or RevisionPlanner()
        self.trace_writer = trace_writer or DebateTraceWriter()

    def run(self, debate_input: DebateInput) -> DebateOutput:
        rounds: list[DebateRound] = []
        round1_arguments = []
        for claim in debate_input.claims:
            bull = self.bull_agent.argue(run_id=debate_input.run_id, round_id=1, claim=claim, approved_evidence=debate_input.approved_evidence)
            bear = self.bear_agent.argue(run_id=debate_input.run_id, round_id=1, claim=claim, approved_evidence=debate_input.approved_evidence, bull_arguments=[bull])
            audit = self.audit_agent.argue(run_id=debate_input.run_id, round_id=1, claim=claim, approved_evidence=debate_input.approved_evidence, peer_arguments=[bull, bear])
            round1_arguments.extend([bull, bear, audit])
        rounds.append(DebateRound(run_id=debate_input.run_id, round_id=1, arguments=round1_arguments))

        all_arguments = list(round1_arguments)
        if debate_input.max_rounds >= 2:
            round2_arguments = []
            for claim in debate_input.claims:
                claim_round1 = [argument for argument in round1_arguments if argument.claim_id == claim.claim_id]
                blocking_claim = any(
                    argument.repair_action == "block_publish" or "phantom_citation" in argument.issue_tags or "unapproved_citation" in argument.issue_tags
                    for argument in claim_round1
                )
                if blocking_claim:
                    continue
                bear_args = [argument for argument in claim_round1 if argument.agent_role == "bear"]
                bull_args = [argument for argument in claim_round1 if argument.agent_role == "bull"]
                bull_rebuttal = self.bull_agent.argue(
                    run_id=debate_input.run_id,
                    round_id=2,
                    claim=claim,
                    approved_evidence=debate_input.approved_evidence,
                    bear_arguments=bear_args,
                )
                bear_rebuttal = self.bear_agent.argue(
                    run_id=debate_input.run_id,
                    round_id=2,
                    claim=claim,
                    approved_evidence=debate_input.approved_evidence,
                    bull_arguments=bull_args,
                )
                audit_rebuttal = self.audit_agent.argue(
                    run_id=debate_input.run_id,
                    round_id=2,
                    claim=claim,
                    approved_evidence=debate_input.approved_evidence,
                    peer_arguments=[bull_rebuttal, bear_rebuttal],
                )
                round2_arguments.extend([bull_rebuttal, bear_rebuttal, audit_rebuttal])
            if round2_arguments:
                rounds.append(DebateRound(run_id=debate_input.run_id, round_id=2, arguments=round2_arguments))
                all_arguments.extend(round2_arguments)

        verdicts = self.judge.aggregate(debate_input.claims, all_arguments)
        revision_plan = self.revision_planner.plan(debate_input.run_id, debate_input.claims, verdicts)
        output = DebateOutput(
            run_id=debate_input.run_id,
            claims_reviewed=len(debate_input.claims),
            rounds=rounds,
            verdicts=verdicts,
            revision_plan=revision_plan,
            summary=_summary(verdicts),
            should_block_publish=revision_plan.should_block_publish,
            should_regenerate=revision_plan.should_regenerate,
            should_request_more_evidence=revision_plan.should_request_more_evidence,
        )
        self.trace_writer.write(output)
        return output


def build_debate_input_from_state(state: RunState, *, max_rounds: int = 2) -> DebateInput:
    claims = [
        ClaimForDebate(
            claim_id=claim.claim_id,
            section=claim.section,
            claim_text=claim.claim_text,
            citation_ids=claim.citation_ids,
            claim_type=_claim_type(claim.claim_type),  # type: ignore[arg-type]
            initial_confidence=claim.confidence,
        )
        for claim in extract_claims_from_memo(state)
    ]
    approved_ids = set(state.approved_evidence_ids)
    evidence = [_evidence_for_debate(item) for item in state.evidence_items if item.id in approved_ids and item.status == "active"]
    memo = state.memo_draft or (state.final_memo.markdown if state.final_memo else "")
    return DebateInput(run_id=state.run_id, memo_text=memo, claims=claims, approved_evidence=evidence, max_rounds=max_rounds)


def demo_debate_input(run_id: str = "demo_multi_agent_debate") -> DebateInput:
    evidence = [
        EvidenceForDebate(
            evidence_id="ev_sec_item1a_regulatory",
            source_id="sec://tsla/10k/item1a",
            source_type="sec_10k",
            ticker="TSLA",
            quote="Tesla discloses regulatory risks related to autonomous driving.",
            summary="Item 1A regulatory risk disclosure related to autonomous driving.",
            trust_level=1.0,
            fiscal_year=2023,
            metric_family="risk",
        ),
        EvidenceForDebate(
            evidence_id="ev_news_potential_review",
            source_id="news://tsla/potential-review",
            source_type="news",
            ticker="TSLA",
            quote="News reports potential regulatory review.",
            summary="News reports potential regulatory review, not confirmed enforcement action.",
            trust_level=0.7,
            published_at="2024-02-12",
        ),
    ]
    claims = [
        ClaimForDebate(
            claim_id="claim_001",
            section="regulatory_risk",
            claim_text="Tesla disclosed regulatory risks related to autonomous driving.",
            citation_ids=["ev_sec_item1a_regulatory"],
            claim_type="regulatory",
            initial_confidence=0.75,
        ),
        ClaimForDebate(
            claim_id="claim_002",
            section="regulatory_risk",
            claim_text="Tesla is under confirmed severe regulatory enforcement action.",
            citation_ids=["ev_news_potential_review"],
            claim_type="regulatory",
            initial_confidence=0.7,
        ),
        ClaimForDebate(
            claim_id="claim_003",
            section="financial_risk",
            claim_text="Tesla's cash flow collapsed in 2023.",
            citation_ids=["ev_missing_999"],
            claim_type="financial",
            initial_confidence=0.8,
        ),
    ]
    memo = " ".join(f"{claim.claim_text} [{claim.citation_ids[0]}]." for claim in claims)
    return DebateInput(run_id=run_id, memo_text=memo, claims=claims, approved_evidence=evidence, max_rounds=2)


def _evidence_for_debate(item: EvidenceItem) -> EvidenceForDebate:
    metadata = dict(item.metadata)
    fiscal_year = metadata.get("fiscal_year")
    if fiscal_year is None:
        match = re.search(r"\b(19\d{2}|20\d{2})\b", f"{item.claim} {item.verbatim}")
        fiscal_year = int(match.group(1)) if match else None
    return EvidenceForDebate(
        evidence_id=item.id,
        source_id=item.source.uri,
        source_type=str(metadata.get("source_type") or metadata.get("adapter") or item.source.type),
        ticker=metadata.get("ticker"),
        quote=item.verbatim,
        summary=item.claim,
        trust_level=float(metadata.get("source_trust_score", 1.0 if metadata.get("official_source") else 0.5)),
        published_at=metadata.get("published_at"),
        fiscal_year=fiscal_year,
        fiscal_period=metadata.get("fiscal_period"),
        metric_family=metadata.get("metric_family"),
        basis=metadata.get("basis"),
        metadata=metadata,
    )


def _claim_type(value: str) -> str:
    return {
        "news": "news_event",
        "risk_factor": "risk_factor",
        "financial": "financial",
        "regulatory": "regulatory",
        "macro": "macro",
        "general": "general",
    }.get(value, "general")


def _summary(verdicts) -> str:
    counts = {label: len([verdict for verdict in verdicts if verdict.final_verdict == label]) for label in ["supported", "weakly_supported", "unsupported", "contradicted", "needs_more_evidence"]}
    return (
        f"supported={counts['supported']}, weakly_supported={counts['weakly_supported']}, "
        f"unsupported={counts['unsupported']}, contradicted={counts['contradicted']}, "
        f"needs_more_evidence={counts['needs_more_evidence']}."
    )
