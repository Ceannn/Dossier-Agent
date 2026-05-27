from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from dossier_agent.models import (
    DagExecutionResult,
    DagNode,
    DagPlan,
    EvidenceItem,
    RagRetrievalConfig,
    RunState,
    SourceInput,
    SourceRef,
    StepLog,
    ToolExecutionInput,
    utcnow,
)
from dossier_agent.services.claim_verifier import build_claim_verification_report
from dossier_agent.services.context_compression import build_context_compression_report
from dossier_agent.services.context_packer import context_pack_summary, pack_approved_evidence_by_section
from dossier_agent.services.conflicts import detect_conflicts
from dossier_agent.services.dag_planner import build_dag_plan
from dossier_agent.services.data_sources import DataSourceRegistry, default_data_source_registry
from dossier_agent.services.fake_llm import FakeLLMClient
from dossier_agent.services.gap_repair import run_gap_repair_round
from dossier_agent.services.gaps import build_evidence_gap_report
from dossier_agent.services.integrity_gate import build_memo_integrity_gate_report
from dossier_agent.services.rag_retrieval import retrieve
from dossier_agent.services.reranker import rerank
from dossier_agent.services.structural_chunking import structural_chunk_sources
from dossier_agent.services.tool_execution import execute_tool_with_validation


def _stable_hash(value: Any) -> str:
    def default(obj: Any) -> Any:
        if hasattr(obj, "model_dump"):
            return obj.model_dump(mode="json")
        return str(obj)

    payload = json.dumps(value, default=default, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


class MinimalDagExecutor:
    def __init__(
        self,
        *,
        registry: DataSourceRegistry | None = None,
        report_dir: str | Path = "reports/dag_runs",
        allow_tool_fallback: bool = True,
    ) -> None:
        self.registry = registry or default_data_source_registry()
        self.report_dir = Path(report_dir)
        self.allow_tool_fallback = allow_tool_fallback

    def execute(
        self,
        state_or_query: RunState | str,
        *,
        plan: DagPlan | None = None,
        sources: list[SourceInput] | None = None,
        resume_step_logs: list[StepLog] | None = None,
    ) -> DagExecutionResult:
        if isinstance(state_or_query, RunState):
            state = state_or_query
            query = state.question
            run_id = state.run_id
            initial_sources = sources if sources is not None else list(state.sources)
        else:
            state = RunState(question=state_or_query, sources=sources or [])
            query = state_or_query
            run_id = state.run_id
            initial_sources = sources or []

        dag_plan = plan or build_dag_plan(query, run_id=run_id)
        completed_resume = {
            log.step_id: log
            for log in (resume_step_logs or [])
            if log.status == "completed"
        }
        outputs: dict[str, Any] = {}
        step_logs: list[StepLog] = []
        skipped_or_failed: set[str] = set()
        context: dict[str, Any] = {
            "query": query,
            "sources": list(initial_sources),
            "chunks": [],
            "retrieval_result": None,
            "hits": [],
            "evidence": [],
            "conflicts": [],
            "gaps": None,
            "repairs": [],
            "packed_context": {},
            "verification": None,
            "integrity_gate": None,
        }

        status = "completed"
        error: str | None = None
        for node in self._topological_nodes(dag_plan.nodes):
            if node.node_id in completed_resume:
                resumed = completed_resume[node.node_id].model_copy(update={"status": "skipped", "metadata": {**completed_resume[node.node_id].metadata, "resume_skip": True}})
                step_logs.append(resumed)
                outputs[node.node_id] = resumed.metadata.get("output")
                self._hydrate_context_from_output(node, resumed.metadata.get("output"), context)
                continue

            blocked_dependencies = [dependency for dependency in node.depends_on if dependency in skipped_or_failed]
            if blocked_dependencies:
                log = StepLog(
                    run_id=run_id,
                    step_id=node.node_id,
                    step_name=node.name,
                    node_type=node.node_type,
                    input_hash=_stable_hash({"blocked_dependencies": blocked_dependencies}),
                    output_hash="",
                    status="skipped",
                    error=f"Skipped because dependencies did not complete: {', '.join(blocked_dependencies)}",
                    metadata={"blocked_dependencies": blocked_dependencies},
                )
                step_logs.append(log)
                skipped_or_failed.add(node.node_id)
                status = "failed"
                continue

            started = utcnow()
            input_payload = self._node_input(node, context, outputs)
            log = StepLog(
                run_id=run_id,
                step_id=node.node_id,
                step_name=node.name,
                node_type=node.node_type,
                input_hash=_stable_hash(input_payload),
                started_at=started,
                status="running",
                metadata={"depends_on": node.depends_on, "tool_id": node.tool_id},
            )
            timer = time.perf_counter()
            try:
                output = self._execute_node(node, context, state)
                ended = utcnow()
                log = log.model_copy(
                    update={
                        "output_hash": _stable_hash(output),
                        "ended_at": ended,
                        "latency_ms": round((time.perf_counter() - timer) * 1000, 3),
                        "status": "completed",
                        "metadata": {**log.metadata, "output_summary": self._summarize_output(output), "output": _jsonable(output)},
                    }
                )
                outputs[node.node_id] = output
                step_logs.append(log)
            except Exception as exc:
                ended = utcnow()
                log = log.model_copy(
                    update={
                        "output_hash": _stable_hash({"error": str(exc)}),
                        "ended_at": ended,
                        "latency_ms": round((time.perf_counter() - timer) * 1000, 3),
                        "status": "failed",
                        "error": str(exc),
                    }
                )
                step_logs.append(log)
                skipped_or_failed.add(node.node_id)
                status = "failed"
                error = str(exc)

        result = DagExecutionResult(
            run_id=run_id,
            plan=dag_plan,
            step_logs=step_logs,
            outputs={key: _jsonable(value) for key, value in outputs.items()},
            status=status,  # type: ignore[arg-type]
            error=error,
        )
        state.dag_plan = dag_plan
        state.dag_step_logs = step_logs
        state.runtime_artifacts.update(
            {
                "dag_outputs": result.outputs,
                "context_pack_summary": context_pack_summary(state),
            }
        )
        self._write_step_logs(run_id, step_logs)
        return result

    def _topological_nodes(self, nodes: list[DagNode]) -> list[DagNode]:
        by_id = {node.node_id: node for node in nodes}
        visited: set[str] = set()
        visiting: set[str] = set()
        ordered: list[DagNode] = []

        def visit(node: DagNode) -> None:
            if node.node_id in visited:
                return
            if node.node_id in visiting:
                raise ValueError(f"DAG cycle detected at {node.node_id}")
            visiting.add(node.node_id)
            for dependency in node.depends_on:
                if dependency not in by_id:
                    raise ValueError(f"Unknown dependency {dependency} for node {node.node_id}")
                visit(by_id[dependency])
            visiting.remove(node.node_id)
            visited.add(node.node_id)
            ordered.append(node)

        for node in nodes:
            visit(node)
        return ordered

    def _node_input(self, node: DagNode, context: dict[str, Any], outputs: dict[str, Any]) -> dict[str, Any]:
        return {
            "node": node.model_dump(mode="json"),
            "dependency_outputs": {dependency: _jsonable(outputs.get(dependency)) for dependency in node.depends_on},
            "query": context["query"],
        }

    def _execute_node(self, node: DagNode, context: dict[str, Any], state: RunState) -> Any:
        if node.node_type == "tool_call":
            output = self._call_tool(node, context)
            context["sources"].extend(output.sources)
            state.tool_invocations.append(output.invocation)
            return output
        if node.node_type == "chunk":
            chunks = structural_chunk_sources(
                context["sources"],
                chunk_size=int(node.config.get("chunk_size", 180)),
                overlap=int(node.config.get("overlap", 0)),
            )
            context["chunks"] = chunks
            return chunks
        if node.node_type == "retrieve":
            cfg = RagRetrievalConfig(
                mode=node.config.get("mode", "hybrid"),
                top_k=int(node.config.get("top_k", 10)),
                dense_top_k=int(node.config.get("dense_top_k", 20)),
                bm25_top_k=int(node.config.get("bm25_top_k", 20)),
                alpha=float(node.config.get("alpha", 0.5)),
                source_trust_weight=float(node.config.get("source_trust_weight", 0.15)),
                freshness_weight=float(node.config.get("freshness_weight", 0.05)),
                ticker_match_weight=float(node.config.get("ticker_match_weight", 0.1)),
                period_match_weight=float(node.config.get("period_match_weight", 0.1)),
                metric_match_weight=float(node.config.get("metric_match_weight", 0.1)),
                use_parent_child=bool(node.config.get("use_parent_child", True)),
            )
            result = retrieve(context["query"], context["chunks"], cfg)
            context["retrieval_result"] = result
            context["hits"] = result.hits
            return result
        if node.node_type == "rerank":
            hits = rerank(context["query"], context["hits"], top_k=int(node.config.get("top_k", 10)))
            context["hits"] = hits
            return hits
        if node.node_type == "extract_evidence":
            evidence = self._extract_evidence(context["hits"])
            context["evidence"] = evidence
            state.evidence_items = evidence
            state.approved_evidence_ids = [item.id for item in evidence]
            return evidence
        if node.node_type == "detect_conflicts":
            conflicts = detect_conflicts(state.evidence_items, FakeLLMClient())
            state.conflicts = conflicts
            context["conflicts"] = conflicts
            for item in state.evidence_items:
                if item.conflicts_with:
                    item.conflict_state = "possible_conflict"
            return conflicts
        if node.node_type == "detect_gaps":
            report = build_evidence_gap_report(state)
            context["gaps"] = report
            return report
        if node.node_type == "repair_loop":
            gap_report = context.get("gaps")
            if not gap_report or not getattr(gap_report, "gaps", None):
                return []
            new_sources, attempt = run_gap_repair_round(state, self.registry, round_index=1, official_sources_only=True)
            state.sources.extend(new_sources)
            state.gap_repair_attempts.append(attempt)
            context["sources"].extend(new_sources)
            context["repairs"].append(attempt)
            return attempt
        if node.node_type == "context_pack":
            packed = pack_approved_evidence_by_section(
                state,
                section_budget_tokens=int(node.config.get("section_budget_tokens", 700)),
            )
            context["packed_context"] = packed
            state.runtime_artifacts["packed_context"] = packed
            return packed
        if node.node_type == "verify_claims":
            state.memo_draft = state.memo_draft or self._memo_from_evidence(context["evidence"])
            report = build_claim_verification_report(state)
            state.claim_verification = report
            context["verification"] = report
            return report
        if node.node_type == "integrity_gate":
            state.status = "completed"
            state.runtime_artifacts["packed_context"] = pack_approved_evidence_by_section(state)
            state.runtime_artifacts["context_compression"] = build_context_compression_report(state).model_dump(mode="json")
            report = build_memo_integrity_gate_report(state)
            context["integrity_gate"] = report
            return report
        raise ValueError(f"Unsupported node type: {node.node_type}")

    def _hydrate_context_from_output(self, node: DagNode, output: Any, context: dict[str, Any]) -> None:
        if output is None:
            return
        if node.node_type == "tool_call":
            if isinstance(output, dict) and "sources" in output:
                context["sources"].extend(SourceInput(**item) for item in output["sources"] if isinstance(item, dict))
            elif isinstance(output, list):
                context["sources"].extend(SourceInput(**item) for item in output if isinstance(item, dict))
        elif node.node_type == "chunk":
            from dossier_agent.models import SourceChunk

            context["chunks"] = [SourceChunk(**item) for item in output if isinstance(item, dict)]
        elif node.node_type == "retrieve":
            from dossier_agent.models import RagRetrievalResult

            result = RagRetrievalResult(**output) if isinstance(output, dict) else output
            context["retrieval_result"] = result
            context["hits"] = result.hits
        elif node.node_type == "rerank":
            from dossier_agent.models import RagRetrievalHit

            context["hits"] = [RagRetrievalHit(**item) for item in output if isinstance(item, dict)]
        elif node.node_type == "extract_evidence":
            context["evidence"] = [EvidenceItem(**item) for item in output if isinstance(item, dict)]
        elif node.node_type == "detect_conflicts":
            from dossier_agent.models import ConflictPair

            context["conflicts"] = [ConflictPair(**item) for item in output if isinstance(item, dict)]
        elif node.node_type == "detect_gaps":
            from dossier_agent.models import EvidenceGapReport

            context["gaps"] = EvidenceGapReport(**output) if isinstance(output, dict) else output
        elif node.node_type == "repair_loop":
            from dossier_agent.models import GapRepairAttempt

            context["repairs"].append(GapRepairAttempt(**output) if isinstance(output, dict) else output)
        elif node.node_type == "context_pack":
            context["packed_context"] = output or {}

    def _call_tool(self, node: DagNode, context: dict[str, Any]):
        if node.tool_id == "mock_source":
            from dossier_agent.models import ToolInvocationRecord, ToolExecutionResult

            return ToolExecutionResult(
                tool_id="mock_source",
                status="success",
                sources=list(context["sources"]),
                invocation=ToolInvocationRecord(tool_id="mock_source", status="success", source_count=len(context["sources"])),
                trust_level=50,
            )
        tool_id = node.tool_id or ""
        config = self._tool_config(tool_id, context)
        result = execute_tool_with_validation(
            self.registry,
            ToolExecutionInput(
                tool_id=tool_id,
                config=config,
                query=context["query"],
                failure_strategy="fallback" if self.allow_tool_fallback else "strict",
            ),
            allow_fallback=self.allow_tool_fallback,
        )
        if result.status == "error":
            raise RuntimeError(result.invocation.error or f"Tool execution failed: {tool_id}")
        return result

    def _tool_config(self, tool_id: str, context: dict[str, Any]) -> dict[str, Any]:
        config = {"query": context["query"], "limit": 5}
        for source in context["sources"]:
            config.update({key: value for key, value in source.metadata.items() if key in {"cik", "ticker", "company", "series_id", "country", "indicator"}})
        if tool_id == "sec_companyfacts":
            config.setdefault("cik", "0000320193")
        elif tool_id == "sec_10k_risk":
            config.setdefault("cik", "0000320193")
            config.setdefault("company", "Fixture Company")
        elif tool_id == "google_news_rss":
            config.setdefault("query", context["query"])
        elif tool_id == "bls":
            config.setdefault("series_id", "CUUR0000SA0")
        elif tool_id == "world_bank":
            config.setdefault("country", "US")
            config.setdefault("indicator", "NY.GDP.MKTP.KD.ZG")
        elif tool_id == "openfda":
            config.setdefault("endpoint", "drug/event")
        return config

    def _mock_source_for_tool(self, tool_id: str, query: str, config: dict[str, Any]) -> SourceInput:
        ticker = str(config.get("ticker") or "AAPL").upper()
        if tool_id == "sec_companyfacts":
            content = f"Official SEC companyfacts source for {ticker}. {ticker} revenue for fiscal year 2024 was $391 billion. Net income was $93.7 billion and cash flow remained strong."
        elif tool_id == "sec_10k_risk":
            content = f"Item 1A Risk Factors. {ticker} faces supply chain, competition, regulatory, and macroeconomic risks that could affect revenue and margins."
        elif tool_id == "google_news_rss":
            content = f"Recent news headlines for {ticker}. Analysts reported mixed sentiment as demand trends improved while regulatory scrutiny remained active."
        elif tool_id == "openfda":
            content = f"Official regulatory record for {ticker}. FDA and regulatory monitoring did not show a material enforcement action in this fixture."
        elif tool_id in {"bls", "world_bank"}:
            content = "Official macro data fixture. Inflation moderated in 2024 while GDP growth remained positive and unemployment stayed low."
        else:
            content = f"Fixture source for query: {query}"
        return SourceInput(
            type="text",
            label=f"{tool_id} fixture",
            content=content,
            metadata={"adapter": tool_id, "ticker": ticker, "official_source": tool_id != "google_news_rss"},
        )

    def _extract_evidence(self, hits: list[Any]) -> list[EvidenceItem]:
        evidence: list[EvidenceItem] = []
        for index, hit in enumerate(hits[:8], start=1):
            evidence_id = f"E{index}"
            quote = (hit.parent_text or hit.text).strip()
            claim = hit.text.split(".")[0].strip()[:220] or "Retrieved evidence candidate"
            evidence.append(
                EvidenceItem(
                    id=evidence_id,
                    claim=claim,
                    verbatim=quote[:1200],
                    source=SourceRef(type="text", uri=hit.source_uri or f"source://{hit.chunk_id}", title=hit.metadata.get("adapter") or hit.source_type),
                    source_lineage=[hit.source_uri, hit.chunk_id] + ([hit.parent_id] if hit.parent_id else []),
                    review_status="approved",
                    conflict_state="none",
                    citation_constraints={
                        "must_cite_evidence_id": evidence_id,
                        "source_type": hit.source_type,
                        "parent_child": bool(hit.parent_id),
                    },
                    confidence=min(1.0, max(0.0, hit.score)),
                    metadata={
                        "source_type": hit.source_type,
                        "source_trust_score": hit.source_trust_score,
                        "ticker_match_score": hit.ticker_match_score,
                        "period_match_score": hit.period_match_score,
                        "metric_match_score": hit.metric_match_score,
                        "rerank_reason": hit.rerank_reason,
                        "official_source": hit.source_trust_score >= 1.0,
                    },
                    sub_question_id="rag_runtime",
                    raw_extraction_id=f"RX{index}",
                    source_chunk_id=hit.chunk_id,
                )
            )
        return evidence

    def _memo_from_evidence(self, evidence: list[EvidenceItem]) -> str:
        if not evidence:
            return "No supported claims were extracted."
        return "\n".join(f"- {item.claim} [{item.id}]" for item in evidence[:5])

    def _summarize_output(self, output: Any) -> dict[str, Any]:
        if isinstance(output, list):
            return {"type": "list", "count": len(output)}
        if hasattr(output, "model_dump"):
            data = output.model_dump(mode="json")
            return {"type": output.__class__.__name__, "keys": list(data)[:8]}
        if isinstance(output, dict):
            return {"type": "dict", "keys": list(output)[:8]}
        return {"type": type(output).__name__}

    def _write_step_logs(self, run_id: str, step_logs: list[StepLog]) -> None:
        self.report_dir.mkdir(parents=True, exist_ok=True)
        path = self.report_dir / run_id / "steps.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for log in step_logs:
                handle.write(json.dumps(log.model_dump(mode="json"), sort_keys=True) + "\n")
